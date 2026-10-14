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

#include <graph/NativeDynamicShapePlan.h>
#include <graph/ModeContract.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/DspExecutionTrace.h>
#include <graph/PlanExecutionContext.h>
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
#include <graph/LegacyOpTypeCodes.h>
#include <graph/gpu/DspCudaDispatch.h>
#include <graph/FusionPass.h>
#include <ops/declarable/helpers/fusedElementwiseChain.h>
#include <graph/GraphBackend.h>
#include <graph/GraphBackendResolver.h>
#include <array/DataBuffer.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/helper_hash.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/OwnedOutputShapes.h>
#include <ops/declarable/LegacyTransformAnyOp.h>
#include <ops/declarable/LegacyTransformSameOp.h>
#include <ops/declarable/LegacyTransformStrictOp.h>
#include <ops/declarable/LegacyTransformFloatOp.h>
#include <ops/declarable/LegacyTransformBoolOp.h>
#include <ops/declarable/LegacyScalarOp.h>
#include <ops/declarable/LegacyScalarBoolOp.h>
#include <ops/declarable/LegacyPairwiseTransformOp.h>
#include <ops/declarable/LegacyPairwiseTransformBoolOp.h>
#include <ops/declarable/LegacyReduceFloatOp.h>
#include <ops/declarable/LegacyReduceSameOp.h>
#include <ops/declarable/LegacyReduceBoolOp.h>
#include <ops/declarable/LegacyReduceLongOp.h>
#include <ops/declarable/LegacyReduce3Op.h>
#include <ops/declarable/LegacyStatsOp.h>
#include <ops/declarable/LegacyIndexReduceOp.h>
#include <ops/declarable/LegacyBroadcastOp.h>
#include <ops/declarable/LegacyBroadcastBoolOp.h>
#include <ops/declarable/LegacyRandomOp.h>
#include <ops/declarable/helpers/kv_scatter.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <future>
#include <memory>
#include <numeric>
#include <climits>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <system/Environment.h>
#include <system/common.h>
#include <memory/MemoryCounter.h>


/*
 * Concrete graph backends are composed by platform catalog translation units.
 * This lifecycle implementation depends only on the GraphBackend contract.
 */

namespace sd {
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
std::unordered_map<DataBuffer*, std::unordered_map<const void*, int>> g_frozenPinCounts;
// Advances whenever a destroyed buffer leaves the registry. A plan looks for
// its own dead pins only when this moved since it last looked, so an execute
// that follows no destruction pays one atomic load.
std::atomic<uint64_t> g_frozenPinDestructions{0};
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
}  // namespace

}  // namespace graph

// Called from DataBuffer::~DataBuffer() (fast-gated on isFrozenPlanRegistered)
// so a buffer destroyed while pinned drops out of the registry and teardown
// skips it instead of writing through the dangling pointer. Lives in sd:: (not
// sd::graph::) so the DataBuffer.cpp seam declaration stays one line.
SD_LIB_EXPORT void notifyFrozenPinTrackerOfDestruction(DataBuffer* db) {
  std::lock_guard<std::mutex> lk(sd::graph::g_frozenPinMtx);
  // A buffer can reach actual destruction after an owner-release defer (the
  // deferred performRelease()+`delete this` inside removeFrozenRef()) or
  // through an entirely separate path; either way the released flag must not
  // survive the object (and must not leak onto whatever reuses its address).
  sd::graph::g_frozenPinOwnerReleased.erase(db);
  if (sd::graph::g_frozenPinCounts.erase(db) > 0) {
    sd::graph::g_frozenPinDestructions.fetch_add(1, std::memory_order_release);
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

void NativeDynamicShapePlan::recordPlanFailureIfMissing(
    Status status, const std::string& detail) {
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  const char* existing = errorReference->errorMessage();
  if (existing == nullptr || existing[0] == '\0') {
    errorReference->setErrorMessage(detail);
  }
  errorReference->setErrorCode(static_cast<int>(status));
}

static void releasePlanFrozenRefsForTeardown(
    const void* plan,
    const char* owner,
    bool shouldRelease,
    std::vector<DataBuffer*>& frozenProtectedRefBuffers,
    std::vector<DataBuffer*>& frozenOutputRefBuffers,
    std::unordered_set<DataBuffer*>* protectedWeightBuffers = nullptr) {
  if (!shouldRelease) return;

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
      } else {
        protectedDead++;  // destroyed externally while pinned — must not touch
        // The same raw pointer also participates in teardown weight migration.
        // Removing its frozen ref is not enough: that later pass reads its byte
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

static void replacePlanFrozenRefsForCurrentState(
    const void* plan,
    const char* owner,
    const std::unordered_set<DataBuffer*>& protectedWeightBuffers,
    NDArray** outputSlots,
    int totalOutputSlots,
    std::vector<DataBuffer*>& frozenProtectedRefBuffers,
    std::vector<DataBuffer*>& frozenOutputRefBuffers) {
  releasePlanFrozenRefsForTeardown(
      plan, owner, hasTrackedPlanFrozenRefs(frozenProtectedRefBuffers, frozenOutputRefBuffers),
      frozenProtectedRefBuffers, frozenOutputRefBuffers);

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
  if (outputSlots != nullptr) {
    for (int i = 0; i < totalOutputSlots; i++) {
      if (outputSlots[i] != nullptr && outputSlots[i]->dataBuffer() != nullptr) {
        DataBuffer* db = outputSlots[i]->dataBuffer();
        db->addFrozenRef();
        trackFrozenPin(plan, db);
        frozenOutputRefBuffers.push_back(db);
        outputAdded++;
      }
    }
  }

  DSP_DIAG(MEMORY,
           "%s: added tracked frozen refs for current state — protectedRefs=%d "
           "outputSlotRefs=%d totalOutputSlots=%d",
           owner, protectedAdded, outputAdded, totalOutputSlots);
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
  if (outputSlots_ != nullptr) {
    for (int slot = 0; slot < totalOutputSlots_; slot++) {
      NDArray* live = outputSlots_[slot];
      if (live == nullptr) continue;
      liveArraySlots.emplace(live, slot);
      DataBuffer* liveBuffer = live->dataBuffer();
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
    if (arr->isView() || !arr->ownsDataBuffer()) {
      nonOwningDeletes.push_back(arr);
    } else {
      owningDeletes.push_back(arr);
    }
  }
  // Teardown bracketing (permanent DSP_DIAG MEMORY events): the 2026-09-22
  // '(out)' abort fires at plan dtor's delete[] outputSlots_ AFTER this flush,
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
    if (u.kind != REPLAY_UNIT_TRITON_ISLAND) continue;
    hasIsland = true;
    if (u.mergedGroupId >= 0) {
      if (u.mergedGroupId >= static_cast<int>(requiredMerged.size())) return false;
      requiredMerged[u.mergedGroupId] = true;
      if (u.isMergedLeader) mergedLeader[u.mergedGroupId] = true;
      continue;
    }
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

bool NativeDynamicShapePlan::allSegmentsReplayReady() const {
  bool hasReplayableSegment = false;
  int segIdx = 0;
  for (auto& seg : segments_) {
    // All-frozen-constant segments need no replay — outputs are already populated
    if (seg.def.allFrozenConstants) {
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

bool isSmallIntegralControlArray(NDArray* arr) {
  if (arr == nullptr) return false;
  const auto dt = arr->dataType();
  if (dt != INT32 && dt != INT64 && dt != BOOL) return false;
  const auto len = arr->lengthOf();
  return len > 0 && len <= 32;
}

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
      case SelectedBackend::VULKAN_REPLAY:
      case SelectedBackend::SLOT_BY_SLOT:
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
        if (seg.resolvedGraphBackendPolicy.artifactKind ==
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
      case SelectedBackend::VULKAN_REPLAY:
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
}  // namespace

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
      executeCount_(0), syncOverrideDepth_(0), shapePrePassDone_(true), shapePrePassComplete_(true), executionTimingEnabled_(false), traceEnabled_(false),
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
}

void NativeDynamicShapePlan::pinSegmentGraphBakedSlots(GraphSegment& seg, NDArray** externalArrays,
                                                       int numExt, bool pinOwnedOutputs) {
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
           strcmp(tag, "cf-switch-live") == 0 ||
           strcmp(tag, "cf-switch-dead") == 0 ||
           strcmp(tag, "cf-enter") == 0 ||
           strcmp(tag, "cf-exit") == 0 ||
           strcmp(tag, "cf-loop-cond") == 0 ||
           strcmp(tag, "cf-next-iter") == 0);
      // Demand-aware inference outputs intentionally transition between a
      // shape-only placeholder and a materialized array when runtime masks or
      // KV-cache inputs select the fallback attention path. This is safe before
      // the op executes because the placeholder has no device buffer to capture.
      const bool isOptionalOutputTag =
          tag != nullptr && strcmp(tag, "optional-output-placeholder") == 0;
      const bool isFunctionalReplayAliasTag =
          inShapeChangeWarmup_ && tag != nullptr &&
          strcmp(tag, "functional-replay-identity") == 0 && newDbValid;
      if (!sameView && !allowSameBufferViewSwap && !allowViewProducerDbSwap &&
          !isCfTag && !isOptionalOutputTag && !isFunctionalReplayAliasTag) {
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
  const bool isBorrowedExternal =
      value != nullptr &&
      (std::find(lastExternalInputsCopy_.begin(), lastExternalInputsCopy_.end(), value) !=
           lastExternalInputsCopy_.end() ||
       isStagingOwnedWrapper(value, placeholderStagingBuffers_, numExternalInputs_,
                             deviceStagingBuffers_));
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
      // NOT plan-owned but being replaced — this is a potential leak.
      long long leakedBytes = old->dataBuffer() ? (long long)old->dataBuffer()->getLenInBytes() : 0;
      DSP_DIAG(MEMORY, "WRITE_SLOT_LEAK: slot=%d tag=%s old=%p NOT plan-owned, bytes=%lld planOwned=%d",
               slotIdx, tag, (void*)old, leakedBytes, (int)planOwnedArrays_.size());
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
    clearOutputSlot(outputSlotIdx, tag, /*deferDelete=*/hasValidShape);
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

NativeDynamicShapePlan::~NativeDynamicShapePlan() {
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
  DSP_DTOR_PHASE("PHASE-OUTSLOTS-DONE");

  // Retired owners are deliberately absent from planOwnedArrays_; the deferred
  // queue is their ownership record.  Include it so a buffer retained for a
  // live alias is reclaimed when the plan itself is destroyed. Wrappers that
  // a drain already deleted were removed from BOTH tables at delete time
  // (retireRequestedOutput/drainRetiredRequestedOutputOwners), so gathering
  // here cannot resurrect a freed pointer (double-free guard).
  for (NDArray* arr : planOwnedArrays_) gatherOwned(arr);
  for (NDArray* arr : deferredSlotDeletes_) gatherOwned(arr);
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
    if (arr->isView()) {
      viewArrays.push_back(arr);
    } else {
      owningArrays.push_back(arr);
    }
  }

  DSP_DTOR_PHASE("PHASE-OWNED-CLASSIFY");
  // Per-wrapper teardown events (permanent DSP_DIAG): the 2026-09-22 '(out)'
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
    const bool legacySlot = slot.legacy.legacyOpType > 0 && slot.legacy.legacyOpNum >= 0;
    slot.ident.op = legacySlot ? nullptr : sd::ops::OpRegistrator::getInstance().getOperation(slot.ident.opName);
    if (legacySlot) {
      sd::ops::DeclarableOp* legacyOp = nullptr;
      switch (slot.legacy.legacyOpType) {
        case LEGACY_TRANSFORM_SAME:
          legacyOp = new sd::ops::LegacyTransformSameOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_TRANSFORM_ANY:
          legacyOp = new sd::ops::LegacyTransformAnyOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_TRANSFORM_STRICT:
          legacyOp = new sd::ops::LegacyTransformStrictOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_TRANSFORM_FLOAT:
          legacyOp = new sd::ops::LegacyTransformFloatOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_TRANSFORM_BOOL:
          legacyOp = new sd::ops::LegacyTransformBoolOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_SCALAR:
          legacyOp = new sd::ops::LegacyScalarOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_PAIRWISE_TRANSFORM:
          legacyOp = new sd::ops::LegacyPairwiseTransformOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_SCALAR_BOOL:
          legacyOp = new sd::ops::LegacyScalarBoolOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_REDUCE_FLOAT:
          legacyOp = new sd::ops::LegacyReduceFloatOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_REDUCE_SAME:
          legacyOp = new sd::ops::LegacyReduceSameOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_REDUCE_BOOL:
          legacyOp = new sd::ops::LegacyReduceBoolOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_REDUCE_LONG:
          legacyOp = new sd::ops::LegacyReduceLongOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_REDUCE3:
          legacyOp = new sd::ops::LegacyReduce3Op(slot.legacy.legacyOpNum);
          break;
        case LEGACY_STATS:
          legacyOp = new sd::ops::LegacyStatsOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_INDEX_REDUCE:
          legacyOp = new sd::ops::LegacyIndexReduceOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_BROADCAST:
          legacyOp = new sd::ops::LegacyBroadcastOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_BROADCAST_BOOL:
          legacyOp = new sd::ops::LegacyBroadcastBoolOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_RANDOM:
          legacyOp = new sd::ops::LegacyRandomOp(slot.legacy.legacyOpNum);
          break;
        case LEGACY_PAIRWISE_BOOL:
          legacyOp = new sd::ops::LegacyPairwiseTransformBoolOp(slot.legacy.legacyOpNum);
          break;
        default:
          DSP_DIAG(COMPILE, "unknown legacy op type %d for '%s'",
                    slot.legacy.legacyOpType, slot.ident.opName.c_str());
          break;
      }
      if (legacyOp) {
        plan->ownedLegacyOps_.push_back(legacyOp);
        legacyOp->getOpDescriptor()->setHash(
            legacyOpIdentityHash(slot.legacy.legacyOpType, slot.legacy.legacyOpNum));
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
    // A ternary-elementwise op invoked with exactly 3 inputs (e.g. select cond?x:y) has a
    // fixed broadcast output shape — it is NOT data-dependent or dynamic-output-size. The
    // same op may be table-marked DATA_DEPENDENT|DYNAMIC_OUTPUT_SIZE for a lower-arity
    // variant (e.g. 1-input coordinate extraction / NonZero). Resolve by TRAIT + arity —
    // NEVER by hardcoded op name (trait handling must stay general across all such ops).
    if (slot.hasOpTrait(sd::ops::OP_TRAIT_TERNARY_ELEMENTWISE) && slot.wiring.numInputs == 3) {
      slot.clearOpTrait(sd::ops::OP_TRAIT_DATA_DEPENDENT);
      slot.clearOpTrait(sd::ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
    }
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

    // Structural argument metadata belongs to the resolved operation.
    slot.flags.structuralIArgCount =
        slot.ident.op != nullptr
            ? slot.ident.op->getOpDescriptor()->getNumberOfStructuralIArgs()
            : -1;

    // Mirror the compiler's argument-shaped-tile resolution (NativePlanCompiler
    // Step: value-dependent-shape refinement). Tile carries
    // OP_TRAIT_VALUE_DEPENDENT_SHAPE for its tensor-reps form; a width==1
    // invocation with frozen iArgs derives its output shape from input shapes
    // and arguments only, so it must not pay the value-dependent shape path
    // (host D2H key mixing, shape re-inference, shapeAware gap execution)
    // every replay step. Guarded identically: TILE trait, one tensor input,
    // frozen iArgs, and no runtime-sized output.
    if (slot.flags.outputShapeDependsOnInputValues &&
        slot.hasOpTrait(sd::ops::OP_TRAIT_TILE) &&
        !slot.hasDynamicOutputSize() &&
        slot.wiring.numInputs == 1 &&
        slot.args.numIArgs > 0) {
      slot.flags.outputShapeDependsOnInputValues = false;
      DSP_DIAG(COMPILE,
               "ARGUMENT_SHAPED_TILE: slot %d (%s) width=1 with %d frozen iArgs — "
               "outputShapeDependsOnInputValues=false (argument-driven form)",
               s, slot.ident.opName.c_str(), slot.args.numIArgs);
    }

    // Mirror the compiler's argument-shaped-slice resolution. slice carries
    // OP_TRAIT_VALUE_DEPENDENT_SHAPE for its begin/size-tensor form; with one
    // tensor input its begin/size are frozen iArgs, so the output shape is a
    // function of the input shape and arguments only. Guarded identically:
    // SLICE trait, one tensor input, frozen iArgs, no runtime-sized output.
    if (slot.flags.outputShapeDependsOnInputValues &&
        slot.hasOpTrait(sd::ops::OP_TRAIT_SLICE) &&
        !slot.hasDynamicOutputSize() &&
        slot.wiring.numInputs == 1 &&
        slot.args.numIArgs > 0) {
      slot.flags.outputShapeDependsOnInputValues = false;
      DSP_DIAG(COMPILE,
               "ARGUMENT_SHAPED_SLICE: slot %d (%s) width=1 with %d frozen iArgs — "
               "outputShapeDependsOnInputValues=false (argument-driven form)",
               s, slot.ident.opName.c_str(), slot.args.numIArgs);
    }

    // Mirror the compiler's argument-shaped-onehot resolution. onehot carries
    // OP_TRAIT_VALUE_DEPENDENT_SHAPE because depth MAY come from a tensor at
    // INPUT_VARIABLE(1); but depth is read from iArgs[1] instead whenever
    // block.numI() > 1, and that form never wires a depth tensor (width==1).
    // Guarded identically: ONEHOT trait, one tensor input, more than one
    // frozen iArg (axis + depth).
    if (slot.flags.outputShapeDependsOnInputValues &&
        slot.hasOpTrait(sd::ops::OP_TRAIT_ONEHOT) &&
        slot.wiring.numInputs == 1 &&
        slot.args.numIArgs > 1) {
      slot.flags.outputShapeDependsOnInputValues = false;
      DSP_DIAG(COMPILE,
               "ARGUMENT_SHAPED_ONEHOT: slot %d (%s) width=1 with %d frozen iArgs — "
               "outputShapeDependsOnInputValues=false (argument-driven form)",
               s, slot.ident.opName.c_str(), slot.args.numIArgs);
    }

    // Mirror the compiler's optional-shape-tensor resolution (resize_*): the
    // size is EITHER the optional INPUT_VARIABLE(1) OR frozen iArgs. Width==1
    // with iArgs is argument-shaped, so the shape-only prepass resolves it from
    // the image shape + iArgs instead of demanding a materialized control.
    if (slot.flags.outputShapeDependsOnInputValues &&
        slot.hasOpTrait(sd::ops::OP_TRAIT_OPTIONAL_SHAPE_TENSOR) &&
        !slot.hasDynamicOutputSize() &&
        slot.wiring.numInputs == 1 &&
        slot.args.numIArgs > 0) {
      slot.flags.outputShapeDependsOnInputValues = false;
      DSP_DIAG(COMPILE,
               "ARGUMENT_SHAPED_OPTIONAL_TENSOR: slot %d (%s) width=1 with %d frozen "
               "iArgs — outputShapeDependsOnInputValues=false (argument-driven form)",
               s, slot.ident.opName.c_str(), slot.args.numIArgs);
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
    const bool onnxKv = slot.ident.opName == "onnx_multi_head_attention" && slot.wiring.numInputs >= 7;
    const bool dpaKv = slot.ident.opName == "dot_product_attention_v2" && slot.wiring.numInputs >= 8;
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (!((onnxKv && (i == 4 || i == 5)) ||
            (dpaKv && (i == 5 || i == 6 || i == 9 || i == 10)))) continue;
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
  // REDZONE GUARD (permanent diagnostics): the 2026-09-22 '(out)' aborts fired at
  // delete[] outputSlots_ with a corrupted chunk header — a neighbor allocation
  // overflowing into this array's malloc header. Allocate the array with a 64-byte
  // front redzone filled with a magic pattern; verifyRedzones() checks it before
  // delete[] and after every execute, so the clobbering exec is identified and the
  // stomp is caught regardless of which (possibly uninstrumented) writer did it.
  constexpr size_t DSP_REDZONE_BYTES = 64;
  constexpr uint8_t DSP_REDZONE_BYTE = 0xA5;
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

  // Detect and apply fusion candidates
  if (plan->numSlots_ > 1) {
    auto fusions = FusionPass::detectFusions(plan->slots_, plan->numSlots_, {},
                                              plan->requestedOutputSlotIndices_, plan->numRequestedOutputs_);
    if (!fusions.empty()) {
      DSP_DIAG(FUSION, "detected %d fusion candidates",
               static_cast<int>(fusions.size()));
      for (auto& f : fusions) {
        DSP_DIAG_SLOT(FUSION, f.startSlot, "fusion: slots %d-%d, type=%d, chain=%d",
                      f.startSlot, f.endSlot, static_cast<int>(f.type), f.chainLength);
      }

      int applied = FusionPass::applyFusions(plan->slots_, plan->numSlots_, fusions,
                                             plan->requestedOutputSlotIndices_,
                                             plan->numRequestedOutputs_);
      DSP_DIAG(FUSION, "applied %d of %d fusion candidates (in-place execution)",
               applied, static_cast<int>(fusions.size()));

      // Post-fusion guard: disable in-place when the source slot is a requested output.
      // FusionPass doesn't know about requested outputs, so we must check here.
      if (plan->requestedOutputSlotIndices_ != nullptr && plan->numRequestedOutputs_ > 0) {
        std::unordered_set<int> reqOutSet;
        for (int ri = 0; ri < plan->numRequestedOutputs_; ri++) {
          int si = plan->requestedOutputSlotIndices_[ri];
          if (si >= 0) reqOutSet.insert(si);
        }
        int disabledForReqOutput = 0;
        for (int s = 0; s < plan->numSlots_; s++) {
          auto& sl = plan->slots_[s];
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
      disableFusedChainsAcrossSegmentBoundaries(
          plan->slots_, plan->numSlots_, plan->segments_, "initial-fusion");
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

// ─── Execution ──────────────────────────────────────────────────────────────

Status NativeDynamicShapePlan::execute(
    NDArray** externalInputs, int numExternalInputs,
    NDArray** requestedOutputs, int numRequestedOutputs,
    void* stream) {

  DSP_DIAG(EXECUTE, "NativeDynamicShapePlan::execute ENTER addr=%p fingerprint=0x%016llx "
           "slots=%d extIn=%d/%d execCount=%d frozen=%d",
           (void*)this, (unsigned long long)identityFingerprint_,
           numSlots_, numExternalInputs, numExternalInputs_,
           executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0);

  // Every exit (status return or exception) from the outermost execute() publishes the plan
  // generator's stream to the framework generator and clears the binding.
  RandomBindingScope randomBindingScope(this);
  requireRandomBindingForExecution();
  noteExecutionEntryRandomState(Environment::getInstance().tritonVerifyKernels());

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
  // Clear graph execution TLS state so that downstream slot-by-slot operations
  // do not mistakenly use the capture stream. The stale capture has already been
  // ended above, but the TLS flag persists and causes DataBuffer::setToZeroBuffers
  // to issue cudaMemsetAsync on pool-allocated memory with the capture stream,
  // producing error 901.
  if (tl_graphExecutionActive) {
    tl_graphExecutionActive = false;
    sd::graph::dspSetGraphCaptureStream(nullptr);
  }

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

  processPendingExternalViewReacquire(externalInputs, numExternalInputs);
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
#endif

  // Clear dirty bitmap.
  std::fill(dirtySlotGenerations_.begin(), dirtySlotGenerations_.end(), 0);

  // Store a persistent copy of external input pointers so they remain valid
  // after execute() returns. The NDArray* pointers themselves are Java-owned
  // and live beyond the call, but the array-of-pointers may be stack-allocated.
  lastExternalInputsCopy_.assign(externalInputs, externalInputs + numExternalInputs);
  lastExternalInputs_ = lastExternalInputsCopy_.data();
  lastNumExternalInputs_ = numExternalInputs;
  recordLastExternalInputAddresses(externalInputs, numExternalInputs);

  // Capture external input ranks on first call — used by FusionPass pass 5
  // to distinguish 1D bias vectors from N-D residual operands.
  if (externalInputRanks_.empty() && numExternalInputs > 0) {
    externalInputRanks_.resize(numExternalInputs, -1);
    for (int i = 0; i < numExternalInputs; i++) {
      if (externalInputs[i] != nullptr)
        externalInputRanks_[i] = externalInputs[i]->rankOf();
    }
  }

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
  execCtx->segmentsTotal = static_cast<int>(segments_.size());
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
      for (auto* db : needRemoveFrozenRef) {
        db->removeFrozenRef();  // may delete db -- never touch it again after this
      }
    }

    std::unordered_set<DataBuffer*> current = buildCurrentProtectedWeightBuffers();

    bool changed = destroyed > 0 || current.size() != protectedWeightBuffers_.size();
    if (!changed) {
      for (auto* db : current) {
        if (protectedWeightBuffers_.count(db) == 0) {
          changed = true;
          break;
        }
      }
    }

    if (!changed) return;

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
  refreshLifecycleExternalInputs();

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
    const bool hasVariableInputs = !cachedVariableExtIndices_.empty();
    // weightRebindBroadSyncPending: read-only peek — a cached-plan reuse rebound
    // the weight DataBuffers, so this prepare must be broad even in steady state.
    // Consumption (flag clear) is owned by performPreReplaySync's broad branch.
    const bool broadPrepare = !frozenOrReplayAtEntry || executeCount_ <= 1
                              || anySegmentNeedsWarmup() || hasVariableInputs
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
      if (externalInputIsVariable_[i] && !externalInputIsPlaceholder_[i] &&
          db->deviceId() != execCtx->deviceId) {
        continue;
      }

      if (broadPrepare || !db->isSpecialActual()) {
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
                 sd::graph::dspBuffer(extArr), extArr->buffer(),
                 static_cast<void*>(extArr->dataBuffer()),
                 extArr->dataBuffer() ? (extArr->dataBuffer()->isPrimaryActual() ? 1 : 0) : -1,
                 extArr->dataBuffer() ? (extArr->dataBuffer()->isSpecialActual() ? 1 : 0) : -1);
        platformDumpExtInputGpuValues(extArr, traceExt, executeCount_, stream);
      }
      // Check if the traced external input shares a buffer with any output slot in the cache
      if (extArr != nullptr && sd::graph::dspBuffer(extArr) != nullptr && outputSlots_ != nullptr) {
        void* extAddr = sd::graph::dspBuffer(extArr);
        int aliasCount = 0;
        for (int si = 0; si < totalOutputSlots_; si++) {
          if (outputSlots_[si] != nullptr && sd::graph::dspBuffer(outputSlots_[si]) == extAddr) {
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
  auto fastPathResult = platformTryFrozenFastPath(
      externalInputs, numExternalInputs, requestedOutputs, numRequestedOutputs, stream);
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
      }
    }
    execCtx->endDiag(executeCount_);
    activeExecCtx_ = nullptr;
    flushDeferredSlotDeletes();
    platformEndGuard.dismiss();
    platformEndExecution(executionStatePtr, stream, planLifecycle_.isInFrozenOrReplayState(), executeCount_);
    return fastPathResult;
  }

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

  // Reset dead-slot flags once per plan execution (not per segment).
  // Dead flags from Switch in one segment must persist to affect ops in later segments.
  if (hasControlFlow_ && slotIsDead_ != nullptr) {
    std::memset(slotIsDead_, 0, sizeof(bool) * slotIsDeadSize_);
  }

  // Timing instrumentation — record start via execution context
  execCtx->t0 = execCtx->now();
  PhaseExecutionStats phaseStats;

  // ── Automatic shape pre-pass ──────────────────────────────────────────
  // On the first execution, run a lean shape-inference-only pass to
  // pre-populate all slot shape caches and allocate output arrays BEFORE
  // any op kernels execute. This eliminates calculateOutputShape calls
  // from the hot execution path; subsequent slot execution or graph capture
  // hits the shape cache and skips redundant shape inference.
  //
  // Slot-by-slot execution needs this pre-pass before its first kernel. Forced
  // Vulkan capture also needs it because Vulkan records immediately instead of
  // running a slot-by-slot warmup; allocating operands here executes no CPU op
  // kernels and preserves the all-hardware capture contract.
  auto modeContract = ModeContract::forMode(graphExecutionMode_);
  const GraphBackendPlanningPolicy backendPlanningPolicy =
      getResolvedGraphBackendPlanningPolicy();
  const bool needsAutomaticShapePrePass =
      planLifecycle_.isSlotBySlot() || modeContract.requiresShapePrePass ||
      backendPlanningPolicy.requiresShapePrePass;
  const bool requiresSuccessfulShapePrePass =
      modeContract.requiresSuccessfulShapePrePass ||
      backendPlanningPolicy.requiresSuccessfulShapePrePass;
  if (!shapePrePassDone_ && needsAutomaticShapePrePass && !modeContract.isShapeInferenceOnly) {
    DSP_DIAG(SHAPE, "AUTO_SHAPE_PREPASS: running shape pre-pass before first execution "
             "(slots=%d extInputs=%d)", numSlots_, numExternalInputs);
    Status prePassStatus = phaseShapeInferenceOnly(
        externalInputs, numExternalInputs, stream,
#if defined(SD_CUDA) || defined(SD_BACKEND_TYPE_CPU)
        // CPU functional execution allocates payloads lazily. Preallocating all
        // inferred outputs defeats last-use reclamation, including large views.
        true
#else
        false
#endif
    );
    if (prePassStatus != Status::OK) {
      if (requiresSuccessfulShapePrePass) {
        DSP_DIAG(SHAPE,
                 "AUTO_SHAPE_PREPASS: required preparation failed status=%s (%d)",
                 dsp::dspStatusName(prePassStatus),
                 static_cast<int>(prePassStatus));
        return prePassStatus;
      }
      // Functional execution can still derive shapes while executing kernels.
      shapePrePassDone_ = true;
      DSP_DIAG(SHAPE,
               "AUTO_SHAPE_PREPASS: failed (status=%s (%d)), falling through to functional execution",
               dsp::dspStatusName(prePassStatus), static_cast<int>(prePassStatus));
    } else {
      shapePrePassDone_ = true;
      if (requiresSuccessfulShapePrePass && !shapePrePassComplete_) {
        DSP_DIAG(SHAPE,
                 "AUTO_SHAPE_PREPASS: required preparation was incomplete");
        std::string prePassError =
            "required shape prepass did not resolve every live slot output";
        if (shapePrePassFirstIncompleteSlot_ >= 0) {
          prePassError += " at slot " +
              std::to_string(shapePrePassFirstIncompleteSlot_) + " (" +
              slots_[shapePrePassFirstIncompleteSlot_].ident.opName + ")";
        }
        if (!shapePrePassIncompleteReason_.empty()) {
          prePassError += ": " + shapePrePassIncompleteReason_;
        }
        sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
            prePassError.c_str());
        sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
            static_cast<int>(Status::KERNEL_FAILURE));
        return Status::KERNEL_FAILURE;
      }
      DSP_DIAG(SHAPE,
               "AUTO_SHAPE_PREPASS: completed (complete=%d)",
               shapePrePassComplete_ ? 1 : 0);
    }
    clearHandledShapePrePassError("AUTO_SHAPE_PREPASS");
  }

  // A backend may require compilation before the first value-producing
  // dispatch. The plan applies that lifecycle uniformly from backend policy.
  // Re-run it after lifecycle invalidation too: a rebound external buffer can
  // leave the plan SHAPES_FROZEN with compilationDone=false, and the old
  // SLOT_BY_SLOT-only gate sent that state directly into compiled replay.
  if (backendPlanningPolicy.precompileBeforeFirstExecution &&
      !backendPlanningPolicy.deferCompilationUntilPlanFreeze &&
      shapePrePassDone_ && !planLifecycle_.compilationDone) {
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
    activeExecCtx_ = nullptr;
    flushDeferredSlotDeletes();
    platformEndGuard.dismiss();
    platformEndExecution(executionStatePtr, stream, planLifecycle_.isInFrozenOrReplayState(), executeCount_);
    return Status::OK;
  }

  // Step 1b: Parallel precompilation of all GPU-compilable segments.
  // Skip the first frozen warmup because shapes are still being populated.
  // phaseCompile() itself checks planLifecycle_.compilationDone and returns immediately if already done.
  if (!planLifecycle_.compilationDone && !execCtx->isFirstFrozenWarmup &&
      !execCtx->forcedSlotBySlot && !ModeContract::forMode(execCtx->graphExecutionMode).isSlotBySlot) {
    phaseCompile(externalInputs, numExternalInputs);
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
  switch (execPhase) {
    case PlanExecutionContext::ExecPhase::WARMUP:
      phaseStatus = phaseWarmup(externalInputs, numExternalInputs, stream, &phaseStats);
      break;
    case PlanExecutionContext::ExecPhase::REPLAY:
      phaseStatus = phaseReplay(externalInputs, numExternalInputs, stream, &phaseStats);
      break;
    case PlanExecutionContext::ExecPhase::SLOT_BY_SLOT:
      phaseStatus = phaseSlotBySlot(externalInputs, numExternalInputs, stream, &phaseStats);
      break;
  }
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
    return phaseStatus;
  }

  execCtx->tSegsDone = execCtx->now();

  platformPostSegmentPoolManagement(execCtx->frozen, execCtx->execCount);

  // ── Consistency assertions: verify slot reuse and replay integrity ───
  // These checks run after every execution to catch lifecycle bugs early.
  if (execCtx->diagVerifyEnabled) {
    int nullSlots = 0, liveSlots = 0, viewSlots = 0;
    int replaySegs = 0, slotBySlotSegsCount = 0, compilationFailedSegs = 0;
    for (int i = 0; i < totalOutputSlots_; i++) {
      if (outputSlots_[i] == nullptr) { nullSlots++; }
      else {
        liveSlots++;
        auto* db = outputSlots_[i]->dataBuffer();
        if (db != nullptr && protectedWeightBuffers_.count(db) > 0) viewSlots++;
      }
    }
    for (const auto& seg : segments_) {
      if ((seg.exec.replayHandle && seg.exec.replayHandle->isReady()) ||
          segmentHasReadyCompositeHandles(seg)) replaySegs++;
      else if (seg.exec.compilationFailed) compilationFailedSegs++;
      else slotBySlotSegsCount++;
    }
    DSP_DIAG(VERIFY, "POST_EXEC exec=%d frozen=%d: slots(live=%d null=%d weightView=%d/%d) "
             "segs(replay=%d sbs=%d capFail=%d/%d) graphReplays=%d slotBySlot=%d",
             executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0,
             liveSlots, nullSlots, viewSlots, totalOutputSlots_,
             replaySegs, slotBySlotSegsCount, compilationFailedSegs, (int)segments_.size(),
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
    const bool resegmented = resegmentForFreeze(true);
    int newSegCount = static_cast<int>(segments_.size());
    execCtx->recordFlow(PlanExecutionContext::FlowEventType::RESEGMENT, oldSegCount, newSegCount);
    planLifecycle_.freezeShapes();
    if (executeCount_ < 1) executeCount_ = 1;

    // A post-warmup rebuild creates fresh GraphSegment records whose execution
    // counters start at zero, even though this execute() just warmed the plan
    // for the current shapes. Restore that readiness before the eager compiler
    // seal; otherwise newly split capture segments are skipped.
    if (resegmented) {
      int restoredWarmupSegments = 0;
      for (auto& seg : segments_) {
        SegmentLifecycle::initSegmentPhase(seg.exec, seg.def.startSlot, seg.def.endSlot);
        seg.exec.executionCount = 1;
        restoredWarmupSegments++;
      }
      DSP_DIAG(COMPILE,
               "AUTO_SEAL: restored warmup readiness after resegment segments=%d",
               restoredWarmupSegments);
    }

    replacePlanFrozenRefsForCurrentState(
        this, "AUTO_SEAL", protectedWeightBuffers_, outputSlots_, totalOutputSlots_,
        frozenProtectedRefBuffers_, frozenOutputRefBuffers_);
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

Status NativeDynamicShapePlan::executeSteadyState(
    NDArray** externalInputs, int numExternalInputs,
    NDArray** requestedOutputs, int numRequestedOutputs,
    void* stream) {

  // Outermost exit publishes and clears the random generator binding; the delegated
  // execute() below nests inside this scope.
  RandomBindingScope randomBindingScope(this);
  requireRandomBindingForExecution();
  noteExecutionEntryRandomState(Environment::getInstance().tritonVerifyKernels());

  // One-shot consolidated state for the native-decode hot path. Tagged with plan=%p
  // so it correlates with the Java-side redispatchForCurrentShapes multi-plan switch
  // (which identifies plans by handle). Without this the native decode is invisible in
  // the log and indistinguishable from the slot-by-slot Java reference path.
  dumpPlanPhaseState("executeSteadyState");

  const GraphBackendExecutionPolicy backendExecutionPolicy =
      getResolvedGraphBackendExecutionPolicy();
  if (ModeContract::forMode(graphExecutionMode_).isSlotBySlot ||
      backendExecutionPolicy.bypassCompiledExecution ||
      hasDynamicSegmentBoundaries_) {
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

  processPendingExternalViewReacquire(externalInputs, numExternalInputs);

  // Precondition check: fall back to full execute() if not in steady state
  const bool opSanityActive =
      Environment::getInstance().dsp().diagnosticsNativeDump() &&
      DspDiagnostics::getInstance().isEnabled(DSP_DIAG_VERIFY);
  // A pinned buffer destroyed since this plan last checked its pins voids the
  // trust this path places in the plan: if the pin was ours, the captures
  // replayed below read freed memory, or an unpinned successor at the same
  // address. execute() finds out and rebinds.
  const bool pinDestroyed =
      g_frozenPinDestructions.load(std::memory_order_acquire) != frozenPinDestructionsSeen_;
  if (!planLifecycle_.isReplaying() || executeCount_ < 4 ||
      backendExecutionPolicy.verifyCompiledExecution || opSanityActive || pinDestroyed) {
    DSP_DIAG(EXECUTE, "[DSP_GATE] FALLBACK execute() — shapesFrozen=%d executeCount=%d planPhase=%s verifyCompiled=%d pinDestroyed=%d",
             (int)planLifecycle_.isShapesFrozen(), (int)executeCount_, planLifecycle_.displayName(),
             (int)backendExecutionPolicy.verifyCompiledExecution, pinDestroyed ? 1 : 0);
    return execute(externalInputs, numExternalInputs,
                   requestedOutputs, numRequestedOutputs, stream);
  }
  DSP_DIAG(EXECUTE, "[DSP_GATE] FAST executeSteadyState() — executeCount=%d planPhase=%s",
           (int)executeCount_, planLifecycle_.displayName());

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

  // Store a persistent copy of external input pointers (see execute() comment)
  lastExternalInputsCopy_.assign(externalInputs, externalInputs + numExternalInputs);
  lastExternalInputs_ = lastExternalInputsCopy_.data();
  lastNumExternalInputs_ = numExternalInputs;
  recordLastExternalInputAddresses(externalInputs, numExternalInputs);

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
  execCtx->segmentsTotal = static_cast<int>(segments_.size());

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
  if (!frozenConstantDetectionDone_ && !planLifecycle_.isSlotBySlot() && executeCount_ >= 1) {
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
  auto result = platformTryFrozenFastPath(
      externalInputs, numExternalInputs, requestedOutputs, numRequestedOutputs, stream);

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
        if (slotIdx < 0 || slotIdx >= totalOutputSlots_ ||
            outputSlots_[slotIdx] == nullptr) {
          sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
              "DSP steady-state output publication rejected");
          DSP_DIAG(EXECUTE,
                   "STEADY_FALLBACK_OUTPUT_UNPUBLISHED: requestedOutput[%d] slot=%d",
                   i, slotIdx);
          return Status::BAD_OUTPUT;
        }
        requestedOutputs[i] = platformGetOutputForDevice0(
            outputSlots_[slotIdx], slotIdx, i);
        if (requestedOutputs[i] == nullptr) {
          sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
              "DSP steady-state output migration returned null");
          return Status::BAD_OUTPUT;
        }
      }
    }

    int callerPopulatedAfter = 0;
    int mappedSlotsLive = 0;
    int mappedPointerMismatches = 0;
    for (int i = 0; i < numRequestedOutputs; i++) {
      NDArray* callerOutput = requestedOutputs != nullptr ? requestedOutputs[i] : nullptr;
      if (callerOutput != nullptr) callerPopulatedAfter++;

      int slotIdx = requestedOutputSlotIndices_ != nullptr ? requestedOutputSlotIndices_[i] : -1;
      NDArray* mappedOutput = (slotIdx >= 0 && slotIdx < totalOutputSlots_)
                                 ? outputSlots_[slotIdx] : nullptr;
      if (mappedOutput != nullptr) {
        mappedSlotsLive++;
        if (callerOutput != mappedOutput) mappedPointerMismatches++;
      }
    }
    DSP_DIAG(EXECUTE,
             "STEADY_FALLBACK_OUTPUTS: plan=%p exec=%d requested=%d "
             "callerBefore=%d callerAfter=%d mappedLive=%d mismatched=%d status=%s (%d)",
             (void*)this, executeCount_, numRequestedOutputs,
             callerPopulatedBefore, callerPopulatedAfter, mappedSlotsLive,
             mappedPointerMismatches, dsp::dspStatusName(result),
             static_cast<int>(result));
  } else if (result == Status::OK) {
    usedFrozenFastPath = true;
  }

  if (result == Status::OK && kvScatterConfigured_) {
    result = executeKvScatterPostExec(stream);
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

std::string NativeDynamicShapePlan::getSegmentCompilationAudit(int segIdx) const {
  if (segIdx < 0 || segIdx >= static_cast<int>(segments_.size())) return "{}";
  auto& seg = segments_[segIdx];
  std::ostringstream ss;
  ss << "{\"segmentIdx\":" << segIdx
     << ",\"startSlot\":" << seg.def.startSlot
     << ",\"endSlot\":" << seg.def.endSlot
     << ",\"compiledByBackend\":\"" << seg.exec.compiledByBackend << "\""
     << ",\"capturable\":" << (seg.def.isCapturable ? "true" : "false")
     << ",\"compilationFailed\":" << (seg.exec.compilationFailed ? "true" : "false")
     << ",\"executionCount\":" << seg.exec.executionCount
     << ",\"operations\":[";
  for (size_t auditIndex = 0; auditIndex < seg.compilationAudit.size(); ++auditIndex) {
    const auto& entry = seg.compilationAudit[auditIndex];
    if (auditIndex > 0) ss << ",";
    ss << "{\"slotIndex\":" << entry.slotIndex
       << ",\"opName\":\"" << entry.opName << "\""
       << ",\"wasCompiled\":" << (entry.wasCompiled ? "true" : "false")
       << ",\"isNativeHandled\":" << (entry.isNativeHandled ? "true" : "false")
       << ",\"reason\":\"" << entry.reason << "\"}";
  }
  ss << "]}";
  return ss.str();
}

void NativeDynamicShapePlan::setBackendPriority(const std::vector<std::string>& priority) {
  backendPriority_ = priority;
  // Reset cached backends so new priority takes effect
  graphBackendCandidatesBuilt_ = false;
  graphBackendCandidates_.clear();
}

// ─── Memory management ─────────────────────────────────────────────────────

// Retired slot/view wrappers are drained at plan-execution boundaries by
// flushDeferredSlotDeletes(); never delete them during slot traversal.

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

  // ── Staging buffer cleanup (only if staging existed before) ────────────────
  // If staging buffers exist, the CUDA graph was captured reading from staging
  // addresses. The staging buffer for the newly-variable input may not exist
  // yet (it was a weight before). Pre-allocate it so ensureAndSyncStagingBuffers
  // can D2D-copy into it before the next replay.
  if (effectiveExternals_ != nullptr || placeholderStagingBuffers_ != nullptr) {
    // Clear stale staging address records so frozenFastPath CHECK 3 doesn't
    // compare new staging addresses against old (potentially freed) ones.
    prevStagingAddresses_.clear();
  }

  // Pre-allocate staging buffer for the marked input so getStagingBufferAddress()
  // returns non-zero immediately after markVariable (before the plan re-enters
  // composite replay where ensureAndSyncStagingBuffers normally allocates).
  // Built from the execute-time record, never the borrowed NDArray*: the caller may
  // have freed that array since the last execute (a decode session closing its
  // position/embedding inputs, then starting the next session on the same plan).
  // With no record, staging is allocated later by ensureAndSyncStagingBuffers from
  // the current execute's array (normal path).
  // A device-managed input is never staged: ensureAndSyncStagingBuffers passes its
  // live buffer through, so a staging copy would only duplicate its storage (a whole
  // KV cache per KV input) and report an address the graph never reads.
  const ExternalInputRecord* record = lastExternalInputRecord(extIdx);
  if (record != nullptr && isDeviceManagedExternalAddress(extIdx, record->residentDeviceAddress)) {
    DSP_DIAG(EXECUTE, "markExternalInputVariable: ext[%d] is device-managed; no staging "
             "pre-allocation (its live buffer is passed through)", extIdx);
  } else if (record != nullptr) {
    if (placeholderStagingBuffers_ == nullptr) {
      placeholderStagingBuffers_ = new NDArray*[numExternalInputs_]();
      effectiveExternals_ = new NDArray*[numExternalInputs_]();
    }
    if (placeholderStagingBuffers_[extIdx] == nullptr) {
      placeholderStagingBuffers_[extIdx] = createStagingFromRecord(*record);
    }
  }

  // Re-detect frozen constants since the variable set changed — ops that
  // were frozen because their transitive inputs appeared constant may now
  // depend on a variable external.
  frozenConstantDetectionDone_ = false;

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
  // freeze-time FusionPass above. In either case, publish the source NDArray in
  // the output slot now, while replacement is legal, so SHAPES_FROZEN starts
  // with the same wrapper/DataBuffer identity that executeSlot will reuse.
  int boundInPlaceAliases = 0;
  int disabledInPlaceAliases = 0;
  for (int stepIdx = 0; stepIdx < numSlots_; stepIdx++) {
    NativeSlot& slot = slots_[stepIdx];
    if (!slot.isInPlaceFused() || slot.wiring.numOutputs < 1) continue;

    const int sourceSlotIdx = slot.inPlaceSourceSlot();
    const int outputSlotIdx = slot.wiring.outputSlotIndices[0];
    const int producerStep =
        dsp::findProducingStepForOutputSlot(slots_, numSlots_, sourceSlotIdx);
    NDArray* alias =
        sourceSlotIdx >= 0 && sourceSlotIdx < totalOutputSlots_
            ? outputSlots_[sourceSlotIdx]
            : nullptr;
    NDArray* existing =
        outputSlotIdx >= 0 && outputSlotIdx < totalOutputSlots_
            ? outputSlots_[outputSlotIdx]
            : nullptr;
    const LongType* expectedShape =
        !slot.shapeCache.cachedOutputShapes.empty()
            ? slot.shapeCache.cachedOutputShapes[0]
            : (existing != nullptr && existing->hasValidShapeInfo()
                   ? existing->shapeInfo()
                   : nullptr);
    const bool stableOwnedSource =
        sourceSlotIdx >= 0 && outputSlotIdx >= 0 &&
        outputSlotIdx < totalOutputSlots_ && producerStep >= 0 &&
        !slots_[producerStep].aliasesInput() &&
        !slots_[producerStep].frozenConstantSlot() &&
        alias != nullptr && alias->dataBuffer() != nullptr &&
        protectedWeightBuffers_.count(alias->dataBuffer()) == 0;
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
          "FREEZE_IN_PLACE_DISABLED: slot %d (%s) sourceSlotIdx=%d "
          "outputSlotIdx=%d producerStep=%d stable=%d compatible=%d",
          stepIdx, slot.ident.opName.c_str(), sourceSlotIdx, outputSlotIdx,
          producerStep, stableOwnedSource ? 1 : 0, compatible ? 1 : 0);
      continue;
    }

    writeOutputSlot(outputSlotIdx, alias, "freeze-in-place-alias");
    boundInPlaceAliases++;
    DSP_DIAG(
        FUSION,
        "FREEZE_IN_PLACE_ALIAS: slot %d (%s) sourceSlotIdx=%d "
        "outputSlotIdx=%d array=%p db=%p",
        stepIdx, slot.ident.opName.c_str(), sourceSlotIdx, outputSlotIdx,
        (void*)alias, (void*)alias->dataBuffer());
  }
  if (boundInPlaceAliases > 0 || disabledInPlaceAliases > 0) {
    DSP_DIAG(FUSION,
             "freeze in-place aliases: bound=%d disabled=%d",
             boundInPlaceAliases, disabledInPlaceAliases);
  }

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
  resegmentForFreeze(true);
  disableFusedChainsAcrossSegmentBoundaries(
      slots_, numSlots_, segments_, "freeze-fusion");

  // Reset segment execution state for freeze.
  for (auto& seg : segments_) {
    seg.exec.resetForWarmup();
    seg.exec.markArgsStale();
    // compilationFailed is managed by lifecycle (markFailed/reset) — not reset here
  }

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

  return Status::OK;
}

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
  if (shapeOnlyWarmupRequested &&
      warmupBackendPolicy.requiresSuccessfulShapePrePass &&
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
  for (int i = 0; i < numSlots_; i++) {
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
  // Execute all segments slot-by-slot to populate shapes
  int segIdx = 0;
  for (auto& segment : segments_) {
    DSP_DIAG(EXECUTE, "phaseWarmup: seg[%d] slots=[%d-%d] capturable=%d starting...",
             segIdx, segment.def.startSlot, segment.def.endSlot,
             static_cast<int>(segment.def.isCapturable));
    if (!platformBindSegmentDevice(segment)) {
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
      return migrationStatus;
    }

    SegmentLifecycle::initSegmentPhase(segment.exec, segment.def.startSlot, segment.def.endSlot);

    auto tSegStart = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};
    auto status = executeSegmentSlotBySlot(segment, externalInputs, numExternalInputs, stream);
    DSP_DIAG(EXECUTE,
             "phaseWarmup: seg[%d] slots=[%d-%d] completed status=%s (%d)",
             segIdx, segment.def.startSlot, segment.def.endSlot,
             dsp::dspStatusName(status), static_cast<int>(status));
    segIdx++;
    if (status != Status::OK) {
      platformCleanupMigratedInputs();
      platformRestoreSegmentDevice();
      return status;
    }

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
        if (!isSmallIntegralControlArray(srcArr)) continue;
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
  if (!colorMap_.isIncremental() && slotLiveness_ != nullptr &&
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
    for (int stepIdx = 0; stepIdx < numSlots_; stepIdx++) {
      const NativeSlot& slot = slots_[stepIdx];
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
    DSP_DIAG(MEMORY,
             "phaseWarmup: coloring protected slots requested=%zu structuralAliases=%zu "
             "viewCapableOutputsNarrowed=%zu total=%zu",
             requestedProtectedCount,
             coloringProtectedSlots.size() - requestedProtectedCount,
             viewCapableOutputsNarrowed,
             coloringProtectedSlots.size());

    try {
      colorMap_.compute(*slotLiveness_, outputSlots_, totalOutputSlots_,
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
      this, "phaseWarmup", protectedWeightBuffers_, outputSlots_, totalOutputSlots_,
      frozenProtectedRefBuffers_, frozenOutputRefBuffers_);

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
    const GraphBackendRequest unresolvedRequest = makeGraphBackendRequest();
    const auto& unresolvedCandidates = getGraphBackendCandidates();
    for (auto& seg : segments_) {
      if (seg.def.selectedBackend != SelectedBackend::GRAPH_BACKEND ||
          !seg.def.isCapturable || seg.def.allFrozenConstants) {
        continue;
      }
      if (seg.resolvedGraphBackend == nullptr) {
        const auto admitted = GraphBackendResolver::resolveSegment(
            unresolvedRequest, unresolvedCandidates, slots_, seg.def.startSlot,
            seg.def.endSlot, seg.resolvedGraphBackend);

        // Compiler backends deliberately admit only the ranges they can lower.
        // On a platform with an integrated recorder, a range rejected by every
        // compiler is not a lowering failure: it is a DEVICE_REPLAY range. Make
        // that decision before sealing so replay never discovers it mid-loop.
        // If a backend admitted the range but failed to lower it, retain the
        // fail-closed contract below — that is a genuine compiler defect.
        if (admitted.empty() && modeContract.usesGraphCapture) {
          DSP_DIAG(COMPILE,
                   "phaseCompile: seg[%d-%d] admitted by no compiler; "
                   "publishing DEVICE_REPLAY before compilation seal",
                   seg.def.startSlot, seg.def.endSlot);
          seg.def.selectedBackend = SelectedBackend::DEVICE_REPLAY;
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
        if (lowering.prerequisiteBlocked() && modeContract.usesGraphCapture) {
          // A backend admitted the range but its compile prerequisites are
          // not ready yet (e.g. a JIT backend that needs one executed pass
          // to seed its shape caches). In a capture mode the integrated
          // recorder can execute this range natively, so — exactly like the
          // admitted-empty branch above — this is a DEVICE_REPLAY range, not
          // a lowering defect. Non-capture compiler-required modes keep the
          // fail-closed contract.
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
        unresolvedDetail << " admitted=";
        if (admitted.empty()) {
          unresolvedDetail << "none";
        } else {
          for (size_t i = 0; i < admitted.size(); ++i) {
            if (i != 0) unresolvedDetail << ",";
            unresolvedDetail << admitted[i]->name();
          }
        }
        unresolvedDetail << " outcome=" << segmentExecOutcomeName(seg.exec.outcome);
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
  // precompilePlan can execute identity/control-flow/in-place paths before
  // execute() has populated the persistent external-wrapper snapshot. Publish
  // the current borrowed wrappers first so warmup never enrolls caller arrays
  // in planOwnedArrays_.
  lastExternalInputsCopy_.clear();
  if (externalInputs != nullptr && numExternalInputs > 0) {
    lastExternalInputsCopy_.assign(externalInputs, externalInputs + numExternalInputs);
  }
  lastExternalInputs_ = lastExternalInputsCopy_.empty()
                            ? nullptr : lastExternalInputsCopy_.data();
  lastNumExternalInputs_ = numExternalInputs;
  recordLastExternalInputAddresses(externalInputs, numExternalInputs);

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

  // Apply any backend-requested shape preparation before freeze. The backend
  // supplies policy only; the plan owns one generic inference lifecycle.
  const GraphBackendPlanningPolicy precompileBackendPolicy =
      getResolvedGraphBackendPlanningPolicy();
  if (precompileBackendPolicy.requiresShapePrePass &&
      planLifecycle_.isSlotBySlot() && !shapePrePassDone_) {
    DSP_DIAG(SHAPE, "precompilePlan: backend shape-only prepass BEGIN");
    auto shapeStatus = phaseShapeInferenceOnly(
        externalInputs, numExternalInputs, stream,
#if defined(SD_CUDA)
        true
#else
        false
#endif
    );
    if (shapeStatus == Status::OK) {
      shapePrePassDone_ = true;
      if (precompileBackendPolicy.requiresSuccessfulShapePrePass &&
          !shapePrePassComplete_) {
        DSP_DIAG(SHAPE,
                 "precompilePlan: required backend shape-only prepass was incomplete");
        sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
            "required backend shape prepass did not resolve every live slot output");
        sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
            static_cast<int>(Status::KERNEL_FAILURE));
        return Status::KERNEL_FAILURE;
      }
      DSP_DIAG(SHAPE,
               "precompilePlan: backend shape-only prepass completed (complete=%d)",
               shapePrePassComplete_ ? 1 : 0);
    } else {
      DSP_DIAG(
          SHAPE,
          "precompilePlan: backend shape-only prepass failed status=%s (%d)",
          dsp::dspStatusName(shapeStatus), static_cast<int>(shapeStatus));
      if (precompileBackendPolicy.requiresSuccessfulShapePrePass) {
        return shapeStatus;
      }
    }
    clearHandledShapePrePassError("precompilePlan");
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
  // Device backends with an ordered execution stream (a CUDA stream, or the
  // Vulkan per-device queue whose capture barriers order earlier reads before
  // later writes) color the first slot-by-slot pass. CPU has no execution
  // stream, so reuseWarmup/recordWarmup would decline every slot there.
#if defined(SD_CUDA) || defined(SD_VULKAN)
  if (executeCount_ != 0 ||
      (!planLifecycle_.isSlotBySlot() && !planLifecycle_.isShapesFrozen()) ||
      tl_graphExecutionActive || dspGetReplayActive() || hasControlFlow_ ||
      colorMap_.isComputed()) return;
  if (slotLiveness_ == nullptr) {
    // Java's serialized-plan path predates SlotLivenessData. Reconstruct from
    // the loaded wiring rather than changing the on-disk format or trusting
    // release schedules that may not encode all requested-output lifetimes.
    auto* liveness = new SlotLivenessData();
    liveness->totalOutputSlots = totalOutputSlots_;
    liveness->producerStep = new int[totalOutputSlots_];
    liveness->lastConsumerStep = new int[totalOutputSlots_];
    std::fill(liveness->producerStep, liveness->producerStep + totalOutputSlots_, -1);
    std::fill(liveness->lastConsumerStep, liveness->lastConsumerStep + totalOutputSlots_, -1);
    for (int step = 0; step < numSlots_; ++step) {
      const auto& wiring = slots_[step].wiring;
      for (int o = 0; o < wiring.numOutputs; ++o) {
        int si = wiring.outputSlotIndices[o];
        if (si >= 0 && si < totalOutputSlots_) liveness->producerStep[si] = step;
      }
      for (int i = 0; i < wiring.numInputs; ++i) {
        int si = wiring.inputSourceIndices[i];
        if (si >= 0 && si < totalOutputSlots_) liveness->lastConsumerStep[si] = step;
      }
    }
    for (int i = 0; i < numRequestedOutputs_; ++i) {
      int si = requestedOutputSlotIndices_[i];
      if (si >= 0 && si < totalOutputSlots_) liveness->lastConsumerStep[si] = numSlots_;
    }
    slotLiveness_ = liveness;
  }
  std::vector<bool> eligible(totalOutputSlots_, false);
  int eligibleWriters = 0, alreadyAllocated = 0, maxSized = 0;
  for (int step = 0; step < numSlots_; ++step) {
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
    if (!slot.isFullyWriting() || slot.needsPrezero() || slot.isIdentityOp() ||
        slot.isInPlaceFused() ||
        (!viewCapableProducer && slot.hasValueDependentShape()) ||
        slot.flags.isDynamicShape || slot.fusedChain.isFusedChainHead || slot.fusedChain.isFusedChainTail ||
        slot.flags.ltEpilogueType != 0) continue;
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
          slotLiveness_->producerStep[si] == step &&
          slotLiveness_->lastConsumerStep[si] >= step) {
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
    const bool viewOnly = slot.isViewCapableOp() && !slot.isIdentityOp() && !slot.isInPlaceFused();
    for (int i = viewOnly ? 1 : 0; i < slot.wiring.numInputs; ++i) {
      int si = slot.wiring.inputSourceIndices[i];
      if (si >= 0 && si < totalOutputSlots_) eligible[si] = false;
    }
    if (!slot.isViewCapableOp()) {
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
    if (escapes[si] || producer < 0 || producer >= numSlots_ || last < 0 || last >= numSlots_ ||
        readers.empty()) {
      DSP_DIAG(MEMORY, "WARMUP_COLOR_READER_REJECT: slot=%d producer=%d last=%d readers=%zu escapes=%d",
               si, producer, last, readers.size(), escapes[si] ? 1 : 0);
      eligible[si] = false; continue;
    }
    for (int reader : readers) {
      if (slots_[reader].targetDeviceId != slots_[producer].targetDeviceId) { eligible[si] = false; break; }
    }
    if (eligible[si] && readers.back() > last) ++aliasCovered;
  }
  DSP_DIAG(MEMORY, "WARMUP_COLOR_ELIGIBILITY: slots=%d beforeAliases=%lld beforeReaders=%lld final=%lld "
           "aliasCovered=%d", totalOutputSlots_, static_cast<long long>(eligibleBeforeAliases),
           static_cast<long long>(eligibleBeforeReaders),
           static_cast<long long>(std::count(eligible.begin(), eligible.end(), true)), aliasCovered);
  colorMap_.beginWarmup(*slotLiveness_, eligible, std::move(storageReaders), std::move(aliasSource));
#endif
}

std::vector<bool> NativeDynamicShapePlan::warmupAncestors(int stepIdx) const {
  std::vector<bool> ancestors(numSlots_, false);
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
  std::vector<std::string> incompleteReasons(numSlots_);

  // Thread-local scratch vectors to avoid per-slot heap allocation.
  static thread_local std::vector<NDArray*> siInputs;
  static thread_local std::vector<const LongType*> siOutputShapes;

  for (int stepIdx = 0; stepIdx < numSlots_; stepIdx++) {
    NativeSlot& slot = slots_[stepIdx];

    // ── Fused chain tails produce no independent output — skip ───────────
    if (slot.fusedChain.isFusedChainTail && !slot.fusedChain.isFusedChainHead) {
      continue;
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
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        if (siInputs[i] != nullptr) {
          hasAnyInput = true;
        } else {
          int srcIdx = slot.wiring.inputSourceIndices[i];
          if (srcIdx >= 0) {
            // A null from an internal slot source means an upstream data-dependent
            // (or otherwise un-inferrable) op was skipped — propagate the skip.
            hasNullInternalInput = true;
          } else {
            // A null from an external source means the caller did not provide this
            // input.  The null-padded _fastpath_in[i] would make INPUT_VARIABLE(i)
            // return nullptr, and any op that dereferences it crashes (see case 3).
            hasNullExternalInput = true;
          }
        }
      }
      if (!hasAnyInput) {
        incompleteReasons[stepIdx] = "all wired inputs are null";
        DSP_DIAG(SHAPE, "SHAPE_INFER_ONLY: slot %d (%s) has %d inputs but all are null — skipping",
                 stepIdx, slot.ident.opName.c_str(), slot.wiring.numInputs);
        continue;
      }
      if (hasNullInternalInput) {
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

    // Value-dependent shapes may read only bounded integral controls whose
    // values have real provenance: either the caller supplied the array, or a
    // preceding bounded control producer materialized it in this pass. Merely
    // allocated internal placeholders are never trusted. Dynamic-size outputs
    // (Where 1-arg, Unique, NMS, etc.) still require functional execution.
    if (slot.hasValueDependentShape()) {
      bool canInferFromMaterializedControls =
          slot.flags.outputShapeDependsOnInputValues &&
          !slot.hasDynamicOutputSize();
      bool foundControl = false;
      int unresolvedSource = -1;
      for (int i = 0;
           i < slot.wiring.numInputs && canInferFromMaterializedControls; i++) {
        if (!isSmallIntegralControlArray(siInputs[i])) continue;
        foundControl = true;
        const int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx >= 0 &&
            (srcIdx >= totalOutputSlots_ ||
             materializedControlOutputs[srcIdx] == 0)) {
          unresolvedSource = srcIdx;
          canInferFromMaterializedControls = false;
        }
      }
      canInferFromMaterializedControls =
          canInferFromMaterializedControls && foundControl;
      if (!canInferFromMaterializedControls) {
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

    // ── Step 2: Build context with op arguments (for calculateOutputShape) ─
    Context ctx(stepIdx);
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (siInputs[i] != nullptr) ctx.setInputArray(i, siInputs[i]);
    }
    // Ensure block.width() returns the full input count even when some inputs
    // are null (optional inputs like KV cache). Ops use block.width() to detect
    // optional inputs, so the count must match the op's declared input count.
    if (ctx.fastpath_in().size() < static_cast<size_t>(slot.wiring.numInputs)) {
      ctx.fastpath_in().resize(slot.wiring.numInputs, nullptr);
    }
    if (slot.args.numIArgs > 0) ctx.setIArguments(slot.args.iArgs, slot.args.numIArgs);
    if (slot.args.numTArgs > 0) ctx.setTArguments(slot.args.tArgs, slot.args.numTArgs);
    if (slot.args.numBArgs > 0) ctx.setBArguments(slot.args.bArgs, slot.args.numBArgs);
    if (slot.args.numDArgs > 0) ctx.setDArguments(slot.args.dArgs, slot.args.numDArgs);
    ctx.getSArguments()->clear();
    if (slot.args.numSArgs > 0) {
      ctx.getSArguments()->insert(ctx.getSArguments()->end(),
                                   slot.args.sArgs, slot.args.sArgs + slot.args.numSArgs);
    }
    // Legacy reduce/broadcast ops read reduction dims from block.getAxis().
    if (legacyOpReadsAxisFromIArgs(slot.legacy.legacyOpType)) {
      ctx.getAxis()->clear();
      for (int i = 0; i < slot.args.numIArgs; i++) {
        ctx.getAxis()->emplace_back(static_cast<sd::LongType>(slot.args.iArgs[i]));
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
    if (!slot.shapeCache.staticOutputShapeInfos.empty()) {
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
      // storage and therefore requires ARRAY_IS_VIEW in the cached shape.
      // Every other output owns its buffer and must not inherit an input view's strides.
      auto cached = i == 0 && slot.isViewCapableOp()
                        ? shapeHelper.bufferForShapeInfoWithView(shapeToCache)->primary()
                        : sd::ops::ownedOutputShapeInfo(shapeToCache);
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

      // Reuse existing array if shape already matches
      NDArray* existing = outputSlots_[slotIdx];
      if (existing != nullptr && existing->hasValidShapeInfo()) {
        if (shape::equalsSoft(existing->shapeInfo(), siOutputShapes[i]) &&
            ArrayOptions::dataType(existing->shapeInfo()) ==
                ArrayOptions::dataType(siOutputShapes[i])) {
          continue;  // Shape matches — no reallocation needed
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

      // Publish an owned placeholder for downstream shape inference. A
      // view-capable op's cached output shape intentionally carries
      // ARRAY_IS_VIEW, but this prepass placeholder owns a newly allocated
      // DataBuffer. Passing the view-marked shape to NDArray makes its
      // destructor treat that owned buffer as borrowed storage, leaking one
      // full set of view-output placeholders every plan warmup. Keep the
      // cached/runtime shape view-marked, and clear only the ownership bit on
      // the allocation shape.
      const LongType* allocationShape = siOutputShapes[i];
      if (i == 0 && slot.isViewCapableOp() &&
          shape::isViewConst(siOutputShapes[i])) {
        LongType* ownedShape =
            ShapeBuilders::copyShapeInfo(siOutputShapes[i], true, nullptr);
        ArrayOptions::unsetPropertyBit(ownedShape, ARRAY_IS_VIEW);
        allocationShape =
            ConstantShapeHelper::getInstance().createFromExisting(ownedShape);
        delete[] ownedShape;
      }
      const auto outputType = ArrayOptions::dataType(allocationShape);
      const auto outputLength = shape::length(allocationShape);
      const bool boundedIntegralControl =
          (outputType == INT32 || outputType == INT64 || outputType == BOOL) &&
          outputLength > 0 && outputLength <= 32;
      const bool allocatePayload =
          !metadataOnlyOutputs || boundedIntegralControl;

      // Device placement is already part of the serialized slot contract. Tiny
      // controls and explicit shape-only outputs allocate on their target device.
      // Automatic CUDA preparation publishes metadata-only wrappers for all large
      // tensors so shape propagation cannot consume both GPUs before the first
      // functional slot has executed and liveness reuse can begin.
      const int allocationDevice = slot.targetDeviceId;
      NDArray* outArr = nullptr;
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
        outArr = allocatePayload
                     ? new NDArray(const_cast<LongType*>(allocationShape), true)
                     : new NDArray(nullptr,
                                   const_cast<LongType*>(allocationShape),
                                   LaunchContext::defaultContext(), false, 0);
      }
      outputSlots_[slotIdx] = outArr;
      planOwnedArrays_.insert(outArr);
      DSP_DIAG(SHAPE, "SHAPE_PRE_PASS_ALLOC: slot %d (%s) outSlotIdx=%d device=%d payload=%d dtype=%s shape=%s",
               stepIdx, slot.ident.opName.c_str(), slotIdx,
               allocationDevice,
               allocatePayload ? 1 : 0,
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
      const int headOutputSlotIdx = slot.wiring.outputSlotIndices[0];
      const int lastChainIdx = slot.fusedChain.fusedChainLength - 1;
      const int lastSlotIdx = slot.fusedChain.fusedChainSlots[lastChainIdx];
      if (headOutputSlotIdx >= 0 && headOutputSlotIdx < totalOutputSlots_ &&
          lastSlotIdx >= 0 && lastSlotIdx < numSlots_ && lastSlotIdx != stepIdx) {
        const NativeSlot& tailSlot = slots_[lastSlotIdx];
        if (tailSlot.wiring.numOutputs > 0) {
          const int tailOutputSlotIdx = tailSlot.wiring.outputSlotIndices[0];
          if (tailOutputSlotIdx >= 0 && tailOutputSlotIdx < totalOutputSlots_ &&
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
    }

    // Materialize only a closed, bounded shape-control subgraph. This is not a
    // numeric model warmup: every output must be a tiny integral tensor, the op
    // must be deterministic and fully writing, and every value-bearing internal
    // input must already have materialized provenance. Shape-only producers such
    // as shape_of/rank/size may inspect arbitrary tensor metadata, never payloads.
    bool allOutputsAreBoundedControls =
        slot.wiring.numOutputs > 0 &&
        numShapeOutputs >= slot.wiring.numOutputs;
    for (int o = 0; o < slot.wiring.numOutputs && allOutputsAreBoundedControls; o++) {
      const int outputSlot = slot.wiring.outputSlotIndices[o];
      allOutputsAreBoundedControls =
          outputSlot >= 0 && outputSlot < totalOutputSlots_ &&
          isSmallIntegralControlArray(outputSlots_[outputSlot]);
    }

    const bool metadataOnlyProducer =
        slot.hasOpTrait(sd::ops::OP_TRAIT_SHAPE_ONLY_OUTPUT) &&
        !slot.isDataDependent() &&
        !slot.flags.outputShapeDependsOnInputValues;
    bool closedTinyControlTransform = true;
    for (int i = 0;
         i < slot.wiring.numInputs && closedTinyControlTransform; i++) {
      if (!isSmallIntegralControlArray(siInputs[i])) {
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

    const bool canMaterializeControl =
        allOutputsAreBoundedControls && slot.isFullyWriting() &&
        !slot.aliasesInput() && !slot.hasDynamicOutputSize() &&
        !slot.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL) &&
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
        if (incompleteReasons[stepIdx].empty()) {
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
                 incompleteReasons[stepIdx].c_str());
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
            !isSmallIntegralControlArray(materialized)) {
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
                 incompleteReasons[stepIdx].c_str());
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
    if (!incompleteReasons[stepIdx].empty()) {
      complete = false;
      firstIncompleteSlot = stepIdx;
      break;
    }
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
        incompleteReasons[firstIncompleteSlot].empty()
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
                              tl_graphExecutionActive, tl_dspReplayActive);
#endif
  // Mixed-precision matmuls cast into this segment's own slots: a captured graph
  // bakes their addresses, so no other segment may re-cast or migrate them.
  MmulHelper::CastCacheScopeGuard castScope(this, seg.def.startSlot);
  usedGraph = false;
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

  // ── 1. Frozen constants — skip entirely ─────────────────────────────────
  if (seg.def.allFrozenConstants && !planLifecycle_.isSlotBySlot()) {
    seg.exec.executionCount++;
    DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                 "FROZEN_CONST_SKIP: seg[%d-%d] all %d slots are frozen constants — skipping",
                 seg.def.startSlot, seg.def.endSlot,
                 seg.def.endSlot - seg.def.startSlot + 1);
    return Status::OK;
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

    auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_);
    if (execCtx != nullptr) {
      execCtx->execTarget = ExecTarget::SBS_ON_LC_STREAM;
    }
    DspStagingSyncResult syncResult =
        performPreReplaySync(externalArrays, numExt, stream, "terminal_sbs");
    // Zero external inputs: NOT_REQUIRED hands back the caller's null array.
    if (!syncResult.ok() ||
        (numExt > 0 && syncResult.effectiveExternals == nullptr)) {
      DSP_DIAG(EXECUTE,
               "dispatchSegment: terminal SBS input preparation failed status=%d cudaError=%d",
               static_cast<int>(syncResult.status), syncResult.cudaError);
      recordPlanFailureIfMissing(
          Status::KERNEL_FAILURE,
          "terminal slot-by-slot input preparation failed for segment [" +
              std::to_string(seg.def.startSlot) + "-" +
              std::to_string(seg.def.endSlot) + "]: syncStatus=" +
              std::to_string(static_cast<int>(syncResult.status)) +
              ", deviceError=" + std::to_string(syncResult.cudaError));
      return Status::KERNEL_FAILURE;
    }
    externalArrays = syncResult.effectiveExternals;

    SyncOverride terminalSync(*this, "terminal_outcome_sbs");
    return executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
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
    return platformExecuteSegmentWithBackends(
        seg, externalArrays, numExt, stream, usedGraph);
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
        return platformExecuteSegmentWithBackends(
            seg, externalArrays, numExt, stream, usedGraph);
      }

      SyncOverride oomSync(*this, "oom_deferred_sbs");
      return executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
    }
  }

  // ── 5. PENDING — still building (warmup/compile/capture) ───────────────
  // Note: EMULATED_REPLAY is handled above in step 1b, before terminal outcomes.

  if (platformShouldUseGraph(seg)) {
    return platformExecuteSegmentWithBackends(
        seg, externalArrays, numExt, stream, usedGraph);
  }

  // Slot-by-slot fallback — SyncOverride for warmup sync. Backends that require
  // complete lowering may still execute backend-owned native ranges, but an
  // unresolved plan segment must never escape through this top-level path.
  const bool strictGraphFallbackViolation =
      !modeContract.allowsFallback &&
      planLifecycle_.isInFrozenOrReplayState() && seg.def.isCapturable &&
      !isTerminalOutcome(seg.exec.outcome);
  if (completeLoweringRequired || strictGraphFallbackViolation) {
    return rejectUnloweredExecution(
        completeLoweringRequired ? "no_backend_admitted_segment"
                                 : "strict_graph_mode_fallback");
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

  using Clock = std::chrono::high_resolution_clock;

  for (size_t segIdx = 0; segIdx < segments_.size(); segIdx++) {
    auto& segment = segments_[segIdx];
    if (!platformBindSegmentDevice(segment)) {
      recordPlanFailureIfMissing(
          Status::KERNEL_FAILURE,
          "phaseReplay could not bind segment [" +
              std::to_string(segment.def.startSlot) + "-" +
              std::to_string(segment.def.endSlot) + "] to its target device");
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
      return migrationStatus;
    }

    auto tSegStart = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};
    bool segUsedGraph = false;
    int segSlots = segment.def.endSlot - segment.def.startSlot + 1;

    // Consolidated dispatch — single entry point for all segment execution.
    Status dispatchStatus = Status::OK;
    try {
      dispatchStatus = dispatchSegment(segment, externalInputs, numExternalInputs,
                                       stream, segUsedGraph);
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
        return failure;
      }
    }

    if (dispatchStatus != Status::OK) {
      platformCleanupMigratedInputs();
      platformRestoreSegmentDevice();
      return dispatchStatus;
    }

    if (executionTimingEnabled_) {
      auto segUs = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - tSegStart).count();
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
        replacePlanFrozenRefsForCurrentState(
            this, "phaseReplayCaptureRehome", protectedWeightBuffers_, outputSlots_,
            totalOutputSlots_, frozenProtectedRefBuffers_, frozenOutputRefBuffers_);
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

    // ── Control flow loop-back across segments ──────────────────────────
    // NextIteration sets cfLoopBackStep_ to the target Merge step. After
    // the last segment containing a NextIteration for this loop executes,
    // we jump back to the segment containing that Merge.
    if (cfLoopBackStep_ >= 0) {
      // Check if there are more NextIteration segments ahead that belong
      // to the same loop (they target Merges near cfLoopBackStep_). We
      // must let ALL NextIterations execute before jumping back.
      bool moreNextItersAhead = false;
      for (size_t ahead = segIdx + 1; ahead < segments_.size(); ahead++) {
        auto& aheadSeg = segments_[ahead];
        for (int s = aheadSeg.def.startSlot; s <= aheadSeg.def.endSlot; s++) {
          if (slots_[s].cf.controlFlowType == CF_NEXT_ITERATION
              && slots_[s].cf.loopBackTarget >= 0) {
            moreNextItersAhead = true;
            break;
          }
        }
        if (moreNextItersAhead) break;
      }

      if (!moreNextItersAhead) {
        // All NextIterations have fired. Handle loop-back.
        cfLoopIterations++;
        if (cfLoopIterations >= MAX_LOOP_ITERATIONS) {
          DSP_DIAG(EXECUTE, "loop iteration limit (%d) reached at cfLoopBackStep_=%d",
                   MAX_LOOP_ITERATIONS, cfLoopBackStep_);
          return Status::VALIDATION;
        }

        int earliestMerge = cfLoopBackStep_;
        // Find the last NextIteration step to determine loop body range
        int lastNextIter = segment.def.endSlot;
        for (int s = numSlots_ - 1; s >= earliestMerge; s--) {
          if (slots_[s].cf.controlFlowType == CF_NEXT_ITERATION
              && slots_[s].cf.loopBackTarget >= 0) {
            lastNextIter = s;
            break;
          }
        }

        // Clear dead flags for the full loop body range so body ops re-execute
        if (slotIsDead_) {
          for (int s = earliestMerge; s <= lastNextIter && s < numSlots_; s++) {
            NativeSlot& bodySlot = slots_[s];
            for (int oi = 0; oi < bodySlot.wiring.numOutputs; oi++) {
              int si = bodySlot.wiring.outputSlotIndices[oi];
              if (si >= 0 && si < slotIsDeadSize_) slotIsDead_[si] = false;
            }
          }

          // Mark Enter outputs dead for ALL Merges in this loop so each
          // Merge picks the NextIteration value instead of the Enter value.
          for (int s = earliestMerge; s <= lastNextIter; s++) {
            if (slots_[s].cf.controlFlowType == CF_MERGE && slots_[s].wiring.numInputs >= 2) {
              int enterSrcIdx = slots_[s].wiring.inputSourceIndices[0];
              if (enterSrcIdx >= 0 && enterSrcIdx < slotIsDeadSize_) {
                slotIsDead_[enterSrcIdx] = true;
              }
            }
          }
        }

        // Find the segment containing the earliest Merge and jump back
        cfLoopBackStep_ = -1;
        for (size_t si = 0; si < segments_.size(); si++) {
          if (earliestMerge >= segments_[si].def.startSlot
              && earliestMerge <= segments_[si].def.endSlot) {
            segIdx = si - 1; // will be incremented by for-loop
            break;
          }
        }
        continue; // restart from target segment
      }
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
    SegmentLifecycle::invalidateSegmentCaptures(this, segment, reason);
    segment.exec.executionCount = 0;
    ++invalidated;
  }
  return invalidated;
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
  // NOTE: the retained lastExternalInputs_ records are intentionally KEPT across
  // borrower switches — live records feed staging pre-allocation for legitimate
  // reacquires (wholesale clearing here regressed mixed-gaps capture). Staging
  // pre-allocation after execute() (markExternalInputVariable, JNI device writes)
  // reads lastExternalInputRecords_, copied while the arrays were live; probing a
  // dead NDArray, hasValidShapeInfo() included, is itself a use-after-free.
  DSP_DIAG(EXECUTE,
           "NEW_BORROWER: queued external-fed view validation plan=%p phase=%s execCount=%d",
           (void*)this, planLifecycle_.displayName(), executeCount_);
}

void NativeDynamicShapePlan::processPendingExternalViewReacquire(NDArray** externalInputs, int numExternalInputs) {
  if (!externalViewReacquirePending_) return;
  externalViewReacquirePending_ = false;
  if (slots_ == nullptr || outputSlots_ == nullptr) return;

  // Flush deferred slot deletes from prior executes/teardowns before the
  // writeOutputSlot calls below push new entries. deferredSlotDeletes_ is
  // thread-local and outlives any single plan; entries left by a previous
  // session (e.g. a plan torn down without a following execute on that plan)
  // are freed-but-pending pointers whose memory the allocator may already
  // have recycled for this plan's arrays. This runs in the execute preamble,
  // so nothing on this thread is mid-execution — the flush is safe here for
  // the same reason it is safe at platformEndExecution.
  flushDeferredSlotDeletes();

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
    if (array->ownsDataBuffer() && !array->isView()) {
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
  auto releaseFrozenRefsForTeardown = [&]() {
    if (frozenRefsReleasedForTeardown) return;
    frozenRefsReleasedForTeardown = true;
    releasePlanFrozenRefsForTeardown(this, "releaseGpuIntermediates", hadFrozenRefsOnEntry,
                                     frozenProtectedRefBuffers_, frozenOutputRefBuffers_,
                                     &protectedWeightBuffers_);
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
      (arr->ownsDataBuffer() ? warmupOwners : warmupBorrowers).push_back(arr);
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
    planOwnedArrays_.clear();
  }
  // If there were no output slots, protected external refs still need to be
  // dropped before platformMigrateWeightsAndClearCaches() replaces pointers.
  releaseFrozenRefsForTeardown();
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
  lastExternalInputRecords_.clear();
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
  return base != nullptr
      ? static_cast<void*>(static_cast<int8_t*>(base) + array->offset() * array->sizeOfT())
      : nullptr;
}

// Records the ext-input addresses while the caller's arrays are guaranteed live (the
// duration of the JNI call). Address queries read these records later and must NOT
// dereference the stored NDArray*: callers pass fresh inputs each step and free the old
// ones (query-time deref = UAF: garbage magic number → DataBuffer integrity-check throw).
// Raw db pointers only — no specialBuffer() self-heal side effects at record time.
void NativeDynamicShapePlan::recordLastExternalInputAddresses(NDArray** externalInputs,
                                                              int numExternalInputs) {
  const int count = externalInputs != nullptr && numExternalInputs > 0 ? numExternalInputs : 0;
  lastExternalInputAddrs_.resize(count);
  lastExternalInputDeviceAddrs_.resize(count);
  lastExternalInputRecords_.assign(count, ExternalInputRecord{});
  for (int e = 0; e < count; e++) {
    NDArray* array = externalInputs[e];
    void* address = nullptr;
    if (array != nullptr && array->dataBuffer() != nullptr) {
      address = array->dataBuffer()->special();
      if (address == nullptr) address = array->dataBuffer()->primary();
    }
    lastExternalInputAddrs_[e] = reinterpret_cast<long long>(address);
    lastExternalInputDeviceAddrs_[e] = deviceAddressWithoutMigration(array);

    if (array == nullptr || array->dataBuffer() == nullptr || !array->hasValidShapeInfo() ||
        array->isEmpty()) {
      continue;
    }
    auto& record = lastExternalInputRecords_[e];
    const sd::LongType* shapeInfo = array->shapeInfo();
    const int rank = shape::rank(shapeInfo);
    record.lengthInBytes = array->dataBuffer()->getLenInBytes();
    record.dataType = array->dataType();
    record.order = array->ordering();
    record.offset = array->offset();
    record.shape.assign(shape::shapeOf(shapeInfo), shape::shapeOf(shapeInfo) + rank);
    record.shapeInfo.assign(shapeInfo, shapeInfo + shape::shapeInfoLength(shapeInfo));
    record.residentDeviceAddress = residentDeviceAddress(array);
    record.valid = true;
  }
}

NDArray* NativeDynamicShapePlan::createStagingFromRecord(const ExternalInputRecord& record) const {
  // Writable state is checked against the complete source storage contract,
  // including singleton strides, padding and offset, on the next execution.
  auto* storage = new DataBuffer(record.lengthInBytes, record.dataType, nullptr, false);
  NDArray* staging = nullptr;
  try {
    staging = new NDArray(storage, record.order, record.shape, record.dataType,
                          LaunchContext::defaultContext(), true, false, record.offset);
    staging->setShapeInfo(const_cast<sd::LongType*>(record.shapeInfo.data()));
  } catch (...) {
    if (staging != nullptr) delete staging;
    else delete storage;
    throw;
  }
  return staging;
}

bool NativeDynamicShapePlan::isDeviceManagedExternalInput(int extIdx, NDArray* input) const {
  if (extIdx >= 0 && extIdx < static_cast<int>(externalInputIsVariable_.size()) &&
      extIdx < static_cast<int>(externalInputIsPlaceholder_.size()) &&
      externalInputIsVariable_[extIdx] && !externalInputIsPlaceholder_[extIdx]) {
    return true;
  }
  if (input == nullptr || input->isEmpty() || input->dataBuffer() == nullptr) return false;
  // Classification must inspect resident addresses without synchronizing or
  // migrating inputs belonging to another segment's device.
  return isDeviceManagedExternalAddress(-1, residentDeviceAddress(input));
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
  DspThreadState scatterState(scatterStream, scatterStream, tl_graphExecutionActive, tl_dspReplayActive);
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

// ─── Freeze-time resegmentation ──────────────────────────────────────────────
//
// After shapes freeze, existing CUDA graph handles from warmup captures are
// invalid (pointer addresses may have changed). This cleans up GPU resources
// and rebuilds segments so fresh captures can occur with frozen shapes.

bool NativeDynamicShapePlan::resegmentForFreeze(bool allowCaptureMemoryBudget) {
  const ModeContract modeContract = ModeContract::forMode(graphExecutionMode_);
  const bool useCaptureMemoryBudget = allowCaptureMemoryBudget &&
      modeContract.usesGraphCapture && !modeContract.requiresCompilation;
  const bool mergeSegments = Environment::getInstance().dspFreezeMergeSegments();
  if (!mergeSegments && !useCaptureMemoryBudget) return false;
  int oldSegCount = static_cast<int>(segments_.size());
  if (oldSegCount <= 1 && !useCaptureMemoryBudget) return false;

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

// ─── Graph segmentation for GPU graph capture ───────────────────────────────

void NativeDynamicShapePlan::refreshDynamicSegmentBoundaryAnalysis() {
  hasDynamicSegmentBoundaries_ = false;
  for (auto& segment : segments_) {
    segment.def.hasDynamicBoundaryInputs =
        dsp::segmentHasDynamicCrossSegmentInput(segment, slots_, numSlots_);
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
  // (the INTERLEAVED_HOST_ONLY audit already treats frozenConstantSlot() as
  // transparent — see slotIsTransparentHostOnlyForGraphCoverage in
  // NativeDynamicShapePlan_cudagraph.cu), so excluding it here would only
  // cost a needless live gap, not fix a bug.
  const std::vector<bool> dynOutputSizeTainted =
      dsp::computeDynamicOutputSizeTaintedSlots(slots_, numSlots_, totalOutputSlots_);
  auto isDynOutputSizeExcluded = [&](int idx) {
    return dynOutputSizeTainted[idx] && !slots_[idx].frozenConstantSlot();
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
  const auto& segmentBackendCandidates = getGraphBackendCandidates();
  auto resolveSlotCandidates = [&](int slotIndex) {
    return capabilityPartitioning
               ? GraphBackendResolver::resolveSlot(
                     segmentBackendRequest, segmentBackendCandidates, slots_,
                     slotIndex)
               : std::vector<GraphBackend*>{};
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
  const bool useCompilerTopologyEligibility = modeContract.requiresCompilation;
  auto isSlotBackendEligible = [&](const NativeSlot& slot,
                                   const std::vector<GraphBackend*>& candidates) {
    const bool genericEligible = useCompilerTopologyEligibility
        ? slot.isCompilerBackendEligible()
        : slot.isCapturable();
    return genericEligible &&
           (!segmentBackendPolicy.requiresCaptureSafeNativeRanges || slot.isCapturable()) &&
           (!capabilityPartitioning || !candidates.empty());
  };

  auto currentSlotCandidates = resolveSlotCandidates(0);
  GraphSegment current;
  current.def.startSlot = 0;
  current.def.isCapturable =
      isSlotBackendEligible(slots_[0], currentSlotCandidates) &&
      !isDynOutputSizeExcluded(0);
  currentSegmentBytes = estimateSlotOutputBytes(0);

  for (int i = 1; i < numSlots_; i++) {
    auto thisSlotCandidates = resolveSlotCandidates(i);
    bool thisCapturable =
        isSlotBackendEligible(slots_[i], thisSlotCandidates) &&
        !isDynOutputSizeExcluded(i);
    const bool capabilityBoundary =
        capabilityPartitioning && thisSlotCandidates != currentSlotCandidates;
    bool deviceChange = (slots_[i].targetDeviceId != slots_[i - 1].targetDeviceId);
    int currentSize = i - current.def.startSlot;
    const bool rangeCapabilityBoundary =
        capabilityPartitioning && current.def.isCapturable && thisCapturable &&
        currentSize > 0 &&
        GraphBackendResolver::resolveSegment(
            segmentBackendRequest, segmentBackendCandidates, slots_,
            current.def.startSlot, i).empty();
    if (rangeCapabilityBoundary) {
      DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                   "backend capability boundary before slot %d: "
                   "range[%d-%d] has no admitted lowering chain",
                   i, current.def.startSlot, i);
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

    if (thisCapturable != current.def.isCapturable || capabilityBoundary ||
        rangeCapabilityBoundary || deviceChange || sizeLimit || matmulBreak ||
        cpuTraitBreak || memoryBudgetExceeded) {
      // End current segment
      current.def.endSlot = i - 1;
      segments_.push_back(std::move(current));

      // Start new segment with this slot's bytes
      current = GraphSegment();
      current.def.startSlot = i;
      current.def.isCapturable = thisCapturable;
      currentSlotCandidates = std::move(thisSlotCandidates);
      currentSegmentBytes = slotBytes;
    } else {
      // Accumulate this slot's output bytes into the current segment
      currentSegmentBytes += slotBytes;
    }
  }

  // Finalize last segment
  current.def.endSlot = numSlots_ - 1;
  segments_.push_back(std::move(current));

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
    const bool graphBackendAdmitted =
        seg.def.isCapturable &&
        !GraphBackendResolver::resolveSegment(
             segmentBackendRequest, segmentBackendCandidates, slots_,
             seg.def.startSlot, seg.def.endSlot).empty();
    const bool compilerPlacement =
        modeContract.requiresCompilation || modeContract.needsJitBackend;
    if (!compilerPlacement) {
      // Recorder-only modes (CUDA_GRAPHS, Vulkan, etc.) do not require a
      // GraphBackend candidate; platformResolveBackend owns their placement.
      seg.def.selectedBackend =
          resolveBackendForSegment(seg.def.isCapturable);
    } else if (!graphBackendAdmitted && modeContract.allowsFallback) {
      // Placement is decided before execution: graph candidates have already
      // rejected this range, so its third-tier owner is explicit replay/live
      // plan execution. No backend execution failure is involved.
      seg.def.selectedBackend = SelectedBackend::EMULATED_REPLAY;
    } else if (!graphBackendAdmitted && modeContract.requiresCompilation) {
      // Preserve strict mode semantics: dispatch reaches the graph lane and
      // reports the missing required lowering instead of silently selecting SBS.
      seg.def.selectedBackend = SelectedBackend::GRAPH_BACKEND;
    } else {
      seg.def.selectedBackend = resolveBackendForSegment(graphBackendAdmitted);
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
      const bool backendMergeWithinCapability =
          !capabilityPartitioning ||
          resolveSlotCandidates(prev.def.endSlot) ==
              resolveSlotCandidates(seg.def.startSlot);
      // Candidate-set equality is necessary but not sufficient: a backend can
      // admit each slot independently while explicitly rejecting their combined
      // range (for example, a quantized matrix island with fixed boundaries).
      // The profitability pass must never undo that backend-owned range contract.
      const bool backendMergeRangeAdmitted =
          !capabilityPartitioning || !prev.def.isCapturable ||
          !seg.def.isCapturable ||
          !GraphBackendResolver::resolveSegment(
               segmentBackendRequest, segmentBackendCandidates, slots_,
               prev.def.startSlot, seg.def.endSlot).empty();
      // A segment executes on its start slot's device, which is why the build
      // loop above splits on every device change. Absorbing a small segment
      // placed on another device would run its slots on the wrong device and
      // make their preallocated buffers look like cross-device migration
      // sources that were never written.
      const bool mergeSameDevice =
          slots_[prev.def.endSlot].targetDeviceId ==
          slots_[seg.def.startSlot].targetDeviceId;

      if (isSmallTransparent && !merged.empty() &&
          backendMergeWithinBound && backendMergeWithinCapability &&
          backendMergeRangeAdmitted && mergeSameDevice) {
        // Absorb into preceding segment
        DSP_DIAG(FUSION,
                 "segmentMerge VERDICT=merged segA=[%d-%d] segB=[%d-%d] size=%d reason=small-transparent",
                 prev.def.startSlot, prev.def.endSlot,
                 seg.def.startSlot, seg.def.endSlot, sz);
        prev.def.endSlot = seg.def.endSlot;
        // Preserve hasValueDepOps
        if (seg.def.hasValueDepOps) prev.def.hasValueDepOps = true;
        DSP_DIAG(SEGMENT, "Merged small transparent segment [%d-%d] (%d slots) into [%d-%d]",
                 seg.def.startSlot, seg.def.endSlot, sz,
                 prev.def.startSlot, prev.def.endSlot);
      } else {
        const char* rejectReason =
            (isSmallTransparent && !mergeSameDevice) ? "device-boundary" :
            (isSmallTransparent && backendSegmentBound &&
             !backendMergeWithinBound) ? "backend-size-bound" :
            (isSmallTransparent && capabilityPartitioning &&
             !backendMergeWithinCapability) ? "backend-capability-boundary" :
            (isSmallTransparent && capabilityPartitioning &&
             !backendMergeRangeAdmitted) ? "backend-range-rejected" :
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
      segments_ = std::move(merged);
    }
  }
  disableFusedChainsAcrossSegmentBoundaries(
      slots_, numSlots_, segments_, "segment-build");
  refreshDynamicSegmentBoundaryAnalysis();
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

// ─── CPU Graph compilation audit and validation ─────────────────────────────

bool NativeDynamicShapePlan::validateCompiledGraphBackend(int segmentIndex) const {
  if (lastCompilationAudit_.empty()) return true;  // No audit data = no validation

  bool allOpsCompiled = true;

  for (const auto& entry : lastCompilationAudit_) {
    if (!entry.wasCompiled) {
      allOpsCompiled = false;
      const GraphBackend* backend =
          segmentIndex >= 0 && segmentIndex < static_cast<int>(segments_.size())
              ? segments_[segmentIndex].resolvedGraphBackend
              : nullptr;
      const char* backendName = backend != nullptr ? backend->name() : "unknown";
      DSP_DIAG(COMPILE,
               "GRAPH BACKEND VALIDATION FAILURE: slot %d (%s) was NOT compiled by %s backend: %s",
               entry.slotIndex, entry.opName.c_str(), backendName,
               entry.reason.c_str());
    }
  }

  return allOpsCompiled;
}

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
  if (extIdx < 0 || extIdx >= numExternalInputs_) return -1;
  // Lazily allocate staging buffers if ensureAndSyncStagingBuffers hasn't run yet
  // (plan may still be in warmup when JNI write is called after initial output())
  if (placeholderStagingBuffers_ == nullptr) {
    if (lastExternalInputRecord(extIdx) == nullptr) return -1;
    placeholderStagingBuffers_ = new NDArray*[numExternalInputs_]();
    effectiveExternals_ = new NDArray*[numExternalInputs_]();
  }
  if (placeholderStagingBuffers_[extIdx] == nullptr) {
    // From the execute-time record: the borrowed NDArray* may be freed by now.
    const ExternalInputRecord* record = lastExternalInputRecord(extIdx);
    if (record == nullptr) return -2;
    std::vector<sd::LongType> stagingShape = record->shape;
    placeholderStagingBuffers_[extIdx] = new NDArray(
        record->order, stagingShape, record->dataType, LaunchContext::defaultContext());
  }
  NDArray* staging = placeholderStagingBuffers_[extIdx];
  if (staging == nullptr || sd::graph::dspBuffer(staging) == nullptr) return -2;
  int err = sd::graph::dspMemcpyH2DAsync(sd::graph::dspBuffer(staging), srcHost,
                                         static_cast<size_t>(numBytes), nullptr);
  if (err != 0) return -3;
  // Warmup execution reads the caller's ext array directly, not staging, so
  // it must see these bytes too. The array recorded by the previous execute()
  // is borrowed and may be freed by now: owe the bytes to the next execute(),
  // which writes them while its inputs are live.
  queuePendingExternalDeviceWrite(extIdx, srcHost, numBytes);
  // Mark staging as JNI-written so ensureAndSyncStagingBuffers skips D2D overwrite
  // and the ext-input prepare skips the host upload that would overwrite it.
  if (static_cast<int>(deviceWritePending_.size()) <= extIdx)
    deviceWritePending_.resize(numExternalInputs_, false);
  deviceWritePending_[extIdx] = true;
  return 0;
}

int NativeDynamicShapePlan::writeDeviceBufferOnExplicitStream(int extIdx, void* srcHost, long long numBytes, void* stream) {
  if (extIdx < 0 || extIdx >= numExternalInputs_) return -1;
  // Lazily allocate staging buffers if ensureAndSyncStagingBuffers hasn't run yet
  if (placeholderStagingBuffers_ == nullptr) {
    if (lastExternalInputRecord(extIdx) == nullptr) return -1;
    placeholderStagingBuffers_ = new NDArray*[numExternalInputs_]();
    effectiveExternals_ = new NDArray*[numExternalInputs_]();
  }
  if (placeholderStagingBuffers_[extIdx] == nullptr) {
    // From the execute-time record: the borrowed NDArray* may be freed by now.
    const ExternalInputRecord* record = lastExternalInputRecord(extIdx);
    if (record == nullptr) return -2;
    std::vector<sd::LongType> stagingShape = record->shape;
    placeholderStagingBuffers_[extIdx] = new NDArray(
        record->order, stagingShape, record->dataType, LaunchContext::defaultContext());
  }
  NDArray* staging = placeholderStagingBuffers_[extIdx];
  if (staging == nullptr || sd::graph::dspBuffer(staging) == nullptr) return -2;
  int err = sd::graph::dspMemcpyH2DAsync(sd::graph::dspBuffer(staging), srcHost,
                                         static_cast<size_t>(numBytes), stream);
  if (err != 0) return -3;
  // Warmup reads the caller's ext array: applied by the next execute() (see
  // writeDeviceBufferOnDefaultStream; the recorded array is borrowed).
  queuePendingExternalDeviceWrite(extIdx, srcHost, numBytes);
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
