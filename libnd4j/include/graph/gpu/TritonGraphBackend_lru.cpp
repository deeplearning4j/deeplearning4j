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
// Shared module cache + ModuleResidencyCache implementation.
//
// One loaded Triton driver module per (device, disk-cache key): every
// CompiledKernel whose kernel content hashes to the same key shares it
// through a SharedModule (see TritonGraphBackend.h). The LRU unloads unpinned
// shared modules via cuModuleUnload -- orphans (no segment holds them) first,
// then the least recently used -- while the per-device bytes exceed
// env.triton().moduleResidencyBudgetBytes(). An evicted module a segment still
// holds reloads from the (atomic) disk cache on its next launch.
//
// This file deliberately stays a .cpp (no NVCC required) — all CUDA driver
// calls go through TritonTargetDispatch::loadModule / unloadModule, which is
// already compiled as plain C++.
//

#include <config.h>

#if HAVE_TRITON

#include <graph/DspDiagnostics.h>
#include <graph/gpu/CapturedModuleRegistry.h>
#include <graph/gpu/TritonGraphBackend.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/gpu/DspCudaDispatch.h>
#include <graph/gpu/TritonCudaDriverDispatch.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <system/common.h>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

TritonGraphBackend::ModuleResidencyLease::~ModuleResidencyLease() {
  if (!reserved_) return;
  bool unpinned = false;
  {
    std::lock_guard<std::mutex> lock(backend_.loadedKernelsMtx_);
    for (const auto& m : modules_) {
      assert(m->residencyLeases > 0);
      if (--m->residencyLeases == 0) unpinned = true;
    }
  }
  // Use the existing release epoch: the next launch sweeps, never mid-capture.
  if (unpinned) modreg::unpinEpoch().fetch_add(1, std::memory_order_release);
}

void TritonGraphBackend::reserveModuleResidency(ModuleResidencyLease& lease,
    const std::vector<SharedModulePtr>& modules) {
  if (&lease.backend_ != this || lease.reserved_)
    THROW_EXCEPTION("Triton module residency lease reused or bound to another backend");
  // Complete all allocations before changing counts. Hold SharedModule references
  // even if the compile cache is invalidated while the disk binary is reloaded.
  std::unordered_set<const SharedModule*> seen;
  for (const auto& m : modules) {
    if (m && seen.insert(m.get()).second) lease.modules_.push_back(m);
  }
  std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
  for (const auto& m : lease.modules_) ++m->residencyLeases;
  lease.reserved_ = true;  // the whole set becomes non-evictable in one critical section
}

// ─── LRU touch ──────────────────────────────────────────────────────────────
// Lock-free fast path: bump lruTickCounter_ atomically and store it on the
// shared module. A stale tick is harmless — eviction picks the lowest tick,
// not the exact lowest, and a module that races between update and eviction
// is still a recently-used module.
void TritonGraphBackend::touchModule(CompiledKernel* k) {
  if (k == nullptr || !k->module) return;
  k->module->lruTick.store(lruTickCounter_.fetch_add(1, std::memory_order_relaxed),
                           std::memory_order_relaxed);
}

size_t TritonGraphBackend::getResidentModuleBytes(int deviceId) const {
  if (deviceId < 0 || deviceId >= kMaxTritonDevices) return 0;
  std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
  return residentModuleBytes_[deviceId];
}

size_t TritonGraphBackend::getPinnedModuleBytes(int deviceId) const {
  if (deviceId < 0 || deviceId >= kMaxTritonDevices) return 0;
  std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
  size_t pinned = 0;
  for (const auto& entry : sharedModules_[deviceId]) {
    const SharedModule* m = entry.second.get();
    void* mod = m->gpuModule.load(std::memory_order_acquire);
    if (mod != nullptr && (m->residencyLeases > 0 || modreg::handleRefCount(mod) > 0))
      pinned += m->moduleBytes;
  }
  return pinned;
}

std::string TritonGraphBackend::getResidentModuleKeys(int deviceId) const {
  if (deviceId < 0 || deviceId >= kMaxTritonDevices) return std::string();
  std::vector<std::string> lines;
  {
    std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
    for (const auto& entry : sharedModules_[deviceId]) {
      const SharedModule* m = entry.second.get();
      void* mod = m->gpuModule.load(std::memory_order_acquire);
      if (mod == nullptr) continue;  // evicted: not resident
      lines.push_back(m->key + " pinned=" +
          (m->residencyLeases > 0 || modreg::handleRefCount(mod) > 0 ? "1" : "0"));
    }
  }
  std::sort(lines.begin(), lines.end());
  std::string out;
  for (const auto& line : lines) {
    out += line;
    out += '\n';
  }
  return out;
}

// ─── Shared-module lookup ───────────────────────────────────────────────────
// Only resident shareable modules are served; the reference is taken under
// loadedKernelsMtx_, so an orphan the eviction sweep is looking at cannot gain
// a holder behind its back.
//
// A hit must enforce the residency budget exactly like a fresh load/reload
// does (parity with VulkanPipelineCache::acquire(), whose publish() lambda
// runs enforceBudgetLocked() and the warn check on every resolution, hits
// included): a budget tightened with setTritonModuleResidencyBudgetBytes()
// in between only ever takes effect on the next module touch, and a resident
// shared module served purely from the table without this call is a touch
// the LRU and the pinned-over-budget latch never see. Without it, a module
// whose content was already resident (reused by hash across plans/segments,
// e.g. an equivalent graph recompiled after an earlier one was destroyed)
// never drives eviction or the pinned-over-budget counter again, no matter
// how small the budget is set afterward.
TritonGraphBackend::SharedModulePtr TritonGraphBackend::acquireSharedModule(
    int deviceId, const std::string& key) {
  if (deviceId < 0 || deviceId >= kMaxTritonDevices || key.empty()) return nullptr;
  SharedModulePtr hit;
  {
    std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
    auto it = sharedModules_[deviceId].find(key);
    if (it == sharedModules_[deviceId].end()) return nullptr;
    const SharedModulePtr& m = it->second;
    if (!m->shareable || m->gpuModule.load(std::memory_order_acquire) == nullptr) return nullptr;
    m->lruTick.store(lruTickCounter_.fetch_add(1, std::memory_order_relaxed),
                     std::memory_order_relaxed);
    hit = m;
  }
  sd::Environment::getInstance().triton().recordModuleSharedHit();
  // Same post-lock call the install/reload paths make: evicts other unpinned
  // modules if this hit left the device over budget (this module is the
  // `dontEvict` so the hit being returned to the caller can never be its own
  // victim), then runs the warn-threshold check. Never evicts/reloads `hit`
  // itself.
  afterModuleLoaded(deviceId, hit.get());
  return hit;
}

// ─── Install a freshly loaded module ────────────────────────────────────────
// Every loaded module is tracked whatever the budget is at load time: a
// module loaded while the budget was unlimited must still be evictable after
// the budget is lowered. Its bytes are added exactly once, here (or in
// reloadSharedModule), never per segment that later shares it.
TritonGraphBackend::SharedModulePtr TritonGraphBackend::installSharedModule(
    int deviceId, const std::string& key, const std::string& kernelName, bool shareable,
    void* gpuModule, void* kernelFunction, const TritonCompiledBinary& binary) {
  if (gpuModule == nullptr || kernelFunction == nullptr) return nullptr;
  if (deviceId < 0 || deviceId >= kMaxTritonDevices) return nullptr;
  const bool tableShareable = shareable && !key.empty();

  SharedModulePtr installed;
  void* duplicate = nullptr;
  {
    std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
    auto& table = sharedModules_[deviceId];
    // Non-shareable modules get a key no lookup can match, so they are never
    // served to another kernel but are still tracked and evictable.
    const std::string tableKey =
        tableShareable ? key : key + "#private#" + std::to_string(++privateModuleSerial_);
    auto it = table.find(tableKey);
    if (it != table.end() && it->second->gpuModule.load(std::memory_order_acquire) != nullptr) {
      // A concurrent compile of the same content installed first: share its
      // module and unload ours (after the lock) instead of counting two.
      duplicate = gpuModule;
      installed = it->second;
    } else {
      if (it == table.end()) {
        auto fresh = std::make_shared<SharedModule>();
        fresh->key = key;
        fresh->deviceId = deviceId;
        fresh->shareable = tableShareable;
        it = table.emplace(tableKey, std::move(fresh)).first;
      }
      // A new entry, or an entry whose module was evicted while a segment
      // still held it (refilled in place, so that segment sees it too).
      SharedModule* m = it->second.get();
      m->kernelName = kernelName;
      m->moduleBytes = binary.size;
      m->numWarps = binary.numWarps;
      m->sharedMemBytes = binary.sharedMemBytes;
      m->globalScratchBytes = binary.globalScratchBytes;
      m->globalScratchAlignment = binary.globalScratchAlignment;
      m->threadsPerWarp = binary.threadsPerWarp;
      if (binary.data != nullptr && binary.size > 0) {
        m->hostBinary.assign(static_cast<const char*>(binary.data), binary.size);
      } else {
        m->hostBinary.clear();
      }
      m->hostBinaryTarget = binary.target;
      m->hostBinaryArch = binary.targetArch;
      m->kernelFunction.store(kernelFunction, std::memory_order_release);
      m->gpuModule.store(gpuModule, std::memory_order_release);
      residentModuleBytes_[deviceId] += m->moduleBytes;
      installed = it->second;
    }
    installed->lruTick.store(lruTickCounter_.fetch_add(1, std::memory_order_relaxed),
                             std::memory_order_relaxed);
  }

  if (duplicate != nullptr) {
    TritonTargetDispatch::unloadModule(duplicate);
    return installed;
  }
  recordModuleAlloc(deviceId, binary.size);
  afterModuleLoaded(deviceId, installed.get());
  return installed;
}

void TritonGraphBackend::afterModuleLoaded(int deviceId, const SharedModule* loaded) {
  const int64_t budget =
      sd::Environment::getInstance().triton().moduleResidencyBudgetBytes();
  const int64_t warnBytes =
      sd::Environment::getInstance().triton().moduleResidencyWarnBytes();

  if (budget > 0) evictIfOverBudget(deviceId, loaded);

  // ── Optional warn threshold ──
  // Fires independently of the residency budget (meaningful with eviction
  // disabled too). The shared latch fires once per device per warn epoch so
  // repeated loads do not spam stdout; clearing the fire counter re-arms it.
  if (warnBytes > 0) {
    residencyWarn_.check("TritonGraphBackend", deviceId,
                         static_cast<int64_t>(getResidentModuleBytes(deviceId)), budget,
                         kTritonResidencyRemedy);
  }
}

// ─── Accounting invariant ───────────────────────────────────────────────────
// Resident bytes must always equal the sum over the loaded table entries,
// each counted once: bytes counted for a module the table does not hold is an
// accounting bug or a leak, never a state to tolerate.
void TritonGraphBackend::assertResidencyAccountingLocked(int deviceId) const {
#ifndef NDEBUG
  size_t trackedBytes = 0;
  size_t loadedEntries = 0;
  for (const auto& entry : sharedModules_[deviceId]) {
    const SharedModule* m = entry.second.get();
    if (m->gpuModule.load(std::memory_order_acquire) == nullptr) continue;
    trackedBytes += m->moduleBytes;
    ++loadedEntries;
  }
  if (trackedBytes != residentModuleBytes_[deviceId]) {
    sd_printf("TritonGraphBackend: module residency accounting violated on device %d: "
              "resident=%zu bytes, loaded shared modules sum=%zu bytes over %zu modules "
              "(%zu table entries)\n",
              deviceId, residentModuleBytes_[deviceId], trackedBytes, loadedEntries,
              sharedModules_[deviceId].size());
    DSP_DIAG(MEMORY, "MODULE_RESIDENCY_ACCOUNTING_VIOLATION device=%d resident=%zu tracked=%zu "
             "loaded=%zu entries=%zu",
             deviceId, residentModuleBytes_[deviceId], trackedBytes, loadedEntries,
             sharedModules_[deviceId].size());
    assert(false && "Triton module residency bytes != sum of loaded shared modules");
  }
#else
  (void)deviceId;
#endif
}

// ─── LRU eviction sweep ─────────────────────────────────────────────────────
// While the device's resident module bytes (residentModuleBytes_, the sum over
// the loaded shared modules -- never the arg-table/scratch footprint, which is
// not evictable) exceed the budget, unload one shared module: an ORPHAN (no
// segment holds it; use_count() == 1 under the lock) before any module a live
// segment still uses, and among those the lowest lruTick. Skips dontEvict so
// a module that just got loaded does not immediately evict itself, and skips
// every module PINNED by a live captured CUDA graph: its CapturedModuleRegistry
// handle refcount is > 0 (every capture that bakes the CUfunction into a graph
// node retains once for its replay handle, and that handle's destruction
// releases it), so unloading it here would leave the replay a dangling
// function. Only a count of 0 is evictable. An evicted orphan's entry is
// erased; an evicted module a segment holds keeps its entry (metadata) and
// reloads from the disk cache on that segment's next launch. Lock order is
// loadedKernelsMtx_ -> registry mutex; the registry mutex is a leaf and is
// never held while taking loadedKernelsMtx_.
// When only pinned modules remain over budget, the shared pinned-over-budget
// warning fires once per device per warn epoch (same latch as Vulkan).
void TritonGraphBackend::evictIfOverBudget(int deviceId, const SharedModule* dontEvict) {
  if (deviceId < 0 || deviceId >= kMaxTritonDevices) return;
  const int64_t budget =
      sd::Environment::getInstance().triton().moduleResidencyBudgetBytes();
  if (budget <= 0) return;

  std::unique_lock<std::mutex> lock(loadedKernelsMtx_);
  auto& table = sharedModules_[deviceId];

  auto& knobs = sd::Environment::getInstance().triton();
  int evicted = 0;
  size_t bytesFreed = 0;
  bool pinnedOverBudget = false;
  while (true) {
    assertResidencyAccountingLocked(deviceId);
    if (static_cast<int64_t>(residentModuleBytes_[deviceId]) <= budget) break;

    // Over budget implies a loaded entry: the bytes ARE the table's bytes.
    SharedModule* victim = nullptr;
    std::string victimKey;
    bool victimOrphan = false;
    uint64_t victimTick = std::numeric_limits<uint64_t>::max();
    for (const auto& entry : table) {
      SharedModule* m = entry.second.get();
      if (m == dontEvict) continue;
      // A pre-capture set or an in-flight handle snapshot reserves residency
      // before any graph node exists. Compile refs alone remain evictable.
      if (m->residencyLeases > 0) continue;
      void* mod = m->gpuModule.load(std::memory_order_acquire);
      if (mod == nullptr) continue;
      // Pinned while any live captured graph's handle holds the module.
      if (modreg::handleRefCount(mod) > 0) continue;
      const bool orphan = entry.second.use_count() == 1;
      const uint64_t tick = m->lruTick.load(std::memory_order_relaxed);
      const bool better = victim == nullptr || (orphan && !victimOrphan) ||
                          (orphan == victimOrphan && tick < victimTick);
      if (better) {
        victim = m;
        victimKey = entry.first;
        victimOrphan = orphan;
        victimTick = tick;
      }
    }
    if (victim == nullptr) {  // nothing evictable left
      pinnedOverBudget = true;
      break;
    }

    void* victimModule = victim->gpuModule.load(std::memory_order_acquire);
    // Confirm the victim is still unpinned atomically with respect to the
    // registry: a capture may have retained it since the scan above. A false
    // return means it is pinned now; the next scan skips it.
    if (!modreg::releaseForEviction(victimModule)) continue;

    const size_t victimBytes = victim->moduleBytes;
    // Null the handles *before* releasing the lock so a concurrent launch
    // observes the eviction and reloads (reloadSharedModule).
    victim->gpuModule.store(nullptr, std::memory_order_release);
    victim->kernelFunction.store(nullptr, std::memory_order_release);
    residentModuleBytes_[deviceId] -= victimBytes;
    recordModuleFree(deviceId, victimBytes);
    // No segment holds an orphan, so nothing can reload it: drop the entry
    // (the last reference; `victim` is not used past this point).
    if (victimOrphan) table.erase(victimKey);

    // Drop the lock briefly so the actual cuModuleUnload (which serializes on
    // the CUDA driver loadModuleMtx inside TritonTargetDispatch) does not
    // hold our LRU mutex.  Re-acquire after.
    lock.unlock();
    TritonTargetDispatch::unloadModule(victimModule);
    lock.lock();

    ++evicted;
    bytesFreed += victimBytes;
    knobs.recordModuleEviction(static_cast<int64_t>(victimBytes));
  }

  // Entries evicted while a segment held them, whose last segment has since
  // dropped them, carry nothing a later lookup could use (lookups only serve
  // resident modules and install refills by key): drop them.
  for (auto it = table.begin(); it != table.end();) {
    if (it->second.use_count() == 1 &&
        it->second->gpuModule.load(std::memory_order_acquire) == nullptr) {
      it = table.erase(it);
    } else {
      ++it;
    }
  }

  if (evicted > 0) {
    DSP_DIAG(MEMORY,
             "TritonGraphBackend: ModuleResidencyCache evicted %d module(s) (%zu bytes) "
             "from device %d to satisfy budget (%lld bytes); now %zu bytes",
             evicted, bytesFreed, deviceId, static_cast<long long>(budget),
             residentModuleBytes_[deviceId]);
  }
  if (pinnedOverBudget) {
    const int64_t residentBytes =
        static_cast<int64_t>(residentModuleBytes_[deviceId]);
    lock.unlock();
    residencyWarn_.checkPinnedOverBudget(
        "TritonGraphBackend", deviceId, residentBytes, budget,
        "Every resident module is leased for preload/capture/launch, baked into "
        "a live captured graph, or was just loaded; raise the module-residency "
        "budget or free compiled DSP plans.");
  }
}

void TritonGraphBackend::evictAllDevicesIfOverBudget() {
  const int64_t budget =
      sd::Environment::getInstance().triton().moduleResidencyBudgetBytes();
  if (budget <= 0) return;
  for (int dev = 0; dev < kMaxTritonDevices; ++dev) {
    bool over = false;
    {
      std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
      over = static_cast<int64_t>(residentModuleBytes_[dev]) > budget;
    }
    if (over) evictIfOverBudget(dev, nullptr);
  }
}

void TritonGraphBackend::sweepAfterModuleUnpin(int deviceId, const SharedModule* launching) {
  const uint64_t epoch = modreg::unpinEpoch().load(std::memory_order_acquire);
  uint64_t swept = sweptUnpinEpoch_.load(std::memory_order_relaxed);
  if (epoch == swept) return;
  // One launching thread consumes the epoch; a concurrent one skips (the
  // winner's sweep covers the same unpins).
  if (!sweptUnpinEpoch_.compare_exchange_strong(swept, epoch, std::memory_order_acq_rel)) return;
  const int64_t budget =
      sd::Environment::getInstance().triton().moduleResidencyBudgetBytes();
  if (budget <= 0) return;
  for (int dev = 0; dev < kMaxTritonDevices; ++dev) {
    bool over = false;
    {
      std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
      over = static_cast<int64_t>(residentModuleBytes_[dev]) > budget;
    }
    if (over) evictIfOverBudget(dev, dev == deviceId ? launching : nullptr);
  }
}

// ─── Whole-cache invalidation ───────────────────────────────────────────────
// Unpinned orphans are unloaded and erased now. A pinned orphan stays tracked
// (bytes counted, visible in getPinnedModuleBytes) until its last capture
// handle releases it; the next eviction sweep then unloads it. Unloaded
// orphans are erased.
void TritonGraphBackend::releaseOrphanSharedModules() {
  std::vector<std::pair<int, void*>> toUnload;
  {
    std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
    for (int dev = 0; dev < kMaxTritonDevices; ++dev) {
      auto& table = sharedModules_[dev];
      for (auto it = table.begin(); it != table.end();) {
        if (it->second.use_count() != 1) {
          ++it;
          continue;
        }
        SharedModule* m = it->second.get();
        void* mod = m->gpuModule.load(std::memory_order_acquire);
        if (mod == nullptr) {
          it = table.erase(it);
          continue;
        }
        if (!modreg::releaseForEviction(mod)) {
          ++it;  // pinned by a live capture: stays tracked
          continue;
        }
        m->gpuModule.store(nullptr, std::memory_order_release);
        m->kernelFunction.store(nullptr, std::memory_order_release);
        residentModuleBytes_[dev] -= m->moduleBytes;
        recordModuleFree(dev, m->moduleBytes);
        toUnload.emplace_back(dev, mod);
        it = table.erase(it);
      }
      assertResidencyAccountingLocked(dev);
    }
  }
  for (const auto& entry : toUnload) {
    TritonTargetDispatch::unloadModule(entry.second);
  }
  if (!toUnload.empty()) {
    DSP_DIAG(MEMORY, "TritonGraphBackend: released %zu orphan shared module(s) on cache invalidation",
             toUnload.size());
  }
}

bool TritonGraphBackend::copySharedModuleBinary(SharedModule* m, TritonCompiledBinary& binary) {
  std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
  if (m == nullptr || m->hostBinary.empty()) return false;
  // +1: PTX is handed to the driver as NUL-terminated text; size excludes it.
  char* copy = new char[m->hostBinary.size() + 1];
  std::memcpy(copy, m->hostBinary.data(), m->hostBinary.size());
  copy[m->hostBinary.size()] = '\0';
  binary.data = copy;
  binary.size = m->hostBinary.size();
  binary.target = m->hostBinaryTarget;
  binary.targetArch = m->hostBinaryArch;
  binary.numWarps = m->numWarps;
  binary.sharedMemBytes = m->sharedMemBytes;
  binary.globalScratchBytes = m->globalScratchBytes;
  binary.globalScratchAlignment = m->globalScratchAlignment;
  binary.threadsPerWarp = m->threadsPerWarp;
  return true;
}

// ─── Reload an evicted shared module from the disk cache ────────────────────
// Called by the launch path (and preload) when a held module was evicted.
// Loads the cached binary, calls cuModuleLoadDataEx + cuModuleGetFunction,
// and re-installs the handles and bytes on the SAME shared entry, so every
// segment sharing it sees the reload.
Status TritonGraphBackend::reloadSharedModule(SharedModule* m) {
  auto fail = [&](const std::string& reason) {
    const std::string message =
        reason + " [Triton module reload status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  };
  if (m == nullptr) return fail("Triton module reload received a kernel without a shared module");
  if (m->gpuModule.load(std::memory_order_acquire) != nullptr) return Status::OK;  // resident

  if (m->key.empty() || m->kernelName.empty()) {
    sd_printf("TritonGraphBackend::reloadSharedModule: cannot reload module — "
              "disk-cache key or kernel name is empty (key='%s', name='%s').\n",
              m->key.c_str(), m->kernelName.c_str());
    return fail("Triton module reload metadata is incomplete: diskCacheHashEmpty=" +
                std::to_string(m->key.empty() ? 1 : 0) +
                ", kernelNameEmpty=" + std::to_string(m->kernelName.empty() ? 1 : 0));
  }

  // A driver module loads into the CURRENT device's context: reloading a
  // module that belongs to another device would install it in the wrong
  // context (and account it to the wrong device).
  const int currentDevice = tritonGetCurrentDevice();
  if (currentDevice != m->deviceId) {
    return fail("Triton module reload for kernel " + m->kernelName + " (device " +
                std::to_string(m->deviceId) + ", hash=" + m->key +
                ") ran with current CUDA device " + std::to_string(currentDevice));
  }

  // The retained host copy is the reload source: it is exactly the binary that
  // was loaded before the eviction, whatever the disk cache holds now (it may be
  // disabled, wiped, or bypassed by always-compile / kernel override). Read
  // under the LRU lock: a concurrent refill rewrites it in place.
  TritonCompiledBinary binary = {nullptr, 0, TritonGpuTarget::UNKNOWN, "", 0, 0};
  copySharedModuleBinary(m, binary);
  if (binary.data == nullptr &&
      !loadBinaryFromDiskCache(m->key, m->kernelName, /*defaultNumWarps=*/0, binary)) {
    sd_printf("TritonGraphBackend::reloadSharedModule: evicted kernel %s hash=%s has no "
              "retained host binary and no disk-cache entry — cannot recover.\n",
              m->kernelName.c_str(), m->key.c_str());
    return fail("Triton evicted kernel " + m->kernelName + ", hash=" + m->key +
                " has no retained host binary and no disk-cache entry");
  }

  void* gpuModule = TritonTargetDispatch::loadModule(binary, m->deviceId);
  if (gpuModule == nullptr) {
    sd_printf("TritonGraphBackend::reloadSharedModule: cuModuleLoadDataEx failed for "
              "evicted kernel %s hash=%s\n",
              m->kernelName.c_str(), m->key.c_str());
    delete[] static_cast<char*>(binary.data);
    return fail("TritonTargetDispatch::loadModule failed while reloading kernel " +
                m->kernelName + ", hash=" + m->key);
  }

  void* kernelFunc = TritonTargetDispatch::getKernelFunction(gpuModule, m->kernelName);
  if (kernelFunc == nullptr) {
    sd_printf("TritonGraphBackend::reloadSharedModule: cuModuleGetFunction('%s') failed "
              "after reload, hash=%s\n",
              m->kernelName.c_str(), m->key.c_str());
    TritonTargetDispatch::unloadModule(gpuModule);
    delete[] static_cast<char*>(binary.data);
    return fail("TritonTargetDispatch::getKernelFunction failed while reloading kernel " +
                m->kernelName + ", hash=" + m->key);
  }

  // Installed under the LRU lock: a concurrent reload of the same module that
  // won the race keeps its module, and this duplicate is unloaded instead of
  // being leaked (counted, untracked) by overwriting the handles.
  const size_t bytes = binary.size;
  delete[] static_cast<char*>(binary.data);
  {
    std::unique_lock<std::mutex> lock(loadedKernelsMtx_);
    if (m->gpuModule.load(std::memory_order_acquire) != nullptr) {
      lock.unlock();
      TritonTargetDispatch::unloadModule(gpuModule);
      return Status::OK;
    }
    m->moduleBytes = bytes;
    m->kernelFunction.store(kernelFunc, std::memory_order_release);
    m->gpuModule.store(gpuModule, std::memory_order_release);
    m->lruTick.store(lruTickCounter_.fetch_add(1, std::memory_order_relaxed),
                     std::memory_order_relaxed);
    residentModuleBytes_[m->deviceId] += bytes;
  }
  recordModuleAlloc(m->deviceId, bytes);
  sd::Environment::getInstance().triton().recordModuleReload();
  afterModuleLoaded(m->deviceId, m);

  DSP_DIAG(MEMORY,
           "TritonGraphBackend: reloaded evicted module %s hash=%s on device %d "
           "(%zu bytes; device now %zu bytes)",
           m->kernelName.c_str(), m->key.c_str(), m->deviceId, bytes,
           getResidentModuleBytes(m->deviceId));
  return Status::OK;
}

Status TritonGraphBackend::reloadModuleIfEvicted(CompiledKernel* k) {
  if (k == nullptr) {
    const char* message = "Triton module reload received a null compiled kernel "
                          "[Triton module reload status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message);
    return Status::KERNEL_FAILURE;
  }
  if (k->gpuModule() != nullptr) return Status::OK;  // not evicted
  if (!k->module) {
    const std::string message =
        "Triton module reload for kernel range " + std::to_string(k->startSlot_) + "-" +
        std::to_string(k->endSlot_) +
        " found no shared module (the kernel was never loaded) "
        "[Triton module reload status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  }
  return reloadSharedModule(k->module.get());
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
