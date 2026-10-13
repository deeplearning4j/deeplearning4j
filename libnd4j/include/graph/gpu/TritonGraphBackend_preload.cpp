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
// TritonGraphBackend batched module preload (task #4).
//
// After NativeDynamicShapePlan::platformPrecompileSegments() finishes
// compiling every segment, this file's preloadAllModules() walks the
// per-segment cache_ once, making sure every CompiledKernel has a live
// CUmodule loaded into GPU memory.  This avoids paying lazy-load latency
// during the first replay of each segment and gives us a single, easy-to-
// monitor checkpoint where total module residency is computed and compared
// against env.triton().moduleResidencyBudgetBytes().
//
// This file deliberately lives in its own translation unit (rather than
// being added to TritonGraphBackend_kernel.cu or TritonGraphBackend_cache.cpp)
// so it can evolve independently of the LRU eviction work in those files.
//

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonGraphBackend.h>
#include <graph/gpu/TritonCudaDriverDispatch.h>
#include <graph/DspDiagnostics.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <system/common.h>

#include <chrono>
#include <cstddef>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

Status TritonGraphBackend::leaseModulesForCapture(GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots, ModuleResidencyLease& lease) {
  const int device = tritonGetCurrentDevice();
  if (device < 0) THROW_EXCEPTION("Triton capture residency device query failed");
  auto& env = Environment::getInstance();
  SegmentCacheKey key{seg.def.startSlot, seg.def.endSlot,
      seg.def.shapeKeyState.compiledShapeKey, device, env.tritonCompileAll(),
      std::hash<std::string>()(env.tritonExcludeOps()),
      std::hash<std::string>()(env.tritonIncludeTypes()), env.tritonGraphCapture(), &seg};
  key.segInternalDtypeHash = computeSegInternalDtypeHash(slots, seg.def.startSlot,
      seg.def.endSlot, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  std::vector<SharedModulePtr> modules;
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto it = cache_.find(key);
    const CompiledSegment* compiled = it != cache_.end() ? &it->second : nullptr;
    if (!compiled) {
      // Tuning flags may change while a live artifact survives. Preserve device,
      // shape, owning segment AND dtype identity; never select an arbitrary variant.
      for (const auto& entry : cache_) {
        const auto& k = entry.first;
        if (k.startSlot != key.startSlot || k.endSlot != key.endSlot ||
            k.shapeKey != key.shapeKey || k.deviceId != key.deviceId ||
            k.segmentInstance != key.segmentInstance ||
            k.segInternalDtypeHash != key.segInternalDtypeHash) continue;
        if (compiled) THROW_EXCEPTION("Triton capture residency artifact is ambiguous");
        compiled = &entry.second;
      }
    }
    if (!compiled) THROW_EXCEPTION("Triton capture residency artifact is missing");
    for (const auto& kernel : compiled->subKernels) {
      if (kernel.module) modules.push_back(kernel.module);
    }
    // Same lock order as eviction: cache -> loaded modules -> capture registry.
    reserveModuleResidency(lease, modules);
  }
  for (const auto& m : lease.modules_) {
    Status status = reloadSharedModule(m.get());
    if (status != Status::OK) return status;  // caller's scoped lease unwinds the entire set
  }
  return Status::OK;
}

Status TritonGraphBackend::preloadAllModules(int deviceId) {
  // Honor the config flag. Disabled => preload is a no-op (lazy-load on first
  // execution remains the default behavior pre-task-#4).
  auto& env = sd::Environment::getInstance();
  if (!env.triton().batchPreloadModules()) {
    DSP_DIAG(COMPILE,
             "TritonGraphBackend::preloadAllModules: skipped (batchPreloadModules=false)");
    return Status::OK;
  }

  using Clock = std::chrono::steady_clock;
  const auto tStart = Clock::now();

  // Snapshot the cache under the cache mutex. We compute projected bytes and
  // take references on the shared modules that need a reload before releasing
  // the lock, so we don't hold cacheMtx_ across cuModuleLoadDataEx (which can
  // take ms) and a concurrent invalidation cannot free what we reload.
  // Kernels share modules (one per content and device): bytes and reloads are
  // counted once per shared module, never once per kernel.
  size_t totalKernels = 0;
  size_t alreadyLoadedKernels = 0;
  size_t alreadyLoadedBytes = 0;
  size_t needReloadKernels = 0;
  size_t needReloadBytesEstimate = 0;
  std::vector<SharedModulePtr> reloadList;
  std::vector<SharedModulePtr> preloadSet;
  ModuleResidencyLease preloadLease(*this);
  std::unordered_set<const SharedModule*> seenModules;

  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    for (auto& entry : cache_) {
      // Only count entries that were compiled for the device the caller
      // currently has active.  Cross-device modules will be preloaded by a
      // later preloadAllModules() call after their device is selected.
      if (entry.first.deviceId != deviceId) continue;

      auto& seg = entry.second;
      for (auto& k : seg.subKernels) {
        if (!k.module) continue;  // storage-hazard placeholder: no module
        totalKernels++;
        if (!seenModules.insert(k.module.get()).second) continue;  // shared, counted
        preloadSet.push_back(k.module);
      }
    }
    // Protect the complete batch before inspecting handles: a loaded module
    // must not be omitted from reloadList by a snapshot-to-reservation eviction.
    reserveModuleResidency(preloadLease, preloadSet);
    std::lock_guard<std::mutex> residencyLock(loadedKernelsMtx_);
    for (const auto& m : preloadSet) {
      if (m->gpuModule.load(std::memory_order_acquire) != nullptr) {
        alreadyLoadedKernels++;
        alreadyLoadedBytes += m->moduleBytes;
      } else {
        needReloadKernels++;
        needReloadBytesEstimate += m->moduleBytes;
        reloadList.push_back(m);
      }
    }
  }

  if (totalKernels == 0) {
    DSP_DIAG(COMPILE,
             "TritonGraphBackend::preloadAllModules: no cached kernels for device %d",
             deviceId);
    return Status::OK;
  }

  const size_t projectedBytes = alreadyLoadedBytes + needReloadBytesEstimate;
  const int64_t budget = env.triton().moduleResidencyBudgetBytes();

  DSP_DIAG(COMPILE,
           "TritonGraphBackend::preloadAllModules START device=%d totalKernels=%zu "
           "alreadyLoaded=%zu (%zu bytes) needReload=%zu (~%zu bytes) "
           "projected=%zu bytes budget=%lld bytes",
           deviceId,
           totalKernels, alreadyLoadedKernels, alreadyLoadedBytes,
           needReloadKernels, needReloadBytesEstimate,
           projectedBytes, static_cast<long long>(budget));

  // Loud warning BEFORE doing any work, so the user sees it even if a reload
  // crashes mid-flight.  budget == 0 means unlimited (no warning).
  if (budget > 0 && static_cast<int64_t>(projectedBytes) > budget) {
    sd_printf(
        "[TRITON_PRELOAD] warning: projected total module memory %lld bytes "
        "exceeds residency budget %lld bytes on device %d "
        "(alreadyLoaded=%lld, needReload=%lld, kernels=%lld). "
        "Preload will continue; LRU eviction may unload cold modules afterward.\n",
        static_cast<long long>(projectedBytes),
        static_cast<long long>(budget),
        deviceId,
        static_cast<long long>(alreadyLoadedBytes),
        static_cast<long long>(needReloadBytesEstimate),
        static_cast<long long>(totalKernels));
    DSP_DIAG(MEMORY,
             "TRITON_PRELOAD_OVER_BUDGET device=%d projected=%lld budget=%lld "
             "(alreadyLoaded=%lld needReload=%lld kernels=%lld)",
             deviceId,
             static_cast<long long>(projectedBytes),
             static_cast<long long>(budget),
             static_cast<long long>(alreadyLoadedBytes),
             static_cast<long long>(needReloadBytesEstimate),
             static_cast<long long>(totalKernels));
  }

  // Reload every kernel the residency LRU evicted between plan compile and
  // plan execute (reloadModuleIfEvicted re-registers it, which may in turn
  // evict colder unpinned modules when the budget is exceeded). A kernel
  // that cannot be reloaded is reported and fails the preload.
  size_t reloadOk = 0;
  size_t reloadFail = 0;
  size_t reloadedBytes = 0;
  Status finalStatus = Status::OK;

  for (const SharedModulePtr& m : reloadList) {
    // Defensive re-check: another thread (e.g., a concurrent execute path)
    // may have raced ahead and reloaded the module between snapshot and now.
    if (m->gpuModule.load(std::memory_order_acquire) != nullptr) {
      reloadOk++;
      reloadedBytes += m->moduleBytes;
      continue;
    }

    Status reloadStatus = reloadSharedModule(m.get());
    if (reloadStatus == Status::OK && m->gpuModule.load(std::memory_order_acquire) != nullptr) {
      reloadOk++;
      reloadedBytes += m->moduleBytes;
      DSP_DIAG(COMPILE,
               "TritonGraphBackend::preloadAllModules: reloaded kernel '%s' "
               "(diskCacheHash=%s, %zu bytes)",
               m->kernelName.c_str(), m->key.c_str(), m->moduleBytes);
    } else {
      DSP_DIAG(COMPILE,
               "TritonGraphBackend::preloadAllModules: failed to reload kernel '%s' "
               "(diskCacheHash=%s); preload failed",
               m->kernelName.empty() ? "<unnamed>" : m->kernelName.c_str(),
               m->key.c_str());
      reloadFail++;
      finalStatus = Status::KERNEL_FAILURE;
    }
  }

  const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             Clock::now() - tStart)
                             .count();
  // Module bytes the LRU tracks (what `budget` applies to), not the
  // arg-table/scratch footprint.
  const size_t finalDeviceBytes = getResidentModuleBytes(deviceId);

  DSP_DIAG(COMPILE,
           "TritonGraphBackend::preloadAllModules DONE device=%d in %lld ms "
           "(alreadyLoaded=%zu, reloadedOk=%zu, reloadFailed=%zu, "
           "reloadedBytes=%zu, totalLoadedBytes=%zu, budget=%lld)",
           deviceId,
           static_cast<long long>(elapsedMs),
           alreadyLoadedKernels, reloadOk, reloadFail,
           reloadedBytes, finalDeviceBytes,
           static_cast<long long>(budget));

  // Always log a one-line summary at sd_printf level so it shows up in build
  // logs even when DSP_DIAG categories are disabled.  This mirrors the style
  // of TRITON_BUDGET reporting in NativeDynamicShapePlan_cuda.cu.
  sd_printf(
      "[TRITON_PRELOAD] device=%d kernels=%lld alreadyLoaded=%lld "
      "reloadedOk=%lld reloadedFail=%lld bytes=%lld budget=%lld elapsed=%lldms\n",
      deviceId,
      static_cast<long long>(totalKernels),
      static_cast<long long>(alreadyLoadedKernels),
      static_cast<long long>(reloadOk),
      static_cast<long long>(reloadFail),
      static_cast<long long>(finalDeviceBytes),
      static_cast<long long>(budget),
      static_cast<long long>(elapsedMs));

  return finalStatus;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
