/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#ifndef LIBND4J_CAPTUREDMODULEREGISTRY_H
#define LIBND4J_CAPTUREDMODULEREGISTRY_H

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace sd {
namespace graph {
namespace modreg {

/**
 * Refcount registry for GPU modules (CUmodule) referenced by captured CUDA
 * graphs. Two holder classes exist:
 *
 *  - the OWNER: TritonGraphBackend's per-device shared module table, which
 *    loaded the module and alone unloads it (LRU eviction / whole-cache
 *    invalidation, both via releaseForEviction) -- implicit single ref, not
 *    stored here;
 *  - HANDLES: CUDA graph replay handles whose captured kernel nodes bake the
 *    module's functions. Each capture retains once per handle.
 *
 * The module may only be unloaded when BOTH the owner released it AND no
 * handle refs remain. TritonGraphBackend is a singleton whose compiled cache
 * outlives plans, so a plan-handle death must NOT unload a cache-shared
 * module (later plans cache-hit it → CUDA 98 'invalid device function'),
 * and cache eviction must NOT unload while a live graph bakes it (host-side
 * SIGSEGV in cudaGraphLaunch). This registry arbitrates both.
 *
 * handleRefs is the ONE ownership count of a module's captures: every capture
 * that bakes one of the module's functions into a graph node retains exactly
 * once for the replay handle that ends up owning that graph (re-captures of a
 * cached kernel included), and that handle's destruction releases it. The
 * residency LRU may evict a module only while its count is 0
 * (releaseForEviction); there is no per-kernel "captured" flag to go stale.
 */
struct ModuleEntry {
  int handleRefs = 0;
  bool ownerReleased = false;
};

inline std::mutex& moduleRegistryMutex() {
  static std::mutex m;
  return m;
}

inline std::unordered_map<void*, ModuleEntry>& moduleRegistry() {
  static std::unordered_map<void*, ModuleEntry> r;
  return r;
}

/**
 * Bumped every time a module's last handle ref is released (it became
 * evictable). The residency LRU compares it against the epoch of its last
 * sweep on the launch path, so modules unpinned by a destroyed plan's handle
 * are trimmed at the next launch instead of only at the next module load.
 */
inline std::atomic<uint64_t>& unpinEpoch() {
  static std::atomic<uint64_t> epoch{0};
  return epoch;
}

/** A replay handle captured a kernel from this module: hold it alive. */
inline void retainForHandle(void* module) {
  if (module == nullptr) return;
  std::lock_guard<std::mutex> lock(moduleRegistryMutex());
  moduleRegistry()[module].handleRefs++;
}

/**
 * A replay handle died (or a discarded capture dropped its retain).
 * @return true when the CALLER must unload the module now (last ref, owner gone).
 */
inline bool releaseFromHandle(void* module) {
  if (module == nullptr) return false;
  std::lock_guard<std::mutex> lock(moduleRegistryMutex());
  auto it = moduleRegistry().find(module);
  if (it == moduleRegistry().end()) return false;
  it->second.handleRefs--;
  if (it->second.handleRefs <= 0) {
    // No capture holds the module any more. Drop the entry either way: an
    // entry with no handle refs carries no information (releaseFromOwner
    // treats a missing entry as "never captured"), and keeping it would let a
    // later module loaded at the same address inherit stale state.
    const bool ownerReleased = it->second.ownerReleased;
    moduleRegistry().erase(it);
    unpinEpoch().fetch_add(1, std::memory_order_release);
    return ownerReleased;
  }
  return false;
}

/** Live capture handles holding this module (0 = no captured graph bakes it). */
inline int handleRefCount(void* module) {
  if (module == nullptr) return 0;
  std::lock_guard<std::mutex> lock(moduleRegistryMutex());
  auto it = moduleRegistry().find(module);
  return it == moduleRegistry().end() ? 0 : it->second.handleRefs;
}

/**
 * The residency LRU wants to unload this module (it stays owned by the
 * compile cache, which reloads it on demand).
 * @return true when no live capture handle holds it, so the CALLER may unload
 *         it now; false when a captured graph still bakes it (never evict).
 */
inline bool releaseForEviction(void* module) {
  if (module == nullptr) return false;
  std::lock_guard<std::mutex> lock(moduleRegistryMutex());
  auto it = moduleRegistry().find(module);
  if (it == moduleRegistry().end()) return true;
  if (it->second.handleRefs > 0) return false;
  moduleRegistry().erase(it);
  return true;
}

/**
 * The owning cache/teardown is done with the module.
 * @return true when the CALLER must unload now (no handle refs outstanding);
 *         false when live handles remain — the last handle unloads instead.
 */
inline bool releaseFromOwner(void* module) {
  if (module == nullptr) return false;
  std::lock_guard<std::mutex> lock(moduleRegistryMutex());
  auto it = moduleRegistry().find(module);
  if (it == moduleRegistry().end()) return true;  // never captured → normal unload
  if (it->second.handleRefs <= 0) {
    moduleRegistry().erase(it);
    return true;
  }
  it->second.ownerReleased = true;
  return false;
}

}  // namespace modreg
}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_CAPTUREDMODULEREGISTRY_H
