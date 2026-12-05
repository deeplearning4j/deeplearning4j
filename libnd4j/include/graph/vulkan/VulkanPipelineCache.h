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

#ifndef LIBND4J_VULKAN_PIPELINE_CACHE_H
#define LIBND4J_VULKAN_PIPELINE_CACHE_H

#include <graph/GraphBackend.h>
#include <graph/ModuleResidencyWarning.h>
#include <graph/vulkan/VulkanSpirvDiskCache.h>
#include <graph/vulkan/VulkanSpirvLowering.h>
#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <vulkan/vulkan.h>
#include <graph/vulkan/VulkanDeviceCaps.h>

#include <atomic>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

class VulkanPipelineCache;

/**
 * Everything a dispatch needs from one resident pipeline, resolved atomically
 * with the pin that keeps it resident (see VulkanPipelineCache::acquire).
 */
struct VulkanResolvedPipeline {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout descSetLayout = VK_NULL_HANDLE;
  // Ordered logical operand binding numbers (carrier argument -> tensor).
  std::vector<uint32_t> descriptorBindings;
  // True when operands travel through one buffer-device-address descriptor.
  bool bufferAddresses = false;
  // Exact successful device artifact, stable across memory/disk/bundle reuse.
  // Not an op-support claim or an execution receipt.
  std::string artifactIdentity;
  bool cacheReused = false;
  // The tier that served it: "lowered" (a fresh MLIR lowering in this call, which ran its stage's emission), or a
  // reuse that emitted nothing -- "memory", "evicted" (retained SPIR-V), "bundle", "disk" (Tier-1). Static storage;
  // observation only (the slot-keyed emission witness, EmissionEvidence.h).
  const char* cacheTier = "lowered";
};

/**
 * A set of residency pins on pipelines of ONE VulkanPipelineCache — the Vulkan
 * counterpart of CapturedModuleRegistry's handle refcounts on Triton CUmodules.
 *
 * A pin is taken by VulkanPipelineCache::acquire() and keeps the pipeline (its
 * VkPipeline, VkPipelineLayout and VkDescriptorSetLayout) from being evicted
 * or destroyed by clear() until the pin set is released. Owners hold the set
 * for exactly as long as any command buffer that recorded those handles may
 * still execute: a VulkanReplayHandle until its command buffer is re-recorded
 * or cleaned up after a completed wait, a stream-enqueued eager dispatch until
 * its completion cleanup runs.
 *
 * One pin per (set, pipeline): acquiring the same pipeline twice into one set
 * pins it once. Release goes through the process-wide cache registry, so a
 * set released after its cache was destroyed is a no-op. Not internally
 * synchronized: like the command buffer it describes, one owner thread
 * mutates it at a time.
 */
class SD_LIB_EXPORT VulkanPipelinePins {
 public:
  VulkanPipelinePins() = default;
  ~VulkanPipelinePins();
  VulkanPipelinePins(const VulkanPipelinePins&) = delete;
  VulkanPipelinePins& operator=(const VulkanPipelinePins&) = delete;
  VulkanPipelinePins(VulkanPipelinePins&& other) noexcept;
  VulkanPipelinePins& operator=(VulkanPipelinePins&& other) noexcept;

  /** Drop every pin in this set; unpinned pipelines become evictable. */
  void releaseAll();
  // An owner that cannot prove the referencing command buffer completed hands
  // the set to VulkanPipelineCache::deferPinRelease() (stream-ordered release);
  // there is deliberately no way to drop pins without unpinning them.
  size_t size() const { return ids_.size(); }
  bool empty() const { return ids_.empty(); }

 private:
  friend class VulkanPipelineCache;
  VulkanPipelineCache* cache_ = nullptr;
  // Process-unique pipeline ids (never reused), so a stale id is harmless.
  std::unordered_set<uint64_t> ids_;
};

/**
 * VulkanPipelineCache — compiles MLIR modules to SPIR-V and caches the
 * resulting VkPipeline objects for reuse.
 *
 * Lifecycle:
 *   1. Construct with a VkDevice and VkPhysicalDevice (typically from
 *      VulkanReplayHandle after initVulkan()).
 *   2. Call acquire(opName, mlirModuleStr, device, policy, push, pins, out)
 *      to obtain a pinned pipeline plus its layouts and binding ABI.  On the
 *      first call for a given key the MLIR module is lowered to SPIR-V, a
 *      VkShaderModule is created, and a compute VkPipeline is built and
 *      cached.  Subsequent calls for the same key return the cached pipeline
 *      instantly and move it to the most-recently-used end of the LRU.
 *   3. Call clear() to invalidate cache lookup entries. Unpinned pipelines are
 *      destroyed at once; pinned ones are retired and destroyed when their
 *      last pin is released.
 *
 * Residency LRU (parity with TritonGraphBackend's CUmodule LRU):
 *   Resident bytes are the SPIR-V bytes behind every live or retired pipeline.
 *   The budget is the backend-neutral per-device module-residency budget
 *   (Environment::triton().moduleResidencyBudgetBytes(), 0 = unlimited; one
 *   cache per device). After every insertion and every unpin, while resident
 *   bytes exceed the budget, the least-recently-used UNPINNED pipeline is
 *   evicted: its VkPipeline, VkPipelineLayout and VkDescriptorSetLayout (all
 *   exclusively owned by the entry) are destroyed and its SPIR-V words move to
 *   an in-memory evicted tier. A later acquire of that key rebuilds the
 *   pipeline from those exact words — no MLIR lowering, no disk I/O — and
 *   counts a reload. When only pinned pipelines remain over budget the shared
 *   pinned-over-budget warning fires (once per device per warn epoch). Pins
 *   are what make destruction safe: every holder of raw handles in a command
 *   buffer that may still execute holds a pin (VulkanPipelinePins).
 *
 * Cache key:
 *   std::string key = opName + "|push=" + pushConstantBytes + "|" +
 *                     mlirModuleStr
 *   Shapes, types, and immutable op metadata are part of the emitted MLIR and
 *   therefore part of the cache identity.
 *
 * Push-constant contract (the Vulkan form of a CUDA by-value kernel argument):
 *   A carrier marks at most one entry-function argument with the unit
 *   attribute `nd4j.push_constant`; it must be a 32-bit scalar (i32 or f32)
 *   and should be the LAST func.func argument so the descriptor binding
 *   numbers of the memref arguments do not move. The attach-ABI pass gives
 *   the outlined kernel operand the PushConstant storage class (instead of a
 *   storage-buffer binding), a post-ABI pass strips the Binding /
 *   DescriptorSet decorations Vulkan forbids on push-constant variables, and
 *   reflection excludes it from the descriptor set while checking that the
 *   block fits the requested pushConstantBytes. Callers compile with
 *   pushConstantBytes = 4 and supply the word per dispatch through
 *   VulkanSegmentRecorder::recordCarrierStageDispatch / recordDispatch
 *   (vkCmdPushConstants is recorded into the command buffer right before
 *   vkCmdDispatch, so a replayed buffer re-issues the recorded value, the
 *   analogue of CUDA-graph captured kernel arguments). SPIR-V admits one
 *   push-constant block per entry point and MLIR's GPU-to-SPIR-V ABI only
 *   scalar push-constant arguments, hence the one-word limit.
 *
 * Error handling:
 *   All compile / Vulkan-API failures are logged via sd_printf and acquire()
 *   returns false (no pin taken).  The caller must check the result before
 *   recording a dispatch.
 *
 * Thread safety:
 *   Cache lookup, pinning, insertion, eviction, invalidation, and
 *   introspection are serialized by the per-cache mutex. MLIR->SPIR-V
 *   lowering is NOT: acquire() releases the mutex around it, because the
 *   lowering runs arbitrary host code whose device uploads drain completed
 *   stream work, and a retirement callback may destroy a replay handle whose
 *   pins release through the registry and this cache's mutex. acquire()
 *   re-checks the lookup after re-locking, so a racing lowering of the same
 *   module resolves to one live pipeline. Lock order is the static registry
 *   mutex before a cache mutex (invalidateAll, pin release,
 *   residentBytesForDevice); a cache mutex is never held while taking the
 *   registry mutex, nor across anything that can submit or poll stream work.
 */
class SD_LIB_EXPORT VulkanPipelineCache {
 public:
  /**
   * Construct a pipeline cache bound to the given Vulkan device.
   *
   * @param device      Logical device used for VkPipeline / VkShaderModule creation.
   * @param physDevice  Physical device that owns the logical device.
   * @param caps        Features actually enabled on that logical device; these
   *                    define the MLIR SPIR-V target contract.
   * @param driverPipelineCache The device-lifetime VkPipelineCache from
   *                    VulkanDeviceContext (ADR 0115 Tier 2). Passed to
   *                    vkCreateComputePipelines so the driver reuses and
   *                    accumulates compiled shader state across all pipeline
   *                    creations on this device. VK_NULL_HANDLE disables it.
   * @param deviceId    ND4J device id of the owning VulkanDeviceContext. Keys
   *                    the shared module-residency warning (the Vulkan
   *                    counterpart of Triton's per-device CUmodule residency).
   */
  VulkanPipelineCache(VkDevice device, VkPhysicalDevice physDevice,
                      const VulkanDeviceCaps& caps, int deviceId,
                      VkPipelineCache driverPipelineCache = VK_NULL_HANDLE);

  /**
   * Destroy all cached VkPipeline, VkPipelineLayout, and VkDescriptorSetLayout
   * objects.  Must be called before the owning VkDevice is destroyed.
   */
  ~VulkanPipelineCache();

  // Non-copyable, non-movable (owns Vulkan handles)
  VulkanPipelineCache(const VulkanPipelineCache&) = delete;
  VulkanPipelineCache& operator=(const VulkanPipelineCache&) = delete;

  /**
   * Resolve or compile a compute VkPipeline for the given MLIR module under an
   * explicit artifact policy, PIN it into `pins`, and return its handles and
   * binding ABI in `out` — all under one lock, so no eviction can interleave
   * between resolution and the caller reading the handles. Every caller chooses its policy; none is read
   * from hidden thread state and there is no permissive default.
   *
   * Policy semantics:
   *  - runtimeCompilationAllowed=false (precompiled-only): the SPIR-V MUST come
   *    from runtimeArtifactDirectory. The bundle artifact is verified once per
   *    (directory, pipeline identity) and remembered, so steady-state lookups do
   *    no disk I/O or MLIR hashing. A cached pipeline is returned only when its
   *    SPIR-V hash equals the verified bundle bytes; a pipeline built from other
   *    bytes (JIT, global cache) is retired and rebuilt from the bundle bytes.
   *  - runtimeCompilationAllowed=true: the in-memory evicted-SPIR-V tier (a
   *    pipeline this cache evicted under the residency budget), then the
   *    bundle directory, then the Tier-1 disk cache, then MLIR lowering.
   *  - artifactOutputDirectory non-empty (offline bundle generation): the exact
   *    SPIR-V behind the returned pipeline is exported there with its target
   *    metadata on EVERY path (fresh lowering, global cache hit, bundle hit,
   *    in-memory hit). An export failure fails the call.
   *
   * @param opName        Human-readable op name used as part of the cache key
   *                      and in diagnostic messages.
   * @param mlirModuleStr Textual MLIR module containing exactly one GPU compute
   *                      kernel to lower to SPIR-V.
   * @param device        Logical Vulkan device (must match the one passed at
   *                      construction).
   * @param compilationPolicy Explicit artifact policy (see above).
   * @param pushConstantBytes Compute-stage push-constant interface size. Zero
   *                      means the shader has no push-constant interface.
   * @param pins          Receives the residency pin. Must be released only
   *                      once no command buffer that recorded the returned
   *                      handles can still execute. A set bound to another
   *                      cache is released and rebound first.
   * @param out           Receives the pipeline, layouts and binding ABI.
   * @return              true on success; false on any compile, artifact or
   *                      Vulkan-API failure (cause in
   *                      lastCompileFailureReason(); no pin taken).
   */
  bool acquire(const std::string& opName, const std::string& mlirModuleStr,
               VkDevice device, const GraphCompilationPolicy& compilationPolicy,
               uint32_t pushConstantBytes, VulkanPipelinePins& pins,
               VulkanResolvedPipeline& out);

  /**
   * Invalidate all lookup entries and the evicted-SPIR-V tier. Unpinned
   * pipelines are destroyed immediately (no command buffer can still use
   * them: every such user holds a pin); pinned ones are retired and destroyed
   * when their last pin is released. Safe to call with an empty cache.
   */
  void clear();

  /** Return the number of live (lookup-visible) pipelines in the cache. */
  size_t size() const;

  /** Number of resident pipelines (live or retired) with at least one pin. */
  size_t pinnedCount() const;

  /**
   * Bytes of SPIR-V behind every pipeline this cache keeps resident on its
   * device, retired-but-pinned ones included. This is the value the residency
   * budget and the shared module-residency warning apply to.
   */
  int64_t residentModuleBytes() const;

  /**
   * Sum of residentModuleBytes() over every live cache bound to ND4J device
   * `deviceId` (one per VulkanDeviceContext). 0 when none exists.
   */
  static int64_t residentBytesForDevice(int deviceId);

  /**
   * Bytes of SPIR-V behind the resident pipelines (live or retired) that hold
   * at least one pin, summed over every live cache bound to ND4J device
   * `deviceId`. Pins come from live plan recordings/replay handles, so this
   * returns to its pre-plan value once every plan and handle is released.
   */
  static int64_t pinnedBytesForDevice(int deviceId);

  /**
   * Read-only diagnostic: the content identity of every resident pipeline
   * (live or retired-but-pinned) of every live cache bound to ND4J device
   * `deviceId` -- exactly the pipelines residentBytesForDevice() sums -- one
   * "<spirv-hash-hex>/<push-constant-bytes> pinned=<0|1>" line each, sorted.
   * Empty when none is resident.
   */
  static std::string residentModuleKeysForDevice(int deviceId);

  /**
   * Explicit LRU flush for ND4J device `deviceId`: retire every deferred pin
   * release whose submission completed (pollDeferredPinReleasesForDevice),
   * then run the budget sweep on every live cache bound to the device, the
   * same sweep acquire()/unpin run, against the current budget. Never blocks
   * on the device. Returns residentBytesForDevice(deviceId) afterwards. Must
   * not be called with a cache mutex or the registry mutex held.
   */
  static int64_t enforceBudgetForDevice(int deviceId);

  /** Process-wide counters for the Vulkan MLIR/SPIR-V compiler path. */
  static uint64_t totalKernelLaunches();
  static uint64_t totalCacheHits();
  static void recordKernelLaunches(uint64_t launches);
  static void resetCounters();

  /**
   * Process-wide compile counters (all live caches, all devices):
   * totalPipelineCompiles() counts in-memory cache MISSES that built a new
   * VkPipeline (whatever the SPIR-V source: bundle artifact, disk cache, or a
   * fresh MLIR lowering); totalSpirvCompiles() counts only the misses that ran
   * the MLIR -> SPIR-V lowering itself. After warm-up a steady-state replay or
   * eager loop must leave both unchanged. resetCompileCounters() zeroes both
   * (resetCounters() also zeroes them, together with launches/hits).
   */
  static uint64_t totalPipelineCompiles();
  static uint64_t totalSpirvCompiles();
  static void resetCompileCounters();

  /** Invalidate every live device-bound Vulkan pipeline cache. */
  static void invalidateAll();

  /**
   * Retire every pipeline whose acquire() name -- the recorder's "rowdispatch:<kernel>:<stage>" or
   * "rowdispatchrange:<start>-<end>:<stage>" label -- is `opNamePrefix` or extends it at a ':' boundary
   * ("rowdispatch:" names every row-dispatch stage, "rowdispatch:K" every stage of K, "rowdispatch:K:1" stage 1
   * alone), from every live cache and all three tiers: the live pipeline (destroyed now if unpinned, else when its
   * last pin is released), its retained evicted SPIR-V, and its Tier-1 disk entry (the cache directory only: the
   * read-only override directory and bundle artifacts are never touched). A cache-directory entry a previous process
   * stored under a matching name is removed too. Returns how many distinct pipelines were retired; a prefix that
   * matches nothing, or an empty one, returns 0.
   */
  static int invalidateNamed(const std::string& opNamePrefix);

  /**
   * Stream-ordered pin release (the cudaFreeAsync analog for residency pins).
   * Moves every pin of `pins` onto the deferred-retire list of the cache the
   * set is bound to, keyed on the submission that last executed them:
   * `stream` (opaque VulkanExecutionStream*), its uniqueId() and the
   * submitExternal() sequence. The pins are dropped -- the pipelines become
   * evictable -- once that stream has retired the sequence, as observed by
   * the next pollDeferredPinReleases() on the device: every acquire(), every
   * VulkanReplayHandle::replay()/suspend(), and backend teardown. Never blocks
   * and never queries the stream. A set bound to no live cache is cleared (its
   * pipelines died with that cache). `pins` is empty on return.
   */
  static void deferPinRelease(VulkanPipelinePins& pins, void* stream,
                              uint64_t streamId, uint64_t sequence);

  /**
   * Release every deferred pin set of this cache whose submission has
   * completed, or whose stream no longer exists (a destroyed stream
   * synchronized or discarded all of its work). Non-blocking. Must NOT be
   * called with mutex_ or the registry mutex held: the completion query runs
   * the stream's retirement callbacks, which may destroy replay handles and
   * release their pins (registry -> cache).
   */
  void pollDeferredPinReleases();

  /**
   * pollDeferredPinReleases() over every live cache bound to ND4J device
   * `deviceId` (-1 = every device). Safe against concurrent cache
   * destruction; same lock precondition.
   */
  static void pollDeferredPinReleasesForDevice(int deviceId);

  /** Pin sets of this cache still waiting for their submission to retire. */
  size_t deferredPinReleaseCount() const;

  /**
   * Human-readable cause of the most recent acquire() failure on the
   * calling thread (precompiled-only miss, MLIR parse/pass diagnostics,
   * SPIR-V serialization, or the failing Vulkan create call and VkResult), or
   * empty if that call succeeded. Thread-local because one cache is shared by
   * every recorder on a device; callers read it immediately after a
   * false return to carry the cause into their own error message.
   */
  static const std::string& lastCompileFailureReason();

  /**
   * Mark a module for the buffer-device-address operand interface (operands
   * travel through one real descriptor; the logical binding mapping from
   * carrier arguments to tensor buffers is unchanged). Returns empty when the
   * module header cannot be annotated.
   */
  static std::string withBufferAddresses(const std::string& mlirModuleStr);

  /**
   * Tier-2 device tag of `physicalDevice` (16 lowercase hex over vendorID,
   * deviceID, driverVersion and pipelineCacheUUID): the <deviceTag> part of
   * every <key>.<deviceTag>.vkpc pipeline binary this device reads or writes.
   */
  static std::string deviceTagOf(VkPhysicalDevice physicalDevice);

 private:
  friend class VulkanPipelinePins;

  // ── Per-pipeline Vulkan objects ────────────────────────────────────────────

  struct CachedPipeline {
    // Process-unique identity (never reused); what pins refer to.
    uint64_t id = 0;
    // Lookup key while live; empty identity once retired.
    std::string cacheKey;
    // The acquire() name it was built under (invalidateNamed's match).
    std::string opName;
    // Number of VulkanPipelinePins sets holding this pipeline.
    int64_t pinCount = 0;
    // Removed from lookup (clear / precompiled-only rebuild) but still pinned;
    // destroyed when pinCount reaches zero. Retired entries are not in lru_.
    bool retired = false;
    // Position in lru_ while live.
    std::list<uint64_t>::iterator lruPos;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout descSetLayout = VK_NULL_HANDLE;
    std::vector<uint32_t> descriptorBindings;
    uint32_t pushConstantBytes = 0;
    bool bufferAddresses = false;
    // Provenance of the exact SPIR-V this pipeline was created from: its
    // FNV-1a 64 hash (precompiled-only hits must match the bundle bytes), the
    // retained words, and the artifact key + target caps they are valid for
    // (bundle generation exports them on in-memory hits).
    uint64_t spirvHash = 0;
    std::vector<uint32_t> bytecode;
    std::string artifactKey;
    std::string evidenceIdentity;
    VulkanSpirvDiskCache::DeviceCapsKey targetCaps;
    // The emission-oracle tape of the lowering that produced `bytecode` (VulkanSpirvModule::emissionOracles), so a
    // bundle export of these words records it.
    std::string emissionOracles;
    // The emission-oracle stamp (dispatch/RuntimeOracleReplay.h emissionOracleStamp) `emissionOracles` was last
    // proven current under. A lookup under another stamp replays the tape first and retires a stale entry.
    uint64_t oracleStamp = 0;
    // SPIR-V bytes this pipeline was built from; kept after retirement drops
    // the retained words so residency accounting stays exact.
    int64_t residentBytes = 0;
  };

  // SPIR-V words (and provenance) of a pipeline evicted under the residency
  // budget, kept so the next acquire rebuilds exactly the same pipeline
  // without lowering MLIR or touching disk.
  struct EvictedPipeline {
    std::vector<uint32_t> bytecode;
    std::vector<uint32_t> descriptorBindings;
    std::string artifactKey;
    VulkanSpirvDiskCache::DeviceCapsKey targetCaps;
    std::string emissionOracles;
    uint64_t oracleStamp = 0;  // as CachedPipeline::oracleStamp
    bool bufferAddresses = false;
    std::string opName;  // as CachedPipeline::opName
  };

  using SpirvModule = VulkanSpirvModule;

  // A bundle artifact proven loadable, interface-checked and compatible with
  // this device for one (directory, pipeline identity).
  struct VerifiedBundleArtifact {
    SpirvModule spirv;
    std::string artifactKey;
    VulkanSpirvDiskCache::DeviceCapsKey targetCaps;
    uint64_t spirvHash = 0;
    uint64_t oracleStamp = 0;  // as CachedPipeline::oracleStamp, for spirv.emissionOracles
  };

  // ── Members ────────────────────────────────────────────────────────────────

  VkDevice device_;
  VkPhysicalDevice physDevice_;
  int deviceId_;
  // Sum of CachedPipeline::residentBytes over pipelines_ (live + retired but
  // still pinned). Guarded by mutex_.
  int64_t residentModuleBytes_ = 0;
  // Shared (backend-neutral) residency warn latch; see ModuleResidencyWarning.h.
  ModuleResidencyWarnLatch residencyWarn_;
  // Device-lifetime in-memory driver pipeline cache. Owned by
  // VulkanDeviceContext; internally synchronized by the driver, so both the
  // device-context and replay-handle cache instances may share it. Used only
  // when Tier-2 pipeline binaries are off; with them on, each pipeline is
  // created through its own per-entry VkPipelineCache (createComputePipeline).
  VkPipelineCache driverPipelineCache_ = VK_NULL_HANDLE;
  uint32_t apiVersion_;
  bool fp16_;
  bool storage16_;
  bool fp64_;
  uint8_t denormPreserveMask_;
  uint8_t hardwareDenormPreserveMask_;
  uint32_t hardwareDenormPreserveOps_;
  uint8_t signedZeroInfNanPreserveMask_;
  bool int64_;
  bool int8_;
  bool int16_;
  bool bufferDeviceAddress_;
  uint32_t subgroupSize_;
  uint32_t subgroupSupportedStages_;
  uint32_t subgroupSupportedOperations_;

  mutable std::mutex mutex_;
  /** id → resident pipeline (owner of the Vulkan handles; live + retired). */
  std::unordered_map<uint64_t, CachedPipeline> pipelines_;
  /** key → id of the live pipeline for that key. */
  std::map<std::string, uint64_t> pipelineCache_;
  /** Live pipeline ids, most recently used first. */
  std::list<uint64_t> lru_;
  /** key → SPIR-V of a pipeline evicted under the budget (rebuild tier). */
  std::unordered_map<std::string, EvictedPipeline> evictedPipelines_;

  /**
   * Bundle artifacts already verified for (directory '\n' pipeline key), so a
   * precompiled-only lookup touches the filesystem and hashes the module once.
   * Cleared with the lookup entries by clear()/invalidateAll().
   */
  std::map<std::string, VerifiedBundleArtifact> verifiedBundleArtifacts_;

  /** (output directory '\n' artifact key) already exported since clear(). */
  std::unordered_set<std::string> exportedArtifacts_;

  // Pins handed over by an owner destroyed while its last submission was
  // still in flight (see deferPinRelease()). The pins stay counted in
  // pipelines_ (so the pipelines stay resident) until that submission retires.
  struct DeferredPinRelease {
    std::unordered_set<uint64_t> ids;
    void* stream = nullptr;
    uint64_t streamId = 0;
    uint64_t sequence = 0;
  };
  // Leaf lock: taken after registryMutex_ when both are held, never before
  // it, and never held across a stream query or a pin release.
  mutable std::mutex deferredMutex_;
  std::vector<DeferredPinRelease> deferredPins_;
  // deferredPins_.size(), readable without the lock (acquire()'s fast path).
  std::atomic<size_t> deferredPinSets_{0};

  /** True once the submission `entry` waits on has retired (non-blocking). */
  static bool deferredSubmissionRetired(const DeferredPinRelease& entry);

  static std::mutex registryMutex_;
  static std::unordered_set<VulkanPipelineCache*> instances_;
  static std::atomic<uint64_t> totalKernelLaunches_;
  static std::atomic<uint64_t> totalCacheHits_;
  static std::atomic<uint64_t> totalPipelineCompiles_;
  static std::atomic<uint64_t> totalSpirvCompiles_;
  static std::atomic<uint64_t> nextPipelineId_;

  // ── Residency LRU helpers (all require mutex_ held) ───────────────────────────

  /** Insert a freshly built pipeline as live + most recently used. */
  CachedPipeline& insertLiveLocked(const std::string& cacheKey, CachedPipeline cp);
  /** Move a live pipeline to the most-recently-used end. */
  void touchLocked(CachedPipeline& cp);
  /** Pin `cp` into `pins` (once per set) and fill `out` from it. */
  void pinAndResolveLocked(CachedPipeline& cp, VulkanPipelinePins& pins,
                           VulkanResolvedPipeline& out);
  /** Remove a live pipeline from lookup; destroy now if unpinned. */
  void retireLocked(uint64_t id);
  /**
   * invalidateNamed's per-cache step: retire every matching live pipeline and drop every matching evicted SPIR-V
   * entry, adding each retired cache key to `retiredKeys` and each Tier-1 artifact key it names to `artifactKeys`.
   */
  void retireNamedLocked(const std::string& prefix, std::unordered_set<std::string>& retiredKeys,
                         std::unordered_set<std::string>& artifactKeys);
  /** Destroy a resident pipeline's handles and drop it from pipelines_. */
  void destroyResidentLocked(uint64_t id);
  /**
   * Evict least-recently-used unpinned live pipelines while resident bytes
   * exceed the shared budget; fire the pinned-over-budget warning when only
   * pinned ones remain over it.
   */
  void enforceBudgetLocked();
  /** Drop one pin per id (from a released VulkanPipelinePins set). */
  void unpinLocked(const std::unordered_set<uint64_t>& ids);
  /**
   * Release `ids` on `cache` if it is still alive (checked under the
   * registry mutex, which outlives every cache). Clears `ids`.
   */
  static void releasePins(VulkanPipelineCache* cache,
                          std::unordered_set<uint64_t>& ids);

  // ── Private helpers ────────────────────────────────────────────────────────

  /**
   * Lower the given textual MLIR module to SPIR-V bytecode.
   *
   * The pipeline applied is:
   *   GPU dialect → SPIR-V dialect → serialised SPIR-V binary
   *
   * The pass sequence uses MLIR public APIs only:
   *   - mlir::PassManager with convertGpuOpsToSPIRVOps and
   *     mlir::spirv::serialize.
   *
   * @param mlirModuleStr Textual MLIR module.
   * @param pushConstantBytes Size of the pipeline layout's push-constant
   *                      range. A kernel that declares a push-constant block
   *                      (see the push-constant contract above) must fit in
   *                      it; the compile fails otherwise.
   * @return              Serialized SPIR-V and its exact set-zero descriptor
   *                      bindings, or an empty result on any failure.
   */
  // The lowering itself is vulkanLowerMlirToSpirv (VulkanSpirvLowering.h), run with this device's capabilities
  // (apiVersion_/fp16_/storage16_/fp64_/denormPreserveMask_/signedZeroInfNanPreserveMask_/int64_/int8_/int16_)
  // minus what a device-profile override removes. A pass-pipeline failure is recorded here, with the failing input
  // module kept in the failed_modules directory.
  SpirvModule mlirToSpirv(const std::string& mlirModuleStr,
                          uint32_t pushConstantBytes);

  /**
   * Interface-check `spirv` and create its VkPipeline/layouts into `out`,
   * recording provenance (hash, retained words, artifact key, target caps).
   * Returns false (with the failure recorded) on any check or Vulkan failure.
   */
  bool buildCachedPipeline(const std::string& opName, SpirvModule spirv,
                           bool physicalInterface, VkDevice device,
                           uint32_t pushConstantBytes,
                           const std::string& artifactKey,
                           const VulkanSpirvDiskCache::DeviceCapsKey& targetCaps,
                           CachedPipeline& out);

  /**
   * Publish the exact SPIR-V behind `pipeline` into an explicit bundle output
   * directory under its artifact key and target caps. Requires mutex_ held.
   * Returns false (with the failure recorded) when the write fails.
   */
  bool exportPipelineArtifact(const std::string& outputDirectory,
                              const std::string& opName,
                              const CachedPipeline& pipeline,
                              const std::string& mlirModuleStr);

  /**
   * Create a Vulkan compute pipeline from the given SPIR-V bytecode.
   *
   * Steps:
   *   1. vkCreateShaderModule from spirvBytecode.
   *   2. Create a VkDescriptorSetLayout from the exact storage-buffer bindings
   *      declared by the lowered SPIR-V interface.
   *   3. vkCreatePipelineLayout from the descriptor set layout.
   *   4. vkCreateComputePipelines with the shader module at entry "main",
   *      through a VkPipelineCache seeded from this (artifactKey, device)'s
   *      Tier-2 pipeline binary (ADR 0115); a newly compiled pipeline's
   *      driver data is written back to that binary.
   *   5. vkDestroyShaderModule (the pipeline retains the compiled bytecode).
   *
   * @param opName             Op label recorded in the pipeline binary.
   * @param artifactKey        Tier-1 artifact key naming the pipeline binary;
   *                           empty means no persistence.
   * @param spirvBytecode      SPIR-V binary as a uint32_t vector.
   * @param descriptorBindings Ordered descriptor-set-zero storage bindings.
   * @param device             Logical Vulkan device.
   * @param pushConstantBytes Compute-stage push-constant range size.
   * @param outLayout          Receives the VkPipelineLayout on success.
   * @param outDescLayout      Receives the VkDescriptorSetLayout on success.
   * @return                   A valid VkPipeline on success, VK_NULL_HANDLE on
   *                           any Vulkan-API failure.
   */
  VkPipeline createComputePipeline(const std::string& opName,
                                   const std::string& artifactKey,
                                   const std::vector<uint32_t>& spirvBytecode,
                                   const std::vector<uint32_t>& descriptorBindings,
                                   VkDevice device,
                                   uint32_t pushConstantBytes,
                                   VkPipelineLayout& outLayout,
                                   VkDescriptorSetLayout& outDescLayout);

  /**
   * Destroy one CachedPipeline's Vulkan handles in reverse creation order.
   * Safe to call on a zero-initialised struct.
   */
  void destroyCachedPipeline(CachedPipeline& cp);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
#endif  // LIBND4J_VULKAN_PIPELINE_CACHE_H
