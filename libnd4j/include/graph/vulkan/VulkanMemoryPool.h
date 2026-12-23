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

#ifndef LIBND4J_VULKAN_MEMORY_POOL_H
#define LIBND4J_VULKAN_MEMORY_POOL_H

#include <system/common.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <vulkan/vulkan.h>
#include <graph/vulkan/VulkanDeviceManager.h>
// Backend-neutral failover types shared with CudaMemoryPool.
#include <memory/DeviceFailoverTypes.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------------------
// Forward declaration
// ---------------------------------------------------------------------------
namespace sd { namespace graph {
class VulkanDeviceContext;
class VulkanExecutionStream;
} }

namespace sd {
namespace graph {

// ---------------------------------------------------------------------------
// Allocation record — maps sd::Pointer → allocation details.
// Host-visible suballocations return real mapped pointers.
// DEVICE_LOCAL-only allocations return a stable registry token that must never
// be dereferenced on the host (non-null, but points into a reserved,
// never-committed token address range — see rangeIndex_/resolveRecord()).
// An interior pointer anywhere inside that allocation's token range, or
// inside a host-visible allocation's mapped range, resolves back to this
// same record via resolveRecord(), the way a real CUDA device address does.
// ---------------------------------------------------------------------------
// Out-of-memory failover placement of an allocate() result (CudaMemoryPool::
// allocateFailover analog). Both kinds are host memory mapped for the
// REQUESTING device and owned by it (deviceId, hostAllocation=false): Vulkan
// has no peer binding, so the only placement the requesting device can use
// when it is full is host-resident memory, as CUDA's non-peer branch does.
enum class VulkanFailoverPlacement : uint8_t {
  NONE = 0,       // ordinary placement on the device's own memory
  HOST_RESIDENT,  // Step 2: another device had room, but cannot be bound
                  // (CUDA: managed memory preferred on the CPU)
  PINNED_HOST     // Step 3: last resort, counted against the pinned limit
                  // (CUDA: cudaMallocHost)
};

struct VulkanAllocRecord {
  int            deviceId    = -1;
  uint32_t       memTypeIdx  = UINT32_MAX;   // VkDeviceMemory type index
  VkMemoryPropertyFlags memoryPropertyFlags = 0;
  bool           dedicated   = false;        // standalone vkAllocateMemory
  bool           hostVisible = false;        // can be host-mapped
  void*          mappedPtr   = nullptr;      // non-null when host-visible
  // Block-suballocation fields (used when !dedicated)
  void*          blockKey    = nullptr;      // ptr to the Block this belongs to
  VkDeviceSize   offsetInBlock = 0;
  // Every allocation owns one transfer/storage-capable VkBuffer.
  VkBuffer       buffer        = VK_NULL_HANDLE;
  // Preserve the exact creation/allocation contract for dedicated OPAQUE_FD imports.
  VkBufferUsageFlags bufferUsage = 0;
  VkMemoryAllocateFlags allocationFlags = 0;
  VkDevice       logicalDevice = VK_NULL_HANDLE;
  VkDeviceSize   logicalSize   = 0;  // bytes requested by the caller
  // VkBuffer extent: logicalSize padded to whole 32-bit words. Shaders
  // without 8/16-bit storage access address sub-word data through the word
  // that holds it, so descriptors must expose this extent, not logicalSize.
  VkDeviceSize   bufferSize    = 0;
  VkDeviceSize   reservedSize  = 0;  // VkMemoryRequirements::size
  // Backing allocation metadata required by Vulkan external-memory import.
  VkDeviceMemory backingMemory = VK_NULL_HANDLE;
  VkDeviceSize   backingSize   = 0;
  bool           externalShareable = false;
  // allocateHostVisible's pinned host memory. It is host memory even when its
  // memory type is also DEVICE_LOCAL, as on a device with a single memory type.
  bool           hostAllocation = false;
  // Set when allocate() could not place the request on the device's own
  // memory and the failover policy placed it in host memory instead. Such an
  // allocation is not charged to the device's pool/manager accounting;
  // PINNED_HOST is charged to the pinned-host byte count until freed.
  VulkanFailoverPlacement failoverPlacement = VulkanFailoverPlacement::NONE;
  // Monotonically increasing, process-wide counter stamped by
  // VulkanMemoryPool at every allocation registration (allocateDedicated()
  // and the block suballocator's allocate()). Exists because neither of our
  // two token spaces disambiguates "same key, different allocation":
  //   - DEVICE_LOCAL tokens are raw VA reservations from reserveTokenRange()
  //     (mmap/VirtualAlloc), and the OS is free to hand back an identical
  //     address on the very next reservation once the old one is released.
  //   - The real VkBuffer handle is reused by the driver after
  //     vkDestroyBuffer, and gets baked directly into recorded Vulkan
  //     command buffers' descriptor sets.
  // A consumer that captures a generation alongside a token/handle (see
  // VulkanSegmentRecorder::OperandBinding::generation) can detect "the token
  // compares equal, but this is actually a different, later allocation that
  // coincidentally reused the same address/handle" (ABA) by comparing
  // generations instead of relying on token/handle equality alone.
  uint64_t       generation  = 0;
  // Set by recycleSpanInQueueOrder(): the block span behind this allocation
  // was already returned to the free list (and its bytes to the device
  // accounting) at free time, in queue order. The record, its VkBuffer and its
  // token stay until the free's queue position retires; that final reclaim
  // only drops the block pin the record still holds.
  bool           spanRecycled = false;
};

// ---------------------------------------------------------------------------
// VulkanMemoryPool
//
// Mandatory block suballocator for Vulkan device memory.
//
// Design constraints from ADR-0111 §3 + §9:
//
//  - maxMemoryAllocationCount on commodity Vulkan hardware is ~4096.
//    One vkAllocateMemory per NDArray exhausts it immediately. All
//    allocations are therefore suballocated from large blocks (default
//    BLOCK_SIZE = 64 MiB, tunable at construction), with dedicated
//    allocations only above DEDICATED_THRESHOLD (default = block/2).
//
//  - Placement follows CUDA. On a discrete GPU an allocation is plain
//    DEVICE_LOCAL memory from the device's main (largest) device-local heap —
//    the cudaMalloc analog — never the small host-visible PCIe BAR window, and
//    it is never host-mapped: every host transfer is staged through
//    VulkanExecutionStream's host-visible staging buffers (cudaMemcpyAsync
//    through pinned memory). Only a UMA device (VulkanDeviceCaps::uma) uses a
//    HOST_VISIBLE|DEVICE_LOCAL type and maps it, because there that memory is
//    the device's own memory (the managed/unified-memory analog). The choice
//    is made per device from that device's own caps.
//
//  - Exhaustion follows CudaMemoryPool::allocateFailover, through the shared
//    backend-neutral policy in memory/DeviceFailoverPolicy.h:
//      Step 1: on an out-of-memory result the pool releases its own unused
//              cached blocks on that device and retries (trimPool-and-retry);
//              skipped on the proactive soft-limit route.
//      Step 2: every other device (never excluded ones, never the requesting
//              one) is probed after trimming its pool; candidates must keep
//              the shared failover floor and are ordered peers first, then by
//              free memory. Vulkan has no peer binding, so every candidate is
//              non-peer and — exactly like CUDA's non-peer branch — the
//              allocation becomes host-resident memory mapped for the
//              REQUESTING device (VulkanFailoverPlacement::HOST_RESIDENT).
//      Step 3: last resort host memory for the requesting device, admitted
//              against MemoryCounter's HOST group and the pinned-host limit
//              (VulkanFailoverPlacement::PINNED_HOST, counted in
//              getPinnedHostBytesUsed()).
//    A registered memory-pressure callback can veto steps 2/3. If every step
//    fails the allocation fails with an out-of-memory error naming the device,
//    memory type, heap, heap budget/usage, and request size
//    (lastAllocationError(), the cudaErrorMemoryAllocation analog).
//
//  - Proactive routes follow CudaMemoryPool::allocate. The soft limit
//    (setSoftLimitPercent, SD_CUDA_SOFT_LIMIT_PERCENT) and the per-process
//    device budget (Environment::maxDeviceMemory, SD_MAX_DEVICE_BYTES: this
//    device's pool-used bytes + request > budget) send the request through
//    the failover policy before any local attempt (skipping Step 1); when it
//    finds no placement the request falls through to the device's own memory.
//    The only hard limits are Step 3's host-group and pinned-host limits: a
//    breach fails the allocation on every route (CUDA throws there). Every
//    failover placement is recorded on the allocation
//    (getAllocationFailoverPlacement) and every failover or routed placement
//    is reported by lastAllocationError(). The absence of compatible
//    device-local memory is a hard topology failure.
//
//  - Fence-deferred frees: free() enqueues onto a per-device retire list
//    stamped with a timeline value.  sweep(device, completedTimeline) reclaims
//    entries whose stamp has been passed.  Until VulkanDeviceContext provides
//    real timeline semaphores the caller passes epoch values from
//    vkDeviceWaitIdle-backed accounting — replaced transparently in Task 2.
//
//  - Pointer registry: every returned sd::Pointer maps to a VulkanAllocRecord.
//    Host-visible suballocations return the actual mapped pointer.
//    DEVICE_LOCAL-only returns a unique token from a reserved address range
//    sized to the allocation (never dereferenced on the host). Either kind of
//    pointer, or any interior pointer inside its reserved/mapped range,
//    resolves back to its VulkanAllocRecord plus byte offset via
//    resolveRecord() / rangeIndex_.
//
// Thread safety: all public methods are thread-safe (mutex per device + global
// alloc-registry mutex).
// ---------------------------------------------------------------------------
class SD_LIB_EXPORT VulkanMemoryPool {
 public:
#if defined(__ANDROID__)
  // On Android UMA every block is persistently vkMapMemory'd and charged to
  // app RSS immediately, while LMKD kills the process before vkAllocateMemory
  // fails. Use 16 MiB slabs (8 MiB dedicated threshold) to avoid pinning large
  // partially-empty slabs in physical RAM.
  static constexpr VkDeviceSize kDefaultBlockSize = 16ull * 1024 * 1024;
#else
  // Default block size: 64 MiB.
  static constexpr VkDeviceSize kDefaultBlockSize = 64ull * 1024 * 1024;
#endif

  // Dedicated allocation threshold: allocations larger than this bypass
  // block suballocation and get their own vkAllocateMemory call.
  // Default = block / 2 (8 MiB on Android, 32 MiB on desktop).
  static constexpr VkDeviceSize kDefaultDedicatedThreshold = kDefaultBlockSize / 2;

  /**
   * Construct the pool.
   * @param blockSize          VkDeviceMemory block size for suballocation.
   * @param dedicatedThreshold Allocations above this use dedicated memory.
   */
  explicit VulkanMemoryPool(VkDeviceSize blockSize          = kDefaultBlockSize,
                            VkDeviceSize dedicatedThreshold = kDefaultDedicatedThreshold);
  ~VulkanMemoryPool();

  /**
   * Wait for pool devices to become idle and release all pool allocations.
   * Safe to call repeatedly and used by the backend lifecycle before DSO unload.
   */
  void shutdown();

  // ── Backend suspension (vulkanSuspend) ──────────────────────────────────────────
  //
  // Re-armable counterpart of shutdown(): returns every byte of Vulkan memory
  // to the driver so the logical devices can be destroyed, while the pool
  // itself stays usable (allocations after vulkanResume() create fresh blocks
  // on the fresh logical devices).
  //
  // The caller (vulkanSuspend) has already drained every queue and released
  // every DataBuffer special and resident cache, so what is still registered
  // here is owned by caches that hold raw pool pointers and release them
  // later (shape/TAD/constant-space caches, workspaces). Each such
  // allocation becomes an INVALIDATED pointer (a tombstone): its VkBuffer and
  // memory are gone and it no longer resolves via resolveRecord()/
  // getDeviceId(), but its address stays reserved (DEVICE_LOCAL token ranges
  // keep their reservation; UMA mapped ranges are re-reserved PROT_NONE
  // after unmapping when the OS allows it; where the OS refuses, invariant 1
  // under "Allocation identity" below still keeps every later allocation off
  // it) so no later allocation can reuse it, and the owner's eventual
  // free()/freeImmediate()/freeSynchronized()/releaseInvalidated()/
  // consumeStaleOrInvalidated() consumes it silently. Content of an invalidated
  // allocation is NOT preserved: an owner that needs its data again must
  // re-create it (see isInvalidatedAllocation()).
  //
  // Returns the number of allocations invalidated. Not thread-safe against
  // concurrent allocation; the backend must be quiescent.
  uint64_t suspendRelease();

  /**
   * Consume one invalidated (tombstoned) pointer: release its address
   * reservation. Returns false when ptr is not an invalidated allocation.
   */
  bool releaseInvalidated(void* ptr);

  /** Whether ptr (an allocation base) was invalidated by suspendRelease(). */
  bool isInvalidatedAllocation(const void* ptr) const;

  /** Invalidated allocations not yet released by their owners. */
  uint64_t invalidatedAllocationCount() const;

  /** Live (registered, not invalidated) allocations across all devices. */
  uint64_t liveAllocationCount() const;

  // ── Allocation identity across suspension ───────────────────────────────
  //
  // An allocation's identity is (base address, generation), the generation
  // being VulkanAllocRecord::generation (a tombstone keeps it). Two
  // invariants make it impossible for the owner of a stale pointer to free
  // or corrupt a later allocation:
  //
  //  1. No live allocation ever overlaps a tombstone. allocate() and
  //     allocateHostVisible() check every fresh placement against the
  //     outstanding tombstone ranges. A placement that overlaps one (only
  //     possible when suspendRelease() could not re-reserve a UMA range and
  //     the driver mapped new memory there) is QUARANTINED: it stays
  //     allocated, so the driver cannot hand those addresses out again, is
  //     never returned to a caller, and the request is placed again. A
  //     quarantined placement is reclaimed once every tombstone it overlaps
  //     has been consumed. So while an owner still holds an invalidated
  //     pointer, even its address-only free can only reach its own
  //     tombstone, never a live allocation.
  //  2. Frees that carry the generation recorded when the allocation was
  //     made (VulkanPointerDeallocator, VulkanExecutionStream::
  //     retireAllocation()'s deferred frees, the retire list,
  //     vulkanFreeDeviceGeneration) act only on that exact identity: a
  //     generation that is not the current one at that address is a no-op,
  //     counted by staleGenerationFreeCount(), even after the address was
  //     reused.

  /** Generation of the live or invalidated allocation whose base is ptr; 0 when none. */
  uint64_t allocationGeneration(const void* ptr) const;

  /**
   * First step of a generation-checked free. Returns true when the free is
   * complete without touching any live allocation: ptr was invalidated with
   * exactly this generation (its reservation is released), or ptr's current
   * identity is not `generation` (a stale free: a counted no-op). Returns
   * false only when ptr is the live allocation of exactly this generation,
   * which the caller then frees through its normal (fence-ordered) path.
   * generation == 0 is the address-only form, equivalent to
   * releaseInvalidated(ptr).
   */
  bool consumeStaleOrInvalidated(void* ptr, uint64_t generation);

  /**
   * freeImmediate() of exactly (ptr, generation): reclaims ptr or consumes
   * its tombstone only when its identity is still `generation`; otherwise a
   * counted no-op. Returns whether anything was released. Same
   * device-idle precondition as freeImmediate().
   */
  bool freeImmediateIfGeneration(void* ptr, uint64_t generation);

  /**
   * Stream-ordered reuse of a freed allocation's memory (the cudaFreeAsync
   * analog: freed memory is reusable by work ordered after the free).
   *
   * Called by VulkanExecutionStream::retireAllocation once the generation-
   * checked free of (ptr, generation) is attached to a queue position after
   * every submission that can still touch ptr. Every later access to device
   * memory on this device runs on the same canonical queue and opens with a
   * global pipeline barrier whose first scope covers all earlier compute and
   * transfer work (VulkanExecutionStream's transfer barriers, the replay
   * handle's leading barrier, the prescan's leading barrier), so memory a new
   * allocation is handed now is first written strictly after the old
   * allocation's last queued read or write -- even while that work still
   * waits in an open deferred batch (VulkanDeviceContext::
   * beginDeferredSubmission), whose completion is otherwise unbounded.
   *
   * Only the block span returns now: the new allocation aliases that memory
   * through its own VkBuffer (Vulkan permits aliasing buffers over the same
   * memory range). The old record keeps its VkBuffer, which pending command
   * buffers still bind, its token and a pin on its block until the deferred
   * free retires it.
   *
   * Eligible: a live device-local block suballocation of exactly
   * `generation` that the host never maps (not host-visible, not a host or
   * failover placement) and that no other device or API imports (not
   * external-shareable). Anything else is left to the deferred free; returns
   * whether the span was recycled.
   */
  bool recycleSpanInQueueOrder(void* ptr, uint64_t generation);

  /** Spans returned by recycleSpanInQueueOrder() since process start. */
  uint64_t queueOrderedSpanReuseCount() const {
    return queueOrderedSpanReuses_.load(std::memory_order_relaxed);
  }

  /** Generation-checked frees that were no-ops because the identity was stale. */
  uint64_t staleGenerationFreeCount() const {
    return staleGenerationFrees_.load(std::memory_order_relaxed);
  }
  /** Fresh placements quarantined because they overlapped a tombstone (invariant 1). */
  uint64_t tombstoneCollisionCount() const {
    return tombstoneCollisions_.load(std::memory_order_relaxed);
  }
  /** Quarantined placements not yet reclaimed. */
  uint64_t quarantinedAllocationCount() const;

  // Non-copyable
  VulkanMemoryPool(const VulkanMemoryPool&) = delete;
  VulkanMemoryPool& operator=(const VulkanMemoryPool&) = delete;

  /**
   * Allocate `bytes` bytes for `deviceId`.
   *
   * Selects the device's DEVICE_LOCAL memory type (see the placement notes
   * above). When that memory is exhausted, or the soft limit or device budget
   * routes the request, the failover policy (Steps 1-3 above) may place the
   * allocation in host memory mapped for `deviceId`. Returns nullptr on an
   * OOM no failover step could satisfy, a host/pinned-host limit breach, or
   * an incompatible device memory topology; lastAllocationError() then
   * describes the cause.
   * The returned pointer is either a real mapped address (UMA devices only)
   * or a unique token into a reserved address range sized to `bytes`
   * (discrete devices); an interior pointer `base + byteOffset` is valid
   * and resolves via resolveRecord().
   *
   * @param deviceId  Target device (0-based).
   * @param bytes     Requested size in bytes.
   * @param alignment Required alignment; 0 defaults to minStorageBufferAlignment
   *                  queried from the physical device.
   */
  void* allocate(int deviceId, VkDeviceSize bytes, VkDeviceSize alignment = 0);

  /**
   * Allocate a persistently mapped transfer buffer from a memory type that is
   * explicitly HOST_VISIBLE and HOST_COHERENT. This is the Vulkan equivalent
   * of CUDA pinned host memory; it never changes placement to DEVICE_LOCAL.
   */
  void* allocateHostVisible(int deviceId, VkDeviceSize bytes);

  /**
   * Why the calling thread's most recent allocate()/allocateHostVisible()
   * returned nullptr (out-of-memory with device/heap/size, host/pinned limit,
   * topology), like cudaGetLastError after a failed cudaMalloc. After a
   * successful allocate() that took a failover placement, or that a soft
   * limit/budget route sent back to device memory, it describes that
   * placement (what triggered it and the CHOSEN placement); empty after an
   * ordinary success.
   */
  static std::string lastAllocationError();

  // ── Out-of-memory failover controls (CudaMemoryPool parity) ─────────────

  /** Host bytes currently held by PINNED_HOST failover allocations. */
  uint64_t getPinnedHostBytesUsed() const {
    return pinnedHostBytesUsed_.load(std::memory_order_relaxed);
  }
  /** Limit for PINNED_HOST failover bytes; 0 = unlimited. */
  uint64_t getPinnedHostBytesLimit() const {
    return pinnedHostBytesLimit_.load(std::memory_order_relaxed);
  }
  void setPinnedHostBytesLimit(uint64_t maxBytes) {
    pinnedHostBytesLimit_.store(maxBytes, std::memory_order_relaxed);
  }
  /** Whether ptr is a live PINNED_HOST failover allocation. */
  bool isPinnedHostAllocation(void* ptr) const;

  /**
   * Proactive soft limit: when the device's main heap usage reaches this
   * percentage, allocate() routes to the failover policy first
   * (skipSameDeviceRetry) and falls back to a local attempt if it finds no
   * placement. 0 = disabled (default), clamped to [0, 100].
   */
  void setSoftLimitPercent(int percent);
  int getSoftLimitPercent() const {
    return softLimitPercent_.load(std::memory_order_relaxed);
  }

  /** Devices failover must never use as a candidate. */
  void addExcludedFailoverDevice(int deviceId);
  void removeExcludedFailoverDevice(int deviceId);
  void clearExcludedFailoverDevices();
  bool isDeviceExcludedFromFailover(int deviceId) const;

  /** Callback consulted before any failover placement; false vetoes it. */
  void setMemoryPressureCallback(sd::memory::MemoryPressureCallback callback);
  bool wasMemoryPressureDetected() const {
    return memoryPressureDetected_.load(std::memory_order_relaxed);
  }
  void clearMemoryPressureFlag() {
    memoryPressureDetected_.store(false, std::memory_order_relaxed);
  }
  sd::memory::MemoryPressureEvent getLastMemoryPressureEvent() const;

  /**
   * Enqueue ptr for deferred release at timeline value `timelineValue`.
   * The actual vkFreeMemory / suballocator reclaim happens in sweep().
   * Returns false if ptr is not known to this pool.
   */
  bool free(void* ptr, uint64_t timelineValue = 0);

  /**
   * Reclaim all retire-list entries for `deviceId` whose stamp <= completedTimeline.
   * Call after confirming the GPU has reached that timeline value
   * (initially via vkDeviceWaitIdle epoch accounting; later via real timeline
   * semaphore signals from VulkanDeviceContext).
   */
  void sweep(int deviceId, uint64_t completedTimeline);

  /**
   * Convenience: reclaim immediately after the caller has proven the owning
   * device is idle. Used internally by freeSynchronized and by shutdown code.
   */
  void freeImmediate(void* ptr);

  /**
   * Wait for all work on the owning logical device, then reclaim ptr.
   * This is the correctness-preserving release path until every Vulkan
   * submission carries a per-allocation timeline stamp.
   */
  bool freeSynchronized(void* ptr);

  /**
   * Copy the allocation record into caller-owned storage.
   * Returns false if the pointer is not known to this pool.
   * Accepts an interior (view) pointer, like resolveRecord(), but discards
   * the byte offset; callers that need the offset must use resolveRecord().
   */
  bool queryRecord(void* ptr, VulkanAllocRecord& record) const;

  static constexpr size_t kGenerationBandShift = 6;   // 64 allocations per band
  static constexpr size_t kGenerationBandCount = 256; // 16,384 allocations before wrap

  static inline size_t generationBand(uint64_t generation) {
    return static_cast<size_t>((generation >> kGenerationBandShift) & (kGenerationBandCount - 1u));
  }

  /**
   * Monotonically incremented whenever the entire registry is cleared
   * (shutdown/suspend). Paired with generationBandEpoch() below so replay
   * consumers can verify in O(bands) atomic loads (~10ns) that none of their
   * captured allocations were freed/quarantined/reused since last validation,
   * without taking registryMtx_ thousands of times per token.
   */
  uint64_t registryClearEpoch() const {
    return registryClearEpoch_.load(std::memory_order_acquire);
  }

  uint64_t generationBandEpoch(size_t band) const {
    return generationBandEpochs_[band & (kGenerationBandCount - 1u)].load(std::memory_order_acquire);
  }

  /**
   * Resolve any pointer previously returned by allocate()/allocateHostVisible(),
   * OR a pointer interior to such an allocation (e.g. a view's
   * `base + byteOffset`), to its owning VulkanAllocRecord plus the byte offset
   * of `ptr` within that allocation. This mirrors a real CUDA device address,
   * where `base + offset` is itself a valid pointer the pool can resolve back
   * to (allocation, offset) — Vulkan's opaque DEVICE_LOCAL tokens otherwise
   * could not support interior pointers at all.
   *
   * Returns false if ptr is nullptr or outside every known allocation's
   * reserved range.
   */
  bool resolveRecord(void* ptr, VulkanAllocRecord& record, VkDeviceSize& byteOffset) const;

  /** Checked synchronous transfers matching NativeOps memcpy directions. */
  bool copyHostToDevice(void* dstDevice, const void* srcHost, VkDeviceSize bytes);
  bool copyDeviceToHost(void* dstHost, void* srcDevice, VkDeviceSize bytes);
  bool copyDeviceToDevice(void* dstDevice, void* srcDevice, VkDeviceSize bytes);

  /** Stream-ordered transfer primitives used by NativeOps and DataBuffer. */
  bool copyHostToDeviceAsync(void* dstDevice, const void* srcHost,
                             VkDeviceSize bytes, VulkanExecutionStream* stream,
                             VkDeviceSize dstOffset = 0,
                             VkDeviceSize srcOffset = 0);
  bool copyDeviceToHostAsync(void* dstHost, void* srcDevice,
                             VkDeviceSize bytes, VulkanExecutionStream* stream,
                             VkDeviceSize dstOffset = 0,
                             VkDeviceSize srcOffset = 0);
  /**
   * Copy between allocations `stream`'s device can read directly. Overlapping
   * ranges of one allocation copy as if through a temporary buffer.
   */
  bool copyDeviceToDeviceAsync(void* dstDevice, void* srcDevice,
                               VkDeviceSize bytes, VulkanExecutionStream* stream,
                               VkDeviceSize dstOffset = 0,
                               VkDeviceSize srcOffset = 0);

  /**
   * Copy from an allocation on another device through host memory, for devices
   * with no direct path (VulkanExecutionStream::canReadDirectly). The source is
   * read in chunks on its own device's queue, after that device's earlier work,
   * and each chunk is staged for `stream`, the destination's, when its upload
   * is enqueued. Returns once the source has been read; the uploads complete on
   * `stream`.
   */
  bool copyDeviceToDeviceThroughHost(void* dstDevice, void* srcDevice,
                                     VkDeviceSize bytes,
                                     VulkanExecutionStream* stream,
                                     VkDeviceSize dstOffset = 0,
                                     VkDeviceSize srcOffset = 0);

  /**
   * Whether the host may read or write through ptr: memory the pool does not
   * know, or a pool allocation with a host mapping. A device-local
   * allocation's pointer is a registry token and must never be dereferenced.
   */
  bool isHostAddressable(const void* ptr) const;

  /** Fill a device allocation with the low byte of value. */
  bool fill(void* dstDevice, int value, VkDeviceSize bytes);
  bool fillAsync(void* dstDevice, int value, VkDeviceSize bytes,
                 VulkanExecutionStream* stream);

  /** Active allocation bytes and reserved Vulkan block/dedicated bytes. */
  bool getMemoryPoolStats(int deviceId, uint64_t& usedBytes,
                          uint64_t& reservedBytes) const;

  /** Bytes and free spans immediately reusable by the block suballocator. */
  bool getReusablePoolStats(int deviceId, uint64_t& reusableBytes,
                            uint64_t& reusableSpanCount) const;

  /** Lifetime successful allocation requests and requests served by an existing block. */
  bool getLifetimeAllocationStats(int deviceId, uint64_t& totalAcquired,
                                  uint64_t& totalReused) const;

  /** Release completely unused blocks on a device; never waits for the queue. */
  uint64_t trim(int deviceId, uint64_t minimumBytesToKeep = 0);

  /**
   * Approximate free memory for `deviceId`.
   * Uses VK_EXT_memory_budget when available on the device, otherwise
   * total – pool-tracked usage.
   */
  uint64_t getFreeMemory(int deviceId) const;

  /**
   * Return device id for a pointer previously allocated by this pool.
   * Returns -1 if not found.
   */
  int getDeviceId(void* ptr) const;

  /** Exact VkMemoryPropertyFlags of the allocation's owning memory type. */
  int getAllocationMemoryPropertyFlags(void* ptr, int deviceId) const;

  /**
   * The allocation's VulkanFailoverPlacement as an int (NONE=0,
   * HOST_RESIDENT=1, PINNED_HOST=2), or -1 when deviceId does not own ptr.
   */
  int getAllocationFailoverPlacement(void* ptr, int deviceId) const;

  /**
   * Expose the transfer/storage VkBuffer owned by an allocation.
   * Returns VK_NULL_HANDLE for an unrecognized pointer.
   */
  VkBuffer getBuffer(void* ptr) const;

  // ── Allocation observability API ───────────────────────────────────────

  /**
   * Gap M1: Return the block id for a suballocated pointer (ptr must be a
   * value previously returned by allocate()).  Block ids are stable integers
   * assigned in creation order within each device's pool.  Returns -1 when:
   *   - the allocation is dedicated (not suballocated from a block),
   *   - ptr is not known to this pool.
   */
  int getBlockId(void* ptr) const;

  /**
   * Gap M4: Return the number of retire-list entries pending reclaim for
   * deviceId.  Returns 0 if deviceId is out of range or no frees are pending.
   */
  int getRetireListPendingCount(int deviceId) const;

  /** Singleton accessor (one pool per process). */
  static VulkanMemoryPool& getInstance();

 private:
  // ── Free-list block suballocator ──────────────────────────────────────
  // Each Block holds one vkAllocateMemory call.  Free spans within the block
  // are tracked as {offset, size} in a sorted free-list.
  struct FreeSpan {
    VkDeviceSize offset;
    VkDeviceSize size;
  };

  struct Block {
    VkDevice       logicalDevice  = VK_NULL_HANDLE;
    VkDeviceMemory memory         = VK_NULL_HANDLE;
    VkDeviceSize   blockSize      = 0;
    uint32_t       memTypeIdx     = UINT32_MAX;
    int            deviceId       = -1;
    bool           hostVisible    = false;
    bool           externalShareable = false;
    void*          mappedBase     = nullptr;   // persistent map if host-visible
    std::vector<FreeSpan> freeList;            // sorted by offset
    size_t         activeAllocs   = 0;         // suballocations alive in this block

    // Try to suballocate `size` bytes with `align` from this block's free-list.
    // Returns UINT64_MAX on failure, else offset within block.
    VkDeviceSize tryAllocate(VkDeviceSize size, VkDeviceSize align);

    // Return a span back to the free-list (merge adjacent spans) and drop the
    // allocation's pin on the block.
    void reclaim(VkDeviceSize offset, VkDeviceSize size);

    // Return a span back to the free-list (merge adjacent spans) while the
    // allocation keeps its pin: a buffer bound to the span is still alive.
    void returnSpan(VkDeviceSize offset, VkDeviceSize size);
  };

  // All blocks for one (device, memTypeIdx) pair.
  struct MemTypePool {
    std::vector<std::unique_ptr<Block>> blocks;
  };

  // Per-device state (mutex-protected).
  struct DeviceState {
    mutable std::mutex              mtx;
    // key = memTypeIdx
    std::unordered_map<uint32_t, MemTypePool> pools;
    // Active bytes and bytes reserved from the Vulkan allocator.
    std::atomic<uint64_t>           trackedBytes{0};
    std::atomic<uint64_t>           reservedBytes{0};
    std::atomic<uint64_t>           totalAcquired{0};
    std::atomic<uint64_t>           totalReused{0};

    // ── Retire list for deferred frees ──────────────────────────────────
    struct RetireEntry {
      void*    ptr;          // pointer returned to caller
      uint64_t timelineStamp;
      uint64_t generation = 0;  // identity at enqueue; reclaim is generation-checked
    };
    std::deque<RetireEntry> retireList;

    // ── Dedicated-allocation memory map ─────────────────────────────────
    // For dedicated (non-suballocated) allocations, the VkDeviceMemory
    // handle is stored here keyed by the pointer returned to the caller.
    std::unordered_map<void*, VkDeviceMemory> dedicatedMemMap;

    // ── T2 observability: block-id registry (Gap M1) ─────────────────────
    // Maps blockKey (Block*) → stable integer block id assigned at creation.
    std::unordered_map<void*, int>  blockIds;
    int                             nextBlockId{0};
  };

  // ── Internal helpers ────────────────────────────────────────────────────

  // Return the lazily-created state for deviceId. Caller must hold devicesMtx_.
  DeviceState* ensureDeviceState(int deviceId);

  // Find or create a block for (deviceId, memTypeIdx) capable of
  // suballocating `size` bytes with `alignment`.
  // Returns {block_ptr, offset} or {nullptr, 0} on OOM.
  std::pair<Block*, VkDeviceSize> findOrCreateBlock(
      DeviceState& state, int deviceId, uint32_t memTypeIdx,
      VkDeviceSize size, VkDeviceSize alignment);

  // Create a brand-new block of blockSize_ for (device, memTypeIdx).
  // outOfMemory reports whether a failure was heap exhaustion (retryable
  // after releasing unused cached blocks) rather than another error.
  std::unique_ptr<Block> makeBlock(int deviceId, VkDevice logDev,
                                   VkPhysicalDevice phys,
                                   uint32_t memTypeIdx, VkDeviceSize blockSize,
                                   bool& outOfMemory);

  // Free every block of `state` with no live suballocation while reserved
  // bytes exceed minimumBytesToKeep. Caller holds devicesMtx_ and state.mtx.
  uint64_t releaseUnusedBlocksLocked(DeviceState& state,
                                     uint64_t minimumBytesToKeep = 0);

  // Allocate and bind dedicated memory for a large logical buffer.
  // failoverPlacement != NONE marks a failover host allocation: it is not
  // charged to the device's pool/manager accounting and is not retried after
  // trimming device blocks (that would not free host memory).
  void* allocateDedicated(int deviceId, VkDevice logDev, VkBuffer buffer,
                          uint32_t memTypeIdx,
                          VkMemoryPropertyFlags memoryPropertyFlags,
                          VkDeviceSize logicalSize,
                          VkDeviceSize reservedSize, bool hostVisible,
                          bool externalShareable, bool hostAllocation,
                          VulkanFailoverPlacement failoverPlacement =
                              VulkanFailoverPlacement::NONE);

  // allocate()'s placement on the device's own memory (the cudaMallocAsync
  // attempt, including the in-place trim-and-retry that is failover Step 1).
  // Sets outOfMemory when the failure was heap exhaustion — the only failure
  // the failover policy handles. Holds no pool lock on return.
  void* allocateOnDevice(int deviceId, VkDeviceSize bytes,
                         VkDeviceSize alignment, bool& outOfMemory);

  // CudaMemoryPool::allocateFailover port (Steps 1-3, see the class notes).
  // Returns nullptr when no step placed the allocation.
  // When allowHostFallback is false (proactive soft-limit peer routing), Step 3
  // host fallback is skipped so callers fall through to local device allocation
  // when no other GPU can take the request.
  void* allocateFailover(int deviceId, VkDeviceSize bytes,
                         VkDeviceSize alignment, bool skipSameDeviceRetry,
                         bool allowHostFallback = true);

  // Host memory mapped for deviceId, recorded as a device allocation of
  // deviceId with the given failover placement.
  void* allocateHostResident(int deviceId, VkDeviceSize bytes,
                             VulkanFailoverPlacement placement);

  // HOST_VISIBLE|HOST_COHERENT memory type that is NOT device-local (system
  // RAM, never the PCIe BAR), preferring HOST_CACHED. UINT32_MAX if none.
  static uint32_t findHostResidentMemoryType(VkPhysicalDevice physDev,
                                             uint32_t typeFilter);

  // Free/total bytes of deviceId's main device-local heap (the heap
  // allocate() places tensors in), from VK_EXT_memory_budget when available.
  bool mainDeviceHeapMemory(int deviceId, uint64_t& freeBytes,
                            uint64_t& totalBytes) const;

  // Find the best compatible memory type for a VkMemoryRequirements bit mask.
  static uint32_t findMemoryType(VkPhysicalDevice physDev, uint32_t typeFilter,
                                 VkMemoryPropertyFlags required,
                                 VkMemoryPropertyFlags preferred = 0);

  // Memory type for ordinary device tensors. UMA: a HOST_VISIBLE|COHERENT
  // DEVICE_LOCAL type. Discrete: a DEVICE_LOCAL type in the largest
  // device-local heap, preferring one that is not host visible.
  static uint32_t findDeviceMemoryType(VkPhysicalDevice physDev,
                                       uint32_t typeFilter, bool uma);

  // Legacy one-shot helpers retained only for source compatibility while all
  // public transfers route through VulkanExecutionStream.
  struct StagingBuffer {
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
  };
  bool createStagingBuffer(int deviceId, VkDeviceSize bytes,
                           VkBufferUsageFlags usage, StagingBuffer& staging);
  static void destroyStagingBuffer(StagingBuffer& staging);
  bool submitCopy(int deviceId, VkBuffer src, VkBuffer dst, VkDeviceSize bytes);
  bool submitFill(int deviceId, VkBuffer dst, VkDeviceSize bytes, uint32_t pattern);
  bool waitForDevice(int deviceId);

  // Query default alignment for storage buffers on physDev.
  static VkDeviceSize defaultAlignment(VkPhysicalDevice physDev);

  // Emit DSP_DIAG(MEMORY, ...) for a placement decision.
  static void diagPlacement(int deviceId, VkDeviceSize bytes,
                            const char* memoryType, uint32_t memTypeIdx,
                            uint32_t heapIndex);

  // Perform actual reclaim of one pointer (called from sweep/freeImmediate).
  // expectedGeneration != 0 makes it generation-checked (a stale identity is
  // a counted no-op). Returns whether memory was reclaimed or a tombstone
  // consumed.
  bool doReclaim(void* ptr, bool updateManagerAccounting = true,
                 uint64_t expectedGeneration = 0);

  // allocate()/allocateHostVisible() bodies. The public entry points wrap
  // them in placeAvoidingTombstones() (allocation identity invariant 1).
  void* allocatePlacement(int deviceId, VkDeviceSize bytes, VkDeviceSize alignment);
  void* allocateHostVisiblePlacement(int deviceId, VkDeviceSize bytes);
  template <typename Place>
  void* placeAvoidingTombstones(Place&& place, int deviceId, VkDeviceSize bytes,
                                const char* entryPoint);
  // Moves the just-registered ptr into quarantine_ when it overlaps a
  // tombstone; returns whether it did.
  bool quarantineIfOverlapsTombstone(void* ptr);
  // Whether [base, base+bytes) overlaps a tombstone. Caller holds registryMtx_.
  bool overlapsTombstoneLocked(uintptr_t base, VkDeviceSize bytes) const;
  // Reclaim quarantined placements whose tombstones were all consumed (they
  // were never handed out, so no GPU work references them). Caller holds
  // devicesMtx_ and NOT registryMtx_.
  void reclaimReleasedQuarantineLocked();
  // Generation-checked tombstone consumption. Caller holds registryMtx_.
  // Returns 1 consumed, 0 no tombstone at ptr, -1 tombstone of another
  // generation (stale, counted).
  int releaseInvalidatedIfGenerationLocked(void* ptr, uint64_t generation);

  // ── Range-based token resolution (Option A) ───────────────────────────────
  //
  // A DEVICE_LOCAL-only allocation has no host-dereferenceable address, so the
  // pool previously handed out a 1-byte sentinel "token" per allocation; a
  // token could only ever be resolved by exact match, so `token + offset`
  // (an interior/view pointer) resolved to nothing. Real CUDA/host addresses
  // do not have this problem: `base + offset` is itself a valid pointer.
  //
  // Here every allocation (device-local token OR real host-visible mapped
  // pointer) reserves a token RANGE as large as its logical byte size, via
  // reserveTokenRange()/releaseTokenRange() below. The range is an
  // address-space-only reservation (PROT_NONE/MAP_NORESERVE on POSIX,
  // MEM_RESERVE/PAGE_NOACCESS on Windows for the device-local case); it never
  // commits real memory and is never dereferenced. rangeIndex_ maps each
  // allocation's base address to its reserved size so resolveRecordLocked()
  // can take any pointer, find the allocation whose range contains it via
  // upper_bound(), and return (record, byteOffset) — the same
  // std::map + upper_bound pattern CudaMemoryPool uses for its own interior
  // pointers. rangeIndex_ shares registryMtx_ with registry_ because the two
  // are always inserted into / erased from together.

  // Reserve a non-dereferenceable, non-committed address range of at least
  // `bytes`. Returns nullptr on reservation failure. Does not touch pool
  // state; callers insert the result into registry_/rangeIndex_ themselves.
  static void* reserveTokenRange(VkDeviceSize bytes);

  // Release a range previously returned by reserveTokenRange(). No-op if
  // base is nullptr.
  static void releaseTokenRange(void* base, VkDeviceSize bytes);

  // resolveRecord()'s implementation. Caller must already hold registryMtx_.
  bool resolveRecordLocked(const void* ptr, VulkanAllocRecord& record,
                           VkDeviceSize& byteOffset) const;

  // releaseInvalidated()'s implementation. Caller holds registryMtx_. Also
  // moves quarantined placements that no longer overlap any tombstone back
  // into registry_ and onto releasedQuarantine_ for
  // reclaimReleasedQuarantineLocked().
  bool releaseInvalidatedLocked(void* ptr);

  // Re-reserve [base, base+bytes) (page-rounded) as an inaccessible,
  // uncommitted range after the driver unmapped it, so the address of an
  // invalidated UMA allocation cannot be handed out again. Returns the
  // reservation key (rounded base) or 0 when the OS refused the exact range.
  static uintptr_t reserveExactRange(const void* base, VkDeviceSize bytes,
                                     VkDeviceSize& reservedBytes);
  static void releaseExactRange(uintptr_t key, VkDeviceSize reservedBytes);

  // An allocation invalidated by suspendRelease() (see there).
  struct Tombstone {
    int          deviceId = -1;
    VkDeviceSize logicalSize = 0;
    bool         tokenRange = false;    // DEVICE_LOCAL token range still reserved
    uintptr_t    hostRangeKey = 0;      // shared UMA re-reservation, 0 = none
    uint64_t     generation = 0;
  };
  struct HostRangeReservation {
    VkDeviceSize bytes = 0;
    size_t       refs = 0;
  };

  // ── State ───────────────────────────────────────────────────────────────
  std::once_flag shutdownFlag_;
  VkDeviceSize blockSize_;
  VkDeviceSize dedicatedThreshold_;

  // Per-device pools (indexed by deviceId, lazily grown).
  mutable std::mutex devicesMtx_;
  std::vector<std::unique_ptr<DeviceState>> deviceStates_;

  // Global pointer → record registry (separate lock from per-device state
  // to avoid lock-ordering issues with block operations).
  mutable std::mutex registryMtx_;
  std::unordered_map<void*, VulkanAllocRecord> registry_;

  // Process-wide allocation generation counter. Stamped into every
  // VulkanAllocRecord at registration time (see VulkanAllocRecord::generation)
  // so a consumer that captured (token, generation) at bind/capture time can
  // tell a live allocation from a later, different one that happened to reuse
  // the same token/handle (ABA). Starts at 1 so a zero-initialized/never-set
  // captured generation always compares as stale.
  std::atomic<uint64_t> nextGeneration_{1};
  std::atomic<uint64_t> registryClearEpoch_{1};
  std::atomic<uint64_t> generationBandEpochs_[kGenerationBandCount]{};

  // Token/mapped-pointer range index: base address (as uintptr_t) -> reserved
  // byte size, for every live allocation. Guarded by registryMtx_ (see note
  // above). Looked up with upper_bound() + bounds check, mirroring
  // CudaMemoryPool's interior-pointer resolution.
  std::map<uintptr_t, VkDeviceSize> rangeIndex_;

  // Invalidated allocations (suspendRelease) and the UMA address ranges
  // re-reserved on their behalf. Guarded by registryMtx_. A pointer present
  // here is consumed by its owner's free BEFORE any registry lookup, and
  // invariant 1 (see "Allocation identity") keeps every live allocation off
  // every tombstone range, so an owner of a stale pointer can never free a
  // later allocation.
  std::unordered_map<void*, Tombstone> tombstones_;
  std::unordered_map<uintptr_t, HostRangeReservation> hostRangeReservations_;
  // Base -> byte span of every tombstone, for overlap checks. Tombstones are
  // pairwise disjoint: one suspendRelease()'s were live together, and
  // invariant 1 keeps later ones off earlier ones. Guarded by registryMtx_.
  std::map<uintptr_t, VkDeviceSize> tombstoneRanges_;
  // !tombstones_.empty(), readable without registryMtx_ so allocate() pays
  // nothing when no tombstone is outstanding (suspendRelease() requires a
  // quiescent backend, so it never races an allocation).
  std::atomic<bool> hasTombstones_{false};
  // Placements withheld by invariant 1, and those whose tombstones are all
  // consumed (back in registry_, awaiting reclaim). Guarded by registryMtx_.
  std::unordered_map<void*, VulkanAllocRecord> quarantine_;
  std::vector<void*> releasedQuarantine_;
  std::atomic<uint64_t> staleGenerationFrees_{0};
  std::atomic<uint64_t> tombstoneCollisions_{0};
  std::atomic<uint64_t> queueOrderedSpanReuses_{0};

  // ── Out-of-memory failover state (CudaMemoryPool parity) ───────────────
  // Pinned-host limit and soft limit are initialized from Environment
  // (cudaPinnedHostLimit MB / cudaSoftLimitPercent), as CudaMemoryPool does.
  std::atomic<uint64_t> pinnedHostBytesUsed_{0};
  std::atomic<uint64_t> pinnedHostBytesLimit_{0};
  std::atomic<int> softLimitPercent_{0};
  sd::memory::FailoverDeviceExclusions excludedFailoverDevices_;
  std::mutex callbackMutex_;
  sd::memory::MemoryPressureCallback memoryPressureCallback_;
  mutable std::mutex pressureEventMutex_;
  sd::memory::MemoryPressureEvent lastPressureEvent_{};
  std::atomic<bool> memoryPressureDetected_{false};
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
#endif  // LIBND4J_VULKAN_MEMORY_POOL_H
