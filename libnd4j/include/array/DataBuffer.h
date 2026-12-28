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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#ifndef DEV_TESTS_DATABUFFER_H
#define DEV_TESTS_DATABUFFER_H

#include <array/DataType.h>
#ifndef __JAVACPP_HACK__
#include <execution/Engine.h>
#if !defined(DEFAULT_ENGINE)
#include <config.h>
#endif
#endif
#include <execution/LaunchContext.h>
#include <memory/Workspace.h>
#include <system/common.h>
#include <system/op_boilerplate.h>
#include <system/PointerValidation.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
namespace sd {

#ifndef __JAVACPP_HACK__

struct DataBufferThreadState {
  bool graphExecutionActive = false;
  std::vector<void*> capturedHostPtrs;
  // GPU modules (CUmodule) whose kernels were captured into a CUDA graph this
  // capture scope: ownership transfers to the replay handle (unloaded at handle
  // death). Unloading earlier kills the baked kernel nodes (CUDA 98 at replay).
  std::vector<void*> capturedModules;
  std::unordered_map<uint64_t, void*> captureReplicateCache;
  void* captureWorkspace = nullptr;
  size_t captureWorkspaceSize = 0;
  size_t captureWorkspaceOffset = 0;
  void* captureHostWorkspace = nullptr;
  size_t captureHostWorkspaceSize = 0;
  size_t captureHostWorkspaceOffset = 0;
  void* cublasWorkspacePtr = nullptr;
  size_t cublasWorkspaceSize = 0;
  long long dspAllocBytes = 0;
  long long dspFreeBytes = 0;
  int dspAllocCount = 0;
  int dspFreeCount = 0;
  int dspFreeSkipCount = 0;
  long long dspWarmupAllocationBytes = 0;
  int dspWarmupAllocationCount = 0;
  bool dspWarmupAllocationTracking = false;
  // Device scratch requested through PointersManager::allocateDevMem during a
  // tracked warmup (pointer tables and per-call kernel scratch such as the
  // [rows, vocab] sampling-penalty counts), each request rounded to the capture
  // bump alignment (256). Capture serves every one of these requests from the
  // bump workspace, so the plan reserves this many bytes up front.
  size_t dspWarmupScratchBytes = 0;
  size_t captureWorkspaceDataBufferBytes = 0;
  size_t captureWorkspacePointerBytes = 0;
  size_t captureWorkspacePoolBytes = 0;
  size_t captureWorkspaceExtraArgsBytes = 0;
  bool dspReplayActive = false;
  bool cublasLtDisabled = false;
  void* graphCaptureStream = nullptr;   // cudaStream_t on CUDA, unused on CPU
  void* dspExecutionStream = nullptr;   // cudaStream_t on CUDA, unused on CPU
  // Outer composite-capture scope stream: set at the START of the composite capture
  // region (before the merged-island loop) and cleared only AFTER the entire region
  // ends.  Unlike graphCaptureStream / graphExecutionActive (which are cleared and
  // re-set between consecutive merged groups), this persists across the whole
  // composite-capture block, so native-gap slots running BETWEEN merged groups can
  // route async operations to the main execution stream instead of cudaStreamPerThread.
  void* compositeCaptureStream = nullptr;
  int islandSlotMin = INT_MAX;
  int islandSlotMax = INT_MIN;
  // Host reads whose D2H syncToPrimary skipped under graph capture or DSP replay while the
  // device copy was newer: the reader got the stale host copy. Diagnostic count only.
  long long staleHostReadSkips = 0;
};

// Export an ordinary accessor rather than a TLS data symbol. MinGW GCC 16
// rejects dllexport on thread_local variables, while the accessor keeps TLS
// ownership inside the runtime DLL and remains callable across DLL boundaries.
SD_LIB_EXPORT DataBufferThreadState& dataBufferThreadState();

#define tl_graphExecutionActive   dataBufferThreadState().graphExecutionActive
#define tl_capturedHostPtrs       dataBufferThreadState().capturedHostPtrs
#define tl_capturedModules        dataBufferThreadState().capturedModules
#define tl_captureReplicateCache  dataBufferThreadState().captureReplicateCache
#define tl_captureWorkspace       dataBufferThreadState().captureWorkspace
#define tl_captureWorkspaceSize   dataBufferThreadState().captureWorkspaceSize
#define tl_captureWorkspaceOffset dataBufferThreadState().captureWorkspaceOffset
#define tl_captureHostWorkspace       dataBufferThreadState().captureHostWorkspace
#define tl_captureHostWorkspaceSize   dataBufferThreadState().captureHostWorkspaceSize
#define tl_captureHostWorkspaceOffset dataBufferThreadState().captureHostWorkspaceOffset
#define tl_cublasWorkspacePtr     dataBufferThreadState().cublasWorkspacePtr
#define tl_cublasWorkspaceSize    dataBufferThreadState().cublasWorkspaceSize
#define tl_dspAllocBytes          dataBufferThreadState().dspAllocBytes
#define tl_dspFreeBytes           dataBufferThreadState().dspFreeBytes
#define tl_dspAllocCount          dataBufferThreadState().dspAllocCount
#define tl_dspFreeCount           dataBufferThreadState().dspFreeCount
#define tl_dspFreeSkipCount       dataBufferThreadState().dspFreeSkipCount
#define tl_dspWarmupAllocationBytes dataBufferThreadState().dspWarmupAllocationBytes
#define tl_dspWarmupAllocationCount dataBufferThreadState().dspWarmupAllocationCount
#define tl_dspWarmupAllocationTracking dataBufferThreadState().dspWarmupAllocationTracking
#define tl_dspWarmupScratchBytes  dataBufferThreadState().dspWarmupScratchBytes
#define tl_captureWorkspaceDataBufferBytes dataBufferThreadState().captureWorkspaceDataBufferBytes
#define tl_captureWorkspacePointerBytes dataBufferThreadState().captureWorkspacePointerBytes
#define tl_captureWorkspacePoolBytes dataBufferThreadState().captureWorkspacePoolBytes
#define tl_captureWorkspaceExtraArgsBytes dataBufferThreadState().captureWorkspaceExtraArgsBytes
#define tl_dspReplayActive        dataBufferThreadState().dspReplayActive
#define tl_cublasLtDisabled       dataBufferThreadState().cublasLtDisabled
#define tl_graphCaptureStream     dataBufferThreadState().graphCaptureStream
#define tl_dspExecutionStream     dataBufferThreadState().dspExecutionStream
#define tl_compositeCaptureStream dataBufferThreadState().compositeCaptureStream
#define tl_islandSlotMin          dataBufferThreadState().islandSlotMin
#define tl_islandSlotMax          dataBufferThreadState().islandSlotMax
#define tl_staleHostReadSkips     dataBufferThreadState().staleHostReadSkips

// Content predicates recorded by DataBuffer::stampContentValidated. Each value
// names exactly one validation rule; add a value per rule, never reuse one.
enum class ContentPredicate : uint16_t {
  // Every quantization scale is positive and finite (ModelOpt NVFP4 block
  // scales, see modelopt_linear).
  MODELOPT_SCALES_VALID = 1,
};
#endif  // __JAVACPP_HACK__

class DataBuffer;
/**
 * Declared and defined in graph/impl/NativeDynamicShapePlan.cpp. Mirrors
 * notifyFrozenPinTrackerOfDestruction (see array/impl/DataBuffer.cpp): tells
 * the frozen-pin registry that this buffer's OWNER released it (dbClose() /
 * dbFreeBuffersOnly() / dbFreeBuffersOnStream() / InteropDataBuffer's
 * direct-delete fallback) while one or more frozen NativeDynamicShapePlan
 * contexts still pin it -- i.e. releaseForOwner() below deferred the real
 * free to removeFrozenRef()'s drain-to-zero path instead of performing it
 * synchronously. Without this, a plan whose replay trusts the pin never
 * learns the owner is gone until the (now indefinitely deferred) destructor
 * eventually runs, and keeps replaying over memory whose content/identity
 * contract the owner already relinquished.
 *
 * Must NEVER dereference `db` -- by the time this is called, a racing
 * removeFrozenRef() on another thread may already be draining the frozen-ref
 * count to zero and deleting it; only the pointer VALUE is recorded.
 *
 * Shared declaration for the buffer owner-release path and the plan registry.
 * The notification is made outside the buffer mutex and never touches storage.
 */
SD_LIB_EXPORT void notifyFrozenPinTrackerOfOwnerRelease(DataBuffer* db);

class SD_LIB_EXPORT DataBuffer {
#ifndef __JAVACPP_HACK__
  // Vulkan backend suspension (vulkanSuspend): sweeps every buffer holding a
  // device special. Defined in array/vulkan/DataBuffer.cpp (Vulkan builds only).
  friend class VulkanDataBufferLifecycle;
#endif
 public:
  /**
   * Which release releaseForOwner() was asked to perform. Recorded so a
   * deferred release (buffer still pinned by a frozen plan) can be replayed
   * later, from removeFrozenRef(), exactly as the original caller requested.
   */
  enum class ReleaseKind { CLOSE, FREE_GPU_ONLY, FREE_GPU_ON_STREAM };

 private:
  // Magic number for validity checking (pattern from DirectShapeTrie validation)
  // Set in constructor, cleared in destructor, checked before use
  // Helps detect use-after-free and corrupted pointers
  static constexpr uint32_t MAGIC_NUMBER = 0xDA7ABF01;  // "DA7ABF01" (DataBuffer v01)

  // Padding appended to non-workspace host allocations to absorb minor buffer overruns.
  // The padding region is filled with canary values (0xDEADBEEFCAFEBABE) so that
  // deletePrimary() can detect overruns before calling free().
  static constexpr sd::LongType HOST_ALLOC_PADDING = 65536;
  // Cache Line 0 (bytes 0..63, zero padding on 64-bit): pack every hot replay
  // field (_magicNumber, closed, ownership flags, _dataType, _deviceId,
  // _primaryBuffer, _specialBuffer, _lenInBytes, _writePrimary, _writeSpecial,
  // _readSpecial) into ONE 64-byte cache line instead of 5 separate lines.
  uint32_t _magicNumber = MAGIC_NUMBER;
  bool closed = false;

 public:
  bool _isOwnerPrimary;
  bool _isOwnerSpecial;
  bool isConstant = false;
  DataType _dataType;

 private:
  std::atomic<int> _deviceId;
  void *_primaryBuffer = nullptr;
  void *_specialBuffer = nullptr;
  LongType _lenInBytes = 0;
#ifndef __JAVACPP_HACK__
  mutable std::atomic<LongType> _writePrimary;
  mutable std::atomic<LongType> _writeSpecial;
  mutable std::atomic<LongType> _readSpecial;
#endif

  // Cold allocation / lifecycle / synchronization metadata (Cache Line 1+):
  std::atomic<int> _specialDeviceId{-1};  // Device ID where _specialBuffer was allocated (for multi-GPU)
  // Track actual allocated sizes independently to prevent overrun when
  // setPrimaryBuffer/setSpecialBuffer are called with different sizes.
  LongType _primaryAllocBytes = 0;
  LongType _specialAllocBytes = 0;
  memory::Workspace *_workspace = nullptr;

  std::mutex _deleteMutex;
#ifndef __JAVACPP_HACK__
  mutable std::atomic<LongType> _counter;
  mutable std::atomic<LongType> _readPrimary;

  // Process-unique id of the contents lineage this object holds. Every object
  // draws a fresh value, and it is redrawn whenever storage is attached or the
  // sync counters are reset or copied, so it never repeats for different
  // contents even when the allocator recycles an object or address. Within one
  // generation the write ticks above only move forward.
  std::atomic<uint64_t> _contentGeneration{nextContentGeneration()};
  static uint64_t nextContentGeneration();
  void renewContentGeneration();
  size_t getLenInBytesZeroFallback_() const;

  // Backend event tracking the last write to the special (device) buffer.
  // CUDA stores cudaEvent_t; Vulkan stores VulkanExecutionEvent. The opaque
  // field keeps vendor headers out of this shared ABI header.
  mutable void* _writeEvent = nullptr;
  mutable std::atomic<int> _writeEventDeviceId{-1};
  mutable std::atomic<bool> _writeEventRecorded{false};

  // Backend event tracking an asynchronous device->host copy whose destination
  // is the primary (host) buffer and which may still be in flight (CUDA:
  // cudaEvent_t recorded on the copy's stream right after the D2H). The
  // primary is ticked current when the copy is enqueued, so every path that
  // actually touches host bytes (syncToPrimary / readPrimary before a host
  // read, primary free or reallocation) waits on this event first and clears
  // it; a GPU-side consumer of the host bytes (H2D back to device) orders its
  // stream after it instead. CPU/Vulkan never record it (no-op).
  mutable void* _primaryPendingEvent = nullptr;
  mutable std::atomic<int> _primaryPendingEventDeviceId{-1};
  mutable std::atomic<bool> _primaryPendingRecorded{false};

  // Device streams (CUDA: cudaStream_t) that read or wrote the special buffer since it was
  // attached, with the device each belongs to. Freeing the special buffer orders the free
  // stream after every one of them (an event wait, no host sync), so a free issued from any
  // thread, or on the DSP free stream, can never let the pool hand the memory out while a
  // kernel that uses it is still queued. Only long-lived launch streams are recorded (the
  // thread's ContextBuffers exec stream); plan-owned DSP streams are ordered by the DSP
  // completion event instead. Bounded: when every slot is taken the oldest stream is folded
  // into the newest with an event wait, so the set always covers every use.
  static constexpr int kUseStreamSlots = 4;
  mutable std::mutex _useStreamsMutex;
  mutable void* _useStreams[kUseStreamSlots] = {nullptr, nullptr, nullptr, nullptr};
  mutable int _useStreamDevices[kUseStreamSlots] = {-1, -1, -1, -1};
  mutable int _useStreamCount = 0;
  // Lock-free fast path: the stream recorded most recently (repeat uses skip the mutex).
  mutable std::atomic<void*> _lastUseStream{nullptr};
  // Set when a use ran on a stream that is not recorded above (DSP execution/gap stream, graph
  // capture). Such work is published to the legacy stream when the DSP execution ends, so host
  // reads of this buffer additionally order after the legacy stream.
  mutable std::atomic<bool> _untrackedUse{false};

  // Records the calling thread's launch stream as a user of the special buffer (backend
  // specific; CUDA only, no-op elsewhere). Called from readSpecial()/writeSpecial().
  void noteSpecialUse() const;
  // Orders `stream` (on `device`) after every recorded use with event waits, never a host wait
  // (CUDA). `forFree` clears the set afterwards (the storage is being released); otherwise a read
  // of a buffer with no recorded use, or with an untracked one, also orders after the legacy
  // stream. Never throws: a failure is reported and falls back to waiting for that one stream.
  void orderStreamAfterUses(void* stream, int device, bool forFree) const;
  // Takes over `other`'s recorded uses (the special buffer moved with them) and clears them.
  void moveUseStreamsFrom(const DataBuffer& other);
  // CUDA: picks the stream that frees the special buffer on `device` (which must be current) —
  // `callerStream` (a cudaStream_t*) when it belongs to `device`, else this thread's DSP/launch
  // stream for `device` — and orders it after the pending write event, every recorded use and
  // the DSP gap stream. Event waits only; the host never blocks. Returns the cudaStream_t.
  void* prepareSpecialFree(int device, void* callerStream) const;

  // (content version << 16) | predicate of the last stampContentValidated; 0 = none.
  // renewContentGeneration() clears it: a version only orders writes within one
  // generation.
  mutable std::atomic<uint64_t> _contentValidationStamp{0};

#if defined(SD_GCC_FUNCTRACE)
  StackTrace *allocationStackTracePrimary = nullptr;
  StackTrace *allocationStackTraceSpecial = nullptr;
  StackTrace *creationStackTrace = nullptr;

#endif


#endif

  /**
   * Frozen plan reference count. When > 0, this DataBuffer's _specialBuffer is
   * registered in one or more frozen NativeDynamicShapePlan contexts. Migrating
   * (i.e., freeing and re-allocating _specialBuffer on a different device) would
   * invalidate the baked-in GPU addresses that frozen slot contexts or CUDA graphs
   * rely on for replay. DataBuffer::migrate() skips migration when this count > 0.
   *
   * Lifecycle:
   *   - Incremented by NativeDynamicShapePlan when a buffer is registered as an
   *     external input or retained weight for frozen execution.
   *   - Decremented by releaseGpuIntermediates() when the frozen plan is torn down.
   *   - Atomic because multiple plans could theoretically share the same buffer.
   */
  std::atomic<int> _frozenRefCount{0};
  // Object lifetime can outlast address freezing during teardown migration.
  // Guarded by the existing _deleteMutex together with owner-release decisions.
  int _lifetimeRefCount = 0;
  void removePlanRef(bool frozen);

  // ── Deferred owner-release state ──────────────────────────────────────
  // Set by releaseForOwner() when the Java owner releases this buffer
  // (dbClose / dbFreeBuffersOnly / dbFreeBuffersOnStream / the
  // InteropDataBuffer destructor's direct-delete fallback) while
  // a frozen or lifetime ref remains. Owner release is not an identity
  // mutation: storage and object destruction wait until both counts drain.
  // The existing _deleteMutex serializes publishing _releasePending with
  // the final ref drain, which claims the deferred release exactly once.
  std::atomic<bool> _releasePending{false};
  std::atomic<ReleaseKind> _pendingReleaseKind{ReleaseKind::CLOSE};
  std::atomic<void*> _pendingReleaseStream{nullptr};

  /**
   * No-throw core of freeGpuOnly(): frees special+primary storage and marks
   * closed, WITHOUT checking _frozenRefCount. Backend-specific (cpu/cuda/
   * vulkan each provide one, mirroring freeGpuOnly()'s own backend split).
   * Only ever called once the caller has established it is safe: either the
   * buffer was never frozen, or this IS the drain-to-zero unfreeze.
   */
  void freeGpuOnlyNoGuard();

  /**
   * No-throw core of freeGpuOnStream(). See freeGpuOnlyNoGuard().
   */
  void freeGpuOnStreamNoGuard(void* stream);

  /**
   * Dispatches to deleteBuffers() / freeGpuOnlyNoGuard() / freeGpuOnStreamNoGuard()
   * by kind. Never throws and never consults _frozenRefCount; shared by
   * releaseForOwner()'s synchronous path and removeFrozenRef()'s deferred
   * drain-to-zero path.
   */
  void performRelease(ReleaseKind kind, void* stream);

  // Helper template function for printing host buffer content (implementation in .cpp)
  template <typename T>
  void printHostBufferContent(void* buffer, sd::LongType offset, sd::LongType length);

  /**
   * Frozen-phase mutation guard. Throws an exception with a detailed message
   * if this DataBuffer has one or more frozen references registered
   * (_frozenRefCount > 0). Call from the top of any method that would mutate
   * the identity of the backing storage (reallocate, free, setPrimaryBuffer,
   * setSpecialBuffer, replaceSpecialBuffer, expand, migrate, close, etc.).
   *
   * Methods that only copy CONTENT (syncToPrimary/syncToSpecial/writePrimary/
   * writeSpecial/readPrimary/readSpecial) do NOT need this guard — they don't
   * change the underlying pointer, so frozen contexts that baked the address
   * remain valid.
   *
   * @param op human-readable name of the calling mutator method
   */
  void throwIfFrozen(const char* op) const;

  void setCountersToZero();
  void copyCounters(const DataBuffer &other);
  void deleteSpecial();
  void deletePrimary();
  void setAllocFlags(const bool isOwnerPrimary, const bool isOwnerSpecial = false);
  void allocateBuffers(const bool allocBoth = false);

  void setSpecial(void *special, const bool isOwnerSpecial);

  void copyBufferFromHost(const void *hostBuffer, size_t sizeToCopyinBytes = 0, const LongType offsetThis = 0,
                          const LongType offsetHostBuffer = 0);

 public:

  void deleteBuffers();

  /**
   * Free GPU (special) buffer only, abandon host (primary) buffer.
   * Used by dbFreeBuffersOnly to avoid SIGABRT from host heap corruption.
   */
  void freeGpuOnly();

  /**
   * Free GPU (special) buffer on the specified CUDA stream.
   * Used by DSP mid-execution flushing to free on the execution stream
   * instead of stream 0, so the pool can reuse memory on the same stream.
   * @param stream CUDA stream for cudaFreeAsync (nullptr = default stream)
   */
  void freeGpuOnStream(void* stream);

  DataBuffer(void *primary, void *special, const size_t lenInBytes, const DataType dataType,
             const bool isOwnerPrimary = false, const bool isOwnerSpecial = false,
             memory::Workspace *workspace = nullptr);

  DataBuffer(void *primary, const size_t lenInBytes, const DataType dataType, const bool isOwnerPrimary = false,
             memory::Workspace *workspace = nullptr);

  DataBuffer(const void *hostBuffer,  // copies data from hostBuffer to own memory buffer
             const DataType dataType, const size_t lenInBytes, memory::Workspace *workspace = nullptr);

  DataBuffer(const sd::LongType lenInBytes, const DataType dataType, memory::Workspace *workspace = nullptr,
             const bool allocBoth = false);

  DataBuffer(const DataBuffer &other);
  DataBuffer(DataBuffer &&other);
  explicit DataBuffer();
  ~DataBuffer();

  // Assignment is deleted. Assigning into a live DataBuffer released its storage through
  // deleteBuffers(), which leaves `closed` set, so the storage installed afterwards was never
  // freed; assigning into a constant buffer skipped that release and copied the source's length
  // into the old, possibly shorter allocation. Nothing assigns DataBuffers: they are held and
  // moved by pointer. Construct a new buffer (copy/move constructor) instead.
  DataBuffer &operator=(const DataBuffer &other) = delete;
  DataBuffer &operator=(DataBuffer &&other) = delete;

#ifndef __JAVACPP_HACK__
  DataType getDataType() { return _dataType; }
  void setDataType(DataType dataType);
  size_t getLenInBytes() const {
    if (closed) return 0;
    if (_lenInBytes != 0) return static_cast<size_t>(_lenInBytes);
    return getLenInBytesZeroFallback_();
  }
#else
  DataType getDataType();
  void setDataType(DataType dataType);
  size_t getLenInBytes() const;
#endif

  size_t getNumElements();

  template <typename T>
  void *primaryAtOffset(const LongType offset);
  template <typename T>
  void *specialAtOffset(const LongType offset);

#ifndef __JAVACPP_HACK__
  void *primary() { return _primaryBuffer; }
  void *special() { return _specialBuffer; }
#else
  void *primary();
  void *special();
#endif
  void printAllocationTrace();

  /**
   * Validate that this DataBuffer object is in a sane state.
   * Following DirectShapeTrie validation pattern: check magic number, closed flag, etc.
   * Throws exception with detailed message if validation fails.
   * Call this before accessing any member in methods that might be called
   * on dangling/corrupted pointers (like special(), primary(), etc.)
   */
  void validateIntegrity() const;

  /**
   * Check if this DataBuffer has been destroyed (destructor was called).
   * After destruction, the magic number is set to 0xDEADBEEF.
   * This is useful for detecting use-after-free and preventing double-free.
   * @return true if the buffer has been destroyed, false if it's still valid
   */
  bool isDestroyed() const { return _magicNumber == MAGIC_DESTROYED; }

  /**
   * Check if this DataBuffer is valid (not destroyed and has correct magic number).
   * @return true if the buffer is valid, false otherwise
   */
  bool isValid() const { return _magicNumber == MAGIC_NUMBER && !closed; }

  void* writeEvent() const { return _writeEvent; }
  bool writeEventRecorded() const { return _writeEventRecorded.load(std::memory_order_acquire); }
  void waitForSpecialWriteEvent(void* stream) const;
  void recordSpecialWriteEvent(void* stream) const;
  void clearSpecialWriteEvent() const;

#ifndef __JAVACPP_HACK__
  /**
   * Primary-pending event: an async device->host copy into the primary buffer
   * was enqueued on {@code stream} (CUDA: cudaStream_t). Records an event after
   * it; the host bytes must not be read, freed or reallocated until it fires.
   * Skipped on a capturing stream (a captured copy runs only at replay, and
   * replay results reach the host through the normal syncToPrimary path).
   */
  void recordPrimaryPendingEvent(void* stream) const;
  /** True while a recorded primary-pending event has not been waited on. */
  bool primaryPendingRecorded() const { return _primaryPendingRecorded.load(std::memory_order_acquire); }
  /**
   * Host-side wait for the pending device->host copy (that one event only),
   * then clears the flag. Called only by paths that actually touch host bytes.
   * The event is always recorded eagerly (never inside a capture), so the
   * wait is legal on a capturing thread; syncToPrimary skips it there because
   * a captured host read is already a counted stale skip.
   */
  void waitPrimaryPending() const;
  /**
   * GPU-side ordering: make {@code stream} wait on the pending device->host
   * copy (cudaStreamWaitEvent, no host sync) before it consumes the host bytes.
   */
  void orderStreamAfterPrimaryPending(void* stream) const;
  /**
   * Retires the event: a still-recorded copy is waited for first (non-throwing; it
   * returns at once when the copy already landed), then the event is destroyed.
   * Used by every path that frees, detaches or resets the primary.
   */
  void clearPrimaryPendingEvent() const;
#endif

  void allocatePrimary();
  void allocateSpecial();

#if !defined(__JAVACPP_HACK__) && !defined(SD_CUDA)
  void writePrimary() const {
    if constexpr (DEFAULT_ENGINE == samediff::ENGINE_VULKAN) {
      const LongType tick = _counter.fetch_add(1, std::memory_order_acq_rel) + 1;
      _writePrimary.store(tick, std::memory_order_release);
    }
  }
  void writeSpecial() const {
    if constexpr (DEFAULT_ENGINE == samediff::ENGINE_VULKAN) {
      const LongType tick = _counter.fetch_add(1, std::memory_order_acq_rel) + 1;
      _writeSpecial.store(tick, std::memory_order_release);
    }
  }
  void readPrimary() const {
    if constexpr (DEFAULT_ENGINE == samediff::ENGINE_VULKAN) {
      const LongType tick = _counter.fetch_add(1, std::memory_order_acq_rel) + 1;
      _readPrimary.store(tick, std::memory_order_release);
    }
  }
  void readSpecial() const {
    if constexpr (DEFAULT_ENGINE == samediff::ENGINE_VULKAN) {
      const LongType tick = _counter.fetch_add(1, std::memory_order_acq_rel) + 1;
      _readSpecial.store(tick, std::memory_order_release);
    }
  }
#else
  void writePrimary() const;
  void writeSpecial() const;
  void readPrimary() const;
  void readSpecial() const;
#endif
#ifndef __JAVACPP_HACK__
  bool isPrimaryActual() const {
    if constexpr (DEFAULT_ENGINE == samediff::ENGINE_CUDA || DEFAULT_ENGINE == samediff::ENGINE_VULKAN) {
      const LongType ws = _writeSpecial.load(std::memory_order_acquire);
      return (_writePrimary.load(std::memory_order_acquire) > ws ||
              _readPrimary.load(std::memory_order_acquire) > ws);
    } else {
      return true;
    }
  }
  bool isSpecialActual() const {
    if constexpr (DEFAULT_ENGINE == samediff::ENGINE_CUDA || DEFAULT_ENGINE == samediff::ENGINE_VULKAN) {
      const LongType wp = _writePrimary.load(std::memory_order_acquire);
      return (_writeSpecial.load(std::memory_order_acquire) > wp ||
              _readSpecial.load(std::memory_order_acquire) > wp);
    } else {
      return false;
    }
  }
#else
  bool isPrimaryActual() const;
  bool isSpecialActual() const;
#endif

#ifndef __JAVACPP_HACK__
  /**
   * Version of the contents this buffer holds. (contentGeneration(),
   * lastWriteTick()) compares equal only for the same storage lineage with no
   * write in between on either side, so caches of per-content work key on it
   * instead of on addresses, which the allocator reuses. Only backends with a
   * device copy maintain write ticks; on CPU lastWriteTick() never advances and
   * the generation alone identifies the contents.
   */
  uint64_t contentGeneration() const { return _contentGeneration.load(std::memory_order_acquire); }
  LongType lastWriteTick() const {
    const LongType primary = _writePrimary.load();
    const LongType special = _writeSpecial.load();
    return primary > special ? primary : special;
  }

  /**
   * Content-validation stamp: remembers that `predicate` holds for this buffer's
   * current content, so callers can skip re-validating an immutable input (for
   * example a model's quantization scales) on every use. The stamp belongs to
   * this buffer object and its content version — any later write to either the
   * host or the device copy invalidates it, renewing the content generation
   * (attaching storage, resetting or copying the counters) clears it, and a new
   * buffer has none — so it cannot vouch for different data the way an
   * address-keyed cache can after the allocator reuses an address. Backends
   * that do not track writes (tracksContentWrites() == false) never report a
   * stamp.
   */
  void stampContentValidated(ContentPredicate predicate) const {
    if (tracksContentWrites()) _contentValidationStamp.store(contentStamp(predicate), std::memory_order_release);
  }
  bool isContentValidated(ContentPredicate predicate) const {
    return tracksContentWrites() &&
           _contentValidationStamp.load(std::memory_order_acquire) == contentStamp(predicate);
  }
  // Whether writePrimary()/writeSpecial() record every write (per backend).
  bool tracksContentWrites() const;

 private:
  // Every write stores a fresh value of the per-buffer event counter, so the
  // newest write tick of either side is a version that changes on any write
  // within one content generation.
  uint64_t contentStamp(ContentPredicate predicate) const {
    return (static_cast<uint64_t>(lastWriteTick()) << 16) | static_cast<uint16_t>(predicate);
  }

 public:
#endif

  void expand(const uint64_t size);

  int deviceId() const;
  void setDeviceId(int deviceId);
  void migrate();

  template <typename T>
  SD_INLINE T *primaryAsT();
  template <typename T>
  SD_INLINE T *specialAsT();

  void markConstant(bool reallyConstant);

  /**
   * Increment the frozen plan reference count. Call when this buffer is
   * registered in a frozen NativeDynamicShapePlan as an external input
   * or retained weight. While the count is &gt; 0, migrate() is blocked to
   * prevent invalidating baked-in GPU addresses used by frozen replay.
   */
  void addFrozenRef();
#ifndef __JAVACPP_HACK__
  // Acquire only while an existing owner/pin proves this object is alive.
  // Unlike a frozen ref this does not prohibit replacing storage addresses.
  void addLifetimeRef();
  void removeLifetimeRef();
#endif

  /**
   * Decrement the frozen plan reference count. Call during
   * releaseGpuIntermediates() when the frozen plan is torn down.
   *
   * If this call drains the count to zero, no lifetime refs remain, AND a
   * releaseForOwner() call deferred release while pinned, this call
   * performs that deferred release (and `delete`s this object — see
   * releaseForOwner()) before returning. Safe to call on an object that may
   * be deleted as a result: the caller must not touch this DataBuffer again
   * after calling removeFrozenRef() unless it already knows no release is
   * pending (e.g. it never called/observed releaseForOwner()).
   */
  void removeFrozenRef();

  /**
   * Check whether this buffer is registered in any frozen plan.
   * @return true if frozen ref count &gt; 0
   */
  bool isFrozenPlanRegistered() const { return _frozenRefCount.load(std::memory_order_relaxed) > 0; }

  /**
   * removeFrozenRef()'s deferred drain-to-zero path (see below) performs the
   * owner's release long after the original releaseForOwner() call returned
   * `false` -- by then the backend's dbClose()/dbFreeBuffersOnly()/
   * dbFreeBuffersOnStream() wrapper has already returned, so it cannot record
   * the free into its own local "deleted"/"freed bytes" counters the way it
   * does for the synchronous (not-frozen) case. Without this, a buffer whose
   * free was deferred past a frozen plan is permanently invisible to
   * dbCloseGetDiagnostics() even though it genuinely was freed, which is both
   * a false negative for lifecycle tests asserting on that counter and a
   * blind spot for anyone using it to track down a leak.
   *
   * removeFrozenRef() calls recordOwnerRelease() exactly once, right before
   * deleting itself, for every deferred release it performs. Each backend's
   * dbCloseGetDiagnostics() adds ownerReleaseDeletedCount()/
   * ownerReleaseFreedBytes() into the same public slots (7/8) it already
   * reports its own synchronous-path counters through, and
   * dbCloseResetDiagnostics() resets both sides together. The counters are
   * plain statics (one instance per backend .so, exactly like the local
   * g_dbClose* atomics they complement) -- never atomics in the class
   * interface itself, so this stays JavaCPP-parse-safe.
   */
  static void recordOwnerRelease(sd::LongType bytes);
  static int64_t ownerReleaseDeletedCount();
  static int64_t ownerReleaseFreedBytes();
  static void resetOwnerReleaseStats();

  /**
   * Backend-neutral host-read counter: one tick (and its byte count) for every
   * device-to-host copy that refreshes a DataBuffer's host (primary) copy from its
   * device (special) copy -- the point where a host read of device data actually
   * costs a transfer and a wait. CUDA and Vulkan record it in syncToPrimary right
   * after the copy completes; the CPU backend has no device copy, never performs a
   * D2H, and therefore never records one. Process-wide, monotonic until reset;
   * plain statics for the same JavaCPP reason as the owner-release counters above.
   *
   * A transfer always moves the WHOLE buffer, whatever view triggered it, so `elements`
   * is the buffer's element count. A read of at least hostWideReadThreshold() elements
   * is additionally counted as a "wide" read: callers that must never pull a whole row
   * (e.g. a vocabulary logits row) to the host set the threshold to that row width and
   * assert on hostWideReadCount(), which small scalar / top-k readbacks never reach.
   * The threshold defaults to "never" (INT64 max).
   *
   * Exposed through NativeOps (dbHostReadCount/dbHostReadBytes/dbHostWideReadCount/
   * dbSetHostWideReadThreshold/dbResetHostReadStats) and the Java
   * org.eclipse.deeplearning4j.nd4j.diagnostics.HostReadCounter.
   */
  static void recordHostRead(sd::LongType bytes, sd::LongType elements);
  static int64_t hostReadCount();
  static int64_t hostReadBytes();
  static int64_t hostWideReadCount();
  static void setHostWideReadThreshold(sd::LongType elements);
  static void resetHostReadStats();

  /**
   * Single entry point for every path where the Java owner relinquishes this
   * buffer and the native wrapper object itself is about to be deleted:
   * dbClose / dbFreeBuffersOnly / dbFreeBuffersOnStream's owner-release
   * callers (CPU/CUDA/Vulkan), and InteropDataBuffer's direct-delete
   * destructor fallback.
   *
   * throwIfFrozen()'s guard exists to stop IDENTITY MUTATION (reallocate,
   * expand, migrate, setSpecial/setPrimaryBuffer, replaceSpecialBuffer)
   * during frozen-phase execution, because that would invalidate baked-in
   * GPU addresses a frozen plan's replay still uses. Owner release is not
   * that: nobody can execute the plan with this buffer's owner gone except
   * the plan itself (which is either mid-teardown or still alive holding
   * the pin) -- so instead of throwing, the free (and the `delete` the
   * caller would otherwise perform) is deferred until the pin drains to
   * zero.
   *
   * If no frozen or lifetime references retain this buffer, performs `kind`'s release
   * synchronously (deleteBuffers() for CLOSE, the no-throw core of
   * freeGpuOnly()/freeGpuOnStream() otherwise) and returns true -- the
   * caller proceeds exactly as before (e.g. `delete db`).
   *
   * If frozen or lifetime references remain, records the request
   * and returns false WITHOUT freeing anything, WITHOUT throwing, and
   * WITHOUT leaving any native error context set. The caller MUST NOT
   * touch or delete this object again -- ownership of the eventual free
   * (and `delete this`) has transferred to the last frozen/lifetime ref drain.
   *
   * The existing buffer mutex serializes owner-release publication and both
   * reference counts. Actual storage release and deletion occur outside it.
   */
  bool releaseForOwner(ReleaseKind kind, void* stream = nullptr);

  void syncToPrimary(const LaunchContext *context, const bool forceSync = false);
  void syncToSpecial(const bool forceSync = false);

  void setToZeroBuffers(const bool both = false);

  void copyBufferFrom(const DataBuffer &other, size_t sizeToCopyinBytes = 0, const LongType offsetThis = 0,
                      const LongType offsetOther = 0);


  void setPrimaryBuffer(void *buffer, size_t length);
  void setSpecialBuffer(void *buffer, size_t length);

  /**
   * Replace the special (device) buffer pointer WITHOUT freeing the old pointer.
   * The caller is responsible for freeing the old pointer separately.
   * Used by weight migration: the old pool-based pointer is freed via cudaFreeAsync,
   * then this method sets the new direct-allocated pointer.
   * On CPU this is a no-op since there is no device buffer.
   * @param newPtr  New special buffer pointer (caller must manage ownership)
   * @param isOwner Whether this DataBuffer owns (should free) the new pointer
   */
  void replaceSpecialBuffer(void* newPtr, bool isOwner);


  void  showBufferLimited();
  //for Debug purposes
  void showCounters(const char* msg1, const char* msg2);
  // Reset host/device sync counters when reusing buffers.
  void resetCounters();

  /**
   * This method deletes buffers, if we're owners
   */
  void close();
  bool isClosed() { return closed; }
  void printPrimaryAllocationStackTraces();
  void printSpecialAllocationTraces();
  DataBuffer  dup();

  /**
   * Helper method to format creation stack trace as string for error messages.
   * Returns formatted stack trace if SD_GCC_FUNCTRACE is enabled, empty string otherwise.
   */
  std::string getCreationTraceAsString() const;
  void printHostDevice(long offset);
  static void memcpy(DataBuffer *dst, DataBuffer *src, sd::LongType startingOffset, sd::LongType dstOffset, sd::LongType n = 0);
  /**
   * Print detailed buffer information including host and device content if available
   * @param msg - Optional message to display
   * @param offset - Starting offset for printing buffer contents
   * @param limit - Maximum number of elements to print
   */
#ifndef __JAVACPP_HACK__
  void printBufferDebug(const char* msg = nullptr, sd::LongType offset = 0, sd::LongType limit = 10);
#endif

  SD_PADDED_NEW_DELETE
};
///// IMPLEMENTATION OF INLINE METHODS /////

////////////////////////////////////////////////////////////////////////
template <typename T>
T *DataBuffer::primaryAsT() {
  return reinterpret_cast<T *>(_primaryBuffer);
}

////////////////////////////////////////////////////////////////////////
template <typename T>
T *DataBuffer::specialAsT() {
  return reinterpret_cast<T *>(_specialBuffer);
}

}  // namespace sd

#endif  // DEV_TESTS_DATABUFFER_H
