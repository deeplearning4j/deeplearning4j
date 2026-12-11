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

#ifndef LIBND4J_TRITON_GRAPH_BACKEND_H
#define LIBND4J_TRITON_GRAPH_BACKEND_H

#include <graph/GraphBackend.h>
#include <graph/ModuleResidencyWarning.h>
#include <graph/NativeDynamicShapePlan.h>

#include <config.h>
#include <system/config/DispatchEpoch.h>

#if HAVE_TRITON

// Forward declarations only — full headers included in .cpp/.cu files.
// TritonIRBuilder.h contains MLIR types (mlir::Value) that NVCC cannot compile.
#include <graph/gpu/TritonIRBuilder_types.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/gpu/GpuRuntimeStateBinding.h>

#include <atomic>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

/**
 * Triton GPU compiler backend for the native plan executor.
 *
 * Compiles sequences of ops into fused GPU kernels using Triton's MLIR-based
 * compiler. Unlike CUDA Graphs (which replay separately-launched kernels),
 * Triton fuses ops at the compiler level — eliminating intermediate global
 * memory traffic and kernel launch overhead.
 *
 * Every slot is dispatched by the central dispatcher (kernelspec/RowDispatch.h);
 * consecutive slots it chains form one range, bounded by MAX_COMPILABLE_OPS
 * (register pressure limit), and each range compiles to one kernel per
 * stage. A slot whose primitives Triton cannot translate runs natively
 * between the compiled ranges. All kernels execute in plan order on the
 * same stream.
 *
 * Supports NVIDIA (PTX), AMD (AMDGCN), and Intel (SPIR-V) via Triton's
 * multi-target compiler backend.
 */
class TritonGraphBackend : public GraphBackend {
 public:
  TritonGraphBackend();
  ~TritonGraphBackend() override;

  const char* name() const override { return "Triton GPU"; }
  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const override;
  GraphBackendExecutionPolicy executionPolicy(
      const GraphBackendRequest& request) const override;
  // Triton is a KernelSpec lowering lane: canResolveSlot, slotRejection and
  // slotDeviceProfile are GraphBackend's defaults, which answer through the
  // central dispatcher (kernelLaneSlotRejection, RowDispatch.h) on the tables
  // tritonKernelLane registered for this engine and the device profiles the
  // constructor registered.
  const char* kernelLaneEngine() const override;
  bool isRawBufferCopySlot(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) const;
  bool canResolveSlot(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) override;
  std::string slotRejection(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) override;

  // Segment admission: compileSegment builds a mixed segment (compiled ranges
  // with native ordered ranges between them), so a multi-slot range is
  // admitted on the mixed-range rule, tritonMixedSegmentRejection
  // (TritonSegmentPlanner.h), shared with TritonCpuGraphBackend.
  using GraphBackend::canResolveSegment;
  bool canResolveSegment(const GraphBackendRequest& request, NativeSlot* slots,
                         int start, int end) override;
  bool canFuseSegment(NativeSlot* slots, int start, int end) override;
  std::string segmentRejection(const GraphBackendRequest& request,
                               NativeSlot* slots, int start, int end) override;

  bool compileSegment(GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey,
                      int totalSlots = 0,
                      int* requestedOutputSlotIndices = nullptr,
                      int numRequestedOutputs = 0) override;

  // The plan's lowering entry (GraphBackendResolver::lowerSegment): `request` carries the
  // recorded keyed-external values the segment's slots were admitted from, so each slot is
  // described as admission described it. The overload above wraps this one for a caller with
  // no plan request.
  bool compileSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey, int totalSlots,
                      int* requestedOutputSlotIndices,
                      int numRequestedOutputs) override;

  Status executeSegment(GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots,
                        void* stream) override;

  // ADR-0144: the DynamicOutputResizer-carrying overload. Reached for EVERY
  // segment this backend resolves once planningPolicy() advertises
  // supportsDataDependentExtents (the flag is request-level, not
  // per-segment), so an ordinary (non data-dependent) segment must keep
  // running exactly as before. Only seg.def.rangeHasDataDependentExtent
  // distinguishes the two cases -- see the .cu implementation for why a
  // data-dependent range's compiled kernel output buffer is currently only
  // safe when its true extent stays stable across every compiled execution
  // of the segment (the kernel bakes the output tensor's shape/strides at
  // emission time from whatever extent was observed during the segment's
  // one-time native warmup; it does not yet size itself to an upper bound,
  // so it cannot react to a true-count change on a later call with the same
  // input shape). Resizing is deliberately not attempted here without that
  // detection: see the .cu file and ADR-0144's GPU-lane section.
  Status executeSegment(const GraphBackendRequest& request, GraphSegment& seg,
                        NativeSlot* slots, NDArray** externalInputs,
                        int numExternalInputs, NDArray** outputSlots,
                        int totalOutputSlots, void* stream,
                        DynamicOutputResizer* dynamicOutputResizer) override;

  void invalidateCache() override;

  /**
   * Clear only the failed-compilation cache (negative cache).
   * Called during plan recompilation to allow previously-failed segments
   * (e.g., attention with seqK=0 before KV setup) to retry compilation
   * with updated external input shapes.  Unlike invalidateCache(), this
   * does NOT free compiled kernels.
   */
  void clearFailedSegmentCache();

  /**
   * Remove cache entries owned by the given live-plan segment instances.
   * Called from NativeDynamicShapePlan teardown to free compiled GPU modules
   * without invalidating another plan that happens to use the same slot range.
   */
  void invalidateCacheForSegments(const std::vector<const GraphSegment*>& segmentInstances) override;

  /**
   * Roll back resources temporarily transferred to an unsuccessful CUDA graph
   * capture while retaining the compiled kernels and loaded GPU modules.
   */
  bool rollbackCaptureOwnershipForSegments(
      const std::vector<const GraphSegment*>& segmentInstances);

#ifndef __JAVACPP_HACK__
  class ModuleResidencyLease;
  // Reserve the exact compiled artifact's entire module set before capture.
  // The caller keeps the lease until captured-module refs belong to replay handles.
  Status leaseModulesForCapture(GraphSegment& seg, NativeSlot* slots,
      NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
      int totalOutputSlots, ModuleResidencyLease& lease);
#endif

  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override;

#if defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
  // The Level Zero chip runs the CPU tree's plan, which offers every backend
  // its native-range runner through this interface
  // (NativeDynamicShapePlan_segments.cpp); it is this backend's ordered range
  // executor for the native gaps between compiled sub-kernels.
  void setNativeSlotExecutor(NativeSlotExecutor executor) override;
  void clearNativeSlotExecutor() override;
#endif

  static TritonGraphBackend& getInstance();
  using OrderedRangeExecutor = std::function<Status(int, int)>;
  static void setOrderedRangeExecutor(OrderedRangeExecutor executor);
  static void clearOrderedRangeExecutor();

  // Refresh all indirect arg table pinned host buffers with current NDArray
  // specialBuffer() addresses. Must be called before CUDA graph replay so the
  // graph's H2D memcpy nodes transfer up-to-date buffer pointers to device.
  // @param execStream  The execution stream (from LaunchContext), used for
  //                    event ordering so prior async work is visible.
  Status refreshArgTablesForReplay(GraphSegment& seg,
                                   NDArray** externalInputs, int numExternalInputs,
                                   NDArray** outputSlots, int totalOutputSlots,
                                   void* execStream = nullptr);

  /**
   * Copy consolidated arg table from host pinned buffer to device.
   * Called after refreshArgTablesForReplay to update device before graph replay.
   * This replaces ~N per-kernel cudaMemcpyAsync calls with ONE consolidated copy.
   */
  void copyConsolidatedArgTableToDevice(GraphSegment& seg, void* stream);

  /**
   * Record ONE consolidated arg-table copy at the start of a capture that holds
   * every island of the segment (a single merged graph with no live gap), and
   * have the segment's captured kernels read that table instead of recording
   * one copy node per kernel. Per-kernel copies exist because live gaps between
   * separately captured islands can change addresses mid-step; with the whole
   * segment in one graph nothing can, and ~1100 host-sourced copy nodes cost
   * ~9 ms of cudaGraphLaunch host time per replay. Returns false (and changes
   * nothing) when the segment has no consolidated table.
   */
  bool bakeConsolidatedArgTableIntoCapture(GraphSegment& seg, void* stream);
  /** Ends the capture scope opened by bakeConsolidatedArgTableIntoCapture. */
  void endBakedArgTableCapture(GraphSegment& seg);

  // Runs before capture begins. Returns KERNEL_FAILURE only when the alias
  // scratch arena cannot be allocated (device capacity; the error reference
  // carries the CUDA "out of memory" detail) so the caller can defer capture.
  // Every other failure throws.
  Status prepareAliasBindingsForCapture(GraphSegment& seg, NDArray** externalInputs,
      int numExternalInputs, NDArray** outputSlots, int totalOutputSlots, void* stream);
  // Pre-launch only: MAYBE requests the owning segment's rebuild lifecycle.
  // addressesUnchanged: the caller's address-drift checks establish that no
  // external input or output slot moved since the previous replay; together
  // with an unchanged binding generation, a segment that already passed is
  // passed again without re-resolving every argument.
  Status preflightAliasBindings(GraphSegment& seg, NDArray** externalInputs,
      int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
      bool addressesUnchanged = false);
  // Replay bypasses executeSingleKernel. The execution owner must record the
  // stream's consumption of captured pinned argument sources after submission.
  // rangeMinSlot/rangeMaxSlot restrict the recorded set to the sub-kernels whose
  // compiled slot range overlaps the range the just-replayed graph actually
  // captured: a merged-group graph or a standalone (unmerged) island graph only
  // ever covers its own slot sub-range, never the whole segment's compiled
  // kernel set. Leave both at the default -1 only for a replay that genuinely
  // launched the whole segment (monolithic single-graph segment replay).
  void recordArgumentSubmission(GraphSegment& seg, void* stream,
                                 int rangeMinSlot = -1, int rangeMaxSlot = -1);
  void awaitArgumentSubmissionsForRetirement(GraphSegment& seg);
  Status refreshSegmentRuntimeValues(GraphSegment& seg, NativeSlot* slots, void* stream);
  void recordSegmentReplay(GraphSegment& seg, void* stream);

  // ── ALIAS_PUB probe (diagnostic, BUF_FP_RING=1) ─────────────────────────
  // Snapshot of every sealed alias binding on this segment: the scratch and
  // logical device pointers plus byte length. Pointers are plan-lifetime
  // stable (scratch carved from the compiled segment's alias arena, logical
  // buffer SEAL_PINned), so the merged-replay owner can fingerprint them
  // before and after a replay without owning either allocation. The arena is
  // shared by the segment's sub-kernels, so post-replay scratch bytes hold the
  // last aliasing kernel's output. Not part of execution.
  struct AliasFingerprint {
    int    slotIdx;
    size_t bytes;
    void*  scratchBefore;
    void*  logicalBefore;
  };
  std::vector<AliasFingerprint> getCapturedAliasBuffers(const GraphSegment& seg) const;

  // KERNEL_PUB probe (diagnostic, BUF_FP_RING=1): output-buffer addresses for
  // every compiled sub-kernel of `seg` whose startSlot lies within
  // [slotFilterStart, slotFilterEnd]. scratchBefore/logicalBefore carry the
  // SAME device pointer (single-buffer snapshot). Diagnostic only.
  std::vector<AliasFingerprint> getSubKernelOutputBuffers(const GraphSegment& seg,
                                                          NDArray** outputSlots,
                                                          int totalOutputSlots,
                                                          int slotFilterStart,
                                                          int slotFilterEnd) const;

  // DEVICE_TABLE_PUB probe (diagnostic, BUF_FP_RING=1): the device arg-table
  // address of the subKernelIdx-th compiled sub-kernel of `seg` — the region
  // the graph's baked H2D node rewrites each replay and the kernel node
  // dereferences. nullptr if the sub-kernel has no device table. Diagnostic only.
  void* getSubKernelArgTableDevice(const GraphSegment& seg, size_t subKernelIdx) const;
#ifndef __JAVACPP_HACK__
  // Bounds and types come from the actual launch list, not driver error probes.
  // Only the first four values are displayed by the capture manifest.
  struct KernelParameterAudit {
    int count = -1;
    size_t widths[4] = {};
    bool pointers[4] = {};
  };
  KernelParameterAudit getKernelParameterAudit(const void* function, int deviceId) const;
#endif
  friend class ::sd::graph::NativeDynamicShapePlan;

  // Get the set of slot indices NOT covered by any sub-kernel (ordered native ranges).
  // Value-dependent producers remain live. A compiled consumer may stay covered only
  // when its current tensor metadata exactly matches the concrete compiled argument.
  // Used by batch-zero to only zero native-range outputs (Triton sub-kernel outputs are
  // NOT zeroed — they're fully written by the Triton kernel).
  std::unordered_set<int> getGapSlots(const GraphSegment& seg, NativeSlot* slots,
                                      NDArray** outputSlots, int totalOutputSlots) const;

  // Counters for diagnostics and testing
  LongType getTotalKernelLaunches() const { return totalKernelLaunches_; }
  LongType getTotalCacheHits() const { return totalCacheHits_; }
  void resetCounters() { totalKernelLaunches_ = 0; totalCacheHits_ = 0; }

  // ── Auto-tune profiling ──
  // On first execution of a segment, record kernel execution time.
  // If the time exceeds a threshold for the problem size, the segment is
  // marked for recompilation with alternative tile configurations.
  // This enables profile-guided optimization without upfront multi-variant compile.
  struct AutoTuneEntry {
    float firstExecTimeMs = 0.0f;    // Time of first execution (ms)
    int configIndex = 0;              // Which tile config was used (0 = default)
    int numAttempts = 0;              // Number of configs tried so far
    bool settled = false;             // True once the best config is found
    static constexpr int MAX_ATTEMPTS = 3;
  };
  std::unordered_map<LongType, AutoTuneEntry> autoTuneCache_;  // shapeKey → entry

 private:
  LongType totalKernelLaunches_ = 0;
  LongType totalCacheHits_ = 0;

  // ── Shared module cache: ONE loaded driver module per (device, content) ──
  // A Triton kernel's driver module is a pure function of its content: the
  // TTIR text plus the compile parameters -- exactly the key the Triton disk
  // cache stores its binary under (computeDiskCacheHash). Every CompiledKernel
  // whose TTIR hashes to the same key on the same device (the same sub-segment
  // of an equivalent or rebuilt plan, a shape-switch rebuild back to a seen
  // shape, identical sub-segments of one plan) shares ONE loaded
  // CUmodule/CUfunction through a SharedModule, so plan churn reuses the
  // resident module instead of recompiling or re-reading the disk cache
  // (the Vulkan pipeline cache shares pipelines per device the same way).
  // Segment-local state -- arg slot mapping, grid, arg tables, scratch --
  // stays per CompiledKernel.
  //
  // Ownership and residency:
  //  - Segment refs: every CompiledKernel holding the module (cache_ entries
  //    and in-flight compile results) holds a SharedModulePtr. An entry whose
  //    only holder is the shared table (use_count() == 1 under
  //    loadedKernelsMtx_) is an ORPHAN. Becoming an orphan does not unload:
  //    the module stays resident for the next equivalent kernel until the
  //    residency LRU evicts it. Only the table hands out a reference to an
  //    orphan (under loadedKernelsMtx_), so an orphan seen under the lock
  //    cannot gain a holder concurrently.
  //  - Capture refs: CapturedModuleRegistry handle refs on gpuModule. Every
  //    capture that bakes the function retains once for its replay handle;
  //    the handle's destruction releases it.
  //  - The LRU unloads only a module with 0 capture refs. Orphans are evicted
  //    before modules a live segment still uses; an evicted orphan's entry is
  //    erased, and an evicted entry a segment still references keeps its
  //    metadata and reloads from its retained host binary (hostBinary) on that
  //    segment's next launch, never from the disk cache: the cache may be
  //    disabled, wiped or bypassed (always-compile, kernel override), or its
  //    store may have failed.
  //  - moduleBytes is counted ONCE per loaded SharedModule (residentModuleBytes_
  //    and tritonDeviceMemory_), never once per segment that shares it.
  //
  // gpuModule/kernelFunction are written under loadedKernelsMtx_ and read
  // lock-free on the launch path; both are null while the module is evicted.
  struct SharedModule {
    std::string key;         // computeDiskCacheHash: the disk-cache key
    std::string kernelName;  // cuModuleGetFunction name (reload after eviction)
    int deviceId = -1;
    // False for modules loaded with tritonAlwaysCompile or from the kernel
    // override directory: those settings exist to bypass reuse, so no other
    // kernel is ever served the module (it is still tracked and evictable).
    bool shareable = true;
    std::atomic<void*> gpuModule{nullptr};
    std::atomic<void*> kernelFunction{nullptr};
    // Short-lived preload/capture/launch users; protected by loadedKernelsMtx_.
    // Unlike a compile reference, this reserves residency, including across reload.
    unsigned int residencyLeases = 0;
    size_t moduleBytes = 0;  // binary size proxy for the loaded module
    std::atomic<uint64_t> lruTick{0};
    // Launch metadata of the binary, identical for every holder of the key.
    int numWarps = 4;
    int sharedMemBytes = 0;
    int globalScratchBytes = 0;
    int globalScratchAlignment = 128;
    // The subgroup width the binary was lowered for (TritonCompiledBinary::threadsPerWarp).
    int threadsPerWarp = 32;
    // Host copy of the loaded binary (exactly `moduleBytes` bytes) and its
    // target: the source an evicted module reloads from. Freed with the entry.
    std::string hostBinary;
    TritonGpuTarget hostBinaryTarget = TritonGpuTarget::UNKNOWN;
    std::string hostBinaryArch;
  };
  using SharedModulePtr = std::shared_ptr<SharedModule>;

#ifndef __JAVACPP_HACK__
 public:
  // Native-internal scoped ownership, not a new cache or Java binding surface.
  class ModuleResidencyLease {
   public:
    explicit ModuleResidencyLease(TritonGraphBackend& backend) : backend_(backend) {}
    ~ModuleResidencyLease();
    ModuleResidencyLease(const ModuleResidencyLease&) = delete;
    ModuleResidencyLease& operator=(const ModuleResidencyLease&) = delete;
   private:
    friend class TritonGraphBackend;
    TritonGraphBackend& backend_;
    std::vector<SharedModulePtr> modules_;
    bool reserved_ = false;
  };
 private:
  void reserveModuleResidency(ModuleResidencyLease& lease,
                              const std::vector<SharedModulePtr>& modules);
#endif

  // Compiled kernel: shared GPU module + segment-local launch config
  struct CompiledKernel {
    // Segment reference on the shared driver module (null until loaded).
    SharedModulePtr module;
    // Driver module (CUmodule / hipModule_t / ze_module_handle_t); null while
    // the shared module is evicted.
    void* gpuModule() const {
      return module ? module->gpuModule.load(std::memory_order_acquire) : nullptr;
    }
    void* kernelFunction() const {
      return module ? module->kernelFunction.load(std::memory_order_acquire) : nullptr;
    }
    const char* diskCacheHash() const { return module ? module->key.c_str() : ""; }
    const char* kernelName() const { return module ? module->kernelName.c_str() : ""; }
    unsigned int gridX, gridY, gridZ;
    unsigned int blockX, blockY, blockZ;
    unsigned int sharedMemBytes;
    unsigned int globalScratchBytes;      // Triton 3.6.0+ global scratch memory
    unsigned int globalScratchAlignment;  // Alignment for scratch allocation
    int numWarps;
    bool useDynamicGrid;   // the grid derives from n_elements (every stage kernel: false, gridX is the stage's)
    bool useIndirectArgs;  // the kernel takes (argTable, n_elements): every stage kernel
    // true if some argument or the stage's work exceeds INT32_MAX elements,
    // so positions and the n_elements kernel arg are i64 instead of i32. The
    // host launcher must pack n_elements as int64_t, not int, when this is
    // true (TritonGraphBackend_kernel.cu).
    bool useWideIndex;

    // ADR-0144: where the kernel's dispatch publishes its data-dependent
    // true count (kernelspec::compactionTotalScratch of its compaction
    // contract): the CompiledSegment::stageScratch entry and the byte offset
    // of the count in it. -1 when the dispatch publishes none.
    int compactionTotalScratch;
    size_t compactionTotalByteOffset;

#if defined(SD_CUDA) || (defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO))
    // One shared GPU runtime binding per range member whose RUNTIME_STATE this
    // stage reads; slot is that member's plan slot (TritonKernelArg::
    // randomSlotIndex). Only a member's last state-reading stage advances its
    // generator. Device state outlives any graph that bakes it. On the Level
    // Zero chip only each binding's `descriptor` is read: its launcher stages
    // the words on the host (kernelspec::RuntimeStateStaging) once per dispatch.
    struct RuntimeMember {
      GpuRuntimeStateBinding binding;
      int slot = -1;
    };
    std::vector<RuntimeMember> runtime;
    // ADR-0194 R1: unified range SHAPE_TABLE binding when this stage reads one.
    // On CUDA, storage is prepared in Step 5 and refreshed via by-value stream
    // writes; on Level Zero, only members/kernel/memberSlots are read to stage
    // words on host per launch.
    GpuRangeShapeTableBinding rangeShapeTable;
    // The binding of the member at plan slot `slot`; null when this stage
    // reads none of that member's state.
    RuntimeMember* runtimeAt(int slot) {
      for (auto& member : runtime)
        if (member.slot == slot) return &member;
      return nullptr;
    }
    const RuntimeMember* runtimeAt(int slot) const {
      for (const auto& member : runtime)
        if (member.slot == slot) return &member;
      return nullptr;
    }
#endif

    // Module residency (bytes, LRU tick, loaded device, disk-cache key) lives
    // on the SharedModule: it is a property of the shared driver module, not
    // of each kernel that launches it.

    // Sub-segment range (absolute slot indices)
    int startSlot_;
    int endSlot_;

    // The indirect table's arguments, in order (TritonKernelArg::Kind).
    std::vector<TritonKernelArg> argSlotMapping;
    // What the kernel bakes of each argument's extents and strides, rows in argSlotMapping order
    // (ADR-0194 R4, ruling 62cfec07 Q3): every() until the Triton lane's emitted-text audit proves
    // a smaller set. The value-dependent-shape staleness check projects through it.
    BakedExtentDeclaration baked;
#ifndef __JAVACPP_HACK__
    KernelParameterAudit parameterAudit;
#endif

    // Compilation audit
    std::vector<CompilationAuditEntry> audit;

    // Why this range failed to compile (empty when `module` is set). Copied
    // from TritonIRModule::failureReason, or set directly by
    // compileToGpuBinary for failures past IR build (PTX/cubin/loader/launch
    // config). ADR-0141: a post-admission build failure must be reported with
    // a reason and thrown, never silently replaced with native execution.
    std::string failureReason;

#ifdef SD_CUDA
    struct AliasBinding {
      int argIdx;
      void* origPtr;
      void* tempPtr;
      size_t bytes;
      int slotIdx;
      LongType byteOrigin = 0;  // physical span begins before a negative-stride logical base
    };
    std::vector<AliasBinding> aliasBindings;
    std::vector<void*> bindingPointers;
    std::vector<size_t> bindingBytes;
    bool aliasBindingsCaptured = false;
    int aliasDeviceId = -1;
    // Separate from preallocReadyEvent: this fences H2D source consumption,
    // including graph submissions that do not enter the kernel launcher.
    void* argumentConsumedEvent = nullptr;
    bool argumentSubmissionPending = false;
    uint64_t argumentVersion = 0;

    // Persistent launch workspace to avoid per-launch cudaMalloc/cudaFree churn.
    // These buffers are reused across executions for the same compiled kernel.
    void* cachedArgTableDevice;
    size_t cachedArgTableBytes;
    int cachedArgTableDeviceId;
    // Persistent pinned host buffer for the arg table — required for CUDA graph
    // capture. The graph records the cudaMemcpyAsync source address, so it must
    // remain valid across graph replays (stack-local vectors would be dead).
    void* cachedArgTableHostPinned;
    size_t cachedArgTableHostPinnedBytes;
    // Set when a CUDA graph captured an H2D node whose SOURCE is
    // cachedArgTableHostPinned: ownership of destruction moves to the replay
    // handle (capturedHostPtrs, freed at handle death). The block stays here as
    // the per-step arg MAILBOX (host writes + baked H2D re-reads), but teardown
    // and growth paths must NOT pool-free it — doing so kills the driver's host
    // registration under the live graph and the next cudaGraphLaunch SIGSEGVs
    // (pointer-matched: freePinnedHost of a baked src between capture and replay).
    bool cachedArgTableCaptureOwned;
    // The kernel's GPU MODULE has no per-kernel capture flag: its capture
    // ownership is the per-module handle refcount in CapturedModuleRegistry
    // (modreg). Every capture that bakes this kernel retains once for the
    // replay handle that owns the graph, the handle's destruction releases it,
    // and the residency LRU evicts only while that count is 0. A flag here went
    // stale: it stayed set after the owning handle died, and a re-capture of
    // the cached kernel skipped its retain.
    void* cachedGlobalScratchDevice;
    size_t cachedGlobalScratchBytes;
    int cachedGlobalScratchDeviceId;
#endif
#if defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
    // Level Zero launch workspace (ADR-0193 section 4), allocated at compile
    // time in the chip's one context (allocateLevelZeroWorkspace) and freed
    // with the cache entry: the indirect argument table's device copy, the
    // USM host block it is written to and copied from, and Triton's
    // per-program global scratch.
    void* lzArgTableDevice = nullptr;
    void* lzArgTableHost = nullptr;
    size_t lzArgTableBytes = 0;
    void* lzGlobalScratchDevice = nullptr;
    size_t lzGlobalScratchBytes = 0;
#endif

    /**
     * Returns true if any buffer arg references a dynamic slot (external input
     * or intermediate whose output slot index is in the segment's owned set).
     * Only sub-kernels whose args are ALL frozen weights return false.
     *
     * IMPORTANT: segmentOwnedOutputSlots must contain the actual output slot
     * indices from wiring.outputSlotIndices, NOT the op-slot range. These
     * numbering spaces diverge in multi-output/wide ops.
     */
    bool hasDynamicArgsInSegment(const std::unordered_set<int>& segmentOwnedOutputSlots) const {
      if (!useIndirectArgs) return false;
      for (const auto& arg : argSlotMapping) {
        if (arg.isScratch()) continue;          // segment-owned, fixed for the entry's life
        if (arg.isRuntimeState()) return true;  // the generator state is rebound every launch
        if (arg.slotIndex < 0) return true;  // external input = always dynamic
        if (segmentOwnedOutputSlots.count(arg.slotIndex) > 0) return true;  // segment intermediate
      }
      return false;
    }

    CompiledKernel()
        : gridX(1), gridY(1), gridZ(1),
          blockX(1), blockY(1), blockZ(1),
          sharedMemBytes(0), globalScratchBytes(0), globalScratchAlignment(128),
          numWarps(4),
          useDynamicGrid(false),
          useIndirectArgs(true),
          useWideIndex(false),
          compactionTotalScratch(-1), compactionTotalByteOffset(0),
          startSlot_(-1), endSlot_(-1)
#ifdef SD_CUDA
          , cachedArgTableDevice(nullptr), cachedArgTableBytes(0),
            cachedArgTableDeviceId(-1),
            cachedArgTableHostPinned(nullptr), cachedArgTableHostPinnedBytes(0),
            cachedArgTableCaptureOwned(false),
            cachedGlobalScratchDevice(nullptr), cachedGlobalScratchBytes(0),
            cachedGlobalScratchDeviceId(-1)
#endif
    {}
  };

  // A compiled segment holds one sub-kernel per emitted stage of every
  // admitted dispatch or chained range (in plan order); the slots between
  // them run natively as ordered ranges.
  struct SlotRange {
    int startSlot;
    int endSlot;
  };

  struct CompiledSegment {
#ifdef SD_CUDA
    GpuArtifactEvidence evidence;
#endif
    std::vector<CompiledKernel> subKernels;
    std::vector<SlotRange> orderedRanges;   // Native-executed ranges between Triton islands
    std::vector<CompilationAuditEntry> audit;  // Combined audit across all sub-kernels
    // Stored copy of the dtype hash that was used to key this entry in cache_.
    // Lets lookup sites that don't have outputSlots (e.g. copyConsolidatedArgTableToDevice,
    // getGapSlots) reconstruct the exact SegmentCacheKey without recomputing.
    size_t segInternalDtypeHash = 0;
    // Raw-buffer layout transport (LayoutStorageAction::BUFFER_BYTES: linear_copy, bitcast).
    bool rawBufferCopy = false;
    bool rawBufferReinterpret = false;

    // The scratch the stages of the segment's dispatches exchange through:
    // every dispatch's TritonStagedDispatch::scratch, appended in plan order
    // (a SCRATCH argument's scratchIndex names one entry). Allocated once at
    // compile time on the compile device, outside any capture, reused by
    // every execution and replay, and freed with the segment.
    struct StageScratch {
      LongType elements = 0;               // KernelScratch::elements
      DataType type = DataType::UNKNOWN;   // KernelScratch::type
      void* device = nullptr;
      size_t bytes = 0;
      int deviceId = -1;
    };
    std::vector<StageScratch> stageScratch;
#if defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
    // The Level Zero device allocateLevelZeroWorkspace placed this entry's
    // workspace (stage scratch, argument tables, global scratch) on.
    int lzDeviceId = -1;
#endif

#ifdef SD_CUDA
    // Consolidated arg table: single pinned host + device buffer for ALL sub-kernels.
    // Each sub-kernel references an offset in this buffer instead of its own buffer.
    // One cudaMemcpyAsync replaces N per-kernel copies (reduces graph nodes by ~N).
    bool useConsolidatedArgTable = false;
    void* consolidatedArgTableHostPinned = nullptr;
    void* consolidatedArgTableDevice = nullptr;
    size_t consolidatedArgTableBytes = 0;
    int consolidatedArgTableDeviceId = -1;
    // Same capture-ownership contract as cachedArgTableCaptureOwned: once a
    // captured graph bakes this pinned block as an H2D source, destruction
    // belongs to the replay handle; pool-freeing it under the live graph
    // SIGSEGVs the next cudaGraphLaunch.
    bool consolidatedArgTableCaptureOwned = false;
    // Set while a whole-segment capture carries one consolidated copy; the
    // segment's kernels then launch without per-kernel copy nodes.
    bool argTableBakedInCapture = false;
    // Per-kernel byte offsets into the consolidated buffer
    std::vector<size_t> consolidatedArgTableOffsets;
    // Per-kernel: whether this kernel has any dynamic (non-constant) args
    std::vector<bool> hasDynamicArgs;
    // cudaEvent_t recorded after async preallocation; stored as void* to keep
    // CUDA types out of this header's non-CUDA translation units.
    void* preallocReadyEvent = nullptr;
    // Single shared submission event recorded once per captured-graph / segment
    // submission on the execution stream (replaces O(subKernels) per-kernel
    // cudaEventRecord calls per decode step).
    void* sharedSubmissionEvent = nullptr;
    bool sharedSubmissionPending = false;
    // Alias scratch arena shared by every sub-kernel of this segment. A kernel
    // whose output overlaps an input writes through scratch and copies back on
    // the same stream before the next sub-kernel launches (captured graphs keep
    // that order), so the arena holds the largest single kernel's need, not the
    // sum over kernels. Each kernel's scratch offsets are deterministic. When the
    // arena must grow while a captured graph may still reference it, the old
    // block is retired and freed only with the cache entry.
    void* aliasArena = nullptr;
    size_t aliasArenaBytes = 0;
    int aliasArenaDeviceId = -1;
    std::vector<void*> retiredAliasArenas;

    /**
     * Returns true if dirty tracking classification was computed at compile time.
     */
    bool hasDirtyTrackingInfo() const {
      return !hasDynamicArgs.empty();
    }

    /**
     * Returns true if sub-kernel ki is classified as fully static by dirty tracking.
     * A static sub-kernel has no dynamic args — all buffer pointers are frozen weights
     * that never change between replay steps, so its arg table row can be skipped.
     */
    bool isSubKernelStatic(size_t ki) const {
      return ki < hasDynamicArgs.size() && !hasDynamicArgs[ki];
    }

    /**
     * Returns the number of sub-kernels classified as fully static.
     */
    int countStaticSubKernels() const {
      int count = 0;
      for (bool d : hasDynamicArgs) if (!d) count++;
      return count;
    }

    /**
     * Populate dirty tracking classification for all sub-kernels in this segment.
     * Called once at compile time. Each sub-kernel is classified as dynamic if any
     * of its buffer args reference an output slot produced by an op in this segment.
     *
     * Uses wiring.outputSlotIndices (global output slot indices) — NOT the op-slot
     * range — because argSlotMapping.slotIndex values are output slot indices and
     * can exceed the op-slot range in graphs with multi-output or wide ops.
     */
    void classifyDirtyTracking(NativeSlot* slots, int segStartSlot, int segEndSlot) {
      // Build the set of all output slot indices produced by ops in this segment
      std::unordered_set<int> ownedOutputSlots;
      for (int i = segStartSlot; i <= segEndSlot; i++) {
        for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
          ownedOutputSlots.insert(slots[i].wiring.outputSlotIndices[o]);
        }
      }
      hasDynamicArgs.resize(subKernels.size(), false);
      for (size_t ki = 0; ki < subKernels.size(); ki++) {
        hasDynamicArgs[ki] = subKernels[ki].hasDynamicArgsInSegment(ownedOutputSlots);
      }
    }
#endif

    // Every sub-kernel holds its shared module (one the LRU evicted reloads
    // from the disk cache on its next launch).
    bool isValid() const {
      for (const auto& k : subKernels) {
        if (!k.module) return false;
      }
      return !subKernels.empty();
    }
  };

  // Per-segment cache (keyed by owning segment instance + shape/config/device).
  // CompiledKernel contains mutable pinned/device arg tables used as graph
  // replay mailboxes, so entries must never be shared by distinct live plans.
  // GPU driver module handles are also device/context-bound.
  struct SegmentCacheKey {
    int startSlot;
    int endSlot;
    LongType shapeKey;
    int deviceId;
    bool graphCapture;                // Whether tritonGraphCapture was enabled (affects MATMUL handling)
    const GraphSegment* segmentInstance;  // Runtime owner of mutable compiled-segment state
    // FNV-1a hash of the DataType of every output slot owned by this segment
    // (i.e. segment-internal intermediate arrays).  computeSegmentShapeKey() already
    // hashes dtype for cross-segment (external) inputs; this field covers the
    // segment-internal produced arrays whose dtype does NOT appear in shapeKey.
    // Without it a FLOAT32 kernel and an INT8 kernel with the same shapes can
    // collide in the cache (same shapeKey, different internal dtypes → wrong kernel).
    size_t segInternalDtypeHash;
    // ADR-0168 DispatchEpoch fingerprint the segment is compiled under (routing policy, numerics
    // permissions, helper config, Triton compile scope). The constructor reads it itself, so a call
    // site cannot leave it out; there is no default constructor and no default for any argument.
    uint64_t dispatchFingerprint;
    SegmentCacheKey(int start, int end, LongType shape, int device, bool capture, const GraphSegment* instance,
                    size_t segDtypeHash)
        : startSlot(start),
          endSlot(end),
          shapeKey(shape),
          deviceId(device),
          graphCapture(capture),
          segmentInstance(instance),
          segInternalDtypeHash(segDtypeHash),
          dispatchFingerprint(config::DispatchEpoch::getInstance().fingerprint()) {}
    bool operator==(const SegmentCacheKey& o) const {
      return startSlot == o.startSlot &&
             endSlot == o.endSlot &&
             shapeKey == o.shapeKey &&
             deviceId == o.deviceId &&
             graphCapture == o.graphCapture &&
             segmentInstance == o.segmentInstance &&
             segInternalDtypeHash == o.segInternalDtypeHash &&
             dispatchFingerprint == o.dispatchFingerprint;
    }
  };
  struct SegmentCacheHash {
    size_t operator()(const SegmentCacheKey& k) const {
      size_t h = std::hash<int>()(k.startSlot);
      h ^= std::hash<int>()(k.endSlot) << 1;
      h ^= std::hash<LongType>()(k.shapeKey) << 2;
      h ^= std::hash<int>()(k.deviceId) << 3;
      h ^= std::hash<bool>()(k.graphCapture) << 7;
      h ^= std::hash<const GraphSegment*>()(k.segmentInstance) << 8;
      h ^= std::hash<size_t>()(k.segInternalDtypeHash) << 9;
      h ^= std::hash<uint64_t>()(k.dispatchFingerprint) << 10;
      return h;
    }
  };

  std::unordered_map<SegmentCacheKey, CompiledSegment, SegmentCacheHash> cache_;
  // Negative cache: segment/shape/device keys that previously failed Triton compilation.
  // This avoids repeating expensive compile attempts for known-bad shapes on a given device.
  std::unordered_set<SegmentCacheKey, SegmentCacheHash> failedCache_;
  mutable std::mutex cacheMtx_;
  // Bumped whenever any compiled kernel's argument bindings, published argument
  // table or alias scratch change, or cache entries are added or removed.
  std::atomic<uint64_t> bindingGeneration_{1};
  void noteBindingsChanged() { bindingGeneration_.fetch_add(1, std::memory_order_relaxed); }
  // Binding generation at which each segment last passed preflightAliasBindings
  // (guarded by cacheMtx_).
  std::unordered_map<const GraphSegment*, uint64_t> aliasPreflightPassed_;
  // ROW_AUDIT diagnostic (level=full): start slots already audited once, so the
  // full row dump is emitted exactly once per compiled sub-kernel.
  std::unordered_set<int> firstRowAuditSlots_;

  // Secondary index: (segment instance, slots, shapeKey, deviceId) → segInternalDtypeHash.
  // Populated whenever a CompiledSegment is inserted into cache_; used by lookup sites
  // that don't have access to outputSlots (e.g. refreshArgTablesForReplay,
  // copyConsolidatedArgTableToDevice, getGapSlots) to recover the dtype hash needed
  // to build the correct SegmentCacheKey.  Protected by cacheMtx_.
  struct DtypeIndexKey {
    int startSlot;
    int endSlot;
    LongType shapeKey;
    int deviceId;
    const GraphSegment* segmentInstance;
    bool operator==(const DtypeIndexKey& o) const {
      return startSlot == o.startSlot && endSlot == o.endSlot &&
             shapeKey == o.shapeKey && deviceId == o.deviceId &&
             segmentInstance == o.segmentInstance;
    }
  };
  struct DtypeIndexHash {
    size_t operator()(const DtypeIndexKey& k) const {
      size_t h = std::hash<int>()(k.startSlot);
      h ^= std::hash<int>()(k.endSlot) << 1;
      h ^= std::hash<LongType>()(k.shapeKey) << 2;
      h ^= std::hash<int>()(k.deviceId) << 3;
      h ^= std::hash<const GraphSegment*>()(k.segmentInstance) << 4;
      return h;
    }
  };
  std::unordered_map<DtypeIndexKey, size_t, DtypeIndexHash> dtypeIndex_;

  // Look up the segInternalDtypeHash for a previously-compiled segment.
  // Returns 0 if not found (safe: lookup with 0 will miss cache_ and fall through).
  // MUST be called with cacheMtx_ held.
  size_t lookupDtypeHash(int startSlot, int endSlot, LongType shapeKey, int deviceId,
                         const GraphSegment* segmentInstance) const {
    auto it = dtypeIndex_.find(
        DtypeIndexKey{startSlot, endSlot, shapeKey, deviceId, segmentInstance});
    return (it != dtypeIndex_.end()) ? it->second : size_t{0};
  }

  // Find a compiled segment matching every SegmentCacheKey field EXCEPT segInternalDtypeHash.
  // Fallback for the key-recovery sites (refreshArgTablesForReplay, copyConsolidatedArgTable,
  // getGapSlots) when the dtypeIndex_ entry is missing (e.g. evicted/erased between compile and
  // replay): a silent miss there would falsely take the "no Triton sub-kernels" path and mark
  // args current, replaying with STALE arg tables. Distinct dtype variants of the same
  // (slots, shapeKey, device) cannot coexist for one live plan instance, so a unique loose match
  // is the segment being replayed. Returns nullptr only if no candidate (or an ambiguous pair)
  // exists. MUST be called with cacheMtx_ held.
  const CompiledSegment* findCompiledSegmentAnyDtype(const SegmentCacheKey& partial) const {
    const CompiledSegment* found = nullptr;
    for (const auto& e : cache_) {
      const SegmentCacheKey& k = e.first;
      if (k.startSlot == partial.startSlot && k.endSlot == partial.endSlot &&
          k.shapeKey == partial.shapeKey && k.deviceId == partial.deviceId &&
          k.graphCapture == partial.graphCapture &&
          k.segmentInstance == partial.segmentInstance) {
        if (found != nullptr) return nullptr;  // ambiguous — caller keeps its miss path
        found = &e.second;
      }
    }
    return found;
  }

  // The compiled entry a replay-time operation on this live segment addresses:
  // exact key, then any dtype hash, then the live-segment and cross-device
  // matches. Null when the segment has no compiled entry.
  CompiledSegment* findCompiledSegmentForReplay(GraphSegment& seg);

  CompiledSegment* findCompiledSegmentAnyDtype(const SegmentCacheKey& partial) {
    return const_cast<CompiledSegment*>(
        static_cast<const TritonGraphBackend*>(this)->findCompiledSegmentAnyDtype(partial));
  }

  // Resolve a previously compiled artifact by the immutable identity of its
  // owning live-plan segment. Process-global Triton tuning flags are mutable:
  // a decoder pipeline may apply a benchmark profile while an already-captured
  // vision plan remains live. Replay must keep using the artifact compiled for
  // that segment rather than reconstructing its key from the new global flags.
  // A second match is a lifecycle error, so ambiguity fails closed.
  const CompiledSegment* findCompiledSegmentForLiveSegment(
      const SegmentCacheKey& partial) const {
    const CompiledSegment* found = nullptr;
    for (const auto& entry : cache_) {
      const SegmentCacheKey& key = entry.first;
      if (key.startSlot == partial.startSlot && key.endSlot == partial.endSlot &&
          key.shapeKey == partial.shapeKey && key.deviceId == partial.deviceId &&
          key.segmentInstance == partial.segmentInstance) {
        if (found != nullptr) return nullptr;
        found = &entry.second;
      }
    }
    return found;
  }

  CompiledSegment* findCompiledSegmentForLiveSegment(
      const SegmentCacheKey& partial) {
    return const_cast<CompiledSegment*>(
        static_cast<const TritonGraphBackend*>(this)
            ->findCompiledSegmentForLiveSegment(partial));
  }

 public:
  // Per-device GPU memory consumed by compiled Triton segments: modules PLUS
  // their device-side arg tables, sync counters and global scratch. A
  // footprint report only -- the residency LRU never enforces against it
  // (those buffers are not evictable); see getResidentModuleBytes().
  static constexpr int kMaxTritonDevices = 16;
  void recordModuleAlloc(int deviceId, size_t bytes);
  void recordModuleFree(int deviceId, size_t bytes);
  size_t getTritonModuleMemory(int deviceId) const;
  size_t getTotalTritonModuleMemory() const;

  // Bytes of the loaded shared CUmodules the residency LRU tracks on
  // `deviceId`: by construction the sum of moduleBytes over the loaded
  // entries of sharedModules_[dev], each counted once however many segments
  // share it. What the budget and the module-residency warning apply to.
  // 0 for an out-of-range device.
  size_t getResidentModuleBytes(int deviceId) const;

  // The part of getResidentModuleBytes(deviceId) pinned by live captured
  // graphs (CapturedModuleRegistry handle refs > 0): never evictable until
  // the replay handles that bake those modules are destroyed. Returns to its
  // earlier value once every capture of a destroyed plan was released, so a
  // leaked capture retain shows up here as bytes that never unpin.
  size_t getPinnedModuleBytes(int deviceId) const;

  // Read-only diagnostic: the content identity of every loaded shared module
  // on `deviceId`, one "<key> pinned=<0|1>" line per module (key = the Triton
  // disk-cache content hash, pinned = a live capture handle references it),
  // sorted. Exactly the modules getResidentModuleBytes(deviceId) sums. Empty
  // for an out-of-range device or none loaded.
  std::string getResidentModuleKeys(int deviceId) const;

  // ── ModuleResidencyCache (LRU eviction over the shared modules) ──
  // Every loaded SharedModule is an entry of sharedModules_[dev] (whatever the
  // budget was at load time, so lowering the budget later can evict it) and
  // its moduleBytes are counted in residentModuleBytes_[dev]; both change
  // together, under loadedKernelsMtx_, in installSharedModule /
  // reloadSharedModule / evictIfOverBudget / releaseOrphanSharedModules only.
  // When residentModuleBytes_[dev] exceeds
  // env.triton().moduleResidencyBudgetBytes() (if > 0), unpinned modules on
  // that device are unloaded via cuModuleUnload -- orphans first, then the
  // least recently used -- until usage drops below the budget. An evicted
  // module a live segment still references reloads from the (atomic) disk
  // cache on its next launch.
  //
  // Thread safety: the table, residentModuleBytes_ and the module handles are
  // written under loadedKernelsMtx_. touchModule writes lruTick with relaxed
  // atomicity (a stale tick is fine — eviction picks the lowest, not the
  // exact lowest). Lock order: cacheMtx_ -> loadedKernelsMtx_ ->
  // CapturedModuleRegistry mutex (a leaf).

  // Bump the LRU tick on a kernel launch.  Cheap, lock-free.
  void touchModule(CompiledKernel* k);

  // A segment reference on the resident shareable module stored under `key`
  // on `deviceId`, or null when none is resident (an evicted entry is not
  // served: the caller loads the binary, and installSharedModule refills the
  // entry). Counts a shared-module hit.
  SharedModulePtr acquireSharedModule(int deviceId, const std::string& key);

  // Install a freshly loaded module (already resolved to `kernelFunction`) as
  // the shared module for (deviceId, key) and return a segment reference on
  // it. If a concurrent compile installed the same key first, the duplicate
  // is unloaded and the resident module is returned instead. Accounts the
  // bytes once and runs an eviction sweep that never evicts the new module.
  SharedModulePtr installSharedModule(int deviceId, const std::string& key,
                                      const std::string& kernelName, bool shareable,
                                      void* gpuModule, void* kernelFunction,
                                      const TritonCompiledBinary& binary);

  // Reload an evicted shared module from the disk cache (launch path and
  // preload). Returns Status::OK when the module is resident afterwards
  // (including when it already was) or KERNEL_FAILURE if the disk-cache read
  // or cuModuleLoadDataEx fails.
  Status reloadSharedModule(SharedModule* m);

  // reloadSharedModule for the kernel's shared module.
  Status reloadModuleIfEvicted(CompiledKernel* k);

  // Run an eviction sweep on every device whose resident modules exceed the
  // budget. Called after segment references were dropped (cache
  // invalidation), when new orphans may be evictable.
  void evictAllDevicesIfOverBudget();

  // While residentModuleBytes_[deviceId] > moduleResidencyBudgetBytes(),
  // unload an unpinned shared module on that device (orphans first, then the
  // least recently used). Caller may exclude one module from eviction (e.g.
  // the module that just got loaded so it does not immediately evict itself).
  // Caller must NOT hold loadedKernelsMtx_; the function takes the lock.
  void evictIfOverBudget(int deviceId, const SharedModule* dontEvict = nullptr);

  // Launch-path release point: when a capture handle released the last pin on
  // any module since the previous sweep (modreg::unpinEpoch moved), sweep every
  // over-budget device, never evicting `launching` on `deviceId`. Two atomic
  // loads when nothing was unpinned. Must not run while the launch stream is
  // capturing.
  void sweepAfterModuleUnpin(int deviceId, const SharedModule* launching);

  // ── Batched preload ────────────────────────────────────────────────────────
  // Force-load every CompiledKernel module in the cache into GPU memory in a
  // single pass.  Called at the end of platformPrecompileSegments so DSP
  // execution does not pay per-segment lazy-load latency on the first replay,
  // and so any disk-cache reload work happens up front rather than scattered
  // through the steady-state hot path.
  //
  // For each cached CompiledKernel:
  //   - If gpuModule != nullptr, count its bytes toward the projected total.
  //   - Otherwise (e.g., previously evicted), reload from the disk cache via
  //     reloadModuleIfEvicted() and count the freshly-loaded bytes.
  //
  // Before doing any reloads, the projected total is compared against
  // env.triton().moduleResidencyBudgetBytes() (when > 0); if the projection
  // exceeds the budget a loud sd_printf warning is emitted but the preload
  // still runs (the budget is advisory at preload time — eviction will trim
  // after the fact if needed).
  //
  // @param deviceId  Device that the caller has already activated via
  //                  cudaSetDevice — used both for the budget check and as
  //                  the device-id passed to recordModuleAlloc on reloads.
  // @return Status::OK on success, KERNEL_FAILURE if any reload fails.
  Status preloadAllModules(int deviceId);

 private:
  std::atomic<size_t> tritonDeviceMemory_[kMaxTritonDevices]{};

  // Residency LRU bookkeeping
  mutable std::mutex loadedKernelsMtx_;
  // Shared module table per device: disk-cache key -> module. Non-shareable
  // modules are stored under a unique private key no lookup ever matches.
  // Guarded by loadedKernelsMtx_.
  std::unordered_map<std::string, SharedModulePtr> sharedModules_[kMaxTritonDevices];
  uint64_t privateModuleSerial_ = 0;  // guarded by loadedKernelsMtx_
  // Sum of moduleBytes over the LOADED entries of sharedModules_[dev];
  // guarded by loadedKernelsMtx_.
  size_t residentModuleBytes_[kMaxTritonDevices]{};
  // Debug-build check (at every eviction sweep) that residentModuleBytes_[dev]
  // equals the sum over the loaded entries. Requires loadedKernelsMtx_ held.
  void assertResidencyAccountingLocked(int deviceId) const;
  // Drop every UNPINNED orphan shared module (no segment holds it, no capture
  // handle bakes it) on every device: unloaded and erased now. A pinned
  // orphan stays tracked -- its bytes stay counted in residentModuleBytes_
  // and getPinnedModuleBytes -- until its last capture handle releases it and
  // an eviction sweep unloads it, so a leaked capture retain stays visible.
  // Used when the whole compile cache is invalidated.
  void releaseOrphanSharedModules();
  // After a module was (re)loaded on deviceId: eviction sweep that never
  // evicts `loaded`, then the module-residency warn check. Caller must NOT
  // hold loadedKernelsMtx_.
  void afterModuleLoaded(int deviceId, const SharedModule* loaded);
  std::atomic<uint64_t> lruTickCounter_{1};
  // modreg::unpinEpoch() value the last sweepAfterModuleUnpin consumed.
  std::atomic<uint64_t> sweptUnpinEpoch_{0};
  // Shared (backend-neutral) residency warn latch; see ModuleResidencyWarning.h.
  ModuleResidencyWarnLatch residencyWarn_;
  static constexpr const char* kTritonResidencyRemedy =
      "Consider raising ND4J_TRITON_MODULE_RESIDENCY_BUDGET_BYTES or the warn ceiling.";
  // Most recent compilation audit
  std::vector<CompilationAuditEntry> lastCompilationAudit_;

  // Both compileSegment overloads: what Triton compiles does not depend on whether the plan
  // later captures the segment into a CUDA graph. `request` is what central admission
  // described the segment's slots from (dispatchAndAdmitSlots reads it through
  // dispatchLaneSlot, LaneSegmentAdmission.h).
  bool compileSegmentRanges(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                            NDArray** externalInputs, int numExternalInputs,
                            NDArray** outputSlots, int totalOutputSlots,
                            LongType shapeKey, int totalSlots,
                            int* requestedOutputSlotIndices, int numRequestedOutputs);

  // Default max parallel compilations for inner sub-range parallelism
  // within a single segment's compileSegment() call.
  //
  // Thread safety is ensured by per-thread isolation of compilation state:
  //   - Each sub-segment creates its own MLIRContext (in TritonIRBuilder)
  //   - Each compile() call creates stack-local LLVMContext, TargetMachine,
  //     and PassManager instances
  //   - Shared global state is protected by targeted mutexes:
  //     * LLVM target init: std::once_flag
  //     * MLIR dialect registry: mlirRegistryMtx / mlirTranslationMtx
  //     * cuModuleLoadDataEx: loadModuleMtx (CUDA driver JIT is not thread-safe)
  //
  // Override with ND4J_TRITON_BUILD_THREADS=N environment variable.
  static constexpr int DEFAULT_MAX_PARALLEL_COMPILATIONS = 8;

  // Configurable max parallel compilations (set via ND4J_TRITON_BUILD_THREADS env var)
  static int maxParallelCompilations_;
  static std::mutex configMtx_;
  static thread_local OrderedRangeExecutor orderedRangeExecutor_;

 public:
  // Maximum number of ops that can be compiled into a single Triton kernel.
  // Larger segments exceed register limits (441K virtual regs for 3840 ops).
  // Segments exceeding this are split into sub-segments automatically.
  // Increased from 512 to 768 to reduce kernel launch overhead while staying
  // within register pressure limits for most decoder models.
  static constexpr int MAX_COMPILABLE_OPS = 768;

  // Maximum number of sub-kernels to compile in parallel.
  // Limited to avoid excessive memory usage during LLVM compilation.
  // Each parallel compilation uses ~1-2GB RAM.
  // Set via environment variable ND4J_TRITON_BUILD_THREADS (default: 4)
  static int getMaxParallelCompilations();
  static void setMaxParallelCompilations(int maxThreads);

  // Compute a dtype hash over the segment's CROSS-SEGMENT inputs — the external
  // input arrays and slot-outputs produced OUTSIDE [startSlot, endSlot] that feed
  // ops in the segment.  This is the same array set whose SHAPES computeSegmentShapeKey()
  // hashes; folding in their DTYPES here makes an INT8 KV cache map to a DISTINCT
  // cache entry from the FLOAT32 kernel of the same shape.  Needed because ADR 0107 V2
  // feeds an INT8 buffer into a graph whose KV placeholders are declared FLOAT, so the
  // fed dtype (not the declared shape) is what distinguishes the kernel.
  //
  // externalInputs / numExternalInputs — the live fed external arrays.
  // outputSlots / totalOutputSlots     — the plan's full output-slot array.
  // slots                              — the plan's NativeSlot array.
  // Slots outside [startSlot, endSlot] are ignored.
  static size_t computeSegInternalDtypeHash(NativeSlot* slots,
                                            int startSlot, int endSlot,
                                            NDArray** externalInputs, int numExternalInputs,
                                            NDArray** outputSlots, int totalOutputSlots);

  // ADR-0144: resolves the already-compiled segment's stage scratch buffer
  // that holds the published true count of the dispatch covering
  // `dataDependentSlot`, so the data-dependent-extent executeSegment
  // overload (9-arg, TritonGraphBackend_execute.cu) can read the count the
  // compiled kernel wrote at a fixed offset, without re-deriving
  // SegmentCacheKey construction inline. Deliberately duplicates the lookup
  // already inlined at the top of the plain executeSegment() rather than
  // factoring that capture-sensitive code path to share it. Returns false
  // (leaves every output untouched) when the segment or its scratch buffer
  // is not currently cached.
  //
  // totalScratchValid/totalScratchByteOffset surface
  // CompiledKernel::compactionTotalScratch/compactionTotalByteOffset
  // (recorded once at compile time from kernelspec::compactionTotalScratch
  // of the dispatch's compaction contract) -- the execute path reads this
  // recorded value and must fail closed, never recompute it, when
  // totalScratchValid is false for a slot it knows is data-dependent.
  bool lookupCompiledSegmentGenericScratch(GraphSegment& seg, NativeSlot* slots,
                                           NDArray** externalInputs, int numExternalInputs,
                                           NDArray** outputSlots, int totalOutputSlots,
                                           int dataDependentSlot,
                                           void*& scratchDevice, size_t& scratchBytes,
                                           bool& totalScratchValid, size_t& totalScratchByteOffset);

 private:

  // Compiles one emitted stage (emitTritonStages' TritonIRModule) to a GPU
  // binary, loads it and describes its launch. [startSlot, endSlot] is the
  // slot range the stage's dispatch covers (diagnostics only). The module is
  // consumed: its MLIR module and context are released before returning.
  // `policy` (GraphCompilationPolicy, from the request): a module not already
  // resident comes from the kernel override, then the bundle
  // (runtimeArtifactDirectory), then the disk cache, then a TTIR compile only
  // when runtimeCompilationAllowed -- under bundle-only a miss is a compile
  // failure. With an artifactOutputDirectory the exact binary behind the
  // returned kernel is exported there whatever served it (a resident module
  // included); a failed export fails the compile.
  CompiledKernel compileToGpuBinary(TritonIRModule& irModule, NativeSlot* slots, int startSlot, int endSlot,
                                    const GraphCompilationPolicy& policy);

  // The Triton tier of the shared kernel artifact store (KernelArtifactStore, ADR-0191). The key is the
  // engine's identity of a compiled TTIR module; the store owns the files, the atomic writes and the ABI gates.
  // `deviceOrdinal` is the device the module loads on: its lowering-relevant facts are keyed
  // (TritonTargetTraits::loweringDeviceKey).
  std::string computeDiskCacheHash(const std::string& ttirText,
                                   int numWarps, int numStages, int deviceOrdinal) const;
  // One cached entry for `cacheHash`. `kernelName` (when non-empty) must equal the entry's; `defaultNumWarps`
  // stands in for an entry that records none. Callable without an MLIR context: the eviction reload uses it
  // long after IR build.
  bool loadBinaryFromDiskCache(const std::string& cacheHash, const std::string& kernelName, int defaultNumWarps,
                               TritonCompiledBinary& binary) const;
  // A hand-placed kernel override (ND4J_TRITON_KERNEL_OVERRIDE) for `cacheHash`: its .meta is optional and
  // no ABI gate applies.
  bool loadOverrideBinary(const std::string& cacheHash, const std::string& kernelName, int defaultNumWarps,
                          TritonCompiledBinary& binary) const;
  void writeBinaryToDiskCache(const std::string& cacheHash, const TritonIRModule& irModule,
                              const TritonCompiledBinary& binary) const;
  // A bundle entry (GraphCompilationPolicy::runtimeArtifactDirectory) for `cacheHash`, CACHED-gated like the
  // disk cache. A bundle is immutable: nothing here ever evicts from it.
  bool loadBinaryFromBundle(const std::string& bundleDir, const std::string& cacheHash,
                            const std::string& kernelName, int defaultNumWarps,
                            TritonCompiledBinary& binary) const;
  // Offline bundle generation (GraphCompilationPolicy::artifactOutputDirectory): publish `binary` under
  // `cacheHash` in `outputDir` with the disk cache's .meta, so a bundle-only run can serve it.
  bool exportBinaryToDirectory(const std::string& outputDir, const std::string& cacheHash,
                               const TritonIRModule& irModule, const TritonCompiledBinary& binary) const;
  // A host copy of a shared module's retained binary and launch metadata, read under loadedKernelsMtx_ (a
  // refill rewrites it in place). False when the module retains none. The caller owns binary.data.
  bool copySharedModuleBinary(SharedModule* m, TritonCompiledBinary& binary);

#ifdef SD_CUDA
  Status prepareAliasBindings(CompiledSegment& owner, CompiledKernel& kernel,
      std::vector<void*>& pointers, NDArray** externalInputs, int numExternalInputs,
      NDArray** outputSlots, int totalOutputSlots, void* stream, bool capturing);
  // Grows the owner's alias arena to at least `bytes` on the current device.
  // Returns KERNEL_FAILURE only when the device is out of memory; growth while
  // capturing is an invariant violation and throws.
  Status ensureAliasArena(CompiledSegment& owner, size_t bytes, void* stream, bool capturing);
  // Sizes the arena for every unsealed sub-kernel before any of them publishes
  // a binding, so growth never strands a row that was already published.
  Status reserveAliasArena(CompiledSegment& owner, NDArray** externalInputs,
      int numExternalInputs, NDArray** outputSlots, int totalOutputSlots, void* stream);
  void releaseAliasArena(CompiledSegment& owner);
  bool aliasBindingsMatch(const CompiledKernel& kernel, NDArray** externalInputs,
      int numExternalInputs, NDArray** outputSlots, int totalOutputSlots) const;
  // aliasBindingsMatch for the given current device, resolving an argument slot
  // to its (device pointer, bytes) through resolve(slotIndex, pointer, bytes).
  // Defined and instantiated in TritonGraphBackend_kernel.cu only.
  template <typename Resolve>
  bool aliasBindingsMatchWith(const CompiledKernel& kernel, int device, Resolve&& resolve) const;
  void publishArgumentPointers(CompiledSegment& owner, CompiledKernel& kernel,
      const std::vector<void*>& pointers, bool capturing);
  void recordKernelArgumentSubmission(CompiledKernel& kernel, void* stream);
  // Post-capture-check body shared by the single-kernel and segment-wide
  // submission paths. Caller must have established the stream is not capturing.
  void recordKernelArgumentSubmissionAfterCaptureCheck(CompiledKernel& kernel,
                                                       void* stream);
  void recordSegmentArgumentSubmissionAfterCaptureCheck(CompiledSegment& owner,
                                                        void* stream);
  void awaitSegmentSubmissionIfPending(CompiledSegment& owner, bool capturing);
  void releaseAliasBindings(CompiledKernel& kernel);
#endif

#if defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
  // Allocates `seg`'s launch workspace on Level Zero device `device`: one
  // device buffer per stage scratch entry, each indirect kernel's argument
  // table (device copy plus USM host block) and each kernel's global scratch
  // (globalScratchBytes per program of its grid). Empty on success; otherwise
  // why, with whatever was allocated left for releaseLevelZeroWorkspace.
  std::string allocateLevelZeroWorkspace(CompiledSegment& seg, int device);
  // Frees every allocation allocateLevelZeroWorkspace made for `seg`.
  // Idempotent. The compiled modules are not touched.
  void releaseLevelZeroWorkspace(CompiledSegment& seg);
#endif

  // Execute a single compiled sub-kernel.
  // When argTablePreCopied=true, skip per-kernel H2D memcpy (consolidated copy already done).
  Status executeSingleKernel(CompiledSegment& owner, CompiledKernel& compiled, NativeSlot* slots,
                             NDArray** externalInputs, int numExternalInputs,
                             NDArray** outputSlots, int totalOutputSlots,
                             void* stream, bool argTablePreCopied = false,
                             NDArray** slotArrayCache = nullptr);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
#endif  // LIBND4J_TRITON_GRAPH_BACKEND_H
