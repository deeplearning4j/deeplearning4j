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
// DSP (DynamicShapePlan) subsystem JNI bridge declarations.
//
// This header is parsed by JavaCPP to generate Java bindings (Nd4jCuda.java / Nd4jCpu.java).
// It is intentionally separate from NativeOps.h to avoid recompilation blast radius:
// NativeOps.h is included by most of the C++ codebase, so any change forces a full rebuild.
// This header is only included by the preset and the NativeOps_dsp.cu/.cpp implementation files.
//
// ALL new DSP/plan/graph/triton/NCCL JNI functions go here, NOT in NativeOps.h.
//

#ifndef NATIVEOPSDSP_H
#define NATIVEOPSDSP_H

#include <system/common.h>
#include <types/float16.h>
#include <graph/Context.h>

// Opaque type aliases used in JNI bridge declarations.
// These mirror the typedefs in NativeOps.h but are repeated here
// to avoid including NativeOps.h (widely included, causes rebuild blast).
// Duplicate typedefs to the same type are legal in C++11+.
#include <array/InteropDataBuffer.h>
typedef sd::graph::Context OpaqueContext;
typedef sd::NDArray* OpaqueNDArray;
typedef sd::NDArray** OpaqueNDArrayArr;
typedef sd::InteropDataBuffer OpaqueDataBuffer;
typedef sd::graph::RandomGenerator OpaqueRandomGenerator;

// ========================
// Native Graph Executor API
// ========================

/**
 * Compile a serialized DynamicShapePlan into a native C++ executor.
 * The serialized plan is a binary format produced by DynamicShapePlan.serialize() in Java.
 *
 * @param serializedPlan  Pointer to the serialized plan bytes
 * @param planSize  Size of the serialized plan in bytes
 * @return Opaque handle to the compiled plan, or nullptr on failure
 */
SD_LIB_EXPORT sd::Pointer compileDynamicShapePlan(sd::Pointer serializedPlan, sd::LongType planSize);

/**
 * Execute a compiled native plan.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param opContext  OpaqueContext with inputs set via setGraphContextInputArray(), outputs pre-allocated via setGraphContextOutputArray()
 * @param stream  CUDA stream pointer (nullptr for CPU)
 * @return 0 on success, non-zero on failure
 */
SD_LIB_EXPORT int executeDynamicShapePlan(
    sd::Pointer planHandle,
    OpaqueContext* opContext,
    sd::Pointer stream);

/**
 * Execute through NativeDynamicShapePlan::executeSteadyState, using the same
 * context input order, requested-output mapping and borrowed output ownership
 * as executeDynamicShapePlan. No dtype conversion is performed. The plan owns
 * lifecycle admission (early calls still execute its build phases).
 *
 * @param stream Backend-owned stream: CUDA storage pointer (cudaStream_t*),
 *               VulkanExecutionStream* for Vulkan (nullptr selects the plan's
 *               stream), or the CPU-derived backend's execution stream.
 * @return 0 on success, non-zero on native failure
 */
SD_LIB_EXPORT int executeSteadyStatePlan(
    sd::Pointer planHandle,
    OpaqueContext* opContext,
    sd::Pointer stream);

/**
 * Bind the current Java invocation's custom-op integer arguments to a compiled
 * native plan's checkout state, between invocations only. This is the single
 * generic producer for live-argument updates across all backends (CPU, CUDA,
 * Vulkan) — every backend's NativeOps_dsp implementation forwards directly to
 * NativeDynamicShapePlan::updateRuntimeIArgs with no backend-specific logic.
 *
 * The packet is an atomic, CSR-style batch: slotIndices holds `count` strictly
 * increasing native slot ordinals; offsets holds `count + 1` entries delimiting
 * each slot's run of values inside `values` (offsets[0] == 0, offsets[count]
 * == valueCount). ALL changed slots are validated — including that the source
 * class / immutable argument schema is unchanged — before any slot or Context
 * is mutated; a single invalid slot rejects the whole packet with no partial
 * commit. `invocation` supplies current external metadata only; it is never
 * retained past the call.
 *
 * @param planHandle   Handle from compileDynamicShapePlan()
 * @param invocation   The current invocation's OpaqueContext (fast-path inputs
 *                     used for shape metadata only)
 * @param count        Number of slots being updated
 * @param slotIndices  `count` sorted native slot ordinals
 * @param offsets      `count + 1` CSR offsets into `values`
 * @param valueCount   Total number of IArg values across all updated slots
 * @param values       `valueCount` live IArg values, concatenated per slot
 * @return 0 on success, non-zero with lastError set on failure
 */
SD_LIB_EXPORT int updatePlanRuntimeIArgs(sd::Pointer planHandle, OpaqueContext* invocation, int count,
                                         const int* slotIndices, const int* offsets, int valueCount,
                                         const sd::LongType* values);

/**
 * Free a compiled native plan.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 */
SD_LIB_EXPORT void freeDynamicShapePlan(sd::Pointer planHandle);

/**
 * Create a new per-SameDiff native plan cache. Opaque handle owned by caller;
 * free via freeNativePlanCache().
 */
SD_LIB_EXPORT sd::Pointer createNativePlanCache();

/**
 * Destroy a cache created by createNativePlanCache(), with every plan no borrower leases.
 * While a borrower (an executor or execution binding) still holds a lease the cache is kept:
 * its unleased plans are deleted and the leased ones once their last lease is released.
 *
 * @return 1 when the cache was destroyed (or the handle was null), 0 when a lease kept it,
 *         -1 when the teardown failed: the cache is kept and the error context says why
 */
SD_LIB_EXPORT int freeNativePlanCache(sd::Pointer cacheHandle);

/**
 * Destroy a cache whose owning graph was collected without freeing it. Every borrower of a
 * cache references the graph that owns it, so none outlives the graph: the leases they never
 * released are dropped and every plan is torn down through the normal release + destructor
 * path before the cache is deleted. During JVM shutdown the teardown is skipped and the
 * process reclaims the cache. Must not be called while a borrower may still use the cache.
 *
 * @return 1 when the cache is gone (destroyed, left to process exit, or the handle was null);
 *         0 when a plan or lease survived the teardown, in which case the cache is kept and
 *         the error context says why
 */
SD_LIB_EXPORT int freeAbandonedNativePlanCache(sd::Pointer cacheHandle);

/**
 * Clear all entries from a cache (does NOT delete the cache itself).
 */
SD_LIB_EXPORT void clearNativePlanCacheHandle(sd::Pointer cacheHandle);

/**
 * Configure the process-wide native plan cache byte budget (0 = auto).
 */
SD_LIB_EXPORT void setNativePlanCacheMaxBytes(sd::LongType maxBytes);

/**
 * Query the configured process-wide native plan cache byte budget (0 = auto).
 */
SD_LIB_EXPORT sd::LongType getNativePlanCacheMaxBytes();

/**
 * Passivate unpinned plans, trim pooled buffers, and evict LRU unpinned plans
 * in cacheHandle until estimated total owned bytes &lt;= targetMaxBytes (0 = evict all unpinned).
 * Returns estimated bytes reclaimed.
 */
SD_LIB_EXPORT sd::LongType trimNativePlanCacheHandle(sd::Pointer cacheHandle, sd::LongType targetMaxBytes);

/**
 * Query total estimated native bytes held by all plans in cacheHandle.
 */
SD_LIB_EXPORT sd::LongType getNativePlanCacheEstimatedBytes(sd::Pointer cacheHandle);

/**
 * Process-lifetime count of failed persistent (capture-safe) device allocations on
 * deviceId (CudaMemoryPool::allocateDirect). `deviceId &lt; 0` sums all devices.
 * Always 0 on backends without a device pool.
 */
SD_LIB_EXPORT sd::LongType getDirectAllocationFailureCount(int deviceId);

/**
 * Process-lifetime count of per-plan cuBLAS capture-workspace allocations that failed
 * on deviceId. The allocation failure is fatal (ensureCublasWorkspace throws): running
 * without an explicit workspace lets cuBLAS fall back to its own allocations, which
 * picks algorithms that return zeros for FP16 and would record cuBLAS's own allocations
 * into a CUDA graph during capture. The count is recorded before the throw so callers
 * and tests can still observe how many allocation attempts failed. `deviceId &lt; 0` sums
 * all devices.
 */
SD_LIB_EXPORT sd::LongType getCublasWorkspaceAllocationFailureCount(int deviceId);

/**
 * Process-lifetime count of DSP faults of `kind` (0 = plan teardown, 1 = seal window, 2 = capture claim; see memory/DspFaultCounters.h). A fault is an
 * invariant violation the DSP failed closed on. Always on: independent of DSP diagnostics and of any later successful execute. A negative kind sums all.
 * Backends without a producer return 0.
 */
SD_LIB_EXPORT sd::LongType getDspFaultCount(int kind);

/**
 * Reason literal of the most recent fault of `kind` (never null; empty when none or the kind is out of range). Static storage: valid for the process lifetime.
 */
SD_LIB_EXPORT const char* getDspLastFaultReason(int kind);

/**
 * Get-or-build a NativeDynamicShapePlan keyed by (outputSet, placeholder shape-info, mode).
 *
 * @param cacheHandle           cache from createNativePlanCache (non-null)
 * @param planBytes             serialized Java DynamicShapePlan (for cold-miss build)
 * @param planBytesLen          byte count of planBytes
 * @param outputNames           packed C-string array of output variable names, UTF-8, NUL-separated
 * @param numOutputs            number of output names
 * @param phShapeInfoPtrs       array of shape-info pointers (from ConstantShapeHelper); identity = key equality
 * @param numPlaceholders       length of phShapeInfoPtrs
 * @param graphExecutionMode    GraphExecutionMode ordinal — each mode gets its own plan
 * @param newBorrower           nonzero when this dispatch acquires a new borrower
 *                              lease for the returned shape-keyed plan. Java passes
 *                              this for the first executor dispatch and first use of
 *                              a shape; same-executor same-shape redispatches pass 0
 *                              so lease counts do not grow per token. A nonzero cache
 *                              hit also invalidates external-fed views minted by a
 *                              previous borrower.
 * @return                      NativeDynamicShapePlan* as opaque sd::Pointer; owned by cache
 */
SD_LIB_EXPORT sd::Pointer dispatchNativePlan(sd::Pointer cacheHandle,
                                             sd::Pointer planBytes,
                                             sd::LongType planBytesLen,
                                             sd::Pointer outputNames,
                                             sd::LongType numOutputs,
                                             sd::Pointer phShapeInfoPtrs,
                                             sd::LongType numPlaceholders,
                                             int graphExecutionMode,
                                             int newBorrower);

/**
 * Acquire one independent cache lease without redispatch or plan-resource mutation.
 * Returns 1 on acquisition, 0 for null handles, nonmember plans, shutdown,
 * clear-pending caches, or lease-count overflow. Does not dereference planHandle.
 * A successful retain must be paired with one unpinNativePlan call.
 * The caller must keep cacheHandle alive; this protects cache residency only,
 * not executor resource retirement, execution, or external-buffer lifetimes.
 */
SD_LIB_EXPORT int retainNativePlan(sd::Pointer cacheHandle, sd::Pointer planHandle);

/**
 * Unpin a plan handle, making it eligible for LRU eviction.
 * Must be called once for every borrower lease acquired from dispatchNativePlan
 * or retainNativePlan,
 * when Java swaps away from a plan or closes the executor. The cache keeps the
 * plan eviction-protected until the final lease is released.
 *
 * @param cacheHandle  cache from createNativePlanCache (non-null)
 * @param planHandle   plan handle from dispatchNativePlan (safe to pass null — no-op)
 */
SD_LIB_EXPORT void unpinNativePlan(sd::Pointer cacheHandle, sd::Pointer planHandle);

/**
 * Clear shape caches in a compiled plan.
 * Must be called when a session resets to avoid stale GPU memory references.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 */
SD_LIB_EXPORT void clearDynamicShapePlanCaches(sd::Pointer planHandle);

/**
 * Force-clear ALL shape caches unconditionally (including static slots).
 * Use for session reset or model reload scenarios.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 */
SD_LIB_EXPORT void clearAllDynamicShapePlanCachesForce(sd::Pointer planHandle);

/**
 * Release all GPU memory held by intermediate computation results while keeping
 * the plan structure alive. Frees CUDA graph replay handles and associated
 * replay resources,
 * cuBLAS workspace, and non-weight output slot NDArrays. The plan enters a
 * "cold" state and will re-warm on the next execute() call.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return the number of intermediate NDArrays freed
 */
SD_LIB_EXPORT int releaseGpuIntermediates(sd::Pointer planHandle);

/** Release producer outputs too. Caller must have completed independent output
 * copies and must retain no borrowed native output pointers. */
SD_LIB_EXPORT int releaseGpuIntermediatesAfterOutputCopy(sd::Pointer planHandle);

// --- Replay diagnostics (Phase 2) ------------------------------------------

/**
 * Get the replay schedule signature hash for a segment.
 * Returns the FNV-1a hash encoding of the ordered replay unit list
 * (unit kinds, slot ranges, op types). Zero if the segment has no replay.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param segIdx     Segment index (0-based)
 * @return FNV-1a hash of replay schedule, or 0 if no replay
 */
SD_LIB_EXPORT unsigned long long getPlanReplaySignatureHash(sd::Pointer planHandle, int segIdx);

/**
 * Get the number of replay units for a segment after consolidation.
 * Returns the count of ordered replay units (Triton islands + prep units).
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param segIdx     Segment index (0-based)
 * @return Number of replay units, or 0 if no replay
 */
SD_LIB_EXPORT int getPlanReplayUnitCount(sd::Pointer planHandle, int segIdx);

/**
 * Get the current plan execution phase (0=SLOT_BY_SLOT, 1=SHAPES_FROZEN,
 * 2=REPLAYING).
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Current plan phase (0-2), or -1 on error
 */
SD_LIB_EXPORT int getPlanPhase(sd::Pointer planHandle);

/**
 * Get one immutable point-in-time snapshot of the native plan lifecycle.
 * The result is a thread-local key/value payload consumed by the Java
 * DspLifecycleSnapshot value type. Returns "valid=false" for an invalid handle.
 */
SD_LIB_EXPORT const char* getPlanLifecycleSnapshot(sd::Pointer planHandle);

/**
 * Get the execution count for a segment (number of times executed).
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param segIdx     Segment index (0-based)
 * @return Execution count, or -1 on error
 */
SD_LIB_EXPORT int getSegmentExecutionCount(sd::Pointer planHandle, int segIdx);

/**
 * Get the number of segments in the plan.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Number of segments, or -1 on error
 */
SD_LIB_EXPORT int getPlanSegmentCount(sd::Pointer planHandle);

/**
 * Query whether the plan's compilation has been sealed (first phaseCompile()
 * has completed). Returns 1 if sealed, 0 if not, -1 on error.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 */
SD_LIB_EXPORT int isPlanCompilationSealed(sd::Pointer planHandle);

/**
 * Bind every slot context of the plan to the framework random generator (the caller's
 * Nd4j.getRandom() state), so random slots draw from and advance the same stream as eager
 * execution. On CUDA the generator's state then lives on the device while captured graphs use
 * it: replays advance it in-graph and host reseeds reach the next replay through an ordered
 * device write. Call before every execution; rebinding the same generator is O(1).
 * A null generator is ignored. The Vulkan backend keeps its per-slot generators (no-op).
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param rng         Generator from createRandomGenerator()
 */
SD_LIB_EXPORT void setPlanRandomGenerator(sd::Pointer planHandle, OpaqueRandomGenerator* rng);

/**
 * Returns the count of compileSegment() calls that happened AFTER compilation
 * was sealed. Any value &gt; 0 is a correctness red flag — it means the plan
 * re-compiled a segment mid-execution which breaks the freeze/capture contract.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Mid-execution compile count, or -1 on error
 */
SD_LIB_EXPORT long long getPlanMidExecutionCompileCount(sd::Pointer planHandle);

/**
 * Resets the mid-execution compile counter to zero. Used by tests that want
 * to bracket a section and assert zero recompiles happened inside it.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 */
SD_LIB_EXPORT void resetPlanMidExecutionCompileCount(sd::Pointer planHandle);

// -----------------------------------------------------------------------------
// FrozenPlan Hierarchy API (Step 6) — New unified execution interface
// -----------------------------------------------------------------------------

/**
 * Execute a FrozenPlan. Unified entry point that auto-manages build → seal → replay.
 * Delegates to executeDynamicShapePlan internally (Step 1 compatibility).
 *
 * @param planHandle  Handle from dispatchNativePlan()
 * @param opContext   OpaqueContext with inputs/outputs set
 * @param stream      CUDA stream pointer (nullptr for CPU)
 * @return 0 on success, non-zero on failure
 */
SD_LIB_EXPORT int executeFrozenPlan(
    sd::Pointer planHandle,
    OpaqueContext* opContext,
    sd::Pointer stream);

/**
 * Check whether a FrozenPlan is sealed (all segments completed build phase).
 *
 * @param planHandle  Handle from dispatchNativePlan()
 * @return 1 if sealed, 0 if still building, -1 if invalid
 */
SD_LIB_EXPORT int isFrozenPlanSealed(sd::Pointer planHandle);

/**
 * Get the build pass count for a FrozenPlan.
 * 0 = needs warmup, 1 = needs compile/capture, 2+ = sealed (replay only).
 *
 * @param planHandle  Handle from dispatchNativePlan()
 * @return build pass count, -1 if invalid
 */
SD_LIB_EXPORT int getFrozenPlanBuildPassCount(sd::Pointer planHandle);

/**
 * Get the segment executor phase for a specific segment.
 * Returns: 0=BUILDING, 1=SEALED, 2=FAILED, -1=invalid.
 *
 * @param planHandle  Handle from dispatchNativePlan()
 * @param segIdx      Segment index (0-based)
 * @return Phase code
 */
SD_LIB_EXPORT int getSegmentExecutorPhase(sd::Pointer planHandle, int segIdx);

// -----------------------------------------------------------------------------

/**
 * Load a model from an SDZ (ZIP) or SDNB file entirely in C++.
 *
 * @param filePath  Path to the .sdz or .sdnb file
 * @return Opaque handle to the loaded model, or nullptr on failure
 */
SD_LIB_EXPORT sd::Pointer loadModelFromFile(const char* filePath);

/**
 * Load a model with an optional hard requirement that large inference tensors
 * remain backed by read-only file mappings.
 */
SD_LIB_EXPORT sd::Pointer loadModelFromFileWithOptions(
    const char* filePath, bool requireFileBacked);

/**
 * Look up a constant or variable owned by a loaded model.
 *
 * @param modelHandle  Handle from loadModelFromFile()
 * @param variableName Exact FlatGraph variable name
 * @return Borrowed NDArray pointer, or nullptr when the model does not own it.
 *         The pointer is valid only while modelHandle remains loaded.
 */
SD_LIB_EXPORT OpaqueNDArray getLoadedModelVariable(
    sd::Pointer modelHandle, const char* variableName);

/**
 * Read the declared FlatGraph shape for any loaded model variable, including
 * placeholders that do not own an NDArray. Pass dimensions=nullptr to query
 * the rank before allocating the output buffer.
 *
 * @return Declared rank, or -1 when the variable/shape is unavailable or the
 *         supplied dimensions buffer is too small.
 */
SD_LIB_EXPORT int getLoadedModelVariableShape(
    sd::Pointer modelHandle, const char* variableName,
    sd::LongType* dimensions, int maxRank);

/**
 * Compile a loaded model into a native execution plan.
 *
 * @param modelHandle  Handle from loadModelFromFile()
 * @param requestedOutputNames  Array of output variable name strings
 * @param numOutputs  Number of requested outputs
 * @return Opaque plan handle, or nullptr on failure
 */
SD_LIB_EXPORT sd::Pointer compileModelPlan(
    sd::Pointer modelHandle,
    sd::Pointer requestedOutputNames, int numOutputs);

/**
 * Compile a model after installing backend and cache identity options. These
 * options are applied before segment discovery or backend compilation.
 */
SD_LIB_EXPORT sd::Pointer compileModelPlanWithRuntimeOptions(
    sd::Pointer modelHandle,
    sd::Pointer requestedOutputNames, int numOutputs,
    int graphExecutionMode, bool runtimeCompilationAllowed,
    const char* runtimeArtifactDirectory,
    const char* deviceCompilationCacheDirectory,
    const char* deviceCompilationCacheModelKey);

/**
 * Free a loaded model.
 *
 * @param modelHandle  Handle from loadModelFromFile()
 */
SD_LIB_EXPORT void freeLoadedModel(sd::Pointer modelHandle);

/**
 * Get the number of external inputs required by a compiled plan.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Number of external inputs
 */
SD_LIB_EXPORT int getPlanNumExternalInputs(sd::Pointer planHandle);

/**
 * Get the name of an external input by plan index. External inputs cover
 * constants, variables, and placeholders; callers bind values positionally,
 * so this is the discovery mechanism for the required input order.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param index       External input index in [0, getPlanNumExternalInputs())
 * @return Input name (valid for the plan's lifetime), or nullptr if invalid
 */
SD_LIB_EXPORT const char* getPlanExternalInputName(sd::Pointer planHandle, int index);

/**
 * Get the plan's current GraphExecutionMode (the mode in force after
 * clamping/resolution — mirror of setPlanGraphExecutionMode).
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return GraphExecutionMode as int (GEM_AUTO=0 .. GEM_ONEDNN=20), -1 if invalid
 */
SD_LIB_EXPORT int getPlanGraphExecutionMode(sd::Pointer planHandle);

/**
 * Get the number of requested outputs in a compiled plan.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Number of requested outputs
 */
SD_LIB_EXPORT int getPlanNumRequestedOutputs(sd::Pointer planHandle);

/**
 * Get the number of slots (ops) in a compiled plan.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Number of slots
 */
SD_LIB_EXPORT int getPlanNumSlots(sd::Pointer planHandle);

/**
 * Enable or disable CUDA Graphs for a compiled plan.
 * When enabled, capturable segments are captured as CUDA graphs on the
 * second execution and replayed on subsequent calls with matching shapes.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param enabled  true to enable, false to disable
 */
SD_LIB_EXPORT void setPlanCudaGraphsEnabled(sd::Pointer planHandle, bool enabled);

/**
 * Set the minimum segment size for CUDA graph capture.
 * Segments smaller than this are always executed slot-by-slot.
 * Default: 10. Set to 1 for testing.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param minSize  Minimum number of slots for capture (clamped to &gt;=1)
 */
SD_LIB_EXPORT void setPlanMinCaptureSegmentSize(sd::Pointer planHandle, int minSize);

/**
 * Set maximum segment size for CUDA graph capture. Large capturable segments
 * are split into sub-segments of at most this size to prevent OOM during capture.
 * Default: 300.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param maxSize     Maximum slots per capture segment (0 for unlimited)
 */
SD_LIB_EXPORT void setPlanMaxCaptureSegmentSize(sd::Pointer planHandle, int maxSize);

/**
 * Enable/disable "shapes frozen" mode for a compiled plan.
 * When frozen, shape inference and cache clearing are skipped between executions.
 * Use during static KV decode where external input shapes are guaranteed constant.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param frozen      true to enable, false to disable
 */
SD_LIB_EXPORT void setPlanShapesFrozen(sd::Pointer planHandle, bool frozen);

/**
 * Enable/disable shape-only dry-run mode for a compiled plan.
 * When enabled, executeSlot() runs all dispatch infrastructure (shape caching,
 * frozen detection, output allocation, segment dispatch) but SKIPS op-&gt;execute().
 * Use to measure pure dispatch/infrastructure overhead separately from compute.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param enabled     true to enable shape-only mode, false to disable
 */
SD_LIB_EXPORT void setPlanShapeOnlyMode(sd::Pointer planHandle, bool enabled);

/**
 * Enable/disable execution timing breakdown logging for a compiled plan.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param enabled     true to enable timing, false to disable
 */
SD_LIB_EXPORT void setPlanExecutionTimingEnabled(sd::Pointer planHandle, bool enabled);

/**
 * Set the JIT compilation mode for DSP segment execution.
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param mode  0 = GRAPH_ONLY (default), 1 = JIT_ONLY, 2 = GRAPH_PLUS_JIT
 */
SD_LIB_EXPORT void setPlanJitMode(sd::Pointer planHandle, int mode);

/**
 * Allow or forbid backend code generation while executing this plan.
 * When disabled, backend artifact misses are hard failures.
 */
SD_LIB_EXPORT void setPlanRuntimeCompilationAllowed(sd::Pointer planHandle,
                                                    bool allowed);

/**
 * Set the bundle-owned directory containing precompiled backend artifacts.
 * The path is copied by the plan.
 */
SD_LIB_EXPORT void setPlanRuntimeArtifactDirectory(sd::Pointer planHandle,
                                                   const char* directory);

/**
 * Offline bundle generation: publish every backend artifact the plan builds or
 * loads into `directory`, in the layout setPlanRuntimeArtifactDirectory reads
 * back. Null or empty exports nothing. The path is copied by the plan. Set it
 * before the plan's first execute, like the other policy setters.
 */
SD_LIB_EXPORT void setPlanArtifactOutputDirectory(sd::Pointer planHandle,
                                                  const char* directory);

/**
 * Set the graph execution mode for DSP execution.
 * Controls which backend is used for segment execution.
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param mode  0=AUTO, 1=SLOT_BY_SLOT, 2=CUDA_GRAPHS, 3=NVRTC_JIT, 4=PTX_JIT, 5=TRITON,
 *              6=MLX, 7=ARM_HYBRID, 8=NNAPI, 9=HIP_GRAPHS (reserved, fails closed),
 *              10=LEVEL_ZERO, 11=VULKAN,
 *              12=METAL, 13=TPU, 14=HEXAGON, 15=OPENVINO, 16=TVM (deprecated),
 *              17=EMULATED_REPLAY, 18=SHAPE_INFERENCE_ONLY, 19=PORTABLE_REPLAY, 20=ONEDNN
 */
SD_LIB_EXPORT void setPlanGraphExecutionMode(sd::Pointer planHandle, int mode);

/**
 * Enable/disable trace logging for DSP execution decisions.
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param enabled     true to enable trace, false to disable
 */
SD_LIB_EXPORT void setPlanTraceEnabled(sd::Pointer planHandle, bool enabled);

/**
 * Mark the plan's slot devices as pinned by the caller. A pinned placement is
 * never moved by the capacity check: one its devices cannot hold fails as out
 * of memory before anything is allocated.
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param pinned      true when the caller placed the slots explicitly
 */
SD_LIB_EXPORT void setPlanExplicitPlacement(sd::Pointer planHandle, bool pinned);

/**
 * Set maximum sizes for specific output slots (KV cache pre-allocation).
 * When set, these slots will be pre-allocated at the specified maximum size,
 * keeping buffer addresses stable across all subsequent steps.
 * This enables CUDA graph capture for models with growing KV caches.
 *
 * @param planHandle       Handle from compileDynamicShapePlan()
 * @param numSlots         Number of slot entries
 * @param slotIndices      Array of output slot indices to pre-allocate
 * @param maxSizes         Array of maximum sizes (in number of elements, not bytes)
 */
SD_LIB_EXPORT void setPlanOutputSlotMaxSizes(sd::Pointer planHandle, sd::LongType numSlots,
                                               const int* slotIndices, const sd::LongType* maxSizes);

/**
 * Configure plan-managed KV scatter for CUDA-graph-compatible decode loops.
 *
 * After this call the plan executes a batched KV scatter after each execute(),
 * updating static KV buffers at the current position and incrementing the
 * position scalar. This eliminates the Java-side scatterNewEntries() round-trip.
 *
 * @param planHandle          The native plan handle
 * @param presentSlotIndices  Array of output slot indices for present KV tensors
 * @param staticKvBufferPtrs  Array of sd::Pointer (NDArray*) for static KV buffers
 * @param numPairs            Number of (present, static) pairs
 * @param dtypeInt            DataType code of the KV tensors
 * @param heads               Number of attention heads
 * @param srcSeqLen           Present sequence length (typically 1 for decode)
 * @param dstSeqLen           Static buffer sequence length (= maxKvLen)
 * @param dim                 Head dimension
 * @param kvPositionPtr       Pointer to device-accessible int64 position scalar
 */
SD_LIB_EXPORT void configurePlanKvScatter(sd::Pointer planHandle,
                                           const int* presentSlotIndices,
                                           const sd::Pointer* staticKvBufferPtrs,
                                           sd::LongType numPairs,
                                           int dtypeInt,
                                           sd::LongType heads,
                                           sd::LongType srcSeqLen,
                                           sd::LongType dstSeqLen,
                                           sd::LongType dim,
                                           sd::LongType* kvPositionPtr);

/**
 * Reset the KV cache position managed by the plan (e.g., after prefill).
 */
SD_LIB_EXPORT void resetPlanKvCachePosition(sd::Pointer planHandle, sd::LongType position);

/**
 * Get the current KV cache position managed by the plan.
 * Returns -1 if KV scatter is not configured.
 */
SD_LIB_EXPORT sd::LongType getPlanKvCachePosition(sd::Pointer planHandle);

/**
 * Get the number of graph segments in a compiled plan.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Number of segments, or -1 if handle is null
 */
SD_LIB_EXPORT int getPlanNumSegments(sd::Pointer planHandle);

/**
 * Get the number of segments that have been captured as CUDA graphs.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Number of captured graph segments
 */
SD_LIB_EXPORT int getPlanNumCapturedGraphSegments(sd::Pointer planHandle);

/**
 * Get the total number of CUDA graph replays across all segments.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Total graph replay count
 */
SD_LIB_EXPORT int getPlanTotalGraphReplays(sd::Pointer planHandle);

/**
 * Validate that the captured CUDA graph covers all ops in the plan.
 * Returns true if every op contributed at least one CUDA graph node.
 * Must be called after execution with debug/verbose mode active.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return true if all ops are captured, false if any are host-only
 */
SD_LIB_EXPORT bool validatePlanCapturedGraph(sd::Pointer planHandle);

/**
 * Get the count of host-only ops from the last capture audit.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Number of ops that contributed 0 CUDA graph nodes
 */
SD_LIB_EXPORT int getPlanNumHostOnlyOps(sd::Pointer planHandle);

/**
 * Get pipe-delimited names of host-only ops from the last capture audit.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Pipe-delimited string of op names (thread-local static storage)
 */
SD_LIB_EXPORT const char* getPlanHostOnlyOpNames(sd::Pointer planHandle);

/**
 * Print the full CUDA graph contents and capture audit to stderr.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 */
SD_LIB_EXPORT void printPlanCapturedGraphDebug(sd::Pointer planHandle);

/**
 * Get detailed capture statistics as a formatted string.
 * Returns: "captured=N|oomRetrying=N|permFailed=N|nonCapt=N|tooSmall=N|addrUnstable=N"
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Thread-local static buffer with stats string
 */
SD_LIB_EXPORT const char* getPlanCaptureStats(sd::Pointer planHandle);

// =============================================================================
// Per-Segment Replay State
// =============================================================================

/**
 * Get replay state for a specific segment.
 * @return ReplayState as int: 0=EMPTY, 1=CAPTURING, 2=CAPTURED, 3=READY, 4=ERROR, -1=no handle
 */
SD_LIB_EXPORT int getPlanSegmentReplayState(sd::Pointer planHandle, int segmentIdx);

/**
 * Get replay count for a specific segment (number of graph replays).
 */
SD_LIB_EXPORT int getPlanSegmentReplayCount(sd::Pointer planHandle, int segmentIdx);

/**
 * Get backend name for a specific segment ("CUDA", "CPU", or "").
 */
SD_LIB_EXPORT const char* getPlanSegmentBackendName(sd::Pointer planHandle, int segmentIdx);

/**
 * Get statistics JSON for a specific segment.
 * Returns: {"numOperations":N,"replayCount":N,"backendName":"..."}
 */
SD_LIB_EXPORT const char* getPlanSegmentStatisticsJson(sd::Pointer planHandle, int segmentIdx);

/**
 * Get total execution count for a specific segment.
 */
SD_LIB_EXPORT int getPlanSegmentExecutionCount(sd::Pointer planHandle, int segmentIdx);

/**
 * Check if segment is eligible for capture.
 */
SD_LIB_EXPORT bool isPlanSegmentCapturable(sd::Pointer planHandle, int segmentIdx);

/**
 * Check if capture permanently failed for a segment.
 */
SD_LIB_EXPORT bool isPlanSegmentCaptureFailed(sd::Pointer planHandle, int segmentIdx);

/**
 * Get execution phase for a specific segment.
 * Returns ExecutionPhase as int: 0=WARMUP, 1=COMPILING, 2=COMPILED, 3=REPLAYING, 4=SLOT_BY_SLOT, -1=invalid
 */
SD_LIB_EXPORT int getPlanSegmentExecutionPhase(sd::Pointer planHandle, int segmentIdx);

// =============================================================================
// Plan-Level Phase Tracking
// =============================================================================

/**
 * Check if all buffer pointers are stable (same addresses across executions).
 * Returns 1 if stable, 0 if not, -1 if invalid handle.
 */
SD_LIB_EXPORT int getPlanPointersStable(sd::Pointer planHandle);

/**
 * Get the number of executions since shapes were frozen.
 * Returns -1 if shapes are not frozen.
 */
SD_LIB_EXPORT int getPlanFrozenExecutionCount(sd::Pointer planHandle);

/**
 * Get the slot state for a specific slot.
 * Returns SlotState as int: 0=WARMUP, 1=SHAPE_CACHED,
 *   2=FROZEN, 3=FROZEN_CONSTANT. Returns -1 if invalid.
 */
SD_LIB_EXPORT int getPlanSlotState(sd::Pointer planHandle, int slotIdx);

// =============================================================================
// Per-Slot Op Detail (for DSP Debug Framework)
// =============================================================================

/**
 * Get the op name for a specific slot. Returns "" if invalid.
 * Caller must NOT free the returned string (static lifetime).
 */
SD_LIB_EXPORT const char* getPlanSlotOpName(sd::Pointer planHandle, int slotIdx);

/**
 * Get per-slot flags as a bitmask:
 *   bit 0: isViewCapableOp
 *   bit 1: isDataDependent
 *   bit 2: outputShapeDependsOnInputValues
 *   bit 3: isIdentityOp
 *   bit 4: inPlaceFused
 *   bit 5: isFusedChainHead
 *   bit 6: isFusedChainTail
 *   bit 7: needsZeroedOutput
 *   bit 8: needsIntLongSync
 *   bit 9: shapeStatic
 *   bit 10: frozenConstantSlot (state &gt;= FROZEN_CONSTANT)
 * Returns -1 if invalid.
 */
SD_LIB_EXPORT int getPlanSlotFlags(sd::Pointer planHandle, int slotIdx);

/**
 * CUDA device the slot is placed on. -1 = the executing thread's device, -2 = invalid slot.
 */
SD_LIB_EXPORT int getPlanSlotTargetDevice(sd::Pointer planHandle, int slotIdx);

/**
 * CUDA device the segment binds before it runs (its first slot's placement).
 * -1 = the executing thread's device, -2 = invalid segment.
 */
SD_LIB_EXPORT int getPlanSegmentTargetDevice(sd::Pointer planHandle, int segmentIdx);

/**
 * Get input/output counts for a slot. Returns via out params.
 * Returns 0 on success, -1 if invalid.
 */
SD_LIB_EXPORT int getPlanSlotIOCounts(sd::Pointer planHandle, int slotIdx,
                                       int* numInputsOut, int* numOutputsOut);

// =============================================================================
// External Input Variable Management
// =============================================================================

/**
 * Mark an external input as variable (participates in D2D staging).
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param extIdx      External input index
 */
SD_LIB_EXPORT void markPlanExternalInputVariable(sd::Pointer planHandle, int extIdx);

/**
 * Get number of cached variable ext input indices (fast-path list).
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Number of cached indices, or -1 if invalid handle
 */
SD_LIB_EXPORT int getPlanNumCachedVariableExtIndices(sd::Pointer planHandle);

/**
 * Get the i-th cached variable ext input index.
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param i           Index into the cached list
 * @return The ext input index, or -1 if out of range or invalid handle
 */
SD_LIB_EXPORT int getPlanCachedVariableExtIndex(sd::Pointer planHandle, int i);

/**
 * Mark an external input as a placeholder (implies variable + triggers H2D sync).
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param extIdx      External input index
 */
SD_LIB_EXPORT void markPlanExternalInputPlaceholder(sd::Pointer planHandle, int extIdx);

/**
 * Check if ext[extIdx] is classified as variable (participates in staging D2D).
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param extIdx      External input index
 * @return true if variable, false otherwise
 */
SD_LIB_EXPORT bool getPlanIsExternalInputVariable(sd::Pointer planHandle, int extIdx);

/**
 * Check if ext[extIdx] is classified as placeholder (forces H2D sync).
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param extIdx      External input index
 * @return true if placeholder, false otherwise
 */
SD_LIB_EXPORT bool getPlanIsExternalInputPlaceholder(sd::Pointer planHandle, int extIdx);

/**
 * Get the count of external inputs currently classified as variable.
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Count, or 0 if invalid handle
 */
SD_LIB_EXPORT int getPlanNumVariableExternalInputs(sd::Pointer planHandle);

/**
 * Get the plan's total execution count.
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return Execution count, or -1 if invalid handle
 */
SD_LIB_EXPORT int getPlanExecuteCount(sd::Pointer planHandle);

// =============================================================================
// Per-Segment Pointer Tracking
// =============================================================================

/**
 * Get tracked external input pointer addresses for a segment as JSON.
 * Returns: [{"inputIdx":0,"capturedAddr":"0x...","currentAddr":"0x...","match":true}, ...]
 */
SD_LIB_EXPORT const char* getPlanSegmentTrackedPointers(sd::Pointer planHandle, int segmentIdx);

/**
 * Get number of capture buffers for a segment.
 */
SD_LIB_EXPORT int getPlanSegmentNumCaptureBuffers(sd::Pointer planHandle, int segmentIdx);

/**
 * Get capture buffer descriptors as JSON for a segment.
 */
SD_LIB_EXPORT const char* getPlanSegmentCaptureBuffersJson(sd::Pointer planHandle, int segmentIdx);

/**
 * Get number of pinned host pointers held by segment's replay handle.
 */
SD_LIB_EXPORT int getPlanSegmentNumHostPointers(sd::Pointer planHandle, int segmentIdx);

// =============================================================================
// Replay Cache Management
// =============================================================================

/**
 * Check if replay cache is enabled.
 */
SD_LIB_EXPORT bool isReplayCacheEnabled();

/**
 * Get number of replay cache hits.
 */
SD_LIB_EXPORT int getReplayCacheHits();

/**
 * Get number of replay cache misses.
 */
SD_LIB_EXPORT int getReplayCacheMisses();

/**
 * Clear all replay cache entries.
 */
SD_LIB_EXPORT void clearReplayCache();

/**
 * Get replay cache directory path.
 */
SD_LIB_EXPORT const char* getReplayCacheDir();

/**
 * Get per-device replay cache statistics as JSON.
 */
SD_LIB_EXPORT const char* getReplayCacheDeviceStatsJson();

/**
 * Get replay cache entry count for a specific device.
 */
SD_LIB_EXPORT int getReplayCacheDeviceEntryCount(int deviceType, int deviceIndex);

/**
 * Clear replay cache for a specific device.
 */
SD_LIB_EXPORT void clearReplayCacheForDevice(int deviceType, int deviceIndex);

/**
 * Migrate replay cache between compatible devices.
 */
SD_LIB_EXPORT bool migrateReplayCache(int fromType, int fromIdx, int toType, int toIdx);

/**
 * Prune stale device cache entries.
 */
SD_LIB_EXPORT int pruneStaleReplayCacheDevices();

/**
 * Load replay cache for a specific device into a plan.
 */
SD_LIB_EXPORT int loadReplayCacheForDevice(sd::Pointer planHandle, int deviceType, int deviceIndex);

/**
 * Get all cached device keys as JSON.
 */
SD_LIB_EXPORT const char* getReplayCachedDevicesJson();

// =============================================================================
// Backend Plan Management
// =============================================================================

/**
 * Get available backends as JSON array.
 */
SD_LIB_EXPORT const char* getPlanAvailableBackends(sd::Pointer planHandle);

/**
 * Get which backend compiled a specific segment.
 */
SD_LIB_EXPORT const char* getPlanSegmentCompiledBackend(sd::Pointer planHandle, int segIdx);

/**
 * Get compilation audit JSON for a segment.
 */
SD_LIB_EXPORT const char* getPlanSegmentCompilationAudit(sd::Pointer planHandle, int segIdx);

/**
 * Invalidate compiled cache for a specific segment.
 */
SD_LIB_EXPORT void invalidatePlanSegmentCache(sd::Pointer planHandle, int segIdx);

/**
 * Invalidate all caches for a specific backend type.
 */
SD_LIB_EXPORT void invalidatePlanBackendCaches(sd::Pointer planHandle, const char* backendName);

/**
 * Get aggregated cache stats JSON for all backends.
 */
SD_LIB_EXPORT const char* getPlanBackendCacheStats(sd::Pointer planHandle);

/**
 * Override backend selection for a segment.
 */
SD_LIB_EXPORT void setPlanSegmentBackendOverride(sd::Pointer planHandle, int segIdx, const char* backendName);

/**
 * Set backend priority order (comma-separated names).
 */
SD_LIB_EXPORT void setPlanBackendPriority(sd::Pointer planHandle, const char* priorityList);

/**
 * Export the CUDA graph visualization to Chrome trace format.
 * The output JSON file can be loaded in chrome://tracing for detailed timeline analysis.
 * Similar to PyTorch's torch.cuda.CUDAGraph.debug_dump() functionality.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param outputPath  Output file path (should end with .json)
 * @return true on success
 */
SD_LIB_EXPORT bool exportPlanCudaGraphChromeTrace(sd::Pointer planHandle, const char* outputPath);

/**
 * Export the CUDA graph visualization to HTML format.
 * Creates a standalone HTML file with interactive visualization.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param outputPath  Output HTML file path
 * @return true on success
 */
SD_LIB_EXPORT bool exportPlanCudaGraphHtml(sd::Pointer planHandle, const char* outputPath);

/**
 * Dump all CUDA graph debug files (DOT, JSON, HTML, nodes JSON).
 * Creates: {outputPath}.dot, {outputPath}.json, {outputPath}.html, {outputPath}_nodes.json
 * PyTorch-style debug dump similar to torch.cuda.CUDAGraph.debug_dump().
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param outputPath  Base path for output files (without extension)
 * @return true on success
 */
SD_LIB_EXPORT bool debugDumpPlanCudaGraph(sd::Pointer planHandle, const char* outputPath);

/**
 * Get the CUDA graph execution timeline as a JSON string in Chrome trace format.
 * For programmatic access to the timeline data.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @return JSON string, or empty string if no graph data
 */
SD_LIB_EXPORT const char* getPlanCudaGraphChromeTraceJson(sd::Pointer planHandle);

/**
 * Clear the CUDA graph execution timeline history.
 * Useful to reset timing data between profiling sessions.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 */
SD_LIB_EXPORT void clearPlanCudaGraphTimeline(sd::Pointer planHandle);

// =============================================================================
// Triton GPU Backend Counters
// =============================================================================

/**
 * Returns true if Triton backend support is compiled and available at runtime.
 */
SD_LIB_EXPORT bool isTritonAvailable();

/**
 * Get the total number of Triton kernel launches since the backend was initialized.
 * Returns 0 if Triton is not available.
 */
SD_LIB_EXPORT sd::LongType getTritonKernelLaunchCount();

/**
 * Get the total number of Triton PTX cache hits since the backend was initialized.
 * Returns 0 if Triton is not available.
 */
SD_LIB_EXPORT sd::LongType getTritonCacheHitCount();

/**
 * Reset all Triton execution counters to zero.
 */
SD_LIB_EXPORT void resetTritonCounters();

/**
 * Vulkan pipeline-cache compile counters (process-wide, every device).
 * getVulkanPipelineCompileCount(): in-memory cache misses that built a new
 * VkPipeline (any SPIR-V source). getVulkanSpirvCompileCount(): the subset
 * that ran the `MLIR -&gt; SPIR-V` lowering. A warmed-up steady-state eager or
 * replay loop must leave both unchanged. resetVulkanPipelineCompileCount()
 * zeroes both. A negative value means "not applicable": CPU/CUDA builds
 * return -1 for both (no Vulkan pipeline cache; reset is a no-op), and a
 * Vulkan build without the MLIR compiler returns -1 for the SPIR-V count
 * while still counting pipelines created from precompiled bundle SPIR-V.
 */
SD_LIB_EXPORT sd::LongType getVulkanPipelineCompileCount();
SD_LIB_EXPORT sd::LongType getVulkanSpirvCompileCount();
SD_LIB_EXPORT void resetVulkanPipelineCompileCount();

/**
 * Test hook (the slot-keyed emission witness, EmissionEvidence.h): retire every Vulkan pipeline whose recorder label
 * -- `"rowdispatch:&lt;kernel&gt;:&lt;stage&gt;"` or `"rowdispatchrange:&lt;start&gt;-&lt;end&gt;:&lt;stage&gt;"` -- is `pipelineKeyPrefix` or extends
 * it at a ':' boundary, from all three tiers of every live pipeline cache: live pipelines, retained evicted SPIR-V and
 * Tier-1 disk entries. Returns how many distinct pipelines were retired (0 when the prefix matches nothing). A null or
 * empty prefix throws (invalidateTritonCache() retires every pipeline). Backends without a Vulkan pipeline cache
 * throw: there is nothing to retire, and a silent 0 would read as "matched nothing".
 */
SD_LIB_EXPORT int invalidateVulkanPipelinesNamed(const char* pipelineKeyPrefix);

/**
 * Test hook, every backend: forget every dispatch's per-stage emitted-primitive slots (EmissionEvidence.h), so a stage
 * reused from a cache tier afterwards publishes its typed UNWITNESSED line instead of a record this process emitted
 * earlier. Compile-time observation state only; never part of an artifact or cache identity.
 */
SD_LIB_EXPORT void forgetEmittedWitnesses();

/**
 * Bytes of compiled device modules currently resident on ND4J device
 * `deviceId` — the quantity the backend-neutral module-residency budget
 * (Environment triton().moduleResidencyBudgetBytes) and its LRU eviction
 * apply to. CUDA: Triton CUmodule bytes on that device (as tracked by the
 * Triton residency LRU). Vulkan: SPIR-V bytes behind every resident VkPipeline
 * of that device's pipeline cache, retired-but-pinned ones included. -1 =
 * not applicable (CPU, or a CUDA build without Triton).
 */
SD_LIB_EXPORT sd::LongType getModuleResidencyBytes(int deviceId);

/**
 * The pinned subset of getModuleResidencyBytes(deviceId): bytes of resident
 * compiled modules on ND4J device `deviceId` that are held by a live capture
 * or recording and therefore cannot be evicted. CUDA: shared Triton CUmodules
 * with at least one capture-handle reference (CapturedModuleRegistry). Vulkan:
 * resident VkPipelines (live or retired) with at least one pin. Once every
 * plan and replay handle holding them is released this returns to its
 * pre-plan value regardless of the residency budget. -1 = not applicable
 * (CPU, or a CUDA build without Triton).
 */
SD_LIB_EXPORT sd::LongType getModuleResidencyPinnedBytes(int deviceId);

/**
 * Explicit module-residency LRU flush on ND4J device `deviceId`: runs the same
 * budget sweep a module load/acquire runs (unpinned modules are evicted while
 * the device exceeds the current budget; pinned ones never are), with no
 * module excluded. Vulkan first retires every deferred pin release whose
 * submission completed. Never waits on the device. Under a budget smaller than
 * any module this leaves exactly the pinned set resident, which makes resident
 * bytes/keys deterministic for tests. Returns getModuleResidencyBytes(deviceId)
 * afterwards; -1 = not applicable (CPU, or a CUDA build without Triton).
 */
SD_LIB_EXPORT sd::LongType enforceModuleResidencyBudget(int deviceId);

/**
 * Read-only diagnostic: the content identity of every compiled module resident
 * on ND4J device `deviceId` -- exactly the modules getModuleResidencyBytes()
 * sums -- one line per module, sorted, each `"&lt;content-key&gt; pinned=&lt;0|1&gt;"`.
 * CUDA: the Triton disk-cache content hash of each loaded shared CUmodule.
 * Vulkan: `"&lt;spirv-hash&gt;/&lt;push-constant-bytes&gt;"` of each resident VkPipeline.
 * Empty when none is resident; nullptr = not applicable (CPU, or a CUDA build
 * without Triton). The returned string is owned by the calling thread and
 * valid until its next call.
 */
SD_LIB_EXPORT const char* getModuleResidencyKeys(int deviceId);

/**
 * Invalidate all cached Triton compiled kernels (frees CUmodule GPU memory).
 */
SD_LIB_EXPORT void invalidateTritonCache();

/**
 * Export the Triton kernel disk cache to a shareable .tkcache bundle (STORED ZIP).
 * Returns the number of kernels exported, or negative on error.
 */
SD_LIB_EXPORT int exportTritonCacheBundle(const char* outputPath);

/**
 * Import a .tkcache bundle into the Triton override directory.
 * Kernels from bundles take priority over on-disk cache.
 * @param validateArch  If true, reject bundles compiled for incompatible GPU architectures.
 * @return Number of kernels imported, -1 on error, -2 on architecture mismatch.
 */
SD_LIB_EXPORT int importTritonCacheBundle(const char* bundlePath, bool validateArch);

/**
 * Read and return the manifest JSON from a .tkcache bundle without importing.
 * Returns a JSON string (thread-local buffer, valid until next call).
 */
SD_LIB_EXPORT const char* inspectTritonCacheBundle(const char* bundlePath);

// =============================================================================
// DSP Diagnostics
// =============================================================================

/**
 * Set DSP diagnostic categories (replaces existing mask).
 * Categories are bitfield values from DspDiagCategory enum.
 */
SD_LIB_EXPORT void dspDiagSetCategories(int mask);

/**
 * Enable additional DSP diagnostic categories (OR into existing mask).
 */
SD_LIB_EXPORT void dspDiagEnableCategories(int mask);

/**
 * Disable specific DSP diagnostic categories (AND-NOT from existing mask).
 */
SD_LIB_EXPORT void dspDiagDisableCategories(int mask);

/**
 * Get the currently enabled DSP diagnostic category bitmask.
 */
SD_LIB_EXPORT int dspDiagGetEnabledMask();

/**
 * Set DSP diagnostic output level.
 * @param level  0=SUMMARY (stats only), 1=DETAILED (per-step), 2=FULL (echo all to stdout)
 */
SD_LIB_EXPORT void dspDiagSetLevel(int level);

/**
 * Get the active DSP diagnostic output level.
 * @return 0=SUMMARY, 1=DETAILED, 2=FULL
 */
SD_LIB_EXPORT int dspDiagGetLevel();

/**
 * Set DSP diagnostic JSON output file path.
 */
SD_LIB_EXPORT void dspDiagSetJsonPath(const char* path);

/**
 * Record a diagnostic event from Java.
 */
SD_LIB_EXPORT void dspDiagRecordJavaEvent(int category, int slotId, int segmentId,
                                            const char* opName, sd::LongType timingUs,
                                            const char* message);

/**
 * Get human-readable plan execution report.
 */
SD_LIB_EXPORT const char* dspDiagGetPlanReport();

/**
 * Get JSON-formatted diagnostic report.
 */
SD_LIB_EXPORT const char* dspDiagGetJsonReport();

/** Persist the current diagnostic ring to the configured native JSON path. */
SD_LIB_EXPORT void dspDiagFlushJson();

/**
 * KernelSpec catalog cross-check (ADR-0116, ADR-0141): every op-table row's
 * contract, every canonical row against its op-local descriptor, and every
 * fused binding against the native interpreter. Registers the builtin rows
 * first. Returns the issue count, or -1 if registration or the check threw
 * (kernelSpecCatalogReport carries the message).
 */
SD_LIB_EXPORT int kernelSpecCatalogIssueCount();

/**
 * The formatted KernelSpec catalog cross-check report, re-run on each call (see
 * kernelSpecCatalogIssueCount). The pointer is thread-local and valid until the
 * calling thread's next call.
 *
 * Cost: unlike kernelSpecCatalogIssueCount (catalog init, which stops before
 * these sections), the report runs the coverage sweep and the reference lane,
 * which executes every row sample on the active backend. The first report after
 * a lowering-ABI change therefore compiles every kernel cold: about 1 h on
 * Vulkan (INC-8d84b4f4deb4). Sample it with jstack/gdb before calling it hung,
 * and do not kill it, because kernels already stored survive. A reader of one
 * section uses that section's entry point (kernelSpecDeviceTypeLegalizationReport,
 * kernelSpecCatalogInventoryReport, kernelSpecRowSweepReport, ...).
 */
SD_LIB_EXPORT const char* kernelSpecCatalogReport();
/** Same report, exporting the complete native-identity coverage matrix as JSON.
 * The caller owns the path; export failures appear as COVERAGE_ERROR. */
SD_LIB_EXPORT const char* kernelSpecCatalogReport(const char* exportPath);

/**
 * The registration half of kernelSpecCatalogIssueCount
 * (crossCheckKernelSpecCatalogRegistration, KernelSpecConsistency.h):
 * everything decided by what is registered -- each row's contract, each
 * canonical row against its op descriptor, fused bindings, primitive
 * policies, RowGraph data and dispatch, delegation registration defects, lane
 * traits and checkable-lane sealing. It runs no lane emission and no
 * (lane, row, dtype) sweep, so its cost does not grow with lanes x rows x
 * dtypes: the check to run before a test batch. Registers the builtin rows
 * first. Returns the issue count, or -1 if registration or the check threw
 * (kernelSpecCatalogRegistrationReport carries the message).
 */
SD_LIB_EXPORT int kernelSpecCatalogRegistrationIssueCount();

/**
 * The formatted report of kernelSpecCatalogRegistrationIssueCount's issues,
 * re-run on each call. The pointer is thread-local and valid until the calling
 * thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecCatalogRegistrationReport();

/**
 * The device-type legalization section of kernelSpecCatalogReport alone
 * (DeviceTypeLegalization.h's formatDeviceTypeLegalizationReport): the
 * DEVICE_TYPE_LEGALIZATION policy rows and totals, the
 * DEVICE_TYPE_LEGALIZATION_SELF_CHECK verdict and its timing row, the
 * DEVICE_PROFILE_OVERRIDE line and the DEVICE_PARITY_CORPUS lines, the same
 * text the full report carries. It runs no coverage sweep and no reference
 * lane, so a reader of this section does not pay for executing every row
 * sample on the device. It prepares what the full report has prepared by that
 * section: the builtin rows registered and every cataloged graph backend
 * constructed (so the live device profiles they register only when built are
 * walked), under the census probe scope. On failure the text
 * is one `"DEVICE_TYPE_LEGALIZATION_ERROR core &lt;what&gt;"` line. The pointer is
 * thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecDeviceTypeLegalizationReport();

/**
 * ADR-0202 Decision 2: one section of kernelSpecCatalogReport alone, byte-identical
 * to that section's text in the full report and rendered by the same section table.
 * `section` is one of consistency, coverage, reference, library_semantics,
 * checkable_expr, delegation_projection, selector_overlap, dtype_sweep_gap,
 * delegation_vocab, route_verdict_fallback, publish_order, program_conditions,
 * device_type_legalization. Every section
 * first performs what the full report has performed before it: the builtin rows,
 * the registration cross-check (checkable-lane metadata included), the export lanes,
 * the cataloged backends' device profiles and, on TPU, the StableHLO lane tables.
 * delegation_vocab and route_verdict_fallback read process-accumulated state, so
 * they run the full cross-check and every preceding section first (their text
 * dropped): they cost what the full report costs. A failure of the section itself
 * is its own error line, as in the full report; an unknown section, or a failure
 * outside the section, is one `"KERNELSPEC_CATALOG_SECTION_ERROR &lt;section&gt; &lt;what&gt;"`
 * line. The pointer is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecCatalogSectionReport(const char* section);

/**
 * The operand-dtype census (graph/kernelspec/OperandTypeSample.h): for every
 * row, input position and dtype native admits there that the catalog's dtype
 * sweep never binds there, what each registered lane does with that call --
 * OPERAND_DTYPE_DECLINE lines and one OPERAND_DTYPE_CENSUS_TOTAL line. Each
 * lane cell is a dry-run emission, which is why this is its own entry point
 * and not a section of kernelSpecCatalogReport. Computed once per coverage
 * fingerprint. The pointer is thread-local and valid until the calling
 * thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecOperandDtypeCensusReport();

/**
 * The catalog inventory alone (formatKernelSpecCatalogInventory,
 * KernelSpecConsistency.h): the lines kernelSpecCatalogReport renders after
 * its issue list -- CONTRACT_ROW and the other registry index lines,
 * ENGINE_FMA_POLICY, CONTRACT_ROW_ULP, COVERAGE_DELEGATION_* and the exprOp /
 * promote tables -- followed by the coverage report's lane-table lines
 * (formatKernelLaneTableReport, KernelLaneCoverage.h: COVERAGE_TABLE_LANES,
 * COVERAGE_LANE_PROFILES, COVERAGE_LANE_NATIVE_REGIONS, COVERAGE_LANE_KIND,
 * COVERAGE_TENSOR_OP), which name the registered lanes and what their tables
 * declare. It runs no cross-check and no (lane, row, dtype) sweep and
 * is rendered on each call, so reading one row's declared facts costs
 * milliseconds; kernelSpecCatalogReport re-runs the whole catalog check for
 * the same lines. Registers the builtin rows and every lazily registered lane
 * first. On failure the text is one `"CATALOG_INVENTORY_ERROR &lt;what&gt;"` line.
 * The pointer is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecCatalogInventoryReport();

/**
 * The row sweep for the named rows only. `rows` is a comma-separated list of
 * registered row names. The text is kernelSpecCatalogInventoryReport's
 * inventory, the `"COVERAGE &lt;engine&gt; &lt;row&gt; &lt;dtype&gt; &lt;verdict&gt; ..."` lines of
 * those rows on every registered lane (the same cells, cache and line renderer
 * as kernelSpecCatalogReport), and the COVERAGE_BUILD* section. Rows that are
 * not named are never put through a lane, so the cost is that of the named
 * rows' cells. Beside them (ADR-0202), byte-identical to the full report's lines
 * for the named rows: their COVERAGE_EXPECTED / COVERAGE_BASE_NOT_A_CELL lines,
 * each cell's COVERAGE_PROFILE and COVERAGE_CELL_MAPPING lines, and the
 * COVERAGE_NATIVE and COVERAGE_NATIVE_LANE lines of every native identity whose
 * row is named. It carries no catalog issue list and none of the report's other
 * sections. An empty list, an unregistered name or an alias is an error, not
 * an empty selection: the text is then one `"ROW_SWEEP_ERROR &lt;what&gt;"` line.
 * The pointer is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecRowSweepReport(const char* rows);

/**
 * The eager-delegation census of every row alone (formatDelegationCensusReport,
 * KernelLaneCoverage.h): the COVERAGE_DELEGATION_EAGER, _EAGER_ROUTES,
 * _EAGER_DTYPE, _EAGER_DTYPE_DECLINE, _SAMPLE_UNRESOLVED_UNSERVED and _DECLINE
 * lines kernelSpecCatalogReport renders, with no (lane, row, dtype) cell swept
 * and no catalog check, rendered on each call. A caller that asks which vendor
 * rows are DERIVED or HAND_WRITTEN, or why a vendor declined, reads this
 * instead of the full report. On failure the text is one
 * `"DELEGATION_CENSUS_ERROR &lt;what&gt;"` line. The pointer is thread-local and valid
 * until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecDelegationCensusReport();

/**
 * The reference-lane cells (graph/reference/ReferenceLaneHarness.h) of the
 * named rows only: the REFERENCE_CELL / REFERENCE_CELL_DETAIL /
 * REFERENCE_GRAPH / REFERENCE_TOTALS lines kernelSpecCatalogReport carries
 * for every row, for these rows alone, rendered on each call. Rows that are
 * not named are never sampled or run. Each cell executes the row's native op
 * beside the reference interpreters, which is why this is its own entry point
 * and no section of kernelSpecRowSweepReport (a dry run). `rows` is a
 * comma-separated list of registered row names. An empty list, an
 * unregistered name or an alias is an error: the text is then one
 * `"REFERENCE_ERROR &lt;what&gt;"` line. The pointer is thread-local and valid until
 * the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecReferenceLaneRowsReport(const char* rows);

/**
 * The vendor-helper value sweep (graph/reference/DelegationValueSweep.h):
 * every platform helper registered for the named rows, on every helper engine
 * compiled into this library, run against the row's own native kernel on the
 * same inputs and compared element by element. `rows` is a comma-separated
 * list of registered row names; an empty list sweeps every row that has a
 * helper. The cases are the registrations themselves: each helper at every
 * dtype native admits, every reference sample shape, the optional bias, three
 * value classes, and one input at a time retyped. The text is the
 * DELEGATION_VALUE / DELEGATION_VALUE_ROW / DELEGATION_VALUE_TOTALS lines and
 * one DELEGATION_VALUE_SWEEP summary line documented in that header. Unlike
 * the catalog and registration reports this executes vendor primitives, which
 * is why it is its own entry point and no section of either. It replaces the
 * process's disabled-helper-engine set while it runs and restores it, so it
 * must not run beside other work in the same process. An unregistered name or
 * a failure is one `"DELEGATION_VALUE_ERROR &lt;what&gt;"` line. The pointer is
 * thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecDelegationValueSweepReport(const char* rows);

/**
 * The CONTRACT_EPILOGUE/1 producer (graph/reference/DelegationValueSweep.h's
 * formatDelegationEpilogueProbeReport): xw_plus_b's region with the registered
 * activation row `activationRow`'s own body applied to its stored result, run
 * as an unregistered row through `device`'s derived xw_plus_b delegation
 * (DeviceProfile::engine, e.g. "oneDNN") at storage type `dtype` (the DataType
 * enum value) over the edge grid, beside native (xw_plus_b, then the
 * activation's op). No registered row produces such a call. The text is one
 * EPILOGUE_PROBE_RUN line and one `EPILOGUE_PROBE_VALUE &lt;index&gt; &lt;x&gt; &lt;native&gt;`
 * `&lt;vendor&gt;` line per element (float32 bits, hex), or one
 * EPILOGUE_PROBE_NOT_COMPUTED line (the device registers no such mapping at
 * that storage type), or one `EPILOGUE_PROBE_ERROR &lt;stage&gt; &lt;what&gt;` line. It
 * executes a vendor primitive: its own entry point, never part of a catalog
 * report. The pointer is thread-local and valid until the calling thread's
 * next call.
 */
SD_LIB_EXPORT const char* kernelSpecDelegationEpilogueProbeReport(const char* device, const char* activationRow,
                                                                  int dtype);

/**
 * ADR-0160: the Level Zero device profile this process would admit with,
 * re-measured on each call via real zeInit/zeDriverGet/zeDeviceGet
 * enumeration plus graph::levelZeroDeviceProfile -- never a guessed or
 * empty profile. Starts with one of three stable leading tokens a caller
 * can branch on without parsing the rest:
 *   "levelzero=absent ..."             HAVE_LEVELZERO not compiled into this build
 *   "levelzero=compiled device=absent ..."    compiled in, but zeInit/
 *                                              zeDriverGet/zeDeviceGet found
 *                                              no driver or device
 *   "levelzero=compiled device=declined ..."  a real device was found but
 *                                              levelZeroDeviceProfile
 *                                              declined it (unmet canonical
 *                                              claim, or no canonical
 *                                              profile exists for it yet)
 *   "levelzero=compiled device=admitted ..."  a real device was found and
 *                                              admitted; deviceId/
 *                                              acceleratorName/fp16/fp64/
 *                                              subgroupSize/maxWorkgroupSize
 *                                              follow as key=value fields
 * Platform-agnostic (legacy/impl/NativeOps_dsp_shared.cpp): identical on
 * every backend. The pointer is thread-local and valid until the calling
 * thread's next call, same contract as kernelSpecCatalogReport().
 */
SD_LIB_EXPORT const char* levelZeroDeviceProfileReport();

/**
 * Every row of this artifact's graph-backend catalog (graphBackendCatalogEntries, GraphBackendNames.h) with whether
 * its backend is available on this host: one `"GRAPH_BACKEND\t&lt;GraphBackend::name()&gt;\t&lt;1|0&gt;"` line per row, in
 * catalog order, the flag being GraphBackend::isAvailable(). A name is "compiled into this artifact"; the flag says
 * whether a plan on this host can execute through it (a compiled-in backend whose runtime or device is absent reports
 * 0). Constructs each catalog backend (its availability self-check). On failure the text is one
 * `"GRAPH_BACKEND_REPORT_ERROR &lt;what&gt;"` line. Platform-agnostic (legacy/impl/NativeOps_dsp_shared.cpp). The pointer is
 * thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* graphBackendAvailabilityReport();

/**
 * ADR-0141 Phase 2 (EmissionProbe.h): one issue per engine in
 * registeredLaneTables() (RowDispatch.h) that declares no probeEmission --
 * a static, registration-time fact, independent of which admitSlot calls
 * happened to run earlier in this process. checkableLaneTables() (ACL/
 * NNAPI's SDK-free metadata projections) is excluded entirely: a
 * checkable-only lane's emission is never instantiated on any host, so
 * asking it to implement a dry-run of that emission is a category error,
 * not a coverage gap. As of this writing every registered lane implements
 * probeEmission except ACL on an ARM-Compute-enabled build (see
 * KernelSpecConsistency.cpp's crossCheckProbeCoverage for why this one
 * needs a new LaneTableTraits capability field rather than a trivial fix).
 * This count is also folded directly into kernelSpecCatalogIssueCount()'s
 * own blocking count (crossCheckKernelSpecCatalog(), the platform-tests
 * preflight for every batch) -- this accessor remains for the standalone,
 * same-data everyRegisteredLaneProbesEmission test. Returns the issue
 * count, or -1 if the check itself threw (kernelSpecProbeCoverageReport
 * carries the message).
 */
SD_LIB_EXPORT int kernelSpecProbeCoverageIssueCount();

/**
 * The formatted probe-coverage report, re-run on each call (see
 * kernelSpecProbeCoverageIssueCount). The pointer is thread-local and valid
 * until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecProbeCoverageReport();

/**
 * The plan-level self-check of the KernelSpec programs
 * (graph/kernelspec/ProgramPrimitives.h formatProgramPlanSelfCheckReport). Lines:
 *   `PROGRAM_DISTINCT identical=&lt;0|1&gt; computeCastConst=&lt;0|1&gt; positionCarrierConst=&lt;0|1&gt; bothPolicies=&lt;0|1&gt;`
 *   `PROGRAM_DISTINCT_ISSUES count=&lt;n&gt;`
 *   `PERMUTATION_STAGE_SPACES shape=[&lt;extents&gt;] rows=&lt;n&gt; power=&lt;p&gt; stages=&lt;n&gt; perPosition=&lt;n&gt; phases=&lt;stage list&gt;`
 *   `PERMUTATION_STAGE_SPACES_ISSUES count=&lt;n&gt;`
 *   `PERMUTATION_SLICES rows=&lt;n&gt; power=&lt;p&gt; extent=&lt;rounds|unbounded&gt; source=&lt;provider or stage&gt; slices=&lt;n&gt;`
 *                      `longest=&lt;rounds&gt; fits=&lt;0|1&gt; permutation=&lt;0|1&gt; composed=&lt;0|1&gt;`
 *   `PERMUTATION_ROW_LIMIT limit=&lt;n&gt; largestPower=&lt;p&gt; largestBuilds=&lt;0|1&gt; beyondThrows=&lt;0|1&gt; message="&lt;text&gt;"`
 *   `PERMUTATION_SLICES_ISSUES count=&lt;n&gt;`
 * The first pair states that two programs differing only in a node's computeCastConst or positionCarrierConst
 * are different programs. A PERMUTATION_STAGE_SPACES line presents each stage of the streamed random_shuffle program
 * over an output of that shape as a streamed lane presents it and counts the stages whose values are held one per
 * position in the space the stage declares them in (perPosition equals stages when the check holds; a stage that
 * fails it is a tile of the output's shape beside its position index on a lane that holds shapes as tensors). The
 * PERMUTATION_SLICES lines cut the random_shuffle program of more rows than a trace extent holds for the extent
 * MLX's provider declares, for the unbounded extent and for the streamed stage, run the slices over host memory with
 * the merge state round-tripped between them, and compare the result element by element with the one-stage
 * permutation native runs (fits: no slice has more rounds than the extent; composed: the two permutations are
 * equal). PERMUTATION_ROW_LIMIT states that the largest supported row count builds a plan and one row more throws
 * naming the limit. Every `*_ISSUES count=` is 0 when the check holds. Computed on each call; the pointer is
 * thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecProgramPlanSelfCheckReport();

/**
 * The island-precision self-check of the OpenVINO backend
 * (graph/cpu/OpenVinoGraphBackend.h islandPrecisionSelfCheckReport). An island is compiled under one inference
 * precision decided over all of its dispatches; the check builds islands from the dispatches the OpenVINO lane
 * admits for the catalog's rows and judges the precision the island build picks for each. Lines:
 *   `ISLAND_PRECISION_SELF_CHECK openvino=compiled nativeBf16=&lt;0|1&gt; devices=&lt;n&gt; bf16Dispatches=&lt;n&gt;`
 *                               `f32Companion=&lt;row or none&gt;`
 *   `ISLAND_PRECISION &lt;OK|FAIL&gt; shape=&lt;shape&gt; members=&lt;n&gt; devices=&lt;ids&gt; rows=&lt;names or *&gt; compute=&lt;types&gt;`
 *                    `precision=&lt;bf16|f32&gt; allowed=&lt;sets&gt; member=&lt;0|1&gt; mostSpecialised=&lt;0|1&gt;`
 *   `ISLAND_PRECISION_SHAPE shape=&lt;shape&gt; cases=&lt;n&gt; failures=&lt;n&gt;`
 *   `ISLAND_PRECISION_ISSUES count=&lt;n&gt;`
 * The shapes are empty (no central dispatch), f32-alone (one FLOAT32-compute dispatch), bf16-alone (each
 * BFLOAT16-compute dispatch by itself), bf16-then-f32 and f32-then-bf16 (each BFLOAT16-compute dispatch ahead of and
 * behind the FLOAT32 one) and bf16-all (every BFLOAT16-compute dispatch together). `allowed` lists, per distinct
 * dispatch, the precisions islandPrecisionsOf allows it ("bf16,f32" or "f32"); `member` is 1 when the chosen
 * precision is in every dispatch's set, `mostSpecialised` is 1 when it is bf16 whenever every set holds bf16 and f32
 * otherwise, and the line is FAIL unless both are 1. nativeBf16 is whether this host's ISA computes BFLOAT16, the
 * fact that puts bf16 into a BFLOAT16-compute dispatch's set. ISLAND_PRECISION_ISSUES count= is the number of FAIL
 * lines. A build without the OpenVINO backend returns the one line
 *   openvino=absent reason=HAVE_OPENVINO not compiled into this build
 * and a failure of the check itself returns one ISLAND_PRECISION_SELF_CHECK_ERROR line. Computed on each call; the
 * pointer is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* openVinoIslandPrecisionSelfCheckReport();

/**
 * W3 (ADR-0141): the per-lane, per-PRIMITIVE declaration catalog
 * (graph/reference/KernelPrimitiveConformance.h). For every lane actually
 * registered in this build (RowDispatch.h registerLaneTables -- a lane whose
 * backend was not compiled into this artifact never appears, which this
 * report treats as that lane's own NOT_RUN), walks every ExprOp/TensorOp/
 * DataType the lane's tables declare and reports whether it is translated,
 * composed or declined. Declaration/legality only, never a correctness
 * claim -- see kernelSpecPrimitiveConformanceReport for bit-exact checks.
 * Cached after the first call. The pointer is thread-local and valid until
 * the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecPrimitiveDeclarationReport();

/**
 * kernelSpecPrimitiveDeclarationReport() under a build budget and a row
 * filter. `budgetMs &gt; 0`: the native build throws once it has run longer than
 * budgetMs, naming the section, row and cell it was in, so a caller's limit
 * stops the work instead of waiting it out (0 = unbounded). rows:
 * comma-separated registered row names narrowing the PRIMITIVE_CLOSURE /
 * row-fact rows (null or empty = every row; an unregistered name throws). A
 * filtered report starts with a REPORT_ROWS_FILTER line and is never cached;
 * an unfiltered one is the cached report. The pointer is thread-local and
 * valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecPrimitiveDeclarationReport(sd::LongType budgetMs, const char* rows);

/**
 * W3 (ADR-0141): the fast, bit-exact per-PRIMITIVE conformance report
 * (graph/reference/KernelPrimitiveConformance.h). Runs a small, curated,
 * named set of primitive probes -- one minimal existing KernelSpec row per
 * ExprOp/TensorOp/contraction-policy primitive this suite targets -- each
 * through evaluateOnReferenceLane (RefWholeLane vs RefStreamedLane, required
 * to bit-agree with each other) and diffed against the row's own native
 * execution. No SameDiff graph, no DynamicShapePlan; runs in milliseconds.
 * Cached after the first call. The pointer is thread-local and valid until
 * the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecPrimitiveConformanceReport();

/**
 * kernelSpecPrimitiveConformanceReport() under a build budget (as
 * kernelSpecPrimitiveDeclarationReport(budgetMs, rows)); the same cached
 * report. The pointer is thread-local and valid until the calling thread's
 * next call.
 */
SD_LIB_EXPORT const char* kernelSpecPrimitiveConformanceReport(sd::LongType budgetMs);

/**
 * PRIMITIVE_TRANSIENT_PROBE conformance report
 * (graph/reference/KernelPrimitiveLaneProbe.h). Unlike
 * kernelSpecPrimitiveConformanceReport above (a curated, named set of
 * existing catalog rows, reference-lane-only), this builds one isolating,
 * unregistered KernelSpec per (ExprOp, dtype) -- every primitive the lane's
 * own dtypeDomain declares, independent of whether any catalog row happens
 * to reach it -- and runs it through that lane's REAL production execution
 * path (GraphBackend compileSegment/executeSegment, or Vulkan's
 * executeResolvedRow), diffed against the reference oracle. Cached after the
 * first call. The pointer is thread-local and valid until the calling
 * thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecPrimitiveLaneProbe(const char* engine, const char* family,
                                                       const char* primitive, const char* dtypeLabel);

/**
 * Every lane engine name kernelSpecPrimitiveLaneProbe can be asked about in
 * this build (RowDispatch.h registeredLaneTables(), newline-joined, in
 * registration order). Cached after the first call. The pointer is
 * thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecPrimitiveProbeEngines();

/**
 * Native-vs-catalog REDUCTION accumulator divergence report
 * (graph/kernelspec/NativeTypePolicy.h). Admission itself is not reported
 * here: a row's admitted dtype mask is always kernelCoverageNativeDtypeMask()
 * by construction (.kompile/memory/dtype_single_source_design.md), so it can
 * no longer drift from native. One
 * `"ACC_POLICY &lt;row&gt; &lt;dtype&gt; NATIVE_ACC &lt;type&gt; CATALOG_ACC &lt;type&gt;"` or
 * `"ACC_POLICY &lt;row&gt; [&lt;dtype&gt;] UNDERIVABLE &lt;reason&gt;"`
 * line per (REDUCTION row, dtype) pair the row's own registered signature
 * resolves unambiguously. Cached after the first call. The pointer is
 * thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecDtypePolicyReport();

/**
 * Structured, machine-readable KernelSpec op contract: one JSON document
 * covering every registered row's name/aliases/identity/category and every
 * KernelTypeSignature variant (per-input dtype sets, sameInputTypes, output
 * dtype set, outputRule, compute, independentOutputType, bodyDescribes,
 * predicate/index input positions), plus its scalar/iArg/literal-int
 * parameters -- built from one walk of KernelSpecRegistry::all(), never a
 * second hand-maintained table. Unlike kernelSpecCatalogReport (a diagnostic
 * audit string a human or a regex-based test reads), this is meant to be
 * parsed programmatically by a translation backend (nd4j-api's
 * org.nd4j.linalg.api.ops.contract.KernelSpecContract) that needs to query
 * expected dtypes/arity/attributes for an op instead of re-deriving them.
 * Each dtype is reported as both its DataTypeUtils::asInt() ordinal (the
 * authoritative DataType.fromInt()-compatible code) and its
 * DataTypeUtils::asString() name (debug/display only -- it does not spell
 * every DataType Java enum constant, e.g. FLOAT32 reports as "FLOAT").
 * Registers the builtin rows first. Cached after the first call. The
 * pointer is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecContractReport();

/**
 * Resolves the output DataType ordinal (DataTypeUtils::asInt() convention)
 * that `opNameOrAlias`'s own signatures would allocate for a call whose
 * concrete, per-position input dtypes are `inputDtypeCodes[0..numInputs)`
 * (same convention) -- the same row output-rule / op-descriptor
 * admitOutputDataType/isSameMode/isInherit logic
 * KernelLaneCoverage.h's kernelCoverageProbeOutputType already uses for
 * every lane's typed admission probe, generalized to the real per-position
 * inputs instead of one swept representative dtype. Genuinely differing
 * input dtypes are joined via the ADR-0166 DataTypeUtils::resultType
 * promotion join, never narrowed to inputDtypeCodes[0] and never an enum
 * ordinal max. Exposed read-only for the one case kernelSpecContractReport's
 * own per-signature outputRule/output fields cannot resolve unassisted on
 * their own: an ANY_IN_MASK signature whose output set both has more than
 * one member and does not contain the (possibly-joined) input dtype (e.g.
 * reduce_mean's float-promotion rule, or a mixed-dtype signature's promoted
 * output). Every other outputRule/output shape resolves directly from
 * kernelSpecContractReport's JSON without calling this. Returns -1 when
 * opNameOrAlias does not resolve to a registered row, or when
 * inputDtypeCodes is null or `numInputs &lt;= 0`.
 */
SD_LIB_EXPORT int kernelSpecResolveOutputTypeCode(const char* opNameOrAlias, const int* inputDtypeCodes,
                                                   int numInputs);

/**
 * Structured JSON sibling of kernelSpecCatalogReport()'s own
 * `"COVERAGE &lt;engine&gt; &lt;row&gt; &lt;dtypeShortName&gt; &lt;verdict&gt; [&lt;cause&gt;] [&lt;detail&gt;]"`
 * lines (KernelLaneCoverage.cpp's formatKernelLaneCoverageReport) -- one
 * flat {"coverage":[{"engine":"..","row":"..","dtype":{"code":..,
 * "name":".."},"targetDtype":{"code":..,"name":".."}|null,"key":"..",
 * "verdict":"..","cause":"..","detail":".."}, ...]} document,
 * (`dtype` the swept cell dtype; `targetDtype` the type output 0 is written
 * at for a row whose output type is a call argument -- cast, bitcast,
 * ggml_dequantize -- and null for every other row; `key` the cell's token,
 * "F32" or `"F32&gt;I64"`, as the COVERAGE line spells it)
 * so a caller (org.nd4j.linalg.api.ops.contract.KernelSpecContract's
 * coverage()/admits()) gets a Jackson-parseable per-(engine, row, dtype)
 * admission cell instead of regex-scraping the text report itself.
 * Re-renders the SAME admission predicate kernelSpecCatalogReport's
 * COVERAGE section already computed (one parse of its own text; never a
 * second admission predicate). `verdict` is one of
 * CENTRAL_TYPED_ADMISSION/SUPPLY/DECLINE/NATIVE_DEFERRED/
 * DEVICE_BUILD_UNVERIFIED; `cause` is "" for CENTRAL_TYPED_ADMISSION and
 * otherwise the single stable cause token classifyLaneCoverageCause
 * assigns; `detail` is the free-form explanation populated for DECLINE/
 * NATIVE_DEFERRED/DEVICE_BUILD_UNVERIFIED only. Built fresh on every call;
 * the underlying per-cell admission probes are memoized process-wide
 * (cachedEngineLaneCoverage's own cache) regardless of which report
 * triggers them first, so repeat calls after the first are cheap. The
 * pointer is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecCoverageCensusReport();

/**
 * kernelSpecCoverageCensusReport()'s document for the rows named in `rows`
 * only (comma-separated registered row names; whitespace is ignored): the
 * admission of every other row is not run, so a caller that asks about one
 * (engine, row, dtype) cell pays for that row's cells and not for the sweep.
 * The cells are the same cached cells every other coverage entry reads. After
 * "coverage", an "alternatives" array holds, in the same cell form, the cell of
 * every swept alternative of the named rows (collectKernelLaneAlternativeCoverageCells:
 * alternative extent sets, ADR-0194, and each RowGraph of a row that declares
 * several, ADR-0141), its "row" the census row token `"&lt;row&gt;@&lt;selector&gt;"`. No
 * row named, a name that is not a registered row, or an alias, answers
 * `{"coverage":[],"error":"&lt;what&gt;"}`. The pointer is thread-local and valid
 * until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecRowCoverageCensusReport(const char* rows);

/**
 * ADR-0202 Decision 2: kernelSpecCoverageCensusReport()'s document for the
 * registered lanes named in `engines` and the registered rows named in `rows`
 * (comma-separated; whitespace ignored; empty or null names every lane / every
 * row). Lanes and rows not named are never asked. The cells are the same cached
 * cells of the same per-cell admission every coverage entry reads, and the cache
 * fingerprint stays the full registry's, so a scoped call never evicts the full
 * census. A row selection also carries the "alternatives" array of
 * kernelSpecRowCoverageCensusReport. A name that is not a registered lane or row,
 * or an alias, answers `{"coverage":[],"error":"&lt;what&gt;"}`. The pointer is
 * thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecLaneCoverageCensusReport(const char* engines, const char* rows);

/**
 * ADR-0202 Decision 6: the key the coverage sweep files its cells under in this
 * process's current state, after the coverage section's own preparation: the
 * registered row count, every registered lane with its coverage profiles'
 * capability contracts, and the dispatch-epoch fingerprint (routing rules,
 * numerics permissions, helper switches, Triton compile scope), one per line,
 * then one "inputs=" line with each dispatch input's value hash. A coverage
 * section or census rendered now answers for exactly this text, and equal texts
 * in two processes key identical cells (the hashes are of values). No cell is
 * asked. A failure is one `"KERNELSPEC_COVERAGE_FINGERPRINT_ERROR &lt;what&gt;"` line.
 * The pointer is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecCoverageFingerprint();

/**
 * ADR-0202 Decision 2: kernelSpecCatalogReport()'s COVERAGE_LANE_TOTALS,
 * COVERAGE_RUNTIME_AGREEMENT and COVERAGE_RUNTIME_DISAGREEMENT lines of the
 * registered lanes named in `engines` (comma-separated; empty or null: every
 * registered lane), byte-identical to the full report's. Only the identity cells
 * of those lanes are walked, through the same cell cache, tally and renderer; no
 * other coverage section, reference lane or catalog section runs. An unknown lane
 * or a failure is one `"COVERAGE_RUNTIME_AGREEMENT_ERROR &lt;what&gt;"` line. The pointer
 * is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecRuntimeAgreementReport(const char* engines);

/**
 * ADR-0202: kernelSpecCatalogReport()'s COVERAGE_OBSERVED lines alone, one per
 * central lane evidence record, rendered by the same renderer and with no sweep:
 * the production evidence this process recorded (the census probe scope keeps
 * every report probe out of that store, so the lines equal the full report's).
 * A failure is one `"COVERAGE_OBSERVED_ERROR &lt;what&gt;"` line. The pointer is
 * thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecObservedCoverageReport();

/**
 * ADR-0141 (2026-11-27): which RowGraph the dispatcher selects for one call of
 * opNameOrAlias's row (KernelLaneCoverage.h's selectedRowGraphOfCall). The call
 * is passed as flat arrays:
 * - per input: its type code, its rank (inputRanks) and dims (concatenated in
 *   inputShapes), and its value count (inputValueCounts: -1 for runtime data,
 *   else that many values concatenated in inputValues, e.g. norm's axes tensor);
 * - the call's tArgs and iArgs;
 * - one type code per output it types (-1 leaves an output at native's type).
 * Answers one of:
 *   `"GRAPH &lt;token&gt;"`   the census row token whose cell is the lane verdict on the
 *                       call: `"&lt;row&gt;@&lt;selector&gt;"`, or the row's own name for a
 *                       row that declares one RowGraph
 *   `"NATIVE &lt;reason&gt;"` native refuses the call, or every graph declines it:
 *                       native runs it on every lane
 *   `"-1 &lt;reason&gt;"`     the call cannot be decided (no registered row, no
 *                       RowGraph, or a call its sample builder cannot reproduce)
 * The pointer is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecSelectedRowGraph(const char* opNameOrAlias, const int* inputTypeCodes,
                                                     const sd::LongType* inputShapes, const int* inputRanks,
                                                     const sd::LongType* inputValues, const int* inputValueCounts,
                                                     int numInputs, const double* tArgs, int numTArgs,
                                                     const sd::LongType* iArgs, int numIArgs,
                                                     const int* outputTypeCodes, int numOutputs);

/**
 * The census's own cell for one call of opNameOrAlias's row on lane `engine` (KernelLaneCoverage.h's
 * laneCoverageOfCall): the verdict the census would book for that very call -- its per-role operand types, call form
 * and extents -- through the walk every census cell takes, never the row's representative sample's. The call is passed
 * as kernelSpecSelectedRowGraph's flat arrays. Answers one of:
 *   `"CELL &lt;verdict&gt; &lt;cause|-&gt; &lt;reason&gt;"`  the cell (verdict as laneCoverageVerdictName spells it)
 *   `"NATIVE &lt;reason&gt;"`                    native refuses the call: native runs it on no lane
 *   `"-1 &lt;reason&gt;"`                        the call cannot be described as itself, or `engine` is no registered lane
 * Nothing is cached or reported. The pointer is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecLaneCallCoverage(const char* engine, const char* opNameOrAlias,
                                                     const int* inputTypeCodes, const sd::LongType* inputShapes,
                                                     const int* inputRanks, const sd::LongType* inputValues,
                                                     const int* inputValueCounts, int numInputs, const double* tArgs,
                                                     int numTArgs, const sd::LongType* iArgs, int numIArgs,
                                                     const int* outputTypeCodes, int numOutputs);

/**
 * ADR-0184: the KernelSpec row registry (graph/reference/KernelSpecRowRegistry.h, full line grammar there). Per row:
 * its form (BODY = a composition over ExprOps, RECIPE = an op-shaped RowProgramKind a C++ recipe builds, NONE = no
 * central program and why), its kinds, region key and the ExprOps/TensorOps its program asks; one KSROW_LANE line per
 * lowering lane of this build (the admission census cells kernelSpecRowCoverageCensusReport renders) and
 * NOT_IN_ARTIFACT for the lanes another build compiles; and one KSROW_VENDOR line per vendor helper registered for the
 * row (the vendor function its registration resolved, and the dtypes it admits now). `rows` is a comma-separated
 * list of registered row names (whitespace ignored); empty or null selects every row. An alias or an unregistered
 * name answers one `"KSREGISTRY_ERROR &lt;what&gt;"` line. Computed on each call; the pointer is thread-local and valid until
 * the calling thread's next call.
 */
SD_LIB_EXPORT const char* kernelSpecRowRegistryReport(const char* rows);

/**
 * ADR-0184: the vendor op list of every delegation backend of this build
 * (graph/kernelspec/DelegationVendorOpList.h, full line grammar there). One
 * DELEGATION_BACKEND ... DELEGATION_BACKEND_END block per backend: each
 * registered graph lane of LaneKind::DELEGATION (oneDNN Graph, OpenVINO, ACL,
 * NNAPI) and each eager vendor that registered a mapping table (oneDNN, ACL,
 * cuDNN, MIOpen, Accelerate, ...). A block lists the vendor ops the backend
 * implements (DELEGATION_VENDOR_OP: the vendor op or API entry, the central
 * token or region it covers, the route and the dtypes), the tokens whose
 * table names no vendor op (DELEGATION_VENDOR_OP_UNNAMED), what the vendor
 * lacks (DELEGATION_REJECT), what a native kernel supplies
 * (DELEGATION_SUPPLY) and the tokens a lane composes (DELEGATION_COMPOSED).
 * The report ends with one DELEGATION_OPLIST_END line. It reads registration
 * data only and admits, probes and dispatches nothing. An error answers one
 * `"DELEGATION_OPLIST_ERROR &lt;what&gt;"` line. Computed on each call; the pointer is
 * thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* delegationVendorOpListReport();

/**
 * ADR-0141 Phase 2: evaluates `hash`'s KernelSpec row on the backend-free
 * reference lane (graph/reference/ReferenceLaneHarness.h) over `context`'s
 * own bound inputs/iArgs/tArgs/bArgs/dArgs and output NDArrays -- the SAME
 * graph::Context shape execCustomOp2 executes and the SAME central eager
 * entry (graph/kernelspec/EagerDispatch.h: describeEager/dispatchEager, the
 * one every eager platform helper uses) every caller answers to, never a
 * second op list or decode. On success, writes the reference lane's computed
 * bits directly into each of `context`'s already-shaped/dtype'd output
 * NDArrays (RefWholeLane and RefStreamedLane must bit-exact agree with each
 * other first) and returns "". Otherwise `context`'s outputs are left
 * unwritten and the return is one of: `"REJECTED:&lt;reason&gt;"` (the descriptor
 * hash does not resolve to a registered op), `"NO_PROGRAM"` (the row has no
 * central program -- a native-only row), `"REFERENCE_DECLINES:&lt;reason&gt;"`, `"CONTRACT_VIOLATION:&lt;what&gt;"`,
 * `"LANE_THREW:&lt;what&gt;"`, `"MODE_DIVERGENCE"` (the two reference lanes disagree
 * with each other), or `"REFERENCE_ERROR:&lt;what&gt;"` (registration or dispatch
 * itself threw). platform-tests' KernelSpecLaneRowParityTest uses this as
 * its EMIT/CENTRAL_TYPED_ADMISSION oracle in place of the native helper;
 * SUPPLY rows keep the native helper as their oracle. Never registered as a
 * production or coverage lane (same guarantee as kernelSpecCatalogReport's
 * REFERENCE_CELL section). The returned pointer is thread-local and valid
 * until the calling thread's next call.
 */
SD_LIB_EXPORT const char* evaluateOpOnReferenceLane(sd::Pointer *extraPointers, sd::LongType hash,
                                                    OpaqueContext *context);

/**
 * ADR-0141 leaf envelope: how far the declared tolerances of `hash`'s
 * approximate leaves (EXP, SIN, COS, ERF, ERFC) can move output `outputIndex`
 * of the row on the reference lane (graph/reference/LeafEnvelope.h). The row's
 * own expression graph is replayed on the reference interpreter once per
 * integer lattice displacement of those leaves; `envelope` receives, per output
 * element in C order, the largest distance any replay reaches from the
 * undisplaced result. `context` is bound exactly as for evaluateOpOnReferenceLane
 * (inputs, arguments and already-shaped output NDArrays) and `length` must equal
 * the output's element count. `laneEngine` names the registered lane under test
 * (only the leaves that lane composes are displaced); nullptr is the DELEGATE
 * reading, where every declared leaf counts.
 *
 * A RowGraph row held to its composite error envelope (a graph with a node
 * that is not linear that contracts, or whose row declares no other bound:
 * ReferenceLaneHarness.h rowUsesCompositeEnvelope) is answered with its
 * composite error envelope instead: per element, a radius propagated node by
 * node through the row's own graph around native's walk of it, which output
 * `outputIndex` of `context` then holds. It never declines; a node it cannot
 * bound returns `"COMPOSITE_ENVELOPE_REJECTS:&lt;node and reason&gt;"`, a failure to
 * surface, never a decline.
 *
 * Returns "" on success: `envelope` is written and `context`'s outputs hold the
 * undisplaced reference result. Otherwise `envelope` is left unwritten and the
 * return is `"ENVELOPE_DECLINES:&lt;reason&gt;"` (the envelope does not apply to this
 * call: no declared leaf, a row that is not a pointwise map, a leaf feeding a
 * decision, a displacement grid beyond the budget, a reference evaluation that
 * is not repeatable), the reference lane's own verdict for the evaluation
 * (`"NO_PROGRAM"`, `"REFERENCE_DECLINES:&lt;reason&gt;"`, `"CONTRACT_VIOLATION:&lt;what&gt;"`,
 * `"LANE_THREW:&lt;what&gt;"`, `"MODE_DIVERGENCE"`), `"REJECTED:&lt;reason&gt;"` (the hash
 * resolves to no registered op, or `context` is null) or `"REFERENCE_ERROR:&lt;what&gt;"`
 * (registration or evaluation threw, or the arguments violate the contract).
 * The returned pointer is thread-local and valid until the calling thread's
 * next call.
 */
SD_LIB_EXPORT const char* evaluateOpLeafEnvelopeOnReferenceLane(sd::Pointer *extraPointers, sd::LongType hash,
                                                                OpaqueContext *context, const char *laneEngine,
                                                                int outputIndex, double *envelope,
                                                                sd::LongType length);

/**
 * ADR-0203 section 9 ladder precision envelope of output `outputIndex` of
 * `hash`'s call (graph/reference/ReferenceLaneHarness.h
 * precisionEnvelopeOfEagerCall): per element in C order, `centre` and `radius`
 * such that the exact real value of the row's program over the call's operands,
 * and native's own reading of it in the call's types, both lie within the
 * radius of the centre. A RowGraph row is walked through its composite error
 * envelope with the EXACT evaluator; a row whose program is a MAP over its
 * expression body is walked per element with each node's rounding in the MAP's
 * compute type and the store's in the output storage. `*centreIsNativeWalk`
 * receives 1 when the centre is native's RowGraph walk (the radius bounds a
 * faithful evaluation's distance from that walk) and 0 for the body walk (the
 * radius bounds |native - exact| directly). A radius with its sign bit set
 * marks an ADR-0141 case-(3) element. `context` is bound exactly as for
 * evaluateOpOnReferenceLane (inputs, arguments and already-shaped outputs) and
 * `length` must equal the output's element count; nothing is written to the
 * outputs. Read by NativeDeclarableDtypeSweepTest's ladder only.
 *
 * Returns "" on success. Otherwise `centre` and `radius` are left unwritten and
 * the return is `"PRECISION_ENVELOPE_DECLINES:&lt;why&gt;"` (a row with no body and no
 * RowGraph, a node with no rule, a perturbed value reaching an undetermined
 * decision, ...: the ladder keeps its own comparison), `"CONTRACT_VIOLATION:&lt;what&gt;"`,
 * `"REJECTED:&lt;reason&gt;"` (the hash resolves to no registered op, or `context` is
 * null) or `"REFERENCE_ERROR:&lt;what&gt;"` (registration or evaluation threw, or the
 * arguments violate the contract). The returned pointer is thread-local and
 * valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* evaluateOpPrecisionEnvelopeOnReferenceLane(sd::Pointer *extraPointers, sd::LongType hash,
                                                                     OpaqueContext *context, int outputIndex,
                                                                     double *centre, double *radius,
                                                                     int *centreIsNativeWalk, sd::LongType length);

/**
 * ADR-0151 section 3: enable or disable the native op-coverage execution ledger.
 * Off by default and costs one relaxed atomic load when off. A JUnit extension
 * enables this once recording is configured (ND4J_COVERAGE_DIR / nd4j.coverage.dir)
 * and drains it per test via opCoverageLedgerDrainJson().
 */
SD_LIB_EXPORT void opCoverageLedgerSetEnabled(bool enabled);

/** Whether the op-coverage execution ledger is currently recording. */
SD_LIB_EXPORT bool opCoverageLedgerIsEnabled();

/**
 * Drains the accumulated op-coverage execution ledger (every native op and
 * compiled-lane segment execution recorded since the last drain) as a
 * dl4j.op-coverage.ledger `cells` JSON array, and clears it. The pointer is
 * thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* opCoverageLedgerDrainJson();

/**
 * Records one legacy-op execution reached directly through the NativeOps
 * exec* JNI entry points (Java legacy Op/ScalarOp/BroadcastOp/ReduceOp/
 * IndexAccumulation/Variance/RandomOp dispatch), never through
 * DeclarableOp::execute() -- that path is recorded automatically and must
 * not be double-counted here. `familyCode` is a sd::graph::LegacyOpTypeCode
 * value the Java-side caller resolves from Op.Type; `dtypeValue` is the
 * sd::DataType ordinal (DataType#toInt() on the Java side). No-op when the
 * ledger is disabled, or when (familyCode, opNum) names no census identity.
 */
SD_LIB_EXPORT void opCoverageLedgerRecordLegacy(int familyCode, int opNum, int dtypeValue, bool failed,
                                                 const char* failureMessage);

/**
 * Round-trips every registered graph backend's own display name back through
 * the ledger's lane-name resolver. Empty when every registered backend
 * resolves to the lane it registered under; otherwise one description per
 * mismatch, newline-joined. Used by OpCoverageLedgerTest to assert the
 * lane-name mapping is total over this artifact's registered backends.
 */
SD_LIB_EXPORT const char* opCoverageLedgerLaneAudit();

/**
 * Clear all diagnostic state (ring buffer, stats, snapshots).
 */
SD_LIB_EXPORT void dspDiagClear();

/**
 * Get total diagnostic step count.
 */
SD_LIB_EXPORT int dspDiagGetStepCount();

/**
 * Get total event count across all categories.
 */
SD_LIB_EXPORT long long dspDiagGetTotalEventCount();

/**
 * Get event count for a specific category by index.
 */
SD_LIB_EXPORT long long dspDiagGetCategoryEventCount(int categoryIndex);

/**
 * Validate plan outputs after execution. Checks each output for NaN, Inf, all-zeros, or null.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param flagsOut    int array of size numRequestedOutputs, filled with DSP_VALIDATE_* bitmask per output
 * @return number of outputs with validation issues
 */
SD_LIB_EXPORT int dspValidateOutputs(sd::Pointer planHandle, int* flagsOut);

/**
 * Detect stale outputs by comparing current outputs against previous step norms.
 *
 * @param planHandle  Handle from compileDynamicShapePlan()
 * @param prevNorms   float array of size numRequestedOutputs (updated in-place with current norms)
 * @param staleOut    bool array of size numRequestedOutputs, set to true for stale outputs
 * @param epsilon     threshold below which norm difference is considered stale
 * @return number of stale outputs detected
 */
SD_LIB_EXPORT int dspDetectStaleOutputs(sd::Pointer planHandle, float* prevNorms, bool* staleOut, float epsilon);

// =============================================================================
// DSP Freeze Config
// =============================================================================

SD_LIB_EXPORT void setDspFreezeMergeSegments(bool enable);
SD_LIB_EXPORT void setDspFreezeRecompile(bool enable);
SD_LIB_EXPORT bool getDspFreezeMergeSegments();
SD_LIB_EXPORT bool getDspFreezeRecompile();

// =============================================================================
// autoregressive_decode speculative multi-row commit (default ON; ADR 0122)
// =============================================================================

/**
 * Process-wide sd::Environment setting (dsp().mtpMultiRowCommit()) consumed by every
 * autoregressive_decode call. Default ON; initial value from SD_MTP_MULTI_ROW_COMMIT, where
 * "0" / "false" / "OFF" / "no" is the explicit single-row (scalar-plan) commit switch.
 */
SD_LIB_EXPORT void setMtpMultiRowCommit(bool enable);
SD_LIB_EXPORT bool getMtpMultiRowCommit();

// =============================================================================
// Per-Segment Summary
// =============================================================================

/**
 * Get segments summary as JSON.
 */
SD_LIB_EXPORT const char* getPlanSegmentsSummaryJson(sd::Pointer planHandle);

// =============================================================================
// Staging Buffer Introspection
// =============================================================================

/**
 * Number of staging buffers allocated for variable ext inputs.
 */
SD_LIB_EXPORT int getPlanNumStagingBuffers(sd::Pointer planHandle);

/**
 * Device address of the staging buffer for ext[extIdx] in the table of the device whose
 * segment staged last, or 0. Staging is owned per CUDA device; use
 * getPlanStagingBufferAddressOnDevice for a specific device.
 */
SD_LIB_EXPORT long long getPlanStagingBufferAddress(sd::Pointer planHandle, int extIdx);

/**
 * Device address of the staging buffer for ext[extIdx] on CUDA device deviceId, or 0 if
 * that device holds none. deviceId &lt; 0 means the calling thread's current device.
 */
SD_LIB_EXPORT long long getPlanStagingBufferAddressOnDevice(sd::Pointer planHandle, int extIdx, int deviceId);

/**
 * Device address the CUDA graph reads from for ext[extIdx].
 */
SD_LIB_EXPORT long long getPlanEffectiveExternalAddress(sd::Pointer planHandle, int extIdx);

/**
 * Device address of the last externalArrays[extIdx] passed to execute/executeSteadyState.
 */
SD_LIB_EXPORT long long getPlanLastExternalInputAddress(sd::Pointer planHandle, int extIdx);

/**
 * Get the staging buffer as an OpaqueNDArray for ext[extIdx].
 * Returns null if no staging buffer exists.
 */
SD_LIB_EXPORT OpaqueNDArray getPlanStagingBufferArray(sd::Pointer planHandle, int extIdx);

/**
 * Atomically copy staging buffer content for ext[extIdx] into dstBuffer.
 * This avoids the stale-pointer race of extracting specialBuffer() then copying separately.
 * Returns: 0 = success, -1 = no plan, -2 = no staging buffer, -3 = copy failed.
 */
SD_LIB_EXPORT int copyPlanStagingToBuffer(sd::Pointer planHandle, int extIdx, OpaqueDataBuffer* dstBuffer);

// =============================================================================
// Slot Output Introspection
// =============================================================================

/**
 * Get a slot's output array as OpaqueNDArray, borrowed from the plan.
 * Null when the slot is empty, holds a caller's input array (an identity of an
 * external input), or holds a plan view over a caller's input: the caller may
 * have deleted that array or its storage since the execute.
 */
SD_LIB_EXPORT OpaqueNDArray getPlanSlotOutputArray(sd::Pointer planHandle, int slotIdx);

/**
 * What getPlanSlotOutputArray returns for a slot, and why: 0 = the slot is empty,
 * 1 = it is readable, 2 = it holds a value that is withheld (a caller's input array
 * or a plan view over a caller's input), -1 = invalid handle or slot. Lets a reader
 * tell a populated slot that borrows caller storage from an empty one.
 */
SD_LIB_EXPORT int getPlanSlotOutputDisposition(sd::Pointer planHandle, int slotIdx);

/**
 * Bytes of the arrays the plan itself allocated (slot intermediates, staging,
 * migration and delivery copies). Workspaces and compiled artifacts are not
 * included. Counts owners only, so it is safe between calls, when a slot may
 * still reference a caller's input that the caller has freed.
 */
SD_LIB_EXPORT sd::LongType getPlanOwnedArrayBytes(sd::Pointer planHandle);

/**
 * Get the total number of output slots.
 */
SD_LIB_EXPORT int getTotalPlanOutputSlots(sd::Pointer planHandle);

/**
 * Device bytes the plan retains (NativeDynamicShapePlan::estimatedOwnedBytes): owned
 * intermediates, staging, compiled artifacts and workspaces, each buffer once, callers'
 * inputs excluded. Safe between executes. 0 for a null handle.
 */
SD_LIB_EXPORT long long getPlanEstimatedOwnedBytes(sd::Pointer planHandle);

/**
 * Get the monotonic write-generation counter for a slot.
 */
SD_LIB_EXPORT int getPlanSlotGeneration(sd::Pointer planHandle, int slotIdx);

// =============================================================================
// Replay Mode & Arg Generation
// =============================================================================

/**
 * Dispatch mode (not execution phase): 0=NONE, 1=MONOLITHIC, 2=COMPOSITE,
 * 3=SLOT_BY_SLOT, 4=FROZEN_CONSTANT, 5=DIRECT_COMPILED.
 */
SD_LIB_EXPORT int getPlanSegmentReplayMode(sd::Pointer planHandle, int segIdx);

/**
 * Number of GAP units in the segment's composite replay schedule (0 without one).
 */
SD_LIB_EXPORT int getPlanSegmentGapUnitCount(sd::Pointer planHandle, int segIdx);

/**
 * Number of TRITON_ISLAND units in the segment's composite replay schedule (0 without one).
 */
SD_LIB_EXPORT int getPlanSegmentIslandUnitCount(sd::Pointer planHandle, int segIdx);

/**
 * Number of slots covered by the GAP units of the segment's composite replay schedule.
 */
SD_LIB_EXPORT int getPlanSegmentGapSlotCount(sd::Pointer planHandle, int segIdx);

/**
 * Whether an island's replay handle (its merged group's handle, for a merged island) is ready:
 * 1=ready, 0=not ready or missing, -1=invalid segment or island index.
 */
SD_LIB_EXPORT int getPlanSegmentIslandHandleReady(sd::Pointer planHandle, int segIdx, int islandIdx);

/**
 * Whether the segment's monolithic replay handle is ready: 1=ready, 0=not ready, -1=invalid.
 */
SD_LIB_EXPORT int getPlanSegmentMonolithicHandleReady(sd::Pointer planHandle, int segIdx);

/**
 * Current arg generation counter for a segment.
 */
SD_LIB_EXPORT long long getPlanSegmentArgGeneration(sd::Pointer planHandle, int segIdx);

/**
 * Arg generation captured when CUDA graph was recorded.
 */
SD_LIB_EXPORT long long getPlanSegmentCapturedArgGeneration(sd::Pointer planHandle, int segIdx);

/**
 * Whether a segment needs arg table refresh before replay.
 */
SD_LIB_EXPORT int getPlanSegmentNeedsArgRefresh(sd::Pointer planHandle, int segIdx);

/**
 * Hash key of captured input addresses for a segment.
 */
SD_LIB_EXPORT long long getPlanSegmentCapturedInputAddrKey(sd::Pointer planHandle, int segIdx);

// =============================================================================
// Per-Execution Stats
// =============================================================================

SD_LIB_EXPORT int getLastExecSegmentsWarmup(sd::Pointer planHandle);
SD_LIB_EXPORT int getLastExecSegmentsCaptured(sd::Pointer planHandle);
SD_LIB_EXPORT int getLastExecSegmentsReplayed(sd::Pointer planHandle);
SD_LIB_EXPORT int getLastExecSegmentsSlotBySlot(sd::Pointer planHandle);
SD_LIB_EXPORT int getLastExecSegmentsFailed(sd::Pointer planHandle);
SD_LIB_EXPORT int getLastExecSegmentsTotal(sd::Pointer planHandle);
SD_LIB_EXPORT int getLastExecSyncLevel(sd::Pointer planHandle);
SD_LIB_EXPORT int getLastExecStreamSyncCount(sd::Pointer planHandle);
SD_LIB_EXPORT int getLastExecConsecutiveUnchangedCount(sd::Pointer planHandle);

// =============================================================================
// Cross-Stream Testing API
// =============================================================================

SD_LIB_EXPORT sd::Pointer dspCreateTestStream();
SD_LIB_EXPORT void dspDestroyTestStream(sd::Pointer streamPtr);
SD_LIB_EXPORT int dspWriteDeviceBufferOnDefaultStream(sd::Pointer planHandle, int extIdx, sd::Pointer srcHost, long long numBytes);
SD_LIB_EXPORT int dspWriteDeviceBufferOnExplicitStream(sd::Pointer planHandle, int extIdx, sd::Pointer srcHost, long long numBytes, sd::Pointer streamPtr);
SD_LIB_EXPORT int dspSyncStream(sd::Pointer streamPtr);
SD_LIB_EXPORT int dspIsExtInputDeviceAuthoritative(sd::Pointer planHandle, int extIdx);
SD_LIB_EXPORT sd::Pointer dspGetExecutionStream(sd::Pointer planHandle);
SD_LIB_EXPORT sd::Pointer dspGetDefaultStream();

// =============================================================================
// NCCL Collective Communication Operations
// =============================================================================

/**
 * Initialize an NCCL communicator for a group of GPUs.
 *
 * @param numRanks   Number of ranks (GPUs) in the communicator
 * @param rankId     This process's rank (0-indexed)
 * @param deviceId   CUDA device ID for this rank
 * @return Opaque pointer to the NCCL communicator, or nullptr on failure
 */
SD_LIB_EXPORT sd::Pointer ncclCommInit(int numRanks, int rankId, int deviceId);

/**
 * Initialize an NCCL communicator from a unique ID (for multi-process).
 *
 * @param numRanks   Number of ranks
 * @param rankId     This process's rank
 * @param uniqueId   Pointer to an ncclUniqueId (128 bytes)
 * @return Opaque pointer to the NCCL communicator
 */
SD_LIB_EXPORT sd::Pointer ncclCommInitWithId(int numRanks, int rankId, sd::Pointer uniqueId);

/**
 * Generate a unique NCCL ID for multi-process initialization.
 *
 * @return Pointer to a newly allocated ncclUniqueId (caller must free)
 */
SD_LIB_EXPORT sd::Pointer ncclGetUniqueId();

/**
 * Destroy an NCCL communicator and release resources.
 *
 * @param commHandle Handle from ncclCommInit
 */
SD_LIB_EXPORT void ncclCommDestroy(sd::Pointer commHandle);

/**
 * AllReduce: sum all tensors across ranks, result available on all ranks.
 *
 * @param commHandle   NCCL communicator handle
 * @param sendBuf      Send buffer (OpaqueDataBuffer*)
 * @param recvBuf      Receive buffer (OpaqueDataBuffer*), can be same as sendBuf for in-place
 * @param numElements  Number of elements
 * @param dataType     NCCL datatype code, NOT an sd::DataType ordinal (the codes
 *                     NcclCommunicator writes): 1 HALF, 2 INT8, 3 INT32,
 *                     5 FLOAT, 6 UINT8, 7 DOUBLE, 9 INT64, 16 BFLOAT16. The
 *                     same codes apply to every ncclDo* entry point.
 * @param reduceOp     Reduction operation (0=SUM, 1=PROD, 2=MAX, 3=MIN, 4=AVG)
 * @param stream       CUDA stream pointer (nullptr for default stream)
 * @return 0 on success, non-zero on failure
 */
SD_LIB_EXPORT int ncclDoAllReduce(sd::Pointer commHandle,
                                   sd::Pointer sendBuf, sd::Pointer recvBuf,
                                   sd::LongType numElements, int dataType,
                                   int reduceOp, sd::Pointer stream);

/**
 * AllGather: gather data from all ranks, result available on all ranks.
 *
 * @param commHandle   NCCL communicator handle
 * @param sendBuf      Send buffer (this rank's data)
 * @param recvBuf      Receive buffer (must hold numRanks * sendCount elements)
 * @param sendCount    Number of elements per rank
 * @param dataType     Data type ordinal
 * @param stream       CUDA stream pointer
 * @return 0 on success, non-zero on failure
 */
SD_LIB_EXPORT int ncclDoAllGather(sd::Pointer commHandle,
                                   sd::Pointer sendBuf, sd::Pointer recvBuf,
                                   sd::LongType sendCount, int dataType,
                                   sd::Pointer stream);

/**
 * ReduceScatter: reduce then scatter result across ranks.
 *
 * @param commHandle   NCCL communicator handle
 * @param sendBuf      Send buffer (full data)
 * @param recvBuf      Receive buffer (this rank's shard)
 * @param recvCount    Number of elements per rank after scatter
 * @param dataType     Data type ordinal
 * @param reduceOp     Reduction operation
 * @param stream       CUDA stream pointer
 * @return 0 on success, non-zero on failure
 */
SD_LIB_EXPORT int ncclDoReduceScatter(sd::Pointer commHandle,
                                       sd::Pointer sendBuf, sd::Pointer recvBuf,
                                       sd::LongType recvCount, int dataType,
                                       int reduceOp, sd::Pointer stream);

/**
 * Send data to a specific peer rank.
 *
 * @param commHandle   NCCL communicator handle
 * @param sendBuf      Send buffer
 * @param numElements  Number of elements to send
 * @param dataType     Data type ordinal
 * @param peerRank     Destination rank
 * @param stream       CUDA stream pointer
 * @return 0 on success, non-zero on failure
 */
SD_LIB_EXPORT int ncclDoSend(sd::Pointer commHandle,
                              sd::Pointer sendBuf, sd::LongType numElements,
                              int dataType, int peerRank, sd::Pointer stream);

/**
 * Receive data from a specific peer rank.
 *
 * @param commHandle   NCCL communicator handle
 * @param recvBuf      Receive buffer
 * @param numElements  Number of elements to receive
 * @param dataType     Data type ordinal
 * @param peerRank     Source rank
 * @param stream       CUDA stream pointer
 * @return 0 on success, non-zero on failure
 */
SD_LIB_EXPORT int ncclDoRecv(sd::Pointer commHandle,
                              sd::Pointer recvBuf, sd::LongType numElements,
                              int dataType, int peerRank, sd::Pointer stream);

/**
 * Begin a group of NCCL operations (for fusing multiple collectives).
 * @return 0 on success
 */
SD_LIB_EXPORT int ncclGroupStart();

/**
 * End a group of NCCL operations.
 * @return 0 on success
 */
SD_LIB_EXPORT int ncclGroupEnd();

// ========================
// Plan Cache Shutdown Guard
// ========================

/**
 * Mark the native plan cache subsystem as shutting down.
 * When set, unpinPlan() and evictIfOverBudgetLocked() skip plan deletion
 * entirely — the OS reclaims all memory on process exit.
 *
 * This prevents SIGSEGV from CUDA API calls (cudaStreamDestroy, cudaFree,
 * cudaGraphExecDestroy) racing with JVM shutdown tearing down the CUDA context.
 *
 * Must be called from the JVM shutdown hook BEFORE DeallocatorService shutdown.
 *
 * @param inProgress true to mark shutdown in progress, false otherwise
 */
SD_LIB_EXPORT void setPlanCacheShutdownInProgress(bool inProgress);

// ========================
// Buffer Coloring Introspection
// ========================

/** Whether buffer coloring is currently applied on this plan. */
SD_LIB_EXPORT bool getPlanBufferColoringApplied(sd::Pointer planHandle);

/** Number of colors assigned by coloring (0 if not computed). */
SD_LIB_EXPORT int getPlanBufferColoringNumColors(sd::Pointer planHandle);

/** Estimated bytes saved by coloring. */
SD_LIB_EXPORT sd::LongType getPlanBufferColoringBytesSaved(sd::Pointer planHandle);

/** Color assigned to a specific slot (-1 if uncolored). */
SD_LIB_EXPORT int getPlanSlotColor(sd::Pointer planHandle, int slotIdx);

// ========================
// Buffer Pool Introspection
// ========================

/** Total bytes currently pooled on the given device. */
SD_LIB_EXPORT sd::LongType getBufferPoolPooledBytes(int deviceId);

/** Number of buffers currently in the pool on the given device. */
SD_LIB_EXPORT int getBufferPoolPooledCount(int deviceId);

/** Lifetime acquire count on the given device. */
SD_LIB_EXPORT sd::LongType getBufferPoolTotalAcquired(int deviceId);

/** Lifetime reuse count (acquires satisfied from pool) on the given device. */
SD_LIB_EXPORT sd::LongType getBufferPoolTotalReused(int deviceId);

// ========================
// Sync-free Buffer Fingerprint Ring
// ========================

/**
 * Drain the fingerprint ring: D2H copy device→host (synchronous, call ONLY
 * after the decode loop, never during capture/replay).
 * No-op if BUF_FP_RING env not set or ring already drained.
 */
SD_LIB_EXPORT void drainPlanFingerprintRing(sd::Pointer planHandle);

/**
 * Return JSON string describing per-step XOR fingerprints of all tracked
 * buffers. Call after drainPlanFingerprintRing(). Returns "null" if not
 * enabled or not drained.
 */
SD_LIB_EXPORT const char* getPlanFingerprintJson(sd::Pointer planHandle);

// ========================
// Meta-Emitter Side Loader (ADR-0141 extension)
// ========================

/**
 * Loads a JSON kernel-spec bundle into KernelSpecRegistry (and OpRegistrator for brand-new ops).
 * Returns "" on success, or an error message on validation/parse failure (atomic: no partial mutation).
 * The returned pointer is thread-local and valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* loadCustomKernelSpecsFromJson(const char* json, const char* sourceHint);

/**
 * Reads a JSON kernel-spec bundle file from disk and loads it atomically.
 * Returns "" on success, or an error message on failure.
 */
SD_LIB_EXPORT const char* loadCustomKernelSpecsFromFile(const char* path);

/**
 * Unloads a previously loaded side-loaded bundle by bundleId, restoring any overridden in-tree
 * specs back to their built-in definitions. Returns "" on success, or an error message.
 */
SD_LIB_EXPORT const char* unloadCustomKernelSpecBundle(const char* bundleId);

/**
 * Unloads all side-loaded kernel-spec bundles and restores all in-tree defaults.
 */
SD_LIB_EXPORT void resetCustomKernelSpecs();

/**
 * Returns a human-readable summary of active side-loaded kernel-spec bundles, overrides,
 * generation, and content digest.
 */
SD_LIB_EXPORT const char* describeSideLoadedKernelSpecs();

// =============================================================================
// SSD / Tiered Mixture-of-Experts Streaming Store
// =============================================================================

/**
 * Create and register a native ExpertStreamStore for NVMe SSD / 3-tier / 2-tier
 * Mixture-of-Experts weight streaming. Returns a positive storeId handle, or 0 on failure.
 */
SD_LIB_EXPORT sd::LongType createExpertStreamStore(
    int tierMode,
    sd::LongType deviceCacheBytes,
    sd::LongType hostCacheBytes,
    sd::LongType memoryFloorBytes,
    bool useIoUring,
    bool useODirect,
    bool apstKeepAlive,
    const char* mirrorDir,
    int mirrorHeadPpm,
    int mirrorMinExperts,
    const char* histogramPath,
    bool autoHistogram,
    sd::LongType autoHistogramFlushTokens,
    bool carEnabled,
    float carTau0,
    float carTau,
    int carMaxTokens,
    int deviceId);

/**
 * Register a routed MoE layer's file-backed shard descriptors before finalizeExpertStreamStore().
 * Returns 0 on success, non-zero on failure.
 */
SD_LIB_EXPORT int registerExpertStreamLayer(
    sd::LongType storeId,
    int layerIdx,
    int numExperts,
    int topK,
    sd::LongType dIn,
    sd::LongType hExp,
    bool fusedGateUp,
    const char* gateShardPath,
    sd::LongType gateBaseOffset,
    sd::LongType gateExpertStride,
    sd::LongType gatePieceBytes,
    sd::LongType gateRows,
    sd::LongType gateRowBytes,
    int gateQuantType,
    int gateDataType,
    const char* upShardPath,
    sd::LongType upBaseOffset,
    sd::LongType upExpertStride,
    sd::LongType upPieceBytes,
    sd::LongType upRows,
    sd::LongType upRowBytes,
    int upQuantType,
    int upDataType,
    const char* downShardPath,
    sd::LongType downBaseOffset,
    sd::LongType downExpertStride,
    sd::LongType downPieceBytes,
    sd::LongType downRows,
    sd::LongType downRowBytes,
    int downQuantType,
    int downDataType);

/**
 * Allocate device/host slot pools, open shard/mirror FDs, start io_uring rings,
 * and seed from histogram if configured. Returns 0 on success, non-zero on failure.
 */
SD_LIB_EXPORT int finalizeExpertStreamStore(sd::LongType storeId);

/**
 * Submit non-blocking speculative prefetch of predicted experts for layerIdx.
 * Returns number of prefetch jobs submitted.
 */
SD_LIB_EXPORT int prefetchExpertStreamLayer(
    sd::LongType storeId, int layerIdx, const int* expertIds, int count, int maxLoads);

/**
 * Seed resident caches from an expert frequency histogram file. Returns count of experts loaded.
 */
SD_LIB_EXPORT int seedExpertStreamHistogram(sd::LongType storeId, const char* histogramPath);

/**
 * Atomically EMA-blend and save the live decode route histogram. Returns 0 on success.
 */
SD_LIB_EXPORT int saveExpertStreamHistogram(sd::LongType storeId, const char* histogramPath);

/**
 * Dynamically release up to bytesToRelease of unleased Tier-0 slots under memory pressure.
 * Returns actual bytes released.
 */
SD_LIB_EXPORT sd::LongType releaseExpertStreamBytes(sd::LongType storeId, sd::LongType bytesToRelease);

/**
 * Restore previously released Tier-0 capacity back to the configured grant.
 */
SD_LIB_EXPORT void restoreExpertStreamCapacity(sd::LongType storeId);

/**
 * Update decode-only bounded Cache-Aware Routing (CAR) parameters at runtime.
 */
SD_LIB_EXPORT void setExpertStreamCarConfig(
    sd::LongType storeId, bool enabled, float tau0, float tau, int maxTokens);

/**
 * Restrict active token rows processed by moe_stream_ffn to [0, maxTokens) (<= 0 clears).
 * Allows fixed-chunk padded prefill plans to skip trailing pad tokens without recompilation.
 */
SD_LIB_EXPORT void setExpertStreamActiveTokenLimit(sd::LongType storeId, int maxTokens);

/**
 * Return a thread-local JSON snapshot of ExpertStreamStore telemetry counters and tier config.
 */
SD_LIB_EXPORT const char* getExpertStreamStoreStatsJson(sd::LongType storeId);

/**
 * Unregister and destroy an ExpertStreamStore (flushing auto-histogram if enabled).
 */
SD_LIB_EXPORT void destroyExpertStreamStore(sd::LongType storeId);

#endif // NATIVEOPSDSP_H
