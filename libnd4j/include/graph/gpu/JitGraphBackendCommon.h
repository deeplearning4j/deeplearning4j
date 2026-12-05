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
// Shared module / launch / cache plumbing of the two CUDA text lanes (NVRTC,
// PTX). Neither lane decides what a slot runs: kernelspec::dispatchSlot (the
// one row dispatcher, RowDispatch.h) picks the program, and the lanes only
// translate its primitives and tensor I/O. This file holds what both lanes'
// backends share once the dispatcher has emitted a module: the dispatches of a
// segment, the compiled module's stage kernels and arguments, the device
// profile, the cache key, and the stage-by-stage launch.
//

#ifndef LIBND4J_JIT_GRAPH_BACKEND_COMMON_H
#define LIBND4J_JIT_GRAPH_BACKEND_COMMON_H

#ifdef SD_CUDA

#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <graph/gpu/GpuRuntimeStateBinding.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/StageLaunchSchedule.h>

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

// ─── Generated-kernel ABI (NVRTC and PTX share it) ──────────────────────────
//
// The central dispatcher opens one kernel per program stage
// (kernelspec::KernelStages, beginKernel / endKernel). Every stage kernel of a
// module takes, in this order:
//   one pointer per DispatchKernel input, then per DispatchKernel output,
//   one pointer per scratch buffer the stage binds (KernelStage::scratch),
//   one JitDims per DispatchKernel input, then per output: the argument's
//   element strides in logical axis order (axis 0 first).
// JitDims is { long long v[JIT_MAX_RANK]; }. Shapes and the stage's row count
// are baked into the kernel text by the central templates; strides are read
// at run time, so one module serves every view layout of the shapes it bakes.
// A stage with lanes == 0 grid-strides over its rows (one position each); a
// stage with lanes > 0 runs one row per block of `lanes` threads.
constexpr int JIT_MAX_RANK = 8;
// Conservative kernel parameter space (the pre-Volta/pre-12.1 limit).
constexpr size_t JIT_MAX_KERNEL_PARAM_BYTES = 4096;
// The most threads one block of a lanes > 0 stage may hold. This runs at
// module-text admission time (NvrtcKernelExprLane.h / PtxKernelExprLane.h's
// beginKernel), before a specific device is chosen -- the lane emits
// device-agnostic CUDA C / PTX text that NVRTC/ptxas compiles per device
// afterward -- so it is deliberately the engine-wide, device-blind value,
// defined AS kernelspec::StageLaunchSchedule.h's kStageLaunchFallbackMaxLanes
// (no second literal to drift). The device-resolved bound is enforced at
// compile time: both lanes' compile paths (NvrtcGraphBackend.cu /
// PtxGraphBackend.cu) refuse, through
// kernelspec::stageLanesExceedDeviceLimit(stage.lanes, device), to build a
// module whose lanes > 0 stage folds a row over more cooperating lanes than
// the target device's own maxWorkgroupSize holds -- so the launch path
// (JitGraphBackendCommon.cu's jitExecuteSegment, block = stage.lanes) can
// never submit one.
constexpr int JIT_MAX_STAGE_LANES = kernelspec::kStageLaunchFallbackMaxLanes;

// Kernel parameter bytes of one stage kernel: a pointer per tensor argument
// and per scratch buffer, a JitDims per tensor argument.
size_t jitKernelParamBytes(size_t tensorArguments, size_t scratchArguments);

// ─── Compiled modules ───────────────────────────────────────────────────────

// One stage kernel of a compiled module, in launch order.
struct JitStageKernel {
  void* function = nullptr;
  std::string entry;
  kernelspec::KernelStage stage;
};

// The scratch buffers one launch stream binds, one per KernelStages::scratch
// entry. Prepared outside capture. Direct submissions have their own bounded
// completion token; captured submissions are retired by every graph owner.
struct JitScratchSet {
  void* stream = nullptr;
  int deviceId = -1;
  std::vector<void*> buffers;
  void* directUseCompletion = nullptr;  // cudaEvent_t, never recorded under capture
  bool directUseRecorded = false;
  // A stage was submitted but its completion could not be published: nothing orders a free after
  // it, so retirement keeps these buffers out of the pool instead of host-waiting.
  bool directUseUnordered = false;
};

// Opaque aggregate whose ownership follows the module's cache + capture refs.
struct JitScratchOwner;

struct JitCompiledKernel {
  void* gpuModule = nullptr;
  // The launch list (jitStageLaunchList): every stage kernel in kernelspec::stageLaunchOrder, a kernel a stage
  // loop repeats once per round, each entry sharing that kernel's one function handle.
  std::vector<JitStageKernel> stages;
  // Compilation context needed to reproduce the exact semantic fingerprint
  // at execution, including unmaterialized fused and control-flow bindings.
  int totalSlots = 0;
  LongType bindingFingerprint = 0;

  // One kernel argument: the plan binding it reads or writes (the
  // SlotOperand::id the dispatcher wired: >= 0 an output slot, < 0 external
  // input -(id + 1)), and the dtype and logical shape the module bakes for it.
  // A RUNTIME_STATE argument has no plan binding. It names the module member
  // that declares it and its ordinal in that member's RowDispatch::runtimeState
  // (DispatchKernel::runtimeStateSources), rather than treating every state
  // operand as the generator. Generator device storage is leased per execution through
  // GpuRuntimeStateLaunch; per-call scalar storage is updated by the shared
  // runtime-value channel, independently of pointer-generation refresh.
  // A STATUS_RECORD argument (statusRecord) has no plan binding either: it is
  // the launching device's kernel status record (execution/KernelStatusRecord.h),
  // bound at launch to kernelStatusDeviceWords of the current device's default
  // LaunchContext.
  struct ArgMapping {
    int slotIndex = 0;
    bool isOutput = false;
    int runtimeMember = -1;
    int runtimeStateIndex = -1;
    bool rangeShapeTable = false;
    bool statusRecord = false;
    DataType dtype = DataType::UNKNOWN;
    // The live array dtype when the kernel reads this argument as a storage
    // view (kernelspec::SlotOperand::liveType; dtype is then the equal-width
    // integer view). UNKNOWN when the argument is not a view. Check a live
    // array with kernelspec::operandBindsLive, never `!=` against dtype.
    DataType liveType = DataType::UNKNOWN;
    std::vector<LongType> shape;
    std::vector<LongType> runtimeStrides;
  };
  // DispatchKernel inputs, then outputs.
  std::vector<ArgMapping> argMap;
  // What the module text bakes of each argument's logical extents, rows in argMap order (ADR-0194
  // R4, ruling 62cfec07 Q3): the lane's record, every() until the lane's emitted-text audit proves a
  // smaller set. Strides are JitDims runtime arguments, so only kExtent bits are read here. The
  // binding fingerprint and execute's shape check project through it (canonicalExtent).
  BakedExtentDeclaration baked;
  // argMap's plan bindings, one per row (kNoPlanBinding for a runtime-state or status-record
  // argument): the rowBindings of bindingBakes.
  std::vector<int> bakedRowBindings() const;
  std::vector<kernelspec::KernelScratch> scratch;
  JitScratchOwner* scratchOwner = nullptr;
  // ADR-0144/G1: the `scratch` index and byte offset of a compaction
  // dispatch's true-count element (kernelspec::compactionTotalScratch),
  // recorded by jitRecordCompactionTotalScratch -- -1 scratch index means
  // this kernel is not a (single-member) compaction dispatch, or its
  // CompactionTotalScratch was not valid.  Mirrors TritonGraphBackend.h's
  // own compactionTotalScratch/compactionTotalByteOffset fields exactly, so
  // NVRTC's and PTX's DynamicExtentCountReader implementations can locate
  // the same scratch element Triton's does, without a second recipe.
  int compactionTotalScratch = -1;
  size_t compactionTotalByteOffset = 0;
  // The RUNTIME_STATE binding of each module member (GpuRuntimeStateBinding.h),
  // indexed like the compiled members: runtime[m] is the dispatch of plan slot
  // startSlot + m, and its slot is -1 when that member declares no runtime
  // state. Empty when no member does. A range member's state is never a draw
  // (planDispatchRange keeps a stateful draw in its own dispatch), so at most
  // one member leases a generator. A member's slot supplies the plan-bound
  // runtimeRandomGenerator and the live runtimeIArgs its words resolve from.
  // DERIVED generators and scalar storage are released with the module.
  struct RuntimeMember {
    GpuRuntimeStateBinding binding;
    int slot = -1;
  };
  std::vector<RuntimeMember> runtime;
  // ADR-0194 R1: unified range SHAPE_TABLE device storage when the range
  // carries one (DispatchKernel::RuntimeStateSource::rangeShapeTable()).
  GpuRangeShapeTableBinding rangeShapeTable;
  std::vector<CompilationAuditEntry> audit;
  GpuArtifactEvidence evidence;
};

// Per-device cache key for JIT backends (NVRTC, PTX).
// GPU driver module handles (CUmodule) are bound to the device context on
// which they were loaded.  Sharing a handle across CUDA devices produces
// CUDA error 700 on cuLaunchKernel, so the key carries the device.
// The profile is part of module identity. The semantic binding fingerprint
// lives on the compiled entry and is checked at both compile reuse and
// execute, using that entry's full plan slot count. It is not a lookup key:
// execution must first find the compilation context to resolve fused values
// that have no live NDArray.
// segmentInstance is the live GraphSegment the module was compiled for, as in
// TritonGraphBackend's SegmentCacheKey. Slot indices and the shape key are
// plan-local, so without it two live plans with different ops at the same
// slot range, shape and dtypes would share one module, and one plan's
// teardown could not release its modules without touching another plan's.
struct JitSegmentCacheKey {
  int startSlot = 0;
  int endSlot = 0;
  LongType shapeKey = 0;
  std::string deviceProfileKey;
  int deviceId = -1;
  const void* segmentInstance = nullptr;
  bool operator==(const JitSegmentCacheKey& o) const {
    return startSlot == o.startSlot && endSlot == o.endSlot && shapeKey == o.shapeKey &&
           deviceProfileKey == o.deviceProfileKey && deviceId == o.deviceId &&
           segmentInstance == o.segmentInstance;
  }
};

struct JitSegmentCacheHash {
  size_t operator()(const JitSegmentCacheKey& k) const {
    size_t h = std::hash<int>()(k.startSlot);
    h ^= std::hash<int>()(k.endSlot) << 1;
    h ^= std::hash<LongType>()(k.shapeKey) << 2;
    h ^= std::hash<std::string>()(k.deviceProfileKey) << 3;
    h ^= std::hash<int>()(k.deviceId) << 4;
    h ^= std::hash<const void*>()(k.segmentInstance) << 5;
    return h;
  }
};

using JitKernelCache = std::unordered_map<JitSegmentCacheKey, JitCompiledKernel, JitSegmentCacheHash>;

// ─── Devices ────────────────────────────────────────────────────────────────

// The device the plan layer placed slots[slotIndex] on (targetDeviceId), else
// the current device; -1 when neither is known.
int jitSlotDevice(const NativeSlot* slots, int slotIndex);

// sm major * 10 + minor of `deviceId`, or 0 when it cannot be queried.
int jitSmVersion(int deviceId);

// The PTX ISA version the PTX lane's modules declare for an sm version
// (LLVM NVPTX getMinPTXVersionForSM).
const char* jitPtxIsaForSm(int smVersion);

// The capability profile of CUDA device `deviceId` for lane `engine`
// (kernelspec::kEngineNvrtc / kEnginePtx), built from that device's own
// properties (sm, PTX ISA, warp size, block and shared-memory limits, the
// fp16 / bf16 / fp8 and matrix-unit types its arch holds): empty with
// `profile` set, otherwise why the device has none. A host-side property
// query; never synchronizes. Registers nothing.
std::string jitDeviceProfile(const char* engine, int deviceId, kernelspec::DeviceProfile& profile);

// The lane's device enumeration: registers jitDeviceProfile of every CUDA
// ordinal with kernelspec::registerDeviceProfile, once per engine. Admission
// then reads the registered profile of each slot's device
// (kernelspec::findDeviceProfile, GraphBackend::slotDeviceProfile's default).
void jitRegisterDeviceProfiles(const char* engine);

// IEEE division/sqrt, no flush-to-zero, and no product-into-sum contraction
// (--fmad=false, matching native CUDA's NativeFmaPolicy::SEPARATE). Authored
// ExprOp materialization boundaries are also stated by the primitive
// translators' explicit rounded instructions. Every JIT lane that goes through NVRTC passes these
// options identically. The NVRTC lane itself and
// PtxLibmModule's separately-compiled libm wrapper module (graph/gpu/
// PtxLibmModule.h/.cu, whose body text the PTX lane splices into its own
// module ahead of the kernel entries -- no cuLink* API; one cuModuleLoadData
// loads both) both call this: divergent flags would make the inlined libdevice
// body differ between the two, breaking the libm module's bit-exactness
// argument, which rests entirely on reusing the NVRTC lane's own
// already-proven-bit-exact compile settings. Never enable fast-math here.
void jitAppendIeeeCompileOptions(std::vector<const char*>& options);

// sm_XX (never compute_XX, so a CUBIN target stays directly obtainable) for
// the current device, or "" when the compute-capability query fails. Shared
// by the NVRTC lane and PtxLibmModule, so both compile the same arch string.
std::string jitGetComputeArch();

// ─── Segments ───────────────────────────────────────────────────────────────

// The central dispatches of slots [start, end] (dispatchLaneSlot, LaneSegmentAdmission.h:
// the compile's live arrays and `request`'s recorded keyed-external values, on `device`,
// the description central admission read) and the member outputs the range publishes:
// every member output requested by the caller, read by a slot outside the range, or
// read by no slot at all. Empty, or why the segment has no program (a member the
// dispatcher answers NATIVE).
std::string jitDispatchSegment(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                               NativeSlot* slots, int start, int end, int totalSlots, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                               const int* requestedOutputSlotIndices, int numRequestedOutputs,
                               std::vector<kernelspec::RowDispatch>& members,
                               std::vector<LongType>& publishedOutputs);

// Resolves one binding's dtype even when its NDArray has not been allocated
// yet. compileSegment can run at plan-seal time (NativeDynamicShapePlan::
// compileAndSealSegments / precompilePlan), which is before the first
// value-bearing dispatch populates outputSlots_ -- at that point an output
// binding's live array is still null even though its dtype is already known
// (shape warmup, which always runs before any compile attempt, has already
// populated the producing slot's shapeCache.cachedOutputShapes). Prefers the
// live array's dtype when one exists; otherwise falls back to the producing
// slot's shape-cache dtype. A control-flow or identity producer has no
// shape-cache entry of its own and forwards a value unchanged, so its output
// resolves to the dtype of the value it forwards (Switch: data input 0;
// Merge: any alternative; Enter/Exit/NextIteration/LoopCond/identity: input
// 0). External inputs have no such fallback.
// numSlots is the plan's total slot count, needed for the metadata search at
// both compile and execute time. Zero explicitly disables that search.
bool jitResolveBindingDtype(int binding, NativeSlot* slots, int numSlots, NDArray** externalInputs,
                            int numExternalInputs, NDArray** outputSlots, int totalOutputSlots, DataType& outDtype);

// Deterministic fingerprint of everything the segment's module text bakes:
// every member's op identity and frozen arguments, the dtype and shape of
// every tensor a member reads or writes, and the device profile key.
// Computable from slots + arrays alone, so compileSegment and executeSegment
// both call it identically when validating a cached module. numSlots: see
// jitResolveBindingDtype.
// `bakedBy` (ADR-0194 R4): the compiled entry whose record (JitCompiledKernel::baked) projects
// each folded extent through canonicalExtent; null, or a record that is every(), folds every
// extent as itself -- the fingerprint as before R4, bit for bit.
LongType jitSegmentBindingFingerprint(NativeSlot* slots, int start, int end, NDArray** externalInputs,
                                      int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                      int numSlots, const std::string& deviceProfileKey,
                                      const std::vector<kernelspec::RowDispatch>* compilationContext = nullptr,
                                      const JitCompiledKernel* bakedBy = nullptr);

// The launch list of a loaded module: `kernels` (every stage kernel once, in declared order, function handles
// resolved) in kernelspec::stageLaunchOrder over the stage loops emission recorded (`loops`, each over kernel
// indices), a kernel a loop repeats appearing once per round. The one expansion Triton's stage launches use too.
// Empty, or why the loops are not properly nested ranges of the kernels.
// `declaredStages` is the program's declared stage count (JitSimtLane::plannedStageCount): the module must hold
// exactly one kernel per declared stage before expansion, so an emitter that wrote a loop body once per round fails
// here instead of being expanded again (90a44ca3's guard).
std::string jitStageLaunchList(const std::vector<JitStageKernel>& kernels,
                               const std::vector<kernelspec::KernelStageLoop>& loops, size_t declaredStages,
                               std::vector<JitStageKernel>& launchList);

// Records the dispatcher's kernel arguments and scratch on `kernel` (argMap,
// scratch). runtimeStateSources is the emitted DispatchKernel's (member,
// state) per RUNTIME_STATE input, in input order. Empty, or why the arguments
// do not fit the kernel ABI above.
std::string jitBindModuleArguments(JitCompiledKernel& kernel, const std::vector<kernelspec::SlotOperand>& inputs,
                                   const std::vector<kernelspec::SlotOperand>& outputs,
                                   const std::vector<kernelspec::KernelScratch>& scratch,
                                   const std::vector<kernelspec::DispatchKernel::RuntimeStateSource>& runtimeStateSources);

// JIT diagnostics at full level: echoes the segment's generated module text
// line by line, so a lane's emitted program can be read beside its result.
void jitDiagModuleText(const char* backend, int start, int end, const std::string& text);

// ADR-0144/G1: records `kernel`'s compactionTotalScratch/
// compactionTotalByteOffset from `members.front().compaction` (when
// `members` is a single-member compaction dispatch), mirroring
// TritonGraphBackend_compile.cu's identical computation over
// kernelspec::compactionTotalScratch. `scratch` is the same vector just
// bound via jitBindModuleArguments -- the compaction program's own buffer
// index addresses it directly, since NVRTC/PTX never fuse a compaction
// member with others (same single-member constraint as Triton). A no-op
// (kernel's fields stay at their -1/0 defaults) for any non-compaction or
// multi-member dispatch.
void jitRecordCompactionTotalScratch(JitCompiledKernel& kernel, const std::vector<kernelspec::RowDispatch>& members,
                                     const std::vector<kernelspec::KernelScratch>& scratch);

// The device-specific seam kernelspec::DynamicExtentCountReader implementations
// need: given the already-compiled kernel for `slotIndex`'s segment, the
// device pointer and byte offset of its recorded compaction-total scratch
// element. False (with `reason`) when the cache has no live entry for `key`,
// the entry has no bound scratch set for `stream`, or compactionTotalScratch
// was never recorded for it (not a compaction dispatch, or CompactionTotalScratch
// was invalid at compile time) -- mirroring TritonGraphBackend::
// lookupCompiledSegmentGenericScratch's own failure set exactly, so NVRTC's and
// PTX's DynamicExtentCountReader::readBackCount report the same kind of
// specific reason Triton's does instead of a generic one.
bool jitLookupCompactionTotalScratch(const JitSegmentCacheKey& key, JitKernelCache& cache, std::mutex& cacheMtx,
                                     void* stream, int slotIndex, void*& outScratchDevice,
                                     size_t& outScratchBytes, size_t& outByteOffset, std::string& reason);

// The one blocking count readback every CUDA-text compiled lane (Triton,
// NVRTC, PTX) performs identically: a stream-ordered cudaMemcpyAsync of one
// LongType from `deviceCountWord` to a thread-local pinned host word, a
// cudaEventRecord on that same stream, then exactly one cudaEventSynchronize
// -- never cudaDeviceSynchronize. This is the ONE approved scoped exception
// to the no-synchronous-CUDA-APIs rule (originally Triton-only, extended to
// NVRTC/PTX/Vulkan by ADR-0144): every caller
// must have already proven the call cannot be reached from inside a CUDA
// graph capture/replay region before calling this (DebugHelper::
// streamIsBeingCaptured, checked by each backend's own executeSegment overload).
// False (with `reason`) on any CUDA failure; `outCount` is valid only on a
// true return.
bool jitReadBackCompactionCount(const void* deviceCountWord, void* stream, LongType& outCount, std::string& reason);

// Resolves the RUNTIME_STATE binding (gpuResolveRuntimeStateBinding) of every
// module member that declares runtime state, for the arguments
// jitBindModuleArguments recorded; members[m] is slot startSlot + m. A DERIVED binding's generator and its device copy on
// deviceId are created here, outside any capture, so call it once the caller's
// release guard exists. Empty, or why the module's runtime state cannot be bound.
std::string jitBindRuntimeState(JitCompiledKernel& kernel, const std::vector<kernelspec::RowDispatch>& members,
                                int startSlot, int deviceId,
                                const kernelspec::DispatchKernel* dispatchKernel = nullptr);

// Allocates `kernel`'s scratch for launches on `stream` (CudaMemoryPool::
// allocateDirect). Compile/prepare time only: refuses inside a capture
// region. Empty, or why the scratch could not be prepared. Callers hold the
// cache mutex.
std::string jitPrepareScratch(JitCompiledKernel& kernel, void* stream, int deviceId);

// Execute and pre-capture preparation must use the identical live cache key.
JitSegmentCacheKey jitExecutionCacheKey(const char* engine, const GraphSegment& seg);

// Prepare the cached module on the actual capture stream (pointer to the
// platform stream handle), before beginCapture installs capture TLS/state.
// No compilation/launch or alternate-backend path; a missing artifact throws.
void jitPrepareSegmentForCapture(const JitSegmentCacheKey& key, JitKernelCache& cache,
                                 std::mutex& cacheMtx, void* stream);

// Actual-stream live value refresh and successful replay-submission receipt.
Status jitRefreshSegmentRuntimeValues(const JitSegmentCacheKey& key, JitKernelCache& cache,
                                       std::mutex& cacheMtx, NativeSlot* slots, void* stream);
void jitRecordSegmentReplay(const JitSegmentCacheKey& key, JitKernelCache& cache,
                            std::mutex& cacheMtx, void* stream);

// Release an unpublished/failed module (including prepared scratch), or
// install it under the cache mutex. Concurrent compilers of the same exact
// binding keep the first published module rather than leaking/replacing it.
void jitReleaseCompiledKernel(JitCompiledKernel& kernel);
void jitPublishCompiledKernel(const JitSegmentCacheKey& key, JitKernelCache& cache, std::mutex& cacheMtx,
                              JitCompiledKernel& kernel, const char* engine,
                              const std::vector<kernelspec::RowDispatch>& members);

// Launches every stage kernel of the segment's compiled module, in order, on
// the caller's stream.
Status jitExecuteSegment(const JitSegmentCacheKey& key, JitKernelCache& cache, std::mutex& cacheMtx,
                         const char* backendName, NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
                         NDArray** outputSlots, int totalOutputSlots, void* stream);

// Invalidate all cached JIT kernels.
// Audit snapshots are also shared by concurrent compiler/reporting threads;
// use the same lock for publishing, reading and clearing either lane's audit.
std::mutex& jitCompilationAuditMutex();
void jitInvalidateCache(JitKernelCache& cache, std::mutex& cacheMtx, std::vector<CompilationAuditEntry>& lastAudit);

// Release every module compiled for one segment instance (any shape key,
// fingerprint or device). Called from NativeDynamicShapePlan teardown and
// segment rebuild, mirroring TritonGraphBackend::invalidateCacheForSegments,
// so a closed plan's NVRTC/PTX modules do not stay resident in the
// process-wide cache. Matching on the instance alone never touches another
// live plan's modules.
void jitInvalidateCacheForSegment(JitKernelCache& cache, std::mutex& cacheMtx, const void* segmentInstance);

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
#endif  // LIBND4J_JIT_GRAPH_BACKEND_COMMON_H
