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
// Shared execution / cache / audit logic for JIT graph backends (NVRTC, PTX).
//
// Both backends use identical executeSegment, invalidateCache, canFuseSegment,
// and getLastCompilationAudit implementations. This header + cpp centralizes
// that logic so neither backend has to duplicate it.
//

#ifndef LIBND4J_JIT_GRAPH_BACKEND_COMMON_H
#define LIBND4J_JIT_GRAPH_BACKEND_COMMON_H

#ifdef SD_CUDA

#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <graph/gpu/OpCategoryTable.h>

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

// ─── Shared types for JIT backends ──────────────────────────────────────────

struct JitCompiledKernel {
  void* gpuModule;
  void* kernelFunction;
  int numArgs;  // Only used by NVRTC (total kernel arguments including n)

  struct ArgMapping {
    int slotIndex;
    bool isOutput;
  };
  std::vector<ArgMapping> argMap;
  std::vector<CompilationAuditEntry> audit;

  JitCompiledKernel() : gpuModule(nullptr), kernelFunction(nullptr), numArgs(0) {}
};

// Per-device cache key for JIT backends (NVRTC, PTX).
// GPU driver module handles (CUmodule) are bound to the device context on
// which they were loaded.  Sharing a handle across CUDA devices produces
// CUDA error 700 on cuLaunchKernel.  This key adds a deviceId field so each
// device gets its own compiled module, mirroring TritonGraphBackend's
// per-device SegmentCacheKey.
struct JitSegmentCacheKey {
  int startSlot = 0;
  int endSlot = 0;
  LongType shapeKey = 0;
  int deviceId = -1;
  bool operator==(const JitSegmentCacheKey& o) const {
    return startSlot == o.startSlot && endSlot == o.endSlot &&
           shapeKey == o.shapeKey && deviceId == o.deviceId;
  }
};

struct JitSegmentCacheHash {
  size_t operator()(const JitSegmentCacheKey& k) const {
    size_t h = std::hash<int>()(k.startSlot);
    h ^= std::hash<int>()(k.endSlot) << 1;
    h ^= std::hash<LongType>()(k.shapeKey) << 2;
    h ^= std::hash<int>()(k.deviceId) << 3;
    return h;
  }
};

// Minimum ops to attempt fusion (shared constant)
constexpr int JIT_MIN_FUSIBLE_OPS = 2;

// ─── Generated-kernel ABI (NVRTC and PTX share it) ──────────────────────────
//
// Every generated kernel takes, in this order:
//   one pointer per JitCompiledKernel::argMap entry (inputs first, then outputs),
//   long long n      — number of elements in the iteration domain,
//   int rank         — number of (coalesced) domain dimensions, <= JIT_MAX_RANK,
//   int flat         — 1 when every operand is addressed by the linear index,
//   JitDims shape    — domain extents, INNERMOST dimension first,
//   JitDims strides  — one per argMap entry, element strides in the same order
//                      (0 on a broadcast dimension).
// JitDims is { long long v[JIT_MAX_RANK]; }. The kernel grid-strides over
// [0, n) with 64-bit indices and decomposes the index innermost-first, so any
// shape, broadcast and view layout is addressed through each operand's own
// strides; nothing about the layout is baked into the cached kernel.
constexpr int JIT_MAX_RANK = 8;
// Conservative kernel parameter space (the pre-Volta/pre-12.1 limit).
constexpr size_t JIT_MAX_KERNEL_PARAM_BYTES = 4096;

// Kernel parameter bytes for a kernel with numArrayArgs pointer operands.
size_t jitKernelParamBytes(size_t numArrayArgs);

// Which tensors a fused segment binds and which slot outputs it must write.
struct JitSegmentPlan {
  // Input bindings in parameter order: negative = external input -(b+1),
  // non-negative = output slot produced before this segment.
  std::vector<int> inputBindings;
  // Output slots the kernel writes, in parameter order: every segment output
  // that is requested, consumed by a slot outside the segment, or consumed by
  // no slot at all. Intermediates used only inside the segment stay in
  // registers and their (possibly planner-shared) buffers are never touched.
  std::vector<int> outputSlotIndices;
};

// Op category of a slot for the JIT generators. Every name is matched exactly
// (declared op name, DECLARE_SYN synonym or Java opName()). This is
// getOpCategoryFromName plus the declared custom op tf_atan2
// (BROADCASTABLE_OP_IMPL(tf_atan2), Java ATan2.opName() "tf_atan2"), which is
// BINARY_ELEMENTWISE here. It is matched only on a declarable slot, so a legacy
// slot that happens to carry that name is never mistaken for it.
TritonOpCategory jitOpCategory(const NativeSlot& slot);

// Legacy op numbers (loops/legacy_ops.h) the JIT lowerings identify by family
// and number, never by slot name.
inline constexpr int kJitLegacyScalarPow = 31;                // SCALAR_OPS (31, Pow)
inline constexpr int kJitLegacyTransformSameClipByValue = 19;  // TRANSFORM_SAME_OPS (19, ClipByValue)

// Java scalar Pow (opName "pow", LegacyScalarOp SCALAR #31): z = sd_pow(x, s).
// s comes from input 1 when the slot has two inputs, otherwise from tArg 0.
bool jitIsLegacyScalarPowSlot(const NativeSlot& slot);

// The declared custom op clipbyvalue, matched on a declarable slot by its
// registered name or its one synonym DECLARE_SYN(ClipByValue, clipbyvalue)
// (the Java ClipByValue opName()).
bool jitIsDeclarableClipByValueSlot(const NativeSlot& slot);

// The legacy transform ops.h ClipByValue (TRANSFORM_SAME #19): bounds are the
// slot's tArgs, only input 0 is read and there is no lo < hi requirement.
bool jitIsLegacyClipByValueSlot(const NativeSlot& slot);

// True when a legacy scalar-operand op takes its scalar from tArg 0: eager
// LegacyScalarOp reads input 1 whenever the op has more than one input, and a
// fused kernel binds only input 0, so such a slot must be declined.
bool jitScalarOperandIsTArg(const NativeSlot& slot);

// Tensor inputs a jittable slot actually reads (category arity; logical-not
// reads one). -1 when the op is not jittable.
int jitSlotReadCount(const NativeSlot& slot);

// Build the binding plan. totalSlots is the plan's slot count (needed to find
// consumers outside the segment); requested outputs are the caller's outputs.
bool jitPlanSegment(NativeSlot* slots, int start, int end, int totalSlots,
                    const int* requestedOutputSlotIndices, int numRequestedOutputs,
                    JitSegmentPlan& plan, std::string& reason);

// Fill argMap from a plan (inputs first, then outputs).
void jitAppendArgMap(const JitSegmentPlan& plan, JitCompiledKernel& kernel);

// Live launch layout for one execution (see the ABI above).
struct JitLaunchLayout {
  LongType n = 0;
  int rank = 0;
  int flat = 0;
  LongType shape[JIT_MAX_RANK] = {};
  std::vector<std::vector<LongType>> strides;  // per argMap entry, JIT_MAX_RANK each
  std::vector<void*> pointers;                 // per argMap entry
};

// Validate the concrete arrays against the elementwise contract and compute
// the launch layout: every slot's output must be the broadcast of the inputs
// it reads, every bound operand must broadcast to the iteration domain, the
// coalesced rank must fit JIT_MAX_RANK, and no written buffer may overlap
// another bound buffer unless it is an identically laid out in-place input.
bool jitBuildLaunchLayout(NativeSlot* slots, int start, int end,
                          const std::vector<JitCompiledKernel::ArgMapping>& argMap,
                          NDArray** externalInputs, int numExternalInputs,
                          NDArray** outputSlots, int totalOutputSlots,
                          JitLaunchLayout& layout, std::string& reason);

// ─── Shared functions ───────────────────────────────────────────────────────

// Structural admission shared by the JIT backends: every slot jittable, wired
// with the inputs its category reads, single output, and at least
// JIT_MIN_FUSIBLE_OPS slots.
bool jitCanFuseSegment(NativeSlot* slots, int start, int end);

// Concrete admission for the FLOAT32-only generators. Checks only tensors
// referenced by this segment, including intermediate outputs; missing arrays
// are not evidence of a supported dtype. Must run before cache reuse and launch.
bool jitValidateFloatTensorBindings(
    NativeSlot* slots, int start, int end,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    std::string& reason);

// Execute a compiled JIT kernel for a segment.
Status jitExecuteSegment(
    const JitSegmentCacheKey& key,
    std::unordered_map<JitSegmentCacheKey, JitCompiledKernel, JitSegmentCacheHash>& cache,
    std::mutex& cacheMtx,
    const char* backendName,
    NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    void* stream);

// Invalidate all cached JIT kernels.
void jitInvalidateCache(
    std::unordered_map<JitSegmentCacheKey, JitCompiledKernel, JitSegmentCacheHash>& cache,
    std::mutex& cacheMtx,
    std::vector<CompilationAuditEntry>& lastAudit);

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
#endif  // LIBND4J_JIT_GRAPH_BACKEND_COMMON_H
