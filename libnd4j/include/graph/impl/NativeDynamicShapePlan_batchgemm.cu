/* ******************************************************************************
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

// Batched GEMM optimization for CUDA graph node reduction.
//
// Groups matmul slots with identical dimensions, transpose flags, A/B/C
// dtypes, and alpha/beta (exact bit pattern) into single cublasGemmBatchedEx
// calls. Uses dependency analysis to ensure only truly independent matmuls
// are batched together. A beta != 0 member's output is pre-zeroed per slot
// on every execute (dsp::matmulReadsOutputBuffer), so passing the group's
// shared beta straight to cuBLAS reproduces native's beta*0.0 exactly.
//
// Execution strategy: the FIRST member in each group is the trigger.
// When the trigger slot is reached, the entire batch executes and outputs
// for ALL members are populated. Non-first members are then skipped when
// reached, since their outputs are already computed.
//
// This correctly handles non-consecutive matmuls with intervening ops
// (reshapes, relus, etc.) that consume earlier members' outputs.

#include <graph/NativeDynamicShapePlan.h>
#include <graph/GraphBackendCommon.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspVerifyUtils.h>
#include <graph/OpDetection.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <execution/LaunchContext.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <array/ArrayOptions.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/Environment.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstring>
#include <queue>
#include <string>
#include <unordered_set>

// N6: When true, compositeReplay has already called cublasSetStream_v2 +
// cublasSetWorkspace for the current gap loop's stream.  Per-group calls
// inside executeBatchedGemmGroup skip the redundant setup.
SD_TLS_EXPORT thread_local bool tl_cublasGapStreamReady = false;

namespace sd {
namespace graph {

using namespace op_detection;  // extractMatmulDims, hasTransitiveDependency, allInputsAvailableBefore

// Float→half conversion kernel for batched GEMM mixed-type support.
// Used when cublasGemmBatchedEx rejects mixed FLOAT32×HALF inputs (it only
// supports HALF×HALF→FLOAT32 with CUBLAS_COMPUTE_32F).
// One launch covers every batch member (blockIdx.y): member b reads the FLOAT32
// operand named by srcPtrs[b], writes n halves at dstBase + b * n, and publishes
// that address in dstPtrs[b] for the cuBLAS call queued behind it. Building the
// pointer table on the device keeps a host-to-device copy out of every step.
SD_KERNEL void batchedGemmCastFloat2Half(const void* const* __restrict__ srcPtrs,
                                          __half* __restrict__ dstBase,
                                          void** __restrict__ dstPtrs,
                                          int n) {
  const int member = blockIdx.y;
  __half* dst = dstBase + static_cast<LongType>(member) * n;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    dstPtrs[member] = dst;
  }
  const float* src = static_cast<const float*>(srcPtrs[member]);
  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n;
       idx += static_cast<LongType>(gridDim.x) * blockDim.x) {
    dst[idx] = __float2half_rn(src[idx]);
  }
}

namespace {

const char* cublasStatusName(cublasStatus_t status) {
  switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
    default: return "CUBLAS_STATUS_UNKNOWN";
  }
}

Status batchedGemmFailure(const std::string& detail) {
  const std::string message =
      detail + " [DSP status=KERNEL_FAILURE (50)]";
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
  errorReference->setErrorMessage(message);
  return Status::KERNEL_FAILURE;
}

// doubleBits/sameDoubleBits/BatchedMatmulSig/BatchedMatmulSigHash moved to
// the shared detection TU (see NativeDynamicShapePlan_batchgemm_common.cpp)
// along with resolveInputShapeInfo/detectBatchedGemmGroups/
// reconcileSlotDispatchAfterMerge, which were this file's only remaining
// callers. That TU decodes every group's transposes, alpha and beta through
// kernelspec::matmulGemmFlags, so the group fields read below are the row's
// contract flags, never raw iArgs/tArgs. cudaTypeFor/
// supportedBatchedGemmTypes/singleMatrixRowMajor stay here (duplicated, with
// internal linkage, in the shared TU too) because executeBatchedGemmGroup
// below still needs them for the CUDA-specific batched dispatch.
static bool cudaTypeFor(DataType dt, cudaDataType& out) {
  switch (dt) {
    case FLOAT32:
      out = CUDA_R_32F;
      return true;
    case HALF:
      out = CUDA_R_16F;
      return true;
    case BFLOAT16:
      out = CUDA_R_16BF;
      return true;
    case DOUBLE:
      out = CUDA_R_64F;
      return true;
    default:
      return false;
  }
}

static bool supportedBatchedGemmTypes(DataType aType, DataType bType, DataType cType) {
  cudaDataType ignored;
  if (!cudaTypeFor(aType, ignored) || !cudaTypeFor(bType, ignored) || !cudaTypeFor(cType, ignored)) {
    return false;
  }

  const bool anyDouble = aType == DOUBLE || bType == DOUBLE || cType == DOUBLE;
  const bool allDouble = aType == DOUBLE && bType == DOUBLE && cType == DOUBLE;
  if (anyDouble && !allDouble) return false;

  // cublasGemmBatchedEx with CUBLAS_COMPUTE_32F supports mixed HALF/FLOAT32 A/B
  // in CUDA 12+. Allow mixed types within {HALF, FLOAT32, BFLOAT16} — the execution
  // path uses cublasGemmBatchedEx with per-operand cudaDataType and FP32 accumulation.
  // Only reject mixed types outside the supported set.
  if (aType != bType) {
    const bool aMixed = (aType == HALF || aType == FLOAT32 || aType == BFLOAT16);
    const bool bMixed = (bType == HALF || bType == FLOAT32 || bType == BFLOAT16);
    if (!aMixed || !bMixed) return false;
  }

  if (!allDouble && cType != FLOAT32 && cType != HALF && cType != BFLOAT16) return false;
  return true;
}

static bool singleMatrixRowMajor(NDArray* arr, int rows, int cols) {
  if (arr == nullptr || arr->rankOf() < 2 || arr->rankOf() > 3) return false;
  if (arr->rankOf() == 3 && arr->sizeAt(0) != 1) return false;
  if (arr->sizeAt(-2) != rows || arr->sizeAt(-1) != cols) return false;
  return arr->strideAt(-1) == 1 && (rows == 1 || arr->strideAt(-2) == cols);
}

}  // namespace

// resolveInputShapeInfo/detectBatchedGemmGroups/reconcileSlotDispatchAfterMerge
// moved to the shared, platform-independent detection TU:
// NativeDynamicShapePlan_batchgemm_common.cpp (compiled for CPU, CUDA, and TPU;
// Vulkan keeps its own no-op definitions and is excluded from that TU via
// cmake/MainBuildFlow.cmake's Vulkan-foreign-source-suffix filter, the same
// mechanism already used for the CPU stub file). See that file for detection
// semantics (grouping rules, dependency analysis, cross-segment orphan
// re-grouping). The CUDA-specific device execution below
// (prepareBatchedGemmDevice/executeBatchedGemmGroup/freeBatchedGemmResources)
// consumes the groups that shared TU produces.

// ── Device resource allocation ───────────────────────────────────────────────

void NativeDynamicShapePlan::prepareBatchedGemmDevice(void* /*streamPtr*/) {
  for (auto& group : batchedGemmGroups_) {
    if (group.d_A_ptrs != nullptr) continue;  // already allocated

    int bs = group.maxBatchSize;
    size_t ptrArrayBytes = bs * sizeof(void*);

    // Preparation runs on the plan's primary device, not necessarily the
    // device assigned to this group. Pointer tables and cast scratch must
    // share the group's execution device, including on non-peer GPUs.
    int deviceId = slots_[group.triggerSlot].targetDeviceId;
    if (deviceId < 0) deviceId = sd::AffinityManager::currentDeviceId();
    // Record the common allocation owner even for groups without casts.
    group.castScratchDevice = deviceId;
    auto& pool = memory::CudaMemoryPool::getInstance();
    // These persistent tables are retained by captured graphs. Direct
    // allocation also avoids using the primary device's stream on this GPU.
    group.d_A_ptrs = reinterpret_cast<void**>(pool.allocateDirect(ptrArrayBytes, deviceId));
    group.d_B_ptrs = reinterpret_cast<void**>(pool.allocateDirect(ptrArrayBytes, deviceId));
    group.d_C_ptrs = reinterpret_cast<void**>(pool.allocateDirect(ptrArrayBytes, deviceId));
    if (group.d_A_ptrs == nullptr || group.d_B_ptrs == nullptr || group.d_C_ptrs == nullptr) {
      THROW_EXCEPTION("batched GEMM device pointer table allocation failed");
    }
    cudaMallocHost(&group.h_A_ptrs, ptrArrayBytes);
    cudaMallocHost(&group.h_B_ptrs, ptrArrayBytes);
    cudaMallocHost(&group.h_C_ptrs, ptrArrayBytes);

    // Pre-determine if this group needs mixed-type casting
    const bool usesBfloat = group.aType == BFLOAT16 || group.bType == BFLOAT16 || group.cType == BFLOAT16;
    group.needsCast = (group.aType != group.bType) && !usesBfloat;

    // Pre-allocate persistent cast scratch for mixed-type groups.
    // Eliminates per-step cudaMalloc/cudaFreeAsync (was 4 CUDA mem ops × 60 groups = 240/step).
    if (group.needsCast) {
      const bool castA = (group.aType == FLOAT32 && (group.bType == HALF || group.bType == BFLOAT16));
      const DataType targetType = castA ? group.bType : group.aType;
      const int castElem = castA ? (group.M * group.K) : (group.K * group.N);
      const size_t elemSize = (targetType == HALF) ? sizeof(__half) : sizeof(__nv_bfloat16);
      const size_t perMemberBytes = castElem * elemSize;
      group.castScratchBytes = perMemberBytes * bs;

      // allocateDirect: capture-safe persistent allocation — outlives CUDA-graph capture/replay
      // and is device-keyed so device-1 segments get device-1 memory (no cross-device error 700).
      group.castScratch = memory::CudaMemoryPool::getInstance().allocateDirect(group.castScratchBytes, deviceId);
      if (group.castScratch == nullptr) {
        DSP_DIAG(MEMORY, "batched GEMM group: cast scratch alloc failed (%zu bytes)",
                 group.castScratchBytes);
        group.castScratchBytes = 0;
        group.needsCast = false;  // fall back to per-step alloc
      } else {
        group.d_castPtrs = reinterpret_cast<void**>(memory::CudaMemoryPool::getInstance().allocateDirect(ptrArrayBytes, deviceId));
        if (group.d_castPtrs == nullptr) {
          memory::CudaMemoryPool::getInstance().free(group.castScratch, deviceId);
          group.castScratch = nullptr;
          group.castScratchBytes = 0;
          group.d_castPtrs = nullptr;
          group.needsCast = false;
        } else {
          group.castScratchDevice = deviceId;
          DSP_DIAG(MEMORY, "batched GEMM group: persistent cast scratch %zu bytes + %zu ptr bytes on device %d",
                   group.castScratchBytes, ptrArrayBytes, deviceId);
        }
      }
    }

    DSP_DIAG(MEMORY, "batched GEMM group: allocated %d pointer arrays (%zu bytes each) needsCast=%d",
              bs, ptrArrayBytes, group.needsCast ? 1 : 0);
  }
}

// ── Execute a single batched GEMM group ──────────────────────────────────────

// ADR-0159 B6 item (C): tl_cublasWorkspacePtr/Size being thread_local only rules out two
// threads racing over one cuBLAS HANDLE's workspace setting, not two threads writing through
// the same underlying BUFFER. The buffer is this `this` plan's own cublasWorkspaceBuffer_
// (NativeDynamicShapePlan.h), copied into tl_cublasWorkspacePtr by setCublasWorkspaceForWarmup/
// Capture (NativeDynamicShapePlan_cublas.cu) on the thread that is executing this plan, and no
// plan instance ever executes on two threads at once: the native plan cache key includes
// threadId (NativePlanCache::Key, graph/NativePlanCache.h), so a different thread requesting
// the same graph/shape gets its OWN plan object (never this one), and Java's
// DynamicShapePlanExecutor.nativeExecLock serializes every executeNative() call on one
// executor's plan end to end (dispatch through readback). See the matching comment on
// MmulHelper.cu's reapplyCublasWorkspace for the full chain.
static inline void reapplyCublasWorkspaceBG(cublasHandle_t handle) {
  // Skip during CUDA graph capture: workspace was pre-set by setCublasWorkspaceForCapture
  // before cudaStreamBeginCapture; calling cublasSetWorkspace on a capturing stream may
  // inject a host-callback node into the graph.
  if (!tl_graphExecutionActive && tl_cublasWorkspacePtr != nullptr && tl_cublasWorkspaceSize > 0) {
    // The DSP cuBLAS workspace is a SINGLE buffer on the primary device (0). Applying it to a
    // handle on a SECONDARY device (multi-GPU op-segment sharding) makes the batched gemm fail
    // with CUBLAS_STATUS_EXECUTION_FAILED — the workspace must live on the handle's device. On a
    // secondary device, verify the workspace resides here; if not, skip it and let cuBLAS use its
    // own default per-handle workspace. Primary-device hot path (curDev == 0) is unchanged.
    // Mirrors MmulHelper::reapplyCublasWorkspace.
    int curDev = 0;
    cudaGetDevice(&curDev);
    if (curDev != 0) {
      cudaPointerAttributes wa;
      if (cudaPointerGetAttributes(&wa, tl_cublasWorkspacePtr) == cudaSuccess &&
          wa.type == cudaMemoryTypeDevice && wa.device != curDev) {
        // Hygiene drain before cublasSetWorkspace; this block is gated off during capture
        // (tl_graphExecutionActive above), so there is no capture to protect here.
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
            "NativeDynamicShapePlan_batchgemm.cu: reapplyCublasWorkspaceBG skip-stale-workspace");
        cublasSetWorkspace(handle, nullptr, 0);  // clear any stale device-0 workspace baked into this handle
        return;
      }
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
          "NativeDynamicShapePlan_batchgemm.cu: reapplyCublasWorkspaceBG pre-cublasSetWorkspace");
    }
    cublasSetWorkspace(handle, tl_cublasWorkspacePtr, tl_cublasWorkspaceSize);
  }
}

Status NativeDynamicShapePlan::executeBatchedGemmGroup(
    int groupIdx, NDArray** externalArrays, int numExt, void* streamPtr) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(streamPtr);

  auto& group = batchedGemmGroups_[groupIdx];
  int batchCount = static_cast<int>(group.slotIndices.size());

  // ── Pointer-stable fast path ───────────────────────────────────────────
  // In steady state (shapes frozen, pointers stable), the device pointer
  // arrays already contain the correct addresses from the previous step.
  // Skip input resolution, syncToDevice, and H2D copies entirely.
  //
  // Staleness is read from the SAME primitive every other cross-execution
  // operand-binding cache uses: each owning segment's argTableGeneration
  // (GraphSegmentExec::needsArgRefresh(), NativeDynamicShapePlan.h
  // ~1426-1486). A group usually owns exactly one segment, but post-merge
  // cross-segment re-grouping (NativeDynamicShapePlan_batchgemm_common.cpp's
  // reconcileSlotDispatchAfterMerge) can give it more than one, so the
  // current-generation check sums every owning segment's live
  // argTableGeneration and compares it against the sum recorded at the last
  // resolve (group.resolvedArgGeneration==0 means "never resolved"; see the
  // monotonic-sum justification on BatchedGemmGroup in NativeDynamicShapePlan.h).
  // There is no separate group-local bump path: any address change in any
  // owning segment reaches here only via markArgsStale(), so an empty owner
  // list (defensive only — detection/reconciliation always assigns at least
  // one) conservatively forces a refresh rather than skipping it.
  uint64_t liveArgGenerationSum = 0;
  bool haveOwners = !group.ownerSegmentIndices.empty();
  for (int ownerIdx : group.ownerSegmentIndices) {
    if (ownerIdx < 0 || ownerIdx >= static_cast<int>(segments_.size())) {
      haveOwners = false;
      break;
    }
    liveArgGenerationSum += segments_[ownerIdx].exec.argTableGeneration;
  }
  bool groupArgsCurrent = haveOwners && group.resolvedArgGeneration == liveArgGenerationSum;
  bool canSkipPtrRefresh = groupArgsCurrent && planLifecycle_.pointersStable() && !planLifecycle_.isSlotBySlot() && executeCount_ >= 3;

  std::vector<NDArray*> inputAs;
  std::vector<NDArray*> inputBs;
  std::vector<NDArray*> outputs;
  std::vector<NDArray*> readList;
  std::vector<NDArray*> writeList;

  if (!canSkipPtrRefresh) {
    inputAs.reserve(batchCount);
    inputBs.reserve(batchCount);
    outputs.reserve(batchCount);
    readList.reserve(batchCount * 2);
    writeList.reserve(batchCount);

    auto resolveArray = [&](int srcIdx) -> NDArray* {
      return planSourceArray(srcIdx, externalArrays, numExt, outputSlots_, totalOutputSlots_);
    };

    // 1. Resolve and validate current arrays before preparing device buffers.
    bool anyPtrChanged = false;
    for (int b = 0; b < batchCount; b++) {
      int slotIdx = group.slotIndices[b];
      NativeSlot& slot = slots_[slotIdx];

      NDArray* inputA = resolveArray(slot.wiring.inputSourceIndices[0]);
      NDArray* inputB = resolveArray(slot.wiring.inputSourceIndices[1]);

      // Resolve output C
      NDArray* outputC = nullptr;
      if (slot.wiring.numOutputs >= 1) {
        int outSlotIdx = slot.wiring.outputSlotIndices[0];
        if (outSlotIdx >= 0 && outSlotIdx < totalOutputSlots_) {
          outputC = outputSlots_[outSlotIdx];
          if (outputC == nullptr) outputC = outputSlots_[outSlotIdx];
        }
      }

      if (inputA == nullptr || inputB == nullptr || outputC == nullptr) {
        DSP_DIAG(EXECUTE, "batched GEMM group %d slot %d: null array (A=%p B=%p C=%p)",
                  groupIdx, slotIdx, inputA, inputB, outputC);
        return Status::BAD_INPUT;
      }

      if (inputA->dataType() != group.aType || inputB->dataType() != group.bType ||
          outputC->dataType() != group.cType) {
        DSP_DIAG(EXECUTE,
                 "batched GEMM group %d slot %d: dtype drift A=%d/%d B=%d/%d C=%d/%d "
                 "A shape=[%lld,%lld] B shape=[%lld,%lld] C shape=[%lld,%lld]",
                 groupIdx, slotIdx,
                 (int)inputA->dataType(), (int)group.aType,
                 (int)inputB->dataType(), (int)group.bType,
                 (int)outputC->dataType(), (int)group.cType,
                 (long long)(inputA->rankOf() >= 1 ? inputA->sizeAt(0) : 0),
                 (long long)(inputA->rankOf() >= 2 ? inputA->sizeAt(1) : 0),
                 (long long)(inputB->rankOf() >= 1 ? inputB->sizeAt(0) : 0),
                 (long long)(inputB->rankOf() >= 2 ? inputB->sizeAt(1) : 0),
                 (long long)(outputC->rankOf() >= 1 ? outputC->sizeAt(0) : 0),
                 (long long)(outputC->rankOf() >= 2 ? outputC->sizeAt(1) : 0));
        return Status::BAD_ARGUMENTS;
      }

      const bool rowMajorA = singleMatrixRowMajor(inputA, group.transA ? group.K : group.M,
                                                  group.transA ? group.M : group.K);
      const bool rowMajorB = singleMatrixRowMajor(inputB, group.transB ? group.N : group.K,
                                                  group.transB ? group.K : group.N);
      const bool rowMajorC = singleMatrixRowMajor(outputC, group.M, group.N);
      if (!rowMajorA || !rowMajorB || !rowMajorC) {
        DSP_DIAG(EXECUTE,
                 "batched GEMM group %d slot %d: layout drift rowMajorA=%d rowMajorB=%d rowMajorC=%d "
                 "A strides=[%lld,%lld] B strides=[%lld,%lld] C strides=[%lld,%lld]",
                 groupIdx, slotIdx, (int)rowMajorA, (int)rowMajorB, (int)rowMajorC,
                 (long long)(inputA->rankOf() >= 2 ? inputA->strideAt(0) : 0),
                 (long long)(inputA->rankOf() >= 2 ? inputA->strideAt(1) : 0),
                 (long long)(inputB->rankOf() >= 2 ? inputB->strideAt(0) : 0),
                 (long long)(inputB->rankOf() >= 2 ? inputB->strideAt(1) : 0),
                 (long long)(outputC->rankOf() >= 2 ? outputC->strideAt(0) : 0),
                 (long long)(outputC->rankOf() >= 2 ? outputC->strideAt(1) : 0));
        return Status::BAD_ARGUMENTS;
      }

      inputAs.push_back(inputA);
      inputBs.push_back(inputB);
      outputs.push_back(outputC);
      readList.push_back(inputA);
      readList.push_back(inputB);
      writeList.push_back(outputC);
    }

    NDArray::prepareSpecialUse(writeList, readList);

    // 2. Populate host pointer arrays from prepared device buffers.
    for (int b = 0; b < batchCount; b++) {
      void* aPtr = inputAs[b]->specialBuffer();
      void* bPtr = inputBs[b]->specialBuffer();
      void* cPtr = outputs[b]->specialBuffer();

      if (aPtr == nullptr || bPtr == nullptr || cPtr == nullptr) {
        DSP_DIAG(EXECUTE, "batched GEMM group %d: null device pointer at batch %d (A=%p B=%p C=%p)",
                 groupIdx, b, aPtr, bPtr, cPtr);
        return Status::BAD_INPUT;
      }

      if (group.h_A_ptrs[b] != aPtr || group.h_B_ptrs[b] != bPtr || group.h_C_ptrs[b] != cPtr) {
        anyPtrChanged = true;
      }
      group.h_A_ptrs[b] = aPtr;
      group.h_B_ptrs[b] = bPtr;
      group.h_C_ptrs[b] = cPtr;
    }

    // 3. Copy pointer arrays H2D only when pointers actually changed, or on
    // this group's very first resolve (resolvedArgGeneration==0 sentinel —
    // h_A/B/C_ptrs are freshly allocated and must not be trusted as already
    // matching the device-side arrays).
    if (anyPtrChanged || group.resolvedArgGeneration == 0) {
      size_t ptrBytes = batchCount * sizeof(void*);
      cudaMemcpyAsync(group.d_A_ptrs, group.h_A_ptrs, ptrBytes, cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(group.d_B_ptrs, group.h_B_ptrs, ptrBytes, cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(group.d_C_ptrs, group.h_C_ptrs, ptrBytes, cudaMemcpyHostToDevice, stream);
    }
    // Record the generation sum this resolve was performed against,
    // regardless of whether the H2D copy actually ran — this group's
    // cached arrays now agree with every owning segment's current operand
    // addresses. Recompute rather than reuse liveArgGenerationSum: a
    // concurrent-looking but actually impossible mid-resolve bump would
    // otherwise be silently dropped; recomputing costs nothing extra here
    // (at most a handful of owning segments) and keeps this the single
    // place that reads "current" generation for the write-back.
    if (haveOwners) {
      uint64_t resolvedSum = 0;
      for (int ownerIdx : group.ownerSegmentIndices) {
        resolvedSum += segments_[ownerIdx].exec.argTableGeneration;
      }
      group.resolvedArgGeneration = resolvedSum;
    }
  }

  // 4. Dispatch cublasGemmBatchedEx
  auto* context = LaunchContext::defaultContext();
  // ADR-0159 B6 item (B): no deviceMutex() lock here. cuBLAS handles are now
  // thread-local (getCublasHandle() no longer returns one handle shared per
  // device), so the lock a shared handle would have needed is unnecessary.
  // Checked for other shared state: group.d_A_ptrs/d_B_ptrs/d_C_ptrs are
  // allocated per-group through the memory pool (pool.allocateDirect, already thread-safe), not a
  // static/shared staging buffer; argTableGeneration is a per-segment counter, not global.
  auto handle = reinterpret_cast<cublasHandle_t*>(context->getCublasHandle());
  // N6: Skip cublasSetStream_v2 + workspace if compositeReplay already set them
  // for this gap loop (tl_cublasGapStreamReady).  Per cuBLAS docs,
  // cublasSetStream resets the user workspace, so both calls are coupled.
  // During CUDA graph capture, skip entirely (workspace was pre-set).
  if (!tl_cublasGapStreamReady && !tl_graphExecutionActive) {
    cublasSetStream_v2(*handle, stream);
    reapplyCublasWorkspaceBG(*handle);
  }

  // cuBLAS uses column-major. For row-major C = op(A) * op(B), we swap:
  //   cuBLAS_A = our B, cuBLAS_B = our A
  // Row-major M×N stored in memory = column-major N×M with lda=N.
  // transAblas controls our B, transBblas controls our A.
  cublasOperation_t transAblas = group.transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t transBblas = group.transA ? CUBLAS_OP_T : CUBLAS_OP_N;

  int lda = group.transB ? group.K : group.N;
  int ldb = group.transA ? group.M : group.K;
  int ldc = group.N;

  cublasStatus_t status;

  // DOUBLE/FLOAT32 route through cublasGemmBatchedEx with the same
  // tl_cublasLtDisabled-gated algo the single-matmul path uses
  // (MmulHelper.cu's mmulMxM, "use CUBLAS_GEMM_DEFAULT under
  // CUBLAS_PEDANTIC_MATH for deterministic results"), instead of the legacy
  // cublasDgemmBatched/cublasSgemmBatched entry points used below before this
  // fix: those take no algo parameter at all and dispatch through cuBLAS's own
  // separate "Batched" kernel family, which is not guaranteed to reproduce
  // the single-GEMM kernel's rounding bit-for-bit even under the identical
  // CUBLAS_PEDANTIC_MATH math mode set on the same handle -- observed as a
  // 1-3 ULP divergence from the native eager reference
  // (DspCpuBatchedGemmParityTest). cublasGemmBatchedEx shares the same
  // GemmEx-family kernel-selection heuristic cublasGemmEx uses for a given
  // algo, so requesting the identical algo here reproduces the single-GEMM
  // path's own kernel choice.
  const cublasGemmAlgo_t doubleFloatAlgo =
      tl_cublasLtDisabled ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;

  if (group.aType == DOUBLE && group.bType == DOUBLE && group.cType == DOUBLE) {
    // group.alpha/group.beta (shared by every member -- BatchedMatmulSig groups
    // on their exact bit pattern): a beta != 0 member's output is pre-zeroed per
    // slot on every execute (dsp::matmulReadsOutputBuffer), so cuBLAS's own
    // beta*C against that freshly-zeroed C reproduces native's beta*0.0 exactly.
    double alpha = group.alpha, beta = group.beta;
    status = cublasGemmBatchedEx(*handle, transAblas, transBblas,
                                  group.N, group.M, group.K,
                                  &alpha,
                                  (const void**)group.d_B_ptrs, CUDA_R_64F, lda,
                                  (const void**)group.d_A_ptrs, CUDA_R_64F, ldb,
                                  &beta,
                                  (void**)group.d_C_ptrs, CUDA_R_64F, ldc,
                                  batchCount,
                                  CUBLAS_COMPUTE_64F, doubleFloatAlgo);
  } else if (group.aType == FLOAT32 && group.bType == FLOAT32 && group.cType == FLOAT32) {
    // See the DOUBLE branch above: group.alpha/group.beta are shared by every
    // member and beta*C against a pre-zeroed C is exact.
    float alpha = static_cast<float>(group.alpha), beta = static_cast<float>(group.beta);
    status = cublasGemmBatchedEx(*handle, transAblas, transBblas,
                                  group.N, group.M, group.K,
                                  &alpha,
                                  (const void**)group.d_B_ptrs, CUDA_R_32F, lda,
                                  (const void**)group.d_A_ptrs, CUDA_R_32F, ldb,
                                  &beta,
                                  (void**)group.d_C_ptrs, CUDA_R_32F, ldc,
                                  batchCount,
                                  CUBLAS_COMPUTE_32F, doubleFloatAlgo);
  } else if (supportedBatchedGemmTypes(group.aType, group.bType, group.cType)) {
    cudaDataType aCuda, bCuda, cCuda;
    if (!cudaTypeFor(group.aType, aCuda) ||
        !cudaTypeFor(group.bType, bCuda) ||
        !cudaTypeFor(group.cType, cCuda)) {
      DSP_DIAG(EXECUTE, "batched GEMM group %d: unsupported dtype combination A=%d B=%d C=%d",
               groupIdx, (int)group.aType, (int)group.bType, (int)group.cType);
      return Status::BAD_ARGUMENTS;
    }

    // See the DOUBLE branch above: group.alpha/group.beta are shared by every
    // member and beta*C against a pre-zeroed C is exact. Shared by every
    // cublasGemmBatchedEx call below (needsCast, the fallback cast, and the
    // uniform-dtype case), all of which compute in CUBLAS_COMPUTE_32F.
    float alpha = static_cast<float>(group.alpha), beta = static_cast<float>(group.beta);
    const bool usesBfloat = group.aType == BFLOAT16 || group.bType == BFLOAT16 || group.cType == BFLOAT16;
    // Match MmulHelper's tl_cublasLtDisabled gate: keep CUBLAS_GEMM_DEFAULT when deterministic
    // cuBLAS is active, and allow CUBLAS_GEMM_DEFAULT_TENSOR_OP otherwise (including BFLOAT16
    // with CUBLAS_COMPUTE_32F — forcing CUBLAS_GEMM_DEFAULT on BF16 falls back to slow SM80
    // 1-warp WMMA kernels on Blackwell SM121).
    cublasGemmAlgo_t algo =
        tl_cublasLtDisabled ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;

    // cublasGemmBatchedEx with CUBLAS_COMPUTE_32F supports HALF×HALF→FLOAT32 but
    // NOT mixed FLOAT32×HALF (returns CUBLAS_STATUS_NOT_SUPPORTED=15). For mixed
    // types, cast the FLOAT32 operand to HALF before the call. For decode-phase
    // GEMV (M=1), the activation is 1×K elements — cast cost is negligible.
    //
    // OPTIMIZATION: Cast scratch is pre-allocated in prepareBatchedGemmDevice()
    // as persistent buffers (group.castScratch, group.d_castPtrs). This eliminates
    // 4 CUDA memory operations per group per step (was cudaMalloc×2 + cudaFreeAsync×2).
    if (group.needsCast && group.castScratch != nullptr && group.d_castPtrs != nullptr) {
      // needsCast excludes BFLOAT16, so the cast target is always HALF.
      const bool castA = (group.aType == FLOAT32 && group.bType == HALF);
      const int castElem = castA ? (group.M * group.K) : (group.K * group.N);

      // (gemm fingerprinting removed — staging fingerprints in cudagraph.cu cover inputs)

      // Cast every member into the persistent scratch in one launch. The FLOAT32
      // operand addresses come from the device table refreshed above (or left
      // current by an earlier execution when pointers are stable).
      const int blocks = (castElem + 255) / 256;
      batchedGemmCastFloat2Half<<<dim3(blocks, batchCount), 256, 0, stream>>>(
          castA ? group.d_A_ptrs : group.d_B_ptrs,
          reinterpret_cast<__half*>(group.castScratch),
          group.d_castPtrs, castElem);

      // Call cuBLAS with uniform HALF A × HALF B → FLOAT32 C
      cudaDataType halfType = CUDA_R_16F;
      cudaDataType cCudaUniform = CUDA_R_32F;
      const void** dB = castA ? (const void**)group.d_B_ptrs : (const void**)group.d_castPtrs;
      const void** dA = castA ? (const void**)group.d_castPtrs : (const void**)group.d_A_ptrs;
      status = cublasGemmBatchedEx(*handle, transAblas, transBblas,
                                    group.N, group.M, group.K,
                                    &alpha,
                                    dB, halfType, lda,
                                    dA, halfType, ldb,
                                    &beta,
                                    (void**)group.d_C_ptrs, cCudaUniform, ldc,
                                    batchCount,
                                    CUBLAS_COMPUTE_32F, algo);
      // No cudaFreeAsync — scratch is persistent
    } else if (group.aType != group.bType && !usesBfloat) {
      // Fallback: per-step alloc (only if persistent alloc failed)
      const bool castA = (group.aType == FLOAT32 && (group.bType == HALF || group.bType == BFLOAT16));
      const DataType targetType = castA ? group.bType : group.aType;
      const int castElem = castA ? (group.M * group.K) : (group.K * group.N);
      const size_t elemSize = (targetType == HALF) ? sizeof(__half) : sizeof(__nv_bfloat16);
      const size_t perMemberBytes = castElem * elemSize;
      const size_t totalCastBytes = perMemberBytes * batchCount;
      const size_t ptrArrayBytes = batchCount * sizeof(void*);

      void* fallbackScratch = nullptr;
      void** fallbackPtrs = nullptr;
      {
        auto& fbPool = memory::CudaMemoryPool::getInstance();
        int fbDeviceId = sd::AffinityManager::currentDeviceId();
        fallbackScratch = fbPool.allocate(totalCastBytes, fbDeviceId, stream);
        if (fallbackScratch == nullptr) {
          DSP_DIAG(EXECUTE, "batched GEMM group %d: fallback cast scratch alloc failed (%zu bytes)",
                   groupIdx, totalCastBytes);
          return batchedGemmFailure(
              "batched GEMM group " + std::to_string(groupIdx) +
              " could not allocate fallback cast scratch: bytes=" +
              std::to_string(totalCastBytes) + ", device=" +
              std::to_string(fbDeviceId));
        }
        fallbackPtrs = reinterpret_cast<void**>(fbPool.allocate(ptrArrayBytes, fbDeviceId, stream));
        if (fallbackPtrs == nullptr) {
          fbPool.free(fallbackScratch, fbDeviceId, stream);
          return batchedGemmFailure(
              "batched GEMM group " + std::to_string(groupIdx) +
              " could not allocate fallback pointer table: bytes=" +
              std::to_string(ptrArrayBytes) + ", device=" +
              std::to_string(fbDeviceId));
        }
      }

      const int blocks = (castElem + 255) / 256;
      batchedGemmCastFloat2Half<<<dim3(blocks, batchCount), 256, 0, stream>>>(
          castA ? group.d_A_ptrs : group.d_B_ptrs,
          reinterpret_cast<__half*>(fallbackScratch),
          fallbackPtrs, castElem);

      cudaDataType halfType = CUDA_R_16F;
      cudaDataType cCudaUniform = CUDA_R_32F;
      const void** dB = castA ? (const void**)group.d_B_ptrs : (const void**)fallbackPtrs;
      const void** dA = castA ? (const void**)fallbackPtrs : (const void**)group.d_A_ptrs;
      status = cublasGemmBatchedEx(*handle, transAblas, transBblas,
                                    group.N, group.M, group.K,
                                    &alpha,
                                    dB, halfType, lda,
                                    dA, halfType, ldb,
                                    &beta,
                                    (void**)group.d_C_ptrs, cCudaUniform, ldc,
                                    batchCount,
                                    CUBLAS_COMPUTE_32F, algo);
      {
        auto& fbPool = memory::CudaMemoryPool::getInstance();
        int fbDeviceId = sd::AffinityManager::currentDeviceId();
        fbPool.free(fallbackScratch, fbDeviceId, stream);
        fbPool.free(reinterpret_cast<void*>(fallbackPtrs), fbDeviceId, stream);
      }
    } else {
      status = cublasGemmBatchedEx(*handle, transAblas, transBblas,
                                    group.N, group.M, group.K,
                                    &alpha,
                                    (const void**)group.d_B_ptrs, bCuda, lda,
                                    (const void**)group.d_A_ptrs, aCuda, ldb,
                                    &beta,
                                    (void**)group.d_C_ptrs, cCuda, ldc,
                                    batchCount,
                                    CUBLAS_COMPUTE_32F, algo);
    }
  } else {
    DSP_DIAG(EXECUTE, "batched GEMM group %d: unsupported dtype combination A=%d B=%d C=%d",
             groupIdx, (int)group.aType, (int)group.bType, (int)group.cType);
    return Status::BAD_ARGUMENTS;
  }

  if (status != CUBLAS_STATUS_SUCCESS) {
    DSP_DIAG(EXECUTE, "batched GEMM group %d: cublasGemmBatched FAILED cublas_status=%s (%d) "
              "aType=%d bType=%d cType=%d M=%d N=%d K=%d batch=%d mixedType=%d "
              "transA=%d transB=%d lda=%d ldb=%d ldc=%d",
              groupIdx, cublasStatusName(status), static_cast<int>(status),
              (int)group.aType, (int)group.bType, (int)group.cType,
              group.M, group.N, group.K, batchCount,
              (int)(group.aType != group.bType),
              (int)group.transA, (int)group.transB, lda, ldb, ldc);
    return batchedGemmFailure(
        "cublasGemmBatchedEx failed for group " + std::to_string(groupIdx) +
        ": " + cublasStatusName(status) + " (" +
        std::to_string(static_cast<int>(status)) + "), M=" +
        std::to_string(group.M) + ", N=" + std::to_string(group.N) +
        ", K=" + std::to_string(group.K) + ", batch=" +
        std::to_string(batchCount) + ", aType=" +
        std::to_string(static_cast<int>(group.aType)) + ", bType=" +
        std::to_string(static_cast<int>(group.bType)) + ", cType=" +
        std::to_string(static_cast<int>(group.cType)));
  }

  // 5. Mark outputs as device-authoritative. Pointer-stable executions skipped
  // prepare/register above, so tick their output buffers directly.
  if (!writeList.empty()) {
    NDArray::registerSpecialUse(writeList, readList);
  } else {
    for (int b = 0; b < batchCount; b++) {
      int slotIdx = group.slotIndices[b];
      NativeSlot& slot = slots_[slotIdx];
      if (slot.wiring.numOutputs >= 1) {
        int outSlotIdx = slot.wiring.outputSlotIndices[0];
        if (outSlotIdx >= 0 && outSlotIdx < totalOutputSlots_ && outputSlots_[outSlotIdx] != nullptr) {
          outputSlots_[outSlotIdx]->tickWriteDevice();
        }
      }
    }
  }

  // ── Sync-free fingerprint: record GEMM output content AFTER cublas dispatch.
  // The cublas kernel is async on stream; the XOR kernel queues after it.
  // We read the FIRST output slot's specialBuffer() — a plan-owned device buffer,
  // always valid for the plan lifetime.
  if (fpRingEnabled_) {
    int baseTrack = BUF_FP_MAX_STAGING + groupIdx;
    if (baseTrack < BUF_FP_TRACE_TRACK) {
      auto& lbC = fpLabels_[baseTrack];
      if (lbC.tag[0] == '\0') {
        snprintf(lbC.tag, sizeof(lbC.tag), "gemm[%d].out", groupIdx);
        lbC.extIdx = -1; lbC.groupIdx = groupIdx; lbC.whichAB = 2;
        int needed = baseTrack + 1;
        if (needed - BUF_FP_MAX_STAGING > fpRingGemmCount_)
          fpRingGemmCount_ = needed - BUF_FP_MAX_STAGING;
      }
      if (!group.slotIndices.empty()) {
        int slotIdx = group.slotIndices[0];
        if (slotIdx >= 0 && slotIdx < numSlots_ && slots_ != nullptr) {
          NativeSlot* slot = &slots_[slotIdx];
          if (slot->wiring.numOutputs >= 1) {
            int outSlotIdx = slot->wiring.outputSlotIndices[0];
            if (outSlotIdx >= 0 && outSlotIdx < totalOutputSlots_ &&
                outputSlots_[outSlotIdx] != nullptr) {
              const void* outPtr = DSP_BUF(outputSlots_[outSlotIdx]);
              if (outPtr != nullptr) {
                size_t bytesOut = outputSlots_[outSlotIdx]->dataBuffer()->getLenInBytes();
                recordBufFingerprintPublic(stream, executeCount_, baseTrack, outPtr, bytesOut);
              }
            }
          }
        }
      }
    }
  }

  return Status::OK;
}

// ── Cleanup ──────────────────────────────────────────────────────────────────

void NativeDynamicShapePlan::freeBatchedGemmResources() {
  const int currentDevice = sd::AffinityManager::currentDeviceId();
  for (auto& group : batchedGemmGroups_) {
    const int deviceId = group.castScratchDevice >= 0 ? group.castScratchDevice : currentDevice;
    if (group.d_A_ptrs) { memory::CudaMemoryPool::getInstance().free(reinterpret_cast<void*>(group.d_A_ptrs), deviceId); group.d_A_ptrs = nullptr; }
    if (group.d_B_ptrs) { memory::CudaMemoryPool::getInstance().free(reinterpret_cast<void*>(group.d_B_ptrs), deviceId); group.d_B_ptrs = nullptr; }
    if (group.d_C_ptrs) { memory::CudaMemoryPool::getInstance().free(reinterpret_cast<void*>(group.d_C_ptrs), deviceId); group.d_C_ptrs = nullptr; }
    if (group.h_A_ptrs) { cudaFreeHost(group.h_A_ptrs); group.h_A_ptrs = nullptr; }
    if (group.h_B_ptrs) { cudaFreeHost(group.h_B_ptrs); group.h_B_ptrs = nullptr; }
    if (group.h_C_ptrs) { cudaFreeHost(group.h_C_ptrs); group.h_C_ptrs = nullptr; }
    if (group.castScratch || group.d_castPtrs) {
      int freeDevId = group.castScratchDevice >= 0 ? group.castScratchDevice : deviceId;
      if (group.castScratch) {
        memory::CudaMemoryPool::getInstance().free(group.castScratch, freeDevId);
        group.castScratch = nullptr; group.castScratchBytes = 0;
      }
      if (group.d_castPtrs) {
        memory::CudaMemoryPool::getInstance().free(reinterpret_cast<void*>(group.d_castPtrs), freeDevId);
        group.d_castPtrs = nullptr;
      }
      group.castScratchDevice = -1;
    }
  }
  batchedGemmGroups_.clear();
  slotToBatchedGemmGroup_.clear();
}

}  // namespace graph
}  // namespace sd
