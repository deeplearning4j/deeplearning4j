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

#include <config.h>
#if HAVE_TRITON

#include <graph/gpu/TritonGraphBackend.h>
#include <graph/gpu/CapturedModuleRegistry.h>
#include <graph/CanonicalBindingLayout.h>
#include <graph/gpu/TritonGapOutputs.h>
#include <graph/gpu/TritonGraphBackend_internal.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspVerifyUtils.h>
#include <graph/DspSegmentOutputUtils.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeSlotRegion.h>
#include <system/Environment.h>
#include <system/common.h>
#include <helpers/logger.h>
#include <helpers/ShapeUtils.h>
#include <helpers/DebugHelper.h>
#include <helpers/ConstantShapeHelper.h>
#include <array/DataTypeUtils.h>
#include <array/ShapeList.h>
#include <array/DataBuffer.h>
#include <execution/KernelStatusRecord.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <graph/kernelspec/CoordinateCompactionContract.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RowDispatch.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

using namespace triton_internal;

#ifdef SD_CUDA
namespace {
struct RawBitcastDims {
  int rank = 0;
  int width = 1;
  LongType offset = 0;
  LongType shape[SD_MAX_RANK] = {};
  LongType strides[SD_MAX_RANK] = {};
};

SD_KERNEL void tritonRawBitcastCopyKernel(const uint8_t* srcBase, uint8_t* dstBase, LongType totalBytes,
                                          RawBitcastDims srcDims, RawBitcastDims dstDims) {
  const LongType idx = static_cast<LongType>(blockIdx.x) * static_cast<LongType>(blockDim.x) +
                       static_cast<LongType>(threadIdx.x);
  const LongType stride = static_cast<LongType>(gridDim.x) * static_cast<LongType>(blockDim.x);
  for (LongType byteIdx = idx; byteIdx < totalBytes; byteIdx += stride) {
    const LongType srcElemIdx = byteIdx / srcDims.width;
    const LongType srcByteInElem = byteIdx % srcDims.width;
    LongType srcOff = srcDims.offset;
    LongType rem = srcElemIdx;
    for (int d = srcDims.rank - 1; d >= 0; --d) {
      const LongType dim = srcDims.shape[d];
      const LongType coord = dim > 1 ? (rem % dim) : 0;
      if (dim > 1) rem /= dim;
      srcOff += coord * srcDims.strides[d];
    }
    const uint8_t value = srcBase[srcOff * srcDims.width + srcByteInElem];

    const LongType dstElemIdx = byteIdx / dstDims.width;
    const LongType dstByteInElem = byteIdx % dstDims.width;
    LongType dstOff = dstDims.offset;
    rem = dstElemIdx;
    for (int d = dstDims.rank - 1; d >= 0; --d) {
      const LongType dim = dstDims.shape[d];
      const LongType coord = dim > 1 ? (rem % dim) : 0;
      if (dim > 1) rem /= dim;
      dstOff += coord * dstDims.strides[d];
    }
    dstBase[dstOff * dstDims.width + dstByteInElem] = value;
  }
}

RawBitcastDims makeRawBitcastDims(NDArray* arr, int width) {
  RawBitcastDims dims;
  dims.rank = arr->rankOf();
  dims.width = width;
  dims.offset = arr->offset();
  const LongType* shape = arr->shapeOf();
  const LongType* strides = arr->stridesOf();
  for (int d = 0; d < dims.rank && d < SD_MAX_RANK; ++d) {
    dims.shape[d] = shape[d];
    dims.strides[d] = strides[d];
  }
  return dims;
}
}  // namespace
#endif

// Central stages exchange segment-owned scratch, never module-owned or
// per-op workspaces. Call after retiring every kernel's outstanding use.
template <typename Segment, typename RecordFree>
static void releaseStageWorkspace(Segment& segment, const RecordFree& recordFree) {
  for (auto& scratch : segment.stageScratch) {
    if (!scratch.device) continue;
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess ||
        (scratch.deviceId >= 0 && cudaSetDevice(scratch.deviceId) != cudaSuccess))
      THROW_EXCEPTION("Triton stage workspace release could not select its allocation device");
    cudaError_t error = cudaSuccess;
    if (!sd::memory::CudaMemoryPool::getInstance().isInCaptureWorkspace(scratch.device))
      error = freeDeviceBufferAsync(scratch.device, nullptr);
    const auto restore = cudaSetDevice(previous);
    if (error != cudaSuccess || restore != cudaSuccess)
      THROW_EXCEPTION("Triton stage workspace asynchronous release failed");
    recordFree(scratch.deviceId >= 0 ? scratch.deviceId : previous, scratch.bytes);
    scratch.device = nullptr;
    scratch.bytes = 0;
    scratch.deviceId = -1;
  }
}

// NativeDynamicShapePlan_cuda.cu: counts a host wait against the executing plan.
void noteActivePlanHostWait();

// ─── ADR-0144 / G1: data-dependent-extent compaction support ───────────────
//
// Shared with the 9-arg executeSegment(..., DynamicOutputResizer*) override
// below. resolveCompactionContractForSlot/buildCompactionOutputShapeInfo
// moved to the lane-neutral kernelspec::DynamicOutputExtents.h (G1: promoted
// out of this file so OpenVINO -- and eventually Vulkan/NVRTC/PTX -- share
// the exact same contract-resolution and shape-construction logic instead of
// re-deriving it per backend). This file keeps only what is genuinely
// CUDA-specific: the pinned-host-word + per-device-event count readback
// itself (readBackCompactionCount below), which is Triton's own
// DynamicExtentCountReader implementation, wired via
// TritonCompactionCountReader further down.
namespace {

// ADR-0144 (coordinator review FIX 2): one event PER DEVICE, lazily created
// while that device is current, reused for every later data-dependent-extent
// count readback this thread performs against that same device. A single
// thread_local scalar event (the original version of this code) is created
// on whatever device happens to be current the first time any thread calls
// this function and then stays bound to that device forever; reusing it
// against a stream on a different device makes cudaEventRecord fail with an
// invalid-resource-handle error. That is a real bug on this host (RTX 4090 +
// RTX 3070 Ti with multi-GPU segment routing), not a theoretical one. Indexed
// by device ordinal, mirroring the existing per-device event vector in
// NativeDynamicShapePlan_cuda.cu's cross-device signal path (its own
// `events.resize(signallerDevice + 1, nullptr)` growable-by-ordinal idiom).
//
// The index is read via cudaGetDevice() at the point of use rather than
// derived from the stream itself (e.g. cudaStreamGetDevice): by the time any
// executeSegment overload runs, the caller has already bound the current
// CUDA device to the segment's target device --
// impl/NativeDynamicShapePlan_cuda.cu's segment-device-binding step (its
// "Multi-GPU sharding: query the ACTUAL current device each time" comment,
// gated on targetDevice >= 0) calls cudaSetDevice(targetDevice) before any
// backend executeSegment() is reached. Verified by reading that function and
// by grepping this translation unit for cudaSetDevice: TritonGraphBackend_
// execute.cu issues none on the executeSegment call path (its only
// cudaSetDevice calls are inside the unrelated releaseStageWorkspace
// cleanup helper), so nothing between that binding step and this readback
// changes the current device -- `actualStream`, passed down from the same
// executeSegment call, is therefore always a stream owned by the device
// cudaGetDevice() reports here.
//
// The pinned host word stays single per thread (not per device): pinned
// host memory is allocated under CUDA's Unified Virtual Addressing, so it
// is a valid cudaMemcpyAsync destination from any device's stream without
// being re-registered per device. Never freed: no thread_local destructor
// is registered here, matching this translation unit's existing shutdown-
// ordering posture for other persistent device/host caches.
thread_local LongType* tl_compactionCountHostPinned = nullptr;
thread_local std::vector<cudaEvent_t> tl_compactionCountEventsByDevice;

bool ensureCompactionCountStaging(int device, cudaEvent_t& outEvent) {
  outEvent = nullptr;
  if (device < 0) {
    DSP_DIAG(EXECUTE, "ADR-0144 count readback: cudaGetDevice reported a negative device");
    return false;
  }
  if (tl_compactionCountHostPinned == nullptr) {
    cudaError_t allocErr = cudaHostAlloc(reinterpret_cast<void**>(&tl_compactionCountHostPinned),
                                         sizeof(LongType), cudaHostAllocDefault);
    if (allocErr != cudaSuccess) {
      DSP_DIAG(EXECUTE, "ADR-0144 count readback: cudaHostAlloc failed: %s", cudaGetErrorString(allocErr));
      tl_compactionCountHostPinned = nullptr;
      return false;
    }
  }
  if (tl_compactionCountEventsByDevice.size() <= static_cast<size_t>(device)) {
    tl_compactionCountEventsByDevice.resize(static_cast<size_t>(device) + 1, nullptr);
  }
  if (tl_compactionCountEventsByDevice[device] == nullptr) {
    cudaEvent_t created = nullptr;
    cudaError_t eventErr = cudaEventCreateWithFlags(&created, cudaEventDisableTiming);
    if (eventErr != cudaSuccess) {
      DSP_DIAG(EXECUTE, "ADR-0144 count readback: cudaEventCreate failed on device %d: %s",
               device, cudaGetErrorString(eventErr));
      return false;
    }
    tl_compactionCountEventsByDevice[device] = created;
  }
  outEvent = tl_compactionCountEventsByDevice[device];
  return true;
}

// Stream-ordered copy of one INT64 scratch word to the host, then a single
// event-wait (never cudaDeviceSynchronize). The caller is responsible for
// having already asserted !DebugHelper::streamIsBeingCaptured before reaching here.
bool readBackCompactionCount(const void* deviceCountWord, void* stream, LongType& outCount) {
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    DSP_DIAG(EXECUTE, "ADR-0144 count readback: cudaGetDevice failed");
    return false;
  }
  cudaEvent_t event = nullptr;
  if (!ensureCompactionCountStaging(device, event)) return false;
  cudaStream_t cudaStream = reinterpret_cast<cudaStream_t>(stream);
  cudaError_t copyErr = cudaMemcpyAsync(tl_compactionCountHostPinned, deviceCountWord, sizeof(LongType),
                                        cudaMemcpyDeviceToHost, cudaStream);
  if (copyErr != cudaSuccess) {
    DSP_DIAG(EXECUTE, "ADR-0144 count readback: cudaMemcpyAsync failed: %s", cudaGetErrorString(copyErr));
    return false;
  }
  cudaError_t recordErr = cudaEventRecord(event, cudaStream);
  if (recordErr != cudaSuccess) {
    DSP_DIAG(EXECUTE, "ADR-0144 count readback: cudaEventRecord failed on device %d: %s",
             device, cudaGetErrorString(recordErr));
    return false;
  }
  noteActivePlanHostWait();
  cudaError_t syncErr = cudaEventSynchronize(event);
  if (syncErr != cudaSuccess) {
    DSP_DIAG(EXECUTE, "ADR-0144 count readback: cudaEventSynchronize failed: %s", cudaGetErrorString(syncErr));
    return false;
  }
  outCount = *tl_compactionCountHostPinned;
  return true;
}

}  // namespace

// Triton's DynamicExtentCountReader (kernelspec::DynamicOutputExtents.h, G1):
// wraps the existing lookupCompiledSegmentGenericScratch() cache lookup and
// readBackCompactionCount() pinned-host-word readback above. Preserves every
// distinct failure string the inline version of this code used to produce,
// so retargeting executeSegment() onto the shared grow/shrink functions below
// changes no observable error text.
class TritonCompactionCountReader : public kernelspec::DynamicExtentCountReader {
 public:
  TritonCompactionCountReader(TritonGraphBackend& backend, GraphSegment& seg, NativeSlot* slots,
                              NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                              int totalOutputSlots)
      : backend_(backend),
        seg_(seg),
        slots_(slots),
        externalInputs_(externalInputs),
        numExternalInputs_(numExternalInputs),
        outputSlots_(outputSlots),
        totalOutputSlots_(totalOutputSlots) {}

  bool readBackCount(int slotIndex, const kernelspec::CoordinateCompactionContract& /*contract*/, void* stream,
                     LongType& outCount, std::string& reason) override {
    void* scratchDevice = nullptr;
    size_t scratchBytes = 0;
    bool totalScratchValid = false;
    size_t totalScratchByteOffset = 0;
    if (!backend_.lookupCompiledSegmentGenericScratch(seg_, slots_, externalInputs_, numExternalInputs_,
                                                       outputSlots_, totalOutputSlots_, slotIndex, scratchDevice,
                                                       scratchBytes, totalScratchValid, totalScratchByteOffset)) {
      reason = "no cached generic-scratch buffer for data-dependent slot " + std::to_string(slotIndex);
      return false;
    }
    // The central compactionTotalScratch contract names its buffer/element;
    // compileSegment records the segment scratch index and byte offset in
    // CompiledKernel. A successful lookup above always leaves totalScratchValid
    // true -- this mirrors the original inline check exactly rather than
    // trusting that invariant silently.
    if (!totalScratchValid) {
      reason = "compiled sub-kernel has no recorded compaction-total scratch offset for slot " +
               std::to_string(slotIndex);
      return false;
    }
    if (totalScratchByteOffset + sizeof(LongType) > scratchBytes) {
      reason = "recorded count offset exceeds the cached generic-scratch buffer for slot " +
               std::to_string(slotIndex);
      return false;
    }
    if (!readBackCompactionCount(reinterpret_cast<const uint8_t*>(scratchDevice) + totalScratchByteOffset, stream,
                                 outCount)) {
      reason = "count readback failed for data-dependent slot " + std::to_string(slotIndex);
      return false;
    }
    return true;
  }

 private:
  TritonGraphBackend& backend_;
  GraphSegment& seg_;
  NativeSlot* slots_;
  NDArray** externalInputs_;
  int numExternalInputs_;
  NDArray** outputSlots_;
  int totalOutputSlots_;
};

// ─── Diagnostic helpers ─────────────────────────────────────────────────────


// Compute a host-side metadata fingerprint without reading device contents.
// VERIFY diagnostics must not introduce blocking D2H reads in DSP execution.
static uint64_t hashSlotGpuContent(NDArray* arr, cudaStream_t stream) {
  if (!arr || !DSP_BUF(arr) || !arr->dataBuffer()) return 0;
  size_t bytes = arr->lengthOf() * arr->sizeOfT();
  uint64_t hash = FNV1A64_OFFSET_BASIS;
  void* sbuf = DSP_BUF(arr);
  mixFNV1a(hash, &sbuf, sizeof(sbuf));
  mixFNV1a(hash, &bytes, sizeof(bytes));
  auto dt = static_cast<int>(arr->dataType());
  mixFNV1a(hash, &dt, sizeof(dt));
  return hash;
}

// Log hashes of all output slots in a range [startSlot, endSlot].
// label = "GAP" or "TRITON" or "SKIP" to identify the execution phase.
static void logSlotHashes(const char* label, int startSlot, int endSlot,
                          NativeSlot* slots, NDArray** outputSlots, int totalOutputSlots,
                          cudaStream_t stream, int execCount) {
  if (!DSP_DIAG_ENABLED(VERIFY)) return;
  std::unordered_set<int> loggedSlots;
  for (int si = startSlot; si <= endSlot; si++) {
    for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
      int outIdx = slots[si].wiring.outputSlotIndices[o];
      if (outIdx < 0 || outIdx >= totalOutputSlots) continue;
      if (!loggedSlots.insert(outIdx).second) continue;  // already logged
      NDArray* arr = outputSlots[outIdx];
      if (!arr) continue;
      uint64_t hash = hashSlotGpuContent(arr, stream);
      DSP_DIAG(VERIFY, "HASH %s [%d-%d] exec=%d slot=%d (%s) hash=%016llx len=%lld dt=%d",
               label, startSlot, endSlot, execCount,
               outIdx, slots[si].ident.opName.c_str(), (unsigned long long)hash,
               (long long)arr->lengthOf(), static_cast<int>(arr->dataType()));
    }
  }
}

// Log the actuality state (isPrimaryActual / isSpecialActual) for slots in a range.
static void logActualityState(const char* label, int startSlot, int endSlot,
                              NativeSlot* slots, NDArray** outputSlots, int totalOutputSlots,
                              NDArray** externalInputs, int numExternalInputs) {
  if (!DSP_DIAG_ENABLED(VERIFY)) return;
  std::unordered_set<DataBuffer*> seen;
  int hostPrimaryCount = 0, devicePrimaryCount = 0, bothActualCount = 0, neitherCount = 0;
  for (int si = startSlot; si <= endSlot; si++) {
    // Check inputs
    for (int i = 0; i < slots[si].wiring.numInputs; i++) {
      int srcIdx = slots[si].wiring.inputSourceIndices[i];
      NDArray* arr = resolveRangeArray(srcIdx, externalInputs, numExternalInputs,
                                        outputSlots, totalOutputSlots);
      if (!arr || !arr->dataBuffer()) continue;
      auto* db = arr->dataBuffer();
      if (!seen.insert(db).second) continue;
      bool pAct = db->isPrimaryActual();
      bool sAct = db->isSpecialActual();
      if (pAct && sAct) bothActualCount++;
      else if (pAct && !sAct) hostPrimaryCount++;
      else if (!pAct && sAct) devicePrimaryCount++;
      else neitherCount++;
      // Log individual problematic cases: host-primary but not device-actual
      if (pAct && !sAct) {
        DSP_DIAG(VERIFY, "ACTUALITY %s: slot %d input[%d] srcIdx=%d HOST_PRIMARY (device stale!) "
                 "len=%lld dt=%d",
                 label, si, i, srcIdx,
                 (long long)arr->lengthOf(), static_cast<int>(arr->dataType()));
      }
    }
    // Check outputs
    for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
      int outIdx = slots[si].wiring.outputSlotIndices[o];
      if (outIdx < 0 || outIdx >= totalOutputSlots) continue;
      NDArray* arr = outputSlots[outIdx];
      if (!arr || !arr->dataBuffer()) continue;
      auto* db = arr->dataBuffer();
      if (!seen.insert(db).second) continue;
      bool pAct = db->isPrimaryActual();
      bool sAct = db->isSpecialActual();
      if (pAct && sAct) bothActualCount++;
      else if (pAct && !sAct) hostPrimaryCount++;
      else if (!pAct && sAct) devicePrimaryCount++;
      else neitherCount++;
    }
  }
  DSP_DIAG(VERIFY, "ACTUALITY %s [%d-%d]: %d buffers — %d host-primary(STALE) %d device-primary "
           "%d both %d neither",
           label, startSlot, endSlot,
           hostPrimaryCount + devicePrimaryCount + bothActualCount + neitherCount,
           hostPrimaryCount, devicePrimaryCount, bothActualCount, neitherCount);
}

// Detect buffer aliasing within and across a sub-kernel's arg mappings
// Takes individual fields because CompiledKernel is private to TritonGraphBackend.
static void detectBufferAliasing(int ki,
                                 const std::vector<TritonKernelArg>& argSlotMapping,
                                 int skStartSlot, int skEndSlot,
                                 NDArray** externalInputs, int numExternalInputs,
                                 NDArray** outputSlots, int totalOutputSlots,
                                 NativeSlot* slots, int segEndSlot) {
  if (!DSP_DIAG_ENABLED(VERIFY)) return;

  struct AddrInfo { int argIdx; int slotIndex; bool isOutput; void* addr; };
  std::vector<AddrInfo> addrInfos;

  for (int ai = 0; ai < static_cast<int>(argSlotMapping.size()); ai++) {
    auto& argMap = argSlotMapping[ai];
    if (!argMap.isTensor()) continue;
    NDArray* arr = planSourceArray(argMap.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (arr && DSP_BUF(arr)) {
      AddrInfo info;
      info.argIdx = ai;
      info.slotIndex = argMap.slotIndex;
      info.isOutput = argMap.isOutput;
      info.addr = DSP_BUF(arr);
      addrInfos.push_back(info);
    }
  }

  // Intra-kernel: check if any two args share the same address but different slots
  for (size_t a = 0; a < addrInfos.size(); a++) {
    for (size_t b = a + 1; b < addrInfos.size(); b++) {
      if (addrInfos[a].addr == addrInfos[b].addr &&
          addrInfos[a].slotIndex != addrInfos[b].slotIndex) {
        bool outputInvolved = addrInfos[a].isOutput || addrInfos[b].isOutput;
        if (outputInvolved) {
          DSP_DIAG(VERIFY, "BUFFER ALIAS: subK[%d] [%d-%d] arg[%d](slot=%d,%s) and "
                   "arg[%d](slot=%d,%s) share GPU addr %p",
                   ki, skStartSlot, skEndSlot,
                   addrInfos[a].argIdx, addrInfos[a].slotIndex,
                   addrInfos[a].isOutput ? "OUT" : "in",
                   addrInfos[b].argIdx, addrInfos[b].slotIndex,
                   addrInfos[b].isOutput ? "OUT" : "in",
                   addrInfos[a].addr);
        }
      }
    }
  }

  // Cross-slot: check if kernel output overlaps any slot OUTSIDE the kernel range
  struct OutputRange {
    uintptr_t start, end;
    int slotIndex, argIdx;
  };
  std::vector<OutputRange> outputRanges;
  for (auto& info : addrInfos) {
    if (info.isOutput && info.addr) {
      NDArray* outArr = (info.slotIndex >= 0 && info.slotIndex < totalOutputSlots)
                            ? outputSlots[info.slotIndex] : nullptr;
      size_t bytes = outArr ? (outArr->lengthOf() * outArr->sizeOfT()) : 0;
      if (bytes > 0) {
        OutputRange range;
        range.start = reinterpret_cast<uintptr_t>(info.addr);
        range.end = range.start + bytes;
        range.slotIndex = info.slotIndex;
        range.argIdx = info.argIdx;
        outputRanges.push_back(range);
      }
    }
  }

  if (!outputRanges.empty()) {
    int aliasCount = 0;
    for (int si = 0; si < totalOutputSlots; si++) {
      const int producerOp = dsp::findSegmentOutputProducer(
          slots, segEndSlot + 1, skStartSlot, skEndSlot,
          totalOutputSlots, si);
      if (producerOp >= skStartSlot && producerOp <= skEndSlot) continue;
      if (!outputSlots[si] || !DSP_BUF(outputSlots[si])) continue;
      uintptr_t extStart = reinterpret_cast<uintptr_t>(DSP_BUF(outputSlots[si]));
      size_t extBytes = outputSlots[si]->lengthOf() * outputSlots[si]->sizeOfT();
      if (extBytes == 0) continue;
      uintptr_t extEnd = extStart + extBytes;
      for (auto& outRange : outputRanges) {
        if (outRange.start < extEnd && extStart < outRange.end) {
          aliasCount++;
          if (aliasCount <= 20) {
            const int extProducerOp = dsp::findSegmentOutputProducer(
                slots, segEndSlot + 1, skStartSlot, skEndSlot,
                totalOutputSlots, si);
            const char* extSlotName = extProducerOp >= 0
                ? slots[extProducerOp].ident.opName.c_str() : "?";
            DSP_DIAG(VERIFY, "BUFFER OVERLAP: subK[%d] [%d-%d] output arg[%d](slot=%d) "
                     "[%p-%p] overlaps slot %d (%s) [%p-%p]",
                     ki, skStartSlot, skEndSlot,
                     outRange.argIdx, outRange.slotIndex,
                     reinterpret_cast<void*>(outRange.start),
                     reinterpret_cast<void*>(outRange.end),
                     si, extSlotName,
                     reinterpret_cast<void*>(extStart),
                     reinterpret_cast<void*>(extEnd));
          }
        }
      }
    }
    if (aliasCount > 0) {
      DSP_DIAG(VERIFY, "BUFFER OVERLAP SUMMARY: subK[%d] [%d-%d] %d overlapping external slots",
               ki, skStartSlot, skEndSlot, aliasCount);
    }

    // Also check DataBuffer-level aliasing: different slot arrays sharing same DataBuffer
    std::unordered_map<DataBuffer*, int> outputDbSlots;
    for (auto& info : addrInfos) {
      if (info.isOutput && info.slotIndex >= 0 && info.slotIndex < totalOutputSlots) {
        NDArray* arr = outputSlots[info.slotIndex];
        if (arr && arr->dataBuffer()) {
          outputDbSlots[arr->dataBuffer()] = info.slotIndex;
        }
      }
    }
    int dbAliasCount = 0;
    for (int si = 0; si < totalOutputSlots; si++) {
      const int producerOp = dsp::findSegmentOutputProducer(
          slots, segEndSlot + 1, skStartSlot, skEndSlot,
          totalOutputSlots, si);
      if (producerOp >= skStartSlot && producerOp <= skEndSlot) continue;
      if (!outputSlots[si] || !outputSlots[si]->dataBuffer()) continue;
      auto it = outputDbSlots.find(outputSlots[si]->dataBuffer());
      if (it != outputDbSlots.end()) {
        dbAliasCount++;
      }
    }
    if (dbAliasCount > 0) {
      DSP_DIAG(VERIFY, "DATABUFFER ALIAS SUMMARY: subK[%d] [%d-%d] %d aliased external slots",
               ki, skStartSlot, skEndSlot, dbAliasCount);
    }
  }
}

// ─── executeSegment ─────────────────────────────────────────────────────────

Status TritonGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                          NDArray** externalInputs, int numExternalInputs,
                                          NDArray** outputSlots, int totalOutputSlots,
                                          void* stream) {
  void* actualStream = (stream != nullptr) ? *static_cast<void**>(stream) : nullptr;
  auto failSegment = [&](const std::string& reason) {
    std::string message = reason + " [Triton segment " +
                          std::to_string(seg.def.startSlot) + "-" +
                          std::to_string(seg.def.endSlot) +
                          ", status=KERNEL_FAILURE (50)]";
    auto* errorRef = LaunchContext::defaultContext()->errorReference();
    errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorRef->setErrorMessage(message);
    return Status::KERNEL_FAILURE;
  };
  int execDevice = -1;
  int targetDevice = -1;
  if (seg.def.startSlot >= 0) {
    targetDevice = slots[seg.def.startSlot].targetDeviceId;
  }
  bool streamCaptureActive = false;

  cudaError_t execDeviceErr = cudaGetDevice(&execDevice);
  if (execDeviceErr != cudaSuccess) {
    DSP_DIAG(BACKEND, "TritonGraphBackend::executeSegment: cudaGetDevice failed for segment [%d-%d]: %s",
              seg.def.startSlot, seg.def.endSlot, cudaGetErrorString(execDeviceErr));
    // executeSegment runs the capture-reachable Triton sub-kernel loop (the
    // cudaStreamIsCapturing check right below exists for exactly that reason);
    // record rather than throw so an in-flight capture is never aborted.
    DebugHelper::clearExpectedCudaErrorNoexcept(execDeviceErr,
        "TritonGraphBackend_execute.cu: executeSegment cudaGetDevice failed");
    return failSegment("cudaGetDevice failed");
  }
  if (actualStream != nullptr) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(actualStream);
    streamCaptureActive = DebugHelper::streamIsBeingCaptured(&s);
  }

  auto& execEnv = Environment::getInstance();
  // Must match the dtype hash used at compileSegment time so INT8 and FLOAT32
  // kernels for the same shapes map to distinct cache entries.
  SegmentCacheKey key(seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, execDevice,
                      execEnv.tritonGraphCapture(), &seg,
                      computeSegInternalDtypeHash(slots, seg.def.startSlot, seg.def.endSlot, externalInputs,
                                                  numExternalInputs, outputSlots, totalOutputSlots));

  CompiledSegment* compiledSeg = nullptr;
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto it = cache_.find(key);
    if (it == cache_.end()) {
      compiledSeg = findCompiledSegmentForLiveSegment(key);
      if (compiledSeg != nullptr) {
        DSP_DIAG(EXECUTE,
                 "TritonGraphBackend::executeSegment: recovered live segment [%d-%d] "
                 "after process-global Triton config changed",
                 seg.def.startSlot, seg.def.endSlot);
      }
    } else {
      compiledSeg = &it->second;
    }
    if (compiledSeg == nullptr) {
      int cachedDeviceId = -999;
      const size_t indexedDtypeHash = lookupDtypeHash(
          seg.def.startSlot, seg.def.endSlot,
          seg.def.shapeKeyState.compiledShapeKey, execDevice, &seg);
      int liveSegmentCandidates = 0;
      std::string candidateSummary;
      for (const auto& entry : cache_) {
        const SegmentCacheKey& cached = entry.first;
        if (cached.startSlot == seg.def.startSlot &&
            cached.endSlot == seg.def.endSlot &&
            cached.segmentInstance == &seg) {
          liveSegmentCandidates++;
          if (candidateSummary.size() < 1024) {
            if (!candidateSummary.empty()) candidateSummary += ",";
            candidateSummary += "{shape=" + std::to_string(cached.shapeKey)
                + ",device=" + std::to_string(cached.deviceId)
                + ",dtype=" + std::to_string(cached.segInternalDtypeHash)
                + ",graphCapture=" + std::to_string(cached.graphCapture ? 1 : 0)
                + "}";
          }
          if (cached.shapeKey == seg.def.shapeKeyState.compiledShapeKey) {
            cachedDeviceId = cached.deviceId;
          }
        }
      }
      if (cachedDeviceId != -999) {
        DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSegment: kernel cache miss for segment [%d-%d] "
                 "(shapeKey=%lld, activeDevice=%d, targetDeviceId=%d). "
                 "Found compiled kernel for deviceId=%d but cross-device module reuse is disallowed.",
                 seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, execDevice, targetDevice, cachedDeviceId);
      } else {
        DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSegment: no compiled kernel for segment [%d-%d] "
                 "(shapeKey=%lld, deviceId=%d). "
                 "Cache has %zu entries:",
                 seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, execDevice,
                 cache_.size());
        for (const auto& entry : cache_) {
          DSP_DIAG(EXECUTE, "  cached: [%d-%d] shapeKey=%lld dev=%d",
                   entry.first.startSlot, entry.first.endSlot, entry.first.shapeKey,
                   entry.first.deviceId);
        }
      }
      std::string reason = cachedDeviceId != -999 && cachedDeviceId != execDevice
          ? "compiled kernel is on another device"
          : "compiled kernel cache entry is missing";
      reason += " requested={shape="
          + std::to_string(seg.def.shapeKeyState.compiledShapeKey)
          + ",device=" + std::to_string(execDevice)
          + ",dtype=" + std::to_string(key.segInternalDtypeHash)
          + ",indexedDtype=" + std::to_string(indexedDtypeHash)
          + ",graphCapture=" + std::to_string(key.graphCapture ? 1 : 0)
          + "} liveSegmentCandidates=" + std::to_string(liveSegmentCandidates)
          + " [" + candidateSummary + "]";
      return failSegment(reason);
    }
  }

#ifdef SD_CUDA
  if (compiledSeg->rawBufferCopy) {
    const NativeSlot& slot = slots[seg.def.startSlot];
    if (slot.wiring.numInputs < 1 || slot.wiring.inputSourceIndices == nullptr ||
        slot.wiring.numOutputs < 1 || slot.wiring.outputSlotIndices == nullptr) {
      return failSegment("raw-buffer layout slot is missing source or destination wiring");
    }
    const int srcIdx = slot.wiring.inputSourceIndices[0];
    const int dstIdx = slot.wiring.outputSlotIndices[0];
    NDArray* src = nullptr;
    if (srcIdx >= 0 && outputSlots != nullptr && srcIdx < totalOutputSlots) src = outputSlots[srcIdx];
    else if (srcIdx < 0 && externalInputs != nullptr && -(srcIdx + 1) < numExternalInputs)
      src = externalInputs[-(srcIdx + 1)];
    NDArray* dst =
        (dstIdx >= 0 && outputSlots != nullptr && dstIdx < totalOutputSlots) ? outputSlots[dstIdx] : nullptr;
    if (src == nullptr || dst == nullptr) {
      return failSegment("raw-buffer layout slot has null source or destination array");
    }
    auto cudaStream = reinterpret_cast<cudaStream_t>(actualStream);
    if (!compiledSeg->rawBufferReinterpret) {
      // linear_copy raw-byte transport: matches native DataBuffer::memcpy(dst, src, 0, 0).
      if (src->dataBuffer() != dst->dataBuffer()) {
        const LongType bytes = std::min(src->dataBuffer()->getLenInBytes(), dst->dataBuffer()->getLenInBytes());
        if (bytes > 0) {
          if (!streamCaptureActive) {
            src->syncToDevice();
            dst->dataBuffer()->allocateSpecial();
          }
          const void* srcPtr = src->dataBuffer()->special();
          void* dstPtr = dst->dataBuffer()->special();
          if (srcPtr == nullptr || dstPtr == nullptr) {
            return failSegment("linear_copy raw-buffer device pointer is null");
          }
          cudaError_t err = cudaMemcpyAsync(dstPtr, srcPtr, static_cast<size_t>(bytes),
                                            cudaMemcpyDeviceToDevice, cudaStream);
          if (err != cudaSuccess) {
            return failSegment(std::string("linear_copy raw-buffer cudaMemcpyAsync failed: ") +
                               cudaGetErrorString(err));
          }
          dst->tickWriteDevice();
        }
      }
    } else {
      // bitcast equal/unequal-width reinterpretation in logical element order.
      if (src->isEmpty()) {
        if (!dst->isEmpty()) return failSegment("bitcast input is empty while output is non-empty");
      } else {
        const LongType inLen = src->lengthOf();
        const LongType outLen = dst->lengthOf();
        const size_t inWidth = DataTypeUtils::sizeOfElement(src->dataType());
        const size_t outWidth = DataTypeUtils::sizeOfElement(dst->dataType());
        if (inWidth == 0 || outWidth == 0 ||
            static_cast<size_t>(inLen) * inWidth != static_cast<size_t>(outLen) * outWidth) {
          return failSegment("bitcast raw-buffer byte count mismatch between input and output");
        }
        if (src->rankOf() > SD_MAX_RANK || dst->rankOf() > SD_MAX_RANK) {
          return failSegment("bitcast raw-buffer rank exceeds SD_MAX_RANK");
        }
        if (!streamCaptureActive) {
          src->syncToDevice();
          dst->dataBuffer()->allocateSpecial();
        }
        const auto* srcBase = static_cast<const uint8_t*>(src->dataBuffer()->special());
        auto* dstBase = static_cast<uint8_t*>(dst->dataBuffer()->special());
        if (srcBase == nullptr || dstBase == nullptr) {
          return failSegment("bitcast raw-buffer device pointer is null");
        }
        const LongType totalBytes = static_cast<LongType>(static_cast<size_t>(inLen) * inWidth);
        const RawBitcastDims srcDims = makeRawBitcastDims(src, static_cast<int>(inWidth));
        const RawBitcastDims dstDims = makeRawBitcastDims(dst, static_cast<int>(outWidth));
        const int threads = 256;
        const int blocks = static_cast<int>(std::min<LongType>((totalBytes + threads - 1) / threads, 65535));
        tritonRawBitcastCopyKernel<<<blocks, threads, 0, cudaStream>>>(srcBase, dstBase, totalBytes, srcDims, dstDims);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
          return failSegment(std::string("bitcast raw-buffer kernel launch failed: ") + cudaGetErrorString(err));
        }
        dst->tickWriteDevice();
      }
    }
    gpuArtifactLaunched(compiledSeg->evidence, actualStream);
    return Status::OK;
  }

  if (compiledSeg->preallocReadyEvent != nullptr && !streamCaptureActive) {
    auto waitErr = cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(actualStream),
                                       reinterpret_cast<cudaEvent_t>(compiledSeg->preallocReadyEvent), 0);
    if (waitErr != cudaSuccess) {
      DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSegment: pre-allocation event wait failed for [%d-%d]: %s",
                seg.def.startSlot, seg.def.endSlot, cudaGetErrorString(waitErr));
      // Guarded by !streamCaptureActive above: never reached during capture.
      DebugHelper::clearExpectedCudaError(waitErr,
          "TritonGraphBackend_execute.cu: executeSegment pre-allocation event wait failed");
      return failSegment("pre-allocation event wait failed");
    }
  } else if (compiledSeg->preallocReadyEvent != nullptr) {
    DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSegment: pre-allocation event already ordered before capture for [%d-%d]",
              seg.def.startSlot, seg.def.endSlot);
  }
#endif

  bool tritonSkipKernels = Environment::getInstance().tritonSkipKernels();
  bool tritonVerifyKernels = Environment::getInstance().tritonVerifyKernels();
  int tritonMaxSubKernelIndex = Environment::getInstance().tritonMaxSubKernelIndex();
  bool tritonVerifyFullSnapshot = Environment::getInstance().tritonVerifyFullSnapshot();
  if (tritonVerifyKernels || tritonVerifyFullSnapshot) {
    // The env flags were explicitly set, but host-snapshot verify is unsupported on the async-only
    // DSP path. Surface the ignored request once (not per-segment) rather than silently, then disable.
    static bool verifyUnsupportedWarned = false;
    if (!verifyUnsupportedWarned) {
      verifyUnsupportedWarned = true;
      sd_printf("TRITON VERIFY: ND4J_TRITON_VERIFY_KERNELS / _FULL_SNAPSHOT are not supported on the "
                "async-only DSP execution path; verify is disabled for this run.\n");
    }
    tritonVerifyKernels = false;
    tritonVerifyFullSnapshot = false;
  }

  DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "TritonGraphBackend::executeSegment: segment [%d-%d] launching %d sub-kernels "
               "(orderedRanges=%d, targetDeviceId=%d, activeDevice=%d, skipKernels=%d, verifyKernels=%d, "
               "maxSubKernelIdx=%d, fullSnapshot=%d, execCount=%d)",
               seg.def.startSlot, seg.def.endSlot,
               static_cast<int>(compiledSeg->subKernels.size()),
               static_cast<int>(compiledSeg->orderedRanges.size()),
               targetDevice, execDevice,
               tritonSkipKernels ? 1 : 0, tritonVerifyKernels ? 1 : 0,
               tritonMaxSubKernelIndex, tritonVerifyFullSnapshot ? 1 : 0,
               seg.exec.executionCount);

  // Consolidated arg table: do ONE H2D memcpy for all sub-kernels' arg tables.
  // IMPORTANT: Must pre-allocate output arrays and sync inputs BEFORE populating
  // the arg table, because allocateSpecial() in syncToDevice/syncToSpecial may
  // change specialBuffer() pointers.  Without this prepare pass, the consolidated
  // H2D would bake stale/null pointers into the CUDA graph.
  bool useConsolidated = compiledSeg->useConsolidatedArgTable;
  bool consolidatedArgsCopied = false;
  if (useConsolidated && compiledSeg->consolidatedArgTableHostPinned &&
      compiledSeg->consolidatedArgTableDevice &&
      compiledSeg->consolidatedArgTableBytes > 0) {

    // ── Phase 1: Prepare pass — pre-allocate outputs + sync inputs ──
    // This ensures all arrays have valid specialBuffer() pointers before
    // we populate the consolidated arg table.
    //  During CUDA graph capture, skip pre-allocation and input syncing.
    // The pre-capture warmup execution already allocated all outputs and synced
    // all inputs. Allocating during capture creates MemAlloc graph nodes with
    // addresses that become stale on replay. Input syncing is also unnecessary
    // since the pre-capture path already synced everything.
    if (!streamCaptureActive) {
      for (size_t ki = 0; ki < compiledSeg->subKernels.size(); ki++) {
        auto& sk = compiledSeg->subKernels[ki];
        if (!sk.useIndirectArgs) continue;

        // Pre-allocate output arrays for slots that don't have arrays yet
        for (auto& argMapping : sk.argSlotMapping) {
          if (!argMapping.isOutput) continue;
          if (argMapping.slotIndex < 0 || argMapping.slotIndex >= totalOutputSlots) continue;
          if (outputSlots[argMapping.slotIndex] != nullptr) continue;
          if (argMapping.shape.empty()) continue;
          std::vector<LongType> shapeVec(argMapping.shape.begin(), argMapping.shape.end());
          // The slot's array is seen by the graph, so it takes the LIVE dtype; a
          // storage-view argument's dtype is only how the kernel reads those bytes.
          kernelspec::SlotOperand outputOperand;
          outputOperand.type = argMapping.dtype;
          outputOperand.liveType = argMapping.liveType;
          const DataType outputLiveType = kernelspec::operandLiveType(outputOperand);
          auto* newArr = new NDArray('c', shapeVec, outputLiveType, LaunchContext::defaultContext());
          outputSlots[argMapping.slotIndex] = newArr;
          if (seg.slotArrayCache) {
            seg.slotArrayCache[argMapping.slotIndex] = newArr;
          }
          void* rawSpecial = newArr->dataBuffer() != nullptr ? newArr->dataBuffer()->special() : nullptr;
          DSP_DIAG(MEMORY, "CONSOL PRE-ALLOC: subK[%zu] slot %d shape=[%s] dtype=%d specialBuf=%p",
                   ki, argMapping.slotIndex,
                   [&]() -> std::string {
                     std::string s;
                     for (size_t d = 0; d < shapeVec.size(); d++) {
                       if (d > 0) s += ",";
                       s += std::to_string(shapeVec[d]);
                     }
                     return s;
                   }().c_str(),
                   static_cast<int>(outputLiveType), rawSpecial);
        }

        std::vector<NDArray*> prepareReads;
        std::vector<NDArray*> prepareWrites;
        for (auto& argMapping : sk.argSlotMapping) {
          if (!argMapping.isTensor()) continue;
          NDArray* arr = planSourceArray(argMapping.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
          if (arr && arr->lengthOf() > 0) {
            if (argMapping.isOutput) {
              prepareWrites.push_back(arr);
            } else {
              prepareReads.push_back(arr);
            }
          }
        }
        if (!prepareReads.empty() || !prepareWrites.empty()) {
          NDArray::prepareSpecialUse(prepareWrites, prepareReads);
        }
      }
    }

    // Same-stream ordering is sufficient here: input syncs and allocation
    // work were enqueued before the arg-table H2D, so no host stream drain is
    // needed before reading the stable device pointer values.

    // ── Phase 2: Populate consolidated arg table with post-sync pointers ──
    // Size the alias arena for every sub-kernel first: growing it inside the
    // loop would leave earlier published rows on the previous arena.
    if (!streamCaptureActive) {
      auto arenaStatus = reserveAliasArena(*compiledSeg, externalInputs, numExternalInputs,
                                           outputSlots, totalOutputSlots, actualStream);
      if (arenaStatus != Status::OK) return arenaStatus;
    }
    for (size_t ki = 0; ki < compiledSeg->subKernels.size(); ki++) {
      auto& sk = compiledSeg->subKernels[ki];
      if (!sk.useIndirectArgs || !sk.cachedArgTableHostPinned ||
          std::any_of(sk.argSlotMapping.begin(), sk.argSlotMapping.end(),
                      [](const TritonKernelArg& arg) { return arg.isRuntimeState(); })) continue;
      int numArgs = static_cast<int>(sk.argSlotMapping.size());
      std::vector<void*> preparedPointers(numArgs);

      for (int ai = 0; ai < numArgs; ai++) {
        auto& argMap = sk.argSlotMapping[ai];
        if (argMap.isStatusRecord()) {
          // The device's kernel status record: fixed for the device's life.
          preparedPointers[ai] = kernelStatusDeviceWords(LaunchContext::defaultContext());
          if (!preparedPointers[ai]) return failSegment("the device has no kernel status record");
          continue;
        }
        if (argMap.isScratch()) {
          if (argMap.scratchIndex < 0 ||
              argMap.scratchIndex >= static_cast<int>(compiledSeg->stageScratch.size()))
            return failSegment("consolidated stage scratch index is invalid");
          preparedPointers[ai] = compiledSeg->stageScratch[static_cast<size_t>(argMap.scratchIndex)].device;
          if (!preparedPointers[ai]) return failSegment("consolidated stage scratch is not allocated");
          continue;
        }
        NDArray* arr = planSourceArray(argMap.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
        if (!arr) return failSegment("argument array is null before consolidated publication");
        void* sbuf = arr->specialBuffer();
        if (!sbuf && (arr->isEmpty() || arr->lengthOf() == 0))
          sbuf = getDummyDevicePtrForDevice(execDevice, streamCaptureActive);
        if (!sbuf) return failSegment("argument pointer is null before consolidated publication");
        preparedPointers[ai] = sbuf;
      }
      auto aliasStatus = prepareAliasBindings(*compiledSeg, sk, preparedPointers, externalInputs,
          numExternalInputs, outputSlots, totalOutputSlots, actualStream, streamCaptureActive);
      if (aliasStatus != Status::OK) return aliasStatus;
      publishArgumentPointers(*compiledSeg, sk, preparedPointers, streamCaptureActive);

      // Log all arg addresses for ALL sub-kernels when VERIFY is enabled.
      // Observation only (DSP_BUF, INC-a446361bea71): specialBuffer() could
      // syncToDevice on a cross-device buffer and poison an active capture, so
      // the addresses are read raw and the log is legal in every phase.
      if (DSP_DIAG_ENABLED(VERIFY)) {
        for (int ai = 0; ai < numArgs; ai++) {
          auto& am = sk.argSlotMapping[ai];
          if (!am.isTensor()) continue;
          NDArray* a = planSourceArray(am.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
          DSP_DIAG(VERIFY, "CONSOL ARG TABLE: subK[%d] [%d-%d] arg[%d] slot=%d %s gpuAddr=%p "
                   "len=%lld bytes=%zu dbAddr=%p dbBytes=%lld pAct=%d sAct=%d",
                   (int)ki, sk.startSlot_, sk.endSlot_, ai, am.slotIndex,
                   am.isOutput ? "OUT" : "in",
                   DSP_BUF(a),
                   a ? (long long)a->lengthOf() : 0LL,
                   a ? (size_t)(a->lengthOf() * a->sizeOfT()) : 0,
                   a ? static_cast<void*>(a->dataBuffer()) : nullptr,
                   a && a->dataBuffer() ? (long long)a->dataBuffer()->getLenInBytes() : 0LL,
                   a && a->dataBuffer() ? (a->dataBuffer()->isPrimaryActual() ? 1 : 0) : -1,
                   a && a->dataBuffer() ? (a->dataBuffer()->isSpecialActual() ? 1 : 0) : -1);
        }
      }

      // Buffer aliasing detection for this sub-kernel. Observation only
      // (DSP_BUF, INC-a446361bea71), so it is legal during capture as well.
      detectBufferAliasing(static_cast<int>(ki),
                           sk.argSlotMapping, sk.startSlot_, sk.endSlot_,
                           externalInputs, numExternalInputs,
                           outputSlots, totalOutputSlots,
                           slots, seg.def.endSlot);
    }

    // ── Phase 3: Single consolidated H2D ──
    // SKIP during stream capture: each island's CUDA graph must NOT bake in a
    // full-segment consolidated H2D. At replay, gap ops between islands may
    // change output buffer addresses. If the graph re-executes the consolidated
    // H2D, it overwrites the device arg table with stale pre-loop addresses,
    // causing island B+ to read wrong data. Per-kernel H2D (line ~707) is safe
    // during capture — it uses per-kernel pinned/device buffers that are
    // interior pointers into the consolidated table, updated by
    // refreshArgTablesForReplay() + copyConsolidatedArgTableToDevice() at replay.
    if (!streamCaptureActive) {
      auto memcpyErr = cudaMemcpyAsync(
          compiledSeg->consolidatedArgTableDevice,
          compiledSeg->consolidatedArgTableHostPinned,
          compiledSeg->consolidatedArgTableBytes,
          cudaMemcpyHostToDevice,
          reinterpret_cast<cudaStream_t>(actualStream));
      if (memcpyErr != cudaSuccess) {
        DSP_DIAG(MEMORY, "TritonGraphBackend: consolidated arg table H2D failed (%zu bytes): %s",
                  compiledSeg->consolidatedArgTableBytes, cudaGetErrorString(memcpyErr));
        return failSegment("consolidated argument submission failed");
      } else {
        if (!streamCaptureActive && !compiledSeg->subKernels.empty())
          recordSegmentArgumentSubmissionAfterCaptureCheck(*compiledSeg, actualStream);
        size_t aliasCount = 0;
        if (DSP_DIAG_ENABLED(VERIFY)) {
          for (auto& kernel : compiledSeg->subKernels) aliasCount += kernel.aliasBindings.size();
        }
        DSP_DIAG(VERIFY, "TRITON_CONSOLIDATED_SUBMISSION: seg[%d-%d] bytes=%zu aliases=%zu",
                 seg.def.startSlot, seg.def.endSlot, compiledSeg->consolidatedArgTableBytes, aliasCount);
        consolidatedArgsCopied = true;
        DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "TritonGraphBackend: consolidated arg table H2D: 1 copy of %zu bytes "
                     "(replaces %d per-kernel copies) for seg[%d-%d]",
                     compiledSeg->consolidatedArgTableBytes,
                     static_cast<int>(compiledSeg->subKernels.size()),
                     seg.def.startSlot, seg.def.endSlot);
      }
    } else {
      // During capture, executeSingleKernel records one H2D node per captured
      // sub-kernel so each island uploads only its own current rows.  Those
      // rows are interior offsets into this ONE pinned allocation, however;
      // only the allocation base may be handed to the replay handle.  Trying
      // to relinquish/free each interior pointer corrupts the mailbox lifetime.
      if (!compiledSeg->consolidatedArgTableCaptureOwned) {
        auto& memPool = sd::memory::CudaMemoryPool::getInstance();
        if (!memPool.relinquishPinnedHost(compiledSeg->consolidatedArgTableHostPinned)) {
          DSP_DIAG(EXECUTE,
                   "TritonGraphBackend: consolidated arg table base %p was not a tracked "
                   "pinned allocation during capture for seg[%d-%d]",
                   compiledSeg->consolidatedArgTableHostPinned,
                   seg.def.startSlot, seg.def.endSlot);
          return failSegment("consolidated argument table ownership transfer failed");
        }
        tl_capturedHostPtrs.push_back(compiledSeg->consolidatedArgTableHostPinned);
        compiledSeg->consolidatedArgTableCaptureOwned = true;
        for (auto& subKernel : compiledSeg->subKernels) {
          if (subKernel.useIndirectArgs) {
            subKernel.cachedArgTableCaptureOwned = true;
          }
        }
        DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                     "TritonGraphBackend: consolidated arg table base %p baked into "
                     "capture for seg[%d-%d] — ownership -> captured graph",
                     compiledSeg->consolidatedArgTableHostPinned,
                     seg.def.startSlot, seg.def.endSlot);
      }
      if (compiledSeg->argTableBakedInCapture) {
        // A whole-segment capture already recorded one consolidated copy at
        // its start (bakeConsolidatedArgTableIntoCapture) and no live gap can
        // change an address before these kernels run: no per-kernel copies.
        consolidatedArgsCopied = true;
      } else {
        // Per-kernel H2D via executeSingleKernel (argTablePreCopied=false).
        DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                     "TritonGraphBackend: SKIP consolidated H2D during capture — per-kernel H2D will be used");
      }
    }
  }

  // Island slot range filter: when set, only launch sub-kernels within
  // [tl_islandSlotMin, tl_islandSlotMax]. Used by composite capture to capture
  // one Triton island at a time without capturing other islands in the segment.
  // tl_islandSlotMin > tl_islandSlotMax means no filter (normal execution).
  bool islandFilterActive = (tl_islandSlotMin <= tl_islandSlotMax);

  if (streamCaptureActive) {
    DSP_DIAG(EXECUTE, "CAPTURE_EXEC_ENTRY: seg[%d-%d] islandFilter=%d filterRange=[%d-%d] "
             "subKernels=%d consolidatedArgsCopied=%d",
             seg.def.startSlot, seg.def.endSlot,
             islandFilterActive ? 1 : 0, tl_islandSlotMin, tl_islandSlotMax,
             static_cast<int>(compiledSeg->subKernels.size()),
             consolidatedArgsCopied ? 1 : 0);
  }

  int captureFilteredCount = 0, captureLaunchedCount = 0, captureSkippedCount = 0, captureElidedCount = 0;
  int nextSlotToRun = seg.def.startSlot;

  // Optional per-kernel / per-gap GPU profiler (zero overhead when off).
  // Active only during non-capturing full-segment execution when DSP_DIAG_TIMING
  // is at FULL level, giving exact per-op GPU elapsed microseconds on CUDA.
  struct CudaGpuProfEntry {
    std::string label;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
  };
  struct CudaGpuProfGuard {
    std::vector<CudaGpuProfEntry> entries;
    ~CudaGpuProfGuard() {
      for (auto& e : entries) {
        if (e.start) cudaEventDestroy(e.start);
        if (e.stop) cudaEventDestroy(e.stop);
      }
    }
  } gpuProf;
  const bool cudaGpuProfileActive =
      !streamCaptureActive && !islandFilterActive && actualStream != nullptr &&
      DSP_DIAG_ENABLED(TIMING) &&
      DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL &&
      seg.exec.executionCount <= 2;
  cudaStream_t profStream = cudaGpuProfileActive
      ? reinterpret_cast<cudaStream_t>(actualStream) : nullptr;
  auto makeOpRangeLabel = [&](const char* kind, int firstSlot, int lastSlot,
                              unsigned int gx, unsigned int bx, const std::string& kName) -> std::string {
    std::string lbl(kind);
    lbl += ":";
    int shown = 0;
    for (int s = firstSlot; s <= lastSlot && shown < 3; ++s) {
      if (s < 0) continue;
      if (shown > 0) lbl += "+";
      lbl += slots[s].ident.opName;
      ++shown;
    }
    if (lastSlot - firstSlot + 1 > 3) {
      lbl += "+(" + std::to_string(lastSlot - firstSlot + 1) + ")";
    }
    if (gx > 0 || bx > 0) {
      lbl += " g=" + std::to_string(gx) + " b=" + std::to_string(bx);
    }
    if (kName.find("_s0_matmul") != std::string::npos) {
      lbl += " [ptx_mm]";
    }
    return lbl;
  };
  auto profBegin = [&](const std::string& label) -> size_t {
    if (!cudaGpuProfileActive) return static_cast<size_t>(-1);
    CudaGpuProfEntry entry;
    entry.label = label;
    if (cudaEventCreate(&entry.start) != cudaSuccess ||
        cudaEventCreate(&entry.stop) != cudaSuccess) {
      if (entry.start) cudaEventDestroy(entry.start);
      if (entry.stop) cudaEventDestroy(entry.stop);
      return static_cast<size_t>(-1);
    }
    cudaEventRecord(entry.start, profStream);
    gpuProf.entries.push_back(std::move(entry));
    return gpuProf.entries.size() - 1;
  };
  auto profEnd = [&](size_t idx) {
    if (idx != static_cast<size_t>(-1) && idx < gpuProf.entries.size() && gpuProf.entries[idx].stop) {
      cudaEventRecord(gpuProf.entries[idx].stop, profStream);
    }
  };

  // Output slots of every data-dependent slot that ran natively earlier in this
  // segment (an ordered gap, or a skipped sub-kernel's range). The native op
  // sizes its own output to the exact extent. A later sub-kernel reads its
  // operands at the extents it was emitted with, so one that reads such an
  // output at a different extent would address elements the producer never
  // wrote; it fails closed instead (TritonCpuGraphBackend applies the same check).
  std::vector<int> narrowedOutputs;
  auto noteNativeDataDependentOutputs = [&](int first, int last) {
    for (int s = first; s <= last; ++s) {
      if (!slots[s].hasDynamicOutputSize()) continue;
      for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
        const int outputSlot = slots[s].wiring.outputSlotIndices[o];
        if (outputSlot >= 0) narrowedOutputs.push_back(outputSlot);
      }
    }
  };

  for (int i = 0; i < (int)compiledSeg->subKernels.size(); i++) {
    auto& subKernel = compiledSeg->subKernels[i];

    // Island capture filter: skip sub-kernels outside the requested island range.
    // During normal execution (no filter), islandFilterActive is false and all
    // sub-kernels execute. During per-island capture, only the target island's
    // sub-kernels are captured; others are skipped to avoid capturing incorrect
    // kernels into the island-specific graph.
    if (islandFilterActive &&
        (subKernel.endSlot_ < tl_islandSlotMin ||
         subKernel.startSlot_ > tl_islandSlotMax)) {
      DSP_DIAG(EXECUTE, "ISLAND_FILTER_SKIP: sub-kernel [%d-%d] outside island [%d-%d] — skipped",
               subKernel.startSlot_, subKernel.endSlot_, tl_islandSlotMin, tl_islandSlotMax);
      captureFilteredCount++;
      nextSlotToRun = subKernel.endSlot_ + 1;
      continue;
    }

    // When island filter is active, any filtered sub-kernels that precede the island
    // set nextSlotToRun past their end slot (into the pre-island gap). Those gap slots
    // were already executed by the outer composite loop BEFORE capture was started,
    // so re-executing them here — while tl_graphExecutionActive=true — would run
    // non-capture-safe ops on the active capture stream and invalidate it (err=901).
    // Clamp nextSlotToRun to tl_islandSlotMin so the gap-check below only fires for
    // gaps that are genuinely INSIDE the island, not for pre-island gaps.
    if (islandFilterActive && nextSlotToRun < tl_islandSlotMin) {
      DSP_DIAG(EXECUTE, "ISLAND_GAP_CLAMP: nextSlotToRun %d clamped to tl_islandSlotMin %d (pre-island gap already executed by outer loop)",
               nextSlotToRun, tl_islandSlotMin);
      nextSlotToRun = tl_islandSlotMin;
    }

    if (nextSlotToRun < subKernel.startSlot_) {
      // Log actuality state BEFORE gap execution
      logActualityState("PRE_GAP", nextSlotToRun, subKernel.startSlot_ - 1, slots,
                        outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
      if (!orderedRangeExecutor_) {
        // Not a recoverable runtime condition: this backend was ADMITTED to run
        // seg[startSlot-endSlot] (TritonGraphBackend::planningPolicy() said yes),
        // which means build must be able to execute it -- admission == build. A
        // missing executor here means some Triton execute() call site reached
        // executeSegment() without first installing the gap executor
        // buildTritonOrderedRangeExecutor() constructs (NativeDynamicShapePlan.h/
        // NativeDynamicShapePlan_gpubackend.cu). Known installers today:
        // segDispatchCaptureOrDirect's capture/direct dispatch, and ADR-0144's
        // data-dependent-extent lane in executeSegmentWithSpecificBackend
        // (NativeDynamicShapePlan_segments.cpp). Fail loudly instead of returning
        // a generic status=50 so the missing installer is found immediately.
        DSP_THROW_SEG(FALLBACK, seg.def.startSlot,
            "TritonGraphBackend::executeSegment: ordered range executor is missing "
            "for native gap [%d-%d] before sub-kernel [%d-%d] in seg[%d-%d] -- "
            "admission/build mismatch: this backend was admitted to run this range "
            "but was invoked without buildTritonOrderedRangeExecutor() installed",
            nextSlotToRun, subKernel.startSlot_ - 1, subKernel.startSlot_,
            subKernel.endSlot_, seg.def.startSlot, seg.def.endSlot);
      }
      const size_t gapProfIdx = cudaGpuProfileActive
          ? profBegin(makeOpRangeLabel("GAP", nextSlotToRun, subKernel.startSlot_ - 1, 0, 0, ""))
          : static_cast<size_t>(-1);
      auto gapStatus = orderedRangeExecutor_(nextSlotToRun, subKernel.startSlot_ - 1);
      profEnd(gapProfIdx);
      if (gapStatus != Status::OK) {
        DSP_DIAG(FALLBACK,
                 "TritonGraphBackend::executeSegment: ordered native range [%d-%d] failed with %s (%d)",
                 nextSlotToRun, subKernel.startSlot_ - 1,
                 dsp::dspStatusName(gapStatus), static_cast<int>(gapStatus));
        return gapStatus;
      }
      noteNativeDataDependentOutputs(nextSlotToRun, subKernel.startSlot_ - 1);
      // markOrderedRangeDeviceCurrent DISABLED: orderedRangeExecutor_ already handles
      // actuality via prepareSpecialUse/registerSpecialUse inside executeSegmentSlotBySlot.
      // readSpecial()/writeSpecial() here is redundant and poisons frozen constant flags.
      DSP_DIAG(EXECUTE, "markOrderedRangeDeviceCurrent SKIPPED (orderedRangeExecutor handled actuality) [%d-%d]",
               nextSlotToRun, subKernel.startSlot_ - 1);

      // ── Post-gap consolidated arg table re-copy ──
      // Gap ops (reshape, permute, view ops) update outputSlots[] with new NDArray
      // wrappers whose specialBuffer() may differ from the addresses baked into the
      // consolidated arg table during Phase 2 (before any sub-kernels launched).
      // Without this re-copy, subsequent Triton sub-kernels read from the stale GPU
      // arg table and use capture-time buffer addresses instead of the fresh ones
      // installed by the gap op. This causes the first post-capture direct execution
      // to produce identical output to the capture — the "stale RESHAPE_MATMUL" bug.
      if (consolidatedArgsCopied && useConsolidated &&
          compiledSeg->consolidatedArgTableHostPinned &&
          compiledSeg->consolidatedArgTableDevice &&
          compiledSeg->consolidatedArgTableBytes > 0 &&
          !streamCaptureActive) {
        // Re-populate host-pinned arg table entries for ALL subsequent sub-kernels
        // (gap may have changed slot pointers that are inputs to any of them).
        auto arenaStatus = reserveAliasArena(*compiledSeg, externalInputs, numExternalInputs,
                                             outputSlots, totalOutputSlots, actualStream);
        if (arenaStatus != Status::OK) return arenaStatus;
        for (size_t rki = i; rki < compiledSeg->subKernels.size(); rki++) {
          auto& rsk = compiledSeg->subKernels[rki];
          if (!rsk.useIndirectArgs || !rsk.cachedArgTableHostPinned ||
              std::any_of(rsk.argSlotMapping.begin(), rsk.argSlotMapping.end(),
                          [](const TritonKernelArg& arg) { return arg.isRuntimeState(); })) continue;
          int numArgs = static_cast<int>(rsk.argSlotMapping.size());
          std::vector<void*> preparedPointers(numArgs);
          for (int ai = 0; ai < numArgs; ai++) {
            auto& argMap = rsk.argSlotMapping[ai];
            if (argMap.isStatusRecord()) {
              preparedPointers[ai] = kernelStatusDeviceWords(LaunchContext::defaultContext());
              if (!preparedPointers[ai]) return failSegment("post-gap: the device has no kernel status record");
              continue;
            }
            if (argMap.isScratch()) {
              if (argMap.scratchIndex < 0 ||
                  argMap.scratchIndex >= static_cast<int>(compiledSeg->stageScratch.size()))
                return failSegment("post-gap stage scratch index is invalid");
              preparedPointers[ai] = compiledSeg->stageScratch[static_cast<size_t>(argMap.scratchIndex)].device;
              if (!preparedPointers[ai]) return failSegment("post-gap stage scratch is not allocated");
              continue;
            }
            NDArray* arr = planSourceArray(argMap.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
            if (!arr) return failSegment("post-gap argument array is null");
            void* sbuf = arr->specialBuffer();
            if (!sbuf && (arr->isEmpty() || arr->lengthOf() == 0))
              sbuf = getDummyDevicePtrForDevice(execDevice, false);
            if (!sbuf) return failSegment("post-gap argument pointer is null");
            preparedPointers[ai] = sbuf;
          }
          auto aliasStatus = prepareAliasBindings(*compiledSeg, rsk, preparedPointers, externalInputs,
              numExternalInputs, outputSlots, totalOutputSlots, actualStream, false);
          if (aliasStatus != Status::OK) return aliasStatus;
          publishArgumentPointers(*compiledSeg, rsk, preparedPointers, false);
        }
        // Re-copy entire consolidated arg table to device
        auto reErr = cudaMemcpyAsync(
            compiledSeg->consolidatedArgTableDevice,
            compiledSeg->consolidatedArgTableHostPinned,
            compiledSeg->consolidatedArgTableBytes,
            cudaMemcpyHostToDevice,
            reinterpret_cast<cudaStream_t>(actualStream));
        if (reErr != cudaSuccess) {
          DSP_DIAG(MEMORY, "TritonGraphBackend: post-gap arg table re-copy FAILED: %s",
                    cudaGetErrorString(reErr));
          return failSegment("post-gap consolidated argument submission failed");
        } else {
          bool recopyCapturing = false;
          if (DebugHelper::queryStreamCapture(reinterpret_cast<cudaStream_t>(actualStream), &recopyCapturing) != cudaSuccess)
            THROW_EXCEPTION("Triton post-gap submission capture query failed");
          if (!recopyCapturing) recordSegmentArgumentSubmissionAfterCaptureCheck(*compiledSeg, actualStream);
          DSP_DIAG(EXECUTE, "POST_GAP_ARG_TABLE_RECOPY: re-copied %zu bytes after gap [%d-%d] for seg[%d-%d]",
                   compiledSeg->consolidatedArgTableBytes,
                   nextSlotToRun, subKernel.startSlot_ - 1,
                   seg.def.startSlot, seg.def.endSlot);
        }
      }

      // ── Post-gap shape re-validation ──
      // After a gap executes view-producing ops (reshape_no_copy, permute, etc.),
      // downstream Triton sub-kernel outputs may have been pre-allocated with the
      // wrong shape. The pre-exec code in gpubackend.cpp allocates outputs using
      // the input-source fallback shape, but at pre-exec time the gap hasn't run
      // yet, so the input source's shape is the un-reshaped original shape.
      // Now that the gap has executed and outputSlots_ for gap slots have correct
      // shapes, re-validate each output in the upcoming sub-kernel. If the shape
      // doesn't match what shape inference produces from the actual inputs,
      // re-allocate the output with the correct shape.
      //
      // IMPORTANT: For element-count-preserving reshapes (the common case), the
      // Triton kernel writes correct values to the buffer regardless of shape
      // metadata. We create a new NDArray that wraps the SAME DataBuffer with
      // the correct shape, so the consolidated arg table's device pointer remains
      // valid. Only when element counts differ do we allocate a fresh buffer.
      //
      // SKIP during CUDA graph capture: gaps are not executed during capture (they
      // return OK immediately), so there is nothing to re-validate. Allocating new
      // NDArrays during capture would inject cudaMalloc nodes into the graph and
      // create buffer address mismatches on replay — causing SIGSEGV.
      if (streamCaptureActive) {
        DSP_DIAG(EXECUTE, "POST_GAP_RESHAPE SKIPPED during capture [gap %d-%d]",
                 nextSlotToRun, subKernel.startSlot_ - 1);
      } else {
      // TritonGapOutputs.h: the one post-gap re-validation every Triton device
      // launcher runs. CUDA's drain: syncToPrimary copies on the legacy
      // stream, which does not order the non-blocking stream the gap ran on
      // (the ordered range executor routes gap ops onto this segment's
      // stream), so a value-dependent shape function's gap-produced input
      // waits for that stream first.
      std::string gapReshapeFailure;
      const bool gapOutputsValid = tritonRevalidateOutputsAfterGap(
          slots, nextSlotToRun, subKernel.startSlot_, subKernel.endSlot_, externalInputs, numExternalInputs,
          outputSlots, totalOutputSlots, seg.slotArrayCache,
          [&](int si, int pendingInput) -> std::string {
            if (actualStream == nullptr) return "";
            noteActivePlanHostWait();
            auto syncErr = cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(actualStream));
            if (syncErr != cudaSuccess) {
              DSP_DIAG(STREAM_SYNC, "POST_GAP_VALUE_SHAPE_SYNC_FAILED: slot %d (%s) input %d: %s",
                       si, slots[si].ident.opName.c_str(), pendingInput, cudaGetErrorString(syncErr));
              // Not guarded by !streamCaptureActive: record rather than throw so a
              // capture in flight when this sync is (illegally) attempted is never
              // torn down by an exception instead of this function's own fail-closed return.
              DebugHelper::clearExpectedCudaErrorNoexcept(syncErr,
                  "TritonGraphBackend_execute.cu: executeSegment post-gap value-shape producer sync failed");
              return "post-gap value-shape producer sync failed";
            }
            DSP_DIAG(STREAM_SYNC, "POST_GAP_VALUE_SHAPE_SYNC: slot %d (%s) input %d drained gap [%d-%d] "
                     "before host shape inference",
                     si, slots[si].ident.opName.c_str(), pendingInput, nextSlotToRun, subKernel.startSlot_ - 1);
            return "";
          },
          gapReshapeFailure);
      if (!gapOutputsValid) return failSegment(gapReshapeFailure);
      }  // end else (!streamCaptureActive) — POST_GAP_RESHAPE
      // Hash gap outputs
      if (!streamCaptureActive) {
        logSlotHashes("GAP", nextSlotToRun, subKernel.startSlot_ - 1, slots,
                      outputSlots, totalOutputSlots,
                      reinterpret_cast<cudaStream_t>(actualStream), seg.exec.executionCount);
      }

    }

    // Skip provably dead shape-metadata sub-kernels during CUDA graph capture so
    // zero dead kernel nodes are recorded into the replayed graph. Non-capture
    // warmup/direct executions still run them to keep host shape tensors fresh.
    if (streamCaptureActive && !tritonSkipKernels && tritonMaxSubKernelIndex < 0 &&
        compiledSeg->audit.size() == static_cast<size_t>(seg.def.endSlot - seg.def.startSlot + 1) &&
        subKernel.startSlot_ >= seg.def.startSlot && subKernel.endSlot_ <= seg.def.endSlot &&
        subKernel.startSlot_ <= subKernel.endSlot_) {
      bool allCaptureElided = true;
      for (int s = subKernel.startSlot_; s <= subKernel.endSlot_; ++s) {
        if (compiledSeg->audit[static_cast<size_t>(s - seg.def.startSlot)].reason !=
            "capture-elided dead shape-metadata slot") {
          allCaptureElided = false;
          break;
        }
      }
      if (allCaptureElided) {
        captureElidedCount++;
        if (subKernel.endSlot_ + 1 > nextSlotToRun) {
          nextSlotToRun = subKernel.endSlot_ + 1;
        }
        continue;
      }
    }

    // Skip sub-kernels where every slot is a sealed frozenConstantSlot() whose device
    // outputs are already populated, pointer-stable, and device-actual (mirrors
    // TritonCpuGraphBackend's frozen-step fast skip). During CUDA graph capture, gate
    // on compile-time audit tagging ("capture-elided frozen constant slot") so
    // NativeDynamicShapePlan's island scheduler and capture audit agree 100%.
    if ((!seg.def.allFrozenConstants || seg.exec.executionCount >= 1) &&
        !tritonSkipKernels && tritonMaxSubKernelIndex < 0 && slots != nullptr &&
        !subKernel.useDynamicGrid && subKernel.compactionTotalScratch < 0 && subKernel.runtime.empty() &&
        subKernel.startSlot_ >= seg.def.startSlot && subKernel.endSlot_ <= seg.def.endSlot &&
        subKernel.startSlot_ <= subKernel.endSlot_) {
      const bool auditReady =
          compiledSeg->audit.size() == static_cast<size_t>(seg.def.endSlot - seg.def.startSlot + 1);
      bool allFrozenValid = !streamCaptureActive || auditReady;
      for (int s = subKernel.startSlot_; s <= subKernel.endSlot_ && allFrozenValid; ++s) {
        if (streamCaptureActive &&
            compiledSeg->audit[static_cast<size_t>(s - seg.def.startSlot)].reason !=
                "capture-elided frozen constant slot") {
          allFrozenValid = false;
          break;
        }
        const NativeSlot& sl = slots[s];
        if (!sl.frozenConstantSlot() || sl.hasDynamicOutputSize()) {
          allFrozenValid = false;
          break;
        }
        if (sl.deadFrozenIntermediate) continue;
        for (int o = 0; o < sl.wiring.numOutputs; ++o) {
          const int si = sl.wiring.outputSlotIndices[o];
          if (si < 0 || si >= totalOutputSlots || outputSlots == nullptr || outputSlots[si] == nullptr) {
            allFrozenValid = false;
            break;
          }
          NDArray* outArr = outputSlots[si];
          DataBuffer* db = outArr->dataBuffer();
          if (db == nullptr || db->isClosed()) {
            allFrozenValid = false;
            break;
          }
          if (o < static_cast<int>(sl.frozenOutputPtrs.size()) && sl.frozenOutputPtrs[o] != nullptr &&
              db->primary() != sl.frozenOutputPtrs[o]) {
            allFrozenValid = false;
            break;
          }
          if (!outArr->isEmpty() && (db->special() == nullptr || !db->isSpecialActual())) {
            allFrozenValid = false;
            break;
          }
        }
      }
      if (allFrozenValid) {
        if (streamCaptureActive) captureElidedCount++;
        if (subKernel.endSlot_ + 1 > nextSlotToRun) {
          nextSlotToRun = subKernel.endSlot_ + 1;
        }
        continue;
      }
    }

    // Decide whether to skip this sub-kernel: global skip OR per-index cutoff
    bool skipThisKernel = tritonSkipKernels ||
        (tritonMaxSubKernelIndex >= 0 && i > tritonMaxSubKernelIndex);

    if (skipThisKernel) {
      if (streamCaptureActive) captureSkippedCount++;
      if (orderedRangeExecutor_) {
        if (!tritonSkipKernels && tritonMaxSubKernelIndex >= 0) {
          DSP_DIAG(EXECUTE, "TritonGraphBackend: subK[%d] [%d-%d] SKIPPED (index > maxSubKernelIndex=%d)",
                   i, subKernel.startSlot_, subKernel.endSlot_, tritonMaxSubKernelIndex);
        }
        auto skipStatus = orderedRangeExecutor_(subKernel.startSlot_, subKernel.endSlot_);
        if (skipStatus != Status::OK) {
          DSP_DIAG(FALLBACK,
                   "TritonGraphBackend::executeSegment: native ordered range for skipped kernel [%d-%d] failed with %s (%d)",
                   subKernel.startSlot_, subKernel.endSlot_,
                   dsp::dspStatusName(skipStatus), static_cast<int>(skipStatus));
          return skipStatus;
        }
        noteNativeDataDependentOutputs(subKernel.startSlot_, subKernel.endSlot_);
        // markOrderedRangeDeviceCurrent DISABLED: orderedRangeExecutor_ already handles
        // actuality via prepareSpecialUse/registerSpecialUse inside executeSegmentSlotBySlot.
        // readSpecial()/writeSpecial() here is redundant and poisons frozen constant flags.
        DSP_DIAG(EXECUTE, "markOrderedRangeDeviceCurrent SKIPPED (orderedRangeExecutor handled actuality) [%d-%d]",
                 subKernel.startSlot_, subKernel.endSlot_);
        if (!streamCaptureActive) {
          logSlotHashes("SKIP", subKernel.startSlot_, subKernel.endSlot_, slots,
                        outputSlots, totalOutputSlots,
                        reinterpret_cast<cudaStream_t>(actualStream), seg.exec.executionCount);
        }
      }
    } else {
      // Log sub-kernel entry with op details
      {
        std::string opSummary;
        for (int si = subKernel.startSlot_; si <= subKernel.endSlot_ && opSummary.size() < 400; si++) {
          if (!opSummary.empty()) opSummary += ", ";
          opSummary += std::to_string(si) + ":" + slots[si].ident.opName;
        }
        DSP_DIAG(EXECUTE, "SUBKERNEL ENTRY: subK[%d] [%d-%d] numArgs=%d indirect=%d "
                 "dynamicGrid=%d ops=[%s]",
                 i, subKernel.startSlot_, subKernel.endSlot_,
                 static_cast<int>(subKernel.argSlotMapping.size()),
                 subKernel.useIndirectArgs ? 1 : 0,
                 subKernel.useDynamicGrid ? 1 : 0,
                 opSummary.c_str());
      }

      if (!narrowedOutputs.empty()) {
        for (size_t ai = 0; ai < subKernel.argSlotMapping.size(); ++ai) {
          const auto& arg = subKernel.argSlotMapping[ai];
          if (!arg.isTensor() || arg.isOutput || !arg.shapeKnown ||
              std::find(narrowedOutputs.begin(), narrowedOutputs.end(), arg.slotIndex) == narrowedOutputs.end()) {
            continue;
          }
          NDArray* arr = planSourceArray(arg.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
          if (arr == nullptr) {
            return failSegment("sub-kernel " + std::to_string(i) + " argument " + std::to_string(ai) + " (slot " +
                               std::to_string(arg.slotIndex) + ") resolved to a null array");
          }
          if (arr->lengthOf() != arg.elementCount()) {
            return failSegment("sub-kernel " + std::to_string(i) + " argument " + std::to_string(ai) + " (slot " +
                               std::to_string(arg.slotIndex) + ") was emitted for " +
                               std::to_string(static_cast<long long>(arg.elementCount())) +
                               " elements but its native data-dependent producer sized it to " +
                               std::to_string(static_cast<long long>(arr->lengthOf())) +
                               " earlier in this segment");
          }
        }
      }

      if (i > 0 && !streamCaptureActive) {
        cudaError_t launchErr = cudaPeekAtLastError();
        if (launchErr != cudaSuccess) {
          DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSegment: pre sub-kernel %d/%d [%d-%d] "
                    "observed CUDA launch error without blocking sync: %s",
                    i + 1, (int)compiledSeg->subKernels.size(),
                    subKernel.startSlot_, subKernel.endSlot_,
                    cudaGetErrorString(launchErr));
          // Guarded by !streamCaptureActive above: never reached during capture.
          DebugHelper::clearExpectedCudaError(launchErr,
              "TritonGraphBackend_execute.cu: executeSegment pre sub-kernel launch error observed");
        }
      }

      // Log actuality state BEFORE Triton kernel
      if (!streamCaptureActive) {
        logActualityState("PRE_TRITON", subKernel.startSlot_, subKernel.endSlot_, slots,
                          outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
      }

      // Buffer aliasing detection for non-consolidated path. Observation only
      // (DSP_BUF, INC-a446361bea71), so it is legal during capture as well.
      // Host-snapshot verify mode was removed: the async-only DSP path forces
      // tritonVerifyKernels/tritonVerifyFullSnapshot false above.
      if (!consolidatedArgsCopied) {
        detectBufferAliasing(i,
                             subKernel.argSlotMapping, subKernel.startSlot_, subKernel.endSlot_,
                             externalInputs, numExternalInputs,
                             outputSlots, totalOutputSlots,
                             slots, seg.def.endSlot);
      }

      const size_t skProfIdx = cudaGpuProfileActive
          ? profBegin(makeOpRangeLabel("TRITON", subKernel.startSlot_, subKernel.endSlot_,
                                       subKernel.gridX, subKernel.blockX, subKernel.kernelName()))
          : static_cast<size_t>(-1);
      auto status = executeSingleKernel(*compiledSeg, subKernel, slots,
                                         externalInputs, numExternalInputs,
                                         outputSlots, totalOutputSlots,
                                         stream,
                                         consolidatedArgsCopied,
                                         seg.slotArrayCache
                                         );
      profEnd(skProfIdx);
      if (status != Status::OK) {
        DSP_DIAG(EXECUTE,
                  "TritonGraphBackend::executeSegment: sub-kernel %d/%d [%d-%d] FAILED status=%s (%d)",
                  i + 1, (int)compiledSeg->subKernels.size(),
                  subKernel.startSlot_, subKernel.endSlot_,
                  dsp::dspStatusName(status), static_cast<int>(status));
        const char* kernelDetail = LaunchContext::defaultContext()->errorReference()->errorMessage();
        if (kernelDetail == nullptr || kernelDetail[0] == '\0') {
          failSegment(
              "sub-kernel [" + std::to_string(subKernel.startSlot_) + "-" +
              std::to_string(subKernel.endSlot_) + "] returned " +
              dsp::dspStatusName(status) + " (" +
              std::to_string(static_cast<int>(status)) +
              ") without kernel-level failure detail");
        }
        return status;
      }

      if (streamCaptureActive) captureLaunchedCount++;
      DSP_DIAG(EXECUTE, "SUBKERNEL EXIT OK: subK[%d] [%d-%d] execCount=%d capturing=%d",
               i, subKernel.startSlot_, subKernel.endSlot_, seg.exec.executionCount,
               streamCaptureActive ? 1 : 0);

      // Hash Triton outputs
      if (!streamCaptureActive) {
        logSlotHashes("TRITON", subKernel.startSlot_, subKernel.endSlot_, slots,
                      outputSlots, totalOutputSlots,
                      reinterpret_cast<cudaStream_t>(actualStream), seg.exec.executionCount);
      }

    }
    totalKernelLaunches_++;

    if (!streamCaptureActive) {
      cudaError_t launchErr = cudaPeekAtLastError();
      if (launchErr != cudaSuccess) {
        DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSegment: CUDA launch error after sub-kernel [%d-%d]: %s",
                  subKernel.startSlot_, subKernel.endSlot_, cudaGetErrorString(launchErr));
        // Guarded by !streamCaptureActive above: never reached during capture.
        DebugHelper::clearExpectedCudaError(launchErr,
            "TritonGraphBackend_execute.cu: executeSegment CUDA launch error after sub-kernel");
        return failSegment("CUDA launch error after sub-kernel");
      }
    }

    if (!tritonSkipKernels) {
      std::vector<NDArray*> registerReads;
      std::vector<NDArray*> registerWrites;
      std::unordered_set<DataBuffer*> seenInputs;
      for (auto& argMap : subKernel.argSlotMapping) {
        if (argMap.isOutput) continue;
        NDArray* arr = resolveRangeArray(argMap.slotIndex, externalInputs, numExternalInputs,
                                          outputSlots, totalOutputSlots);
        if (arr && arr->dataBuffer() && seenInputs.insert(arr->dataBuffer()).second) {
          registerReads.push_back(arr);
        }
      }
      std::unordered_set<DataBuffer*> seenOutputs;
      for (auto& argMap : subKernel.argSlotMapping) {
        if (!argMap.isOutput) continue;
        int outIdx = argMap.slotIndex;
        if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots[outIdx]) {
          auto* db = outputSlots[outIdx]->dataBuffer();
          if (db && seenOutputs.insert(db).second) {
            registerWrites.push_back(outputSlots[outIdx]);
          }
        }
      }
      if (!registerReads.empty() || !registerWrites.empty()) {
        NDArray::registerSpecialUse(registerWrites, registerReads);
      }
    }

    if (!streamCaptureActive && !skipThisKernel &&
        sd::Environment::getInstance().isDebugAndVerbose()) {
      for (auto& argMap : subKernel.argSlotMapping) {
        if (!argMap.isOutput) continue;
        int outIdx = argMap.slotIndex;
        if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots[outIdx]) {
          auto* arr = outputSlots[outIdx];
          if (!arr->isEmpty() && arr->lengthOf() > 0) {
            DSP_DIAG(VERIFY, "DSP_FINGERPRINT_TRITON subkernel=%d-%d slot=%d op=%s "
                     "shape=%s dtype=%s len=%lld asyncValues=true",
                     subKernel.startSlot_, subKernel.endSlot_, outIdx,
                     (dsp::findSegmentOutputProducer(
                         slots, subKernel.endSlot_ + 1, subKernel.startSlot_,
                         subKernel.endSlot_, totalOutputSlots, outIdx) >= 0
                          ? slots[dsp::findSegmentOutputProducer(
                                slots, subKernel.endSlot_ + 1, subKernel.startSlot_,
                                subKernel.endSlot_, totalOutputSlots, outIdx)]
                                .ident.opName.c_str()
                          : "?"),
                     ShapeUtils::shapeAsString(arr).c_str(),
                     DataTypeUtils::asString(arr->dataType()).c_str(),
                     (long long)arr->lengthOf());
          }
        }
      }
    }

    // Log actuality state AFTER Triton kernel + markDeviceCurrent
    if (!streamCaptureActive && !skipThisKernel) {
      logActualityState("POST_TRITON", subKernel.startSlot_, subKernel.endSlot_, slots,
                        outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
    }

    if (subKernel.endSlot_ + 1 > nextSlotToRun) {
      nextSlotToRun = subKernel.endSlot_ + 1;
    }
  }

  if (nextSlotToRun <= seg.def.endSlot) {
    if (!streamCaptureActive) {
      logActualityState("PRE_TRAILING_GAP", nextSlotToRun, seg.def.endSlot, slots,
                        outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
    }
    if (!orderedRangeExecutor_) {
      // Same admission/build-mismatch invariant as the pre-sub-kernel gap check
      // above -- see its comment. A trailing native gap after the last compiled
      // sub-kernel hitting this means the caller (segDispatchCaptureOrDirect or
      // ADR-0144's executeSegmentWithSpecificBackend data-dependent-extent lane)
      // invoked executeSegment() without installing
      // buildTritonOrderedRangeExecutor()'s result first.
      DSP_THROW_SEG(FALLBACK, seg.def.startSlot,
          "TritonGraphBackend::executeSegment: ordered range executor is missing "
          "for trailing native gap [%d-%d] in seg[%d-%d] -- admission/build "
          "mismatch: this backend was admitted to run this range but was invoked "
          "without buildTritonOrderedRangeExecutor() installed",
          nextSlotToRun, seg.def.endSlot, seg.def.startSlot, seg.def.endSlot);
    }
    const size_t trailProfIdx = cudaGpuProfileActive
        ? profBegin(makeOpRangeLabel("GAP", nextSlotToRun, seg.def.endSlot, 0, 0, ""))
        : static_cast<size_t>(-1);
    auto gapStatus = orderedRangeExecutor_(nextSlotToRun, seg.def.endSlot);
    profEnd(trailProfIdx);
    if (gapStatus != Status::OK) {
      DSP_DIAG(FALLBACK,
               "TritonGraphBackend::executeSegment: trailing ordered native range [%d-%d] failed with %s (%d)",
               nextSlotToRun, seg.def.endSlot,
               dsp::dspStatusName(gapStatus), static_cast<int>(gapStatus));
      return gapStatus;
    }
    markOrderedRangeDeviceCurrent(nextSlotToRun, seg.def.endSlot, slots,
                                  externalInputs, numExternalInputs,
                                  outputSlots, totalOutputSlots);
    if (!streamCaptureActive) {
      logSlotHashes("TRAILING_GAP", nextSlotToRun, seg.def.endSlot, slots,
                    outputSlots, totalOutputSlots,
                    reinterpret_cast<cudaStream_t>(actualStream), seg.exec.executionCount);
    }
  }

  if (cudaGpuProfileActive && !gpuProf.entries.empty()) {
    if (cudaStreamSynchronize(profStream) == cudaSuccess) {
      struct ProfAgg {
        int count = 0;
        double totalMs = 0.0;
        double maxMs = 0.0;
      };
      std::unordered_map<std::string, ProfAgg> byLabel;
      double sumMs = 0.0;
      for (const auto& e : gpuProf.entries) {
        if (!e.start || !e.stop) continue;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, e.start, e.stop) != cudaSuccess) continue;
        auto& agg = byLabel[e.label];
        agg.count++;
        agg.totalMs += static_cast<double>(ms);
        if (static_cast<double>(ms) > agg.maxMs) agg.maxMs = static_cast<double>(ms);
        sumMs += static_cast<double>(ms);
      }
      std::vector<std::pair<std::string, ProfAgg>> ranked(byLabel.begin(), byLabel.end());
      std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.second.totalMs > b.second.totalMs;
      });
      DSP_DIAG(TIMING, "CUDA_GPU_PROFILE seg[%d-%d] exec=%d launches=%zu gpuSum=%.3fms uniqueLabels=%zu",
               seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
               gpuProf.entries.size(), sumMs, ranked.size());
      const size_t limit = std::min<size_t>(ranked.size(), 30);
      for (size_t ri = 0; ri < limit; ++ri) {
        const auto& lbl = ranked[ri].first;
        const auto& agg = ranked[ri].second;
        const double pct = sumMs > 0.0 ? (100.0 * agg.totalMs / sumMs) : 0.0;
        const double avgUs = agg.count > 0 ? (agg.totalMs * 1000.0 / agg.count) : 0.0;
        DSP_DIAG(TIMING, "CUDA_GPU_PROFILE #%02zu: %6.3fms (%5.1f%%) count=%3d avg=%6.1fus max=%6.1fus | %s",
                 ri + 1, agg.totalMs, pct, agg.count, avgUs, agg.maxMs * 1000.0, lbl.c_str());
      }
    }
  }

  // Attention outputs other than 0 (ONNX present K/V, DPA v2 scores/logits) are never patched
  // here: the dispatcher's attention program declines an attention op whose auxiliary
  // outputs are read, so such an op runs natively and writes them itself.

  if (!streamCaptureActive) {
    auto launchErr = cudaPeekAtLastError();
    if (launchErr != cudaSuccess) {
      DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSegment: CUDA launch error for [%d-%d]: %s",
                seg.def.startSlot, seg.def.endSlot, cudaGetErrorString(launchErr));
      // Guarded by !streamCaptureActive above: never reached during capture.
      DebugHelper::clearExpectedCudaError(launchErr,
          "TritonGraphBackend_execute.cu: executeSegment CUDA launch error after segment");
      return failSegment("CUDA launch error after segment");
    }
  }

  if (!streamCaptureActive && DSP_DIAG_ENABLED(VERIFY)) {
    DSP_DIAG_SEG(VERIFY, seg.def.startSlot,
        "seg[%d-%d] exec=%d skip=%d",
        seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
        tritonSkipKernels ? 1 : 0);
  }


  if (streamCaptureActive) {
    DSP_DIAG(EXECUTE, "CAPTURE_EXEC_SUMMARY: seg[%d-%d] launched=%d elided=%d filtered=%d skipped=%d "
             "total_subK=%d islandFilter=[%d-%d]",
             seg.def.startSlot, seg.def.endSlot,
             captureLaunchedCount, captureElidedCount, captureFilteredCount, captureSkippedCount,
             static_cast<int>(compiledSeg->subKernels.size()),
             tl_islandSlotMin, tl_islandSlotMax);
    if (captureElidedCount > 0) {
      DSP_DIAG(TIMING, "CAPTURE_ELIDED_DEAD_METADATA: seg[%d-%d] elided=%d/%zu subKernels",
               seg.def.startSlot, seg.def.endSlot, captureElidedCount, compiledSeg->subKernels.size());
    }
  }

  if (!streamCaptureActive && captureFilteredCount == 0 && captureSkippedCount == 0)
    gpuArtifactLaunched(compiledSeg->evidence, actualStream);
  return Status::OK;
}

// ─── lookupCompiledSegmentGenericScratch (ADR-0144) ────────────────────────
//
// See the declaration in TritonGraphBackend.h for why this intentionally
// duplicates the cache-key construction already inlined at the top of the
// plain executeSegment() above rather than factoring it out.
bool TritonGraphBackend::lookupCompiledSegmentGenericScratch(
    GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots, int dataDependentSlot,
    void*& scratchDevice, size_t& scratchBytes,
    bool& totalScratchValid, size_t& totalScratchByteOffset) {
  scratchDevice = nullptr;
  scratchBytes = 0;
  totalScratchValid = false;
  totalScratchByteOffset = 0;
  int execDevice = -1;
  cudaError_t scratchDevErr = cudaGetDevice(&execDevice);
  if (scratchDevErr != cudaSuccess) {
    // lookupCompiledSegmentGenericScratch is called from within executeSegment's
    // capture-reachable scratch lookup (see the GenericScratchLease wrapper above);
    // record rather than throw.
    DebugHelper::clearExpectedCudaErrorNoexcept(scratchDevErr,
        "TritonGraphBackend_execute.cu: lookupCompiledSegmentGenericScratch cudaGetDevice");
    return false;
  }
  auto& scratchEnv = Environment::getInstance();
  SegmentCacheKey key(seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, execDevice,
                      scratchEnv.tritonGraphCapture(), &seg,
                      computeSegInternalDtypeHash(slots, seg.def.startSlot, seg.def.endSlot,
                                                  externalInputs, numExternalInputs,
                                                  outputSlots, totalOutputSlots));
  std::lock_guard<std::mutex> lock(cacheMtx_);
  auto it = cache_.find(key);
  const CompiledSegment* lookedUp = (it != cache_.end()) ? &it->second : nullptr;
  if (lookedUp == nullptr) lookedUp = findCompiledSegmentForLiveSegment(key);
  if (lookedUp == nullptr) return false;
  for (const auto& sk : lookedUp->subKernels) {
    if (dataDependentSlot < sk.startSlot_ || dataDependentSlot > sk.endSlot_) continue;
    if (sk.compactionTotalScratch < 0 ||
        sk.compactionTotalScratch >= static_cast<int>(lookedUp->stageScratch.size())) return false;
    const auto& scratch = lookedUp->stageScratch[static_cast<size_t>(sk.compactionTotalScratch)];
    if (scratch.device == nullptr || scratch.bytes < sizeof(LongType) || scratch.type != DataType::INT64 ||
        sk.compactionTotalByteOffset > scratch.bytes - sizeof(LongType)) return false;
    scratchDevice = scratch.device;
    scratchBytes = scratch.bytes;
    totalScratchValid = true;
    totalScratchByteOffset = sk.compactionTotalByteOffset;
    return true;
  }
  return false;
}

// ─── executeSegment (DynamicOutputResizer-carrying overload, ADR-0144) ─────
//
// GraphBackendPlanningPolicy::supportsDataDependentExtents is a request-level
// (backend-wide) flag, not a per-segment one: once planningPolicy() sets it,
// executeSegmentWithSpecificBackend (NativeDynamicShapePlan_segments.cpp)
// routes EVERY segment this backend resolves through this 9-arg overload,
// ordinary elementwise/matmul segments included. Only
// seg.def.rangeHasDataDependentExtent (set once in buildSegments(), ADR-0144)
// tells the two cases apart; an ordinary segment forwards unchanged to the
// plain executeSegment() above -- zero behavior difference from before this
// ADR's capability flag existed.
//
// A data-dependent-extent segment (where/where_np 1-input coordinate form,
// unique, unique_with_counts, listdiff -- kernelspec's compaction contract)
// is admitted==build must
// be correct on every call, so this overload runs three phases around the
// unmodified kernel launch instead of just forwarding to it:
//
//  1. GROW: every data-dependent output of every data-dependent slot in the
//     segment is resized (DynamicOutputResizer, zero-copy once the buffer
//     already reaches the requested size) to its static upper bound,
//     derived from the operands' INPUT shapes alone
//     (kernelspec::widenCompactionContractToUpperBound). The compiled
//     kernel's own addressing/strides/write bounds were baked to this same
//     upper bound by the central dispatch program -- it never depends on the true count,
//     so it can never write past this bound regardless of what the true
//     count turns out to be on this call.
//  2. LAUNCH: the unmodified plain executeSegment() below launches the
//     kernel, now writing into the already upper-bound-sized live outputs.
//  3. SHRINK: read the true count from the segment-owned stage scratch
//     (lookupCompiledSegmentGenericScratch). The central compactionTotalScratch
//     contract names its buffer/element; compileSegment records the segment
//     scratch index and byte offset in CompiledKernel. Lookup validates the
//     index, INT64 storage and byte bounds rather than rebuilding a layout.
//     The readback uses one
//     stream-ordered cudaMemcpyAsync plus one cudaEventSynchronize (never
//     cudaDeviceSynchronize, and never reached during capture:
//     platformShouldUseGraph() already routes rangeHasDataDependentExtent
//     segments off the capture lane in NativeDynamicShapePlan_cuda.cu, and
//     this overload independently fails closed if
//     DebugHelper::streamIsBeingCaptured() is ever true here anyway). Each
//     data-dependent output is then resized down to its true, per-op shape
//     (buildCompactionOutputShapeInfo, matching each native
//     op's own DECLARE_SHAPE_FN exactly: where.cpp, generic/boolean/
//     where_np.cpp, unique.cpp, listdiff.cpp).
//
// Deviation from a separate upper-bound staging buffer + D2D copy: growing
// the LIVE output in place and letting the kernel write directly into it
// avoids touching this backend's ~2300-line, capture-and-replay-shared
// indirect-argument-pointer resolution code (which already re-reads
// outputSlots[argMap.slotIndex] fresh on every call because
// indirect argument tables decouple the compiled
// kernel's identity from live buffer addresses) in favor of the
// already-documented, already-used DynamicOutputResizer contract
// (zero-copy reuse once a slot's cached buffer already reaches the
// requested size, GraphBackend.h). Net result is identical: the kernel
// never writes beyond allocated capacity, and no extra device-to-device
// copy or extra allocation is needed. If this assumption about the
// indirect-argument path ever turns out to be wrong, the fix is to make the
// growth happen at that resolution site instead -- not to fall back to a
// native execution of the segment.
//
// Fails closed (DSP_DIAG + KERNEL_FAILURE, matching the plain
// executeSegment()'s own failSegment convention) when: the resizer is null,
// the contract cannot be resolved, the cached scratch buffer is missing, the
// readback itself fails, or the readback count exceeds the upper bound --
// never silently falls back to a native/slot-by-slot execution of the
// segment (that would be the exact admitted-segment correctness hole this
// overload exists to close).
Status TritonGraphBackend::executeSegment(
    const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots, void* stream,
    DynamicOutputResizer* dynamicOutputResizer) {
  (void)request;
  if (!seg.def.rangeHasDataDependentExtent) {
    // Call this class's own plain 7-arg overload directly (not the
    // request-carrying 7-arg): TritonGraphBackend's own executeSegment
    // declarations hide GraphBackend's other overloads of the same name at
    // unqualified lookup, so an 8-argument (request-carrying, no resizer)
    // call here would not resolve. This is exactly what the base class's
    // own default chain would have forwarded to anyway.
    return executeSegment(seg, slots, externalInputs, numExternalInputs,
                          outputSlots, totalOutputSlots, stream);
  }

  void* actualStream = (stream != nullptr) ? *static_cast<void**>(stream) : nullptr;
  auto* ddErrorRef = LaunchContext::defaultContext()->errorReference();
  auto failDd = [&](const std::string& reason) {
    std::string message = reason + " [Triton data-dependent-extent segment " +
                          std::to_string(seg.def.startSlot) + "-" +
                          std::to_string(seg.def.endSlot) +
                          ", ADR-0144, status=KERNEL_FAILURE (50)]";
    ddErrorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    ddErrorRef->setErrorMessage(message);
    DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "%s", message.c_str());
    return Status::KERNEL_FAILURE;
  };

  // Admission/dispatch (platformShouldUseGraph, NativeDynamicShapePlan_cuda.cu)
  // already keeps every rangeHasDataDependentExtent segment off the CUDA
  // graph capture/replay lane. Reaching here during capture would be a
  // dispatch bug, not a recoverable condition -- fail closed instead of
  // silently emitting a sync call into the captured graph.
  cudaStream_t ddStream = reinterpret_cast<cudaStream_t>(actualStream);
  if (DebugHelper::streamIsBeingCaptured(&ddStream)) {
    return failDd("data-dependent-extent segment reached during CUDA graph capture");
  }
  if (dynamicOutputResizer == nullptr) {
    return failDd("rangeHasDataDependentExtent segment admitted with no DynamicOutputResizer");
  }

  // Resolved once for both phases below (G1: previously re-resolved per slot
  // inside the old inline resolveCompactionContractForSlot; the current
  // device cannot meaningfully change within one executeSegment call since
  // the caller already bound the segment's target device -- see the
  // ordinal comment on readBackCompactionCount above).
  int ordinal = 0;
  if (cudaGetDevice(&ordinal) != cudaSuccess) {
    return failDd("the executing device is unknown");
  }

  // GROW and SHRINK cover only the slots a compiled sub-kernel executes. The
  // segment planner can keep a data-dependent slot native (TritonSegmentPlanner:
  // small-integer shape-control bookkeeping stays native); the plain
  // executeSegment() below then runs that slot through its own op, whose shape
  // function sizes the output exactly, and no sub-kernel writes a compaction
  // count for it to read back.
  std::vector<std::pair<int, int>> compiledRanges;
  {
    auto& rangeEnv = Environment::getInstance();
    SegmentCacheKey key(seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, ordinal,
                        rangeEnv.tritonGraphCapture(), &seg,
                        computeSegInternalDtypeHash(slots, seg.def.startSlot, seg.def.endSlot, externalInputs,
                                                    numExternalInputs, outputSlots, totalOutputSlots));
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto it = cache_.find(key);
    const CompiledSegment* compiled = (it != cache_.end()) ? &it->second : nullptr;
    if (compiled == nullptr) compiled = findCompiledSegmentForLiveSegment(key);
    if (compiled == nullptr) {
      return failDd("no compiled segment is cached for the data-dependent-extent segment");
    }
    for (const auto& sk : compiled->subKernels) {
      const int start = std::max(sk.startSlot_, seg.def.startSlot);
      const int end = std::min(sk.endSlot_, seg.def.endSlot);
      if (start <= end) compiledRanges.emplace_back(start, end);
    }
  }

  // --- Phase 1: GROW every compiled data-dependent output to its upper bound
  // (kernelspec::growDataDependentOutputs, G1: lane-neutral, shared with
  // OpenVINO). -------------------------------------------------------------
  for (const auto& range : compiledRanges) {
    std::string growFailReason;
    if (kernelspec::growDataDependentOutputs(kernelspec::kEngineTriton, ordinal, slots, range.first, range.second,
                                             externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                                             dynamicOutputResizer, growFailReason) != Status::OK) {
      return failDd(growFailReason);
    }
  }

  // --- Phase 2: LAUNCH. The compiled kernel writes into the now
  // upper-bound-sized live outputs; its own addressing never depends on the
  // true count (widened identically at compile time). ----------------------
  Status launchStatus = executeSegment(seg, slots, externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots, stream);
  if (launchStatus != Status::OK) return launchStatus;

  // --- Phase 3: SHRINK. Read back the true count(s) and resize down
  // (kernelspec::shrinkDataDependentOutputs, G1: lane-neutral control flow;
  // TritonCompactionCountReader above is the device-specific readback seam).
  // provenNonCaptured=true: this overload already failed closed above (via
  // DebugHelper::streamIsBeingCaptured()) before ever reaching here. ---------------
  TritonCompactionCountReader countReader(*this, seg, slots, externalInputs, numExternalInputs, outputSlots,
                                          totalOutputSlots);
  for (const auto& range : compiledRanges) {
    std::string shrinkFailReason;
    if (kernelspec::shrinkDataDependentOutputs(kernelspec::kEngineTriton, ordinal, slots, range.first, range.second,
                                               externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                                               dynamicOutputResizer, countReader, actualStream,
                                               /*provenNonCaptured=*/true, shrinkFailReason) != Status::OK) {
      return failDd(shrinkFailReason);
    }
  }
  return Status::OK;
}

// ─── Cache invalidation ────────────────────────────────────────────────────

std::unordered_set<int> TritonGraphBackend::getGapSlots(
    const GraphSegment& seg, NativeSlot* slots,
    NDArray** outputSlots, int totalOutputSlots) const {
  std::unordered_set<int> gapSlots;

  int activeDevice = 0;
  cudaGetDevice(&activeDevice);
  auto& gapEnv = sd::Environment::getInstance();
  bool graphCapture = gapEnv.tritonGraphCapture();
  std::lock_guard<std::mutex> lock(cacheMtx_);
  // Recover segInternalDtypeHash via secondary index (no outputSlots here).
  const size_t recoveredDtypeHash = lookupDtypeHash(seg.def.startSlot, seg.def.endSlot,
                                                    seg.def.shapeKeyState.compiledShapeKey,
                                                    activeDevice, &seg);
  SegmentCacheKey key(seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, activeDevice,
                      graphCapture, &seg, recoveredDtypeHash);
  auto it = cache_.find(key);
  const CompiledSegment* gapCompiledSeg = (it != cache_.end()) ? &it->second : nullptr;
  if (gapCompiledSeg == nullptr) {
    // Recovered hash may be stale/0 — a false miss here classifies EVERY slot as a gap
    // (whole segment re-executed natively). Loose-match before giving up.
    gapCompiledSeg = findCompiledSegmentAnyDtype(key);
  }
  if (gapCompiledSeg == nullptr) {
    gapCompiledSeg = findCompiledSegmentForLiveSegment(key);
  }
  if (gapCompiledSeg == nullptr) {
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      gapSlots.insert(s);
    }
    return gapSlots;
  }
  if (gapCompiledSeg->rawBufferCopy) {
    return gapSlots;
  }

  // Triton compiles concrete tensor extents. Value-dependent producers must stay
  // live so they can refresh their data and re-run shape inference every step. A
  // compiled consumer, however, is safe when the producer's current output metadata
  // exactly matches the metadata recorded on that kernel argument. This distinction
  // is essential for fixed-capacity decode masks/KV tensors: their values change on
  // every token, but their rank, extents, strides, and dtype do not.
  //
  // If a value-dependent producer later changes shape, executeSlot's frozen-shape
  // contract fails before the consumer is launched. The comparison here additionally
  // prevents admitting a consumer whose warmup tensor never matched its compiled
  // extent. Unknown or incomplete metadata always stays live.
  //
  // A producer whose every shape-value input is frozen (a graph constant, or the output
  // of a frozen-constant slot) has nothing that could move its extent: the values the
  // compiled kernel baked are the values every later execution sees. Such a producer
  // (randomuniform over a constant shape, range over constant bounds) is an ordinary
  // fixed-extent kernel and runs compiled; keeping it live would run a native op in
  // place of the kernel the segment compiled for it.
  auto shapeControlIsFrozen = [&](int slotIdx) {
    const auto& slot = slots[slotIdx];
    if (slot.flags.isDynamicShape || slot.hasDynamicOutputSize() || slot.ident.op == nullptr) {
      return false;
    }
    const auto* descriptor = slot.ident.op->getOpDescriptor();
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (!descriptor->usesInputValuesForShape(i, slot.wiring.numInputs, slot.args.numIArgs,
                                               slot.args.bArgs, slot.args.numBArgs)) {
        continue;
      }
      const int sourceSlot = slot.wiring.inputSourceIndices[i];
      if (sourceSlot < 0) {
        if (slot.wiring.inputSourceTypes[i] != SOURCE_CONSTANT) return false;
        continue;
      }
      // Producers precede their consumers in step order.
      int producer = -1;
      for (int p = slotIdx - 1; p >= 0 && producer < 0; p--) {
        for (int o = 0; o < slots[p].wiring.numOutputs; o++) {
          if (slots[p].wiring.outputSlotIndices[o] == sourceSlot) {
            producer = p;
            break;
          }
        }
      }
      if (producer < 0 || !slots[producer].frozenConstantSlot()) return false;
    }
    return true;
  };
  auto hasLiveValueDependentShape = [&](int slotIdx) {
    return slots[slotIdx].hasValueDependentShape() && !shapeControlIsFrozen(slotIdx);
  };

  std::unordered_set<int> dynamicShapeOutputSlots;
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
    const auto& slot = slots[s];
    if (!hasLiveValueDependentShape(s)) continue;
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      const int outputSlot = slot.wiring.outputSlotIndices[o];
      if (outputSlot >= 0) dynamicShapeOutputSlots.insert(outputSlot);
    }
  }

  // ADR-0194 R4: argument `argIndex` of `kernel` against the live output, each extent and stride
  // through canonicalExtent / canonicalStride under the kernel's record (CompiledKernel::baked,
  // rows in argSlotMapping order; every(): every extent and stride exactly, as before).
  auto compiledArgMatchesCurrent = [&](const auto& kernel, size_t argIndex, int sourceSlot) {
    const TritonKernelArg& arg = kernel.argSlotMapping[argIndex];
    if (outputSlots == nullptr || sourceSlot < 0 || sourceSlot >= totalOutputSlots ||
        !arg.shapeKnown) {
      return false;
    }
    NDArray* current = outputSlots[sourceSlot];
    if (current == nullptr || !current->hasValidShapeInfo()) return false;
    // A storage-view argument is compiled over the view dtype while the bound
    // array keeps its live dtype, so the compare goes through the predicate.
    kernelspec::SlotOperand compiledOperand;
    compiledOperand.type = arg.dtype;
    compiledOperand.liveType = arg.liveType;
    if (!kernelspec::operandBindsLive(compiledOperand, current->dataType()) ||
        current->rankOf() != static_cast<int>(arg.shape.size())) {
      return false;
    }
    for (int d = 0; d < current->rankOf(); d++) {
      const size_t axis = static_cast<size_t>(d);
      const bool bakedExtent = kernel.baked.bakes(argIndex, axis);
      if (canonicalExtent(current->sizeAt(d), bakedExtent) != canonicalExtent(arg.shape[axis], bakedExtent))
        return false;
    }
    if (current->rankOf() > 0) {
      // Unknown layout is not an exact match. Cached shape extents alone do not
      // distinguish contiguous tensors from live views with the same dimensions.
      if (arg.strides.size() != arg.shape.size()) return false;
      for (int d = 0; d < current->rankOf(); d++) {
        const size_t axis = static_cast<size_t>(d);
        const bool bakedStride = kernel.baked.bakesStride(argIndex, axis);
        if (canonicalStride(current->strideAt(d), bakedStride) != canonicalStride(arg.strides[axis], bakedStride))
          return false;
      }
    }
    return true;
  };

  std::unordered_set<int> coveredSlots;
  for (const auto& sk : gapCompiledSeg->subKernels) {
    bool dynamicShapeHazard = false;
    int hazardSlot = -1;
    int hazardSourceSlot = -1;
    const char* hazardReason = nullptr;
    for (int s = sk.startSlot_; s <= sk.endSlot_ && !dynamicShapeHazard; s++) {
      const auto& slot = slots[s];
      if (hasLiveValueDependentShape(s)) {
        // The shape-control input is structurally live (not a graph constant), but the
        // compiled sub-kernel baked this slot's own output shape/stride metadata at
        // compile time. If that baked metadata still matches the slot's *current* output
        // array -- the same empirical staleness check already applied below to downstream
        // consumers of a dynamic-shape producer -- the live shape source has not actually
        // produced a different extent since compilation, so replaying the compiled kernel
        // is safe. Only treat this as a hazard when the current shape has drifted from what
        // the kernel compiled for, or when no compiled output arg can be found at all.
        bool producerOutputMatchesCompiled = slot.wiring.numOutputs > 0;
        for (int o = 0; o < slot.wiring.numOutputs && producerOutputMatchesCompiled; o++) {
          const int outSlot = slot.wiring.outputSlotIndices[o];
          bool hasMatchingCompiledOutputArg = false;
          if (outSlot >= 0) {
            for (size_t argIndex = 0; argIndex < sk.argSlotMapping.size(); ++argIndex) {
              const auto& arg = sk.argSlotMapping[argIndex];
              if (arg.isOutput && arg.slotIndex == outSlot &&
                  compiledArgMatchesCurrent(sk, argIndex, outSlot)) {
                hasMatchingCompiledOutputArg = true;
                break;
              }
            }
          }
          if (!hasMatchingCompiledOutputArg) producerOutputMatchesCompiled = false;
        }
        if (!producerOutputMatchesCompiled) {
          dynamicShapeHazard = true;
          hazardSlot = s;
          hazardReason = "value-dependent producer is inside compiled subkernel";
          break;
        }
      }
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        const int sourceSlot = slot.wiring.inputSourceIndices[i];
        if (sourceSlot < 0 || dynamicShapeOutputSlots.count(sourceSlot) == 0) continue;

        bool hasMatchingCompiledArg = false;
        for (size_t argIndex = 0; argIndex < sk.argSlotMapping.size(); ++argIndex) {
          const auto& arg = sk.argSlotMapping[argIndex];
          if (!arg.isOutput && arg.slotIndex == sourceSlot &&
              compiledArgMatchesCurrent(sk, argIndex, sourceSlot)) {
            hasMatchingCompiledArg = true;
            break;
          }
        }
        if (!hasMatchingCompiledArg) {
          dynamicShapeHazard = true;
          hazardSlot = s;
          hazardSourceSlot = sourceSlot;
          hazardReason = "value-dependent input metadata differs from compiled argument";
          break;
        }
      }
    }

    if (dynamicShapeHazard) {
      for (int s = sk.startSlot_; s <= sk.endSlot_; s++) {
        gapSlots.insert(s);
      }
      DSP_DIAG_SEG(SHAPE, seg.def.startSlot,
          "DYNAMIC_SHAPE_SUBKERNEL_GAP: seg[%d-%d] subK[%d-%d] "
          "hazardSlot=%d sourceSlot=%d reason='%s'; executing the whole subkernel live",
          seg.def.startSlot, seg.def.endSlot, sk.startSlot_, sk.endSlot_,
          hazardSlot, hazardSourceSlot, hazardReason != nullptr ? hazardReason : "unknown");
      continue;
    }

    for (int s = sk.startSlot_; s <= sk.endSlot_; s++) {
      coveredSlots.insert(s);
    }
  }

  for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
    if (coveredSlots.find(s) == coveredSlots.end()) {
      gapSlots.insert(s);
    }
  }

  DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "NativeDSP: getGapSlots: seg[%d-%d] %d subKernels, %d covered, %d gap slots (of %d total)",
               seg.def.startSlot, seg.def.endSlot,
               static_cast<int>(gapCompiledSeg->subKernels.size()),
               static_cast<int>(coveredSlots.size()),
               static_cast<int>(gapSlots.size()),
               seg.def.endSlot - seg.def.startSlot + 1);

  return gapSlots;
}

TritonGraphBackend::KernelParameterAudit TritonGraphBackend::getKernelParameterAudit(
    const void* function, int deviceId) const {
  KernelParameterAudit result;
  std::lock_guard<std::mutex> lock(cacheMtx_);
  for (const auto& entry : cache_) {
    if (entry.first.deviceId != deviceId) continue;
    for (const auto& kernel : entry.second.subKernels) {
      if (kernel.kernelFunction() != function || kernel.parameterAudit.count < 0) continue;
      const auto& candidate = kernel.parameterAudit;
      if (result.count >= 0) {
        if (result.count != candidate.count) return KernelParameterAudit{};
        for (int i = 0; i < 4; i++) {
          if (result.widths[i] != candidate.widths[i] || result.pointers[i] != candidate.pointers[i]) {
            return KernelParameterAudit{};
          }
        }
      }
      result = candidate;
    }
  }
  return result;
}

#ifdef SD_CUDA
// A compiled entry can be retired before any launch consumes its allocations.
// Destroying the ready event does not complete cudaMallocAsync; cudaFree on that
// allocation would race its creation. This is a teardown-only event boundary,
// separate from the kernel-consumption retirement in releaseAliasBindings().
static void retirePreallocationReadyEvent(void*& opaqueEvent) {
  if (opaqueEvent == nullptr) return;
  const auto event = reinterpret_cast<cudaEvent_t>(opaqueEvent);
  noteActivePlanHostWait();
  auto status = cudaEventSynchronize(event);
  if (status != cudaSuccess) {
    DSP_THROW(MEMORY, "Triton allocation retirement wait failed: %s", cudaGetErrorString(status));
  }
  status = cudaEventDestroy(event);
  if (status != cudaSuccess) {
    DSP_THROW(MEMORY, "Triton allocation retirement event release failed: %s", cudaGetErrorString(status));
  }
  opaqueEvent = nullptr;
}
#endif

void TritonGraphBackend::invalidateCache() {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  // Sub-kernel modules are shared (per device and content) and owned by the
  // shared module table: clearing cache_ drops the segment references, and
  // releaseOrphanSharedModules (loadedKernelsMtx_ under cacheMtx_, the
  // documented lock order) then unloads every module no segment and no live
  // capture holds.
	  for (auto& entry : cache_) {
		    auto& seg = entry.second;
#ifdef SD_CUDA
    std::vector<void*> evidenceModules;
    for (const auto& kernel : seg.subKernels) evidenceModules.push_back(kernel.gpuModule());
    gpuArtifactRelease(seg.evidence, evidenceModules);
    retirePreallocationReadyEvent(seg.preallocReadyEvent);
#endif
	    // Determine device for memory tracking
	    int segDeviceId = 0;
    if (!seg.subKernels.empty() && seg.subKernels[0].cachedArgTableDeviceId >= 0)
      segDeviceId = seg.subKernels[0].cachedArgTableDeviceId;

    for (auto& kernel : seg.subKernels) releaseAliasBindings(kernel);
    releaseAliasArena(seg);
    // Free consolidated arg table buffers FIRST (before per-kernel cleanup,
    // because per-kernel pointers are offsets into these buffers).
    if (seg.useConsolidatedArgTable) {
      if (seg.consolidatedArgTableDevice != nullptr) {
        auto& memPool = sd::memory::CudaMemoryPool::getInstance();
        const int allocationDevice = seg.consolidatedArgTableDeviceId >= 0
            ? seg.consolidatedArgTableDeviceId
            : segDeviceId;
        recordModuleFree(allocationDevice, seg.consolidatedArgTableBytes);
        memPool.free(seg.consolidatedArgTableDevice, allocationDevice);
        seg.consolidatedArgTableDevice = nullptr;
        seg.consolidatedArgTableBytes = 0;
      }
      if (seg.consolidatedArgTableHostPinned != nullptr) {
        auto& memPool = sd::memory::CudaMemoryPool::getInstance();
        // Capture-owned: destruction belongs to the replay handle (baked H2D src).
        if (!seg.consolidatedArgTableCaptureOwned) {
          memPool.freePinnedHost(seg.consolidatedArgTableHostPinned);
        }
        seg.consolidatedArgTableHostPinned = nullptr;
        seg.consolidatedArgTableCaptureOwned = false;
      }
      // Null out per-kernel pointers (they were offsets into consolidated buffer,
      // NOT independent allocations — do NOT cudaFree them!)
      for (auto& kernel : seg.subKernels) {
        kernel.cachedArgTableDevice = nullptr;
        kernel.cachedArgTableBytes = 0;
        kernel.cachedArgTableDeviceId = -1;
        kernel.cachedArgTableHostPinned = nullptr;
        kernel.cachedArgTableHostPinnedBytes = 0;
      }
    }
    for (auto& kernel : seg.subKernels) {
      int kDevId = kernel.cachedArgTableDeviceId >= 0 ? kernel.cachedArgTableDeviceId : segDeviceId;
      // Only free per-kernel arg tables if NOT consolidated (consolidated
      // arg tables were freed above; per-kernel pointers are interior offsets).
      if (!seg.useConsolidatedArgTable && kernel.cachedArgTableDevice != nullptr) {
        recordModuleFree(kDevId, kernel.cachedArgTableBytes);
        // Guard: capture workspace interior pointers cannot be individually freed.
        if (!sd::memory::CudaMemoryPool::getInstance().isInCaptureWorkspace(kernel.cachedArgTableDevice)) {
          cudaFree(kernel.cachedArgTableDevice);
        }
        kernel.cachedArgTableDevice = nullptr;
        kernel.cachedArgTableBytes = 0;
        kernel.cachedArgTableDeviceId = -1;
      }
      if (!seg.useConsolidatedArgTable && kernel.cachedArgTableHostPinned != nullptr) {
        auto& memPool = sd::memory::CudaMemoryPool::getInstance();
        if (!kernel.cachedArgTableCaptureOwned) {
          memPool.freePinnedHost(kernel.cachedArgTableHostPinned);
        }
        kernel.cachedArgTableHostPinned = nullptr;
        kernel.cachedArgTableHostPinnedBytes = 0;
        kernel.cachedArgTableCaptureOwned = false;
      }
      if (kernel.cachedGlobalScratchDevice != nullptr) {
        recordModuleFree(kernel.cachedGlobalScratchDeviceId >= 0 ? kernel.cachedGlobalScratchDeviceId : segDeviceId,
                         kernel.cachedGlobalScratchBytes);
        // Guard: capture workspace interior pointers cannot be individually freed.
        if (!sd::memory::CudaMemoryPool::getInstance().isInCaptureWorkspace(kernel.cachedGlobalScratchDevice)) {
          cudaFree(kernel.cachedGlobalScratchDevice);
        }
        kernel.cachedGlobalScratchDevice = nullptr;
        kernel.cachedGlobalScratchBytes = 0;
        kernel.cachedGlobalScratchDeviceId = -1;
      }
      for (auto& member : kernel.runtime) gpuReleaseRuntimeStateBinding(member.binding, kernel.gpuModule());
      gpuReleaseRangeShapeTable(kernel.rangeShapeTable, kernel.gpuModule());
      kernel.module.reset();
    }
    releaseStageWorkspace(seg, [&](int device, size_t bytes) { recordModuleFree(device, bytes); });
  }
  cache_.clear();
  noteBindingsChanged();
  aliasPreflightPassed_.clear();
  failedCache_.clear();
  dtypeIndex_.clear();
  lastCompilationAudit_.clear();
  releaseOrphanSharedModules();
}

bool TritonGraphBackend::rollbackCaptureOwnershipForSegments(
    const std::vector<const GraphSegment*>& segmentInstances) {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  const std::unordered_set<const GraphSegment*> owners(segmentInstances.begin(),
                                                       segmentInstances.end());
  auto& memPool = sd::memory::CudaMemoryPool::getInstance();
  int restoredHostTables = 0;
  // Module ownership needs no rollback here: the failed capture's retains
  // live in tl_capturedModules and the abort path's TLS cleanup releases
  // them. Modules still pinned after that belong to other live handles.
  int handlePinnedModules = 0;
  bool restored = true;

  for (auto& entry : cache_) {
    if (owners.count(entry.first.segmentInstance) == 0) continue;
    auto& compiledSegment = entry.second;
#ifdef SD_CUDA
    if (compiledSegment.consolidatedArgTableCaptureOwned) {
      void* replacement = memPool.allocatePinnedHost(compiledSegment.consolidatedArgTableBytes);
      compiledSegment.consolidatedArgTableHostPinned = replacement;
      if (replacement != nullptr) {
        compiledSegment.consolidatedArgTableCaptureOwned = false;
        for (size_t ki = 0; ki < compiledSegment.subKernels.size(); ki++) {
          const size_t offset = ki < compiledSegment.consolidatedArgTableOffsets.size()
              ? compiledSegment.consolidatedArgTableOffsets[ki]
              : 0;
          compiledSegment.subKernels[ki].cachedArgTableHostPinned =
              static_cast<char*>(replacement) + offset;
          if (compiledSegment.subKernels[ki].useIndirectArgs) {
            compiledSegment.subKernels[ki].cachedArgTableCaptureOwned = false;
          }
        }
        restoredHostTables++;
      } else {
        restored = false;
      }
    }
#endif
    noteBindingsChanged();
    for (auto& kernel : compiledSegment.subKernels) {
      kernel.aliasBindingsCaptured = false;
      kernel.argumentVersion = 0;
      if (!compiledSegment.useConsolidatedArgTable && kernel.cachedArgTableCaptureOwned) {
        void* replacement = memPool.allocatePinnedHost(kernel.cachedArgTableHostPinnedBytes);
        kernel.cachedArgTableHostPinned = replacement;
        if (replacement != nullptr) {
          kernel.cachedArgTableCaptureOwned = false;
          restoredHostTables++;
        } else {
          restored = false;
        }
      }
      if (sd::graph::modreg::handleRefCount(kernel.gpuModule()) > 0) handlePinnedModules++;
    }
  }

  DSP_DIAG(MEMORY,
           "TritonGraphBackend: rolled back failed capture ownership for %zu segments "
           "(hostTables=%d handlePinnedModules=%d restored=%d); compiled cache %s",
           segmentInstances.size(), restoredHostTables, handlePinnedModules,
           restored ? 1 : 0, restored ? "retained" : "must be invalidated");
  return restored;
}

void TritonGraphBackend::invalidateCacheForSegments(
    const std::vector<const GraphSegment*>& segmentInstances) {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  int freedEntries = 0;
  int freedModules = 0;
  const std::unordered_set<const GraphSegment*> owners(segmentInstances.begin(),
                                                       segmentInstances.end());

  auto it = cache_.begin();
  while (it != cache_.end()) {
    if (owners.count(it->first.segmentInstance) == 0) {
      ++it;
      continue;
    }

	    auto& seg = it->second;
#ifdef SD_CUDA
    std::vector<void*> evidenceModules;
    for (const auto& kernel : seg.subKernels) evidenceModules.push_back(kernel.gpuModule());
    gpuArtifactRelease(seg.evidence, evidenceModules);
    retirePreallocationReadyEvent(seg.preallocReadyEvent);
#endif
	    // Determine device for memory tracking (use first kernel's cached device, or 0)
	    int segDeviceId = 0;
    if (!seg.subKernels.empty() && seg.subKernels[0].cachedArgTableDeviceId >= 0)
      segDeviceId = seg.subKernels[0].cachedArgTableDeviceId;

    for (auto& kernel : seg.subKernels) releaseAliasBindings(kernel);
    releaseAliasArena(seg);
    // Free resources (same logic as invalidateCache)
    if (seg.useConsolidatedArgTable) {
      if (seg.consolidatedArgTableDevice != nullptr) {
        auto& memPool = sd::memory::CudaMemoryPool::getInstance();
        const int allocationDevice = seg.consolidatedArgTableDeviceId >= 0
            ? seg.consolidatedArgTableDeviceId
            : segDeviceId;
        recordModuleFree(allocationDevice, seg.consolidatedArgTableBytes);
        memPool.free(seg.consolidatedArgTableDevice, allocationDevice);
      }
      if (seg.consolidatedArgTableHostPinned != nullptr) {
        auto& memPool = sd::memory::CudaMemoryPool::getInstance();
        if (!seg.consolidatedArgTableCaptureOwned) {
          memPool.freePinnedHost(seg.consolidatedArgTableHostPinned);
        }
      }
      for (auto& kernel : seg.subKernels) {
        kernel.cachedArgTableDevice = nullptr;
        kernel.cachedArgTableBytes = 0;
        kernel.cachedArgTableHostPinned = nullptr;
        kernel.cachedArgTableHostPinnedBytes = 0;
      }
    }
    for (auto& kernel : seg.subKernels) {
      int kDevId = kernel.cachedArgTableDeviceId >= 0 ? kernel.cachedArgTableDeviceId : segDeviceId;
      if (!seg.useConsolidatedArgTable && kernel.cachedArgTableDevice != nullptr) {
        recordModuleFree(kDevId, kernel.cachedArgTableBytes);
        // Guard: capture workspace interior pointers cannot be individually freed.
        if (!sd::memory::CudaMemoryPool::getInstance().isInCaptureWorkspace(kernel.cachedArgTableDevice)) {
          cudaFree(kernel.cachedArgTableDevice);
        }
      }
      if (!seg.useConsolidatedArgTable && kernel.cachedArgTableHostPinned != nullptr) {
        auto& memPool = sd::memory::CudaMemoryPool::getInstance();
        if (!kernel.cachedArgTableCaptureOwned) {
          memPool.freePinnedHost(kernel.cachedArgTableHostPinned);
        }
      }
      if (kernel.cachedGlobalScratchDevice != nullptr) {
        recordModuleFree(kernel.cachedGlobalScratchDeviceId >= 0 ? kernel.cachedGlobalScratchDeviceId : segDeviceId,
                         kernel.cachedGlobalScratchBytes);
        // Guard: capture workspace interior pointers cannot be individually freed.
        if (!sd::memory::CudaMemoryPool::getInstance().isInCaptureWorkspace(kernel.cachedGlobalScratchDevice)) {
          cudaFree(kernel.cachedGlobalScratchDevice);
        }
      }
      for (auto& member : kernel.runtime) gpuReleaseRuntimeStateBinding(member.binding, kernel.gpuModule());
      gpuReleaseRangeShapeTable(kernel.rangeShapeTable, kernel.gpuModule());
      // Drop the segment reference on the shared module. The module stays
      // resident for the next equivalent kernel (same content, same device)
      // until the residency LRU evicts it; a live capture handle keeps it
      // pinned until that handle is destroyed.
      if (kernel.module) {
        kernel.module.reset();
        freedModules++;
      }
    }
    releaseStageWorkspace(seg, [&](int device, size_t bytes) { recordModuleFree(device, bytes); });
    // Remove from secondary dtype index.
    {
      const auto& k = it->first;
      dtypeIndex_.erase(DtypeIndexKey{k.startSlot, k.endSlot, k.shapeKey,
                                      k.deviceId, k.segmentInstance});
    }
    freedEntries++;
    aliasPreflightPassed_.erase(it->first.segmentInstance);
    noteBindingsChanged();
    it = cache_.erase(it);
  }

  // Also remove matching failed cache entries
  auto fit = failedCache_.begin();
  while (fit != failedCache_.end()) {
    if (owners.count(fit->segmentInstance) != 0) {
      fit = failedCache_.erase(fit);
    } else {
      ++fit;
    }
  }

  if (freedEntries > 0) {
    DSP_DIAG(MEMORY, "TritonGraphBackend::invalidateCacheForSegments: freed %d cache entries (released %d "
             "shared-module references) for %d segment instances",
             freedEntries, freedModules, static_cast<int>(segmentInstances.size()));
    // Released references may have left unpinned orphans on a device that is
    // over budget: let the LRU trim now rather than at the next module load.
    evictAllDevicesIfOverBudget();
  }
}

}  // namespace graph
}  // namespace sd

#endif // HAVE_TRITON
