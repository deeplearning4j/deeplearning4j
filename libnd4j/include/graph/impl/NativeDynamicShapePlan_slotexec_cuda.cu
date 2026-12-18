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

/**
 * NativeDynamicShapePlan — Slot Execution CUDA Support
 *
 * Contains CUDA-specific implementations for slot execution:
 *   - platformPrezeroSegmentOutputs: batched cudaMemsetAsync for output zeroing
 *   - platformReconcileOutputActuality: device sync for control arrays post-exec
 *   - platformValidateSlotInputBuffer: null GPU buffer detection
 *   - platformLogSlotOutput: triton verify kernel logging
 *
 * CPU stubs for these methods are in NativeDynamicShapePlan_cuda_stubs.cpp.
 */

#ifdef SD_CUDA

#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspThreadState.h>
#include <graph/DspVerifyUtils.h>
#include <graph/gpu/DspCudaDispatch.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <system/Environment.h>
#include <cuda_runtime.h>
#include <unordered_map>

namespace sd {
namespace graph {

Status NativeDynamicShapePlan::platformExecuteSlot(const NativeSlot& slot,
                                                   Context& context) {
  // An eager slot reads and writes the LIVE buffers. A drifted in-place
  // external whose replayed writes still sit only in its captured copy
  // (flushReboundWritebacks defers them to the last writer's range) is
  // published first, ordered onto this slot's stream - no host wait.
  if (!pendingReboundWritebacks_.empty() && slots_ != nullptr && numSlots_ > 0 &&
      &slot >= slots_ && &slot < slots_ + numSlots_) {
    const int slotIndex = static_cast<int>(&slot - slots_);
    void* liveStream = dspGetExecutionStream();
    const cudaStream_t orderStream =
        liveStream != nullptr ? reinterpret_cast<cudaStream_t>(liveStream) : cudaStreamPerThread;
    const std::string writebackError = flushDirtyReboundWritebacks(slotIndex, orderStream);
    if (!writebackError.empty()) {
      DSP_DIAG(EXECUTE, "platformExecuteSlot: REBOUND write-back before slot %d (%s) failed: %s",
               slotIndex, slot.ident.opName.c_str(), writebackError.c_str());
      return Status::KERNEL_FAILURE;
    }
  }

  // During warmup, record the CUDA provenance of every pointer handed to the op.
  // This is intentionally diagnostic-only: it identifies cross-device slot
  // allocation before the asynchronous kernel can report an opaque error 700.
  if (DSP_DIAG_ENABLED(EXECUTE)) {
    int currentDevice = -1;
    const auto deviceStatus = cudaGetDevice(&currentDevice);
    if (deviceStatus != cudaSuccess) {
      DSP_DIAG(EXECUTE, "SLOT_POINTER_PROVENANCE: cudaGetDevice failed op=%s err=%s",
               slot.ident.opName.c_str(), cudaGetErrorString(deviceStatus));
      // platformExecuteSlot runs during capture-building warmup (same stream as the
      // in-flight cudaStreamBeginCapture); a throw here would abort mid-capture without
      // ending it. Record instead.
      DebugHelper::clearExpectedCudaErrorNoexcept(deviceStatus,
          "NativeDynamicShapePlan_slotexec_cuda.cu: SLOT_POINTER_PROVENANCE cudaGetDevice");
    }

    auto logPointer = [&](const char* kind, int index, NDArray* array) {
      if (array == nullptr || array->isEmpty()) return;
      auto* buffer = array->dataBuffer();
      // The raw storage pointer: specialBuffer() would sync or migrate the
      // storage this diagnostic only reports.
      void* pointer = nullptr;
      if (buffer != nullptr && buffer->special() != nullptr) {
        pointer = static_cast<int8_t*>(buffer->special()) + array->offset() * array->sizeOfT();
      }
      if (buffer == nullptr || pointer == nullptr) {
        DSP_DIAG(EXECUTE,
                 "SLOT_POINTER_PROVENANCE op=%s kind=%s[%d] ptr=%p currentDevice=%d "
                 "bufferDevice=%d attrs=unavailable",
                 slot.ident.opName.c_str(), kind, index, pointer, currentDevice,
                 buffer == nullptr ? -1 : buffer->deviceId());
        return;
      }

      cudaPointerAttributes attributes{};
      const auto pointerStatus = cudaPointerGetAttributes(&attributes, pointer);
      if (pointerStatus == cudaSuccess) {
        DSP_DIAG(EXECUTE,
                 "SLOT_POINTER_PROVENANCE op=%s kind=%s[%d] ptr=%p currentDevice=%d "
                 "bufferDevice=%d pointerDevice=%d pointerType=%d bytes=%lld",
                 slot.ident.opName.c_str(), kind, index, pointer, currentDevice,
                 buffer->deviceId(), attributes.device, static_cast<int>(attributes.type),
                 static_cast<long long>(buffer->getLenInBytes()));
      } else {
        DSP_DIAG(EXECUTE,
                 "SLOT_POINTER_PROVENANCE op=%s kind=%s[%d] ptr=%p currentDevice=%d "
                 "bufferDevice=%d attrsError=%s bytes=%lld",
                 slot.ident.opName.c_str(), kind, index, pointer, currentDevice,
                 buffer->deviceId(), cudaGetErrorString(pointerStatus),
                 static_cast<long long>(buffer->getLenInBytes()));
        // Same capture-reachable path as the cudaGetDevice diagnostic above: record, don't throw.
        DebugHelper::clearExpectedCudaErrorNoexcept(pointerStatus,
            "NativeDynamicShapePlan_slotexec_cuda.cu: SLOT_POINTER_PROVENANCE cudaPointerGetAttributes");
      }
    };

    auto& inputs = context.fastpath_in();
    for (int i = 0; i < static_cast<int>(inputs.size()); i++) {
      logPointer("input", i, inputs[i]);
    }
    auto& outputs = context.fastpath_out();
    for (int i = 0; i < static_cast<int>(outputs.size()); i++) {
      logPointer("output", i, outputs[i]);
    }
  }

  // A random slot needs the generator armed by bindRandomGenerator for this execution.
  // Its draws read the plan generator's device-resident state in place; the few ops that use
  // it on the host declare OP_TRAIT_NATIVE_HOST_LOOP (requiresLiveHostExecution) and read
  // only the never-advancing root or write the host value, so no host catch-up is needed here.
  requireBoundRandomGeneratorForSlot(slot);

  // Composite replay normally suppresses D2H synchronization, which would leave a
  // host read inside execute() at the previous plan invocation's host values. Two
  // kinds of slot read device data on the host at every execution and so run with it
  // lifted: runtime-controlled slice-family ops materialize begin/size tensors, and a
  // slot that requiresLiveHostExecution() (host readback, dynamic output size, native
  // host loop) exists to decide on the host from this execution's values, such as a
  // scan axis produced on the device. Static-argument slices do not perform that host
  // read and remain eligible for capture. Transfers stay on the gap stream, which
  // LaunchContext::getCudaStream() returns while it is set.
  if (slot.requiresLiveHostExecution() ||
      (slot.hasOpTrait(sd::ops::OP_TRAIT_SLICE) && slot.hasValueDependentShape())) {
    DspReplayGuard liveHostReadGuard(false);
    // List ops (ADR-0152) always carry OP_TRAIT_NATIVE_HOST_LOOP, so they always
    // take this branch; they need the VariableSpace-backed harness executeListSlot
    // builds -- see its definition in NativeDynamicShapePlan.cpp for why.
    if (slot.isListOp()) return executeListSlot(const_cast<NativeSlot&>(slot), context);
    return slot.ident.op->execute(&context);
  }

  return slot.ident.op->execute(&context);
}

// ── Platform prezero: batched cudaMemsetAsync ─────────────────────────────────
void NativeDynamicShapePlan::platformPrezeroSegmentOutputs(const GraphSegment& seg, void* stream) {
  // The stream parameter is the Java/JNI stream pointer. On first execution it
  // can still point at the LaunchContext fallback while platformBeginExecution
  // has already installed a plan-owned DSP stream for the slot op. Prezero must
  // run on the same live DSP stream as op->execute(); otherwise the async memset
  // can race after the sparse kernel and erase freshly-written outputs.
  void* liveStream = dspGetExecutionStream();
  auto cudaStr = liveStream != nullptr
      ? reinterpret_cast<cudaStream_t>(liveStream)
      : ((stream != nullptr) ? *static_cast<cudaStream_t*>(stream) : nullptr);

  // Collect qualifying buffers first, then batch-launch a single memset kernel
  // instead of issuing N individual cudaMemsetAsync driver calls.
  struct PrezeroTarget { void* buf; size_t bytes; int slotIdx; };
  constexpr int kStackCapacity = 128;
  PrezeroTarget stackBuf[kStackCapacity];
  std::vector<PrezeroTarget> heapBuf;
  PrezeroTarget* targets = stackBuf;
  int targetCount = 0;
  bool useHeap = false;

  // Build a per-slot GAP bitmap from the composite replay schedule (if any).
  // GAP slots execute live — their outputs must NOT be prezeroed because
  // islands captured after them read the live GAP results. Zeroing them
  // would cause e.g. tanh/sigmoid to see 0 inputs and produce wrong values.
  const bool hasComposite = !seg.exec.compositeReplaySchedule.units.empty();
  const size_t compositeUnitCount = seg.exec.compositeReplaySchedule.units.size();

  auto collectSlotTargets = [&](int s) {
    NativeSlot& slot = slots_[s];
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      int outIdx = slot.wiring.outputSlotIndices[o];
      if (outIdx < 0 || outIdx >= totalOutputSlots_) continue;
      if (slot.slotPhase.isViewProducer) continue;
      NDArray* arr = outputSlots_[outIdx];
      if (arr == nullptr) continue;
      if (arr->isView()) continue;
      // Skip prezero for outputs that share their DataBuffer with an input
      // (e.g., KvScatter with ARRAY_COPY_OFFSET_INPUT_0). Zeroing the shared
      // buffer would destroy the input data, which includes previously computed
      // KV cache entries accumulated across decode steps.
      if (sd::ArrayOptions::hasAnyCopyOffset(arr->shapeInfo())) {
        DSP_DIAG(MEMORY, "prezeroSegmentOutputs: SKIP slot=%d outIdx=%d op=%s (copy-offset, shared buffer)",
                 s, outIdx, slot.ident.opName.c_str());
        continue;
      }
      auto* db = arr->dataBuffer();
      if (db == nullptr) continue;
      size_t bytes = db->getLenInBytes();
      if (bytes == 0) continue;
      void* buf = arr->specialBuffer();
      if (buf == nullptr) continue;

      DSP_DIAG_SEG(MEMORY, s, "prezeroSegmentOutputs: seg[%d-%d] slot=%d outIdx=%d op=%s bytes=%lld stream=%p",
                   seg.def.startSlot, seg.def.endSlot, s, outIdx,
                   slot.ident.opName.c_str(), (long long)bytes, (void*)cudaStr);
      DSP_DIAG_SLOT_ZERO(outIdx, "prezero", cudaStr, "segment-prezero");

      if (targetCount >= kStackCapacity && !useHeap) {
        heapBuf.assign(stackBuf, stackBuf + targetCount);
        useHeap = true;
        targets = nullptr;
      }
      PrezeroTarget t{buf, bytes, s};
      if (useHeap) {
        heapBuf.push_back(t);
      } else {
        stackBuf[targetCount] = t;
      }
      targetCount++;
    }
  };

  if (!planLifecycle_.isSlotBySlot()) {
    // Once shapes are frozen, which slots have needsPrezero() and are not GAP slots
    // is static for this segment. Cache that compact list so steady-state replays
    // avoid scanning 800+ slots when 0 (or a handful) require prezero.
    struct CachedPrezeroSlotsEntry {
      const NativeDynamicShapePlan* plan = nullptr;
      const NativeSlot* slotsPtr = nullptr;
      int numSlots = 0;
      int startSlot = 0;
      int endSlot = 0;
      bool hasComposite = false;
      size_t compositeUnits = 0;
      std::vector<int> candidateSlots;
    };
    struct PrezeroLookupKey {
      const NativeDynamicShapePlan* plan;
      int startSlot;
      int endSlot;
      bool operator==(const PrezeroLookupKey& o) const {
        return plan == o.plan && startSlot == o.startSlot && endSlot == o.endSlot;
      }
    };
    struct PrezeroLookupHash {
      size_t operator()(const PrezeroLookupKey& k) const {
        size_t h = reinterpret_cast<uintptr_t>(k.plan);
        h ^= (static_cast<size_t>(k.startSlot) * 2654435761ULL) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
        h ^= (static_cast<size_t>(k.endSlot) * 2246822519ULL) + (h << 6) + (h >> 2);
        return h;
      }
    };
    static thread_local std::unordered_map<PrezeroLookupKey, CachedPrezeroSlotsEntry, PrezeroLookupHash>
        tl_prezeroSlotsCache;
    const PrezeroLookupKey prezeroKey{this, seg.def.startSlot, seg.def.endSlot};
    const CachedPrezeroSlotsEntry* cached = nullptr;
    auto prezeroIt = tl_prezeroSlotsCache.find(prezeroKey);
    if (prezeroIt != tl_prezeroSlotsCache.end()) {
      const auto& e = prezeroIt->second;
      if (e.slotsPtr == slots_ && e.numSlots == numSlots_ &&
          e.hasComposite == hasComposite && e.compositeUnits == compositeUnitCount) {
        cached = &e;
      }
    }
    if (cached == nullptr) {
      std::vector<bool> isGapSlot;
      if (hasComposite) {
        isGapSlot.resize(numSlots_, false);
        for (const auto& unit : seg.exec.compositeReplaySchedule.units) {
          if (unit.kind == REPLAY_UNIT_GAP) {
            for (int gs = unit.startSlot; gs <= unit.endSlot && gs < numSlots_; gs++) {
              if (gs >= 0) isGapSlot[gs] = true;
            }
          }
        }
      }
      CachedPrezeroSlotsEntry entry;
      entry.plan = this;
      entry.slotsPtr = slots_;
      entry.numSlots = numSlots_;
      entry.startSlot = seg.def.startSlot;
      entry.endSlot = seg.def.endSlot;
      entry.hasComposite = hasComposite;
      entry.compositeUnits = compositeUnitCount;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        if (s < 0 || s >= numSlots_) continue;
        if (!slots_[s].needsPrezero()) continue;
        if (hasComposite && isGapSlot[s]) continue;
        entry.candidateSlots.push_back(s);
      }
      if (tl_prezeroSlotsCache.size() >= 512) tl_prezeroSlotsCache.clear();
      cached = &(tl_prezeroSlotsCache[prezeroKey] = std::move(entry));
    }
    if (cached->candidateSlots.empty() && !DSP_DIAG_ENABLED(STREAM_SYNC)) {
      return;
    }
    for (int s : cached->candidateSlots) {
      if (!slots_[s].needsPrezero()) continue;
      collectSlotTargets(s);
    }
  } else {
    std::vector<bool> isGapSlot;
    if (hasComposite) {
      isGapSlot.resize(numSlots_, false);
      for (const auto& unit : seg.exec.compositeReplaySchedule.units) {
        if (unit.kind == REPLAY_UNIT_GAP) {
          for (int gs = unit.startSlot; gs <= unit.endSlot && gs < numSlots_; gs++) {
            if (gs >= 0) isGapSlot[gs] = true;
          }
        }
      }
    }

    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      if (s < 0 || s >= numSlots_) continue;
      NativeSlot& slot = slots_[s];

      if (!slot.needsPrezero()) continue;

      // GAP slots in a composite replay schedule execute live; their outputs
      // are inputs to subsequently captured islands. Never zero them here.
      if (hasComposite && isGapSlot[s]) {
        DSP_DIAG(MEMORY, "prezeroSegmentOutputs: SKIP slot=%d op=%s (GAP slot in composite schedule)",
                 s, slot.ident.opName.c_str());
        continue;
      }

      collectSlotTargets(s);
    }
  }

  if (useHeap) targets = heapBuf.data();

  // Dispatch: single buffer → direct memset, multiple → batched kernel
  if (targetCount == 1) {
    auto res = cudaMemsetAsync(targets[0].buf, 0, targets[0].bytes, cudaStr);
    // No legacy-stream cudaMemset retry for a capture error (901/906): it host-blocks, is not
    // ordered against cudaStr, and hides a capture that this stream must not be part of.
    // No silent "context recovery" for error 201/200/InvalidResourceHandle: a dead-stream
    // 201 means a stale/cross-thread execution stream — fixed at the root in
    // platformBeginExecution / DynamicShapePlanExecutor — so fail loud here instead of
    // masking it with a cudaSetDevice + synchronous-memset retry.
    if (res != cudaSuccess) {
      DSP_THROW_CUDA(MEMORY, res, "prezeroSegmentOutputs: cudaMemsetAsync failed for slot %d (bytes=%zu)", targets[0].slotIdx, targets[0].bytes);
    }
  } else if (targetCount > 1) {
    std::vector<void*> dstPtrs(targetCount);
    std::vector<size_t> sizes(targetCount);
    for (int i = 0; i < targetCount; i++) {
      dstPtrs[i] = targets[i].buf;
      sizes[i] = targets[i].bytes;
    }
    launchBatchMemset(cudaStr, dstPtrs.data(), sizes.data(), targetCount);
    DSP_DIAG(MEMORY, "prezeroSegmentOutputs: batched %d buffers into 1 kernel launch", targetCount);
  }

  // Log prezero summary (STREAM_SYNC so it's visible alongside sync decisions)
  {
    size_t totalBytes = 0;
    for (int i = 0; i < targetCount; i++) {
      totalBytes += (useHeap ? heapBuf[i].bytes : stackBuf[i].bytes);
    }
    DSP_DIAG(STREAM_SYNC,
             "prezeroSegmentOutputs: seg[%d-%d] zeroed %d buffers (%zuKB) execCount=%d",
             seg.def.startSlot, seg.def.endSlot, targetCount,
             totalBytes / 1024, executeCount_);
  }

  // Bump generation for all slots that were zeroed
  if (targetCount > 0) {
    int prevSlot = -1;
    for (int i = 0; i < targetCount; i++) {
      int s = targets[i].slotIdx;
      if (s != prevSlot) {
        slots_[s].bumpGeneration();
        prevSlot = s;
      }
    }
  }
}

// ── Platform reconcile output actuality ───────────────────────────────────────
void NativeDynamicShapePlan::platformReconcileOutputActuality(
    const char* stage, int stepIdx, const NativeSlot& slot, NDArray* output) {
  if (output == nullptr) return;
  auto* db = output->dataBuffer();
  if (db == nullptr || db->isClosed()) return;

  const bool primaryActual = db->isPrimaryActual();
  const bool specialActual = db->isSpecialActual();
  const bool needsDeviceVisibleControl =
      slot.isDataDependent() || slot.flags.outputShapeDependsOnInputValues ||
      ((output->dataType() == INT32 || output->dataType() == INT64 || output->dataType() == BOOL) &&
       output->lengthOf() > 0 && output->lengthOf() <= 32);

  if (primaryActual && !specialActual) {
    if (needsDeviceVisibleControl) {
      std::vector<NDArray*> reads{output};
      NDArray::prepareSpecialUse({}, reads);
      NDArray::registerSpecialUse({}, reads);
      DSP_DIAG(SHAPE,
               "CONTROL_OUTPUT_SYNC: stage=%s slot=%d (%s) "
               "prepared host-current output for device after native execution",
               stage, stepIdx, slot.ident.opName.c_str());
    }
  }
}

// ── Platform validate GPU buffer ──────────────────────────────────────────────
bool NativeDynamicShapePlan::platformValidateSlotInputBuffer(
    int stepIdx, const NativeSlot& slot, int inputIdx, NDArray* input) {
  if (input == nullptr || input->isEmpty()) return true;
  auto* db = input->dataBuffer();
  if (db == nullptr) return true;

  if (db->special() == nullptr) {
    DSP_DIAG_SLOT(EXECUTE, stepIdx,
        "NULL GPU buffer for slot %d (%s) input %d, srcIdx=%d "
        "len=%lld isClosed=%d isConst=%d exec=%d",
        stepIdx, slot.ident.opName.c_str(), inputIdx,
        slot.wiring.inputSourceIndices[inputIdx],
        (long long)input->lengthOf(), db->isClosed() ? 1 : 0,
        db->isConstant ? 1 : 0, executeCount_);
    return false;
  }
  return true;
}

// ── Platform reusable slot array validation (GPU-specific check) ──────────────
bool NativeDynamicShapePlan::platformValidateReusableSlotBuffer(NDArray* cached) {
  if (cached == nullptr) return true;
  auto* db = cached->dataBuffer();
  if (db == nullptr) return true;
  // On CUDA, a non-empty array with null special (device) buffer is invalid.
  if (db->special() == nullptr && !cached->isEmpty()) {
    return false;
  }

  // A plan may allocate a slot while device 0 is current and later execute
  // that slot in a secondary-device segment. The NDArray remains structurally
  // valid, but using its device-0 pointer from device 1 causes a deferred
  // illegal access in the consumer kernel. Treat this as a warmup cache miss;
  // the caller will discard the wrapper and allocate it after the segment
  // device has been bound.
  int currentDevice = -1;
  const auto deviceStatus = cudaGetDevice(&currentDevice);
  if (deviceStatus != cudaSuccess) {
    DSP_DIAG(MEMORY,
             "REUSABLE_SLOT_DEVICE_CHECK_FAILED: ptr=%p bufferDevice=%d err=%s",
             db->special(), db->deviceId(), cudaGetErrorString(deviceStatus));
    // Reachable from the same warmup/capture-building slot loop as platformExecuteSlot;
    // record rather than throw so an in-flight capture is never aborted mid-stream.
    DebugHelper::clearExpectedCudaErrorNoexcept(deviceStatus,
        "NativeDynamicShapePlan_slotexec_cuda.cu: REUSABLE_SLOT_DEVICE_CHECK cudaGetDevice");
    return false;
  }
  if (db->deviceId() != currentDevice) {
    DSP_DIAG(MEMORY,
             "REUSABLE_SLOT_DEVICE_MISMATCH: ptr=%p bufferDevice=%d currentDevice=%d "
             "bytes=%lld — forcing device-local reallocation",
             db->special(), db->deviceId(), currentDevice,
             static_cast<long long>(db->getLenInBytes()));
    return false;
  }

  return true;
}

// ── Platform log slot output (triton verify) ──────────────────────────────────
void NativeDynamicShapePlan::platformLogSlotOutput(
    int stepIdx, const char* opName, const char* tag,
    const int* outputSlotIndices, int numOutputs) {
  if (!Environment::getInstance().tritonVerifyKernels()) return;
  dspLogSlotOutput(stepIdx, opName, tag,
                   outputSlots_, outputSlotIndices, numOutputs, totalOutputSlots_);
}

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
