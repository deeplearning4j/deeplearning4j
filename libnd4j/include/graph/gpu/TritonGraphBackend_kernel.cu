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
#include <graph/LegacyOpTypeCodes.h>
#include <graph/gpu/TritonAliasPlanning.h>
#include <graph/gpu/TritonGraphBackend_internal.h>
#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspSegmentOutputUtils.h>
#include <graph/DspVerifyUtils.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <execution/KernelStatusRecord.h>
#include <execution/LaunchContext.h>
#include <helpers/DebugHelper.h>
#include <array/DataBuffer.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <graph/gpu/CapturedModuleRegistry.h>
#include <system/Environment.h>
#include <helpers/logger.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>
#include <unordered_map>

namespace sd {
namespace graph {

using namespace triton_internal;

// TritonAliasSpan, tritonAliasSpan, tritonAliasOrigin, readsBackOwnOutput and the alias scratch sizing/overlap
// helpers are TritonAliasPlanning.h's, shared with the Level Zero launcher.

// NativeDynamicShapePlan_cuda.cu: counts a host wait against the executing plan.
void noteActivePlanHostWait();
// CudaGraphHandle.cu: declared at namespace scope so MSVC/nvcc on Windows binds
// it to `sd::graph` rather than the global namespace.
extern thread_local cudaStream_t tl_dspVerifiedNonCapturingStream;

// The CUDA device current on this thread, the device the segment cache keys
// compiled segments by. A multi-device plan binds each segment's own device
// (platformBindSegmentDevice -> cudaSetDevice) before its replay bookkeeping
// runs, so a value latched once per thread names the first device the thread
// ever used rather than the bound segment's, and every lookup keyed on it
// misses the segment's published entry.
static inline int currentCudaDevice() {
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) THROW_EXCEPTION("TritonGraphBackend: cudaGetDevice failed");
  return device;
}

Status TritonGraphBackend::executeSingleKernel(CompiledSegment& owner, CompiledKernel& compiled,
                                                NativeSlot* slots,
                                                NDArray** externalInputs, int numExternalInputs,
                                                NDArray** outputSlots, int totalOutputSlots,
                                                void* stream, bool argTablePreCopied,
                                                NDArray** slotArrayCache) {
  int numBufferArgs = static_cast<int>(compiled.argSlotMapping.size());
  void* actualStream = (stream != nullptr) ? *static_cast<void**>(stream) : nullptr;
  auto failKernel = [&](const std::string& reason) {
    std::string message = reason + " [Triton kernel " +
                          std::to_string(compiled.startSlot_) + "-" +
                          std::to_string(compiled.endSlot_) +
                          ", status=KERNEL_FAILURE (50)]";
    auto* errorRef = LaunchContext::defaultContext()->errorReference();
    errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorRef->setErrorMessage(message);
    return Status::KERNEL_FAILURE;
  };

  // Reserve before reload and retain through every return/exception and through
  // launch submission. The complete capture set is reserved by the capture owner;
  // this single-kernel lease also closes the ordinary snapshot-to-launch race.
  ModuleResidencyLease launchLease(*this);
  reserveModuleResidency(launchLease, {compiled.module});

  // ── ModuleResidencyCache reload + LRU touch ──
  // If the kernel module was evicted by a prior over-budget sweep, reload it
  // from the disk cache before we touch any of its launch state.  Touch the
  // LRU tick on every launch so eviction picks the actually-coldest module.
  //
  // We deliberately reload BEFORE the stream-capture check below: a reload
  // during initial capture is fine (the new function pointer goes into the
  // captured graph), but evicting some OTHER module mid-capture would
  // invalidate the in-flight graph.  reloadModuleIfEvicted re-registers the
  // kernel which can trigger an eviction sweep — guard that by checking
  // capture status first and skipping the reload if we're already capturing.
  if (compiled.gpuModule() == nullptr) {
    bool earlyStreamIsCapturing = false;
    if (actualStream != nullptr) {
      cudaStream_t s = reinterpret_cast<cudaStream_t>(actualStream);
      earlyStreamIsCapturing = DebugHelper::streamIsBeingCaptured(&s);
    }
    if (earlyStreamIsCapturing) {
      DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSingleKernel: cannot reload evicted kernel "
                "[%d-%d] hash=%s while stream is capturing",
                compiled.startSlot_, compiled.endSlot_, compiled.diskCacheHash());
      return failKernel("module was evicted before capture");
    }
    Status reloadStatus = reloadModuleIfEvicted(&compiled);
    if (reloadStatus != Status::OK) {
      DSP_DIAG(EXECUTE,
               "TritonGraphBackend::executeSingleKernel: reload failed for evicted "
               "kernel [%d-%d] (hash=%s)",
               compiled.startSlot_, compiled.endSlot_, compiled.diskCacheHash());
      return reloadStatus;
    }
  }
  touchModule(&compiled);

  // Clear any sticky CUDA errors left by prior sub-kernel failures.
  // Without this, a device-side error (e.g., misaligned access) from an earlier
  // kernel execution contaminates the CUDA context and causes ALL subsequent
  // operations (memcpy, launch, etc.) to report the same stale error.
  {
    cudaError_t staleErr = cudaGetLastError();
    if (staleErr != cudaSuccess) {
      DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSingleKernel: cleared stale CUDA error before [%d-%d]: %s",
               compiled.startSlot_, compiled.endSlot_, cudaGetErrorString(staleErr));
    }
  }

  cudaStream_t cudaExecStream = reinterpret_cast<cudaStream_t>(actualStream);
  int currentDevice = -1;
  auto devErr = cudaGetDevice(&currentDevice);
  if (devErr != cudaSuccess) {
    DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSingleKernel: cudaGetDevice failed: %s",
              cudaGetErrorString(devErr));
    return failKernel("cudaGetDevice failed");
  }

  bool streamIsCapturing = false;
  if (actualStream != nullptr) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(actualStream);
    streamIsCapturing = DebugHelper::streamIsBeingCaptured(&s);
  }

  // A capture handle dropped the last pin on some shared module since the
  // last sweep, so orphans of destroyed plans may have become evictable: let
  // the LRU trim now (two atomic loads when nothing was unpinned). Never under
  // capture -- a module this capture launches later must stay resident -- and
  // never the module about to launch.
  if (!streamIsCapturing) sweepAfterModuleUnpin(currentDevice, compiled.module.get());

  // Snapshot the pair and take the capture retain under the LRU lock. Reserving
  // residency precedes reload; no sweep can unload either this function or a
  // later function in the capture's complete module set between here and launch.
  if (streamIsCapturing) tl_capturedModules.reserve(tl_capturedModules.size() + 1);
  void* launchModule = nullptr;
  void* launchFunction = nullptr;
  {
    std::lock_guard<std::mutex> lock(loadedKernelsMtx_);
    launchModule = compiled.gpuModule();
    launchFunction = compiled.kernelFunction();
    if (launchModule && launchFunction && streamIsCapturing &&
        std::find(tl_capturedModules.begin(), tl_capturedModules.end(), launchModule) ==
            tl_capturedModules.end()) {
      modreg::retainForHandle(launchModule);
      tl_capturedModules.push_back(launchModule);
    }
  }
  if (launchModule == nullptr || launchFunction == nullptr) {
    return failKernel("Triton module was evicted concurrently before launch");
  }

  // Pre-allocate output arrays for slots that don't have arrays yet: every
  // compiled member's output must exist before the kernel launches, since args
  // are resolved by pointer.
  for (auto& argMapping : compiled.argSlotMapping) {
    if (!argMapping.isOutput) continue;
    if (argMapping.slotIndex < 0 || argMapping.slotIndex >= totalOutputSlots) continue;
    if (outputSlots[argMapping.slotIndex] != nullptr) continue;
    // Need to allocate — use shape/dtype from the arg mapping
    if (!argMapping.shapeKnown) {
      DSP_DIAG(MEMORY, "TritonGraphBackend::executeSingleKernel: cannot pre-allocate slot %d — no shape info "
                "(sub-segment [%d-%d])",
                argMapping.slotIndex, compiled.startSlot_, compiled.endSlot_);
      return failKernel("output shape is unavailable");
    }
    std::vector<LongType> shapeVec(argMapping.shape.begin(), argMapping.shape.end());
    // The slot's array is seen by the graph, so it takes the LIVE dtype; a
    // storage-view argument's dtype is only how the kernel reads those bytes.
    kernelspec::SlotOperand outputOperand;
    outputOperand.type = argMapping.dtype;
    outputOperand.liveType = argMapping.liveType;
    const DataType outputLiveType = kernelspec::operandLiveType(outputOperand);
    auto* newArr = new NDArray('c', shapeVec, outputLiveType, LaunchContext::defaultContext());
    outputSlots[argMapping.slotIndex] = newArr;
    if (slotArrayCache) {
      NDArray* oldCached = slotArrayCache[argMapping.slotIndex];
      if (oldCached != nullptr && oldCached != newArr) {
        // Old cached array is being replaced by the pre-allocated one.
        // Update the cache so the release schedule can find and free newArr
        // instead of orphaning it when outputSlots is later nullified.
        DSP_DIAG(MEMORY, "PRE-ALLOC CACHE UPDATE: [%d-%d] slot %d replacing cached %p with new %p",
                 compiled.startSlot_, compiled.endSlot_, argMapping.slotIndex,
                 oldCached, newArr);
      }
      slotArrayCache[argMapping.slotIndex] = newArr;
    }
    DSP_DIAG(MEMORY, "PRE-ALLOC: [%d-%d] slot %d allocated shape=[%s] dtype=%d specialBuf=%p",
             compiled.startSlot_, compiled.endSlot_, argMapping.slotIndex,
             [&]() -> std::string {
               std::string s;
               for (size_t d = 0; d < shapeVec.size(); d++) {
                 if (d > 0) s += ",";
                 s += std::to_string(shapeVec[d]);
               }
               return s;
             }().c_str(),
             static_cast<int>(outputLiveType), DSP_BUF(newArr));
  }

  // Prepare all Triton inputs/outputs through the standard NDArray ownership
  // contract before resolving device pointers.
  std::vector<NDArray*> tritonReadList;
  std::vector<NDArray*> tritonWriteList;
  int prepareReadCount = 0, prepareWriteCount = 0, prepareSkippedCount = 0;
  for (auto& argMapping : compiled.argSlotMapping) {
    if (!argMapping.isTensor()) continue;
    NDArray* arr = planSourceArray(argMapping.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (arr && arr->lengthOf() > 0) {
      if (argMapping.isOutput) {
        tritonWriteList.push_back(arr);
        prepareWriteCount++;
      } else {
        tritonReadList.push_back(arr);
        prepareReadCount++;
      }
    } else {
      prepareSkippedCount++;
    }
  }
  for (int op = compiled.startSlot_; op <= compiled.endSlot_; ++op) {
    dsp::forEachOpWrittenInput(slots[op], externalInputs, numExternalInputs,
                              outputSlots, totalOutputSlots,
        [&](int, int, NDArray* array) {
          // Mutated inputs remain reads: their original contents are needed.
          if (std::find(tritonReadList.begin(), tritonReadList.end(), array) == tritonReadList.end()) {
            tritonReadList.push_back(array);
            ++prepareReadCount;
          }
          if (std::find(tritonWriteList.begin(), tritonWriteList.end(), array) == tritonWriteList.end()) {
            tritonWriteList.push_back(array);
            ++prepareWriteCount;
          }
        });
  }
  if (!tritonReadList.empty() || !tritonWriteList.empty()) {
    NDArray::prepareSpecialUse(tritonWriteList, tritonReadList);
  }
  DSP_DIAG(EXECUTE, "TRITON_PREPARE: [%d-%d] reads=%d writes=%d skipped=%d (of %d args)",
           compiled.startSlot_, compiled.endSlot_,
           prepareReadCount, prepareWriteCount, prepareSkippedCount, numBufferArgs);

  // One shared lease/advance sequence per range member whose state this stage
  // reads, recorded on the launch stream during capture; runtimeStates[m]
  // pairs with compiled.runtime[m]. A member's last state-reading stage
  // advances its generator.
  std::vector<GpuRuntimeStateLaunch> runtimeStates(compiled.runtime.size());
  for (size_t m = 0; m < compiled.runtime.size(); ++m) {
    auto& member = compiled.runtime[m];
    if (member.slot < 0) return failKernel("the runtime state argument names no slot");
    const auto iArgs = slots[member.slot].args.runtimeIArgs();
    const std::string refreshed =
        gpuRefreshRuntimeStateValues(member.binding, iArgs, slots[member.slot].args.runtimeTArgs(), actualStream);
    if (!refreshed.empty()) return failKernel(refreshed);
    const std::string leased =
        runtimeStates[m].acquire(member.binding, slots[member.slot].runtimeRandomGenerator, actualStream);
    if (!leased.empty()) return failKernel(leased);
    argTablePreCopied = false;
  }
  if (compiled.rangeShapeTable.storage != nullptr) {
    std::vector<std::vector<LongType>> memberIArgs;
    memberIArgs.reserve(compiled.rangeShapeTable.memberSlots.size());
    for (int slot : compiled.rangeShapeTable.memberSlots) memberIArgs.push_back(slots[slot].args.runtimeIArgs());
    const std::string refreshed = gpuRefreshRangeShapeTable(compiled.rangeShapeTable, memberIArgs, actualStream);
    if (!refreshed.empty()) return failKernel(refreshed);
    argTablePreCopied = false;
  }

  // Resolve all buffer pointers from the arg slot mapping
  std::vector<void*> bufferPtrs;
  bufferPtrs.reserve(numBufferArgs);

  for (auto& argMapping : compiled.argSlotMapping) {
    if (argMapping.isStatusRecord()) {
      // The launching device's kernel status record (execution/KernelStatusRecord.h): the current
      // device's default LaunchContext owns it (defaultContext follows cudaGetDevice), and its
      // address is fixed for the device's life.
      void* record = kernelStatusDeviceWords(LaunchContext::defaultContext());
      if (record == nullptr) return failKernel("the launching device has no kernel status record");
      bufferPtrs.push_back(record);
      continue;
    }
    if (argMapping.isRuntimeState()) {
      if (argMapping.rangeShapeTable) {
        void* pointer = gpuRangeShapeTableDevice(compiled.rangeShapeTable);
        if (pointer == nullptr) return failKernel("range SHAPE_TABLE argument has no prepared device storage");
        bufferPtrs.push_back(pointer);
        continue;
      }
      if (argMapping.randomSlotIndex < 0) return failKernel("the runtime state argument names no slot");
      if (argMapping.runtimeStateIndex < 0) return failKernel("runtime-state argument has no central ordinal");
      size_t member = 0;
      while (member < compiled.runtime.size() && compiled.runtime[member].slot != argMapping.randomSlotIndex) ++member;
      if (member == compiled.runtime.size()) return failKernel("runtime-state argument's member has no binding");
      void* pointer = gpuRuntimeStateDevice(compiled.runtime[member].binding,
                                             static_cast<size_t>(argMapping.runtimeStateIndex),
                                             runtimeStates[member].device());
      if (pointer == nullptr) return failKernel("runtime-state argument has no prepared device storage");
      bufferPtrs.push_back(pointer);
      continue;
    }
    if (argMapping.isScratch()) {
      if (argMapping.scratchIndex < 0 || argMapping.scratchIndex >= static_cast<int>(owner.stageScratch.size()) ||
          owner.stageScratch[static_cast<size_t>(argMapping.scratchIndex)].device == nullptr)
        return failKernel("stage scratch " + std::to_string(argMapping.scratchIndex) + " is not allocated");
      bufferPtrs.push_back(owner.stageScratch[static_cast<size_t>(argMapping.scratchIndex)].device);
      continue;
    }
    NDArray* arr = planSourceArray(argMapping.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (argMapping.slotIndex >= 0) {
      // Fallback: gap slots (CONST_GEN, SHAPE_MANIP, etc.) may have been skipped
      // by the frozen constant optimization during gap execution, leaving
      // outputSlots_[si] null. When the pre-exec restoration is also skipped
      // (frozen replay with valid replayHandle), the slot stays null. Restore
      // from outputSlots_ which retains the array from the warmup step.
      if (!arr && slotArrayCache && argMapping.slotIndex < totalOutputSlots) {
        arr = slotArrayCache[argMapping.slotIndex];
        if (arr) {
          // Validate the cached array's DataBuffer is still alive
          auto* db = arr->dataBuffer();
          if (db != nullptr && db->isValid()) {
            outputSlots[argMapping.slotIndex] = arr;
            DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSingleKernel: restored arg slot %d "
                      "from slotArrayCache (sub-segment [%d-%d])",
                      argMapping.slotIndex, compiled.startSlot_, compiled.endSlot_);
          } else {
            arr = nullptr;  // Invalid cache entry — still null
          }
        }
      }
    }

    if (!arr) {
      DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSingleKernel: null array for arg slot %d "
                "(sub-segment [%d-%d])",
                argMapping.slotIndex, compiled.startSlot_, compiled.endSlot_);
      return failKernel("argument array is null");
    }
    // Validate DataBuffer before accessing specialBuffer() — Java close() may have
    // deleted the NDArray or its DataBuffer, leaving outputSlots_ with a dangling pointer.
    // Empty arrays (isEmpty=true, length=0) legitimately have no DataBuffer — they
    // represent optional/unused inputs (e.g., attention mask placeholders). Handle them
    // with a dummy pointer below (same as the zero-length specialBuffer() path).
    auto* db = arr->dataBuffer();
    if ((db == nullptr || !db->isValid()) && !arr->isEmpty() && arr->lengthOf() > 0) {
      DSP_DIAG(MEMORY, "TritonGraphBackend::executeSingleKernel: INVALID DataBuffer for arg slot %d "
                "(sub-segment [%d-%d], isOutput=%d, arr=%p, db=%p, dbValid=%d, "
                "rank=%d, length=%lld, dtype=%d, isEmpty=%d)",
                argMapping.slotIndex, compiled.startSlot_, compiled.endSlot_,
                argMapping.isOutput ? 1 : 0, (void*)arr, (void*)db,
                db ? (db->isValid() ? 1 : 0) : -1,
                arr->rankOf(), (long long)arr->lengthOf(),
                static_cast<int>(arr->dataType()), arr->isEmpty() ? 1 : 0);
      // Log which slots in this sub-kernel consume this external input
      if (argMapping.slotIndex < 0) {
        for (int si = compiled.startSlot_; si <= compiled.endSlot_; si++) {
          for (int inp = 0; inp < slots[si].wiring.numInputs; inp++) {
            if (slots[si].wiring.inputSourceIndices[inp] == argMapping.slotIndex) {
              DSP_DIAG(EXECUTE, "  -> consumed by slot %d op='%s' (input #%d)",
                        si, slots[si].ident.opName.c_str(), inp);
            }
          }
        }
      }
      return failKernel("argument DataBuffer is invalid");
    }
    void* sbuf = arr->specialBuffer();
    if (!sbuf) {
      // Empty arrays (e.g., unused optional attention mask inputs) legitimately have
      // no device buffer. ND4J's empty scalar descriptor reports rank=0/length=1, so
      // length alone is not an emptiness test. Match the DataBuffer validation above:
      // any isEmpty() array receives the preallocated dummy pointer. The attention
      // emitter ignores these optional arguments; the pointer only satisfies the
      // kernel ABI and must be stable across CUDA graph capture/replay.
      if (arr->isEmpty() || arr->lengthOf() == 0) {
        sbuf = getDummyDevicePtrForDevice(currentDevice, streamIsCapturing);
        if (!sbuf) {
          DSP_DIAG(MEMORY, "TritonGraphBackend::executeSingleKernel: null specialBuffer for empty arg slot %d "
                    "(sub-segment [%d-%d], dtype=%d, device=%d, capturing=%d) and dummy pointer unavailable",
                    argMapping.slotIndex, compiled.startSlot_, compiled.endSlot_,
                    static_cast<int>(arr->dataType())
                    , currentDevice, streamIsCapturing ? 1 : 0
                    );
          return failKernel("empty argument dummy pointer is unavailable");
        }
      } else {
        DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSingleKernel: null specialBuffer for arg slot %d "
                  "(sub-segment [%d-%d], length=%lld, dtype=%d)",
                  argMapping.slotIndex, compiled.startSlot_, compiled.endSlot_,
                  (long long)arr->lengthOf(), static_cast<int>(arr->dataType()));
        return failKernel("argument special buffer is null");
      }
    }
    bufferPtrs.push_back(sbuf);
  }

  // ── Comprehensive kernel execution diagnostics ──
  // Logs EVERY kernel's full state: args, shapes, pointers, dtypes, op names,
  // grid/block config, iArgs/tArgs. Zero cost when DSP_DIAG is disabled.
  if (DSP_DIAG_ENABLED(EXECUTE)) {
    // Kernel identity and launch config
    {
      // Collect op names covered by this kernel
      std::string opList;
      for (int si = compiled.startSlot_; si <= compiled.endSlot_ && si >= 0; si++) {
        if (!opList.empty()) opList += ",";
        opList += slots[si].ident.opName;
        if (opList.size() > 200) { opList += "..."; break; }
      }
      DSP_DIAG(EXECUTE, "KERNEL_EXEC: slots[%d-%d] grid=(%u,%u,%u) block=(%u,%u,%u) "
                "shmem=%u warps=%d numArgs=%d indirect=%d ops=[%s]",
                compiled.startSlot_, compiled.endSlot_,
                compiled.gridX, compiled.gridY, compiled.gridZ,
                compiled.blockX, compiled.blockY, compiled.blockZ,
                compiled.sharedMemBytes, compiled.numWarps, numBufferArgs,
                compiled.useIndirectArgs ? 1 : 0,
                opList.c_str());
    }

    // Every arg: slot, isOutput, pointer, length, rank, shape, dtype, op name
    for (int i = 0; i < numBufferArgs; i++) {
      auto& am = compiled.argSlotMapping[i];
      if (!am.isTensor()) continue;
      NDArray* dbgArr = planSourceArray(am.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);

      // Format shape string
      char shapeBuf[128] = {0};
      int soff = 0;
      if (dbgArr) {
        for (int d = 0; d < dbgArr->rankOf() && soff < 120; d++) {
          soff += snprintf(shapeBuf + soff, sizeof(shapeBuf) - soff,
                           "%s%lld", d > 0 ? "," : "", (long long)dbgArr->sizeAt(d));
        }
      }

      DSP_DIAG(EXECUTE, "  ARG[%d] slot=%d %s ptr=%p len=%lld rank=%d shape=[%s] "
                "dtype=%d empty=%d compiledShape=[%s]",
                i, am.slotIndex, am.isOutput ? "OUT" : "IN ",
                bufferPtrs[i],
                dbgArr ? (long long)dbgArr->lengthOf() : -1LL,
                dbgArr ? dbgArr->rankOf() : -1,
                shapeBuf,
                dbgArr ? static_cast<int>(dbgArr->dataType()) : -1,
                dbgArr ? (dbgArr->isEmpty() ? 1 : 0) : -1,
                [&]() -> std::string {
                  std::string s;
                  for (size_t d = 0; d < am.shape.size(); d++) {
                    if (d) s += ",";
                    s += std::to_string(am.shape[d]);
                  }
                  return s.empty() ? "none" : s;
                }().c_str());
    }

    // Per-slot detail: iArgs, tArgs, bArgs for each slot in the kernel range
    for (int si = compiled.startSlot_; si <= compiled.endSlot_ && si >= 0; si++) {
      auto& slot = slots[si];
      // Only log slots that have interesting args
      if (slot.args.numIArgs > 0 || slot.args.numTArgs > 0 || slot.args.numBArgs > 0) {
        char iArgBuf[256] = {0};
        int ioff = 0;
        for (int a = 0; a < slot.args.numIArgs && a < 16 && ioff < 240; a++) {
          ioff += snprintf(iArgBuf + ioff, sizeof(iArgBuf) - ioff,
                           "%s%lld", a > 0 ? "," : "", (long long)slot.args.iArgs[a]);
        }
        char tArgBuf[256] = {0};
        int toff = 0;
        for (int a = 0; a < slot.args.numTArgs && a < 8 && toff < 240; a++) {
          toff += snprintf(tArgBuf + toff, sizeof(tArgBuf) - toff,
                           "%s%.4g", a > 0 ? "," : "", slot.args.tArgs[a]);
        }
        DSP_DIAG(EXECUTE, "  SLOT[%d] op='%s' inputs=%d outputs=%d "
                  "iArgs=[%s](%d) tArgs=[%s](%d) bArgs=%d identity=%d view=%d fused=%d",
                  si, slot.ident.opName.c_str(), slot.wiring.numInputs, slot.wiring.numOutputs,
                  iArgBuf, slot.args.numIArgs, tArgBuf, slot.args.numTArgs,
                  slot.args.numBArgs, slot.isIdentityOp() ? 1 : 0,
                  slot.isViewCapableOp() ? 1 : 0, slot.isInPlaceFused() ? 1 : 0);
      }

      // Log input wiring for every slot
      if (slot.wiring.numInputs > 0) {
        char wireBuf[512] = {0};
        int woff = 0;
        for (int inp = 0; inp < slot.wiring.numInputs && woff < 480; inp++) {
          int srcIdx = slot.wiring.inputSourceIndices[inp];
          NDArray* srcArr = planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
          woff += snprintf(wireBuf + woff, sizeof(wireBuf) - woff,
                           "%sin[%d]=%d(len=%lld)", inp > 0 ? " " : "",
                           inp, srcIdx,
                           srcArr ? (long long)srcArr->lengthOf() : -1LL);
        }
        DSP_DIAG(EXECUTE, "  SLOT[%d] wiring: %s", si, wireBuf);
      }
    }
  }

  // ── INT64 input buffer metadata diagnostic ──
  if (DSP_DIAG_ENABLED(VERIFY) && !streamIsCapturing) {
    for (int i = 0; i < numBufferArgs; i++) {
      auto& am = compiled.argSlotMapping[i];
      if (!am.isTensor()) continue;
      if (am.isOutput) continue;
      NDArray* dbgArr = planSourceArray(am.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      if (!dbgArr || dbgArr->lengthOf() == 0) continue;
      // Only dump INT64 inputs with len <= 64 (attention mask sized)
      if (dbgArr->dataType() != INT64 || dbgArr->lengthOf() > 64) continue;

      LongType len = dbgArr->lengthOf();
      DSP_DIAG(VERIFY, "INT64_INPUT_META: subK[%d-%d] ARG[%d] slot=%d len=%lld ptr=%p bytes=%zu",
               compiled.startSlot_, compiled.endSlot_, i, am.slotIndex,
               (long long)len, bufferPtrs[i], static_cast<size_t>(len) * sizeof(int64_t));
    }
  }

  auto aliasStatus = prepareAliasBindings(owner, compiled, bufferPtrs, externalInputs,
      numExternalInputs, outputSlots, totalOutputSlots, actualStream, streamIsCapturing);
  if (aliasStatus != Status::OK) return aliasStatus;
  if (streamIsCapturing) {
    compiled.aliasBindingsCaptured = true;
    noteBindingsChanged();
  }
  const auto& aliasedOutputs = compiled.aliasBindings;

  // Log ALL resolved buffer pointers for every sub-kernel. Observation only
  // (DSP_BUF, INC-a446361bea71): specialBuffer() could syncToDevice and poison
  // an active capture, so the address is read raw and the log runs in every phase.
  if (DSP_DIAG_ENABLED(VERIFY)) {
    for (int ai = 0; ai < numBufferArgs; ai++) {
      auto& am = compiled.argSlotMapping[ai];
      if (!am.isTensor()) continue;
      NDArray* a = planSourceArray(am.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      DSP_DIAG(VERIFY, "RESOLVED ARG: [%d-%d] arg[%d] slot=%d %s resolvedPtr=%p arrSpecial=%p "
               "len=%lld bytes=%zu dbPtr=%p dbBytes=%lld pAct=%d sAct=%d",
               compiled.startSlot_, compiled.endSlot_, ai, am.slotIndex,
               am.isOutput ? "OUT" : "in",
               bufferPtrs[ai],
               DSP_BUF(a),
               a ? (long long)a->lengthOf() : 0LL,
               a ? (size_t)(a->lengthOf() * a->sizeOfT()) : 0,
               a ? static_cast<void*>(a->dataBuffer()) : nullptr,
               a && a->dataBuffer() ? (long long)a->dataBuffer()->getLenInBytes() : 0LL,
               a && a->dataBuffer() ? (a->dataBuffer()->isPrimaryActual() ? 1 : 0) : -1,
               a && a->dataBuffer() ? (a->dataBuffer()->isSpecialActual() ? 1 : 0) : -1);
    }
  }

  // Compute n_elements from the LARGEST output to ensure all elements are computed.
  // When a fused kernel covers multiple independent chains with different output sizes
  // (e.g., main hidden state [1,960] + RoPE frequencies [1,480]), using the first output's
  // count could under-launch threads, leaving larger outputs partially computed.
  // Per-output masks in the IR handle the reverse case (preventing overflow on smaller outputs).
  LongType nElements = 0;
  for (auto& argMapping : compiled.argSlotMapping) {
    if (argMapping.isOutput) {
      int slotIdx = argMapping.slotIndex;
      if (slotIdx >= 0 && slotIdx < totalOutputSlots && outputSlots[slotIdx]) {
        LongType len = outputSlots[slotIdx]->isEmpty() ? 0 : outputSlots[slotIdx]->lengthOf();
        if (len > nElements) nElements = len;
      }
    }
  }
  // A module built with the i32 prologue addresses at most INT32_MAX elements;
  // a launch domain past that (a dynamic-grid kernel reused at a larger shape)
  // would wrap pid*BLOCK and n_elements, so it fails here instead of narrowing.
  if (!compiled.useWideIndex && nElements > static_cast<LongType>(std::numeric_limits<int32_t>::max())) {
    DSP_DIAG(EXECUTE, "TritonGraphBackend: [%d-%d] launch domain %lld exceeds the i32 index range the "
             "module was compiled for", compiled.startSlot_, compiled.endSlot_, (long long)nElements);
    return failKernel("launch domain exceeds the module's compiled i32 index range");
  }
  int nElem32 = static_cast<int>(nElements);
  // Packed instead of nElem32 when compiled.useWideIndex: the module's domain
  // exceeds INT32_MAX elements and its prologue/n_elements kernel arg were
  // built as i64 (see tritonNeedsWideIndex() in TritonIRBuilder_internal.h
  // and TritonIRBuilder::buildModule). Must match that IR-side decision
  // exactly, or the kernel reads an undersized/misaligned scalar argument.
  int64_t nElem64 = nElements;

  DSP_DIAG(EXECUTE, "N_ELEMENTS: [%d-%d] nElements=%lld (from largest output) numBufferArgs=%d "
           "indirect=%d",
           compiled.startSlot_, compiled.endSlot_, (long long)nElements, numBufferArgs,
           compiled.useIndirectArgs ? 1 : 0);

  // The launch grid is the stage geometry's (kernelspec::stageGeometry, built
  // when the stage was emitted); the launcher never re-derives it.
  unsigned int actualGridX = compiled.gridX;
  unsigned int actualGridY = compiled.gridY;
  unsigned int actualGridZ = compiled.gridZ;
  // A stage's work is its grid: the dispatcher sized it from the stage's rows,
  // so zero programs means zero work (an empty output, or nothing to fold).
  // A stage that writes only stage scratch has no output elements but still
  // runs; an empty reduction input with a nonempty identity output keeps its
  // rows and runs too.
  const bool zeroWork = compiled.gridX == 0 || compiled.gridY == 0 || compiled.gridZ == 0;
  if (actualGridX == 0 && !zeroWork) actualGridX = 1;

  DSP_DIAG(EXECUTE, "LAUNCH CONFIG: [%d-%d] grid=%ux%ux%u block=%ux%ux%u sharedMem=%u "
           "warps=%d kernelFunc=%p globalScratchBytes=%d",
           compiled.startSlot_, compiled.endSlot_,
           actualGridX, actualGridY, actualGridZ,
           compiled.blockX, compiled.blockY, compiled.blockZ,
           compiled.sharedMemBytes, compiled.numWarps, launchFunction,
           compiled.globalScratchBytes);
  // Live-launch arg values — pairs with NODE_AUDIT PARAM dumps for the same
  // sub-kernel to prove baked-vs-live param identity across capture.
  DSP_DIAG(EXECUTE, "LAUNCH ARGS: [%d-%d] nElements=%lld wideIndex=%d useIndirectArgs=%d",
           compiled.startSlot_, compiled.endSlot_, (long long)nElements,
           compiled.useWideIndex ? 1 : 0,
           compiled.useIndirectArgs ? 1 : 0);

  // Build kernel args — either direct (each ptr is a separate arg) or indirect
  // (all ptrs packed into a device-side i64 array, kernel receives 1 pointer)
  std::vector<void*> kernelArgs;
  const bool recordParameterAudit = compiled.parameterAudit.count < 0;
  KernelParameterAudit parameterAudit;
  auto appendArgument = [&](auto* value) {
    if (recordParameterAudit && kernelArgs.size() < 4) {
      using ValueT = typename std::remove_reference<decltype(*value)>::type;
      parameterAudit.widths[kernelArgs.size()] = sizeof(ValueT);
      parameterAudit.pointers[kernelArgs.size()] = std::is_pointer<ValueT>::value;
    }
    kernelArgs.push_back(value);
  };
  void* argTableDevice = nullptr;

  if (compiled.useIndirectArgs) {
    // Pack all buffer pointers as int64 values into a device-side array.
    // The kernel signature is:
    //   @kernel(%argTable: !tt.ptr<i64>, %n_elements: i32 | i64)
    // It loads each buffer pointer from argTable[i] and casts via tt.int_to_ptr.

    // Reuse a persistent device arg table per compiled kernel.
    size_t tableBytes = numBufferArgs * sizeof(int64_t);
    bool deviceChanged = (compiled.cachedArgTableDeviceId != currentDevice);
    bool needsAlloc = deviceChanged || compiled.cachedArgTableDevice == nullptr ||
                      compiled.cachedArgTableBytes < tableBytes;
    if (needsAlloc) {
      if (streamIsCapturing) {
        DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSingleKernel: indirect arg table was not pre-allocated "
                  "for captured launch [%d-%d] (deviceChanged=%d, cachedPtr=%p, cachedBytes=%zu, "
                  "tableBytes=%zu, cachedDeviceId=%d, currentDevice=%d)",
                  compiled.startSlot_, compiled.endSlot_,
                  deviceChanged ? 1 : 0, compiled.cachedArgTableDevice,
                  compiled.cachedArgTableBytes, tableBytes,
                  compiled.cachedArgTableDeviceId, currentDevice);
        return failKernel("indirect argument table was not preallocated before capture");
      }
      if (compiled.cachedArgTableDevice != nullptr) {
        recordModuleFree(compiled.cachedArgTableDeviceId >= 0 ? compiled.cachedArgTableDeviceId : currentDevice,
                         compiled.cachedArgTableBytes);
        auto freeErr = freeDeviceBufferAsync(compiled.cachedArgTableDevice, cudaExecStream);
        if (freeErr != cudaSuccess) {
          DSP_DIAG(MEMORY, "TritonGraphBackend: failed to free stale arg table for [%d-%d]: %s",
                    compiled.startSlot_, compiled.endSlot_, cudaGetErrorString(freeErr));
          return failKernel("stale indirect argument table could not be freed");
        }
        compiled.cachedArgTableDevice = nullptr;
        compiled.cachedArgTableBytes = 0;
        compiled.cachedArgTableDeviceId = -1;
      }
      auto allocErr = allocateDeviceBufferAsync(&compiled.cachedArgTableDevice, tableBytes, cudaExecStream);
      if (allocErr != cudaSuccess) {
        DSP_DIAG(MEMORY, "TritonGraphBackend: failed to allocate arg table (%d bytes): %s",
                  (int)tableBytes, cudaGetErrorString(allocErr));
        return failKernel("indirect argument table allocation failed");
      }
      compiled.cachedArgTableBytes = tableBytes;
      compiled.cachedArgTableDeviceId = currentDevice;
      recordModuleAlloc(currentDevice, tableBytes);
    }

    // Use persistent PINNED host buffer for the arg table source.
    // CUDA graph capture records the cudaMemcpyAsync source address — if we use
    // a stack-local vector, the graph replay reads from dead stack memory → SIGSEGV.
    // Pinned memory survives across graph replays.
    if (compiled.cachedArgTableHostPinned == nullptr ||
        compiled.cachedArgTableHostPinnedBytes < tableBytes) {
      if (streamIsCapturing) return failKernel("pinned argument table was not prepared before capture");
      awaitSegmentSubmissionIfPending(owner, false);
      if (compiled.argumentSubmissionPending) {
        noteActivePlanHostWait();
        auto err = cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(compiled.argumentConsumedEvent));
        if (err != cudaSuccess) return failKernel("pinned argument table retirement failed");
        compiled.argumentSubmissionPending = false;
      }
      auto& memPool = sd::memory::CudaMemoryPool::getInstance();
      if (compiled.cachedArgTableHostPinned != nullptr) {
        // Capture-owned blocks belong to a live captured graph — the replay
        // handle frees them at its death. Never pool-free here; just detach.
        if (!compiled.cachedArgTableCaptureOwned) {
          memPool.freePinnedHost(compiled.cachedArgTableHostPinned);
        }
        compiled.cachedArgTableHostPinned = nullptr;
        compiled.cachedArgTableHostPinnedBytes = 0;
        compiled.cachedArgTableCaptureOwned = false;
      }
      compiled.cachedArgTableHostPinned = static_cast<char*>(memPool.allocatePinnedHost(tableBytes));
      if (compiled.cachedArgTableHostPinned == nullptr) {
        DSP_DIAG(MEMORY, "TritonGraphBackend: failed to allocate pinned arg table host (%d bytes) via pool",
                  (int)tableBytes);
        return failKernel("pinned argument table allocation failed");
      }
      compiled.cachedArgTableHostPinnedBytes = tableBytes;
      compiled.argumentVersion = 0;
    }

    // Write buffer pointers into the persistent pinned host buffer
    auto* argTableHostPinned = static_cast<int64_t*>(compiled.cachedArgTableHostPinned);
    if (argTablePreCopied) {
      for (int i = 0; i < numBufferArgs; ++i)
        if (argTableHostPinned[i] != reinterpret_cast<int64_t>(bufferPtrs[i]))
          return failKernel("prepared consolidated binding changed before launch");
    } else {
      publishArgumentPointers(owner, compiled, bufferPtrs, streamIsCapturing);
    }

    argTableDevice = compiled.cachedArgTableDevice;

    if (!argTablePreCopied) {
      // Per-kernel H2D copy (standard path, or when consolidated copy is not in use).
      // Each per-kernel copy creates a separate CUDA graph node during capture.
      // Validate arg table pointer before copy
      if (argTableDevice == nullptr) {
        DSP_DIAG(EXECUTE, "TritonGraphBackend: arg table device pointer is NULL for [%d-%d] "
                  "(tableBytes=%d, cachedDeviceId=%d, currentDevice=%d)",
                  compiled.startSlot_, compiled.endSlot_,
                  (int)tableBytes, compiled.cachedArgTableDeviceId, currentDevice);
        return failKernel("indirect argument table device pointer is null");
      }

      // Check pointer alignment (CUDA requires at least 4-byte alignment for memcpy)
      if (reinterpret_cast<uintptr_t>(argTableDevice) % 4 != 0) {
        DSP_DIAG(EXECUTE, "TritonGraphBackend: arg table device pointer %p is misaligned for [%d-%d] "
                  "(alignment=%zu, cachedDeviceId=%d)",
                  argTableDevice, compiled.startSlot_, compiled.endSlot_,
                  reinterpret_cast<uintptr_t>(argTableDevice) % 256,
                  compiled.cachedArgTableDeviceId);
        return failKernel("indirect argument table device pointer is misaligned");
      }

      // Copy host → device (async on the execution stream)
      // Uses the persistent pinned host buffer — safe for CUDA graph capture/replay.
      auto memcpyErr = cudaMemcpyAsync(argTableDevice, argTableHostPinned, tableBytes,
                                       cudaMemcpyHostToDevice, cudaExecStream);
      // Under capture this memcpy becomes a GRAPH NODE that BAKES
      // argTableHostPinned as its host source. From that moment the block's
      // lifetime must match the graph's: move destruction ownership to the
      // capture machinery (tl_capturedHostPtrs -> replay handle) and drop pool
      // bookkeeping. The block stays cached here as the per-step arg mailbox.
      // Without this, compiled-kernel teardown pool-frees the block under the
      // live graph and the next cudaGraphLaunch dies host-side (pointer-matched
      // on DspBufferAliasAccuracyTest sharedBufferViewFanout/AUTO).
      if (memcpyErr == cudaSuccess) {
        cudaStream_t execStreamCopy = cudaExecStream;
        if (DebugHelper::streamIsBeingCaptured(&execStreamCopy)) {
          if (!compiled.cachedArgTableCaptureOwned) {
            // Non-consolidated tables are independently pool-tracked bases.
            // Consolidated tables are transferred once by executeSegment and
            // mark every interior view capture-owned before reaching here.
            auto& memPool = sd::memory::CudaMemoryPool::getInstance();
            if (!memPool.relinquishPinnedHost(compiled.cachedArgTableHostPinned)) {
              return failKernel("argument table ownership transfer failed");
            }
            tl_capturedHostPtrs.push_back(compiled.cachedArgTableHostPinned);
            compiled.cachedArgTableCaptureOwned = true;
            DSP_DIAG(EXECUTE, "TritonGraphBackend: arg table pinned %p baked into capture "
                     "for [%d-%d] — ownership -> captured graph",
                     compiled.cachedArgTableHostPinned, compiled.startSlot_, compiled.endSlot_);
          }
          // Module ownership is independent from arg-table ownership and is
          // taken for every arg mode just before the launch below.
        }
      }
      if (memcpyErr != cudaSuccess) {
        DSP_DIAG(EXECUTE, "TritonGraphBackend: failed to copy arg table (%d bytes) for [%d-%d]: %s "
                  "(devicePtr=%p, hostPtr=%p, cachedDeviceId=%d, currentDevice=%d, stream=%p)",
                  (int)tableBytes, compiled.startSlot_, compiled.endSlot_,
                  cudaGetErrorString(memcpyErr),
                  argTableDevice, argTableHostPinned,
                  compiled.cachedArgTableDeviceId, currentDevice, (void*)cudaExecStream);
        // executeSingleKernel is reachable while actualStream is mid-capture (the
        // streamIsCapturing checks above exist precisely because capture can be in
        // flight here); record rather than throw so an in-flight capture is never aborted.
        DebugHelper::clearExpectedCudaErrorNoexcept(memcpyErr,
            "TritonGraphBackend_kernel.cu: executeSingleKernel arg table H2D copy failed");
        return failKernel("indirect argument table H2D copy failed");
      }
      recordKernelArgumentSubmission(compiled, actualStream);
    }
    // When argTablePreCopied=true, the consolidated copy in executeSegment already
    // transferred the entire consolidated buffer to device. Per-kernel copy is skipped,
    // reducing ~N graph nodes to 1.

    // Kernel args: [argTablePtr, n_elements]
    appendArgument(&argTableDevice);
    if (compiled.useWideIndex) {
      appendArgument(&nElem64);
    } else {
      appendArgument(&nElem32);
    }
  } else {
    // Direct mode: each buffer pointer is a separate kernel arg + n_elements
    // cuLaunchKernel expects void** where each entry points to the actual param value.
    // bufferPtrs[i] IS the void* value; &bufferPtrs[i] is the pointer-to-pointer.
    for (int i = 0; i < numBufferArgs; i++) {
      // Same compiled-alignment contract as publishArgumentPointers.
      const int alignment = i < static_cast<int>(compiled.argSlotMapping.size())
          ? compiled.argSlotMapping[i].requiredAlignment : 1;
      if (alignment > 1 &&
          reinterpret_cast<uintptr_t>(bufferPtrs[i]) % static_cast<uintptr_t>(alignment) != 0) {
        return failKernel("argument binding violates the kernel's compiled alignment");
      }
      appendArgument(&bufferPtrs[i]);
    }
    if (compiled.useWideIndex) {
      appendArgument(&nElem64);
    } else {
      appendArgument(&nElem32);
    }
  }

  // ── Triton 3.6.0 implicit kernel arguments ──
  // The TritonGPUToLLVM FuncOp conversion adds 2 extra pointer arguments to every
  // kernel function (see FuncOpToLLVM.cpp, NOTE: [Additional Function Arguments]):
  //   1. global_scratch_ptr — pointer to per-program scratch memory
  //   2. profile_ptr — pointer to profiling data (unused, pass nullptr)
  // These MUST be appended to kernelArgs in the same order as the lowering adds them.
  void* globalScratchPtr = nullptr;
  void* profilePtr = nullptr;

  if (compiled.globalScratchBytes > 0) {
    // Allocate or reuse persistent global scratch buffer
    // Triton partitions scratch by program ID, so total size = scratchBytes * numPrograms
    unsigned int numPrograms = actualGridX * actualGridY * actualGridZ;
    size_t totalScratchBytes = static_cast<size_t>(compiled.globalScratchBytes) * numPrograms;
    bool deviceChanged = (compiled.cachedGlobalScratchDeviceId != currentDevice);
    bool needsAlloc = deviceChanged || compiled.cachedGlobalScratchDevice == nullptr ||
                      compiled.cachedGlobalScratchBytes < totalScratchBytes;
    if (needsAlloc) {
      if (streamIsCapturing) {
        // During CUDA graph capture, raw cudaMallocAsync/cudaFreeAsync create MemAlloc/MemFree
        // graph nodes with addresses that become stale on replay → SIGSEGV on cudaGraphLaunch.
        // Global scratch must be pre-allocated before capture (in compileSegment prealloc loop).
        DSP_DIAG(FALLBACK, "TritonGraphBackend::executeSingleKernel: global scratch needs realloc during capture "
                  "[%d-%d] (deviceChanged=%d, ptr=%p, cached=%zu, needed=%zu) — falling back",
                  compiled.startSlot_, compiled.endSlot_,
                  deviceChanged ? 1 : 0, compiled.cachedGlobalScratchDevice,
                  compiled.cachedGlobalScratchBytes, totalScratchBytes);
        return failKernel("global scratch was not preallocated before capture");
      }
      if (compiled.cachedGlobalScratchDevice != nullptr) {
        recordModuleFree(compiled.cachedGlobalScratchDeviceId >= 0 ? compiled.cachedGlobalScratchDeviceId : currentDevice,
                         compiled.cachedGlobalScratchBytes);
        freeDeviceBufferAsync(compiled.cachedGlobalScratchDevice, cudaExecStream);
        compiled.cachedGlobalScratchDevice = nullptr;
        compiled.cachedGlobalScratchBytes = 0;
        compiled.cachedGlobalScratchDeviceId = -1;
      }
      auto allocErr = allocateDeviceBufferAsync(&compiled.cachedGlobalScratchDevice,
                                                 totalScratchBytes, cudaExecStream);
      if (allocErr != cudaSuccess) {
        DSP_DIAG(MEMORY, "TritonGraphBackend: failed to allocate global scratch (%zu bytes) for [%d-%d]: %s",
                  totalScratchBytes, compiled.startSlot_, compiled.endSlot_,
                  cudaGetErrorString(allocErr));
        return failKernel("global scratch allocation failed");
      }
      compiled.cachedGlobalScratchBytes = totalScratchBytes;
      compiled.cachedGlobalScratchDeviceId = currentDevice;
      recordModuleAlloc(currentDevice, totalScratchBytes);
    }
    globalScratchPtr = compiled.cachedGlobalScratchDevice;
  }

  appendArgument(&globalScratchPtr);
  appendArgument(&profilePtr);
  if (recordParameterAudit) {
    parameterAudit.count = static_cast<int>(kernelArgs.size());
    // Publish once, atomically with respect to diagnostic cache readers.
    // The segment-local launcher already serializes its mutable bindings.
    std::lock_guard<std::mutex> lock(cacheMtx_);
    compiled.parameterAudit = parameterAudit;
  }

  // Re-apply shared memory opt-in at launch time as a safety net.
  // The attribute was set during compilation, but if the CUfunction was compiled
  // on a different thread (parallel compilation pool), the attribute may not have
  // persisted to the execution context. Re-applying is cheap and prevents
  // cuLaunchKernel from failing with CUDA_ERROR_INVALID_VALUE for >48KB shared mem.
  if (compiled.sharedMemBytes > 49152u) {
    if (!configureCudaKernelSharedMemory(launchFunction, compiled.sharedMemBytes)) {
      DSP_DIAG(COMPILE, "TritonGraphBackend::executeSingleKernel: shared memory re-configuration failed "
                "for [%d-%d] (requested=%u bytes, device=%d)",
                compiled.startSlot_, compiled.endSlot_, compiled.sharedMemBytes, currentDevice);
      return failKernel("shared-memory configuration failed");
    }
  }

  // Clear any error that might have been set by the shared memory configuration.
  // Same capture-reachable launch path as above; record, don't throw.
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "TritonGraphBackend_kernel.cu: executeSingleKernel post-shared-mem-config hygiene clear");

  // Seed cache-owned scratch on the execution stream. This preserves old
  // destination values and unaddressed holes of strided output views. Both
  // seed and copyback are captured; no allocation is freed during replay.
  for (const auto& alias : aliasedOutputs) {
    auto seeded = cudaMemcpyAsync(static_cast<char*>(alias.tempPtr) + alias.byteOrigin,
        static_cast<char*>(alias.origPtr) + alias.byteOrigin, alias.bytes,
        cudaMemcpyDeviceToDevice, cudaExecStream);
    if (seeded != cudaSuccess) {
      recordKernelArgumentSubmission(compiled, actualStream);
      return failKernel("alias scratch seed failed");
    }
  }
  // Launch
  bool ok;
  if (zeroWork) {
    // Zero elements, zero work -- GPU lanes must not launch a kernel
    // for an empty operand/segment. Bookkeeping below (RNG state advance, alias
    // copyback, actuality marking) still runs unconditionally so side effects
    // match a real launch of a no-op kernel exactly (ADR-0126 RNG parity).
    ok = true;
  } else {
    ok = TritonTargetDispatch::launchKernel(
        launchFunction,
        actualGridX, actualGridY, actualGridZ,
        compiled.blockX,
        compiled.blockY, compiled.blockZ,
        compiled.sharedMemBytes,
        actualStream,
        kernelArgs.data(),
        static_cast<int>(kernelArgs.size()),
        /*argSizes=*/nullptr);
  }

  recordKernelArgumentSubmission(compiled, actualStream);
  if (!ok) {
    // Log detailed diagnostic info for launch failures
    int maxSharedOptIn = 0, maxSharedDefault = 0;
    cudaDeviceGetAttribute(&maxSharedOptIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, currentDevice);
    cudaDeviceGetAttribute(&maxSharedDefault, cudaDevAttrMaxSharedMemoryPerBlock, currentDevice);
    DSP_DIAG(EXECUTE, "TritonGraphBackend::executeSingleKernel: kernel launch failed for [%d-%d] "
              "(dynamicGrid=%d, grid=%ux%ux%u, block=%ux%ux%u, sharedMem=%u, "
              "deviceSharedDefault=%d, deviceSharedOptIn=%d, kernelFunc=%p)",
              compiled.startSlot_, compiled.endSlot_,
              compiled.useDynamicGrid ? 1 : 0,
              actualGridX, actualGridY, actualGridZ,
              compiled.blockX, compiled.blockY, compiled.blockZ,
              compiled.sharedMemBytes,
              maxSharedDefault, maxSharedOptIn, launchFunction);
    // Clear the error from the failed launch. No specific cudaError_t is retained by
    // TritonTargetDispatch::launchKernel's bool contract, and this launch call is itself
    // capture-reachable; record rather than throw.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "TritonGraphBackend_kernel.cu: executeSingleKernel kernel launch failed");
    // Persistent scratch belongs to the compiled segment, not this launch.
    return failKernel("kernel launch failed");
  }

  for (auto& runtimeState : runtimeStates) {
    const std::string completed = runtimeState.complete();
    if (!completed.empty()) return failKernel(completed);
  }
  {
    const std::string tableUsed = gpuRangeShapeTableUsed(compiled.rangeShapeTable, actualStream);
    if (!tableUsed.empty()) return failKernel(tableUsed);
  }

  DSP_DIAG(EXECUTE, "LAUNCH OK: [%d-%d] kernel launched successfully, marking actuality",
           compiled.startSlot_, compiled.endSlot_);

  // ── Copy back aliased output results from temp buffers ──
  // The kernel wrote to temporary buffers to avoid data races with aliased inputs.
  // Now copy the results to the original (aliased) output buffer locations.
  if (!aliasedOutputs.empty()) {
    for (auto& ao : aliasedOutputs) {
      auto copyErr = cudaMemcpyAsync(static_cast<char*>(ao.origPtr) + ao.byteOrigin,
          static_cast<char*>(ao.tempPtr) + ao.byteOrigin, ao.bytes, cudaMemcpyDeviceToDevice, cudaExecStream);
      if (copyErr != cudaSuccess) {
        DSP_DIAG(MEMORY, "BUFFER ALIAS COPYBACK FAILED: slot=%d temp=%p → orig=%p bytes=%zu: %s",
                 ao.slotIdx, ao.tempPtr, ao.origPtr, ao.bytes, cudaGetErrorString(copyErr));
        recordKernelArgumentSubmission(compiled, actualStream);
        return failKernel("alias copyback failed");
      } else {
        DSP_DIAG(VERIFY, "BUFFER ALIAS COPYBACK: [%d-%d] slot=%d temp=%p → orig=%p bytes=%zu",
                 compiled.startSlot_, compiled.endSlot_, ao.slotIdx, ao.tempPtr, ao.origPtr, ao.bytes);
      }
    }
  }

  recordKernelArgumentSubmission(compiled, actualStream);
  if (!tritonReadList.empty() || !tritonWriteList.empty()) {
    NDArray::registerSpecialUse(tritonWriteList, tritonReadList);
  }
  DSP_DIAG(EXECUTE, "TRITON_REGISTER: [%d-%d] argMap: %d writes, %d reads",
           compiled.startSlot_, compiled.endSlot_,
           prepareWriteCount, prepareReadCount);

  return Status::OK;
}

// Publication is completed before H2D; captured copybacks retain their bindings.
template <typename Resolve>
bool TritonGraphBackend::aliasBindingsMatchWith(const CompiledKernel& kernel, int device,
                                                Resolve&& resolve) const {
  if (!kernel.aliasBindingsCaptured) return true;
  if (device != kernel.aliasDeviceId) return false;
  for (const auto& alias : kernel.aliasBindings) {
    if (!alias.origPtr || !alias.tempPtr || !alias.bytes || alias.argIdx < 0 ||
        static_cast<size_t>(alias.argIdx) >= kernel.bindingPointers.size() ||
        static_cast<size_t>(alias.argIdx) >= kernel.bindingBytes.size() ||
        kernel.bindingPointers[alias.argIdx] != alias.origPtr ||
        kernel.bindingBytes[alias.argIdx] != alias.bytes) return false;
    if (kernel.useIndirectArgs &&
        (!kernel.cachedArgTableHostPinned ||
         kernel.cachedArgTableHostPinnedBytes < (static_cast<size_t>(alias.argIdx) + 1) * sizeof(int64_t) ||
         static_cast<const int64_t*>(kernel.cachedArgTableHostPinned)[alias.argIdx] !=
             reinterpret_cast<int64_t>(alias.tempPtr))) return false;
  }
  const size_t numArgs = kernel.argSlotMapping.size();
  if (kernel.bindingBytes.size() != numArgs) return false;
  thread_local std::vector<void*> ptrs;
  thread_local std::vector<size_t> bytes;
  ptrs.resize(numArgs);
  bytes.resize(numArgs);
  for (size_t i = 0; i < numArgs; ++i) {
    if (!kernel.argSlotMapping[i].isTensor()) {
      ptrs[i] = nullptr;
      bytes[i] = 0;
      continue;
    }
    resolve(kernel.argSlotMapping[i].slotIndex, ptrs[i], bytes[i]);
    if (bytes[i] != kernel.bindingBytes[i]) return false;
  }
  bool changed = false;
  for (size_t i = 0; i < numArgs && !changed; ++i)
    changed = bytes[i] && (i >= kernel.bindingPointers.size() || ptrs[i] != kernel.bindingPointers[i]);
  if (!changed) return true;
  // Direct launch arguments and captured copyback destinations are immutable.
  // Other indirect bindings may change: refresh publishes their new pointers
  // using consumption-ordered staging, without changing any captured node.
  if (!kernel.useIndirectArgs) return false;
  for (const auto& alias : kernel.aliasBindings) {
    if (static_cast<size_t>(alias.argIdx) >= numArgs ||
        ptrs[alias.argIdx] != alias.origPtr || bytes[alias.argIdx] != alias.bytes) return false;
  }
  for (size_t o = 0; o < numArgs; ++o) {
    if (!kernel.argSlotMapping[o].isOutput || !bytes[o]) continue;
    bool hasScratch = false;
    for (const auto& alias : kernel.aliasBindings)
      if (static_cast<size_t>(alias.argIdx) == o) { hasScratch = true; break; }
    if (hasScratch) continue;  // This output remains protected by its captured scratch/copyback.
    for (size_t i = 0; i < numArgs; ++i) {
      if (kernel.argSlotMapping[i].isOutput || !bytes[i]) continue;
      if (readsBackOwnOutput(kernel.argSlotMapping, i, o)) continue;
      uintptr_t out = reinterpret_cast<uintptr_t>(static_cast<char*>(ptrs[o]) + tritonAliasOrigin(kernel.argSlotMapping[o]));
      uintptr_t in = reinterpret_cast<uintptr_t>(static_cast<char*>(ptrs[i]) + tritonAliasOrigin(kernel.argSlotMapping[i]));
      if (out < in + bytes[i] && in < out + bytes[o]) return false;
    }
  }
  return true;
}

bool TritonGraphBackend::aliasBindingsMatch(const CompiledKernel& kernel,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots) const {
  if (!kernel.aliasBindingsCaptured) return true;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) return false;
  return aliasBindingsMatchWith(kernel, device, [&](int slotIndex, void*& pointer, size_t& bytes) {
    auto* arr = resolveRangeArray(slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    pointer = arr && !arr->isEmpty() ? arr->specialBuffer() : nullptr;
    bytes = tritonAliasSpan(arr).bytes;
  });
}

Status TritonGraphBackend::ensureAliasArena(CompiledSegment& owner, size_t bytes,
    void* stream, bool capturing) {
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) THROW_EXCEPTION("Triton alias device query failed");
  if (bytes == 0 ||
      (owner.aliasArena && owner.aliasArenaDeviceId == device && owner.aliasArenaBytes >= bytes))
    return Status::OK;
  if (capturing) THROW_EXCEPTION("Triton alias scratch was not prepared before capture");
  auto cudaStream = reinterpret_cast<cudaStream_t>(stream);
  const size_t previousBytes = owner.aliasArenaBytes;
  if (owner.aliasArena) {
    // Sealed bindings are baked into captured graphs; work queued on another
    // device is not ordered by this stream. Either way the old block lives
    // until the cache entry is released.
    bool referenced = owner.aliasArenaDeviceId != device;
    for (const auto& kernel : owner.subKernels)
      referenced |= kernel.aliasBindingsCaptured && !kernel.aliasBindings.empty();
    if (referenced) {
      owner.retiredAliasArenas.push_back(owner.aliasArena);
    } else if (freeDeviceBufferAsync(owner.aliasArena, cudaStream) != cudaSuccess) {
      THROW_EXCEPTION("Triton alias scratch retirement failed");
    }
    owner.aliasArena = nullptr;
    owner.aliasArenaBytes = 0;
    owner.aliasArenaDeviceId = -1;
  }
  void* arena = nullptr;
  auto err = allocateDeviceBufferAsync(&arena, bytes, cudaStream);
  if (err != cudaSuccess) {
    // The THROW_EXCEPTION/errorRef handling a few lines below is the function's existing
    // error channel; this clear only drains the pending error first (kind-a).
    DebugHelper::clearExpectedCudaError(err,
        "TritonGraphBackend_kernel.cu: Triton alias scratch arena allocation failed");
    const int firstSlot = owner.subKernels.empty() ? -1 : owner.subKernels.front().startSlot_;
    const int lastSlot = owner.subKernels.empty() ? -1 : owner.subKernels.back().endSlot_;
    const std::string detail = "Triton alias scratch arena allocation failed: device=" +
        std::to_string(device) + " kernels=[" + std::to_string(firstSlot) + "-" +
        std::to_string(lastSlot) + "] bytes=" + std::to_string(bytes) + " previousBytes=" +
        std::to_string(previousBytes) + " cudaError=" + std::to_string(static_cast<int>(err)) +
        " (" + cudaGetErrorString(err) + ")";
    DSP_DIAG(MEMORY, "%s", detail.c_str());
    // Only device capacity is reported as a status the capture owner may defer.
    if (err != cudaErrorMemoryAllocation) THROW_EXCEPTION(detail.c_str());
    auto* errorRef = LaunchContext::defaultContext()->errorReference();
    errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorRef->setErrorMessage(detail);
    return Status::KERNEL_FAILURE;
  }
  owner.aliasArena = arena;
  owner.aliasArenaBytes = bytes;
  owner.aliasArenaDeviceId = device;
  DSP_DIAG(MEMORY, "TRITON_ALIAS_ARENA: device=%d arena=%p bytes=%zu previousBytes=%zu retired=%zu",
           device, arena, bytes, previousBytes, owner.retiredAliasArenas.size());
  return Status::OK;
}

Status TritonGraphBackend::reserveAliasArena(CompiledSegment& owner, NDArray** externalInputs,
    int numExternalInputs, NDArray** outputSlots, int totalOutputSlots, void* stream) {
  size_t need = 0;
  for (const auto& kernel : owner.subKernels) {
    if (kernel.aliasBindingsCaptured) continue;  // Keeps the scratch it was captured with.
    std::vector<void*> ptrs;
    ptrs.reserve(kernel.argSlotMapping.size());
    for (const auto& arg : kernel.argSlotMapping) {
      if (!arg.isTensor()) { ptrs.push_back(nullptr); continue; }
      auto* arr = resolveRangeArray(arg.slotIndex, externalInputs, numExternalInputs,
                                    outputSlots, totalOutputSlots);
      ptrs.push_back(arr && !arr->isEmpty() ? arr->specialBuffer() : nullptr);
    }
    const auto bytes = aliasArgBytes(kernel.argSlotMapping, externalInputs, numExternalInputs,
                                     outputSlots, totalOutputSlots);
    need = std::max(need, aliasScratchBytes(kernel.argSlotMapping, overlappingOutputArgs(kernel.argSlotMapping, ptrs, bytes), bytes));
  }
  return ensureAliasArena(owner, need, stream, false);
}

Status TritonGraphBackend::prepareAliasBindings(CompiledSegment& owner, CompiledKernel& kernel,
    std::vector<void*>& ptrs, NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots, void* stream, bool capturing) {
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) THROW_EXCEPTION("Triton alias device query failed");
  if (!kernel.aliasBindingsCaptured && kernel.aliasDeviceId >= 0 && kernel.aliasDeviceId != device)
    releaseAliasBindings(kernel);
  if (!aliasBindingsMatch(kernel, externalInputs, numExternalInputs, outputSlots, totalOutputSlots)) {
    // Refresh may run after an earlier island: NEVER request a rebuild here.
    THROW_EXCEPTION("Triton alias binding changed after replay preflight");
  }
  if (!kernel.aliasBindingsCaptured) {
    const auto bytes = aliasArgBytes(kernel.argSlotMapping, externalInputs, numExternalInputs,
                                     outputSlots, totalOutputSlots);
    const auto aliased = overlappingOutputArgs(kernel.argSlotMapping, ptrs, bytes);
    // Callers reserve the arena for the whole segment before publishing; this
    // only grows it when the kernel's topology changed after that reservation.
    auto arenaStatus = ensureAliasArena(owner, aliasScratchBytes(kernel.argSlotMapping, aliased, bytes), stream, capturing);
    if (arenaStatus != Status::OK) return arenaStatus;
    std::vector<CompiledKernel::AliasBinding> next;
    size_t offset = 0;
    for (size_t o : aliased) {
      const auto& arg = kernel.argSlotMapping[o];
      const LongType origin = tritonAliasOrigin(arg);
      const size_t alignment = static_cast<size_t>(std::max(1, arg.requiredAlignment));
      char* logical = static_cast<char*>(owner.aliasArena) + offset - origin;
      const size_t adjustment = (alignment - reinterpret_cast<uintptr_t>(logical) % alignment) % alignment;
      next.push_back({static_cast<int>(o), ptrs[o], logical + adjustment, bytes[o], arg.slotIndex, origin});
      offset += alignAliasScratch(bytes[o] + alignment);
    }
    if (capturing) {
      // Capture preparation published these bindings; the captured copybacks
      // and argument rows must use exactly the same scratch.
      bool unchanged = next.size() == kernel.aliasBindings.size();
      for (size_t a = 0; unchanged && a < next.size(); ++a)
        unchanged = next[a].argIdx == kernel.aliasBindings[a].argIdx &&
                    next[a].bytes == kernel.aliasBindings[a].bytes &&
                    next[a].tempPtr == kernel.aliasBindings[a].tempPtr;
      if (!unchanged)
        THROW_EXCEPTION(kernel.aliasBindings.empty()
                            ? "Triton alias scratch was not prepared before capture"
                            : "Triton alias topology changed during capture");
    }
    kernel.aliasBindings = std::move(next);
    kernel.bindingPointers = ptrs;
    kernel.bindingBytes = bytes;
    noteBindingsChanged();
    kernel.aliasDeviceId = device;
    // executeSingleKernel seals the bindings only for kernels actually captured.
  }
  for (const auto& alias : kernel.aliasBindings) {
    ptrs[alias.argIdx] = alias.tempPtr;
    DSP_DIAG(VERIFY, "TRITON_ALIAS_PREPARED: [%d-%d] arg=%d original=%p scratch=%p bytes=%zu captured=%d",
             kernel.startSlot_, kernel.endSlot_, alias.argIdx, alias.origPtr, alias.tempPtr,
             alias.bytes, kernel.aliasBindingsCaptured ? 1 : 0);
    // The kernel's own readback of this output loads what it just stored:
    // bind it to the same scratch (see readsBackOwnOutput).
    for (size_t i = 0; i < kernel.argSlotMapping.size() && i < ptrs.size(); ++i) {
      if (!readsBackOwnOutput(kernel.argSlotMapping, i, static_cast<size_t>(alias.argIdx))) continue;
      if (tritonAliasOrigin(kernel.argSlotMapping[i]) != alias.byteOrigin)
        THROW_EXCEPTION("Triton output readback disagrees with its output's physical origin");
      ptrs[i] = alias.tempPtr;
      DSP_DIAG(VERIFY, "TRITON_ALIAS_READBACK: [%d-%d] arg=%zu reads output arg=%d slot=%d from scratch=%p",
               kernel.startSlot_, kernel.endSlot_, i, alias.argIdx, alias.slotIdx, alias.tempPtr);
    }
  }
  return Status::OK;
}

void TritonGraphBackend::publishArgumentPointers(CompiledSegment& owner, CompiledKernel& kernel,
    const std::vector<void*>& ptrs, bool capturing) {
  noteBindingsChanged();
  auto* table = static_cast<int64_t*>(kernel.cachedArgTableHostPinned);
  if (!table) THROW_EXCEPTION("Triton argument publication has no pinned table");
  // A kernel compiled with vectorized access to an argument relies on its
  // address alignment; a binding that breaks it must not reach the kernel.
  for (size_t i = 0; i < ptrs.size() && i < kernel.argSlotMapping.size(); ++i) {
    const int alignment = kernel.argSlotMapping[i].requiredAlignment;
    if (alignment > 1 && reinterpret_cast<uintptr_t>(ptrs[i]) % static_cast<uintptr_t>(alignment) != 0) {
      DSP_DIAG(EXECUTE, "TRITON_ARG_ALIGNMENT: [%d-%d] arg=%zu slot=%d ptr=%p violates compiled %d-byte alignment",
               kernel.startSlot_, kernel.endSlot_, i, kernel.argSlotMapping[i].slotIndex, ptrs[i], alignment);
      THROW_EXCEPTION("Triton argument binding violates the kernel's compiled alignment");
    }
  }
  bool changed = kernel.argumentVersion == 0;
  for (size_t i = 0; i < ptrs.size() && !changed; ++i) changed = table[i] != reinterpret_cast<int64_t>(ptrs[i]);
  if (!changed) return;
  awaitSegmentSubmissionIfPending(owner, capturing);
  if (kernel.argumentSubmissionPending) {
    auto event = reinterpret_cast<cudaEvent_t>(kernel.argumentConsumedEvent);
    auto result = cudaEventQuery(event);
    if (result == cudaErrorNotReady) {
      if (capturing) THROW_EXCEPTION("Triton argument source still in use at capture");
      // A stream wait cannot protect a CPU write. Only changed versions wait
      // for this specific pinned source's consumption, never unconditionally.
      noteActivePlanHostWait();
      result = cudaEventSynchronize(event);
    }
    if (result != cudaSuccess) THROW_EXCEPTION("Triton argument consumption failed");
    kernel.argumentSubmissionPending = false;
  }
  for (size_t i = 0; i < ptrs.size(); ++i) table[i] = reinterpret_cast<int64_t>(ptrs[i]);
  ++kernel.argumentVersion;
  DSP_DIAG(VERIFY, "TRITON_ARG_PUBLICATION: [%d-%d] host=%p version=%llu aliases=%zu",
           kernel.startSlot_, kernel.endSlot_, table,
           static_cast<unsigned long long>(kernel.argumentVersion), kernel.aliasBindings.size());
}

void TritonGraphBackend::recordKernelArgumentSubmission(CompiledKernel& kernel, void* stream) {
  // Stage and compiler-global scratch are consumed asynchronously even with
  // direct arguments. Their owner may retire them only after this use.
  if (!kernel.useIndirectArgs && kernel.aliasBindings.empty() && kernel.globalScratchBytes == 0 &&
      std::none_of(kernel.argSlotMapping.begin(), kernel.argSlotMapping.end(),
                   [](const TritonKernelArg& arg) { return arg.isScratch(); })) return;
  auto cudaStream = reinterpret_cast<cudaStream_t>(stream);
  bool capturing = false;
  if (DebugHelper::queryStreamCapture(cudaStream, &capturing) != cudaSuccess)
    THROW_EXCEPTION("Triton argument submission capture query failed");
  if (capturing) return;
  recordKernelArgumentSubmissionAfterCaptureCheck(kernel, stream);
}

// ALIAS_PUB probe: export sealed alias bindings for merged-replay
// fingerprinting. Diagnostic only — reads cached metadata under the cache
// mutex and allocates one small vector; no CUDA calls, no execution impact.
std::vector<TritonGraphBackend::AliasFingerprint>
TritonGraphBackend::getCapturedAliasBuffers(const GraphSegment& seg) const {
  std::vector<AliasFingerprint> out;
  std::lock_guard<std::mutex> lock(cacheMtx_);
  for (const auto& entry : cache_) {
    if (entry.first.segmentInstance != &seg ||
        entry.first.shapeKey != seg.def.shapeKeyState.compiledShapeKey) continue;
    for (const auto& kernel : entry.second.subKernels) {
      if (!kernel.aliasBindingsCaptured) continue;
      for (const auto& alias : kernel.aliasBindings) {
        if (alias.origPtr == nullptr || alias.tempPtr == nullptr || alias.bytes == 0) continue;
        out.push_back({alias.slotIdx, alias.bytes,
            static_cast<char*>(alias.tempPtr) + alias.byteOrigin,
            static_cast<char*>(alias.origPtr) + alias.byteOrigin});
      }
    }
  }
  return out;
}

// KERNEL_PUB probe (diagnostic, BUF_FP_RING=1): export the output-buffer
// addresses for every compiled sub-kernel of this segment whose startSlot is
// in [slotFilterStart, slotFilterEnd]. The caller fingerprints these buffers
// before and after a merged-graph replay so the first sub-kernel whose
// replay output differs from its capture-execution output can be named.
// Reads only cached metadata under the cache mutex; no CUDA calls.
std::vector<TritonGraphBackend::AliasFingerprint>
TritonGraphBackend::getSubKernelOutputBuffers(const GraphSegment& seg,
                                              NDArray** outputSlots,
                                              int totalOutputSlots,
                                              int slotFilterStart,
                                              int slotFilterEnd) const {
  std::vector<AliasFingerprint> out;
  std::lock_guard<std::mutex> lock(cacheMtx_);
  for (const auto& entry : cache_) {
    if (entry.first.segmentInstance != &seg ||
        entry.first.shapeKey != seg.def.shapeKeyState.compiledShapeKey) continue;
    for (const auto& kernel : entry.second.subKernels) {
      if (kernel.startSlot_ < slotFilterStart || kernel.startSlot_ > slotFilterEnd) continue;
      for (const auto& arg : kernel.argSlotMapping) {
        if (!arg.isOutput) continue;
        int slotIdx = arg.slotIndex;
        if (slotIdx < 0 || slotIdx >= totalOutputSlots) continue;
        NDArray* arr = outputSlots[slotIdx];
        if (arr == nullptr || arr->isEmpty()) continue;
        auto* db = arr->dataBuffer();
        if (db == nullptr) continue;
        void* p = db->special();
        if (p == nullptr) continue;
        // One snapshot per slot: skip duplicates within this segment's kernels.
        bool seen = false;
        for (const auto& prev : out) seen |= (prev.slotIdx == slotIdx);
        if (seen) continue;
        size_t bytes = static_cast<size_t>(arr->lengthOf()) * arr->sizeOfT();
        if (bytes == 0) continue;
        out.push_back({slotIdx, bytes, p, p});
      }
    }
  }
  return out;
}

// DEVICE_TABLE_PUB probe: the device arg-table address of the subKernelIdx-th
// compiled sub-kernel of `seg`. Diagnostic only — one cache lookup under the
// cache mutex; no CUDA calls.
void* TritonGraphBackend::getSubKernelArgTableDevice(const GraphSegment& seg,
                                                     size_t subKernelIdx) const {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  for (const auto& entry : cache_) {
    if (entry.first.segmentInstance != &seg ||
        entry.first.shapeKey != seg.def.shapeKeyState.compiledShapeKey) continue;
    if (subKernelIdx >= entry.second.subKernels.size()) return nullptr;
    return entry.second.subKernels[subKernelIdx].cachedArgTableDevice;
  }
  return nullptr;
}

void TritonGraphBackend::recordKernelArgumentSubmissionAfterCaptureCheck(
    CompiledKernel& kernel, void* stream) {
  auto cudaStream = reinterpret_cast<cudaStream_t>(stream);
  if (!kernel.argumentConsumedEvent) {
    cudaEvent_t event;
    if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess)
      THROW_EXCEPTION("Triton argument consumption event allocation failed");
    kernel.argumentConsumedEvent = event;
  }
  if (cudaEventRecord(reinterpret_cast<cudaEvent_t>(kernel.argumentConsumedEvent), cudaStream) != cudaSuccess)
    THROW_EXCEPTION("Triton argument consumption event record failed");
  kernel.argumentSubmissionPending = true;
  DSP_DIAG(VERIFY, "TRITON_ARG_SUBMISSION: [%d-%d] host=%p version=%llu stream=%p aliases=%zu",
           kernel.startSlot_, kernel.endSlot_, kernel.cachedArgTableHostPinned,
           static_cast<unsigned long long>(kernel.argumentVersion), stream, kernel.aliasBindings.size());
}

void TritonGraphBackend::recordSegmentArgumentSubmissionAfterCaptureCheck(
    CompiledSegment& owner, void* stream) {
  auto cudaStream = reinterpret_cast<cudaStream_t>(stream);
  if (!owner.sharedSubmissionEvent) {
    cudaEvent_t event;
    if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess)
      THROW_EXCEPTION("Triton segment submission event allocation failed");
    owner.sharedSubmissionEvent = event;
  }
  if (cudaEventRecord(reinterpret_cast<cudaEvent_t>(owner.sharedSubmissionEvent), cudaStream) != cudaSuccess)
    THROW_EXCEPTION("Triton segment submission event record failed");
  owner.sharedSubmissionPending = true;
}

void TritonGraphBackend::awaitSegmentSubmissionIfPending(CompiledSegment& owner, bool capturing) {
  if (!owner.sharedSubmissionPending) return;
  auto event = reinterpret_cast<cudaEvent_t>(owner.sharedSubmissionEvent);
  auto result = cudaEventQuery(event);
  if (result == cudaErrorNotReady) {
    if (capturing) THROW_EXCEPTION("Triton argument source still in use at capture");
    noteActivePlanHostWait();
    result = cudaEventSynchronize(event);
  }
  if (result != cudaSuccess) THROW_EXCEPTION("Triton segment argument consumption failed");
  owner.sharedSubmissionPending = false;
}

Status TritonGraphBackend::prepareAliasBindingsForCapture(GraphSegment& seg,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
    int totalOutputSlots, void* stream) {
  void* rawStream = stream ? reinterpret_cast<void*>(*static_cast<cudaStream_t*>(stream)) : nullptr;
  std::lock_guard<std::mutex> lock(cacheMtx_);
  for (auto& entry : cache_) {
    if (entry.first.segmentInstance != &seg ||
        entry.first.shapeKey != seg.def.shapeKeyState.compiledShapeKey) continue;
    if (entry.second.preallocReadyEvent &&
        cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(rawStream),
            reinterpret_cast<cudaEvent_t>(entry.second.preallocReadyEvent), 0) != cudaSuccess)
      THROW_EXCEPTION("Triton capture preallocation ordering failed");
    auto arenaStatus = reserveAliasArena(entry.second, externalInputs, numExternalInputs,
                                         outputSlots, totalOutputSlots, rawStream);
    if (arenaStatus != Status::OK) return arenaStatus;
    for (auto& kernel : entry.second.subKernels) {
      std::vector<void*> pointers;
      const auto* published = static_cast<const int64_t*>(kernel.cachedArgTableHostPinned);
      for (size_t i = 0; i < kernel.argSlotMapping.size(); ++i) {
        const auto& arg = kernel.argSlotMapping[i];
        if (arg.isStatusRecord()) {
          // The capturing device's kernel status record: fixed for the device's life, so every
          // replay of the captured launch binds the same words (execution/KernelStatusRecord.h).
          void* record = kernelStatusDeviceWords(LaunchContext::defaultContext());
          if (record == nullptr) THROW_EXCEPTION("Triton capture: the device has no kernel status record");
          pointers.push_back(record);
          continue;
        }
        if (arg.isRuntimeState()) {
          // Not a tensor range: it never takes alias scratch. Keep the registry's
          // stable device copy as last published; the capture launch republishes
          // it from its own lease (nullptr until the kernel's first publication).
          pointers.push_back(published && kernel.argumentVersion != 0
                                 ? reinterpret_cast<void*>(published[i]) : nullptr);
          continue;
        }
        if (arg.isScratch()) {
          // Segment-owned stage scratch: fixed for the entry's life.
          if (arg.scratchIndex < 0 || arg.scratchIndex >= static_cast<int>(entry.second.stageScratch.size()) ||
              entry.second.stageScratch[static_cast<size_t>(arg.scratchIndex)].device == nullptr)
            THROW_EXCEPTION("Triton capture stage scratch is not allocated");
          pointers.push_back(entry.second.stageScratch[static_cast<size_t>(arg.scratchIndex)].device);
          continue;
        }
        auto* arr = resolveRangeArray(arg.slotIndex, externalInputs, numExternalInputs,
                                      outputSlots, totalOutputSlots);
        if (!arr) THROW_EXCEPTION("Triton capture argument array is null");
        void* pointer = arr->specialBuffer();
        if (!pointer && (arr->isEmpty() || arr->lengthOf() == 0))
          pointer = getDummyDevicePtrForDevice(entry.first.deviceId, false);
        if (!pointer) THROW_EXCEPTION("Triton capture argument pointer is null");
        pointers.push_back(pointer);
      }
      auto aliasStatus = prepareAliasBindings(entry.second, kernel, pointers, externalInputs,
          numExternalInputs, outputSlots, totalOutputSlots, rawStream, false);
      if (aliasStatus != Status::OK) return aliasStatus;
      if (kernel.useIndirectArgs) publishArgumentPointers(entry.second, kernel, pointers, false);
    }
  }
  return Status::OK;
}

Status TritonGraphBackend::preflightAliasBindings(GraphSegment& seg,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
    bool addressesUnchanged) {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  // Every input to the check below is either a live buffer address (unchanged
  // when addressesUnchanged) or binding state covered by bindingGeneration_.
  const uint64_t generation = bindingGeneration_.load(std::memory_order_relaxed);
  if (addressesUnchanged) {
    auto passed = aliasPreflightPassed_.find(&seg);
    if (passed != aliasPreflightPassed_.end() && passed->second == generation) return Status::OK;
  }
  // One device query and one resolution per argument slot for the whole
  // schedule: sub-kernels share most slots, and specialBuffer() queries the
  // current device on every call, which dominated this pre-launch check.
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) return Status::MAYBE;
  const size_t slotCount = static_cast<size_t>(std::max(0, numExternalInputs)) +
                           static_cast<size_t>(std::max(0, totalOutputSlots));
  std::vector<void*> slotPointer(slotCount, nullptr);
  std::vector<size_t> slotBytes(slotCount, 0);
  std::vector<uint8_t> slotResolved(slotCount, 0);
  auto resolve = [&](int slotIndex, void*& pointer, size_t& bytes) {
    const size_t index = slotIndex < 0 ? static_cast<size_t>(-(slotIndex + 1))
                                       : static_cast<size_t>(numExternalInputs) + static_cast<size_t>(slotIndex);
    const bool inRange = slotIndex < 0 ? -(slotIndex + 1) < numExternalInputs : slotIndex < totalOutputSlots;
    if (!inRange) {
      pointer = nullptr;
      bytes = 0;
      return;
    }
    if (!slotResolved[index]) {
      auto* arr = resolveRangeArray(slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      slotPointer[index] = arr && !arr->isEmpty() ? arr->specialBuffer() : nullptr;
      slotBytes[index] = tritonAliasSpan(arr).bytes;
      slotResolved[index] = 1;
    }
    pointer = slotPointer[index];
    bytes = slotBytes[index];
  };
  bool found = false;
  for (const auto& entry : cache_) {
    if (entry.first.segmentInstance != &seg ||
        entry.first.shapeKey != seg.def.shapeKeyState.compiledShapeKey) continue;
    found = true;
    for (const auto& kernel : entry.second.subKernels) {
      if (!aliasBindingsMatchWith(kernel, device, resolve)) {
        DSP_DIAG(VERIFY, "TRITON_ALIAS_PREFLIGHT_REBUILD: seg[%d-%d] kernel[%d-%d] before submission",
                 seg.def.startSlot, seg.def.endSlot, kernel.startSlot_, kernel.endSlot_);
        if (DSP_DIAG_ENABLED(VERIFY)) {
          int device = -1;
          cudaGetDevice(&device);
          DSP_DIAG(VERIFY, "TRITON_ALIAS_PREFLIGHT_META: captured=%d indirect=%d device=%d capturedDevice=%d aliases=%zu",
                   kernel.aliasBindingsCaptured, kernel.useIndirectArgs, device, kernel.aliasDeviceId,
                   kernel.aliasBindings.size());
          for (size_t i = 0; i < kernel.argSlotMapping.size(); ++i) {
            const auto& arg = kernel.argSlotMapping[i];
            auto* arr = resolveRangeArray(arg.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
            void* live = arr && !arr->isEmpty() ? DSP_BUF(arr) : nullptr;
            size_t bytes = tritonAliasSpan(arr).bytes;
            void* expected = i < kernel.bindingPointers.size() ? kernel.bindingPointers[i] : nullptr;
            size_t expectedBytes = i < kernel.bindingBytes.size() ? kernel.bindingBytes[i] : 0;
            void* published = kernel.cachedArgTableHostPinned && kernel.cachedArgTableHostPinnedBytes >= (i + 1) * sizeof(int64_t)
                ? reinterpret_cast<void*>(static_cast<const int64_t*>(kernel.cachedArgTableHostPinned)[i]) : nullptr;
            DSP_DIAG(VERIFY, "TRITON_ALIAS_PREFLIGHT_ARG: kernel[%d-%d] arg=%zu slot=%d output=%d live=%p expected=%p bytes=%zu expectedBytes=%zu published=%p",
                     kernel.startSlot_, kernel.endSlot_, i, arg.slotIndex, arg.isOutput,
                     live, expected, bytes, expectedBytes, published);
          }
          for (const auto& alias : kernel.aliasBindings)
            DSP_DIAG(VERIFY, "TRITON_ALIAS_PREFLIGHT_SCRATCH: arg=%d orig=%p scratch=%p bytes=%zu",
                     alias.argIdx, alias.origPtr, alias.tempPtr, alias.bytes);
        }
        return Status::MAYBE;
      }
    }
  }
  // A cache eviction removed the binding owner. Never launch its old graphs.
  if (!found) {
    aliasPreflightPassed_.erase(&seg);
    return Status::MAYBE;
  }
  aliasPreflightPassed_[&seg] = generation;
  return Status::OK;
}

void TritonGraphBackend::recordArgumentSubmission(GraphSegment& seg, void* stream,
    int rangeMinSlot, int rangeMaxSlot) {
  void* rawStream = stream ? reinterpret_cast<void*>(*static_cast<cudaStream_t*>(stream)) : nullptr;
  std::lock_guard<std::mutex> lock(cacheMtx_);
  // A merged-group graph or a standalone (unmerged) island graph captures only the
  // sub-kernels whose compiled [startSlot_, endSlot_] range falls inside the
  // range that specific graph was built from (see MERGED_CAPTURE/
  // instantiateAndStoreMergedCapture and the unmerged REPLAY_UNIT_TRITON_ISLAND
  // path in NativeDynamicShapePlan_gpubackend.cu). entry.second.subKernels below
  // holds every compiled sub-kernel for the WHOLE segment (one cache entry per
  // segment+shapeKey, spanning every merged group/island). Recording an
  // argument-consumed event for a kernel this replay never launched is both
  // pointless (that kernel's pinned arg table is read only by the graph that
  // captured it, not by this one) and expensive — on SmolDocling decode this
  // over-broad loop issued ~40,000 cudaEventRecord calls/step across 121 merged
  // launches instead of the ~331 actually required. Callers that really launch
  // the whole segment (monolithic single-graph replay) pass the -1/-1 default,
  // which disables filtering below.
  const bool filterByRange = rangeMinSlot >= 0 && rangeMaxSlot >= 0;
  // O(1) lookup of CompiledSegment* entries for (this, &seg, compiledShapeKey),
  // invalidated whenever bindingGeneration_ bumps on any cache_ insert/erase/clear.
  // Eliminates O(|cache_|) scans across 100+ segments on every monolithic replay.
  struct ArgSubCacheKey {
    const TritonGraphBackend* backend = nullptr;
    const GraphSegment* seg = nullptr;
    bool operator==(const ArgSubCacheKey& o) const {
      return backend == o.backend && seg == o.seg;
    }
  };
  struct ArgSubCacheKeyHash {
    size_t operator()(const ArgSubCacheKey& k) const noexcept {
      size_t h = reinterpret_cast<uintptr_t>(k.backend);
      h ^= (reinterpret_cast<uintptr_t>(k.seg) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
      return h;
    }
  };
  struct ArgSubCacheEntry {
    uint64_t generation = 0;
    LongType shapeKey = 0;
    std::vector<CompiledSegment*> activeSegments;
    bool diagHasAnyEntry = false;
  };
  static thread_local std::unordered_map<ArgSubCacheKey, ArgSubCacheEntry, ArgSubCacheKeyHash>
      tl_argSubCache;
  const uint64_t generation = bindingGeneration_.load(std::memory_order_relaxed);
  const LongType compiledShapeKey = seg.def.shapeKeyState.compiledShapeKey;
  const ArgSubCacheKey lookupKey{this, &seg};
  auto cacheIt = tl_argSubCache.find(lookupKey);
  ArgSubCacheEntry* cached = nullptr;
  if (cacheIt != tl_argSubCache.end() &&
      cacheIt->second.generation == generation &&
      cacheIt->second.shapeKey == compiledShapeKey) {
    cached = &cacheIt->second;
  } else {
    if (tl_argSubCache.size() >= 512) tl_argSubCache.clear();
    ArgSubCacheEntry fresh;
    fresh.generation = generation;
    fresh.shapeKey = compiledShapeKey;
    for (auto& entry : cache_) {
      if (entry.first.segmentInstance != &seg ||
          entry.first.shapeKey != compiledShapeKey) continue;
      fresh.diagHasAnyEntry = true;
      if (!entry.second.subKernels.empty()) {
        fresh.activeSegments.push_back(&entry.second);
      }
    }
    auto inserted = tl_argSubCache.insert_or_assign(lookupKey, std::move(fresh));
    cached = &inserted.first->second;
  }
  if (cached->activeSegments.empty()) {
    if (cached->diagHasAnyEntry && DSP_DIAG_ENABLED(VERIFY)) {
      DSP_DIAG(VERIFY, "TRITON_CAPTURED_ARG_SUBMISSION: seg[%d-%d] kernels=0 stream=%p range=[%d,%d]",
               seg.def.startSlot, seg.def.endSlot, rawStream, rangeMinSlot, rangeMaxSlot);
    }
    return;
  }
  bool captureChecked = false;
  bool capturing = false;
  for (CompiledSegment* compiledSeg : cached->activeSegments) {
    // Hoisted capture-status query: capture state cannot change between the
    // sub-kernels of one submission (nothing in this loop begins or ends
    // capture), so one cudaStreamIsCapturing per segment launch replaces
    // O(subKernels) driver round-trips. On plans that replay hundreds of
    // merged groups per step (each submitting its whole sub-kernel set) the
    // per-kernel query was a dominating host cost of the decode loop.
    if (!captureChecked) {
      if (tl_dspVerifiedNonCapturingStream != nullptr &&
          reinterpret_cast<cudaStream_t>(rawStream) == tl_dspVerifiedNonCapturingStream &&
          !DebugHelper::inCaptureRegion()) {
        capturing = false;
        captureChecked = true;
      } else {
        if (DebugHelper::queryStreamCapture(reinterpret_cast<cudaStream_t>(rawStream), &capturing) != cudaSuccess)
          THROW_EXCEPTION("Triton argument submission capture query failed");
        captureChecked = true;
      }
    }
    if (!capturing) {
      // One shared cudaEventRecord per submitted graph/segment on the same
      // stream provides the exact stream-order guarantee for every sub-kernel
      // in this submission without issuing O(subKernels) driver event calls
      // per decode step (~1,150 calls/step on Qwen3.5, ~392 on SmolDocling).
      (void)filterByRange;
      recordSegmentArgumentSubmissionAfterCaptureCheck(*compiledSeg, rawStream);
    }
    DSP_DIAG(VERIFY, "TRITON_CAPTURED_ARG_SUBMISSION: seg[%d-%d] kernels=%zu stream=%p range=[%d,%d]",
             seg.def.startSlot, seg.def.endSlot, compiledSeg->subKernels.size(), rawStream,
             rangeMinSlot, rangeMaxSlot);
  }
}

void TritonGraphBackend::awaitArgumentSubmissionsForRetirement(GraphSegment& seg) {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  for (auto& entry : cache_) {
    if (entry.first.segmentInstance != &seg) continue;
    awaitSegmentSubmissionIfPending(entry.second, false);
    for (auto& kernel : entry.second.subKernels) {
      if (!kernel.argumentSubmissionPending) continue;
      noteActivePlanHostWait();
      if (cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(kernel.argumentConsumedEvent)) != cudaSuccess)
        THROW_EXCEPTION("Triton captured argument retirement failed");
      kernel.argumentSubmissionPending = false;
    }
  }
}

void TritonGraphBackend::releaseAliasBindings(CompiledKernel& kernel) {
  // Bindings are unconditionally invalidated below (aliasBindings cleared,
  // aliasBindingsCaptured reset), so the cached-preflight generation must bump
  // every call; the host wait is only real when a submission is pending.
  noteBindingsChanged();
  if (kernel.argumentSubmissionPending) noteActivePlanHostWait();
  if (kernel.argumentSubmissionPending &&
      cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(kernel.argumentConsumedEvent)) != cudaSuccess)
    THROW_EXCEPTION("Triton argument retirement failed");
  if (kernel.argumentConsumedEvent) cudaEventDestroy(reinterpret_cast<cudaEvent_t>(kernel.argumentConsumedEvent));
  kernel.argumentConsumedEvent = nullptr;
  kernel.argumentSubmissionPending = false;
  // Scratch belongs to the segment's alias arena (releaseAliasArena).
  kernel.aliasBindings.clear();
  kernel.aliasBindingsCaptured = false;
}

// Called after releaseAliasBindings has retired every sub-kernel's argument
// submissions; graphs of a released cache entry are never launched again.
void TritonGraphBackend::releaseAliasArena(CompiledSegment& owner) {
  awaitSegmentSubmissionIfPending(owner, false);
  if (owner.sharedSubmissionEvent) {
    cudaEventDestroy(reinterpret_cast<cudaEvent_t>(owner.sharedSubmissionEvent));
    owner.sharedSubmissionEvent = nullptr;
  }
  for (void* arena : owner.retiredAliasArenas)
    if (cudaFree(arena) != cudaSuccess) THROW_EXCEPTION("Triton alias scratch release failed");
  owner.retiredAliasArenas.clear();
  if (owner.aliasArena && cudaFree(owner.aliasArena) != cudaSuccess)
    THROW_EXCEPTION("Triton alias scratch release failed");
  owner.aliasArena = nullptr;
  owner.aliasArenaBytes = 0;
  owner.aliasArenaDeviceId = -1;
}

// ─── Arg table refresh for CUDA graph replay ───────────────────────────────

Status TritonGraphBackend::refreshArgTablesForReplay(
    GraphSegment& seg,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    void* execStream) {

  // Phase diagnostic: detect when refresh is called despite arg table being stable.
  // This indicates the caller skipped the fast-replay gate, which is a performance bug.
  // Not a hard assert because verify mode intentionally bypasses the gate.
  if (!seg.exec.needsArgRefresh()) {
    DSP_DIAG(EXECUTE, "PHASE_WARN: refreshArgTablesForReplay called while needsArgRefresh()=false "
             "for seg[%d-%d] execCount=%d — caller should have used fast-replay path",
             seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount);
  }

  int currentDevice = currentCudaDevice();

  auto& refreshEnv = Environment::getInstance();
  // The dtype hash is recovered below (under cacheMtx_, from dtypeIndex_), so this key starts at 0.
  SegmentCacheKey key(seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, currentDevice,
                      refreshEnv.tritonGraphCapture(), &seg, size_t{0});
  CompiledSegment* compiledSeg = nullptr;
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    // Recover the segInternalDtypeHash via the secondary dtype index (populated at
    // compile time) since this function does not receive the slots array needed
    // for computeSegInternalDtypeHash directly.
    key.segInternalDtypeHash = lookupDtypeHash(seg.def.startSlot, seg.def.endSlot,
                                                seg.def.shapeKeyState.compiledShapeKey,
                                                currentDevice, &seg);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      compiledSeg = &it->second;
    } else {
      // Recovered hash may be stale/0 (dtypeIndex_ entry evicted between compile and replay).
      // A silent miss here would falsely mark args current and replay with STALE arg tables —
      // fall back to a loose match ignoring the dtype hash before concluding "no sub-kernels".
      compiledSeg = findCompiledSegmentAnyDtype(key);
      if (compiledSeg == nullptr) {
        compiledSeg = findCompiledSegmentForLiveSegment(key);
      }
      if (compiledSeg == nullptr) {
        DSP_DIAG(EXECUTE, "TritonGraphBackend::refreshArgTablesForReplay: no compiled segment for [%d-%d] "
                  "(shapeKey=%lld, device=%d) → marking args current (no arg tables to refresh)",
                  seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, currentDevice);
        // No Triton sub-kernels = no arg tables to refresh. Mark stable so fast replay
        // path can be used (skip iterating over all external inputs for sync checks).
        seg.exec.markArgsCurrent();
        const std::string message =
            "Triton argument-table refresh found no compiled segment for range [" +
            std::to_string(seg.def.startSlot) + "-" +
            std::to_string(seg.def.endSlot) + "], shapeKey=" +
            std::to_string(seg.def.shapeKeyState.compiledShapeKey) +
            ", lookupDevice=" + std::to_string(currentDevice) +
            " [DSP status=KERNEL_FAILURE (50)]";
        auto* errorReference = LaunchContext::defaultContext()->errorReference();
        errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
        errorReference->setErrorMessage(message);
        return Status::KERNEL_FAILURE;
      }
    }
  }

  bool useDirtyTracking = Environment::getInstance().tritonArgDirtyTracking()
                          && compiledSeg->hasDirtyTrackingInfo();
  // ── SINGLE-RESOLUTION INVARIANT (fail-closed) ────────────────────────────
  // The cache key above includes an env-derived field (graphCapture) that can
  // change mid-process (e.g.
  // BenchmarkConfigApplier). If it flips after compile, lookups construct a
  // DIFFERENT key and can resolve an ORPHAN entry — one whose arg tables are
  // NOT the tables the captured graph's H2D/kernel nodes reference. Refreshing
  // an orphan silently updates the wrong tables while the graph replays stale
  // ones: capture-exec output differs from replay output by a deterministic
  // kernel-specialization delta (observed: 1-ULP rms_norm drift on Qwen3.5
  // MTP prepared-binding, Proc set dsp-prepared-binding/staging-tracks).
  // Guard: the resolved entry must be the ONLY cache entry for this segment
  // instance + shapeKey. Multiple entries = fragmented keys = ambiguous
  // identity = refuse to refresh rather than update the wrong tables.
  {
    size_t instanceMatches = 0;
    {
      std::lock_guard<std::mutex> lock(cacheMtx_);
      for (const auto& entry : cache_) {
        if (entry.first.segmentInstance == &seg &&
            entry.first.shapeKey == seg.def.shapeKeyState.compiledShapeKey)
          instanceMatches++;
      }
    }
    if (instanceMatches > 1) {
      DSP_DIAG(EXECUTE,
               "SINGLE_RESOLUTION_VIOLATION: %zu cache entries share segment instance %p "
               "shapeKey=%lld seg[%d-%d] — arg-table refresh cannot identify the entry the "
               "captured graph reads; failing closed instead of refreshing an orphan",
               instanceMatches, (const void*)&seg,
               (long long)seg.def.shapeKeyState.compiledShapeKey,
               seg.def.startSlot, seg.def.endSlot);
      {
        std::lock_guard<std::mutex> lock(cacheMtx_);
        size_t idx = 0;
        for (const auto& entry : cache_) {
          if (entry.first.segmentInstance == &seg &&
              entry.first.shapeKey == seg.def.shapeKeyState.compiledShapeKey) {
            DSP_DIAG(EXECUTE,
                     "  SINGLE_RESOLUTION_ENTRY[%zu]: slots=[%d-%d] device=%d graphCapture=%d "
                     "segInternalDtypeHash=0x%llx dispatchFingerprint=0x%llx",
                     idx++, entry.first.startSlot, entry.first.endSlot, entry.first.deviceId,
                     entry.first.graphCapture ? 1 : 0,
                     (unsigned long long)entry.first.segInternalDtypeHash,
                     (unsigned long long)entry.first.dispatchFingerprint);
          }
        }
      }
      auto* errorRef = LaunchContext::defaultContext()->errorReference();
      errorRef->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
      errorRef->setErrorMessage(
          "Triton arg-table refresh: " + std::to_string(instanceMatches) +
          " cache entries for one segment instance (env-fragmented keys) [DSP status=KERNEL_FAILURE (50)]");
      return Status::KERNEL_FAILURE;
    }
  }

  // ADR-0145 case (ii) re-checks for matrix_band_part's tensor-bound guard
  // and the gather/scatter checkIndices family USED to live here, gated on
  // this function actually running (seg.exec.needsArgRefresh()). That gate
  // tracks buffer-ADDRESS staleness, not VALUE staleness: a placeholder
  // staged into a stable buffer can change value every call while
  // needsArgRefresh() stays false, so this function — and these checks with
  // it — never ran on the fast-replay path, the steady-state common case.
  // Both re-checks now live in the single, backend-neutral
  // NativeDynamicShapePlan::checkExternalInputRuntimeGuardsForReplay
  // (NativeDynamicShapePlan_gpubackend.cu), called unconditionally once per
  // segment per execute() from both replayMonolithicGraph and
  // compositeReplay — independent of needsArgRefresh() — before either of
  // them reaches this function. compileSegment's own compile-time guard
  // check (this file, compileSegment) is unaffected: it still validates the
  // first value and still never stores it, since that path runs exactly
  // once and is not subject to this gate at all.

  // specialBuffer() addresses are CPU-side pointer values set during allocation
  // (cudaMallocAsync returns pointers synchronously). No stream sync needed
  // to read them — actual data ordering is handled by graph launch on cudaStr.

  int refreshedCount = 0;
  int skippedCount = 0;
  int dirtySkippedCount = 0;
  int totalChangedPtrs = 0;
  int totalChangedInternalPtrs = 0;
  void* rawStream = execStream ? reinterpret_cast<void*>(*static_cast<cudaStream_t*>(execStream)) : nullptr;
  auto arenaStatus = reserveAliasArena(*compiledSeg, externalInputs, numExternalInputs,
                                       outputSlots, totalOutputSlots, rawStream);
  if (arenaStatus != Status::OK) return arenaStatus;
  for (size_t ki = 0; ki < compiledSeg->subKernels.size(); ki++) {
    auto& subKernel = compiledSeg->subKernels[ki];
    if (!subKernel.useIndirectArgs || subKernel.cachedArgTableHostPinned == nullptr) {
      skippedCount++;
      continue;
    }

    bool isStaticByDirtyTracking = useDirtyTracking && compiledSeg->isSubKernelStatic(ki);

    int numBufferArgs = static_cast<int>(subKernel.argSlotMapping.size());
    auto* published = static_cast<int64_t*>(subKernel.cachedArgTableHostPinned);
    std::vector<int64_t> nextRow(numBufferArgs, 0);
    if (subKernel.argumentVersion != 0)
      std::copy(published, published + numBufferArgs, nextRow.begin());
    // Private proposed row: pinned-source bytes stay immutable until publication.
    auto* argTableHostPinned = nextRow.data();

    int changedPtrs = 0;
    int changedInternalPtrs = 0;
    for (int i = 0; i < numBufferArgs; i++) {
      auto& argMapping = subKernel.argSlotMapping[i];
      if (!argMapping.isTensor()) continue;  // runtime state and stage scratch are not plan arrays
      bool isExternal = (argMapping.slotIndex < 0);
      NDArray* arr = planSourceArray(argMapping.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);

      if (arr != nullptr) {
        void* sbuf = arr->specialBuffer();
        if (sbuf != nullptr) {
          int64_t newVal = reinterpret_cast<int64_t>(sbuf);
          if (argTableHostPinned[i] != newVal) {
            changedPtrs++;
            if (!isExternal) changedInternalPtrs++;
          }
          argTableHostPinned[i] = newVal;
        } else {
          // arr exists but specialBuffer is null — zero the slot rather than
          // leaving a stale pointer baked in from a prior plan instance.
          // Count it as changed so arg table cannot be marked stable while
          // the slot still holds a freed/foreign pointer.
          if (argTableHostPinned[i] != 0) {
            changedPtrs++;
            if (!isExternal) changedInternalPtrs++;
          }
          argTableHostPinned[i] = 0;
          DSP_DIAG(EXECUTE, "REFRESH_NULL_SBUF: seg[%d-%d] subK[%zu] arg[%d] arr=%p has null specialBuffer, zeroing slot",
                   seg.def.startSlot, seg.def.endSlot, ki, i, (void*)arr);
        }
      } else {
        // arr is null — zero the slot rather than leaving a stale pointer
        // from a prior plan instance baked in.
        if (argTableHostPinned[i] != 0) {
          changedPtrs++;
          if (!isExternal) changedInternalPtrs++;
        }
        argTableHostPinned[i] = 0;
      }
    }
    std::vector<void*> preparedPointers(numBufferArgs);
    for (int i = 0; i < numBufferArgs; ++i) {
      const auto& argument = subKernel.argSlotMapping[i];
      if (argument.isScratch()) {
        if (argument.scratchIndex < 0 ||
            argument.scratchIndex >= static_cast<int>(compiledSeg->stageScratch.size()))
          THROW_EXCEPTION("Triton replay scratch index is invalid");
        void* pointer = compiledSeg->stageScratch[static_cast<size_t>(argument.scratchIndex)].device;
        if (!pointer) THROW_EXCEPTION("Triton replay stage scratch is not allocated");
        nextRow[i] = reinterpret_cast<int64_t>(pointer);
        preparedPointers[i] = pointer;
        continue;
      }
      if (argument.isStatusRecord()) {
        void* record = kernelStatusDeviceWords(LaunchContext::defaultContext());
        if (record == nullptr) THROW_EXCEPTION("Triton replay: the device has no kernel status record");
        nextRow[i] = reinterpret_cast<int64_t>(record);
        preparedPointers[i] = record;
        continue;
      }
      if (argument.isRuntimeState()) {
        if (!nextRow[i]) THROW_EXCEPTION("Triton replay random state pointer is null");
        preparedPointers[i] = reinterpret_cast<void*>(nextRow[i]);
        continue;
      }
      auto* arr = resolveRangeArray(subKernel.argSlotMapping[i].slotIndex,
          externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      if (!arr) THROW_EXCEPTION("Triton refresh argument array is null");
      if (!nextRow[i] && (arr->isEmpty() || arr->lengthOf() == 0))
        nextRow[i] = reinterpret_cast<int64_t>(getDummyDevicePtrForDevice(currentDevice, false));
      if (!nextRow[i]) THROW_EXCEPTION("Triton refresh argument pointer is null");
      preparedPointers[i] = reinterpret_cast<void*>(nextRow[i]);
    }
    auto aliasStatus = prepareAliasBindings(*compiledSeg, subKernel, preparedPointers, externalInputs,
        numExternalInputs, outputSlots, totalOutputSlots, rawStream, false);
    if (aliasStatus != Status::OK) return aliasStatus;
    changedPtrs = 0;
    changedInternalPtrs = 0;
    for (int i = 0; i < numBufferArgs; ++i) {
      if (subKernel.argumentVersion == 0 || published[i] != reinterpret_cast<int64_t>(preparedPointers[i])) {
        ++changedPtrs;
        if (subKernel.argSlotMapping[i].isTensor() && subKernel.argSlotMapping[i].slotIndex >= 0)
          ++changedInternalPtrs;
      }
    }
    publishArgumentPointers(*compiledSeg, subKernel, preparedPointers, false);
    totalChangedPtrs += changedPtrs;
    totalChangedInternalPtrs += changedInternalPtrs;
    if (changedPtrs > 0) {
      if (isStaticByDirtyTracking) {
        DSP_DIAG(EXECUTE, "DIRTY_TRACK_BUG: subK[%zu] [%d-%d] classified STATIC but %d/%d ptrs changed!",
                 ki, subKernel.startSlot_, subKernel.endSlot_, changedPtrs, numBufferArgs);
      } else {
        DSP_DIAG(EXECUTE, "REFRESH: subK[%zu] [%d-%d] %d/%d ptrs changed",
                 ki, subKernel.startSlot_, subKernel.endSlot_, changedPtrs, numBufferArgs);
      }
    }
    // ROW_AUDIT (diagnostic, level=full, first audit per kernel): dump every
    // pinned-table row value with its slot resolution, so live-launch ARG rows
    // (SUBKERNEL ENTRY dump) can be compared row-by-row against what the
    // replayed graph will actually consume via the baked H2D copies. Diverging
    // rows here name the kernel-visible input that changed between live exec
    // and replay.
    if (DspDiagnostics::getInstance().getLevel() >= DSP_LEVEL_FULL &&
        firstRowAuditSlots_.insert(subKernel.startSlot_).second) {
      for (int i = 0; i < numBufferArgs; ++i) {
        auto& am = subKernel.argSlotMapping[i];
        if (am.slotIndex < 0) {
          DSP_DIAG(EXECUTE, "ROW_AUDIT: subK[%zu] [%d-%d] arg[%d] ext#%d -> %p",
                   ki, subKernel.startSlot_, subKernel.endSlot_, i,
                   -(am.slotIndex + 1), reinterpret_cast<void*>(published[i]));
        } else {
          DSP_DIAG(EXECUTE, "ROW_AUDIT: subK[%zu] [%d-%d] arg[%d] slot%d -> %p",
                   ki, subKernel.startSlot_, subKernel.endSlot_, i,
                   am.slotIndex, reinterpret_cast<void*>(published[i]));
        }
      }
    }
    if (isStaticByDirtyTracking) dirtySkippedCount++;
    refreshedCount++;
  }

  if (refreshedCount > 0 || dirtySkippedCount > 0) {
    DSP_DIAG(EXECUTE, "TritonGraphBackend::refreshArgTablesForReplay: refreshed %d sub-kernels "
             "(skipped %d non-indirect, %d static-only, changedPtrs=%d extChanged=%d intChanged=%d) for seg[%d-%d]",
             refreshedCount, skippedCount, dirtySkippedCount, totalChangedPtrs,
             totalChangedPtrs - totalChangedInternalPtrs, totalChangedInternalPtrs,
             seg.def.startSlot, seg.def.endSlot);
  }

  // ── TRIPWIRE: scan arg tables for NULL (0) pointer entries ──────────
  // A NULL device pointer in the arg table will cause SIGSEGV at address 0x0
  // during cudaGraphLaunch when the kernel tries to dereference it.
  // Only runs when DSP_DIAG EXECUTE is enabled — zero cost in production.
  if (DspDiagnostics::getInstance().isEnabled(DSP_DIAG_EXECUTE)) {
    int nullArgEntries = 0;
    for (size_t ki = 0; ki < compiledSeg->subKernels.size(); ki++) {
      auto& subKernel = compiledSeg->subKernels[ki];
      if (!subKernel.useIndirectArgs || subKernel.cachedArgTableHostPinned == nullptr) continue;
      auto* argTableHostPinned = static_cast<int64_t*>(subKernel.cachedArgTableHostPinned);
      int numBufferArgs = static_cast<int>(subKernel.argSlotMapping.size());
      for (int i = 0; i < numBufferArgs; i++) {
        if (argTableHostPinned[i] == 0) {
          auto& argMapping = subKernel.argSlotMapping[i];
          int slotIdx = argMapping.slotIndex;
          const char* kind = (slotIdx < 0) ? "ext" : "slot";
          int resolvedIdx = (slotIdx < 0) ? -(slotIdx + 1) : slotIdx;
          NDArray* arr = planSourceArray(slotIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
          DSP_DIAG(EXECUTE, "TRIPWIRE_NULL_ARGTABLE: seg[%d-%d] subK[%zu] arg[%d]=%s#%d "
                   "value=0 (NULL device ptr) arr=%p specialBuf=%p — graph will SIGSEGV!",
                   seg.def.startSlot, seg.def.endSlot, ki, i, kind, resolvedIdx,
                   (void*)arr, DSP_BUF(arr));
          nullArgEntries++;
        }
      }
    }
    if (nullArgEntries > 0) {
      DSP_DIAG(EXECUTE, "TRIPWIRE_ARGTABLE_SUMMARY: seg[%d-%d] %d NULL arg table entries detected!",
               seg.def.startSlot, seg.def.endSlot, nullArgEntries);
    }
  }
  // ── END TRIPWIRE ───────────────────────────────────────────────────

  // Mark arg table stable ONLY when ALL pointers (internal AND external) are unchanged.
  // The fast replay path in compositeReplay skips refreshArgTablesForReplay entirely
  // when needsArgRefresh()=false. If external pointers changed but we mark stable, the
  // CUDA graph reads stale external pointers → reads freed GPU memory → heap corruption.
  // Previously this only checked internal pointers, assuming external changes were
  // "handled by the arg table refresh + D2D copy." But the fast replay path SKIPS
  // that refresh — so ALL pointer changes must prevent fast replay.
  if (totalChangedPtrs == 0 && refreshedCount > 0) {
    seg.exec.markArgsCurrent();
    DSP_DIAG(EXECUTE, "ARG_TABLE_STABLE: seg[%d-%d] %d sub-kernels, fast-replay enabled "
             "(extChanges=%d internalChanges=%d)",
             seg.def.startSlot, seg.def.endSlot, refreshedCount,
             totalChangedPtrs - totalChangedInternalPtrs, totalChangedInternalPtrs);
  } else {
    seg.exec.markArgsStale();
    if (totalChangedPtrs > 0) {
      DSP_DIAG(EXECUTE, "ARG_TABLE_UNSTABLE: seg[%d-%d] %d ptrs changed (ext=%d internal=%d)",
               seg.def.startSlot, seg.def.endSlot, totalChangedPtrs,
               totalChangedPtrs - totalChangedInternalPtrs, totalChangedInternalPtrs);
    }
  }
  return Status::OK;
}

Status TritonGraphBackend::refreshSegmentRuntimeValues(GraphSegment& seg, NativeSlot* slots, void* stream) {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  const int device = currentCudaDevice();
  CompiledSegment* compiled = nullptr;
  for (auto& entry : cache_) {
    if (entry.first.segmentInstance != &seg || entry.first.deviceId != device ||
        entry.first.shapeKey != seg.def.shapeKeyState.compiledShapeKey) continue;
    if (compiled != nullptr) THROW_EXCEPTION("Triton runtime-value replay artifact is ambiguous");
    compiled = &entry.second;
  }
  if (compiled == nullptr) THROW_EXCEPTION("Triton runtime-value replay artifact is absent");
  gpuArtifactPoll(compiled->evidence);
  void* actual = stream == nullptr ? nullptr : *static_cast<void**>(stream);
  for (auto& kernel : compiled->subKernels) {
    for (auto& member : kernel.runtime) {
      if (member.binding.descriptor.runtimeState.empty()) continue;
      if (slots == nullptr || member.slot < 0) THROW_EXCEPTION("Triton runtime values have no live plan slot");
      const auto live = slots[member.slot].args.runtimeIArgs();
      const std::string why =
          gpuRefreshRuntimeStateValues(member.binding, live, slots[member.slot].args.runtimeTArgs(), actual);
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
    }
    if (kernel.rangeShapeTable.storage != nullptr) {
      if (slots == nullptr) THROW_EXCEPTION("Triton range SHAPE_TABLE values have no live plan slots");
      std::vector<std::vector<LongType>> memberIArgs;
      memberIArgs.reserve(kernel.rangeShapeTable.memberSlots.size());
      for (int slot : kernel.rangeShapeTable.memberSlots) memberIArgs.push_back(slots[slot].args.runtimeIArgs());
      const std::string why = gpuRefreshRangeShapeTable(kernel.rangeShapeTable, memberIArgs, actual);
      if (!why.empty()) THROW_EXCEPTION(why.c_str());
    }
  }
  return Status::OK;
}

void TritonGraphBackend::recordSegmentReplay(GraphSegment& seg, void* stream) {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  const int device = currentCudaDevice();
  bool found = false;
  for (auto& entry : cache_) {
    if (entry.first.segmentInstance != &seg || entry.first.deviceId != device ||
        entry.first.shapeKey != seg.def.shapeKeyState.compiledShapeKey) continue;
    if (found) THROW_EXCEPTION("Triton replay receipt artifact is ambiguous");
    found = true;
    void* actual = stream == nullptr ? nullptr : *static_cast<void**>(stream);
    for (const auto& kernel : entry.second.subKernels) {
      for (const auto& member : kernel.runtime) {
        const std::string why = gpuRuntimeStateValuesUsed(member.binding, actual);
        if (!why.empty()) THROW_EXCEPTION(why.c_str());
      }
      {
        const std::string why = gpuRangeShapeTableUsed(kernel.rangeShapeTable, actual);
        if (!why.empty()) THROW_EXCEPTION(why.c_str());
      }
    }
    gpuArtifactLaunched(entry.second.evidence, actual);
  }
  if (!found) THROW_EXCEPTION("Triton replay receipt artifact is absent");
}

TritonGraphBackend::CompiledSegment* TritonGraphBackend::findCompiledSegmentForReplay(GraphSegment& seg) {
  int currentDevice = currentCudaDevice();
  auto& refreshEnv = Environment::getInstance();
  // The dtype hash is recovered below (under cacheMtx_, from dtypeIndex_), so this key starts at 0.
  SegmentCacheKey key(seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey, currentDevice,
                      refreshEnv.tritonGraphCapture(), &seg, size_t{0});

  std::lock_guard<std::mutex> lock(cacheMtx_);
  // Recover the segInternalDtypeHash via the secondary dtype index since the
  // callers do not receive outputSlots (needed for computeSegInternalDtypeHash).
  key.segInternalDtypeHash = lookupDtypeHash(seg.def.startSlot, seg.def.endSlot,
                                              seg.def.shapeKeyState.compiledShapeKey,
                                              currentDevice, &seg);
  auto it = cache_.find(key);
  if (it != cache_.end()) return &it->second;
  // Recovered hash may be stale/0 — a silent miss would leave the device arg
  // table stale. Fall back to a loose match ignoring the dtype hash.
  if (auto* anyDtype = findCompiledSegmentAnyDtype(key)) return anyDtype;
  if (auto* live = findCompiledSegmentForLiveSegment(key)) return live;
  return nullptr;
}

bool TritonGraphBackend::bakeConsolidatedArgTableIntoCapture(GraphSegment& seg, void* stream) {
  CompiledSegment* compiledSeg = findCompiledSegmentForReplay(seg);
  if (compiledSeg == nullptr || !compiledSeg->useConsolidatedArgTable ||
      compiledSeg->consolidatedArgTableHostPinned == nullptr ||
      compiledSeg->consolidatedArgTableDevice == nullptr || compiledSeg->consolidatedArgTableBytes == 0) {
    return false;
  }
  cudaStream_t cudaStr = (stream != nullptr) ? *static_cast<cudaStream_t*>(stream) : nullptr;
  if (!DebugHelper::streamIsBeingCaptured(&cudaStr))
    THROW_EXCEPTION("bakeConsolidatedArgTableIntoCapture requires an active capture");
  // Records the copy node and hands the pinned table to the captured graph.
  copyConsolidatedArgTableToDevice(seg, stream);
  // Every kernel row is an interior view of that one captured block.
  for (auto& subKernel : compiledSeg->subKernels)
    if (subKernel.useIndirectArgs) subKernel.cachedArgTableCaptureOwned = true;
  compiledSeg->argTableBakedInCapture = true;
  DSP_DIAG(EXECUTE, "TritonGraphBackend: consolidated arg table baked once into whole-segment capture "
           "seg[%d-%d] (%zu bytes, %zu kernels without per-kernel copy nodes)",
           seg.def.startSlot, seg.def.endSlot, compiledSeg->consolidatedArgTableBytes,
           compiledSeg->subKernels.size());
  return true;
}

void TritonGraphBackend::endBakedArgTableCapture(GraphSegment& seg) {
  if (CompiledSegment* compiledSeg = findCompiledSegmentForReplay(seg))
    compiledSeg->argTableBakedInCapture = false;
}

void TritonGraphBackend::copyConsolidatedArgTableToDevice(GraphSegment& seg, void* stream) {
  // Dereference void* → cudaStream_t (stream is a pointer-to-cudaStream_t)
  cudaStream_t cudaStr = (stream != nullptr) ? *static_cast<cudaStream_t*>(stream) : nullptr;
  CompiledSegment* compiledSeg = findCompiledSegmentForReplay(seg);
  // No compiled segment - nothing to copy
  if (compiledSeg == nullptr) return;

  // Do consolidated H2D copy if available
  if (compiledSeg->useConsolidatedArgTable &&
      compiledSeg->consolidatedArgTableHostPinned &&
      compiledSeg->consolidatedArgTableDevice &&
      compiledSeg->consolidatedArgTableBytes > 0) {

    auto memcpyErr = cudaMemcpyAsync(
        compiledSeg->consolidatedArgTableDevice,
        compiledSeg->consolidatedArgTableHostPinned,
        compiledSeg->consolidatedArgTableBytes,
        cudaMemcpyHostToDevice,
        cudaStr);
    
    if (memcpyErr != cudaSuccess) {
      DSP_DIAG(MEMORY, "TritonGraphBackend: consolidated arg table H2D failed (%zu bytes): %s",
                compiledSeg->consolidatedArgTableBytes, cudaGetErrorString(memcpyErr));
      THROW_EXCEPTION("Triton consolidated argument submission failed");
    } else {
      bool copyCapturing = false;
      if (DebugHelper::queryStreamCapture(cudaStr, &copyCapturing) != cudaSuccess)
        THROW_EXCEPTION("Triton consolidated submission capture query failed");
      if (!copyCapturing && !compiledSeg->subKernels.empty())
        recordSegmentArgumentSubmissionAfterCaptureCheck(*compiledSeg, reinterpret_cast<void*>(cudaStr));
      size_t aliasCount = 0;
      if (DSP_DIAG_ENABLED(VERIFY)) {
        for (auto& kernel : compiledSeg->subKernels) aliasCount += kernel.aliasBindings.size();
      }
      DSP_DIAG(VERIFY, "TRITON_CONSOLIDATED_SUBMISSION: seg[%d-%d] bytes=%zu aliases=%zu",
               seg.def.startSlot, seg.def.endSlot, compiledSeg->consolidatedArgTableBytes, aliasCount);
      DSP_DIAG(EXECUTE, "TritonGraphBackend: consolidated arg table H2D: 1 copy of %zu bytes "
                   "(replaces %d per-kernel copies) for seg[%d-%d]",
                   compiledSeg->consolidatedArgTableBytes,
                   static_cast<int>(compiledSeg->subKernels.size()),
                   seg.def.startSlot, seg.def.endSlot);
      // Same capture-ownership contract as the per-kernel arg table: once a
      // capture bakes this pinned block as an H2D source, the replay handle
      // owns destruction; pool bookkeeping is dropped and teardown must skip.
      if (!compiledSeg->consolidatedArgTableCaptureOwned) {
        cudaStream_t consolStreamCopy = cudaStr;
        if (DebugHelper::streamIsBeingCaptured(&consolStreamCopy)) {
          tl_capturedHostPtrs.push_back(compiledSeg->consolidatedArgTableHostPinned);
          sd::memory::CudaMemoryPool::getInstance().relinquishPinnedHost(
              compiledSeg->consolidatedArgTableHostPinned);
          compiledSeg->consolidatedArgTableCaptureOwned = true;
          DSP_DIAG(EXECUTE, "TritonGraphBackend: consolidated arg table pinned %p baked into "
                   "capture for seg[%d-%d] — ownership -> captured graph",
                   compiledSeg->consolidatedArgTableHostPinned,
                   seg.def.startSlot, seg.def.endSlot);
        }
      }
    }
  }
}

}  // namespace graph
}  // namespace sd

#endif // HAVE_TRITON
