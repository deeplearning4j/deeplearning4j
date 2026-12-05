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

#ifdef SD_TPU

#include <graph/tpu/TpuGraphBackend.h>
#include <system/common.h>

#include <graph/DspDiagnostics.h>
#include <graph/GraphBackendCommon.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/tpu/StableHloKernelExprEmitter.h>
#include <graph/tpu/PjrtClientManager.h>
#include <graph/tpu/StableHloGraphLowering.h>
#include <graph/tpu/TpuReplayHandle.h>
#include <execution/KernelStatusRecord.h>
#include <execution/LaunchContext.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <atomic>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace sd {
namespace graph {
namespace {

int resolveSegmentDevice(NativeSlot* slots, int start, int end,
                         int defaultDevice) {
  int selected = -1;
  for (int i = start; i <= end; ++i) {
    const int requested = slots[i].targetDeviceId;
    if (requested < 0) continue;
    if (selected >= 0 && selected != requested) return -2;
    selected = requested;
  }
  return selected < 0 ? defaultDevice : selected;
}

}  // namespace

// Construction registers the lane's tables: kEngineStableHlo registers lazily
// (ensureStableHloLaneTables, StableHloKernelExprEmitter.h), and the planner's
// engine-keyed segment admission reads the registry through kernelLaneEngine().
TpuGraphBackend::TpuGraphBackend() { ensureStableHloLaneTables(); }

TpuGraphBackend& TpuGraphBackend::getInstance() {
  // Published only after the constructor returns: a constructor that throws (registerErasedLaneTables refusing an
  // incomplete or conflicting table) leaves it null and the next call constructs again. std::call_once's retry after a
  // throw is not relied on (libstdc++ PR 66146). The fast path is one acquire load; the lock is held across the
  // construction.
  static std::atomic<TpuGraphBackend*> instance{nullptr};
  TpuGraphBackend* current = instance.load(std::memory_order_acquire);
  if (current != nullptr) return *current;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  current = instance.load(std::memory_order_relaxed);
  if (current == nullptr) {
    current = new TpuGraphBackend();
    instance.store(current, std::memory_order_release);
  }
  return *current;
}

bool TpuGraphBackend::isAvailable() const {
  auto& manager = PjrtClientManager::getInstance();
  if (!manager.isAvailable()) {
    DSP_DIAG(BACKEND, "TpuGraphBackend: PJRT unavailable: %s",
             manager.getLastError().c_str());
    return false;
  }
  // The execution target is a TPU platform or, when the PJRT CPU oracle option selected one, the CPU
  // client that plugin created (ADR 0072). A CPU client nothing selected is rejected here as before:
  // the verdict names the platform and what would make it a target.
  if (!manager.isExecutionTarget()) {
    DSP_DIAG(BACKEND, "TpuGraphBackend: rejecting PJRT platform '%s': %s",
             manager.getPlatformName().c_str(), manager.describeTarget().c_str());
    return false;
  }
  return manager.getDeviceCount() > 0;
}

bool TpuGraphBackend::isResolvable(const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_TPU ||
         request.executionMode == GraphExecutionMode::GEM_AUTO;
}

int TpuGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_TPU ? 1000 : 400;
}

GraphBackendPlanningPolicy TpuGraphBackend::planningPolicy(
    const GraphBackendRequest& request) const {
  auto policy = GraphBackend::planningPolicy(request);
  policy.artifactKind = GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE;
  policy.requiresShapePrePass = true;
  policy.requiresSuccessfulShapePrePass = true;
  policy.precompileBeforeFirstExecution = true;
  policy.allowsShapeOnlyWarmup = true;
  policy.requiresCapabilityPartitioning = true;
  policy.requiresCompleteLowering =
      request.executionMode == GraphExecutionMode::GEM_TPU;
  return policy;
}

const char* TpuGraphBackend::kernelLaneEngine() const { return kernelspec::kEngineStableHlo; }

// GraphBackend.h's slotDeviceProfile default answers from
// kernelspec::findDeviceProfile(kernelLaneEngine(), slot.targetDeviceId,
// profile) against the per-device profiles PjrtClientManager::initialize
// registers (kernelspec::registerDeviceProfile); its canFuseSegment /
// segmentRejection defaults answer from kernelLaneSegmentRejection over that
// same device profile and this lane's registered tables.

void TpuGraphBackend::auditRange(NativeSlot* slots, int start, int end,
                                 bool compiled, const std::string& reason) {
  lastAudit_.clear();
  if (slots == nullptr || end < start) return;
  lastAudit_.reserve(static_cast<size_t>(end - start + 1));
  for (int i = start; i <= end; ++i) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName;
    entry.wasCompiled = compiled;
    entry.reason = reason;
    lastAudit_.push_back(entry);
  }
}

bool TpuGraphBackend::compileSegment(
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    LongType shapeKey, int totalSlots,
    int* requestedOutputSlotIndices, int numRequestedOutputs) {
  return compileInternal(true, seg, slots, externalInputs, numExternalInputs,
                         outputSlots, totalOutputSlots, shapeKey, totalSlots,
                         requestedOutputSlotIndices, numRequestedOutputs);
}

bool TpuGraphBackend::compileSegment(
    const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    LongType shapeKey, int totalSlots,
    int* requestedOutputSlotIndices, int numRequestedOutputs) {
  return compileInternal(request.runtimeCompilationAllowed, seg, slots,
                         externalInputs, numExternalInputs, outputSlots,
                         totalOutputSlots, shapeKey, totalSlots,
                         requestedOutputSlotIndices, numRequestedOutputs);
}

bool TpuGraphBackend::compileInternal(
    bool runtimeCompilationAllowed, GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    LongType shapeKey, int totalSlots,
    int* requestedOutputSlotIndices, int numRequestedOutputs) {
  std::lock_guard<std::mutex> lock(mutex_);
  const int start = seg.def.startSlot;
  const int end = seg.def.endSlot;
  if (slots == nullptr || start < 0 || end < start || end == std::numeric_limits<int>::max() ||
      totalSlots < 0 || (totalSlots > 0 && end >= totalSlots)) {
    lastAudit_.clear();
    return false;
  }

  if (!runtimeCompilationAllowed) {
    auditRange(slots, start, end, false,
               "runtime compilation disabled and no TPU AOT artifact was supplied");
    return false;
  }
  // The compiler's typed admission must read this invocation's live arrays.
  // The legacy shape-only canResolveSegment overload has no external-input
  // shape records; using it here would reject every such operand before the
  // central live dispatcher in lower() can inspect it.
  if (!isAvailable()) {
    // The target's own words: with the PJRT CPU oracle selected this names the plugin and why it did not
    // become a client; for a TPU host it names why no TPU client exists.
    auditRange(slots, start, end, false,
               "TPU unavailable: " + PjrtClientManager::getInstance().describeTarget());
    return false;
  }

  auto& manager = PjrtClientManager::getInstance();
  const int deviceId = resolveSegmentDevice(
      slots, start, end, manager.getCurrentDevice());
  if (deviceId == -2 || deviceId < 0 || deviceId >= manager.getDeviceCount()) {
    auditRange(slots, start, end, false,
               "segment requests conflicting or unavailable TPU devices");
    return false;
  }

  const uint64_t diagnosticEpoch = DspDiagnostics::getInstance().epoch();
  StableHloLoweringResult program = StableHloGraphLowering::lower(
      slots, start, end, externalInputs, numExternalInputs,
      outputSlots, totalOutputSlots, totalSlots,
      requestedOutputSlotIndices, numRequestedOutputs);
  if (!program.success) {
    auditRange(slots, start, end, false, program.error);
    return false;
  }

  // A shape-keyed plan owns this handle. Replacing it atomically avoids stale
  // READY-state reuse when shape drift recompiles the same segment.
  seg.exec.replayHandle.reset(new TpuReplayHandle(deviceId));
  auto* handle = static_cast<TpuReplayHandle*>(seg.exec.replayHandle.get());
  // The module's results are the boundary outputs and the boundary inputs the segment writes in place
  // (StableHloLoweringResult::writtenInputSources), in kernelspec::wholeSpacePublishOrder's order (moduleResultSources):
  // each written input is downloaded into its input's own array, before any output.
  handle->setProgram(program.program, program.format,
                     program.boundary.inputSourceIndices,
                     program.moduleResultSources(),
                     end - start + 1, diagnosticEpoch,
                     static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(&seg.exec)),
                     start, end, shapeKey);
  // Each boundary buffer crosses PJRT at the element type the module carries
  // for it: a storage view's integer, or the array's own dtype.
  // The RUNTIME_STATE parameters follow the boundary inputs, at their operands' own element types.
  std::vector<DataType> parameterTypes = program.boundaryInputTypes;
  parameterTypes.insert(parameterTypes.end(), program.runtimeInputTypes.begin(), program.runtimeInputTypes.end());
  handle->setBoundaryElementTypes(parameterTypes, program.boundaryOutputTypes);
  handle->setRuntimeMembers(program.runtimeMembers);
  // A boundary input every member of the range reads as a SOURCE_CONSTANT
  // external is immutable for the plan's life, so the handle uploads it once
  // (the OpenVINO lane's inputIsImmutable rule). A slot output (source >= 0)
  // is rewritten every execution, and one reader that wires the source as a
  // variable or placeholder is enough to keep it uploaded every replay.
  std::vector<bool> immutableInputs(program.boundary.inputSourceIndices.size(), false);
  for (size_t i = 0; i < immutableInputs.size(); ++i) {
    const int source = program.boundary.inputSourceIndices[i];
    if (source >= 0) continue;
    // An input the module writes in place is rewritten by every execution, never uploaded once.
    if (std::binary_search(program.writtenInputSources.begin(), program.writtenInputSources.end(), source)) continue;
    bool readAsConstant = false;
    bool readAsMutable = false;
    for (int slot = start; slot <= end; ++slot) {
      const auto& wiring = slots[slot].wiring;
      for (int input = 0; input < wiring.numInputs; ++input) {
        if (wiring.inputSourceIndices[input] != source) continue;
        if (wiring.inputSourceTypes != nullptr && wiring.inputSourceTypes[input] == SOURCE_CONSTANT) {
          readAsConstant = true;
        } else {
          readAsMutable = true;
        }
      }
    }
    immutableInputs[i] = readAsConstant && !readAsMutable;
  }
  handle->setImmutableInputs(immutableInputs);
  if (!handle->beginCapture(nullptr) || !handle->endCapture(nullptr) ||
      !handle->finalize()) {
    // PJRT_Client_Compile is the verifier of the module the emitter wrote (ADR 0072): an admitted segment
    // it refuses is an emitter defect, reported with the module it refused and the diagnostic. The module
    // rides on the first slot's reason only -- describeRejectedLowering joins every slot's reason, and
    // one copy per slot would bury the diagnostic -- and a forced TPU mode throws that text.
    const std::string diagnostic = manager.getLastError();
    auditRange(slots, start, end, false,
               "PJRT StableHLO compilation failed: " + diagnostic + " (the rejected module is reported on slot " +
                   std::to_string(start) + ")");
    if (!lastAudit_.empty()) {
      lastAudit_.front().reason =
          "PJRT StableHLO compilation failed: " +
          PjrtClientManager::describeRejectedProgram(diagnostic, program.program, program.format);
    }
    DSP_DIAG(COMPILE, "TpuGraphBackend: admitted segment [%d-%d] failed: %s", start, end, diagnostic.c_str());
    seg.exec.replayHandle.reset();
    return false;
  }

  seg.exec.cachedShapeKey = shapeKey;
  auditRange(slots, start, end, true, "");
  DSP_DIAG(COMPILE,
           "TpuGraphBackend: compiled inclusive segment [%d,%d] device=%d "
           "shapeKey=0x%llx inputs=%d outputs=%d",
           start, end, deviceId, static_cast<unsigned long long>(shapeKey),
           static_cast<int>(program.boundary.inputSourceIndices.size()),
           static_cast<int>(program.boundary.outputSlotIndices.size()));
  return true;
}

Status TpuGraphBackend::executeSegment(
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    void* stream) {
  auto fail = [&](const std::string& reason) {
    const std::string message =
        reason + " [TPU segment " + std::to_string(seg.def.startSlot) + "-" +
        std::to_string(seg.def.endSlot) + ", status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  };
  if (!seg.exec.replayHandle || !seg.exec.replayHandle->isReady() ||
      std::string(seg.exec.replayHandle->backendName()) != "TPU (PJRT)") {
    return fail("TPU replay handle is absent, not ready, or owned by another backend");
  }
  auto* handle = static_cast<TpuReplayHandle*>(seg.exec.replayHandle.get());

  std::vector<NDArray*> inputs;
  inputs.reserve(handle->inputSourceIndices().size());
  for (int source : handle->inputSourceIndices()) {
    NDArray* array = planSourceArray(source, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (array == nullptr) {
      return fail("TPU boundary input resolved to null: source=" +
                  std::to_string(source));
    }
    inputs.push_back(array);
  }
  // This execution's RUNTIME_STATE parameters, after the boundary inputs: live IArgs and staged generator copies
  // (RuntimeStateStaging), published only once the replay below succeeded.
  StableHloRuntimeInputs runtime;
  const std::string staged = runtime.stage(handle->runtimeMembers(), slots);
  if (!staged.empty()) return fail("TPU runtime-state staging failed: " + staged);
  inputs.insert(inputs.end(), runtime.arrays().begin(), runtime.arrays().end());

  std::vector<NDArray*> outputs;
  outputs.reserve(handle->outputSlotIndices().size());
  // The kernel status words of a member that claims the record: the module's last result
  // (StableHloLoweringResult::statusRecordResult), downloaded into words of this execution's own.
  std::vector<LongType> statusShape{static_cast<LongType>(KERNEL_STATUS_WORDS)};
  std::optional<NDArray> statusWords;
  for (int outputIndex : handle->outputSlotIndices()) {
    if (outputIndex == kStableHloStatusRecordSource) {
      if (statusWords) return fail("TPU module names the kernel status record result twice");
      statusWords.emplace('c', statusShape, DataType::INT32, LaunchContext::defaultContext());
      outputs.push_back(&*statusWords);
      continue;
    }
    // A module result is an output slot, or an input the module wrote in place (a source < 0 is an external input).
    NDArray* array = planSourceArray(outputIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (array == nullptr) {
      return fail("TPU boundary output is unavailable: source=" +
                  std::to_string(outputIndex) + ", totalOutputSlots=" +
                  std::to_string(totalOutputSlots));
    }
    outputs.push_back(array);
  }

  handle->bindArrays(inputs.empty() ? nullptr : inputs.data(),
                     static_cast<int>(inputs.size()),
                     outputs.empty() ? nullptr : outputs.data(),
                     static_cast<int>(outputs.size()));
  if (!handle->replay(stream)) {
    const std::string runtimeError =
        PjrtClientManager::getInstance().getLastError();
    return fail(runtimeError.empty()
                    ? "TPU PJRT replay returned false without runtime detail"
                    : "TPU PJRT replay failed: " + runtimeError);
  }
  // A request the module refused (a KV window, an index) and claimed the record for: the readback above returned, so
  // the host holds the words and the call fails here, before the runtime state is published, with the producer named
  // in the text CPU throws (describeKernelStatus). No later consumer is left a record to read.
  if (statusWords) {
    const KernelStatusReport report = decodeKernelStatus(statusWords->bufferAsT<int32_t>());
    if (report.code != KERNEL_STATUS_OK) return fail(describeKernelStatus(report));
  }
  runtime.commit();
  return Status::OK;
}

void TpuGraphBackend::invalidateCache() {
  std::lock_guard<std::mutex> lock(mutex_);
  PjrtClientManager::getInstance().invalidateCompilationCache();
  lastAudit_.clear();
}

std::vector<CompilationAuditEntry>
TpuGraphBackend::getLastCompilationAudit() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return lastAudit_;
}

}  // namespace graph
}  // namespace sd

#endif  // SD_TPU
