/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/LaunchContext.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanKernelEmitterCatalog.h>
#include <graph/vulkan/VulkanReplayHandle.h>
#include <graph/vulkan/VulkanSegmentRecorder.h>
#include <ops/declarable/OpRegistrator.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace sd {
namespace graph {
namespace {

template <typename T>
T* copyArguments(const std::vector<T>& source) {
  if (source.empty()) return nullptr;
  auto* result = new T[source.size()];
  std::copy(source.begin(), source.end(), result);
  return result;
}

bool* copyBoolArguments(const std::vector<bool>& source) {
  if (source.empty()) return nullptr;
  auto* result = new bool[source.size()];
  for (size_t index = 0; index < source.size(); ++index) {
    result[index] = source[index];
  }
  return result;
}

// Eager descriptor passes replayed by the calling thread (one per op call,
// whatever its chunk count). Thread-local because an eager op records and
// submits on its caller's thread, so a caller can count exactly its own passes.
thread_local uint64_t tlsEagerReplayCount = 0;

void setError(std::string* target, const std::string& message) {
  if (target != nullptr) *target = message;
}

// Why a device has no usable context: suspended, lost, or failed to initialize.
std::string unusableDeviceContextReason(int deviceId, const VulkanDeviceContext* context) {
  if (VulkanDeviceContext::isSuspended()) {
    return "Vulkan eager execution on device " + std::to_string(deviceId) +
           ": the Vulkan backend is suspended (vulkanSuspend); call vulkanResume() first";
  }
  if (context != nullptr && context->isLost()) {
    return "Vulkan eager execution on device " + std::to_string(deviceId) +
           ": the device was lost (VK_ERROR_DEVICE_LOST); call vulkanResume() to recover "
           "the backend";
  }
  return "Vulkan eager execution has no usable device context for device " +
         std::to_string(deviceId);
}

void publishUnreportedError(Status status, const std::string& message) {
  if (status == Status::OK || message.empty()) return;
  if (!LaunchContext::isInitialized()) return;
  LaunchContext::defaultContext()->errorReference()->setErrorMessage(
      "Vulkan eager execution failed: " + message);
}

std::string describeSlot(const NativeSlot& slot) {
  if (slot.legacy.legacyOpType != LEGACY_NOT_SET) {
    return "op '" + slot.ident.opName + "' (legacyType=" +
           std::to_string(slot.legacy.legacyOpType) +
           " opNum=" + std::to_string(slot.legacy.legacyOpNum) + ")";
  }
  return "op '" + slot.ident.opName + "' (descriptorHash=" +
         std::to_string(slot.ident.opHash) + ")";
}

bool outputsAreResolvedAliases(const std::vector<NDArray*>& inputs,
                               const std::vector<NDArray*>& outputs) {
  if (outputs.empty()) return false;

  for (auto* output : outputs) {
    if (output == nullptr || !output->hasValidShapeInfo() ||
        output->dataBuffer() == nullptr) {
      return false;
    }

    bool aliasesInput = false;
    for (auto* input : inputs) {
      if (input != nullptr && input->dataBuffer() == output->dataBuffer()) {
        aliasesInput = true;
        break;
      }
    }
    if (!aliasesInput) return false;
  }

  return true;
}

void copyContextArguments(Context& context, NativeSlot& slot) {
  const auto* iArgs = context.getIArguments();
  const auto* tArgs = context.getTArguments();
  const auto* bArgs = context.getBArguments();
  const auto* dArgs = context.getDArguments();
  const auto* sArgs = context.getSArguments();

  slot.args.numIArgs = iArgs == nullptr ? 0 : static_cast<int>(iArgs->size());
  slot.args.iArgs = iArgs == nullptr ? nullptr : copyArguments(*iArgs);
  slot.args.numTArgs = tArgs == nullptr ? 0 : static_cast<int>(tArgs->size());
  slot.args.tArgs = tArgs == nullptr ? nullptr : copyArguments(*tArgs);
  slot.args.numBArgs = bArgs == nullptr ? 0 : static_cast<int>(bArgs->size());
  slot.args.bArgs = bArgs == nullptr ? nullptr : copyBoolArguments(*bArgs);
  slot.args.numDArgs = dArgs == nullptr ? 0 : static_cast<int>(dArgs->size());
  slot.args.dArgs = dArgs == nullptr ? nullptr : copyArguments(*dArgs);
  slot.args.numSArgs = sArgs == nullptr ? 0 : static_cast<int>(sArgs->size());
  slot.args.sArgs = sArgs == nullptr ? nullptr : copyArguments(*sArgs);
}

}  // namespace

std::vector<VulkanRecordedInputChunk> vulkanRecordedInputChunks(
    const NativeSlot& slot, const VulkanDeviceCaps& caps) {
  const int total = slot.wiring.numInputs;
  const std::vector<VulkanRecordedInputChunk> single{
      VulkanRecordedInputChunk{0, total}};
  const VulkanKernelEmitterInfo* emitter =
      slot.legacy.legacyOpType == LEGACY_NOT_SET
          ? findVulkanKernelEmitter(slot.ident.opHash)
          : nullptr;
  const int64_t group =
      emitter == nullptr
          ? 0
          : static_cast<int64_t>(
                emitter->operandTypeContract.independentInputGroupSize);
  // Every input and output is one storage-buffer binding of the dispatch.
  const int64_t bindingLimit =
      static_cast<int64_t>(vulkanMaxStorageBuffersPerDispatch(caps));
  const int64_t outputBindings =
      slot.wiring.numOutputs > 0 ? slot.wiring.numOutputs : 0;
  if (group <= 0 || total <= 0 || total % group != 0 || bindingLimit <= 0 ||
      static_cast<int64_t>(total) + outputBindings <= bindingLimit) {
    return single;
  }
  // The device cannot bind the whole slot in one dispatch: fill each chunk
  // up to the device limit with whole groups next to the shared outputs.
  const int64_t groups = total / group;
  const int64_t groupsPerChunk = (bindingLimit - outputBindings) / group;
  if (groupsPerChunk < 2) {
    // Fewer than two groups per dispatch would change the descriptor's arity
    // mode (kv_scatter's single pair writes the output, not in place):
    // record as one chunk and let admission reject it against the limit.
    return single;
  }
  const int64_t chunkCount = (groups + groupsPerChunk - 1) / groupsPerChunk;
  std::vector<VulkanRecordedInputChunk> chunks;
  chunks.reserve(static_cast<size_t>(chunkCount));
  int64_t groupOffset = 0;
  for (int64_t chunk = 0; chunk < chunkCount; ++chunk) {
    const int64_t chunkGroups =
        groups / chunkCount + (chunk < groups % chunkCount ? 1 : 0);
    if (chunkGroups < 2) return single;
    chunks.push_back(VulkanRecordedInputChunk{
        static_cast<int>(groupOffset * group),
        static_cast<int>(chunkGroups * group)});
    groupOffset += chunkGroups;
  }
  return chunks;
}

VulkanSlotInputWindow::VulkanSlotInputWindow(
    NativeSlot& slot, const VulkanRecordedInputChunk& chunk)
    : slot_(slot),
      numInputs_(slot.wiring.numInputs),
      inputSourceIndices_(slot.wiring.inputSourceIndices),
      inputSourceTypes_(slot.wiring.inputSourceTypes) {
  slot_.wiring.numInputs = chunk.count;
  // Eager slots carry no source wiring; DSP slots tag each chunk's bindings
  // with the chunk's own sources.
  if (inputSourceIndices_ != nullptr) {
    slot_.wiring.inputSourceIndices = inputSourceIndices_ + chunk.offset;
  }
  if (inputSourceTypes_ != nullptr) {
    slot_.wiring.inputSourceTypes = inputSourceTypes_ + chunk.offset;
  }
}

VulkanSlotInputWindow::~VulkanSlotInputWindow() {
  slot_.wiring.numInputs = numInputs_;
  slot_.wiring.inputSourceIndices = inputSourceIndices_;
  slot_.wiring.inputSourceTypes = inputSourceTypes_;
}

namespace {

Status recordAndExecuteSlot(NativeSlot& slot, Context& context,
                            VulkanExecutionStream& stream,
                            VulkanDeviceContext& deviceContext,
                            RandomGenerator* randomState,
                            const GraphCompilationPolicy& compilationPolicy,
                            std::string* errorMessage) {
  auto& inputs = context.fastpath_in();
  auto& outputs = context.fastpath_out();
  NDArray** inputData = inputs.data();
  NDArray** outputData = outputs.data();

  // Every message names the op so a failure is attributable from the surefire
  // output alone.
  const std::string opLabel = describeSlot(slot);
  // One chunk unless the slot's bindings exceed the device's storage-buffer
  // descriptor limit; each chunk is admitted and recorded as the same
  // descriptor over its slice of the inputs, and the window restores the
  // caller's wiring however this function exits.
  const std::vector<VulkanRecordedInputChunk> chunks =
      vulkanRecordedInputChunks(slot, deviceContext.caps());
  for (const VulkanRecordedInputChunk& chunk : chunks) {
    VulkanSlotInputWindow window(slot, chunk);
    std::string rejectReason;
    if (!VulkanSegmentRecorder::opIsRecordable(
            slot, inputData + chunk.offset, chunk.count, outputData,
            slot.wiring.numOutputs, deviceContext.caps(), &rejectReason)) {
      setError(errorMessage,
               "Vulkan eager metadata is not recordable for these operands: " +
                   (rejectReason.empty() ? opLabel : rejectReason));
      return Status::VALIDATION;
    }
  }

  // Every output empty: nothing to compute, exactly CUDA's early return for a
  // zero-length launch (the op bodies' `if (output->isEmpty()) return OK`).
  // Admission above already accepted the slot (opIsRecordable treats an
  // all-empty output set as a deliberate no-op), so no capture is opened.
  if (VulkanSegmentRecorder::allOutputsEmpty(outputData,
                                             slot.wiring.numOutputs)) {
    return Status::OK;
  }

  try {
    VulkanExecutionStreamGuard streamGuard(&stream);
    // Shared so a successful replay can hand the handle (command pool,
    // recorder descriptors, workspace) to the stream's completion path below.
    auto handle = std::make_shared<VulkanReplayHandle>(stream.deviceId());
    if (!handle->beginCapture(&stream)) {
      setError(errorMessage, "Vulkan eager command capture could not begin for " +
                                 opLabel + ": " +
                                 handle->lastReplayFailureReason());
      return Status::KERNEL_FAILURE;
    }

    auto recorder = std::make_unique<VulkanSegmentRecorder>(handle.get(), compilationPolicy);
    for (const VulkanRecordedInputChunk& chunk : chunks) {
      VulkanSlotInputWindow window(slot, chunk);
      if (!recorder->recordOp(slot, inputData + chunk.offset, chunk.count,
                              outputData, slot.wiring.numOutputs,
                              randomState)) {
        setError(errorMessage,
                 "Vulkan eager recording or finalization failed: recordOp "
                 "failed: " +
                     (recorder->lastRecordFailureReason().empty()
                          ? opLabel
                          : recorder->lastRecordFailureReason()));
        return Status::KERNEL_FAILURE;
      }
    }
    if (handle->getNumDispatches() <= 0 && recorder->deliberateNoOpCount() <= 0) {
      setError(errorMessage,
               "Vulkan eager recording or finalization failed: recordOp "
               "produced zero dispatches for " + opLabel);
      return Status::KERNEL_FAILURE;
    }
    if (!handle->endCapture(&stream)) {
      setError(errorMessage,
               "Vulkan eager recording or finalization failed: endCapture "
               "failed for " + opLabel + ": " +
                   handle->lastReplayFailureReason());
      return Status::KERNEL_FAILURE;
    }
    if (!handle->finalize()) {
      setError(errorMessage,
               "Vulkan eager recording or finalization failed: finalize "
               "failed for " + opLabel + ": " +
                   handle->lastReplayFailureReason());
      return Status::KERNEL_FAILURE;
    }
    if (!recorder->prepareReplayInputs(&stream)) {
      setError(errorMessage,
               "Vulkan eager recording or finalization failed: "
               "prepareReplayInputs failed for " + opLabel + ": " +
                   recorder->lastPrepareReplayInputsFailureReason());
      return Status::KERNEL_FAILURE;
    }

    handle->setRecorder(std::move(recorder));
    if (!handle->replay(&stream)) {
      setError(errorMessage, "Vulkan eager command submission failed for " +
                                 opLabel + ": " +
                                 handle->lastReplayFailureReason());
      return Status::KERNEL_FAILURE;
    }

    handle->getRecorder()->markReplayOutputs();
    ++tlsEagerReplayCount;

    // CUDA kernel launch semantics: an eager op enqueues and returns. The
    // handle's command buffer, descriptors and workspace are released when the
    // stream retires its replay (stream-ordered, like cudaFreeAsync) instead of
    // by a destructor host wait, which flushed the open deferred step batch
    // and blocked once per eager op. When the stream has nothing in flight
    // the replay already completed and `handle` is released right here.
    std::function<void()> release = [retired = handle]() mutable {
      retired->forgetRetiredReplay();
      retired.reset();
    };
    (void)stream.releaseAfterQueuedWork(release);
    // Device status words (scatter checkIndices=true): read back once the op
    // ran -- CUDA's host readback of helpers::checkIndices -- and raise the
    // op's own error. Only ops that asked for the check register one, so no
    // other op pays the wait. `handle` (still held here) keeps the scratch
    // alive for the copy.
    VulkanSegmentRecorder* finished = handle->getRecorder();
    if (finished != nullptr && finished->hasReplayStatusChecks() &&
        !finished->checkReplayStatus(&stream)) {
      setError(errorMessage, finished->lastReplayStatusFailure());
      return Status::VALIDATION;
    }
  } catch (const std::exception& error) {
    setError(errorMessage, "Vulkan eager execution threw for " + opLabel +
                               ": " + error.what());
    return Status::KERNEL_FAILURE;
  }
  return Status::OK;
}

}  // namespace

uint64_t VulkanEagerExecutor::callingThreadReplayCount() {
  return tlsEagerReplayCount;
}

Status VulkanEagerExecutor::execute(LongType descriptorHash, Context& context,
                                    const GraphCompilationPolicy& compilationPolicy,
                                    std::string* errorMessage) {
  // Callers without an error sink (DeclarableOp::execute, DSP slot dispatch)
  // still need the reason: publish it to the launch context error reference.
  std::string unreportedError;
  const bool publishError = errorMessage == nullptr;
  if (publishError) errorMessage = &unreportedError;
  const Status status = [&]() -> Status {
    auto* launchContext = context.launchContext();
    if (launchContext == nullptr) {
      setError(errorMessage, "Vulkan eager execution has no launch context");
      return Status::KERNEL_FAILURE;
    }

    const int deviceId = launchContext->getDeviceID();
    void* contextOwnedStream = vulkanExecutionStream(launchContext);
    VulkanExecutionStream* stream = nullptr;
    if (contextOwnedStream != nullptr) {
      stream = VulkanExecutionStream::fromOpaque(contextOwnedStream, false);
      if (stream == nullptr || !stream->isActive() ||
          stream->deviceId() != deviceId) {
        setError(errorMessage,
                 "Vulkan eager execution received an invalid context-owned stream");
        return Status::KERNEL_FAILURE;
      }
    } else {
      stream = VulkanExecutionStream::defaultExecution(deviceId);
      if (stream == nullptr || !stream->isActive() ||
          stream->deviceId() != deviceId) {
        setError(errorMessage,
                 "Vulkan eager execution could not resolve the exact-device default stream");
        return Status::KERNEL_FAILURE;
      }
    }

    return execute(descriptorHash, context, *stream, compilationPolicy,
                   errorMessage);
  }();
  if (publishError) publishUnreportedError(status, unreportedError);
  return status;
}

Status VulkanEagerExecutor::execute(LongType descriptorHash, Context& context,
                                    VulkanExecutionStream& stream,
                                    const GraphCompilationPolicy& compilationPolicy,
                                    std::string* errorMessage) {
  // Callers without an error sink (DeclarableOp::execute, DSP slot dispatch)
  // still need the reason: publish it to the launch context error reference.
  std::string unreportedError;
  const bool publishError = errorMessage == nullptr;
  if (publishError) errorMessage = &unreportedError;
  const Status status = [&]() -> Status {
    if (!stream.isActive()) {
      setError(errorMessage, "Vulkan eager execution received an inactive stream");
      return Status::KERNEL_FAILURE;
    }

    auto* deviceContext = VulkanDeviceContext::getContext(stream.deviceId());
    if (deviceContext == nullptr || deviceContext->isLost()) {
      setError(errorMessage, unusableDeviceContextReason(stream.deviceId(), deviceContext));
      return Status::KERNEL_FAILURE;
    }

    auto* op = ops::OpRegistrator::getInstance().getOperation(descriptorHash);
    if (op == nullptr || op->getOpDescriptor() == nullptr) {
      setError(errorMessage,
               "Vulkan eager execution could not resolve descriptor hash " +
                   std::to_string(descriptorHash));
      return Status::VALIDATION;
    }

    // RNG control is host metadata, not a tensor-math fallback. The generic bodies
    // read/write the active generator (and publish its scalar seed result); they must
    // run live at each plan execution rather than recording a frozen device recipe.
    const auto* opName = op->getOpName();
    if (opName != nullptr && (*opName == "set_seed" || *opName == "get_seed")) {
      try {
        return op->validateAndExecute(context);
      } catch (const std::exception& error) {
        setError(errorMessage, std::string("Vulkan RNG control failed: ") + error.what());
        return Status::KERNEL_FAILURE;
      }
    }

    auto& inputs = context.fastpath_in();
    auto& outputs = context.fastpath_out();

    // View and identity operations are metadata-only when the framework has
    // installed outputs that share their source buffers. Dispatching a writing
    // kernel against those aliases would corrupt unread input elements. CUDA and
    // the generic op bodies treat this state as complete; Vulkan follows the same
    // descriptor-trait contract, and replay records only downstream device work.
    if (op->getOpDescriptor()->hasAnyTrait(
            sd::ops::OP_TRAIT_VIEW_PRODUCING | sd::ops::OP_TRAIT_IDENTITY) &&
        outputsAreResolvedAliases(inputs, outputs)) {
      return Status::OK;
    }

    // Host-orchestrated control loops (e.g. autoregressive_decode) drive a
    // variable number of backend-owned plan replays with per-step,
    // data-dependent host branching (sampled-token readback, stop-sequence
    // matching). That control flow cannot be expressed as a single bounded
    // Vulkan catalog/SPIR-V recipe, so these ops opt out of the catalog
    // entirely via OP_TRAIT_NATIVE_HOST_LOOP and run their own
    // validateAndExecute() body directly - the same body CPU/CUDA builds
    // call for every op. Vulkan-specific work inside that body (plan replay,
    // KV scatter, embedding gather, ...) still goes through the regular
    // Vulkan-owned primitives (NativeDynamicShapePlan, helpers/vulkan/*); only
    // the top-level dispatch bypasses the per-op catalog requirement.
    if (op->getOpDescriptor()->hasAnyTrait(sd::ops::OP_TRAIT_NATIVE_HOST_LOOP)) {
      // validateAndExecute() runs the same generic op body CPU/CUDA call for
      // every op; on those backends DeclarableOp::execute() wraps that call in
      // its own try/catch so a REQUIRE_TRUE/THROW_EXCEPTION diagnostic reaches
      // the caller. Vulkan's execCustomOp2 reaches this bypass directly
      // (it never goes through DeclarableOp::execute()), so without an
      // equivalent catch here the exception's message never reaches the local
      // errorMessage out-param: execCustomOp2 sees status != OK with an empty
      // errorMessage and overwrites whatever safeSetErrorContext() already
      // published with its generic "...without a diagnostic" fallback. Catch
      // and publish the real message here, mirroring recordAndExecuteSlot()'s
      // established pattern below.
      try {
        // Clear any diagnostic left behind by an earlier, unrelated stage on
        // this thread (e.g. shape pre-pass/slot-recording work earlier in this
        // same execCustomOp2 call, or a prior op's exec that published onto
        // this device's ErrorReference but was otherwise non-fatal). Without
        // this, a non-OK status returned below with no fresh publish would
        // have us surface that leftover message as if it were this op's own
        // cause. This mirrors clearLastError()'s own reset (setErrorCode(0) +
        // setErrorMessage("")) - the same idiom CPU/CUDA rely on implicitly,
        // since the Java-side exec wrapper calls clearLastError() before every
        // native dispatch and DeclarableOp::execute() never outlives that
        // single dispatch on those backends.
        LaunchContext::defaultContext()->errorReference()->setErrorCode(0);
        LaunchContext::defaultContext()->errorReference()->setErrorMessage("");
        const Status hostLoopStatus = op->validateAndExecute(context);
        if (hostLoopStatus != Status::OK) {
          // validateAndExecute() can also signal failure by RETURNING a
          // non-OK status directly, with no exception thrown (e.g. a
          // REQUIRE_TRUE/safeSetErrorContext path deeper in the op body that
          // already published a diagnostic onto this device's ErrorReference
          // instead of throwing). The catch block above only helps when an
          // exception is actually thrown; without this, errorMessage stays
          // empty here and execCustomOp2 loses the real diagnostic to its
          // generic "...without a diagnostic" fallback. Pull whatever was
          // already published first, matching DeclarableOp::execute()'s
          // CPU/CUDA behavior of never losing a REQUIRE_TRUE message to a
          // status-only check.
          const char* published =
              LaunchContext::defaultContext()->errorReference()->errorMessage();
          std::string message;
          if (published != nullptr && published[0] != '\0') {
            message = published;
          } else {
            message = "op '";
            message += op->getOpName() != nullptr ? *op->getOpName()
                                                   : std::string("<unnamed>");
            message += "' returned status " +
                       std::to_string(static_cast<int>(hostLoopStatus));
          }
          setError(errorMessage, message);
        }
        return hostLoopStatus;
      } catch (const std::exception& error) {
        std::string message = "Vulkan eager execution (native host loop) threw for '";
        message += op->getOpName() != nullptr ? *op->getOpName() : std::string("<unnamed>");
        message += "': ";
        message += error.what();
        setError(errorMessage, message);
        return Status::KERNEL_FAILURE;
      }
    }

    if (findVulkanKernelEmitter(descriptorHash) == nullptr) {
      std::string message =
          "Vulkan eager execution does not support this descriptor hash: no kernel emitter for op '";
      message += op->getOpName() != nullptr ? *op->getOpName() : std::string("<unnamed>");
      message += "' (descriptor hash=";
      message += std::to_string(descriptorHash);
      message += ")";
      setError(errorMessage, message);
      return Status::VALIDATION;
    }

    NativeSlot slot;
    slot.ident.opHash = descriptorHash;
    slot.ident.op = op;
    if (op->getOpName() != nullptr) slot.ident.opName = *op->getOpName();
    slot.opTraits_ = op->getOpDescriptor()->getTraits64();
    slot.targetDeviceId = stream.deviceId();
    slot.wiring.numInputs = static_cast<int>(inputs.size());
    slot.wiring.numOutputs = static_cast<int>(outputs.size());
    slot.flags.structuralIArgCount =
        op->getOpDescriptor()->getNumberOfStructuralIArgs();

    copyContextArguments(context, slot);
    slot.resolveArgumentGatedRandomState();
    // The context generator is the framework RNG of this call (Java copies
    // Nd4j.getRandom()'s states in and back out). The recorder binds it only
    // for slots whose dispatch roles draw random numbers (vulkanDispatchRoles:
    // dot_product_attention_v2 under dropout); the replay advances it exactly
    // as the CPU/CUDA op body does.
    return recordAndExecuteSlot(slot, context, stream, *deviceContext,
                                &context.randomGenerator(), compilationPolicy,
                                errorMessage);
  }();
  if (publishError) publishUnreportedError(status, unreportedError);
  return status;
}

Status VulkanEagerExecutor::execute(VulkanLegacyOpFamily family, int opNum,
                                    Context& context,
                                    VulkanExecutionStream& stream,
                                    RandomGenerator* randomState,
                                    const GraphCompilationPolicy& compilationPolicy,
                                    std::string* errorMessage) {
  // Callers without an error sink (DeclarableOp::execute, DSP slot dispatch)
  // still need the reason: publish it to the launch context error reference.
  std::string unreportedError;
  const bool publishError = errorMessage == nullptr;
  if (publishError) errorMessage = &unreportedError;
  const Status status = [&]() -> Status {
    if (!stream.isActive()) {
      setError(errorMessage, "Vulkan eager execution received an inactive stream");
      return Status::KERNEL_FAILURE;
    }

    auto* deviceContext = VulkanDeviceContext::getContext(stream.deviceId());
    if (deviceContext == nullptr || deviceContext->isLost()) {
      setError(errorMessage, unusableDeviceContextReason(stream.deviceId(), deviceContext));
      return Status::KERNEL_FAILURE;
    }

    const auto* opInfo = VulkanLegacyOpCatalog::lookup(family, opNum);
    const auto* emitter = findVulkanLegacyKernelEmitter(family, opNum);
    const auto legacyTypeCode = vulkanLegacyTypeCode(family);
    if (opInfo == nullptr || emitter == nullptr || !legacyTypeCode.has_value()) {
      setError(errorMessage,
               "Vulkan eager execution does not support this typed legacy identity");
      return Status::VALIDATION;
    }

    auto& inputs = context.fastpath_in();
    auto& outputs = context.fastpath_out();

    NativeSlot slot;
    slot.ident.opHash = 0;
    slot.ident.op = nullptr;
    slot.ident.opName = opInfo->diagnosticName();
    slot.legacy.legacyOpType = *legacyTypeCode;
    slot.legacy.legacyOpNum = opNum;
    slot.opTraits_ = emitter->traits;
    slot.targetDeviceId = stream.deviceId();
    slot.wiring.numInputs = static_cast<int>(inputs.size());
    slot.wiring.numOutputs = static_cast<int>(outputs.size());
    slot.flags.structuralIArgCount = -1;
    copyContextArguments(context, slot);

    return recordAndExecuteSlot(slot, context, stream, *deviceContext,
                                randomState, compilationPolicy, errorMessage);
  }();
  if (publishError) publishUnreportedError(status, unreportedError);
  return status;
}

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
