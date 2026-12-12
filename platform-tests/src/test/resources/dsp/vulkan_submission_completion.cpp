/* SPDX-License-Identifier: Apache-2.0 */
// Standalone native regression. Compile against the freshly built Vulkan
// artifact; run in its own process so prior tests cannot supply evidence.
#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/vulkan/VulkanDeviceContext.h>
#include <graph/vulkan/VulkanDeviceManager.h>
#include <graph/vulkan/VulkanReplayHandle.h>
#include <graph/vulkan/VulkanSegmentRecorder.h>
#include <ops/declarable/headers/broadcastable.h>

#include <atomic>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

using namespace sd;
using namespace sd::graph;

static void require(bool value, const std::string& detail) {
  if (!value) throw std::runtime_error(detail);
}

struct DeferredWindow {
  VulkanDeviceContext* context;
  bool open = false;
  explicit DeferredWindow(VulkanDeviceContext* source) : context(source) {
    open = context->beginDeferredSubmission();
    require(open, "Requires the production deferred batch/timeline path");
  }
  ~DeferredWindow() { if (open) (void)context->endDeferredSubmission(); }
  VkResult close() {
    open = false;
    return context->endDeferredSubmission();
  }
};

struct Arrays {
  NDArray* left = NDArrayFactory::create<float>('c', {1, 257});
  NDArray* right = NDArrayFactory::create<float>('c', {1, 257});
  NDArray* output = NDArrayFactory::create<float>('c', {1, 257});
  ~Arrays() { delete output; delete right; delete left; }
};

static kernelspec::CentralLaneEvidence evidenceFor(const std::string& artifact) {
  for (const auto& evidence : kernelspec::centralLaneEvidence())
    if (evidence.engine == kernelspec::kEngineVulkan && evidence.artifact == artifact) return evidence;
  throw std::runtime_error("no exact production observation for artifact " + artifact);
}

static bool hasStage(const std::string& artifact, kernelspec::CentralLaneEvidenceStage stage) {
  return (evidenceFor(artifact).stages & static_cast<uint8_t>(stage)) != 0;
}

int main(int argc, char** argv) {
  try {
    auto& devices = VulkanDeviceManager::getInstance();
    require(devices.initialize(), "Requires an actual Vulkan device; zero-device is not a pass");
    const int device = argc > 1 ? std::stoi(argv[1]) : VulkanDeviceManager::currentDeviceId();
    require(devices.setCurrentDevice(device), "Selected Vulkan device is unavailable");
    auto* context = VulkanDeviceContext::getContext(device);
    auto* stream = VulkanExecutionStream::currentOrDefault(device);
    require(context != nullptr && stream != nullptr && stream->isActive(), "No active selected-device stream");
    VulkanExecutionStreamGuard guard(stream);
    require(stream->synchronize(), "Prior work did not complete");

    Arrays arrays;
    float one = 1.f, two = 2.f, zero = 0.f;
    arrays.left->assign(one);
    arrays.right->assign(two);
    arrays.output->assign(zero);
    ops::add op;
    NativeSlot slot;
    slot.ident.op = &op;
    slot.ident.opHash = op.getOpHash();
    slot.ident.opName = *op.getOpName();
    slot.opTraits_ = op.getOpDescriptor()->getTraits64();
    slot.targetDeviceId = device;
    slot.flags.structuralIArgCount = op.getOpDescriptor()->getNumberOfStructuralIArgs();
    slot.wiring.numInputs = 2;
    slot.wiring.numOutputs = 1;
    slot.wiring.inputSourceIndices = new int[2]{-1, -2};
    slot.wiring.inputSourceTypes = new int8_t[2]{SOURCE_CONSTANT, SOURCE_CONSTANT};
    slot.wiring.outputSlotIndices = new int[1]{0};
    NDArray* inputs[] = {arrays.left, arrays.right};
    NDArray* outputs[] = {arrays.output};
    const auto described = kernelspec::describeBoundSlot(context->profile(), slot, inputs, 2, outputs, 1);
    VulkanReplayHandle handle(device);
    require(handle.beginCapture(stream), handle.lastReplayFailureReason());
    auto* ownedRecorder = new VulkanSegmentRecorder(&handle, GraphCompilationPolicy::standaloneEagerOp());
    handle.adoptRecorder(ownedRecorder);
    auto& recorder = *ownedRecorder;
    require(recorder.recordOp(described, slot, inputs, 2, outputs, 1, nullptr), recorder.lastRecordFailureReason());
    require(handle.endCapture(stream) && handle.finalize(), handle.lastReplayFailureReason());
    require(recorder.prepareReplayInputs(stream), recorder.lastPrepareReplayInputsFailureReason());
    require(stream->synchronize(), "Operand uploads must complete before fault injection");
    const std::string artifact = recorder.lastRecordedProgramArtifact();
    require(!artifact.empty(), "No successful actual pipeline identity");
    require(hasStage(artifact, kernelspec::CentralLaneEvidenceStage::COMPILED) && !hasStage(artifact, kernelspec::CentralLaneEvidenceStage::EXECUTED),
            "Source generation or compilation cannot attest execution");

    auto rejected = recorder.replaySuccessCallback();
    require(stream->submitExternal(VK_NULL_HANDLE, std::move(rejected)) == 0,
            "Invalid original command must be rejected without invoking success");
    require(!hasStage(artifact, kernelspec::CentralLaneEvidenceStage::EXECUTED),
            "Immediate original rejection fabricated EXECUTED");

    // A reserved callback is not a permanent publication latch. Exercise
    // the REAL replay handle, including its original-submission registration.
    auto reserved = recorder.replaySuccessCallback();
    require(static_cast<bool>(reserved), "An unexecuted artifact must have a success receipt");
    DeferredWindow window(context);
    require(handle.replay(stream), handle.lastReplayFailureReason());
    const uint64_t failedSequence = stream->lastSequence();
    require(failedSequence != 0, "Original replay must actually enter the deferred batch");
    std::atomic<bool> cleaned{false};
    std::function<void()> cleanup = [&]() { cleaned.store(true); };
    require(stream->releaseAfterQueuedWork(cleanup), "Must attach lifetime cleanup to the original pending entry");
    require(context->rejectNextDeferredSubmitForTesting(VK_ERROR_OUT_OF_HOST_MEMORY), "Could not arm non-loss rejection");
    require(window.close() == VK_ERROR_OUT_OF_HOST_MEMORY, "The original batch must be rejected");
    require(!stream->synchronize(), "Rejected original batch cannot synchronize successfully");
    require(!context->isLost(), "This regression MUST NOT use device loss to suppress false evidence");
    require(cleaned.load(), "Failed deferred entry must retire its resource cleanup");
    require(!hasStage(artifact, kernelspec::CentralLaneEvidenceStage::EXECUTED), "Cleanup of a never-submitted batch fabricated EXECUTED");

    // A later unrelated successful sequence can cross the failed sequence
    // number. Neither the marker nor isComplete's threshold proves original
    // execution. Observe the exact artifact again AFTER that later success.
    bool unrelatedCompleted = false;
    const uint64_t marker = stream->enqueueHostCallback([&]() { unrelatedCompleted = true; });
    require(marker > failedSequence && stream->waitThrough(marker) && unrelatedCompleted,
            "Later unrelated queue work must genuinely succeed on the healthy device");
    (void)stream->isComplete(failedSequence);
    require(!hasStage(artifact, kernelspec::CentralLaneEvidenceStage::EXECUTED), "A later successful marker fabricated original-artifact EXECUTED");

    reserved = {};  // destroying a lease also must not publish success
    require(!hasStage(artifact, kernelspec::CentralLaneEvidenceStage::EXECUTED), "Callback destruction fabricated EXECUTED");
    require(recorder.prepareReplayInputs(stream), recorder.lastPrepareReplayInputsFailureReason());
    require(handle.replay(stream), handle.lastReplayFailureReason());
    const uint64_t successfulSequence = stream->lastSequence();
    require(successfulSequence > marker && stream->waitThrough(successfulSequence), "Actual replay retry did not complete");
    require(hasStage(artifact, kernelspec::CentralLaneEvidenceStage::EXECUTED), "Failed first attempt permanently suppressed later real success");
    require(!recorder.replaySuccessCallback(), "Published artifact must not allocate another per-token evidence callback");
    recorder.markReplayOutputs();
    arrays.output->syncToHost();
    require(arrays.output->e<float>(0) == 3.f && arrays.output->e<float>(256) == 3.f,
            "Successful original compute artifact must actually produce the independent add oracle");
    require(stream->synchronize(), "Final original-submission retirement failed");
    std::cout << "PASS original_rejected_cleanup_no_executed=1 later_marker_no_executed=1 actual_retry_executed=1 device_lost=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL Vulkan original-submission evidence: " << error.what() << '\n';
    return 1;
  }
}
