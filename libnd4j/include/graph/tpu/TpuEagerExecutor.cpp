/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifdef SD_TPU

#include <graph/tpu/TpuEagerExecutor.h>

#include <execution/KernelStatusRecord.h>
#include <execution/LaunchContext.h>
#include <graph/Context.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/NativeSlotRegion.h>
#include <graph/tpu/PjrtClientManager.h>
#include <graph/tpu/StableHloGraphLowering.h>
#include <graph/tpu/TpuReplayHandle.h>
#include <graph/dispatch/EagerDispatch.h>
#include <ops/declarable/OpRegistrator.h>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace sd {
namespace graph {
namespace {

void setError(std::string* target, const std::string& message) {
  if (target != nullptr) *target = message;
}

bool outputsAreResolvedAliases(const std::vector<NDArray*>& inputs,
                               const std::vector<NDArray*>& outputs) {
  if (outputs.empty()) return false;
  for (auto* output : outputs) {
    if (output == nullptr || output->dataBuffer() == nullptr) return false;
    bool aliases = false;
    for (auto* input : inputs) {
      if (input != nullptr && input->dataBuffer() == output->dataBuffer()) {
        aliases = true;
        break;
      }
    }
    if (!aliases) return false;
  }
  return true;
}

// `op` is the DeclarableOp that actually runs: the registered custom op, or
// for a legacy call a fresh newLegacySlotOp(legacyOpType, legacyOpNum) built
// with the real opNum. `identityHash` is only slot.ident.opHash's diagnostic
// value; row resolution (metaOpRow/findLegacy, inside
// StableHloGraphLowering::lower) uses slot.legacy.legacyOpType/legacyOpNum,
// never the hash, whenever legacyOpType != LEGACY_NOT_SET.
Status runLoweredOp(ops::DeclarableOp* op, LongType identityHash, int legacyOpType, int legacyOpNum,
                    Context& context, std::string* errorMessage) {
  auto& inputs = context.fastpath_in();
  auto& outputs = context.fastpath_out();
  if (op->getOpDescriptor()->hasAnyTrait(
          sd::ops::OP_TRAIT_VIEW_PRODUCING | sd::ops::OP_TRAIT_IDENTITY) &&
      outputsAreResolvedAliases(inputs, outputs)) {
    return Status::OK;
  }

  // The central eager entry: the op's identity (descriptor traits,
  // structural iArgs) carrying the legacy tuple of a legacy call, the frozen
  // arguments (argument-gated random state resolved) and the one-shot
  // wiring. The caller supplied these outputs: an op that reads its output's
  // current content (a GEMM's nonzero beta: z = alpha*(A@B) + beta*z)
  // receives it as trailing operands the central contract declares
  // (SlotFlags::priorOutputInputs), never an assumed zero output. Inputs are
  // placeholders: the lowering reads no operand value.
  kernelspec::EagerIdentity identity = kernelspec::eagerOpIdentity(op, identityHash);
  identity.legacyFamily = legacyOpType;
  identity.legacyOpNum = legacyOpNum;
  kernelspec::EagerInvocation call(identity, context, outputs, SOURCE_PLACEHOLDER, nullptr);
  NativeSlot& slot = call.slot;
  slot.targetDeviceId = PjrtClientManager::getInstance().getCurrentDevice();
  std::vector<NDArray*>& operands = call.inputs;

  std::vector<int> requestedOutputs(static_cast<size_t>(slot.wiring.numOutputs));
  for (int i = 0; i < slot.wiring.numOutputs; ++i) requestedOutputs[i] = i;
  StableHloLoweringResult lowered = StableHloGraphLowering::lower(
      &slot, 0, 0, operands.empty() ? nullptr : operands.data(),
      static_cast<int>(operands.size()), outputs.empty() ? nullptr : outputs.data(),
      static_cast<int>(outputs.size()), 1,
      requestedOutputs.empty() ? nullptr : requestedOutputs.data(),
      static_cast<int>(requestedOutputs.size()));
  if (!lowered.success) {
    setError(errorMessage, "TPU eager StableHLO lowering failed: " + lowered.error);
    return Status::VALIDATION;
  }

  // The module's results: the requested outputs and the operands the op writes in place
  // (StableHloLoweringResult::writtenInputSources), in kernelspec::wholeSpacePublishOrder's order -- every written
  // operand before any output, so an output that is the same view as one (gated_delta_rule's stateOut on its stateIn)
  // is downloaded last -- each into its own array.
  const std::vector<int> resultSources = lowered.moduleResultSources();
  TpuReplayHandle handle(slot.targetDeviceId);
  handle.setProgram(lowered.program, lowered.format,
                    lowered.boundary.inputSourceIndices,
                    resultSources, 1);
  // The RUNTIME_STATE parameters follow the boundary inputs, at their operands' own element types.
  std::vector<DataType> parameterTypes = lowered.boundaryInputTypes;
  parameterTypes.insert(parameterTypes.end(), lowered.runtimeInputTypes.begin(), lowered.runtimeInputTypes.end());
  handle.setBoundaryElementTypes(parameterTypes, lowered.boundaryOutputTypes);
  handle.setRuntimeMembers(lowered.runtimeMembers);
  if (!handle.beginCapture(nullptr) || !handle.endCapture(nullptr) ||
      !handle.finalize()) {
    // PJRT_Client_Compile is the verifier of the module the emitter wrote (ADR 0072): the failure carries
    // the module it refused and the diagnostic, so an emitter defect is read from this one message.
    setError(errorMessage, "TPU eager PJRT compilation failed: " +
                               PjrtClientManager::describeRejectedProgram(
                                   PjrtClientManager::getInstance().getLastError(), lowered.program,
                                   lowered.format));
    return Status::KERNEL_FAILURE;
  }

  std::vector<NDArray*> boundInputs;
  for (int source : lowered.boundary.inputSourceIndices) {
    const int inputIndex = -(source + 1);
    if (inputIndex < 0 || inputIndex >= static_cast<int>(operands.size())) {
      setError(errorMessage, "TPU eager input boundary is invalid");
      return Status::VALIDATION;
    }
    boundInputs.push_back(operands[static_cast<size_t>(inputIndex)]);
  }
  std::vector<NDArray*> boundOutputs;
  // The kernel status words of an op that claims the record: the module's last result
  // (StableHloLoweringResult::statusRecordResult), downloaded into words of this call's own.
  std::vector<LongType> statusShape{static_cast<LongType>(KERNEL_STATUS_WORDS)};
  std::optional<NDArray> statusWords;
  for (int source : resultSources) {
    if (source == kStableHloStatusRecordSource) {
      if (statusWords) {
        setError(errorMessage, "TPU eager module names the kernel status record result twice");
        return Status::VALIDATION;
      }
      statusWords.emplace('c', statusShape, DataType::INT32, LaunchContext::defaultContext());
      boundOutputs.push_back(&*statusWords);
      continue;
    }
    // A result is an output array, or an operand the op wrote in place (a source < 0).
    NDArray* array = planSourceArray(source, operands.empty() ? nullptr : operands.data(),
                                     static_cast<int>(operands.size()), outputs.empty() ? nullptr : outputs.data(),
                                     static_cast<int>(outputs.size()));
    if (array == nullptr) {
      setError(errorMessage, "TPU eager output boundary is invalid");
      return Status::VALIDATION;
    }
    boundOutputs.push_back(array);
  }
  // The call's RUNTIME_STATE parameters, after the boundary inputs, staged from the one eager slot (its IArgs and
  // generator) and published only once execution succeeded.
  StableHloRuntimeInputs runtime;
  const std::string staged = runtime.stage(handle.runtimeMembers(), &slot);
  if (!staged.empty()) {
    setError(errorMessage, "TPU eager runtime-state staging failed: " + staged);
    return Status::VALIDATION;
  }
  boundInputs.insert(boundInputs.end(), runtime.arrays().begin(), runtime.arrays().end());
  handle.bindArrays(boundInputs.empty() ? nullptr : boundInputs.data(),
                    static_cast<int>(boundInputs.size()),
                    boundOutputs.empty() ? nullptr : boundOutputs.data(),
                    static_cast<int>(boundOutputs.size()));
  if (!handle.replay(nullptr)) {
    setError(errorMessage, "TPU eager PJRT execution failed: " +
                               PjrtClientManager::getInstance().getLastError());
    return Status::KERNEL_FAILURE;
  }
  // A request the module refused and claimed the record for fails the call here, before the runtime state is
  // published, with the text CPU throws (describeKernelStatus).
  if (statusWords) {
    const KernelStatusReport report = decodeKernelStatus(statusWords->bufferAsT<int32_t>());
    if (report.code != KERNEL_STATUS_OK) {
      setError(errorMessage, describeKernelStatus(report));
      return Status::KERNEL_FAILURE;
    }
  }
  runtime.commit();
  return Status::OK;
}

}  // namespace

Status TpuEagerExecutor::execute(LongType descriptorHash, Context& context,
                                 std::string* errorMessage) {
  auto* registeredOp = ops::OpRegistrator::getInstance().getOperation(descriptorHash);
  if (registeredOp == nullptr || registeredOp->getOpDescriptor() == nullptr) {
    setError(errorMessage, "TPU eager execution could not resolve descriptor hash");
    return Status::VALIDATION;
  }
  return runLoweredOp(registeredOp, descriptorHash, LEGACY_NOT_SET, -1, context, errorMessage);
}

Status TpuEagerExecutor::executeLegacy(int legacyOpType, int legacyOpNum, Context& context,
                                       std::string* errorMessage) {
  // The same wrapper constructor the plan's slot-by-slot execution uses, its
  // descriptor stamped with legacyOpIdentityHash(legacyOpType, legacyOpNum).
  ops::DeclarableOp* op = newLegacySlotOp(legacyOpType, legacyOpNum);
  if (op == nullptr) {
    setError(errorMessage, "TPU eager execution has no legacy DeclarableOp wrapper for legacy type " +
                               std::to_string(legacyOpType));
    return Status::VALIDATION;
  }
  context.setOpNum(legacyOpNum);
  Status result = runLoweredOp(op, legacyOpIdentityHash(legacyOpType, legacyOpNum), legacyOpType, legacyOpNum,
                               context, errorMessage);
  delete op;
  return result;
}

}  // namespace graph
}  // namespace sd

#endif  // SD_TPU
