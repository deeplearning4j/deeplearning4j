/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_TPU_STABLEHLOGRAPHLOWERING_H
#define LIBND4J_TPU_STABLEHLOGRAPHLOWERING_H

#include <system/common.h>

#ifdef SD_TPU

#include <array/NDArray.h>
#include <graph/GraphBackendCommon.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/WrittenInputPublishOrder.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace graph {

// A range member whose RUNTIME_STATE operands (RowDispatch.h section 2b) the
// module takes as parameters after the boundary inputs: its plan slot (the
// live IArgs and generator are read from it each execution) and its dispatch
// (whose operands' bytes runtimeStateBytes defines).
struct StableHloRuntimeMember {
  int slot = -1;
  kernelspec::RowDispatch dispatch;
};

// The source moduleResultSources() names the kernel status record result by: no output slot (>= 0) and no external
// input (a small negative index), so planSourceArray never resolves it. The executors bind words of their own there.
constexpr int kStableHloStatusRecordSource = std::numeric_limits<int>::min();

struct StableHloLoweringResult {
  bool success = false;
  std::string program;
  std::string format = "mlir";
  FunctionalGraphBoundary boundary;
  // The element type the module carries for each boundary input and result,
  // parallel to boundary.inputSourceIndices / moduleResultSources() (the
  // outputs and the written inputs in kernelspec::wholeSpacePublishOrder's
  // order, then the status record): the
  // array's own dtype, or the same-width integer a storage-view operand names
  // (ADR-0141 "A storage-view operand"). Whoever transfers the boundary buffers
  // (TpuReplayHandle) must transfer each at exactly this type, so the bytes
  // cross unchanged and match the module signature.
  std::vector<DataType> boundaryInputTypes;
  std::vector<DataType> boundaryOutputTypes;
  // The boundary inputs the segment writes in place (kernelspec::LaneInputWrite: dot_product_attention_v2's KV caches,
  // kv_scatter_dynamic's static caches): plan sources whose value the module replaced, ascending. A module result for
  // each, at the element type of its boundary input, lands before the outputs' (writtenInputsFirst), and the executor
  // downloads it into the input's own array -- the write native performs on that buffer. boundaryOutputTypes is
  // parallel to moduleResultSources().
  std::vector<int> writtenInputSources;
  // How lower() ordered the results (kernelspec::wholeSpacePublishOrder): the StableHLO lane's registered
  // LaneTableTraits::writtenInputsBeforeOutputs (kernelspec::laneLandsWrittenInputsFirst), and the program position
  // of the slot that last wrote each output / written input (kernelspec::rangeLastWriters), parallel to
  // boundary.outputSlotIndices / writtenInputSources.
  bool writtenInputsFirst = false;
  std::vector<int> outputWriters;
  std::vector<int> writtenWriters;
  // The members whose RUNTIME_STATE operands follow the boundary inputs as module parameters, in parameter order
  // (member order, then each member's operand order), and each such parameter's element type. They are never plan
  // arrays and never constants of the module text: StableHloRuntimeInputs stages their bytes every execution.
  std::vector<StableHloRuntimeMember> runtimeMembers;
  std::vector<DataType> runtimeInputTypes;
  // The module's last result when its one member claims the kernel status record (execution/KernelStatusRecord.h):
  // the INT32 [KERNEL_STATUS_WORDS] words StableHloLane::recordKernelStatus leaves, after the written inputs, with an
  // INT32 entry in boundaryOutputTypes. No plan array: moduleResultSources() names it kStableHloStatusRecordSource,
  // and the executor downloads it into words of its own and fails the call with describeKernelStatus() of a claim.
  bool statusRecordResult = false;
  // The plan source of every module result, in result order: boundary.outputSlotIndices and writtenInputSources in
  // kernelspec::wholeSpacePublishOrder's order (the order lower() returned them in), then kStableHloStatusRecordSource
  // when statusRecordResult. A source < 0 (other than that one) is an external input array, >= 0 an output slot
  // (planSourceArray resolves both).
  std::vector<int> moduleResultSources() const {
    if (outputWriters.size() != boundary.outputSlotIndices.size() || writtenWriters.size() != writtenInputSources.size())
      THROW_EXCEPTION("StableHloLoweringResult: the result writers are not parallel to the results");
    std::vector<int> sources;
    for (const kernelspec::PublishedResult& result :
         kernelspec::wholeSpacePublishOrder(writtenInputsFirst, outputWriters, writtenWriters))
      sources.push_back(result.kind == kernelspec::PublishedResultKind::OUTPUT
                            ? boundary.outputSlotIndices[result.ordinal]
                            : writtenInputSources[result.ordinal]);
    if (statusRecordResult) sources.push_back(kStableHloStatusRecordSource);
    return sources;
  }
  int failedSlot = -1;
  std::string error;
};

/**
 * Assembles one functional StableHLO module from NativeSlots.
 *
 * The central typed RowDispatch chooses every program and its templates from
 * KernelSpec. This class owns only boundaries, tensor types, device selection
 * and function result assembly. lower() re-describes the live operands and
 * admits them against the registered StableHLO tables before emitting any IR;
 * planning and eager execution therefore consume exactly the same lane.
 */
// One execution's RUNTIME_STATE parameters: the shared staging policy
// (kernelspec::RuntimeStateStaging, RuntimeStateStaging.h) over every runtime
// member, in parameter order, each operand's bytes held as a host array the
// replay handle uploads after the boundary inputs. Call commit() only after
// the execution succeeded: it publishes the staged generator copies; a failed
// execution discards them with this object and leaves every live generator
// untouched.
class SD_LIB_EXPORT StableHloRuntimeInputs {
 public:
  StableHloRuntimeInputs() = default;
  StableHloRuntimeInputs(const StableHloRuntimeInputs&) = delete;
  StableHloRuntimeInputs& operator=(const StableHloRuntimeInputs&) = delete;
  ~StableHloRuntimeInputs();

  // Stages every member's operands from `slots[member.slot]` (its live IArgs
  // and plan generator). Empty on success, otherwise why nothing may run.
  std::string stage(const std::vector<StableHloRuntimeMember>& members, NativeSlot* slots);
  const std::vector<NDArray*>& arrays() const { return arrays_; }
  void commit() { staging_.commit(); }

 private:
  kernelspec::RuntimeStateStaging staging_;
  std::vector<std::vector<uint8_t>> bytes_;
  std::vector<NDArray*> arrays_;
};

class SD_LIB_EXPORT StableHloGraphLowering {
 public:
  static StableHloLoweringResult lower(
      NativeSlot* slots, int start, int end,
      NDArray** externalInputs, int numExternalInputs,
      NDArray** outputSlots, int totalOutputSlots,
      int totalSlots = 0,
      int* requestedOutputSlotIndices = nullptr,
      int numRequestedOutputs = 0);

 private:
  StableHloGraphLowering() = delete;
};

}  // namespace graph
}  // namespace sd

#endif  // SD_TPU
#endif  // LIBND4J_TPU_STABLEHLOGRAPHLOWERING_H
