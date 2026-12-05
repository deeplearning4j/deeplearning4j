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

#include <graph/dispatch/EagerMovementContracts.h>

#include <graph/dispatch/EagerDispatch.h>
#include <graph/dispatch/IndexReadSlot.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {
// Empty when every output of the call is bound; the eager describers below
// size the bound slot's outputs from this list.
std::string unboundOutputReason(const std::vector<NDArray*>& outputs) {
  if (outputs.empty()) return "eager invocation has no output";
  if (std::find(outputs.begin(), outputs.end(), nullptr) != outputs.end())
    return "eager invocation has an unbound output";
  return "";
}

// Empty when every tensor input of the call is bound.
std::string unboundInputReason(const std::vector<NDArray*>& inputs) {
  if (std::find(inputs.begin(), inputs.end(), nullptr) != inputs.end())
    return "eager invocation has an unbound input";
  return "";
}

// An eager call names no engine, so no registered device profile resolves for
// it: the descriptor carries a default DeviceProfile.
SlotDescriptor describeEagerCall(const EagerInvocation& call) { return describeEager(DeviceProfile{}, call); }
}  // namespace

ReduceContract describeEagerReduceOutputContract(LongType opHash, graph::Context& block,
                                                 const std::vector<NDArray*>& outputs, int output) {
  ReduceContract contract;
  contract.reason = unboundOutputReason(outputs);
  if (!contract.reason.empty()) return contract;
  if (output < 0 || output >= static_cast<int>(outputs.size())) {
    contract.reason = "eager reduction names output " + std::to_string(output) + " of " +
                      std::to_string(outputs.size());
    return contract;
  }
  EagerInvocation call(eagerOpIdentity(opHash), block, outputs, graph::SOURCE_CONSTANT, nullptr);
  contract.reason = unboundInputReason(call.inputs);
  if (!contract.reason.empty()) return contract;
  const SlotDescriptor slot = describeEagerCall(call);
  const KernelSpec* row = slotRow(slot);
  if (output == 0 && (row == nullptr || reduceOutputCount(*row) == 1)) return describeReduceContract(slot);
  return describeReduceOutputContract(slot, output);
}

OneHotContract describeEagerOneHotContract(LongType opHash, graph::Context& block, NDArray* output) {
  OneHotContract contract;
  contract.reason = unboundOutputReason({output});
  if (!contract.reason.empty()) return contract;
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  contract.reason = unboundInputReason(call.inputs);
  if (!contract.reason.empty()) return contract;
  return describeOneHotContract(describeEagerCall(call));
}

IndexReadProgram describeEagerIndexReadProgram(LongType opHash, graph::Context& block, NDArray* output) {
  IndexReadProgram program;
  program.reason = unboundOutputReason({output});
  if (!program.reason.empty()) return program;
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  program.reason = unboundInputReason(call.inputs);
  if (!program.reason.empty()) return program;
  const SlotDescriptor slot = describeEagerCall(call);
  // The axis tensor (gather's input 2) is a descriptor-declared shape-value
  // input: bindEagerWiring marked the slot value-dependent, so
  // indexReadShapeAxis reads this call's fixed value.
  std::vector<std::vector<LongType>> shapes;
  std::vector<DataType> types;
  shapes.reserve(slot.inputs.size());
  types.reserve(slot.inputs.size());
  for (const SlotOperand& input : slot.inputs) {
    shapes.push_back(input.shape);
    types.push_back(operandLiveType(input));
  }
  const KernelSpec* row = slotRow(slot);
  const std::optional<LongType> shapeAxis = indexReadShapeAxis(slot);
  return describeIndexReadProgram(row, shapes, types, slot.outputs[0].shape, operandLiveType(slot.outputs[0]),
                                  slot.iArgs.empty() ? nullptr : slot.iArgs.data(),
                                  static_cast<int>(slot.iArgs.size()),
                                  indexReadHasAxisTensor(row, static_cast<int>(slot.inputs.size())), shapeAxis);
}

BlockRearrangeContract describeEagerBlockRearrangeContract(LongType opHash, graph::Context& block, NDArray* output) {
  BlockRearrangeContract contract;
  contract.reason = unboundOutputReason({output});
  if (!contract.reason.empty()) return contract;
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  return describeBlockRearrangeContract(describeEagerCall(call));
}

SequenceReverseContract describeEagerSequenceReverseContract(LongType opHash, graph::Context& block,
                                                             NDArray* output) {
  SequenceReverseContract contract;
  contract.reason = unboundOutputReason({output});
  if (!contract.reason.empty()) return contract;
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  if (call.inputs.empty() || call.inputs[0] == nullptr) {
    contract.reason = "reverse_sequence has no bound input";
    return contract;
  }
  return describeSequenceReverseContract(describeEagerCall(call));
}

}  // namespace kernelspec
}  // namespace sd
