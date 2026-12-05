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

#include <graph/kernelspec/MovementContracts.h>
#include <graph/kernelspec/KernelSpec.h>
#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

BlockRearrangeContract describeBlockRearrangeContract(const SlotDescriptor& slot) {
  BlockRearrangeContract contract;
  if (!slot.rejection.empty()) {
    contract.reason = slot.rejection;
    return contract;
  }
  const KernelSpec* row = slotRow(slot);
  const std::vector<LongType>& iArgs = slot.iArgs;
  if (row == nullptr) {
    contract.reason = "the op has no kernelspec row";
    return contract;
  }
  const IArgParamSpec* blockArg = nullptr;
  const IArgParamSpec* layoutArg = nullptr;
  for (const IArgParamSpec& parameter : row->iArgDefaults) {
    if (parameter.iArgIndex == 0) blockArg = &parameter;
    else if (parameter.isLayoutArg) layoutArg = &parameter;
  }
  if (blockArg == nullptr) {
    contract.reason = row->name + " declares no block-size iArg";
    return contract;
  }
  const int numIArgs = static_cast<int>(iArgs.size());
  if (blockArg->iArgIndex >= numIArgs) {
    contract.reason = row->name + " invocation binds no " + blockArg->name + " iArg";
    return contract;
  }
  contract.blockSize = iArgs[static_cast<size_t>(blockArg->iArgIndex)];
  // depth_to_space.cpp / space_to_depth.cpp: block_size > 0 and fits the
  // helpers' int argument; space_to_batch.cpp / batch_to_space.cpp require
  // >= 2 themselves and reject the call natively below that.
  if (contract.blockSize < 1 || contract.blockSize > std::numeric_limits<int>::max()) {
    contract.reason = row->name + " block size " + std::to_string(contract.blockSize) +
                      " is not a positive int";
    return contract;
  }
  if (layoutArg != nullptr) {
    if (layoutArg->iArgIndex >= numIArgs) {
      contract.reason = row->name + " invocation binds no " + layoutArg->name + " iArg";
      return contract;
    }
    contract.channelsLast = iArgs[static_cast<size_t>(layoutArg->iArgIndex)] == 1;
    contract.layoutFromArgument = true;
  }
  return contract;
}

SequenceReverseContract describeSequenceReverseContract(const SlotDescriptor& slot) {
  SequenceReverseContract contract;
  if (!slot.rejection.empty()) {
    contract.reason = slot.rejection;
    return contract;
  }
  if (slot.inputs.empty()) {
    contract.reason = "reverse_sequence binds no input";
    return contract;
  }
  const int inputRank = static_cast<int>(slot.inputs[0].shape.size());
  const int numIArgs = static_cast<int>(slot.iArgs.size());
  if (numIArgs < 1) {
    contract.reason = "reverse_sequence binds no seqDim iArg";
    return contract;
  }
  // reverseSequence.cpp: rank > 1, seqDim/batchDim within [-rank, rank),
  // wrapped by the rank, and distinct.
  if (inputRank < 2) {
    contract.reason = "reverse_sequence input rank " + std::to_string(inputRank) + " is not > 1";
    return contract;
  }
  LongType seqDim = slot.iArgs[0];
  LongType batchDim = numIArgs > 1 ? slot.iArgs[1] : 0;
  if (seqDim < -inputRank || seqDim >= inputRank) {
    contract.reason = "reverse_sequence seqDim " + std::to_string(seqDim) + " is outside the input rank";
    return contract;
  }
  if (batchDim < -inputRank || batchDim >= inputRank) {
    contract.reason = "reverse_sequence batchDim " + std::to_string(batchDim) + " is outside the input rank";
    return contract;
  }
  if (seqDim < 0) seqDim += inputRank;
  if (batchDim < 0) batchDim += inputRank;
  if (seqDim == batchDim) {
    contract.reason = "reverse_sequence seqDim and batchDim are both " + std::to_string(seqDim);
    return contract;
  }
  contract.seqDim = static_cast<int>(seqDim);
  contract.batchDim = static_cast<int>(batchDim);
  return contract;
}

}  // namespace kernelspec
}  // namespace sd

