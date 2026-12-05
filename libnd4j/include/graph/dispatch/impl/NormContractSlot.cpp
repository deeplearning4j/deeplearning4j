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

#include <graph/dispatch/NormContractSlot.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/NormContract.h>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

NormArguments describeEagerNormArguments(const EagerInvocation& call) {
  const std::string& opName = call.slot.ident.opName;
  const KernelSpec* row = eagerRow(call);
  const NormArgConvention convention = row != nullptr ? row->normArgConvention : NormArgConvention::NONE;
  NDArray* input = call.inputs.empty() ? nullptr : call.inputs[0];
  if (convention != NormArgConvention::NONE && input == nullptr) {
    NormArguments a;
    a.convention = convention;
    a.reason = opName + " has no data input";
    return a;
  }
  // standardize's wired axes operand: a small INT operand of a one-shot
  // (SOURCE_CONSTANT) invocation, read the way the native op reads it.
  std::vector<LongType> axisValues;
  const std::vector<LongType>* axisOperand = nullptr;
  if (convention == NormArgConvention::STANDARDIZE_AXES && call.numInputs() > 1 && call.inputs[1] != nullptr) {
    axisValues = call.inputs[1]->asVectorT<LongType>();
    axisOperand = &axisValues;
  }
  const graph::SlotArgs& args = call.slot.args;
  return describeNormArguments(convention, opName, input != nullptr ? input->rankOf() : 0, args.iArgs, args.numIArgs,
                               args.tArgs, args.numTArgs, args.bArgs, args.numBArgs, axisOperand);
}

}  // namespace kernelspec
}  // namespace sd

