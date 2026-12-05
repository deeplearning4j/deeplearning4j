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

#include <graph/dispatch/EagerTranslation.h>
#include <graph/dispatch/IndexMovementSlot.h>

#include <array/DataTypeUtils.h>
#include <graph/dispatch/ConstantSourceInput.h>
#include <math/templatemath.h>
#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/OpDescriptor.h>

namespace sd {
namespace kernelspec {

bool reduceContractFoldsEveryAxis(const ReduceContract& contract) {
  if (!contract.supported() || contract.identity || contract.inputShapes.empty()) return false;
  return contract.axes.size() == contract.inputShapes[0].size();
}

bool reduceContractBiasCorrected(const ReduceContract& contract, bool& biasCorrected) {
  if (!contract.supported() || contract.row == nullptr || contract.scalars.empty()) return false;
  const ReduceExpansion expansion = contract.row->reduceArgs.expansion;
  if (expansion != ReduceExpansion::VARIANCE && expansion != ReduceExpansion::STANDARD_DEVIATION) return false;
  // describeReduceContractCore appends the flag after the row's own scalars.
  biasCorrected = contract.scalars.back() > 0.5;
  return true;
}

// ---------------------------------------------------------------------------
// Row scalars
// ---------------------------------------------------------------------------

bool EagerScalarBinding::scalar(const std::string& name, double& value) const {
  if (!supported() || row == nullptr) return false;
  for (size_t i = 0; i < row->scalars.size() && i < scalars.size(); ++i) {
    if (row->scalars[i].name != name) continue;
    value = scalars[i];
    return true;
  }
  return false;
}

EagerScalarBinding describeEagerScalars(EagerInvocation& call) {
  EagerScalarBinding binding;
  binding.row = eagerRow(call);
  if (binding.row == nullptr) {
    binding.reason = "the call has no KernelSpec row";
    return binding;
  }
  const graph::SlotArgs& args = call.slot.args;
  const double* tArgs = args.tArgs;
  const int numTArgs = tArgs != nullptr ? args.numTArgs : 0;
  // The tensor inputs the op was called with (prior outputs bound for a GEMM
  // row are not spec inputs of a scalar-bearing row).
  const int tensorInputs = call.numInputs() - call.priorOutputInputs;
  binding.reason = kernelExprTArgInputRejection(binding.row, tensorInputs, tArgs, numTArgs);
  if (!binding.reason.empty()) return binding;
  std::vector<DataType> tensorTypes;
  for (int i = 0; i < tensorInputs; ++i) {
    if (call.inputs[static_cast<size_t>(i)] == nullptr) {
      binding.reason = "input " + std::to_string(i) + " is unbound";
      return binding;
    }
    tensorTypes.push_back(call.inputs[static_cast<size_t>(i)]->dataType());
  }
  const DataType outputType =
      call.outputs.empty() || call.outputs[0] == nullptr ? DataType::UNKNOWN : call.outputs[0]->dataType();
  binding.boundInputs = bindKernelExprTArgInputs(binding.row, tensorTypes, outputType, tArgs, numTArgs).values;
  // The row's scalars index the tArgs left after the bound inputs. A bound past the
  // call's tArgs took its row default (KernelSpec::scalarBoundInputDefaults, axpy's
  // alpha = 1.0) and consumes no tArg.
  const int bound = static_cast<int>(binding.boundInputs.size());
  const int consumed = tArgs == nullptr ? 0 : std::min(bound, std::max(numTArgs, 0));
  binding.boundTArgs.clear();
  for (int k = 0; k < bound; ++k)
    binding.boundTArgs.push_back(k < consumed ? tArgs[k]
                                              : binding.row->scalarBoundInputDefaults[static_cast<size_t>(k)]);
  const double* scalarTArgs = tArgs == nullptr ? nullptr : tArgs + consumed;
  const int numScalarTArgs = numTArgs - consumed;
  for (const ScalarParamSpec& param : binding.row->scalars) {
    double value = 0.0;
    std::string unbound;
    if (!resolveScalarParam(param, scalarTArgs, numScalarTArgs, value, unbound)) {
      binding.reason = binding.row->name + " " + unbound;
      binding.scalars.clear();
      return binding;
    }
    binding.scalars.push_back(value);
  }
  // A scalarBoundInputs row (clipbyvalue) given every bound as a tensor reads them
  // natively (clip_by_value.cpp's tensor branch) as element 0: e<T>(0) for floating
  // storage T (input 0's dtype), e<double>(0) for every other storage, then compares
  // in double. When every bound is a constant source whose element 0 a double holds
  // exactly, that read is decoded here; any other bound stays a runtime data operand.
  const std::vector<int>& boundOrdinals = binding.row->scalarBoundInputs;
  if (bound == 0 && !boundOrdinals.empty() && tensorInputs >= binding.row->numInputs && !tensorTypes.empty()) {
    const DataType storage = tensorTypes[0];
    std::vector<double> held;
    std::vector<double> compared;
    for (int ordinal : boundOrdinals) {
      NDArray* tensor = constantSourceHostInput(&call.slot, 0, ordinal, call.outputData(), call.numOutputs(),
                                                call.inputData(), call.numInputs());
      double value = 0.0;
      if (tensor == nullptr || tensor->isEmpty() || !constantSourceExactScalar(tensor, 0, value)) {
        held.clear();
        compared.clear();
        break;
      }
      const double read = DataTypeUtils::isR(storage) ? roundToStorage(value, storage) : value;
      compared.push_back(read);
      held.push_back(roundToStorage(read, storage));
    }
    if (!compared.empty()) {
      binding.boundInputs = std::move(held);
      binding.boundTArgs = std::move(compared);
      binding.boundFromTensors = true;
    }
  }
  return binding;
}

EagerScalarBinding describeEagerScalars(LongType opHash, graph::Context& block, NDArray* output) {
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  return describeEagerScalars(call);
}

std::string describeEagerOperandAlignment(EagerInvocation& call, std::vector<KernelExprAlignedOperand>& aligned) {
  const KernelSpec* row = eagerRow(call);
  if (row == nullptr) return "the call has no KernelSpec row";
  if (call.outputs.empty() || call.outputs[0] == nullptr) return "the call has no output 0";
  std::vector<std::vector<LongType>> inputShapes;
  std::vector<std::vector<LongType>> inputStrides;
  std::vector<char> inputOrders;
  for (NDArray* input : call.inputs) {
    if (input == nullptr) return "an input is unbound";
    inputShapes.emplace_back(input->shapeOf(), input->shapeOf() + input->rankOf());
    // The layout the call's own array has: a GATHERED_FLAT operand whose own buffer native reads is placed only when
    // its real strides are dense in C order.
    inputStrides.emplace_back(input->stridesOf(), input->stridesOf() + input->rankOf());
    inputOrders.push_back(input->ordering());
  }
  NDArray* out = call.outputs[0];
  const std::vector<LongType> space(out->shapeOf(), out->shapeOf() + out->rankOf());
  const graph::SlotArgs& args = call.slot.args;
  return alignKernelExprOperands(*row, inputShapes, inputOrders, space, args.iArgs,
                                 args.iArgs != nullptr ? args.numIArgs : 0, args.bArgs,
                                 args.bArgs != nullptr ? args.numBArgs : 0, args.tArgs,
                                 args.tArgs != nullptr ? args.numTArgs : 0, aligned, &inputStrides);
}

// ---------------------------------------------------------------------------
// Family contracts
// ---------------------------------------------------------------------------

IndexCheckGuard describeEagerIndexCheckGuard(LongType opHash, graph::Context& block, NDArray* output) {
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  return describeIndexCheckGuard(call.slot);
}

WindowInvocation describeEagerWindowInvocation(LongType opHash, graph::Context& block, NDArray* output) {
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  return describeWindowInvocation(describeEager(DeviceProfile{}, call));
}

// ---------------------------------------------------------------------------
// Ops with no KernelSpec argument contract
// ---------------------------------------------------------------------------

namespace {
// The slot's op name, for the decoders below that mirror one op's own
// argument convention: a call of any other op is outside them.
bool eagerCallIs(const EagerInvocation& call, const char* opName) { return call.slot.ident.opName == opName; }
}  // namespace

EagerAxpyScale describeEagerAxpyScale(EagerInvocation& call) {
  EagerAxpyScale scale;
  if (!eagerCallIs(call, "axpy")) {
    scale.reason = "not an axpy call";
    return scale;
  }
  const graph::SlotArgs& args = call.slot.args;
  if (call.numInputs() - call.priorOutputInputs > 2) {
    scale.scaleInput = 2;
  } else if (args.tArgs != nullptr && args.numTArgs > 0) {
    scale.value = args.tArgs[0];
  }
  return scale;
}

EagerAxpyScale describeEagerAxpyScale(LongType opHash, graph::Context& block, NDArray* output) {
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  return describeEagerAxpyScale(call);
}

EagerSvdArguments describeEagerSvdArguments(EagerInvocation& call) {
  EagerSvdArguments svd;
  if (!eagerCallIs(call, "svd")) {
    svd.reason = "not an svd call";
    return svd;
  }
  const graph::SlotArgs& args = call.slot.args;
  if (args.iArgs == nullptr || args.numIArgs < 3) {
    svd.reason = "svd takes iArgs {fullUV, calcUV, switchNum}";
    return svd;
  }
  svd.calcUV = args.iArgs[1] != 0;
  svd.fullUV = svd.calcUV && args.iArgs[0] != 0;
  svd.switchNum = static_cast<int>(args.iArgs[2]);
  return svd;
}

EagerSvdArguments describeEagerSvdArguments(LongType opHash, graph::Context& block, NDArray* output) {
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  return describeEagerSvdArguments(call);
}

double EagerAttentionArguments::scaleFor(LongType headDim) const {
  if (scaleArgument > 0.0) return scaleArgument;
  return 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim));
}

EagerAttentionArguments describeEagerAttentionArguments(EagerInvocation& call) {
  EagerAttentionArguments attention;
  if (!eagerCallIs(call, "dot_product_attention_v2")) {
    attention.reason = "not a dot_product_attention_v2 call";
    return attention;
  }
  const graph::SlotArgs& args = call.slot.args;
  const int numT = args.tArgs != nullptr ? args.numTArgs : 0;
  const int numB = args.bArgs != nullptr ? args.numBArgs : 0;
  attention.scaleArgument = numT > 0 ? args.tArgs[0] : 1.0;
  attention.dropout = numT > 1 ? args.tArgs[1] : 0.0;
  attention.causal = numB > 0 && args.bArgs[0];
  attention.training = numB > 1 && args.bArgs[1];
  return attention;
}

EagerAttentionArguments describeEagerAttentionArguments(LongType opHash, graph::Context& block, NDArray* output) {
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  return describeEagerAttentionArguments(call);
}

}  // namespace kernelspec
}  // namespace sd
