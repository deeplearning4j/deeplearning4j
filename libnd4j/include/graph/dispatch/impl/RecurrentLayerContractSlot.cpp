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

#include <graph/dispatch/EagerDispatch.h>
#include <graph/dispatch/RecurrentLayerContractSlot.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/RecurrentLayerContract.h>
#include <helpers/shape.h>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {
namespace {

NDArray* operandAt(const EagerInvocation& call, int index) {
  return index >= 0 && index < call.numInputs() ? call.inputs[static_cast<size_t>(index)] : nullptr;
}

// The helper's identity, resolved from its descriptor hash. Empty iff it names a registered op whose name is one
// of `expected`.
std::string identityReason(const EagerIdentity& identity, const char* entry, const std::vector<std::string>& expected) {
  if (!identity.rejection.empty()) return std::string(entry) + ": " + identity.rejection;
  for (const std::string& name : expected)
    if (identity.opName == name) return std::string();
  return std::string(entry) + ": op " + identity.opName + " is not decoded by this contract";
}

}  // namespace
}  // namespace kernelspec
}  // namespace sd

namespace sd {
namespace kernelspec {

// Mirrors generic/nn/recurrent/lstmLayer.cpp's CUSTOM_OP_IMPL(lstmLayer, 3, 1, false, 1, 5): the framework's own
// 5-iArg / 1-tArg minimum) and lstmLayer.cpp's lstmLayer body (iArgs, the 8-bArg REQUIRE, the HardSigmoid tArg packet and the
// dynamic tArg `count` walk, the dataFormat/directionMode, cellClip and output-request REQUIREs, then the conditional
// input order and the conditional output order).
LstmLayerContract decodeLstmLayerContract(const graph::SlotArgs& args, int numInputs) {
  return decodeLstmLayerContract(args.iArgs, args.numIArgs, args.tArgs, args.numTArgs, args.bArgs, args.numBArgs,
                                 numInputs);
}

LstmLayerContract describeEagerLstmLayerContract(LongType opHash, graph::Context& block) {
  const EagerIdentity identity = eagerOpIdentity(opHash);
  const std::string rejection = identityReason(identity, "describeEagerLstmLayerContract", {"lstmLayer"});
  if (!rejection.empty()) {
    LstmLayerContract declined;
    declined.reason = rejection;
    return declined;
  }
  EagerInvocation call(identity, block, std::vector<NDArray*>{}, graph::SOURCE_CONSTANT, nullptr);
  LstmLayerContract c = decodeLstmLayerContract(call.slot.args, call.numInputs());
  if (!c.supported()) return c;
  if (operandAt(call, c.xInput) == nullptr || operandAt(call, c.wxInput) == nullptr ||
      operandAt(call, c.wrInput) == nullptr)
    c.reason = "lstmLayer: x, Wx and Wr must be bound";
  return c;
}

// Mirrors generic/nn/recurrent/gru.cpp's validGruParameters (no iArgs/tArgs at all, or exactly 2 iArgs with
// ids in [0, 10] and 5 finite tArgs whose clip is -1 or >= 0), gru.cpp's gruParameters' order clip, f, alphaF,
// betaF, g, alphaG, betaG) and gru.cpp's gruParameters body (hasSeqLen = numB > 1 && B_ARG(1); floatInputs = width - hasSeqLen
// must be 5 or 6; bRc = input 5 when floatInputs == 6; seqLen = input floatInputs; linearBeforeReset = numB > 0 ?
// B_ARG(0) : true).
GruContract decodeGruContract(const graph::SlotArgs& args, int numInputs) {
  return decodeGruContract(args.iArgs, args.numIArgs, args.tArgs, args.numTArgs, args.bArgs, args.numBArgs, numInputs);
}

GruContract describeEagerGruContract(LongType opHash, graph::Context& block) {
  const EagerIdentity identity = eagerOpIdentity(opHash);
  const std::string rejection = identityReason(identity, "describeEagerGruContract", {"gru"});
  if (!rejection.empty()) {
    GruContract declined;
    declined.reason = rejection;
    return declined;
  }
  EagerInvocation call(identity, block, std::vector<NDArray*>{}, graph::SOURCE_CONSTANT, nullptr);
  GruContract c = decodeGruContract(call.slot.args, call.numInputs());
  if (!c.supported()) return c;
  if (operandAt(call, c.xInput) == nullptr || operandAt(call, c.hIInput) == nullptr ||
      operandAt(call, c.wxInput) == nullptr || operandAt(call, c.whInput) == nullptr ||
      operandAt(call, c.bInput) == nullptr)
    c.reason = "gru: x, hI, Wx, Wh and b must be bound";
  return c;
}

GruCellContract describeEagerGruCellContract(LongType opHash, graph::Context& block,
                                             const std::vector<NDArray*>& outputs) {
  const EagerIdentity identity = eagerOpIdentity(opHash);
  const std::string rejection = identityReason(identity, "describeEagerGruCellContract", {"gruCell"});
  if (!rejection.empty()) {
    GruCellContract declined;
    declined.reason = rejection;
    return declined;
  }
  EagerInvocation call(identity, block, outputs, graph::SOURCE_CONSTANT, nullptr);
  std::vector<const LongType*> inputShapes;
  inputShapes.reserve(call.inputs.size());
  for (NDArray* input : call.inputs) inputShapes.push_back(input != nullptr ? input->shapeInfo() : nullptr);
  std::vector<const LongType*> outputShapes;
  outputShapes.reserve(call.outputs.size());
  for (NDArray* output : call.outputs) outputShapes.push_back(output != nullptr ? output->shapeInfo() : nullptr);
  return decodeGruCellContract(inputShapes, outputShapes);
}

// Mirrors generic/nn/recurrent/staticRNN.cpp's and dynamicRNN.cpp's CUSTOM_OP_IMPL(..., 4, 2, false, 0, 0):
// the framework's 4-input minimum; dynamic_rnn's `const int timeMajor = numI > 0 ? INT_ARG(0) : 0`; the
// width-5 rank-2 h0 / rank-1 maxTimeStep split and width-6 h0 + maxTimeStep).
ElmanRnnContract decodeElmanRnnContract(ElmanRnnKind kind, const graph::SlotArgs& args,
                                        const std::vector<int>& inputRanks) {
  return decodeElmanRnnContract(kind, args.iArgs, args.numIArgs, inputRanks);
}

ElmanRnnContract describeEagerElmanRnnContract(LongType opHash, graph::Context& block) {
  const EagerIdentity identity = eagerOpIdentity(opHash);
  const std::string rejection =
      identityReason(identity, "describeEagerElmanRnnContract", {"static_rnn", "dynamic_rnn"});
  if (!rejection.empty()) {
    ElmanRnnContract declined;
    declined.reason = rejection;
    return declined;
  }
  const KernelSpec* row = metaOpRow(identity.opHash, identity.legacyFamily, identity.legacyOpNum);
  const ElmanRnnKind kind = row != nullptr ? row->elmanRnnKind : ElmanRnnKind::STATIC_RNN;
  EagerInvocation call(identity, block, std::vector<NDArray*>{}, graph::SOURCE_CONSTANT, nullptr);
  std::vector<int> ranks;
  ranks.reserve(call.inputs.size());
  for (NDArray* input : call.inputs) ranks.push_back(input != nullptr ? input->rankOf() : -1);
  ElmanRnnContract c = decodeElmanRnnContract(kind, call.slot.args, ranks);
  if (!c.supported()) return c;
  if (operandAt(call, c.xInput) == nullptr || operandAt(call, c.wxInput) == nullptr ||
      operandAt(call, c.whInput) == nullptr || operandAt(call, c.bInput) == nullptr)
    c.reason = std::string(kind == ElmanRnnKind::STATIC_RNN ? "static_rnn" : "dynamic_rnn") +
               ": x, Wx, Wh and b must be bound";
  return c;
}

SpatialTransformerContract decodeSpatialTransformerContract(SpatialTransformerKind kind, const graph::SlotArgs& args,
                                                            int numInputs) {
  return decodeSpatialTransformerContract(kind, args.iArgs, args.numIArgs, numInputs);
}

SpatialTransformerContract describeEagerSpatialTransformerContract(LongType opHash, graph::Context& block) {
  const EagerIdentity identity = eagerOpIdentity(opHash);
  const std::string rejection =
      identityReason(identity, "describeEagerSpatialTransformerContract", {"affine_grid", "grid_sample"});
  if (!rejection.empty()) {
    SpatialTransformerContract declined;
    declined.reason = rejection;
    return declined;
  }
  const KernelSpec* row = metaOpRow(identity.opHash, identity.legacyFamily, identity.legacyOpNum);
  const SpatialTransformerKind kind = row != nullptr ? row->spatialTransformOp : SpatialTransformerKind::GRID_SAMPLE;
  EagerInvocation call(identity, block, std::vector<NDArray*>{}, graph::SOURCE_CONSTANT, nullptr);
  SpatialTransformerContract c = decodeSpatialTransformerContract(kind, call.slot.args, call.numInputs());
  if (!c.supported()) return c;
  const bool bound = kind == SpatialTransformerKind::AFFINE_GRID
                         ? operandAt(call, c.thetaInput) != nullptr && operandAt(call, c.sizeInput) != nullptr
                         : operandAt(call, c.dataInput) != nullptr && operandAt(call, c.gridInput) != nullptr;
  if (!bound) c.reason = std::string(identity.opName) + ": both inputs must be bound";
  return c;
}

}  // namespace kernelspec
}  // namespace sd

