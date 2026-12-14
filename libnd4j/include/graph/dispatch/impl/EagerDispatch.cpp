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

#include <array/DataTypeUtils.h>
#include <graph/RegistrationProbeDiagnosticsScope.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/dispatch/MatmulContractSlot.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <helpers/shape.h>
#include <ops/declarable/OpRegistrator.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {
// Copies `arguments` into a fresh, slot-owned raw array (graph::SlotArgs
// stores raw owned pointers, matching every other NativeSlot binder). A null
// or empty source leaves the slot's array null.
template <typename T>
T* ownedArguments(const std::vector<T>* arguments, int& count) {
  count = arguments == nullptr ? 0 : static_cast<int>(arguments->size());
  if (count == 0) return nullptr;
  T* result = new T[arguments->size()];
  for (size_t i = 0; i < arguments->size(); ++i) result[i] = (*arguments)[i];
  return result;
}

// The dtype order a registration probe walks: FLOAT32 first (the type nearly
// every admitted row admits, so most rows need one probe), then the rest of
// the row's declared mask in kernelDTypeBitNames() order.
std::vector<DataType> probeTypes(const KernelSpec& row) {
  const uint32_t admitted = sd::kernelspec::effectiveKernelSpecDtypes(&row);
  std::vector<DataType> types;
  if ((admitted & KDT_F32) != 0) types.push_back(DataType::FLOAT32);
  for (const auto& bit : kernelDTypeBitNames()) {
    if ((admitted & bit.first) == 0) continue;
    const DataType type = kernelDTypeBitToDataType(bit.first);
    if (type == DataType::UNKNOWN || type == DataType::FLOAT32) continue;
    types.push_back(type);
  }
  return types;
}

// The first declared dtype at which `lane` admits the row's central program
// on `device` (the census's typed admission: the row's own sample, the
// central dispatcher, the lane's registered admit), or UNKNOWN. A legacy
// tuple is probed under its own identity, exactly as its eager call carries
// it. A native supply is not an admission: the eager helper would only rerun
// the native op.
DataType admittedProbeType(const RegisteredLaneTables& lane, const KernelSpec& row, const DeviceProfile& device,
                           int legacyFamily, int legacyOpNum) {
  const graph::RegistrationProbeDiagnosticsScope registrationProbeDiagnostics;
  for (const DataType type : probeTypes(row)) {
    // A production EMISSION_DEFECT leaves lane.admit as an exception carrying the lane's text only
    // (EmissionProbe.h's productionEmissionVerdict), and a sample or dispatch defect carries no row
    // either. This walk is the one frame that knows which row and dtype it was probing, so it names
    // both and rethrows: still loud, and the original text stays first, so its prefix still parses.
    try {
      SlotDescriptor sample = describeRowSample(row, type, device);
      sample.device = device;
      if (!sample.rejection.empty()) continue;
      if (legacyFamily != graph::LEGACY_NOT_SET) {
        sample.opHash = 0;
        sample.legacyFamily = legacyFamily;
        sample.legacyOpNum = legacyOpNum;
        sample.opName = row.name;
      }
      const RowDispatch dispatch = dispatchSlot(sample);
      if (!dispatch.hasProgram()) continue;
      if (lane.suppliesType(lane.accessor, dispatch.compute)) continue;
      RouteVerdict reason;
      {
        AdmissionDeviceScope scope(device);
        reason = lane.admit(lane, dispatch);
      }
      if (reason.admitted()) return type;
    } catch (const std::exception& e) {
      std::string where = std::string(e.what()) + " [registration probe: row " + row.name + " at " +
                          DataTypeUtils::asString(type);
      if (legacyFamily != graph::LEGACY_NOT_SET)
        where += " legacy=" + std::to_string(legacyFamily) + ":" + std::to_string(legacyOpNum);
      where += "]";
      THROW_EXCEPTION(where.c_str());
    }
  }
  return DataType::UNKNOWN;
}
}  // namespace

// ---------------------------------------------------------------------------
// 1. Identity
// ---------------------------------------------------------------------------

EagerIdentity eagerOpIdentity(ops::DeclarableOp* op, LongType descriptorHash) {
  EagerIdentity identity;
  identity.opHash = descriptorHash;
  identity.op = op;
  if (op == nullptr || op->getOpDescriptor() == nullptr) {
    identity.rejection = "no registered operation for descriptor hash " + std::to_string(descriptorHash);
    return identity;
  }
  if (op->getOpName() != nullptr) identity.opName = *op->getOpName();
  identity.traits = op->getOpDescriptor()->getTraits64();
  identity.structuralIArgCount = op->getOpDescriptor()->getNumberOfStructuralIArgs();
  return identity;
}

EagerIdentity eagerOpIdentity(LongType descriptorHash) {
  return eagerOpIdentity(ops::OpRegistrator::getInstance().getOperation(descriptorHash), descriptorHash);
}

EagerIdentity eagerLegacyIdentity(int legacyFamily, int legacyOpNum) {
  EagerIdentity identity;
  identity.legacyFamily = legacyFamily;
  identity.legacyOpNum = legacyOpNum;
  // The tuple's one identity: its explicit LEGACY row or registered alias.
  identity.row = metaOpRow(0, legacyFamily, legacyOpNum);
  if (identity.row == nullptr) {
    identity.rejection = KernelSpecRegistry::getInstance().findLegacyRejectionReason(legacyFamily, legacyOpNum);
    if (identity.rejection.empty())
      identity.rejection = "legacy type " + std::to_string(legacyFamily) + " opNum " + std::to_string(legacyOpNum) +
                           " resolves to no KernelSpec row";
    return identity;
  }
  identity.opName = identity.row->name;
  identity.traits = identity.row->traits;
  return identity;
}

// ---------------------------------------------------------------------------
// 2. Binding
// ---------------------------------------------------------------------------

void bindEagerIdentity(graph::NativeSlot& slot, const EagerIdentity& identity) {
  slot.ident.opHash = identity.opHash;
  slot.ident.op = identity.op;
  slot.ident.opName = identity.opName;
  slot.legacy.legacyOpType = identity.legacyFamily;
  slot.legacy.legacyOpNum = identity.legacyOpNum;
  slot.opTraits_ = identity.traits;
  slot.flags.structuralIArgCount = identity.structuralIArgCount;
}

void bindEagerArguments(graph::NativeSlot& slot, graph::Context& block) {
  slot.args.iArgs = ownedArguments(block.getIArguments(), slot.args.numIArgs);
  slot.args.tArgs = ownedArguments(block.getTArguments(), slot.args.numTArgs);
  slot.args.bArgs = ownedArguments(block.getBArguments(), slot.args.numBArgs);
  slot.args.dArgs = ownedArguments(block.getDArguments(), slot.args.numDArgs);
  slot.args.sArgs = ownedArguments(block.getSArguments(), slot.args.numSArgs);
  slot.resolveArgumentGatedRandomState();
}

void bindEagerWiring(graph::NativeSlot& slot, int numInputs, int numOutputs, int8_t inputSource) {
  slot.wiring.numInputs = numInputs;
  slot.wiring.inputSourceIndices = numInputs == 0 ? nullptr : new int[numInputs];
  slot.wiring.inputSourceTypes = numInputs == 0 ? nullptr : new int8_t[numInputs];
  for (int i = 0; i < numInputs; ++i) {
    slot.wiring.inputSourceIndices[i] = -(i + 1);
    slot.wiring.inputSourceTypes[i] = inputSource;
  }
  slot.wiring.numOutputs = numOutputs;
  slot.wiring.outputSlotIndices = numOutputs == 0 ? nullptr : new int[numOutputs];
  for (int k = 0; k < numOutputs; ++k) slot.wiring.outputSlotIndices[k] = k;
  // Inputs whose values shape the output (permutations, axes, split counts,
  // fill values) are bound as constants, so every contract reads them as the
  // plan does once it has marked the same inputs.
  if (slot.ident.op == nullptr || slot.ident.op->getOpDescriptor() == nullptr) return;
  // OpDescriptor::hasShapeValueInputs defaults to true whenever the op did not enumerate
  // specific shape-value inputs (!declaresShapeValueInputs), so only consult it for ops
  // that actually declare VALUE_DEPENDENT_SHAPE or explicit shape-value inputs (matching
  // NativePlanCompiler / NativeDynamicShapePlan). Otherwise every non-value-dependent
  // eager op with >= 1 input is falsely marked value-dependent, blocking converted row
  // calls (describeConvertedRowCall) in evaluateOpOnReferenceLane and eager executors.
  const auto* descriptor = slot.ident.op->getOpDescriptor();
  const bool mayDependOnInputValues =
      slot.hasOpTrait(ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) || descriptor->declaresShapeValueInputs();
  slot.flags.outputShapeDependsOnInputValues =
      slot.hasDynamicOutputSize() ||
      (mayDependOnInputValues &&
       descriptor->hasShapeValueInputs(numInputs, slot.args.iArgs != nullptr ? slot.args.numIArgs : 0, slot.args.bArgs,
                                       slot.args.bArgs != nullptr ? slot.args.numBArgs : 0));
}

int bindEagerPriorOutputs(graph::NativeSlot& slot, int numOutputs) {
  if (numOutputs == 0 || !matmulReadsPriorOutput(slot)) return 0;
  slot.flags.priorOutputInputs = numOutputs;
  return numOutputs;
}

void bindEagerSlot(graph::NativeSlot& slot, const EagerIdentity& identity, graph::Context& block, int numInputs,
                   int numOutputs, int8_t inputSource, graph::RandomGenerator* generator) {
  bindEagerIdentity(slot, identity);
  bindEagerArguments(slot, block);
  bindEagerWiring(slot, numInputs, numOutputs, inputSource);
  slot.runtimeRandomGenerator = generator;
}

void bindEagerContextSlot(graph::NativeSlot& slot, graph::Context& block, LongType opHash, int numOutputs) {
  slot.ident.opHash = opHash;
  slot.args.iArgs = ownedArguments(block.getIArguments(), slot.args.numIArgs);
  slot.args.tArgs = ownedArguments(block.getTArguments(), slot.args.numTArgs);
  slot.args.bArgs = ownedArguments(block.getBArguments(), slot.args.numBArgs);
  slot.args.dArgs = ownedArguments(block.getDArguments(), slot.args.numDArgs);
  slot.args.sArgs = ownedArguments(block.getSArguments(), slot.args.numSArgs);
  // An eager invocation has no future replay: shape controls are fixed for
  // this binding, and are decoded again for the next invocation.
  bindEagerWiring(slot, static_cast<int>(block.width()), numOutputs, graph::SOURCE_CONSTANT);
  slot.runtimeRandomGenerator = &block.randomGenerator();
}

std::vector<NDArray*> eagerContextInputs(graph::Context& block) {
  std::vector<NDArray*> inputs;
  const int width = static_cast<int>(block.width());
  inputs.reserve(static_cast<size_t>(width));
  for (int i = 0; i < width; ++i) inputs.push_back(block.array(i));
  return inputs;
}

// ---------------------------------------------------------------------------
// 3. Invocation
// ---------------------------------------------------------------------------

namespace {
// The caller's per-output demand, as the slot's optionalOutputMask: output k is elided
// when the caller bound it as the elided placeholder (ARRAY_ELIDED_OUTPUT, made only by
// makeElidedOutputPlaceholder), which is exactly what the plan's slot executor and shape
// prepass hand an op for an output the plan elided. An eager invocation owns a fresh slot, so without this
// the plan's elision never reached the descriptor (describeBoundSlot's optionalOutputs)
// and every lane admitted, then failed to bind, the aux outputs the op will not write. A
// genuinely empty output -- a zero extent, or a shape function's ARRAY_EMPTY over positive
// extents (onnx_multi_head_attention's present_key/value over an empty K/V) -- carries no
// flag and stays demanded (elidedOutputPlaceholder, the runtime witness). The witness must agree with the authority
// (planOutputElided over the row and the call's input shapes): a placeholder the operand
// shapes do not justify eliding throws, naming both.
void bindEagerElidedOutputs(graph::NativeSlot& slot, const std::vector<NDArray*>& inputs,
                            const std::vector<NDArray*>& outputs, const KernelSpec* row) {
  const int numOutputs = static_cast<int>(outputs.size());
  if (numOutputs == 0 || slot.wiring.numOutputs != numOutputs) return;
  uint8_t* mask = nullptr;
  for (int k = 0; k < numOutputs; ++k) {
    if (!elidedOutputPlaceholder(outputs[static_cast<size_t>(k)])) continue;
    if (mask == nullptr) mask = new uint8_t[numOutputs]();
    mask[k] = 1;
  }
  slot.wiring.optionalOutputMask = mask;
  if (mask == nullptr) return;
  std::vector<LongType> inputLengths;
  std::vector<int> inputRanks;
  for (NDArray* array : inputs) {
    inputLengths.push_back(array != nullptr && !array->isEmpty() ? array->lengthOf() : 0);
    inputRanks.push_back(array != nullptr ? array->rankOf() : 0);
  }
  for (int k = 0; k < numOutputs; ++k)
    if (mask[k] != 0)
      requireElidedOutputAgreement(planOutputElided(mask, numOutputs, k, row, inputLengths, inputRanks),
                                   outputs[static_cast<size_t>(k)], "eager invocation", k);
}
}  // namespace

EagerInvocation::EagerInvocation(const EagerIdentity& identity, graph::Context& block,
                                 const std::vector<NDArray*>& callOutputs, int8_t inputSource,
                                 graph::RandomGenerator* generator)
    : inputs(eagerContextInputs(block)), outputs(callOutputs), resolvedRow(identity.resolvedRow) {
  bindEagerIdentity(slot, identity);
  bindEagerArguments(slot, block);
  priorOutputInputs = bindEagerPriorOutputs(slot, numOutputs());
  if (priorOutputInputs > 0) inputs.insert(inputs.end(), outputs.begin(), outputs.end());
  bindEagerWiring(slot, numInputs(), numOutputs(), inputSource);
  bindEagerElidedOutputs(slot, inputs, outputs, resolvedRow != nullptr ? resolvedRow : metaOpRow(slot));
  slot.runtimeRandomGenerator = generator;
}

const KernelSpec* eagerRow(const EagerInvocation& call) {
  return call.resolvedRow != nullptr ? call.resolvedRow : metaOpRow(call.slot);
}

SlotDescriptor describeEager(const DeviceProfile& device, const EagerInvocation& call) {
  SlotDescriptor described =
      describeBoundSlot(device, call.slot, call.inputs.empty() ? nullptr : call.inputs.data(), call.numInputs(),
                        call.outputs.empty() ? nullptr : call.outputs.data(), call.numOutputs());
  described.resolvedRow = call.resolvedRow;
  return described;
}

RowDispatch dispatchEager(const DeviceProfile& device, const EagerInvocation& call) {
  return dispatchSlot(describeEager(device, call));
}

std::string admitEager(const std::string& engine, const DeviceProfile& device, const EagerInvocation& call) {
  const RowDispatch dispatch = dispatchEager(device, call);
  AdmissionDeviceScope scope(device);
  return admitOnRegisteredLane(engine, dispatch).text();
}

ConvolutionContract describeEagerConvolutionContract(EagerInvocation& call) {
  const KernelSpec* row = eagerRow(call);
  std::vector<int> inputRanks;
  inputRanks.reserve(call.inputs.size());
  for (NDArray* input : call.inputs) inputRanks.push_back(input != nullptr ? input->rankOf() : -1);
  const ConvolutionBindings bindings = describeConvolutionBindings(row, inputRanks);
  ConvolutionContract contract;
  if (!bindings.supported()) {
    contract.reason = bindings.reason;
    return contract;
  }
  if (call.outputs.empty() || call.outputs[0] == nullptr) {
    contract.reason = "a convolution needs an output";
    return contract;
  }
  const auto arrayAt = [&](int i) -> NDArray* { return i >= 0 && i < call.numInputs() ? call.inputs[i] : nullptr; };
  const auto shapeOf = [](NDArray* a) {
    return a != nullptr ? std::vector<LongType>(a->shapeOf(), a->shapeOf() + a->rankOf()) : std::vector<LongType>();
  };
  const auto typeOf = [](NDArray* a) { return a != nullptr ? a->dataType() : DataType::UNKNOWN; };
  NDArray* weights = arrayAt(bindings.weights);
  // The same pairing as the plan's convolution dispatch: a gradient op is
  // described against its upstream gradient, never its own gradient outputs.
  NDArray* described = bindings.gradient >= 0 ? arrayAt(bindings.gradient) : call.outputs[0];
  // An output-shape row (ConvolutionBindings::outputShape) has no data tensor:
  // its data geometry is the data-gradient output's, its data type the
  // upstream gradient's.
  const bool shaped = bindings.outputShape >= 0;
  NDArray* dataGradient = shaped && bindings.dataGradientOutput >= 0 && bindings.dataGradientOutput < call.numOutputs()
                              ? call.outputs[bindings.dataGradientOutput] : nullptr;
  if (shaped && dataGradient == nullptr) {
    contract.reason = "an output-shape convolution gradient needs its data-gradient output";
    return contract;
  }
  NDArray* data = shaped ? dataGradient : arrayAt(bindings.data);
  if (data == nullptr || described == nullptr) {
    contract.reason = "a convolution needs its data and described operands bound";
    return contract;
  }
  const DataType dataType = shaped ? typeOf(described) : typeOf(data);
  const std::vector<LongType> weightsShape = shapeOf(weights);
  const graph::SlotArgs& args = call.slot.args;
  contract = describeConvolutionContract(row, args.iArgs, args.numIArgs, shapeOf(data), shapeOf(described),
                                         weights != nullptr ? &weightsShape : nullptr, dataType, typeOf(weights),
                                         call.outputs[0]->dataType(), bindings.bias >= 0,
                                         typeOf(arrayAt(bindings.history)));
  if (contract.supported()) contract.bindings = bindings;
  return contract;
}

ConvolutionContract describeEagerConvolutionContract(LongType opHash, graph::Context& block, NDArray* output) {
  EagerInvocation call(eagerOpIdentity(opHash), block, {output}, graph::SOURCE_CONSTANT, nullptr);
  return describeEagerConvolutionContract(call);
}

// ---------------------------------------------------------------------------
// 4. Registration-time coverage
// ---------------------------------------------------------------------------

std::vector<EagerLaneRow> eagerRowsAdmittedOnLane(const std::string& engine, const DeviceProfile& device,
                                                  const std::vector<int>& legacyFamilies) {
  registerBuiltinKernelSpecs();
  std::vector<EagerLaneRow> admitted;
  RegisteredLaneTables lane;
  if (!findLaneTables(engine, lane))
    THROW_EXCEPTION(("eagerRowsAdmittedOnLane: lane " + engine + " registered no KernelLane tables").c_str());

  auto& registrator = ops::OpRegistrator::getInstance();
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr || row->identity != KernelIdentityKind::CANONICAL || row->descriptorHash == 0) continue;
    auto* op = registrator.getOperation(row->descriptorHash);
    if (op == nullptr || op->getOpName() == nullptr) continue;
    const DataType type = admittedProbeType(lane, *row, device, graph::LEGACY_NOT_SET, -1);
    if (type == DataType::UNKNOWN) continue;
    EagerLaneRow entry;
    entry.row = row;
    entry.opHash = row->descriptorHash;
    entry.opName = *op->getOpName();
    entry.admittedType = type;
    admitted.push_back(std::move(entry));
  }

  // Every native legacy tuple (the census's own enumeration of the native
  // switch lists), in (family, opNum) order.
  for (const auto& tuple : nativeCoverageLegacyKeyIndex()) {
    const int family = tuple.first.first;
    const int opNum = tuple.first.second;
    if (std::find(legacyFamilies.begin(), legacyFamilies.end(), family) == legacyFamilies.end()) continue;
    const KernelSpec* row = metaOpRow(0, family, opNum);
    if (row == nullptr) continue;
    const DataType type = admittedProbeType(lane, *row, device, family, opNum);
    if (type == DataType::UNKNOWN) continue;
    EagerLaneRow entry;
    entry.row = row;
    entry.legacyFamily = family;
    entry.legacyOpNum = opNum;
    entry.opName = row->name;
    entry.admittedType = type;
    admitted.push_back(std::move(entry));
  }
  return admitted;
}

}  // namespace kernelspec
}  // namespace sd
