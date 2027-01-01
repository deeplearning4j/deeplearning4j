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

// The live runtime oracles (kernelspec/RuntimeOracles.h) and their replay (dispatch/RuntimeOracleReplay.h).
//
// Every oracle has the same shape:
// 1. Evaluate live with no tape bound, so an oracle asked inside another records nothing of its own (the outer
//    answer covers it).
// 2. Record (oracle, encoded query, encoded answer) on the caller's tape.
// 3. Return the answer.
//
// Replay decodes each recorded query, evaluates the same live function and compares the encoded answers. A
// query's encoding is therefore complete: everything the answer depends on, and nothing else.

#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <graph/Context.h>
#include <graph/DspDiagnostics.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/RuntimeOracleLive.h>
#include <graph/kernelspec/KernelSpecSideLoader.h>
#include <graph/dispatch/RuntimeOracleReplay.h>
#include <graph/dispatch/SlotBinding.h>
#include <graph/kernelspec/EagerLaneHelperEngines.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/kernelspec/KernelDTypeBits.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/ValueText.h>
#include <helpers/BlasHelper.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/KernelSelectionEnvironment.h>
#include <ops/declarable/OpRegistrationEpoch.h>
#include <ops/declarable/LegacyBroadcastBoolOp.h>
#include <ops/declarable/LegacyBroadcastOp.h>
#include <ops/declarable/LegacyIndexReduceOp.h>
#include <ops/declarable/LegacyPairwiseTransformBoolOp.h>
#include <ops/declarable/LegacyPairwiseTransformOp.h>
#include <ops/declarable/LegacyRandomOp.h>
#include <ops/declarable/LegacyReduce3Op.h>
#include <ops/declarable/LegacyReduceBoolOp.h>
#include <ops/declarable/LegacyReduceFloatOp.h>
#include <ops/declarable/LegacyReduceLongOp.h>
#include <ops/declarable/LegacyReduceSameOp.h>
#include <ops/declarable/LegacyScalarBoolOp.h>
#include <ops/declarable/LegacyScalarOp.h>
#include <ops/declarable/LegacyStatsOp.h>
#include <ops/declarable/LegacyTransformAnyOp.h>
#include <ops/declarable/LegacyTransformBoolOp.h>
#include <ops/declarable/LegacyTransformFloatOp.h>
#include <ops/declarable/LegacyTransformSameOp.h>
#include <ops/declarable/LegacyTransformStrictOp.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/Environment.h>
#include <system/env_functions.h>
#ifdef SD_CUDA
#include <execution/cuda/LaunchDims.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// ── Evaluation and recording ────────────────────────────────────────────────

template <typename Evaluate>
auto quietly(Evaluate&& evaluate) -> decltype(evaluate()) {
  EmissionOracleScope quiet(nullptr);
  return evaluate();
}

std::vector<bool> boolArgs(const std::vector<uint8_t>& bArgs) {
  std::vector<bool> result;
  result.reserve(bArgs.size());
  for (uint8_t b : bArgs) result.push_back(b != 0);
  return result;
}

void writeBytes(ValueTextWriter& out, const std::vector<uint8_t>& values) {
  out.integer(static_cast<long long>(values.size()));
  for (uint8_t value : values) out.integer(value);
}

std::vector<uint8_t> readBytes(ValueTextReader& in) {
  std::vector<uint8_t> values(in.count());
  for (uint8_t& value : values) value = static_cast<uint8_t>(in.integer());
  return values;
}

std::string flagText(bool value) { return value ? "1" : "0"; }

void writeLongs(ValueTextWriter& out, const std::vector<LongType>& values) {
  out.integer(static_cast<long long>(values.size()));
  for (LongType value : values) out.integer(static_cast<long long>(value));
}

std::vector<LongType> readLongs(ValueTextReader& in) {
  std::vector<LongType> values(in.count());
  for (LongType& value : values) value = static_cast<LongType>(in.integer());
  return values;
}

// T-arguments by their exact bits: a policy compares them exactly (im2col's +0.0 fill), so the query must too.
void writeDoubleBits(ValueTextWriter& out, const std::vector<double>& values) {
  out.integer(static_cast<long long>(values.size()));
  for (double value : values) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    out.integer(static_cast<long long>(bits));
  }
}

std::vector<double> readDoubleBits(ValueTextReader& in) {
  std::vector<double> values(in.count());
  for (double& value : values) {
    const uint64_t bits = static_cast<uint64_t>(in.integer());
    std::memcpy(&value, &bits, sizeof(value));
  }
  return values;
}

// A native sample call (RuntimeOracleLive.h's NativeSampleCallIdentity), in the one order readSampleCall reads.
void writeSampleCall(ValueTextWriter& out, const NativeSampleCallIdentity& call) {
  out.integer(static_cast<long long>(call.opHash));
  out.integer(call.legacyOpType);
  out.integer(call.legacyOpNum);
  out.integer(static_cast<long long>(call.iArgs.size()));
  for (LongType value : call.iArgs) out.integer(static_cast<long long>(value));
  out.integer(static_cast<long long>(call.tArgBits.size()));
  for (uint64_t bits : call.tArgBits) out.integer(static_cast<long long>(bits));
  writeBytes(out, call.bArgs);
  out.types(call.dArgs);
  out.integer(static_cast<long long>(call.sArgs.size()));
  for (const std::string& value : call.sArgs) out.text(value);
  out.types(call.inputTypes);
  out.integer(static_cast<long long>(call.inputShapes.size()));
  for (const std::vector<LongType>& shape : call.inputShapes) {
    out.integer(static_cast<long long>(shape.size()));
    for (LongType extent : shape) out.integer(static_cast<long long>(extent));
  }
}

// What a native dtype mask was derived from (RuntimeOracleLive.h's NativeDtypeMaskQuestion): the nativeDtypeMask
// oracle's query. The source and the descriptor hash, then the source's own fields.
void writeDtypeMaskQuestion(ValueTextWriter& out, const NativeDtypeMaskQuestion& question);

NativeSampleCallIdentity readSampleCall(ValueTextReader& in) {
  NativeSampleCallIdentity call;
  call.opHash = static_cast<LongType>(in.integer());
  call.legacyOpType = static_cast<int>(in.integer());
  call.legacyOpNum = static_cast<int>(in.integer());
  call.iArgs.resize(in.count());
  for (LongType& value : call.iArgs) value = static_cast<LongType>(in.integer());
  call.tArgBits.resize(in.count());
  for (uint64_t& bits : call.tArgBits) bits = static_cast<uint64_t>(in.integer());
  call.bArgs = readBytes(in);
  call.dArgs = in.types();
  call.sArgs.resize(in.count());
  for (std::string& value : call.sArgs) value = in.text();
  call.inputTypes = in.types();
  call.inputShapes.resize(in.count());
  for (std::vector<LongType>& shape : call.inputShapes) {
    shape.resize(in.count());
    for (LongType& extent : shape) extent = static_cast<LongType>(in.integer());
  }
  return call;
}

// ── Native op definitions ───────────────────────────────────────────────────

OpDefinitionFacts factsOf(ops::DeclarableOp* op) {
  OpDefinitionFacts facts;
  ops::OpDescriptor* descriptor = op != nullptr ? op->getOpDescriptor() : nullptr;
  if (descriptor == nullptr) return facts;
  facts.found = true;
  facts.name = op->getOpName() != nullptr ? *op->getOpName() : std::string();
  facts.hash = descriptor->getHash();
  facts.traits = descriptor->getTraits64();
  facts.structuralIArgs = descriptor->getNumberOfStructuralIArgs();
  facts.numOutputs = descriptor->getNumberOfOutputs();
  facts.declaresValueInputs = descriptor->hasValueInputs();
  facts.declaresShapeValueInputs = descriptor->declaresShapeValueInputs();
  return facts;
}

std::string encodeFacts(const OpDefinitionFacts& facts) {
  ValueTextWriter out;
  out.flag(facts.found);
  out.text(facts.name);
  out.integer(facts.hash);
  out.integer(static_cast<long long>(facts.traits));
  out.integer(facts.structuralIArgs);
  out.integer(facts.numOutputs);
  out.flag(facts.declaresValueInputs);
  out.flag(facts.declaresShapeValueInputs);
  return out.str();
}

ops::OpDescriptor* descriptorNamed(const std::string& name) {
  ops::DeclarableOp* op = ops::OpRegistrator::getInstance().getOperation(name.c_str());
  return op != nullptr ? op->getOpDescriptor() : nullptr;
}

ops::OpDescriptor* descriptorHashed(LongType hash) {
  if (hash == 0) return nullptr;
  ops::DeclarableOp* op = ops::OpRegistrator::getInstance().getOperation(hash);
  return op != nullptr ? op->getOpDescriptor() : nullptr;
}

OpDefinitionFacts liveFacts(const std::string& name) {
  return factsOf(ops::OpRegistrator::getInstance().getOperation(name.c_str()));
}

OpDefinitionFacts liveFactsByHash(LongType hash) {
  return hash == 0 ? OpDefinitionFacts() : factsOf(ops::OpRegistrator::getInstance().getOperation(hash));
}

bool liveIsValueInput(const std::string& name, int index, const std::vector<uint8_t>& bArgs) {
  ops::OpDescriptor* descriptor = descriptorNamed(name);
  return descriptor != nullptr && descriptor->hasValueInputs() && descriptor->isValueInput(index, boolArgs(bArgs));
}

DataType liveValueInputComputeType(const std::string& name, DataType outputType,
                                   const std::vector<DataType>& inputTypes, const std::vector<uint8_t>& bArgs) {
  ops::OpDescriptor* descriptor = descriptorNamed(name);
  if (descriptor == nullptr || !descriptor->hasValueInputs()) return DataType::UNKNOWN;
  return descriptor->valueInputComputeType(outputType, inputTypes, boolArgs(bArgs));
}

// The FP8 legalization `descriptor` declares (OpDescriptor.h's Fp8Legalization): every mode a call may take, and
// whether it names an FP8 type itself. Not found for no descriptor.
OpFp8LegalizationFacts fp8LegalizationOf(ops::OpDescriptor* descriptor) {
  OpFp8LegalizationFacts facts;
  if (descriptor == nullptr) return facts;
  facts.found = true;
  if (descriptor->mayTakeFp8Legalization(ops::Fp8Legalization::NONE)) facts.possibleModes |= kFp8ModeNone;
  if (descriptor->mayTakeFp8Legalization(ops::Fp8Legalization::STORAGE_COPY))
    facts.possibleModes |= kFp8ModeStorageCopy;
  if (descriptor->mayTakeFp8Legalization(ops::Fp8Legalization::WIDEN_COMPUTE))
    facts.possibleModes |= kFp8ModeWidenCompute;
  if (descriptor->mayTakeFp8Legalization(ops::Fp8Legalization::ACCUMULATOR))
    facts.possibleModes |= kFp8ModeAccumulator;
  facts.namesFp8Type = descriptor->namesFp8Type();
  return facts;
}

// The FP8 legalization of the op registered under `name`.
OpFp8LegalizationFacts liveFp8Legalization(const std::string& name) { return fp8LegalizationOf(descriptorNamed(name)); }

// The mode the op registered under `hash` takes for one call (OpDescriptor::fp8LegalizationFor, which throws, naming the
// op, when its policy picks a mode it did not declare possible). 0 for no registered op.
uint8_t liveFp8CallMode(LongType hash, const std::vector<DataType>& inputTypes, const std::vector<DataType>& outputTypes,
                        const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                        const std::vector<uint8_t>& bArgs) {
  ops::OpDescriptor* descriptor = descriptorHashed(hash);
  if (descriptor == nullptr) return 0;
  switch (descriptor->fp8LegalizationFor(inputTypes, outputTypes, iArgs, tArgs, boolArgs(bArgs))) {
    case ops::Fp8Legalization::NONE: return kFp8ModeNone;
    case ops::Fp8Legalization::STORAGE_COPY: return kFp8ModeStorageCopy;
    case ops::Fp8Legalization::WIDEN_COMPUTE: return kFp8ModeWidenCompute;
    case ops::Fp8Legalization::ACCUMULATOR: return kFp8ModeAccumulator;
  }
  return 0;
}

std::string encodeFp8Legalization(const OpFp8LegalizationFacts& facts) {
  ValueTextWriter out;
  out.flag(facts.found);
  out.integer(facts.possibleModes);
  out.flag(facts.namesFp8Type);
  return out.str();
}

std::string encodeFp8Call(const OpFp8CallFacts& facts) {
  ValueTextWriter out;
  out.flag(facts.legalization.found);
  out.integer(facts.legalization.possibleModes);
  out.flag(facts.legalization.namesFp8Type);
  out.integer(static_cast<long long>(facts.valueInputs));
  out.integer(static_cast<long long>(facts.valueCompute));
  return out.str();
}

bool liveUsesInputValuesForShape(LongType hash, int index, int numInputs, int numIArgs,
                                 const std::vector<uint8_t>& bArgs) {
  ops::OpDescriptor* descriptor = descriptorHashed(hash);
  if (descriptor == nullptr || !descriptor->declaresShapeValueInputs()) return false;
  bool* flags = bArgs.empty() ? nullptr : new bool[bArgs.size()];
  for (size_t i = 0; i < bArgs.size(); ++i) flags[i] = bArgs[i] != 0;
  const bool uses =
      descriptor->usesInputValuesForShape(index, numInputs, numIArgs, flags, static_cast<int>(bArgs.size()));
  delete[] flags;
  return uses;
}

ops::InputRole liveInputRole(LongType hash, int index, int numInputs, int numIArgs, const std::vector<uint8_t>& bArgs) {
  ops::OpDescriptor* descriptor = descriptorHashed(hash);
  if (descriptor == nullptr) return ops::InputRole::DATA;
  return descriptor->inputRole(index, numInputs, numIArgs, boolArgs(bArgs));
}

template <typename LegacyOp, typename Result, typename Read>
Result readLegacyWrapper(int opNum, const Read& read) {
  // The real wrapper, including its per-op-number descriptor policy (addTraits(), VALUE inputs, FP8 legalization).
  // Run initializeDescriptor() so wrappers that declare types in registerTypes() (e.g. LegacyTransformFloatOp)
  // receive the same registered types and FP8 default legalization DeclarableOp::execute sees at runtime.
  LegacyOp op(opNum);
  op.initializeDescriptor();
  return read(*op.getOpDescriptor());
}

// `read` applied to the descriptor of the legacy wrapper that runs (family, opNum); `absent` for a family no wrapper
// runs. Every legacy wrapper registers under the one "LegacyOp" name, so its per-op-number policy is reached only
// here, never by a name lookup. One switch for every oracle that reads a wrapper.
template <typename Result, typename Read>
Result withLegacyWrapper(int family, int opNum, Result absent, const Read& read) {
  switch (family) {
    case graph::LEGACY_TRANSFORM_SAME: return readLegacyWrapper<ops::LegacyTransformSameOp, Result>(opNum, read);
    case graph::LEGACY_TRANSFORM_STRICT: return readLegacyWrapper<ops::LegacyTransformStrictOp, Result>(opNum, read);
    case graph::LEGACY_TRANSFORM_FLOAT: return readLegacyWrapper<ops::LegacyTransformFloatOp, Result>(opNum, read);
    case graph::LEGACY_TRANSFORM_BOOL: return readLegacyWrapper<ops::LegacyTransformBoolOp, Result>(opNum, read);
    case graph::LEGACY_TRANSFORM_ANY: return readLegacyWrapper<ops::LegacyTransformAnyOp, Result>(opNum, read);
    case graph::LEGACY_SCALAR: return readLegacyWrapper<ops::LegacyScalarOp, Result>(opNum, read);
    case graph::LEGACY_PAIRWISE_TRANSFORM: return readLegacyWrapper<ops::LegacyPairwiseTransformOp, Result>(opNum, read);
    case graph::LEGACY_SCALAR_BOOL: return readLegacyWrapper<ops::LegacyScalarBoolOp, Result>(opNum, read);
    case graph::LEGACY_PAIRWISE_BOOL: return readLegacyWrapper<ops::LegacyPairwiseTransformBoolOp, Result>(opNum, read);
    case graph::LEGACY_REDUCE_FLOAT: return readLegacyWrapper<ops::LegacyReduceFloatOp, Result>(opNum, read);
    case graph::LEGACY_REDUCE_SAME: return readLegacyWrapper<ops::LegacyReduceSameOp, Result>(opNum, read);
    case graph::LEGACY_REDUCE_BOOL: return readLegacyWrapper<ops::LegacyReduceBoolOp, Result>(opNum, read);
    case graph::LEGACY_REDUCE_LONG: return readLegacyWrapper<ops::LegacyReduceLongOp, Result>(opNum, read);
    case graph::LEGACY_REDUCE3: return readLegacyWrapper<ops::LegacyReduce3Op, Result>(opNum, read);
    case graph::LEGACY_STATS: return readLegacyWrapper<ops::LegacyStatsOp, Result>(opNum, read);
    case graph::LEGACY_INDEX_REDUCE: return readLegacyWrapper<ops::LegacyIndexReduceOp, Result>(opNum, read);
    case graph::LEGACY_BROADCAST: return readLegacyWrapper<ops::LegacyBroadcastOp, Result>(opNum, read);
    case graph::LEGACY_BROADCAST_BOOL: return readLegacyWrapper<ops::LegacyBroadcastBoolOp, Result>(opNum, read);
    case graph::LEGACY_RANDOM: return readLegacyWrapper<ops::LegacyRandomOp, Result>(opNum, read);
    // The typed integer families take the wrapper of the legacy op that runs their kernel. Identity is still the
    // explicit negative family, never a dtype inference.
    case graph::LEGACY_BROADCAST_INT: return readLegacyWrapper<ops::LegacyBroadcastOp, Result>(opNum, read);
    case graph::LEGACY_PAIRWISE_INT: return readLegacyWrapper<ops::LegacyPairwiseTransformOp, Result>(opNum, read);
    case graph::LEGACY_SCALAR_INT: return readLegacyWrapper<ops::LegacyScalarOp, Result>(opNum, read);
  }
  return absent;  // unreachable for a validated family
}

uint64_t liveLegacyWrapperTraits(int family, int opNum) {
  return withLegacyWrapper<uint64_t>(family, opNum, 0,
                                     [](ops::OpDescriptor& descriptor) { return descriptor.getTraits64(); });
}

// The FP8 facts of legacy (family, opNum)'s call (inputTypes) -> outputType, from its own wrapper: its legalization,
// its VALUE positions at no B-arguments (a legacy wrapper takes none), and the type those convert to.
OpFp8CallFacts liveLegacyFp8Call(int family, int opNum, DataType outputType, const std::vector<DataType>& inputTypes) {
  return withLegacyWrapper<OpFp8CallFacts>(family, opNum, OpFp8CallFacts(), [&](ops::OpDescriptor& descriptor) {
    OpFp8CallFacts facts;
    facts.legalization = fp8LegalizationOf(&descriptor);
    if (descriptor.hasValueInputs()) {
      const std::vector<bool> noBArgs;
      for (size_t i = 0; i < inputTypes.size() && i < 32; ++i)
        if (descriptor.isValueInput(static_cast<int>(i), noBArgs)) facts.valueInputs |= 1u << i;
      if (facts.valueInputs != 0) facts.valueCompute = descriptor.valueInputComputeType(outputType, inputTypes, noBArgs);
    }
    return facts;
  });
}

std::string encodeRowCallOutputs(bool ok, const std::string& reason, const std::vector<SlotOperand>& outputs) {
  ValueTextWriter out;
  out.flag(ok);
  out.text(reason);
  out.operands(outputs);
  return out.str();
}

// ── Native platform-helper admission ────────────────────────────────────────

// The identity of one helper question: the op, the engine, and everything the probe call binds (operand dtypes,
// extents, orders and known values, and the arguments). Admission asks the same question for every census dtype
// cell and every recompile of a slot, so the answer is computed once per key.
std::string helperProbeKey(const SlotDescriptor& slot, samediff::Engine engine) {
  std::string key = std::to_string(slot.opHash) + "/" + std::to_string(static_cast<int>(engine));
  const auto operands = [&key](const std::vector<SlotOperand>& list, char tag) {
    for (const SlotOperand& operand : list) {
      key += tag;
      key += std::to_string(static_cast<int>(operandLiveType(operand)));
      key += operand.order;
      for (LongType extent : operand.shape) key += "," + std::to_string(extent);
      if (operand.valuesKnown) {
        key += "=";
        for (double value : operand.values) key += std::to_string(value) + ",";
      }
    }
  };
  operands(slot.inputs, 'I');
  operands(slot.outputs, 'O');
  key += "|i";
  for (LongType v : slot.iArgs) key += std::to_string(v) + ",";
  key += "|t";
  for (double v : slot.tArgs) key += std::to_string(v) + ",";
  key += "|b";
  for (uint8_t v : slot.bArgs) key += v != 0 ? '1' : '0';
  key += "|d";
  for (DataType v : slot.dArgs) key += std::to_string(static_cast<int>(v)) + ",";
  key += "|s";
  for (const std::string& v : slot.sArgs) key += v + "\x1f";
  return key;
}

// The call a SlotDescriptor describes, bound the way native dispatch binds it (DeclarableOp::execute ->
// KernelDispatchHelper):
// - one array per operand at the operand's live dtype and extents;
// - the slot's own arguments.
// An operand whose values the descriptor holds is given them (describedValueArray), since an isUsable check may
// read a shape control. Every other operand is shape-only, with no buffer: the same operands rowCallOutputs hands
// a shape function, so asking a helper never allocates the call's tensors.
// Every array is dense in the operand's order. A helper that only admits dense operands is therefore asked about a
// dense call. That can make the caller decline a call native would run on libnd4j's own kernel, but never admit
// one native hands to the helper.
class HelperProbeCall {
 public:
  explicit HelperProbeCall(const SlotDescriptor& slot) : context_(1) {
    for (size_t i = 0; i < slot.inputs.size(); ++i) {
      arrays_.push_back(operandArray(slot.inputs[i]));
      context_.setInputArray(static_cast<int>(i), arrays_.back());
    }
    for (size_t k = 0; k < slot.outputs.size(); ++k) {
      arrays_.push_back(operandArray(slot.outputs[k]));
      context_.setOutputArray(static_cast<int>(k), arrays_.back());
    }
    bindSlotArguments(context_, slot);
  }
  ~HelperProbeCall() {
    for (NDArray* array : arrays_) delete array;
  }
  HelperProbeCall(const HelperProbeCall&) = delete;
  HelperProbeCall& operator=(const HelperProbeCall&) = delete;

  graph::Context& context() { return context_; }

 private:
  static NDArray* operandArray(const SlotOperand& operand) {
    const DataType live = operandLiveType(operand);
    if (operand.valuesKnown && static_cast<LongType>(operand.values.size()) == operand.elements())
      return describedValueArray(operand, live);
    auto& shapes = ConstantShapeHelper::getInstance();
    std::vector<LongType> shape = operand.shape;
    const LongType* info = operand.empty() ? shapes.emptyShapeInfoWithShape(live, shape)
                                           : shapes.createShapeInfo(live, operand.order, shape);
    return new NDArray(nullptr, const_cast<LongType*>(info), LaunchContext::defaultContext(), false, 0);
  }

  graph::Context context_;
  std::vector<NDArray*> arrays_;
};

// Whether `helper` accepts the call `slot` describes, asked exactly as native dispatch asks it
// (selectUsableHelpers: PlatformHelper::isUsableWithVersionCheck). The answer is cached per helperProbeKey; the
// cache sits below the oracle's recording point, so a cached answer is still recorded. Two cases answer "accepts":
// - a probe the helper itself re-enters on this thread (a derived helper resolving its mapping describes the same
//   slot again);
// - a probe that throws.
// The caller then keeps the conservative decline rather than admit a call native might hand to the helper.
bool helperAcceptsCall(ops::platforms::PlatformHelper* helper, const SlotDescriptor& slot, samediff::Engine engine) {
  static thread_local bool probing = false;
  if (probing) return true;
  static std::mutex cacheMutex;
  static std::unordered_map<std::string, bool> cache;
  const std::string key = helperProbeKey(slot, engine);
  {
    std::lock_guard<std::mutex> lock(cacheMutex);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }
  bool accepts = true;
  probing = true;
  try {
    HelperProbeCall call(slot);
    accepts = helper->isUsableWithVersionCheck(call.context());
  } catch (const std::exception&) {
    accepts = true;
  }
  probing = false;
  std::lock_guard<std::mutex> lock(cacheMutex);
  cache.emplace(key, accepts);
  return accepts;
}

// env_helpersAllowed is the one helper gate native execution reads (DeclarableOp::execute, OpRegistrator). It also
// honours a BlasHelper::ThreadDelegationOff scope, under which native runs libnd4j's own kernel and no helper is
// the reference.
int liveNativeHelperEngine(const SlotDescriptor& slot) {
  auto& env = Environment::getInstance();
  if (!sd::env_helpersAllowed() || slot.opHash == 0) return -1;
  auto& registrator = ops::OpRegistrator::getInstance();
  if (!registrator.hasAnyHelper(slot.opHash)) return -1;
  const samediff::Engine* engines = nullptr;
  const int count = ops::platforms::KernelDispatchHelper::helperEngines(engines);
  for (int i = 0; i < count; ++i) {
    const samediff::Engine engine = engines[i];
    // Not probed: a lane-backed helper engine (EagerLaneHelperEngines.h; the MLIR helper admits the row through the
    // CPU-MLIR lane) would re-enter this very check for the same row.
    if (!eagerLaneOfHelperEngine(engine).empty()) continue;
    if (!ops::platforms::KernelDispatchHelper::helperEngineEnabled(engine, env.isUseONEDNN(), env.isUseMPS(),
                                                                   env.isUseAccelerate()) ||
        ops::platforms::KernelSelectionEnvironment::isEngineDisabled(engine))
      continue;
    ops::platforms::PlatformHelper* helper = registrator.findPlatformHelper(slot.opHash, engine);
    if (helper == nullptr || !helperAcceptsCall(helper, slot, engine)) continue;
    return static_cast<int>(engine);
  }
  return -1;
}

// ── Process configuration ───────────────────────────────────────────────────

bool liveEnvironmentVariable(const std::string& name, std::string& value) {
  const char* text = std::getenv(name.c_str());
  if (text == nullptr) {
    value.clear();
    return false;
  }
  value = text;
  return true;
}

std::string encodeEnvironmentVariable(bool present, const std::string& value) {
  ValueTextWriter out;
  out.flag(present);
  out.text(value);
  return out.str();
}

bool liveFp16Compute() { return Environment::getInstance().dspFp16Compute(); }

bool liveTf32() {
  auto& environment = Environment::getInstance();
  return environment.cublasTf32Enabled() || environment.tritonTf32Enabled();
}

bool liveFusionScoring() { return Environment::getInstance().tritonFusionScoring(); }

DataType liveDefaultFloatDataType() { return Environment::getInstance().defaultFloatDataType(); }

bool liveBlasDelegationOff() { return BlasHelper::delegationOff(); }

bool liveHostBlasGemm(DataType type) { return sd::env_isEnableBlas() && BlasHelper::getInstance().hasGEMM(type); }

int liveFusedGqaDecodeThreads(int qHeads, int batch, int seqK, int headDim, int dtypeSize) {
#ifdef SD_CUDA
  const dim3 launch = getFusedGQADecodeDims(qHeads, batch, seqK, headDim, dtypeSize);
  return static_cast<int>(launch.y);
#else
  (void)qHeads;
  (void)batch;
  (void)seqK;
  (void)headDim;
  (void)dtypeSize;
  return 0;
#endif
}

int liveFusedCausalSoftmaxThreads(LongType numRows, LongType seqKV, int accSize) {
#ifdef SD_CUDA
  const dim3 launch = getFusedCausalSoftmaxDims(numRows, seqKV, accSize);
  return static_cast<int>(launch.y);
#else
  (void)numRows;
  (void)seqKV;
  (void)accSize;
  return 0;
#endif
}

// ── Replay ──────────────────────────────────────────────────────────────────

using Evaluator = std::string (*)(ValueTextReader& query);

std::string replayOpFacts(ValueTextReader& q) { return encodeFacts(liveFacts(q.text())); }

std::string replayOpFactsByHash(ValueTextReader& q) {
  return encodeFacts(liveFactsByHash(static_cast<LongType>(q.integer())));
}

std::string replayIsValueInput(ValueTextReader& q) {
  const std::string name = q.text();
  const int index = static_cast<int>(q.integer());
  const std::vector<uint8_t> bArgs = readBytes(q);
  return flagText(liveIsValueInput(name, index, bArgs));
}

std::string replayValueInputComputeType(ValueTextReader& q) {
  const std::string name = q.text();
  const DataType outputType = static_cast<DataType>(q.integer());
  const std::vector<DataType> inputTypes = q.types();
  const std::vector<uint8_t> bArgs = readBytes(q);
  return std::to_string(static_cast<int>(liveValueInputComputeType(name, outputType, inputTypes, bArgs)));
}

std::string replayFp8Legalization(ValueTextReader& q) { return encodeFp8Legalization(liveFp8Legalization(q.text())); }

std::string replayFp8CallMode(ValueTextReader& q) {
  const LongType hash = static_cast<LongType>(q.integer());
  const std::vector<DataType> inputTypes = q.types();
  const std::vector<DataType> outputTypes = q.types();
  const std::vector<LongType> iArgs = readLongs(q);
  const std::vector<double> tArgs = readDoubleBits(q);
  const std::vector<uint8_t> bArgs = readBytes(q);
  if (q.failed()) return std::string();
  return std::to_string(static_cast<int>(liveFp8CallMode(hash, inputTypes, outputTypes, iArgs, tArgs, bArgs)));
}

std::string replayLegacyFp8Call(ValueTextReader& q) {
  const int family = static_cast<int>(q.integer());
  const int opNum = static_cast<int>(q.integer());
  const DataType outputType = static_cast<DataType>(q.integer());
  const std::vector<DataType> inputTypes = q.types();
  return encodeFp8Call(liveLegacyFp8Call(family, opNum, outputType, inputTypes));
}

std::string replayUsesInputValuesForShape(ValueTextReader& q) {
  const LongType hash = static_cast<LongType>(q.integer());
  const int index = static_cast<int>(q.integer());
  const int numInputs = static_cast<int>(q.integer());
  const int numIArgs = static_cast<int>(q.integer());
  const std::vector<uint8_t> bArgs = readBytes(q);
  return flagText(liveUsesInputValuesForShape(hash, index, numInputs, numIArgs, bArgs));
}

std::string replayInputRole(ValueTextReader& q) {
  const LongType hash = static_cast<LongType>(q.integer());
  const int index = static_cast<int>(q.integer());
  const int numInputs = static_cast<int>(q.integer());
  const int numIArgs = static_cast<int>(q.integer());
  const std::vector<uint8_t> bArgs = readBytes(q);
  return std::to_string(static_cast<int>(liveInputRole(hash, index, numInputs, numIArgs, bArgs)));
}

std::string replayLegacyWrapperTraits(ValueTextReader& q) {
  const int family = static_cast<int>(q.integer());
  const int opNum = static_cast<int>(q.integer());
  return std::to_string(static_cast<long long>(liveLegacyWrapperTraits(family, opNum)));
}

std::string replayRowCallOutputs(ValueTextReader& q) {
  const SlotDescriptor call = q.slot();
  const std::vector<SlotOperand> operands = q.operands();
  if (q.failed()) return std::string();
  std::vector<SlotOperand> outputs;
  std::string reason;
  const bool ok = evaluateRowCallOutputs(call, operands, outputs, reason);
  return encodeRowCallOutputs(ok, reason, outputs);
}

std::string replayNativeRowSampleOutputType(ValueTextReader& q) {
  const std::string rowName = q.text();
  const DataType dtype = static_cast<DataType>(q.integer());
  std::vector<int64_t> iArgValues(q.count());
  for (int64_t& value : iArgValues) value = static_cast<int64_t>(q.integer());
  const NativeSampleCallIdentity recorded = readSampleCall(q);
  if (q.failed()) return std::string();
  registerBuiltinKernelSpecs();
  const KernelSpec* registered = KernelSpecRegistry::getInstance().find(rowName);
  // A row no longer registered under its name cannot be asked, so its answer cannot be the recorded one.
  if (registered == nullptr) return std::string("unregistered");
  // The query names the iArg defaults the asked row held. A retyped copy of the registered row (an output-type iArg
  // set to another type code) is asked again as that same copy; a row whose iArg count changed cannot be.
  if (registered->iArgDefaults.size() != iArgValues.size()) return std::string("iArg arity changed");
  bool retyped = false;
  for (size_t k = 0; k < iArgValues.size(); ++k)
    retyped = retyped || registered->iArgDefaults[k].defaultValue != iArgValues[k];
  NativeSampleCallIdentity call;
  DataType type = DataType::UNKNOWN;
  if (retyped) {
    KernelSpec copy = *registered;
    for (size_t k = 0; k < iArgValues.size(); ++k) copy.iArgDefaults[k].defaultValue = iArgValues[k];
    type = evaluateNativeRowSampleOutputType(copy, dtype, call);
  } else {
    type = evaluateNativeRowSampleOutputType(*registered, dtype, call);
  }
  // The row now makes another call (its signatures moved the probe's input types, or its op, arguments or literals
  // changed): a different question, so the recorded answer is not its answer.
  if (call != recorded) return std::string("call changed");
  return std::to_string(static_cast<int>(type));
}

void writeDtypeMaskQuestion(ValueTextWriter& out, const NativeDtypeMaskQuestion& question) {
  out.integer(static_cast<long long>(question.source));
  out.integer(static_cast<long long>(question.descriptorHash));
  switch (question.source) {
    case NativeDtypeMaskQuestion::Source::NONE:
      break;
    case NativeDtypeMaskQuestion::Source::LEGACY:
      out.integer(question.legacyFamily);
      out.integer(question.legacyOpNum);
      break;
    case NativeDtypeMaskQuestion::Source::REGISTERED:
      out.text(question.rowName);
      break;
    case NativeDtypeMaskQuestion::Source::UNREGISTERED:
      out.text(question.rowName);
      out.integer(static_cast<long long>(question.calls.size()));
      for (const NativeSampleCallIdentity& call : question.calls) writeSampleCall(out, call);
      break;
  }
}

// Re-derives a native dtype mask from the source the query names (RuntimeOracleLive.h's NativeDtypeMaskQuestion).
std::string replayNativeDtypeMask(ValueTextReader& q) {
  const auto source = static_cast<NativeDtypeMaskQuestion::Source>(q.integer());
  const LongType hash = static_cast<LongType>(q.integer());
  switch (source) {
    case NativeDtypeMaskQuestion::Source::NONE: {
      if (q.failed()) return std::string();
      // A non-legacy row without a descriptor hash admits nothing. Otherwise the op must still be unregistered.
      if (hash == 0) return std::string("0");
      ops::DeclarableOp* op = ops::OpRegistrator::getInstance().getOperation(hash);
      return op == nullptr || op->getOpDescriptor() == nullptr ? std::string("0") : std::string("op registered");
    }
    case NativeDtypeMaskQuestion::Source::LEGACY: {
      KernelSpec legacy;
      legacy.identity = KernelIdentityKind::LEGACY;
      legacy.legacyFamily = static_cast<int>(q.integer());
      legacy.legacyOpNum = static_cast<int>(q.integer());
      if (q.failed()) return std::string();
      NativeDtypeMaskQuestion question;
      return std::to_string(evaluateNativeDtypeMask(legacy, question));
    }
    case NativeDtypeMaskQuestion::Source::REGISTERED: {
      const std::string rowName = q.text();
      if (q.failed()) return std::string();
      registerBuiltinKernelSpecs();
      // The op's registry row must still be the one the mask was derived from.
      const KernelSpec* registered = KernelSpecRegistry::getInstance().find(hash);
      if (registered == nullptr || registered->name != rowName) return std::string("registered row changed");
      NativeDtypeMaskQuestion question;
      const uint32_t mask = evaluateNativeDtypeMask(*registered, question);
      if (question.source != NativeDtypeMaskQuestion::Source::REGISTERED || question.rowName != rowName)
        return std::string("registered row changed");
      return std::to_string(mask);
    }
    case NativeDtypeMaskQuestion::Source::UNREGISTERED: {
      const std::string rowName = q.text();
      std::vector<NativeSampleCallIdentity> recorded(q.count());
      for (NativeSampleCallIdentity& call : recorded) call = readSampleCall(q);
      if (q.failed()) return std::string();
      registerBuiltinKernelSpecs();
      // The asked row was no registry row; the row registered under its name now is asked the same calls.
      const KernelSpec* row = KernelSpecRegistry::getInstance().find(rowName);
      if (row == nullptr) return std::string("unregistered");
      uint32_t mask = 0;
      size_t next = 0;
      for (const auto& bit : kernelDTypeBitNames()) {
        const DataType dt = kernelDTypeBitToDataType(bit.first);
        if (dt == DataType::UNKNOWN) continue;
        NativeSampleCallIdentity call;
        const DataType type = evaluateNativeRowSampleOutputType(*row, dt, call);
        if (next >= recorded.size() || call != recorded[next]) return std::string("call changed");
        ++next;
        if (type != DataType::UNKNOWN) mask |= bit.first;
      }
      if (next != recorded.size()) return std::string("call changed");
      return std::to_string(mask);
    }
  }
  q.fail("native.dtypeMask names an unknown source " + std::to_string(static_cast<int>(source)));
  return std::string();
}

std::string replayNativeHelperEngine(ValueTextReader& q) {
  const SlotDescriptor slot = q.slot();
  if (q.failed()) return std::string();
  return std::to_string(liveNativeHelperEngine(slot));
}

std::string replayEnvironmentVariable(ValueTextReader& q) {
  std::string value;
  const bool present = liveEnvironmentVariable(q.text(), value);
  return encodeEnvironmentVariable(present, value);
}

std::string replayFp16Compute(ValueTextReader&) { return flagText(liveFp16Compute()); }
std::string replayTf32(ValueTextReader&) { return flagText(liveTf32()); }
std::string replayFusionScoring(ValueTextReader&) { return flagText(liveFusionScoring()); }
std::string replayDefaultFloatDataType(ValueTextReader&) {
  return std::to_string(static_cast<int>(liveDefaultFloatDataType()));
}
std::string replayBlasDelegationOff(ValueTextReader&) { return flagText(liveBlasDelegationOff()); }
std::string replayHostBlasGemm(ValueTextReader& q) {
  return flagText(liveHostBlasGemm(static_cast<DataType>(q.integer())));
}

std::string replayFusedGqaDecodeThreads(ValueTextReader& q) {
  const int qHeads = static_cast<int>(q.integer());
  const int batch = static_cast<int>(q.integer());
  const int seqK = static_cast<int>(q.integer());
  const int headDim = static_cast<int>(q.integer());
  const int dtypeSize = static_cast<int>(q.integer());
  return std::to_string(liveFusedGqaDecodeThreads(qHeads, batch, seqK, headDim, dtypeSize));
}

std::string replayFusedCausalSoftmaxThreads(ValueTextReader& q) {
  const LongType numRows = static_cast<LongType>(q.integer());
  const LongType seqKV = static_cast<LongType>(q.integer());
  const int accSize = static_cast<int>(q.integer());
  return std::to_string(liveFusedCausalSoftmaxThreads(numRows, seqKV, accSize));
}

const std::map<std::string, Evaluator>& evaluators() {
  static const std::map<std::string, Evaluator> table = {
      {kOracleOpFacts, &replayOpFacts},
      {kOracleOpFactsByHash, &replayOpFactsByHash},
      {kOracleOpIsValueInput, &replayIsValueInput},
      {kOracleOpValueInputComputeType, &replayValueInputComputeType},
      {kOracleOpFp8Legalization, &replayFp8Legalization},
      {kOracleLegacyFp8Call, &replayLegacyFp8Call},
      {kOracleOpFp8CallMode, &replayFp8CallMode},
      {kOracleOpUsesInputValuesForShape, &replayUsesInputValuesForShape},
      {kOracleOpInputRole, &replayInputRole},
      {kOracleLegacyWrapperTraits, &replayLegacyWrapperTraits},
      {kOracleRowCallOutputs, &replayRowCallOutputs},
      {kOracleNativeRowSampleOutputType, &replayNativeRowSampleOutputType},
      {kOracleNativeDtypeMask, &replayNativeDtypeMask},
      {kOracleNativeHelperEngine, &replayNativeHelperEngine},
      {kOracleEnvironmentVariable, &replayEnvironmentVariable},
      {kOracleFp16Compute, &replayFp16Compute},
      {kOracleTf32, &replayTf32},
      {kOracleFusionScoring, &replayFusionScoring},
      {kOracleDefaultFloatDataType, &replayDefaultFloatDataType},
      {kOracleBlasDelegationOff, &replayBlasDelegationOff},
      {kOracleHostBlasGemm, &replayHostBlasGemm},
      {kOracleFusedGqaDecodeThreads, &replayFusedGqaDecodeThreads},
      {kOracleFusedCausalSoftmaxThreads, &replayFusedCausalSoftmaxThreads},
  };
  return table;
}

}  // namespace

// ── The oracles ─────────────────────────────────────────────────────────────

OpDefinitionFacts opDefinitionFacts(const std::string& name) {
  const OpDefinitionFacts facts = quietly([&] { return liveFacts(name); });
  ValueTextWriter query;
  query.text(name);
  recordEmissionOracle(kOracleOpFacts, query.str(), encodeFacts(facts));
  return facts;
}

OpDefinitionFacts opDefinitionFactsByHash(LongType hash) {
  const OpDefinitionFacts facts = quietly([&] { return liveFactsByHash(hash); });
  ValueTextWriter query;
  query.integer(hash);
  recordEmissionOracle(kOracleOpFactsByHash, query.str(), encodeFacts(facts));
  return facts;
}

bool opIsValueInput(const std::string& name, int index, const std::vector<uint8_t>& bArgs) {
  const bool value = quietly([&] { return liveIsValueInput(name, index, bArgs); });
  ValueTextWriter query;
  query.text(name);
  query.integer(index);
  writeBytes(query, bArgs);
  recordEmissionOracle(kOracleOpIsValueInput, query.str(), flagText(value));
  return value;
}

DataType opValueInputComputeType(const std::string& name, DataType outputType,
                                 const std::vector<DataType>& inputTypes, const std::vector<uint8_t>& bArgs) {
  const DataType type = quietly([&] { return liveValueInputComputeType(name, outputType, inputTypes, bArgs); });
  ValueTextWriter query;
  query.text(name);
  query.integer(static_cast<long long>(outputType));
  query.types(inputTypes);
  writeBytes(query, bArgs);
  recordEmissionOracle(kOracleOpValueInputComputeType, query.str(), std::to_string(static_cast<int>(type)));
  return type;
}

OpFp8LegalizationFacts opFp8Legalization(const std::string& name) {
  const OpFp8LegalizationFacts facts = quietly([&] { return liveFp8Legalization(name); });
  ValueTextWriter query;
  query.text(name);
  recordEmissionOracle(kOracleOpFp8Legalization, query.str(), encodeFp8Legalization(facts));
  return facts;
}

OpFp8CallFacts legacyFp8CallFacts(int family, int opNum, DataType outputType, const std::vector<DataType>& inputTypes) {
  const OpFp8CallFacts facts = quietly([&] { return liveLegacyFp8Call(family, opNum, outputType, inputTypes); });
  ValueTextWriter query;
  query.integer(family);
  query.integer(opNum);
  query.integer(static_cast<long long>(outputType));
  query.types(inputTypes);
  recordEmissionOracle(kOracleLegacyFp8Call, query.str(), encodeFp8Call(facts));
  return facts;
}

uint8_t opFp8CallMode(LongType opHash, const std::vector<DataType>& inputTypes, const std::vector<DataType>& outputTypes,
                      const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                      const std::vector<uint8_t>& bArgs) {
  const uint8_t mode =
      quietly([&] { return liveFp8CallMode(opHash, inputTypes, outputTypes, iArgs, tArgs, bArgs); });
  ValueTextWriter query;
  query.integer(opHash);
  query.types(inputTypes);
  query.types(outputTypes);
  writeLongs(query, iArgs);
  writeDoubleBits(query, tArgs);
  writeBytes(query, bArgs);
  recordEmissionOracle(kOracleOpFp8CallMode, query.str(), std::to_string(static_cast<int>(mode)));
  return mode;
}

bool opUsesInputValuesForShape(LongType hash, int index, int numInputs, int numIArgs,
                               const std::vector<uint8_t>& bArgs) {
  const bool uses = quietly([&] { return liveUsesInputValuesForShape(hash, index, numInputs, numIArgs, bArgs); });
  ValueTextWriter query;
  query.integer(hash);
  query.integer(index);
  query.integer(numInputs);
  query.integer(numIArgs);
  writeBytes(query, bArgs);
  recordEmissionOracle(kOracleOpUsesInputValuesForShape, query.str(), flagText(uses));
  return uses;
}

ops::InputRole opInputRole(LongType hash, int index, int numInputs, int numIArgs, const std::vector<uint8_t>& bArgs) {
  const ops::InputRole role = quietly([&] { return liveInputRole(hash, index, numInputs, numIArgs, bArgs); });
  ValueTextWriter query;
  query.integer(hash);
  query.integer(index);
  query.integer(numInputs);
  query.integer(numIArgs);
  writeBytes(query, bArgs);
  recordEmissionOracle(kOracleOpInputRole, query.str(), std::to_string(static_cast<int>(role)));
  return role;
}

uint64_t legacyWrapperTraits(int family, int opNum) {
  const uint64_t traits = quietly([&] { return liveLegacyWrapperTraits(family, opNum); });
  ValueTextWriter query;
  query.integer(family);
  query.integer(opNum);
  recordEmissionOracle(kOracleLegacyWrapperTraits, query.str(), std::to_string(static_cast<long long>(traits)));
  return traits;
}

bool rowCallOutputs(const SlotDescriptor& call, const std::vector<SlotOperand>& operands,
                    std::vector<SlotOperand>& outputs, std::string& reason) {
  const bool ok = quietly([&] { return evaluateRowCallOutputs(call, operands, outputs, reason); });
  ValueTextWriter query;
  query.slot(call);
  query.operands(operands);
  recordEmissionOracle(kOracleRowCallOutputs, query.str(), encodeRowCallOutputs(ok, reason, outputs));
  return ok;
}

DataType nativeRowSampleOutputType(const KernelSpec& row, DataType dtype) {
  NativeSampleCallIdentity call;
  const DataType type = quietly([&] { return evaluateNativeRowSampleOutputType(row, dtype, call); });
  // The row's name and the dtype; the iArg defaults it holds, so replay rebuilds a retyped copy; then the call those
  // defaults, the row's signatures, literals and op made. A name alone does not identify the question.
  ValueTextWriter query;
  query.text(row.name);
  query.integer(static_cast<long long>(dtype));
  query.integer(static_cast<long long>(row.iArgDefaults.size()));
  for (const IArgParamSpec& argument : row.iArgDefaults) query.integer(static_cast<long long>(argument.defaultValue));
  writeSampleCall(query, call);
  recordEmissionOracle(kOracleNativeRowSampleOutputType, query.str(), std::to_string(static_cast<int>(type)));
  return type;
}

bool nativeAcceptsRowSample(const KernelSpec& row, DataType dtype) {
  return nativeRowSampleOutputType(row, dtype) != DataType::UNKNOWN;
}

uint32_t nativeDtypeMask(const KernelSpec& row) {
  NativeDtypeMaskQuestion question;
  const uint32_t mask = quietly([&] { return evaluateNativeDtypeMask(row, question); });
  // What the mask was derived from, not the asked row's name: a program or copy of a registered row is answered from
  // that registered row.
  ValueTextWriter query;
  writeDtypeMaskQuestion(query, question);
  recordEmissionOracle(kOracleNativeDtypeMask, query.str(), std::to_string(mask));
  return mask;
}

int nativeHelperEngineFor(const SlotDescriptor& slot) {
  const int engine = quietly([&] { return liveNativeHelperEngine(slot); });
  ValueTextWriter query;
  query.slot(slot);
  recordEmissionOracle(kOracleNativeHelperEngine, query.str(), std::to_string(engine));
  return engine;
}

bool environmentVariable(const std::string& name, std::string& value) {
  const bool present = liveEnvironmentVariable(name, value);
  ValueTextWriter query;
  query.text(name);
  recordEmissionOracle(kOracleEnvironmentVariable, query.str(), encodeEnvironmentVariable(present, value));
  return present;
}

bool fp16ComputePermitted() {
  const bool value = liveFp16Compute();
  recordEmissionOracle(kOracleFp16Compute, std::string(), flagText(value));
  return value;
}

bool tf32Permitted() {
  const bool value = liveTf32();
  recordEmissionOracle(kOracleTf32, std::string(), flagText(value));
  return value;
}

bool fusionScoringEnabled() {
  const bool value = liveFusionScoring();
  recordEmissionOracle(kOracleFusionScoring, std::string(), flagText(value));
  return value;
}

DataType defaultFloatDataType() {
  const DataType value = liveDefaultFloatDataType();
  recordEmissionOracle(kOracleDefaultFloatDataType, std::string(), std::to_string(static_cast<int>(value)));
  return value;
}

DataType valueInputFloatingJoinType(const std::vector<DataType>& types) {
  bool found = false;
  DataType result = DataType::UNKNOWN;
  for (DataType type : types) {
    if (!DataTypeUtils::isR(type)) continue;
    result = found ? DataTypeUtils::pickPairwiseResultType(result, type) : type;
    found = true;
  }
  return found ? result : defaultFloatDataType();
}

bool blasDelegationOff() {
  const bool value = liveBlasDelegationOff();
  recordEmissionOracle(kOracleBlasDelegationOff, std::string(), flagText(value));
  return value;
}

bool hostBlasGemm(DataType type) {
  const bool value = liveHostBlasGemm(type);
  ValueTextWriter query;
  query.integer(static_cast<LongType>(type));
  recordEmissionOracle(kOracleHostBlasGemm, query.str(), flagText(value));
  return value;
}

int fusedGqaDecodeThreads(int qHeads, int batch, int seqK, int headDim, int dtypeSize) {
  const int threads = liveFusedGqaDecodeThreads(qHeads, batch, seqK, headDim, dtypeSize);
  ValueTextWriter query;
  for (int value : {qHeads, batch, seqK, headDim, dtypeSize}) query.integer(value);
  recordEmissionOracle(kOracleFusedGqaDecodeThreads, query.str(), std::to_string(threads));
  return threads;
}

int fusedCausalSoftmaxThreads(LongType numRows, LongType seqKV, int accSize) {
  const int threads = liveFusedCausalSoftmaxThreads(numRows, seqKV, accSize);
  ValueTextWriter query;
  query.integer(numRows);
  query.integer(seqKV);
  query.integer(accSize);
  recordEmissionOracle(kOracleFusedCausalSoftmaxThreads, query.str(), std::to_string(threads));
  return threads;
}

// EmissionProbe.h's verdict cache capacity, read from CoreConfig here so kernelspec/ pulls no Environment.h.
static_assert(kMaxProbeCacheEntries ==
                  static_cast<size_t>(sd::config::CoreConfig::defaultKernelSpecProbeCacheCapacity()),
              "CoreConfig's default probe cache capacity is EmissionProbe.h's kMaxProbeCacheEntries");
size_t probeCacheCapacity() {
  const int capacity = Environment::getInstance().core().kernelSpecProbeCacheCapacity();
  return capacity < 0 ? 0 : static_cast<size_t>(capacity);
}

bool environmentDebugEnabled() { return Environment::getInstance().isDebug(); }

uint64_t emissionOracleStamp() {
  uint64_t stamp = 1469598103934665603ULL;  // FNV-1a 64 over each value's 8 little-endian bytes
  auto mix = [&stamp](uint64_t value) {
    for (int byte = 0; byte < 8; ++byte) {
      stamp ^= (value >> (8 * byte)) & 0xffULL;
      stamp *= 1099511628211ULL;
    }
  };
  auto& env = Environment::getInstance();
  mix(liveFp16Compute());
  mix(liveTf32());
  mix(liveFusionScoring());
  mix(static_cast<uint64_t>(liveDefaultFloatDataType()));
  mix(liveBlasDelegationOff());
  mix(sd::env_helpersAllowed());
  mix(sd::env_isEnableBlas());
  mix(env.isUseONEDNN());
  mix(env.isUseMPS());
  mix(env.isUseAccelerate());
  const samediff::Engine* engines = nullptr;
  const int count = ops::platforms::KernelDispatchHelper::helperEngines(engines);
  for (int i = 0; i < count; ++i) mix(ops::platforms::KernelSelectionEnvironment::isEngineDisabled(engines[i]));
  mix(ops::opRegistrationEpoch());
  mix(sideLoadedGeneration());
  return stamp;
}

// ── Replay and the store gate ───────────────────────────────────────────────

bool emissionOraclesCurrent(const std::string& encodedTape, std::string& why) {
  std::vector<EmissionOracleRecord> records;
  if (!EmissionOracleTape::decode(encodedTape, records, why)) return false;
  const auto& table = evaluators();
  EmissionOracleScope quiet(nullptr);
  for (const EmissionOracleRecord& record : records) {
    const auto evaluator = table.find(record.oracle);
    if (evaluator == table.end()) {
      why = "oracle '" + record.oracle + "' is not one this runtime can ask";
      return false;
    }
    ValueTextReader query(record.query);
    std::string answer;
    try {
      answer = evaluator->second(query);
    } catch (const std::exception& error) {
      why = "oracle '" + record.oracle + "' threw while replayed: " + error.what();
      return false;
    }
    if (query.failed() || !query.atEnd()) {
      why = "oracle '" + record.oracle + "' query " +
            (query.failed() ? query.why() : std::string("holds trailing tokens"));
      return false;
    }
    if (answer != record.answer) {
      why = "oracle '" + record.oracle + "' now answers differently";
      return false;
    }
  }
  return true;
}

std::string catalogOracleDigest() {
  registerBuiltinKernelSpecs();
  const std::string base = catalogEmissionOracleTape().digest();
  const std::string sideDigest = sideLoadedCatalogDigest();
  if (sideDigest.empty()) return base;
  return base + "+sideload:" + sideDigest;
}

bool appendEmissionOracleFields(const std::string& encodedTape, graph::KernelArtifactFieldList& fields) {
  if (encodedTape.empty()) return false;
  fields.emplace_back("emissionOracles", encodedTape);
  fields.emplace_back("catalogOracles", catalogOracleDigest());
  return true;
}

std::string emissionOracleStaleReason(const graph::KernelArtifactFields& fields) {
  const auto tape = fields.find("emissionOracles");
  if (tape == fields.end()) return "emission-oracles";
  const auto catalog = fields.find("catalogOracles");
  if (catalog == fields.end() || catalog->second != catalogOracleDigest()) return "catalog-oracles";
  std::string why;
  if (!emissionOraclesCurrent(tape->second, why)) {
    DSP_DIAG(JIT, "emission-oracle replay: %s", why.c_str());
    return "emission-oracles";
  }
  return "";
}

}  // namespace kernelspec
}  // namespace sd
