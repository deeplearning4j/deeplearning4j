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

#include <graph/dispatch/DelegationBackend.h>

#include <array/DataTypeUtils.h>
#include <exceptions/ErrorContextProbeGuard.h>
#include <graph/dispatch/ConstantSourceInput.h>
#include <graph/kernelspec/ContractRegion.h>
#include <graph/kernelspec/DelegationBackendMappings.h>
#include <graph/dispatch/DelegationCompletion.h>
#include <graph/dispatch/DerivedDelegationHelper.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
// CONVOLUTION/1's WindowRegion/WindowWeights types (decodeWindowRegion/windowWeights), needed by
// WindowPadAdapter/DenseWeights below. Included here (the .cpp), not DelegationBackend.h: every
// vendor file includes the header, and RowDispatch.h's own include list is heavy (pulls in every
// contract header) -- scoping the include to this one translation unit avoids cascading that
// weight onto every vendor TU the way adding it to the shared header would.
#include <graph/kernelspec/RowDispatch.h>
#include <ops/declarable/PlatformHelperProviders.h>
#include <ops/declarable/PlatformHelperLegacy.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>

namespace sd {
namespace kernelspec {

namespace {
// valueBakedInputIndices (ProgramCallAttributes.h) is the one scan of which API inputs are
// value-baked; the NDArray readers below key, guard and resolve exactly those.
void appendValueBakedBits(const std::vector<NDArray*>& inputs, size_t index, std::string& suffix) {
  if (index >= inputs.size() || inputs[index] == nullptr || inputs[index]->isEmpty()) return;
  NDArray* operand = inputs[index];
  const LongType length = operand->lengthOf();
  const size_t elementWidth = static_cast<size_t>(operand->sizeOfT());
  const auto* bytes = reinterpret_cast<const unsigned char*>(operand->buffer());
  uint64_t bits = 0;
  if (length <= 1) {
    const size_t width = std::min(elementWidth, sizeof(bits));
    std::memcpy(&bits, bytes, width);
  } else {
    // Length-prefixed FNV-1a over every element's bytes (ADR-0159 item E):
    // the previous version only ever memcpy'd the first `sizeOfT()` bytes -- correct for a
    // scalar (pow's exponent, clipbyvalue's bound), silently wrong for a multi-element
    // value-baked operand like DENSE_RECURRENCE/1's [batch] seqLen array, where a change past
    // element 0 must still invalidate a cached vendor artifact / change the baked fact.
    bits = 1469598103934665603ULL;  // FNV-1a 64-bit offset basis
    const auto foldByte = [&](unsigned char b) {
      bits ^= b;
      bits *= 1099511628211ULL;  // FNV-1a 64-bit prime
    };
    const uint64_t lengthBits = static_cast<uint64_t>(length);
    for (size_t i = 0; i < sizeof(lengthBits); ++i)
      foldByte(static_cast<unsigned char>((lengthBits >> (8 * i)) & 0xFFu));
    const size_t totalBytes = static_cast<size_t>(length) * elementWidth;
    for (size_t i = 0; i < totalBytes; ++i) foldByte(bytes[i]);
  }
  suffix += (suffix.empty() ? std::string("vb") : std::string(",")) + std::to_string(index) + ':' +
            std::to_string(bits);
}
}  // namespace

std::string valueBakedCacheKeySuffix(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs) {
  std::string suffix;
  for (size_t index : valueBakedInputIndices(call)) appendValueBakedBits(inputs, index, suffix);
  return suffix;
}

std::string valueBakedDeviceResidentRejection(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs) {
  for (size_t index : valueBakedInputIndices(call)) {
    if (index >= inputs.size() || inputs[index] == nullptr) continue;  // each caller checks a missing operand itself.
    NDArray* operand = inputs[index];
    if (operand->isEmpty()) continue;  // appendValueBakedBits/resolveValueBakedClamp read no bits from these either.
    if (!hostCurrentValues(operand))
      return "input " + std::to_string(index) +
             " is value-baked but its host copy is not current (device-resident): baking its "
             "value into a vendor artifact would require a device sync";
  }
  return "";
}

std::string epilogueCacheKey(const DelegatedEpilogue& epilogue) {
  if (epilogue.members <= 0) return "";
  return std::to_string(epilogue.members) + ' ' + epilogueDescriptorText(epilogue.applied) +
         (epilogue.bias != nullptr ? " bias" : "");
}

DelegatedEpilogue regionEpilogue(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs) {
  DelegatedEpilogue epilogue;
  EpilogueDescriptor own;
  if (!decodeContractEpilogue(call, own)) return epilogue;
  // regionEpilogueRejection admitted every member at capability time.
  epilogue.applied = own;
  epilogue.members = epilogueChainMembers(own);
  epilogue.bias = own.bias ? inputs.at(2) : nullptr;
  return epilogue;
}

void requireRegionEpilogueApplied(const VendorPrimitive& primitive, const DelegatedEpilogue& epilogue, int applied) {
  if (applied < epilogue.members)
    THROW_EXCEPTION((std::string(primitive.name()) + " applied " + std::to_string(applied) + " of the " +
                     std::to_string(epilogue.members) + " epilogue members its region requires")
                        .c_str());
}

std::string resolveValueBakedClamp(const std::vector<NDArray*>& inputs, EpilogueDescriptor& clamp) {
  if (clamp.activation != EpilogueActivation::CLAMP) return "the epilogue is not a CLAMP";
  for (auto bound : {std::make_pair(clamp.clampLowInput, &clamp.clampLow),
                     std::make_pair(clamp.clampHighInput, &clamp.clampHigh)}) {
    if (bound.first < 0) continue;
    const auto index = static_cast<size_t>(bound.first);
    if (index >= inputs.size() || inputs[index] == nullptr) return "a value-baked clamp bound operand is missing";
    if (!inputs[index]->isScalar()) return "a value-baked clamp bound is not a scalar";
    // Native reads a bound tensor in the element's type (clip_bound_words.h's clipBoundWordsFromTensors, the
    // clip body's storageRound): input 0 is the element.
    const double read = inputs[index]->e<double>(0);
    *bound.second = !inputs.empty() && inputs[0] != nullptr && DataTypeUtils::isR(inputs[0]->dataType())
                        ? roundToStorage(read, inputs[0]->dataType())
                        : read;
  }
  clamp.clampLowInput = -1;
  clamp.clampHighInput = -1;
  // A tensor bound compares against itself.
  clamp.clampLowCompare = clamp.clampLow;
  clamp.clampHighCompare = clamp.clampHigh;
  // An inverted or NaN pair is no clamp: native's compare chain then computes a different function than a
  // vendor's min(max(x, lo), hi), a parameter form no vendor clamp implements. A clamp to [0, 0] is one clamp
  // with one +0/-0 tie rule (classification admits a value-baked bound only when both bounds tie alike); the
  // consumer owes native's bits at that tie (EpilogueDescriptor::activationPick) and at a NaN (clampNan), as for
  // any clamp with a zero bound.
  if (!(clamp.clampLow <= clamp.clampHigh))
    return "clamp bounds " + std::to_string(clamp.clampLow) + " > " + std::to_string(clamp.clampHigh) +
           " are not one clamp";
  return "";
}

DelegationScratch::~DelegationScratch() {
  for (NDArray* array : _owned) delete array;
}

NDArray* DelegationScratch::own(NDArray* array) {
  _owned.push_back(array);
  return array;
}

DelegatedOp delegate(ProgramApiMapping mapping, VendorPrimitive& primitive, std::vector<OperandBinding> inputs,
                     std::vector<OperandBinding> outputs) {
  DelegatedOp op;
  op.mapping = std::move(mapping);
  op.primitive = &primitive;
  op.inputs = std::move(inputs);
  op.outputs = std::move(outputs);
  return op;
}

DelegatedOp delegateUniform(ProgramApiMapping mapping, VendorPrimitive& primitive, const OperandBinding& binding) {
  const size_t inputs = mapping.operands.size();
  const size_t outputs = mapping.results.size();
  // A uniform binding states ONE storage rule for every slot, so it is only
  // sound when every result the mapping pins is stored in a type an operand
  // is stored in. A result pinned to another type -- an index reduction's
  // INT32/INT64 position beside FLOAT32 values (ADR-0159 G16), a BOOL compare
  // -- needs its own binding (the core's denseAs translation for an index
  // result); applying the operands' float adapter to it would make the row
  // unresolvable for every call, which is exactly how the ACL argmax/argmin
  // rows were registered dead. Refuse at registration instead.
  std::set<LongType> operandStorage;
  for (DataType type : mapping.storageTypes) operandStorage.insert(static_cast<LongType>(type));
  for (int operand : mapping.operands) {
    const std::string name = "input_storage_" + std::to_string(operand);
    for (const ProgramAttribute& constraint : mapping.constraints)
      if (constraint.name == name && !constraint.integers.empty()) operandStorage.insert(constraint.integers[0]);
  }
  for (int result : mapping.results) {
    const std::string name = "output_storage_" + std::to_string(result);
    for (const ProgramAttribute& constraint : mapping.constraints) {
      if (constraint.name != name || constraint.integers.empty() || operandStorage.empty()) continue;
      if (operandStorage.count(constraint.integers[0]) == 0)
        THROW_EXCEPTION((std::string("delegateUniform: ") + mapping.api + "/" + mapping.entry + " pins result " +
                         std::to_string(result) + " to " +
                         DataTypeUtils::asString(static_cast<DataType>(constraint.integers[0])) +
                         ", a type no operand is stored in; bind that result explicitly with delegate() "
                         "(an index result takes kernelspec::denseAs(<vendor index type>))")
                            .c_str());
    }
  }
  return delegate(std::move(mapping), primitive, std::vector<OperandBinding>(inputs, binding),
                  std::vector<OperandBinding>(outputs, binding));
}

// ── The central executor ─────────────────────────────────────────────────────

namespace {

std::string opKey(const std::string& api, const std::string& entry) { return api + '\n' + entry; }

// The region's own epilogue (CONTRACT_EPILOGUE/1, decoded from the call) and
// whether the primitive applies every member of it. The epilogue is part of the
// region's semantics, so a partial admission is a capability rejection, never a
// silently dropped member.
std::string regionEpilogueRejection(const DelegatedOp& op, const ResolvedProgramCall& call,
                                    const std::vector<NDArray*>& outputs) {
  EpilogueDescriptor own;
  if (!decodeContractEpilogue(call, own)) {
    // Fail closed: a CONTRACT_EPILOGUE/1 call always has its own epilogue, so
    // one that decodes none would run as the bare contraction and silently drop
    // the region's bias/activation (the constraint-only epilogue_family defect).
    if (op.mapping.semantic == "CONTRACT_EPILOGUE/1")
      return "the CONTRACT_EPILOGUE/1 call carries no decodable epilogue_family: its mapping must constrain or "
             "project it";
    return "";
  }
  const EpilogueConsumerProfile* profile = op.epilogue;
  if (profile == nullptr) return "the region carries a fused epilogue and the op declares no epilogue profile";
  if (outputs.empty() || outputs[0] == nullptr) return "the fused epilogue has no output";
  if (own.residual != EpilogueResidual::NONE)
    return "the region's epilogue names a residual operand CONTRACT_EPILOGUE/1 does not bind";
  const EpilogueAdmission admission = admitEpilogue(own, *profile, outputs[0]->dataType());
  const int members = epilogueChainMembers(own);
  if (admission.members != members)
    return "the primitive applies " + std::to_string(admission.members) + " of the region's " +
           std::to_string(members) + " epilogue members" + (admission.reason.empty() ? "" : ": " + admission.reason);
  return "";
}

class BoundDelegationExecutor final : public DelegationMappedExecutor {
 public:
  explicit BoundDelegationExecutor(const std::vector<DelegatedOp>& ops) {
    for (const auto& op : ops) _byEntry[op.mapping.api].emplace(op.mapping.entry, &op);
  }

  using DelegationMappedExecutor::capabilityRejection;
  using DelegationMappedExecutor::executeMappedCall;

  std::string capabilityRejection(const ResolvedProgramCall& call, const std::vector<NDArray*>& apiInputs,
                                  const std::vector<NDArray*>& apiOutputs, DelegationCallState& state) const override {
    const DelegatedOp* op = find(call);
    if (op == nullptr) return "no delegated op is registered for " + call.api + "/" + call.entry;
    const auto admitSlots = [&](const std::vector<OperandBinding>& bindings, bool output) -> std::string {
      const size_t count = output ? apiOutputs.size() : apiInputs.size();
      // ADR-0159 G6: a variadic side (op->mapping.variadicOperands /
      // .variadicResults) registers exactly ONE uniform binding (delegate()'s
      // single-element inputs/outputs vector) that applies to every actual
      // slot the call presents, since the slot count varies per call and a
      // per-slot binding list cannot be registered for an arity that is not
      // known until the call resolves.
      const bool variadic = output ? op->mapping.variadicResults : op->mapping.variadicOperands;
      const size_t limit = variadic && bindings.size() == 1 ? count : std::min(bindings.size(), count);
      for (size_t slot = 0; slot < limit; ++slot) {
        const OperandBinding& binding = variadic && bindings.size() == 1 ? bindings[0] : bindings[slot];
        const AdapterQuery query{call, apiInputs, apiOutputs, output, slot};
        for (const OperandAdapter* adapter : binding) {
          std::string reason = adapter->admit(query);
          if (!reason.empty())
            return std::string(output ? "output " : "input ") + std::to_string(slot) + " (" + adapter->name() +
                   "): " + reason;
        }
      }
      return "";
    };
    std::string reason = admitSlots(op->inputs, false);
    if (!reason.empty()) return reason;
    reason = admitSlots(op->outputs, true);
    if (!reason.empty()) return reason;
    // Central device-resident guard (ADR-0159 item E): a value-baked operand's host VALUE is
    // what appendValueBakedBits (cache-key suffix) and resolveValueBakedClamp read, and neither
    // ever syncs. Reject here, before any vendor's capability() or run() can reach either, so a
    // device-resident runtime operand on a device backend (cuDNN, MIOpen) never triggers a
    // hidden sync or a stale-host-bits read.
    reason = valueBakedDeviceResidentRejection(call, apiInputs);
    if (!reason.empty()) return reason;
    // Central replay-safety gate (ADR-0159 item E): a vendor whose artifact replays without
    // re-running host code (VendorPrimitive::replaysWithoutHostRerun) never bakes a value the plan
    // did not prove stable. "" for every re-executing vendor (oneDNN/ACL/Accelerate).
    reason = valueBakedReplayRejection(call, op->primitive->replaysWithoutHostRerun());
    if (!reason.empty()) return std::string(op->primitive->name()) + ": " + reason;
    reason = op->primitive->capability(call, apiInputs, apiOutputs, state);
    if (reason.empty()) reason = regionEpilogueRejection(*op, call, apiOutputs);
    return reason.empty() ? "" : std::string(op->primitive->name()) + ": " + reason;
  }

  Status executeMappedCall(const ResolvedProgramCall& call, const std::vector<NDArray*>& apiInputs,
                           const std::vector<NDArray*>& apiOutputs, DelegationCallState& state) override {
    const DelegatedOp* op = find(call);
    if (op == nullptr)
      THROW_EXCEPTION(("no delegated op is registered for " + call.api + "/" + call.entry).c_str());
    DelegationScratch scratch;

    std::vector<NDArray*> inputs(apiInputs);
    for (size_t slot = 0; slot < inputs.size(); ++slot)
      for (const OperandAdapter* adapter : chain(*op, call, false, slot))
        inputs[slot] = adapter->adapt(call, inputs[slot], scratch);

    // stages[slot][k] is the operand before adapter k of that slot's chain; the
    // last entry is what the primitive writes.
    std::vector<std::vector<const OperandAdapter*>> outputChains(apiOutputs.size());
    std::vector<std::vector<NDArray*>> stages(apiOutputs.size());
    std::vector<NDArray*> outputs(apiOutputs);
    for (size_t slot = 0; slot < apiOutputs.size(); ++slot) {
      outputChains[slot] = chain(*op, call, true, slot);
      stages[slot].push_back(apiOutputs[slot]);
      for (const OperandAdapter* adapter : outputChains[slot])
        stages[slot].push_back(adapter->adapt(call, stages[slot].back(), scratch));
      outputs[slot] = stages[slot].back();
    }

    const Status status = op->primitive->run(call, inputs, outputs, state);
    if (status != Status::OK) return status;

    for (size_t slot = 0; slot < apiOutputs.size(); ++slot) {
      const auto& adapters = outputChains[slot];
      for (size_t k = adapters.size(); k-- > 0;) adapters[k]->commit(stages[slot][k + 1], stages[slot][k], call);
    }
    return status;
  }

 private:
  // One slot's adapter chain: the region's central presentation (a contraction
  // operand folded to its contract_presentation) first, then the op's own
  // binding. The presentation is the region's, not the vendor's: no backend can
  // receive a folded operand in its raw shape by omitting an adapter.
  static std::vector<const OperandAdapter*> chain(const DelegatedOp& op, const ResolvedProgramCall& call,
                                                  bool output, size_t slot) {
    std::vector<const OperandAdapter*> adapters;
    if (callAttribute(call, "contract_presentation") != nullptr && (output ? slot == 0 : slot < 2))
      adapters.push_back(contractPresentation(output ? 2 : slot));
    const std::vector<OperandBinding>& bindings = output ? op.outputs : op.inputs;
    // ADR-0159 G6: a variadic side's single registered binding (see
    // admitSlots's identical rule above) applies to every slot, not only
    // slot 0.
    const bool variadic = output ? op.mapping.variadicResults : op.mapping.variadicOperands;
    if (variadic && bindings.size() == 1)
      adapters.insert(adapters.end(), bindings[0].begin(), bindings[0].end());
    else if (slot < bindings.size())
      adapters.insert(adapters.end(), bindings[slot].begin(), bindings[slot].end());
    return adapters;
  }

  // Runs on every eager capability check and execute: keyed api -> entry so the lookup reads the
  // call's own strings instead of building a joined opKey (one heap allocation per find, twice per
  // call, measured in the CPU lone-op profile).
  const DelegatedOp* find(const ResolvedProgramCall& call) const {
    const auto api = _byEntry.find(call.api);
    if (api == _byEntry.end()) return nullptr;
    const auto found = api->second.find(call.entry);
    return found == api->second.end() ? nullptr : found->second;
  }

  std::unordered_map<std::string, std::unordered_map<std::string, const DelegatedOp*>> _byEntry;
};

// One registered backend. Records live for the process: the derived helpers
// hold references to the mapping table and the executor. `engine` is the
// registration key delegationBackendMappings(engine) (ADR-0159 B7) filters
// on -- a graph-partition lane's ONE way to read this exact table instead of
// rebuilding it.
struct BackendRecord {
  samediff::Engine engine = samediff::Engine::ENGINE_CPU;
  std::vector<DelegatedOp> ops;
  std::vector<ProgramApiMapping> mappings;
  BoundDelegationExecutor* executor = nullptr;
};

std::vector<BackendRecord*>& backendRecords() {
  static std::vector<BackendRecord*> records;
  return records;
}

}  // namespace

void registerDelegationBackend(samediff::Engine engine, const DeviceProfile& device, std::vector<DelegatedOp> ops) {
  std::map<std::string, const DelegatedOp*> first;
  for (const auto& op : ops) {
    const std::string key = opKey(op.mapping.api, op.mapping.entry);
    if (op.primitive == nullptr) THROW_EXCEPTION(("Delegated op " + key + " names no vendor primitive").c_str());
    // The epilogue profile belongs to the CONTRACT_EPILOGUE/1 rows alone: regionEpilogueRejection
    // reads it for those, and a profile on any other row would be one nothing ever reads.
    const bool contractEpilogue = op.mapping.semantic == "CONTRACT_EPILOGUE/1";
    if (contractEpilogue && op.epilogue == nullptr)
      THROW_EXCEPTION(("Delegated op " + key + " is a CONTRACT_EPILOGUE/1 row and names no epilogue profile").c_str());
    if (!contractEpilogue && op.epilogue != nullptr)
      THROW_EXCEPTION(("Delegated op " + key + " names an epilogue profile but is not a CONTRACT_EPILOGUE/1 row").c_str());
    // ADR-0159 G6: a variadic mapping registers no per-slot operand/result
    // literal (mapping.operands/.results stay empty -- the arity is only
    // known once a real call resolves), so its bound side may register at
    // most ONE uniform binding (applied to every actual slot by chain() /
    // admitSlots above) instead of being bounded by mapping.operands.size().
    const bool operandsOk = op.mapping.variadicOperands ? op.inputs.size() <= 1
                                                        : op.inputs.size() <= op.mapping.operands.size();
    const bool resultsOk = op.mapping.variadicResults ? op.outputs.size() <= 1
                                                      : op.outputs.size() <= op.mapping.results.size();
    if (!operandsOk || !resultsOk)
      THROW_EXCEPTION(("Delegated op " + key + " binds more slots than its mapping has").c_str());
    const auto inserted = first.emplace(key, &op);
    if (!inserted.second) {
      const DelegatedOp& earlier = *inserted.first->second;
      if (earlier.primitive != op.primitive || earlier.inputs != op.inputs || earlier.outputs != op.outputs ||
          earlier.epilogue != op.epilogue)
        THROW_EXCEPTION(("Delegated ops sharing " + key +
                         " must name the same primitive, bindings and epilogue profile; give the variant its own entry")
                            .c_str());
    }
  }

  auto* record = new BackendRecord();
  record->engine = engine;
  record->ops = std::move(ops);
  record->mappings.reserve(record->ops.size());
  for (const auto& op : record->ops) record->mappings.push_back(op.mapping);
  record->executor = new BoundDelegationExecutor(record->ops);
  backendRecords().push_back(record);
  auditDelegatedAttributeReads(device, record->ops);
  registerDerivedDelegationHelpers(engine, device, record->mappings, *record->executor);
}

namespace {

struct PendingBackend {
  std::string name;
  samediff::Engine engine;
  DeviceProfile (*device)();
  std::vector<DelegatedOp> (*ops)();
  bool registered = false;
};

std::mutex& pendingBackendsMutex() {
  static std::mutex mutex;
  return mutex;
}

std::vector<PendingBackend>& pendingBackends() {
  static std::vector<PendingBackend> pending;
  return pending;
}

// The one deferred provider every backend's registration drains through; each
// registerDelegationBackendProvider call schedules it again, so a backend
// registered after an earlier drain is still picked up.
void registerPendingDelegationBackends() {
  std::vector<PendingBackend> ready;
  {
    std::lock_guard<std::mutex> lock(pendingBackendsMutex());
    for (auto& backend : pendingBackends()) {
      if (backend.registered) continue;
      backend.registered = true;
      ready.push_back(backend);
    }
  }
  for (const auto& backend : ready) {
    try {
      registerDelegationBackend(backend.engine, backend.device(), backend.ops());
    } catch (const std::exception& e) {
      throw std::runtime_error("Delegation backend " + backend.name + ": " + e.what());
    }
  }
}

}  // namespace

bool registerDelegationBackendProvider(const char* name, samediff::Engine engine, DeviceProfile (*device)(),
                                       std::vector<DelegatedOp> (*ops)()) {
  if (device == nullptr || ops == nullptr) THROW_EXCEPTION("registerDelegationBackendProvider: null builder");
  {
    std::lock_guard<std::mutex> lock(pendingBackendsMutex());
    pendingBackends().push_back({name == nullptr ? std::string("<unnamed>") : std::string(name), engine, device, ops});
  }
  return ops::registerDeferredHelperProvider(name, &registerPendingDelegationBackends);
}

// ADR-0159 B7: the one registry accessor every graph-partition lane reads
// its engine's eager table through (DelegationBackendMappings.h) instead of
// a private, hand-maintained second table.
std::vector<ProgramApiMapping> delegationBackendMappings(samediff::Engine engine) {
  // Force every still-pending registerDelegationBackendProvider to run
  // first: a graph-partition lane's KernelLane initializer can run before
  // anything has triggered the "first helper lookup" eager registration
  // normally relies on, and an empty backendRecords() would silently look
  // like "this engine has no eager table" instead of "not registered yet".
  {
    // The same walk runDeferredHelperProviders drains, reached without it: its handled probe
    // declines are not the caller's errors. A failure leaves as the exception it throws.
    const ErrorContextProbeGuard callerError;
    registerPendingDelegationBackends();
  }
  std::vector<ProgramApiMapping> mappings;
  for (const BackendRecord* record : backendRecords()) {
    if (record->engine != engine) continue;
    mappings.insert(mappings.end(), record->mappings.begin(), record->mappings.end());
  }
  return mappings;
}

// ── Shared adapter library ───────────────────────────────────────────────────

namespace {

std::vector<LongType> shapeOf(NDArray& array) {
  std::vector<LongType> shape;
  for (int i = 0; i < array.rankOf(); ++i) shape.push_back(array.sizeAt(i));
  return shape;
}

// Was a hand-rolled duplicate of kernelspec::VendorTensorLayout::isDenseC() --
// same rule (a size-1 axis's own stride is never checked), one definition now.
bool denseCOrdered(NDArray& array) { return vendorTensorLayoutOf(array).isDenseC(); }

class NonEmpty final : public OperandAdapter {
 public:
  const char* name() const override { return "nonEmpty"; }
  std::string admit(const AdapterQuery& query) const override {
    return query.operand()->isEmpty() ? "the operand is empty" : "";
  }
};

class RankIn final : public OperandAdapter {
 public:
  explicit RankIn(std::set<int> ranks) : _ranks(std::move(ranks)) {}
  const char* name() const override { return "rankIn"; }
  std::string admit(const AdapterQuery& query) const override {
    const int rank = query.operand()->rankOf();
    return _ranks.count(rank) != 0 ? "" : "rank " + std::to_string(rank) + " is not supported";
  }

 private:
  std::set<int> _ranks;
};

class RankAtMost final : public OperandAdapter {
 public:
  explicit RankAtMost(int rank) : _rank(rank) {}
  const char* name() const override { return "rankAtMost"; }
  std::string admit(const AdapterQuery& query) const override {
    const int rank = query.operand()->rankOf();
    return rank <= _rank ? "" : "rank " + std::to_string(rank) + " exceeds " + std::to_string(_rank);
  }

 private:
  int _rank;
};

class StorageIn final : public OperandAdapter {
 public:
  explicit StorageIn(std::set<DataType> types) : _types(std::move(types)) {}
  const char* name() const override { return "storageIn"; }
  std::string admit(const AdapterQuery& query) const override {
    const DataType type = query.operand()->dataType();
    return _types.count(type) != 0 ? "" : "storage " + DataTypeUtils::asString(type) + " is not supported";
  }

 private:
  std::set<DataType> _types;
};

class SameShapeAs final : public OperandAdapter {
 public:
  explicit SameShapeAs(size_t slot) : _slot(slot) {}
  const char* name() const override { return "sameShapeAs"; }
  std::string admit(const AdapterQuery& query) const override {
    if (_slot >= query.inputs.size()) return "the reference input is missing";
    return query.operand()->isSameShape(*query.inputs[_slot])
               ? ""
               : "the operand's shape differs from input " + std::to_string(_slot);
  }

 private:
  size_t _slot;
};

class PositiveStrides final : public OperandAdapter {
 public:
  const char* name() const override { return "positiveStrides"; }
  std::string admit(const AdapterQuery& query) const override {
    NDArray& array = *query.operand();
    for (int i = 0; i < array.rankOf(); ++i)
      if (array.sizeAt(i) > 1 && array.strideAt(i) <= 0) return "a zero or negative stride";
    return "";
  }
};

class PerChannel final : public OperandAdapter {
 public:
  const char* name() const override { return "perChannel"; }
  std::string admit(const AdapterQuery& query) const override {
    const ProgramAttribute* axes = callAttribute(query.call, "axes");
    if (axes == nullptr || axes->integers.size() != 1) return "the region has no single channel axis";
    if (query.inputs.empty()) return "the data operand is missing";
    const LongType channels = query.inputs[0]->sizeAt(static_cast<int>(axes->integers[0]));
    return query.operand()->lengthOf() == channels ? "" : "the operand is not one value per channel";
  }
};

// Dense C-ordered storage of a fixed type, or of the operand's own type.
class DenseAs final : public OperandAdapter {
 public:
  explicit DenseAs(DataType type, bool ownType) : _type(type), _ownType(ownType) {}
  const char* name() const override { return "denseAs"; }
  NDArray* adapt(const ResolvedProgramCall&, NDArray* operand, DelegationScratch& scratch) const override {
    const DataType type = _ownType ? operand->dataType() : _type;
    if (operand->dataType() == type && denseCOrdered(*operand)) return operand;
    std::vector<LongType> shape = shapeOf(*operand);
    auto* dense = scratch.own(new NDArray('c', shape, type, operand->getContext()));
    dense->assign(operand);
    return dense;
  }
  void commit(NDArray* vendor, NDArray* real, const ResolvedProgramCall&) const override {
    if (vendor != real) real->assign(vendor);
  }

 private:
  DataType _type;
  bool _ownType;
};

class FlatVector final : public OperandAdapter {
 public:
  const char* name() const override { return "flatVector"; }
  NDArray* adapt(const ResolvedProgramCall&, NDArray* operand, DelegationScratch& scratch) const override {
    if (operand->rankOf() == 1 && denseCOrdered(*operand)) return operand;
    std::vector<LongType> shape = {operand->lengthOf()};
    auto* flat = scratch.own(new NDArray('c', shape, operand->dataType(), operand->getContext()));
    flat->assign(operand);
    return flat;
  }
  void commit(NDArray* vendor, NDArray* real, const ResolvedProgramCall&) const override {
    if (vendor != real) real->assign(vendor);
  }
};

class TransposedLastTwo final : public OperandAdapter {
 public:
  explicit TransposedLastTwo(size_t index) : _index(index) {}
  const char* name() const override { return "transposedLastTwo"; }
  std::vector<const char*> attributeReads(const ProgramApiMapping& mapping) const override { return {"transpose"}; }
  std::string admit(const AdapterQuery& query) const override {
    const ProgramAttribute* transpose = callAttribute(query.call, "transpose");
    if (transpose == nullptr || transpose->integers.size() <= _index) return "the call carries no transpose flags";
    if (transpose->integers[_index] != 0 && query.operand()->rankOf() < 2) return "a transposed operand needs rank >= 2";
    return "";
  }
  NDArray* adapt(const ResolvedProgramCall& call, NDArray* operand, DelegationScratch& scratch) const override {
    if (callInts(call, "transpose").at(_index) == 0) return operand;
    std::vector<LongType> axes;
    for (int i = 0; i < operand->rankOf(); ++i) axes.push_back(i);
    std::swap(axes[axes.size() - 1], axes[axes.size() - 2]);
    return scratch.own(operand->permute(axes, false, false));
  }

 private:
  size_t _index;
};

// See the doc comment on windowPadAdapter() (DelegationBackend.h) for the full rationale.
// CAUSAL support (ADR-0159 concept review): generalized from a
// trailing-only bake (front offset always 0) to WindowRegion::windowPadBase() /
// windowPadFrontExtra() / windowPadTrailingExtra(), which also cover the front-deficit
// (padsBegin > padsEnd) shape CAUSAL rows decode. A vendor call site that binds this adapter to
// its data input MUST pass windowPadBase(axis), not padsBegin[axis], as its own descriptor's
// symmetric pad argument -- the two coincide for the pre-existing trailing-remainder shape
// (padsBegin <= padsEnd makes windowPadBase == padsBegin), so no existing caller's behavior
// changes; only a caller that also lifts its own CAUSAL decline and reads windowPadBase() gets
// correct results for padsBegin > padsEnd.
class WindowPadAdapter final : public OperandAdapter {
 public:
  const char* name() const override { return "windowPadAdapter"; }
  std::string admit(const AdapterQuery& query) const override {
    const WindowRegion region = decodeWindowRegion(query.call);
    if (!region.ok()) return region.reason;
    return "";
  }
  NDArray* adapt(const ResolvedProgramCall& call, NDArray* operand, DelegationScratch& scratch) const override {
    const WindowRegion region = decodeWindowRegion(call);
    const int first = region.channelsFirst ? 2 : 1;
    std::vector<LongType> shape = shapeOf(*operand);
    bool identity = true;
    for (int i = 0; i < region.spatial; ++i) {
      const LongType front = region.windowPadFrontExtra(i);
      const LongType trailing = region.windowPadTrailingExtra(i);
      if (front != 0 || trailing != 0) identity = false;
      shape[static_cast<size_t>(first + i)] += front + trailing;
    }
    if (identity) return operand;
    NDArray* dense = scratch.own(new NDArray('c', shape, operand->dataType(), operand->getContext()));
    dense->nullify();
    std::vector<LongType> idx(2 * shape.size(), 0);
    for (int i = 0; i < region.spatial; ++i) {
      const LongType front = region.windowPadFrontExtra(i);
      idx[2 * static_cast<size_t>(first + i)] = front;
      idx[2 * static_cast<size_t>(first + i) + 1] = front + operand->sizeAt(first + i);
    }
    NDArray* view = scratch.own((*dense)(idx));
    view->assign(operand);
    return dense;
  }
  // The data-GRADIENT output case (a backward row's gradI, enlarged the same way as the data
  // input above): crop the vendor's enlarged write back to `real`'s own extents, offset by
  // whatever front extension adapt() baked onto that same axis (0 for the pre-existing
  // trailing-only shape, windowPadFrontExtra(axis) for CAUSAL). Needs `call` (unlike every other
  // adapter's commit() here, which derives the crop from the two shapes alone) because a front
  // offset is not recoverable from vendor/real's shapes alone: a pure front-shift (trailing extra
  // 0) and a pure trailing-shift produce the exact same vendor/real size difference on that axis,
  // and only the region says which side actually moved.
  void commit(NDArray* vendor, NDArray* real, const ResolvedProgramCall& call) const override {
    if (vendor == real) return;
    const WindowRegion region = decodeWindowRegion(call);
    const int first = region.channelsFirst ? 2 : 1;
    std::vector<LongType> idx(2 * static_cast<size_t>(real->rankOf()), 0);
    for (int i = 0; i < real->rankOf(); ++i) idx[2 * static_cast<size_t>(i) + 1] = real->sizeAt(i);
    for (int i = 0; i < region.spatial; ++i) {
      const LongType front = region.windowPadFrontExtra(i);
      idx[2 * static_cast<size_t>(first + i)] = front;
      idx[2 * static_cast<size_t>(first + i) + 1] = front + real->sizeAt(first + i);
    }
    NDArray* view = (*vendor)(idx);
    real->assign(view);
    delete view;
  }
};

// See the doc comment on denseWeights() (DelegationBackend.h) for the full rationale.
class DenseWeights final : public OperandAdapter {
 public:
  explicit DenseWeights(bool grouped) : _grouped(grouped) {}
  const char* name() const override { return "denseWeights"; }
  std::string admit(const AdapterQuery& query) const override {
    // Read-only by design (see the class's own header doc comment): an output binding would
    // silently drop a weight-gradient write, since this adapter's commit() is the inherited
    // no-op default. Reject here rather than let a future mis-registration do that quietly.
    if (query.output) return "denseWeights: weight-gradient OUTPUT round-trip is unsupported by this adapter (read-only by design)";
    const WindowRegion region = decodeWindowRegion(query.call);
    if (!region.ok()) return region.reason;
    const WindowWeights ww = windowWeights(region, shapeOf(*query.operand()), _grouped);
    return ww.reason;
  }
  NDArray* adapt(const ResolvedProgramCall& call, NDArray* operand, DelegationScratch& scratch) const override {
    const WindowRegion region = decodeWindowRegion(call);
    const WindowWeights ww = windowWeights(region, shapeOf(*operand), _grouped);
    if (!ww.reason.empty()) THROW_EXCEPTION(("denseWeights: " + ww.reason).c_str());
    if (ww.permutation.empty() && denseCOrdered(*operand)) return operand;
    std::vector<LongType> axes(ww.permutation.begin(), ww.permutation.end());
    if (axes.empty()) {
      axes.resize(static_cast<size_t>(operand->rankOf()));
      for (size_t i = 0; i < axes.size(); ++i) axes[i] = static_cast<LongType>(i);
    }
    NDArray* permuted = operand->permute(axes, false, false);
    std::vector<LongType> shape = shapeOf(*permuted);
    NDArray* dense = scratch.own(new NDArray('c', shape, operand->dataType(), operand->getContext()));
    dense->assign(permuted);
    delete permuted;
    return dense;
  }

 private:
  bool _grouped;
};

// A contraction operand reshaped to the region's contract_presentation
// ({b, rows, cols} per role: left, right, output; rank 2 when the batch is 1).
// A dense C-ordered operand is reshaped as a view over its own buffer; any
// other layout is first gathered into a dense copy (outputs: written dense and
// assigned back on commit).
class ContractPresentation final : public OperandAdapter {
 public:
  explicit ContractPresentation(size_t role) : _role(role) {}
  const char* name() const override { return "contractPresentation"; }
  std::vector<const char*> attributeReads(const ProgramApiMapping& mapping) const override {
    return {"contract_presentation", "extent"};
  }
  NDArray* adapt(const ResolvedProgramCall& call, NDArray* operand, DelegationScratch& scratch) const override {
    const std::vector<LongType>& presentation = callInts(call, "contract_presentation");
    const std::vector<LongType>& extent = callInts(call, "extent");
    if (presentation.size() != 9 || extent.empty())
      THROW_EXCEPTION("contract_presentation must hold {b, rows, cols} for left, right and output");
    const LongType* p = presentation.data() + 3 * _role;
    std::vector<LongType> shape = extent[0] == 1 ? std::vector<LongType>{p[1], p[2]}
                                                 : std::vector<LongType>{p[0], p[1], p[2]};
    std::vector<LongType> own = shapeOf(*operand);
    if (own == shape) return operand;
    NDArray* dense = operand;
    if (!denseCOrdered(*operand)) {
      dense = scratch.own(new NDArray('c', own, operand->dataType(), operand->getContext()));
      dense->assign(operand);
    }
    NDArray* view = scratch.own(dense->reshape('c', shape, false));
    // A dense C-ordered array always reshapes in place; anything else would
    // hand the vendor an unfilled buffer.
    if (view->buffer() != dense->buffer())
      THROW_EXCEPTION("contractPresentation: a dense C-ordered operand did not reshape as a view");
    return view;
  }
  void commit(NDArray* vendor, NDArray* real, const ResolvedProgramCall&) const override {
    if (vendor->buffer() == real->buffer()) return;
    std::vector<LongType> shape = shapeOf(*real);
    NDArray* view = vendor->reshape('c', shape, false);
    real->assign(view);
    delete view;
  }

 private:
  size_t _role;
};

// Process-lifetime adapter instances, one per distinct parameter set.
template <typename Adapter, typename Key, typename... Args>
const OperandAdapter* interned(const Key& key, Args&&... args) {
  static std::mutex mutex;
  static std::map<Key, const OperandAdapter*> instances;
  std::lock_guard<std::mutex> lock(mutex);
  auto found = instances.find(key);
  if (found != instances.end()) return found->second;
  const OperandAdapter* adapter = new Adapter(std::forward<Args>(args)...);
  instances.emplace(key, adapter);
  return adapter;
}

}  // namespace

const OperandAdapter* nonEmpty() {
  static const NonEmpty adapter;
  return &adapter;
}

const OperandAdapter* rankIn(std::initializer_list<int> ranks) {
  std::set<int> key(ranks);
  return interned<RankIn>(key, key);
}

const OperandAdapter* rankAtMost(int rank) { return interned<RankAtMost>(rank, rank); }

const OperandAdapter* storageIn(std::initializer_list<DataType> types) {
  std::set<DataType> key(types);
  return interned<StorageIn>(key, key);
}

const OperandAdapter* sameShapeAs(size_t inputSlot) { return interned<SameShapeAs>(inputSlot, inputSlot); }

const OperandAdapter* positiveStrides() {
  static const PositiveStrides adapter;
  return &adapter;
}

const OperandAdapter* perChannel() {
  static const PerChannel adapter;
  return &adapter;
}

const OperandAdapter* denseAs(DataType type) {
  return interned<DenseAs>(static_cast<int>(type), type, false);
}

const OperandAdapter* denseC() {
  static const DenseAs adapter(DataType::UNKNOWN, true);
  return &adapter;
}

// LAYOUT/1 (ADR-0159): rejects a non-dense operand at
// admission instead of materializing one (DenseAs above silently densifies;
// this declines). kernelspec::VendorTensorLayout::isDenseAnyOrder() accepts
// BOTH a C- and an F-contiguous layout (ignoring a size-1 axis's stride per
// "THE SIZE-1-AXIS RULE", VendorTensorLayout.h) -- the exact check split.cpp's
// own fix already used to decide whether an input needs a contiguous copy
// before reaching oneDNN's reorder; this adapter generalizes transpose.cpp's
// stronger bypass (never hand oneDNN's reorder a non-dense operand at all,
// even densified) for any vendor whose reorder is not proven correct even on
// a freshly-materialized copy of a previously non-contiguous VIEW. Safe to
// read through VendorTensorLayout rather than shape::strideDescendingCAscendingF
// directly: the actual oneDNN descriptor this check gates
// (mkldnnUtils.cpp's setBlockStrides) is already built from the same layout's
// canonicalized `vendorStrides` (size-1 axes normalized), not the operand's
// raw strides, so admitting a layout that differs from the strict predicate
// only on a size-1 axis's incidental stride can never hand oneDNN a
// descriptor whose strides disagree with what this check validated.
class DenseInDeclaredOrder final : public OperandAdapter {
 public:
  const char* name() const override { return "denseInDeclaredOrder"; }
  std::string admit(const AdapterQuery& query) const override {
    return kernelspec::vendorTensorLayoutOf(*query.operand()).isDenseAnyOrder()
               ? ""
               : "the operand is not C- or F-contiguous (LAYOUT/1's dense-operand rule)";
  }
};

const OperandAdapter* denseInDeclaredOrder() {
  static const DenseInDeclaredOrder adapter;
  return &adapter;
}

// Moved from the deleted ops/declarable/platform/VendorDomainAdmission.h (ADR-0201 DWU-1.2): the one part of it
// that is memory safety, not a value scan.
bool packedOperandsDisjoint(NDArray* x, NDArray* z) {
  return x->dataType() == z->dataType() && x->isSameShape(z) && x->ordering() == z->ordering() &&
         ops::platforms::isPackedLegacyShape(x->shapeInfo()) && ops::platforms::isPackedLegacyShape(z->shapeInfo()) &&
         !ops::platforms::legacyBuffersOverlap(x->buffer(), z->buffer(),
                                               static_cast<LongType>(x->lengthOf() * x->sizeOfT()));
}

bool packedOperandsDisjointOrIdentical(NDArray* x, NDArray* z) {
  return x->dataType() == z->dataType() && x->isSameShape(z) && x->ordering() == z->ordering() &&
         ops::platforms::isPackedLegacyShape(x->shapeInfo()) && ops::platforms::isPackedLegacyShape(z->shapeInfo()) &&
         (x->buffer() == z->buffer() ||
          !ops::platforms::legacyBuffersOverlap(x->buffer(), z->buffer(),
                                                static_cast<LongType>(x->lengthOf() * x->sizeOfT())));
}

const OperandAdapter* flatVector() {
  static const FlatVector adapter;
  return &adapter;
}

const OperandAdapter* transposedLastTwo(size_t transposeIndex) {
  return interned<TransposedLastTwo>(transposeIndex, transposeIndex);
}

const OperandAdapter* windowPadAdapter() {
  static const WindowPadAdapter adapter;
  return &adapter;
}

const OperandAdapter* denseWeights(bool grouped) {
  return interned<DenseWeights>(grouped, grouped);
}

const OperandAdapter* contractPresentation(size_t role) {
  return interned<ContractPresentation>(role, role);
}

}  // namespace kernelspec
}  // namespace sd
