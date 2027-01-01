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

//
// Created by raver119 on 07.10.2017.
//

#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/HelperAdmissionScope.h>
#include <ops/declarable/OpRegistrationEpoch.h>
#include <ops/declarable/LegacyHelperRouting.h>
#include <ops/declarable/PlatformHelperProviders.h>
#include <execution/EngineNames.h>
#include <execution/OpIdentityKey.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/LegacyExtraParams.h>
#include <graph/kernelspec/RoutingIdentityKeys.h>
#include <system/config/RoutingPolicy.h>

#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <algorithm>
#include <limits>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <cstring>
#include <thread>
#include <graph/profiling/OpTimingTracker.h>
#include <helpers/KernelSelectionEnvironment.h>
#include <system/Environment.h>
#include <system/env_functions.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

///////////////////////////////

template <typename OpName>
__registrator<OpName>::__registrator() {
  auto ptr = new OpName();
  OpRegistrator::getInstance().registerOperation(ptr);
}

template <typename OpName>
__registratorSynonym<OpName>::__registratorSynonym(const char* name, const char* oname) {
  auto ptr = reinterpret_cast<OpName*>(OpRegistrator::getInstance().getOperation(oname));
  if (ptr == nullptr) {
    std::string newName(name);
    std::string oldName(oname);

    OpRegistrator::getInstance().updateMSVC(HashHelper::getInstance().getLongHash(newName), oldName);
    return;
  }
  OpRegistrator::getInstance().registerOperation(name, ptr);
}

///////////////////////////////

OpRegistrator& OpRegistrator::getInstance() {
  static OpRegistrator* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new OpRegistrator();
  });
  return *instance;
}

void OpRegistrator::updateMSVC(LongType newHash, std::string& oldName) {
  std::pair<LongType, std::string> pair(newHash, oldName);
  _msvc.insert(pair);
}

template <typename T>
std::string OpRegistrator::local_to_string(T value) {
  // create an output string stream
  std::ostringstream os;

  // throw the value into the string stream
  os << value;

  // convert the string stream into a string and return
  return os.str();
}

template <>
std::string OpRegistrator::local_to_string(int value) {
  // create an output string stream
  std::ostringstream os;

  // throw the value into the string stream
  os << value;

  // convert the string stream into a string and return
  return os.str();
}

OpRegistrator::~OpRegistrator() {
  // Clean up OpExecTrace objects - must happen in both debug and release builds
  for (auto trace : opexecTrace) {
    delete trace;
  }
  opexecTrace.clear();
  for (auto& helper : _legacyHelpers) delete helper.second;
  _legacyHelpers.clear();

#ifndef _RELEASE
  _msvc.clear();

  for (auto x : _uniqueD) delete x;

  for (auto x : _uniqueH) delete x;

  _uniqueD.clear();

  _uniqueH.clear();

  _declarablesD.clear();

  _declarablesLD.clear();
#endif
}

const char* OpRegistrator::getAllCustomOperations() {
  _locker.lock();

  if (!isInit) {
    _opsList.clear();
    for (SD_MAP_IMPL<std::string, DeclarableOp*>::iterator it = _declarablesD.begin();
         it != _declarablesD.end(); ++it) {
      std::string op = it->first + ":" + local_to_string(it->second->getOpDescriptor()->getHash()) + ":" +
                       local_to_string(it->second->getOpDescriptor()->getNumberOfInputs()) + ":" +
                       local_to_string(it->second->getOpDescriptor()->getNumberOfOutputs()) + ":" +
                       local_to_string(it->second->getOpDescriptor()->allowsInplace()) + ":" +
                       local_to_string(it->second->getOpDescriptor()->getNumberOfTArgs()) + ":" +
                       local_to_string(it->second->getOpDescriptor()->getNumberOfOrdinaryIArgs()) + ":" + ";";
      _opsList += op;
    }

    isInit = true;
  }

  _locker.unlock();

  return _opsList.c_str();
}

bool OpRegistrator::registerOperation(const char* name, DeclarableOp* op) {
  op->initializeDescriptor();
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  // VulkanEagerExecutor::execute() bypasses the per-op catalog for any op
  // whose descriptor carries OP_TRAIT_NATIVE_HOST_LOOP and calls
  // validateAndExecute() directly (see VulkanEagerExecutor.cpp). That call is
  // only recursion-safe when the class was declared with
  // DECLARE_CUSTOM_OP_NATIVE_HOST_LOOP/NATIVE_HOST_LOOP_OP_IMPL, whose
  // validateAndExecute() is the real host body on every backend
  // (usesNativeHostLoopDispatch() == true). An op declared with the ordinary
  // op macro pair instead gets SD_DECLARABLE_OP_EXECUTION_IMPL's Vulkan
  // branch, which forwards back into VulkanEagerExecutor::execute() -- if
  // that op also carried OP_TRAIT_NATIVE_HOST_LOOP, the two would recurse
  // into each other without bound the first time it executes. Catch the
  // misdeclaration once, here, at registration (process start), with a loud
  // failure, instead of letting it manifest as a stack overflow later.
  if (op->getOpDescriptor() != nullptr &&
      op->getOpDescriptor()->hasAnyTrait(OP_TRAIT_NATIVE_HOST_LOOP) &&
      !op->usesNativeHostLoopDispatch()) {
    std::string message =
        "op '" + std::string(name) +
        "' carries OP_TRAIT_NATIVE_HOST_LOOP but is not declared with "
        "DECLARE_CUSTOM_OP_NATIVE_HOST_LOOP/NATIVE_HOST_LOOP_OP_IMPL; on a "
        "Vulkan build VulkanEagerExecutor::execute() would recurse into "
        "itself calling this op's validateAndExecute(). Switch this op's "
        "declaration/implementation macros.";
    THROW_EXCEPTION(message.c_str());
  }
#endif
  std::string str(name);
  std::pair<std::string, DeclarableOp*> pair(str, op);
  _declarablesD.insert(pair);

  auto hash = HashHelper::getInstance().getLongHash(str);
  std::pair<LongType, DeclarableOp*> pair2(hash, op);
  _declarablesLD.insert(pair2);
  {
    std::lock_guard<std::mutex> lock(_locker);
    isInit = false;
  }
  advanceOpRegistrationEpoch();
  return true;
}

void OpRegistrator::registerOpExec(OpExecTrace *opExecTrace) {
  this->opexecTrace.push_back(opExecTrace);
}

bool OpRegistrator::traceOps() {
  return this->isTrace;
}

void OpRegistrator::toggleTraceOps(bool traceOps) {
  this->isTrace = traceOps;
}

void OpRegistrator::purgeOpExecs() {
  for (auto trace : this->opexecTrace) {
    delete trace;
  }
  this->opexecTrace.clear();
}

std::vector<OpExecTrace *>  * OpRegistrator::execTrace() {
  return &(this->opexecTrace);
}

/**
 * This method registers operation
 *
 * @param op
 */
bool OpRegistrator::registerOperation(DeclarableOp* op) {
  _uniqueD.emplace_back(op);
  return registerOperation(op->getOpName()->c_str(), op);
}

// Guards the helper tables (_helpersLH, _helpersH, _uniqueH, _helperHashes). A deferred resolver
// (PlatformHelperProviders.h) registers a helper when a lookup first names its op, on whichever thread
// that is, while other threads read the tables. Never destroyed: lookups run from threads that may
// outlive static destruction.
static std::shared_mutex& helperTableMutex() {
  static auto* mutex = new std::shared_mutex();
  return *mutex;
}

// Op numbers overlap between legacy families, so presence is keyed by both.
static inline uint64_t legacyOpKey(platforms::LegacyOpFamily family, int opNum) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(family)) << 32) | static_cast<uint32_t>(opNum);
}

void OpRegistrator::registerHelperLegacy(platforms::PlatformHelperLegacy* helper) {
  std::lock_guard<std::mutex> lock(_locker);
  const auto entry = helper->getEntry();
  if (!_legacyHelpers.emplace(entry, helper).second)
    THROW_EXCEPTION("Tried to double register PlatformHelperLegacy");
  _legacyHelperOps.insert(legacyOpKey(entry.family, entry.opNum));
  advanceOpRegistrationEpoch();
}

platforms::PlatformHelperLegacy* OpRegistrator::getPlatformHelperLegacy(
    platforms::LegacyOpFamily family, int opNum, samediff::Engine engine) {
  runDeferredHelperProviders();
  resolveDeferredLegacyHelpers(static_cast<int>(family), opNum, static_cast<int>(engine));
  std::lock_guard<std::mutex> lock(_locker);
  auto it = _legacyHelpers.find({family, opNum, engine});
  return it == _legacyHelpers.end() ? nullptr : it->second;
}

int OpRegistrator::collectLegacyHelpers(platforms::LegacyOpFamily family, int opNum,
    platforms::PlatformHelperLegacy** candidates, bool* useONEDNN, bool* useMPS, bool* useAccelerate) {
  // env_helpersAllowed, not Environment::helpersAllowed: the one helper gate,
  // which also honours a BlasHelper::ThreadDelegationOff scope.
  if (!sd::env_helpersAllowed() || !platforms::LegacyHelperScope::allowed()) return 0;
  runDeferredHelperProviders();
  resolveDeferredLegacyHelpers(static_cast<int>(family), opNum, kAnyHelperEngine);
  // These helpers are optional optimizations of the CPU/CUDA artifact only.
  // Device-only Vulkan/TPU never enter a host/vendor fallback here.
  const auto nativeEngine = samediff::getPreferredParallelEngine();
  if (nativeEngine != samediff::ENGINE_CPU && nativeEngine != samediff::ENGINE_CUDA) return 0;
  // The same fixed engine order as custom-op dispatch (KernelDispatchHelper::helperEngines):
  // CPU artifact {CPU, ONEDNN, ARM, ACCELERATE, MLIR, MPS}; CUDA artifact {CUDA}.
  const samediff::Engine* engines = nullptr;
  const int engineCount = platforms::KernelDispatchHelper::helperEngines(engines);
  const bool forced = platforms::KernelSelectionEnvironment::hasForcedEngine();
  const auto forcedEngine = samediff::resolveConfiguredEngine(platforms::KernelSelectionEnvironment::getForcedEngine());
  auto caller = platforms::LegacyHelperScope::context();
  *useONEDNN = caller != nullptr ? caller->isUseONEDNN() : sd::env_isUseONEDNN();
  *useMPS = caller != nullptr ? caller->isUseMPS() : sd::env_isUseMPS();
  *useAccelerate = caller != nullptr ? caller->isUseAccelerate() : sd::env_isUseAccelerate();
  int candidateCount = 0;
  {
    std::lock_guard<std::mutex> lock(_locker);
    // ONE lookup: an op with no legacy helper on any engine is native-only, exactly like a
    // custom op without helpers (KernelDispatchHelper::hasAnyHelper): a forced engine does
    // not concern it.
    if (_legacyHelperOps.count(legacyOpKey(family, opNum)) == 0) return 0;
    if (forced && std::find(engines, engines + engineCount, forcedEngine) == engines + engineCount)
      THROW_EXCEPTION("Forced engine is incompatible with the legacy artifact");
    for (int i = 0; i < engineCount; ++i) {
      const auto engine = engines[i];
      if ((forced && engine != forcedEngine) ||
          platforms::KernelSelectionEnvironment::isEngineDisabled(engine) ||
          !platforms::KernelDispatchHelper::helperEngineEnabled(engine, *useONEDNN, *useMPS, *useAccelerate))
        continue;
      auto it = _legacyHelpers.find({family, opNum, engine});
      if (it != _legacyHelpers.end()) candidates[candidateCount++] = it->second;
    }
  }
  int admitted = 0;
  for (int i = 0; i < candidateCount; ++i)
    if (candidates[i]->validateRuntimeVersion() && candidates[i]->hasRequiredCapabilities())
      candidates[admitted++] = candidates[i];
  return admitted;
}

// Legacy helpers run outside DeclarableOp::execute, so they record their own op-timing row, named
// by the helper (family, op and engine, e.g. TRANSFORM_FLOAT_Sqrt_ENGINE_MLIR) with usedHelper set:
// the only positive signal that an admitted legacy helper replaced the native transform.
static void recordLegacyHelperUse(platforms::PlatformHelperLegacy* helper, LongType traceStart,
                                  std::chrono::high_resolution_clock::time_point start) {
  auto& timing = graph::OpTimingTracker::getInstance();
  const LongType nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::high_resolution_clock::now() - start).count();
  graph::OpTimingRecord record;
  record.hash = helper->hash();
  const std::string name = helper->name();
  const size_t len = std::min(name.size(), graph::OP_NAME_MAX_LEN - 1);
  std::memcpy(record.name, name.c_str(), len);
  record.name[len] = '\0';
  record.phaseNanos[static_cast<int>(graph::OpPhase::HELPER_EXEC)] = nanos;
  record.phaseNanos[static_cast<int>(graph::OpPhase::TOTAL)] = nanos;
  record.timestampNanos = traceStart;
  record.threadId = std::this_thread::get_id();
  record.usedHelper = true;
  record.helperEngine = static_cast<int>(helper->engine());
  timing.record(record);
}

bool OpRegistrator::invokeLegacyHelpers(platforms::PlatformHelperLegacy** candidates, int count,
                                        graph::Context& block) {
  // Admission and invocation of one candidate are one span on this thread with nothing in between
  // that changes `block`: what the helper resolved to answer isUsable is carried to its invokeHelper
  // (HelperAdmissionScope.h) instead of being resolved a second time.
  platforms::HelperAdmissionScope admission(&block);
  for (int i = 0; i < count; ++i) {
    auto helper = candidates[i];
    if (!helper->isUsableWithVersionCheck(block)) continue;
    auto& timing = graph::OpTimingTracker::getInstance();
    const bool doTiming = timing.isEnabled();
    const LongType traceStart = doTiming ? timing.getTraceTimestamp() : 0;
    const auto start = doTiming ? std::chrono::high_resolution_clock::now()
                                : std::chrono::high_resolution_clock::time_point{};
    admission.seal();
    {
      platforms::LegacyHelperScope scope(false);
      if (helper->invokeHelper(block) != Status::OK)
        THROW_EXCEPTION("Legacy platform helper failed after invocation");
    }
    graph::getIndirectHelperTracker().markHelperUsed();
    if (doTiming) recordLegacyHelperUse(helper, traceStart, start);
    return true;
  }
  return false;
}

// ---- ADR-0167, eager level, legacy entry points (LegacyHelperRouting.h) ----

// The graph::LEGACY_* code the census and the routing keys name `family` by, and its key prefix.
static const platforms::HookedLegacyFamily* hookedLegacyFamily(platforms::LegacyOpFamily family) {
  size_t count = 0;
  const platforms::HookedLegacyFamily* table = platforms::hookedLegacyFamilies(count);
  for (size_t i = 0; i < count; ++i)
    if (table[i].family == family) return &table[i];
  return nullptr;
}

// The nd4j.helpers.opPriority rule matching this legacy call, or a default (hasRule == false)
// decision when: no rule is set at all (one atomic load -- the common case, and the only cost this
// adds to a legacy op); helper dispatch is not in play for this call (the gate collectLegacyHelpers
// applies: helpers disallowed, or a nested native op inside a running helper); an engine is forced
// (a forced engine outranks a rule in custom-op dispatch too); or no rule names this op. The keys
// are the one ordered list every routing level resolves (kernelspec::routingIdentityKeys): the
// legacy identity, then the KernelSpec row it lowers to.
static sd::config::RoutingDecision resolveLegacyRoutingPolicy(platforms::LegacyOpFamily family, int opNum,
                                                               const LongType* xShape) {
  if (!sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER))
    return sd::config::RoutingDecision{};
  if (!sd::env_helpersAllowed() || !platforms::LegacyHelperScope::allowed() ||
      platforms::KernelSelectionEnvironment::hasForcedEngine())
    return sd::config::RoutingDecision{};
  const platforms::HookedLegacyFamily* hooked = hookedLegacyFamily(family);
  if (hooked == nullptr || !platforms::eagerLegacyHelperHookExists(hooked->code))
    return sd::config::RoutingDecision{};
  const std::string dtype = xShape != nullptr ? sd::execution::dtypeToken(ArrayOptions::dataType(xShape))
                                              : std::string(sd::execution::noDtypeToken());
  for (const std::string& key : sd::kernelspec::routingIdentityKeys(
           hooked->code, opNum, std::string(), sd::kernelspec::routingRowNameFor(hooked->code, opNum, 0))) {
    sd::config::RoutingDecision decision = sd::config::RoutingPolicy::getInstance().resolve(
        sd::config::RoutingLevel::EAGER_HELPER, key, dtype, sd::execution::currentArtifactDeviceProfileName());
    if (decision.hasRule) return decision;
  }
  return sd::config::RoutingDecision{};
}

// "Only the listed choices are candidates, in the listed order": keeps the collected candidates the
// rule lists, in the rule's order, up to its first `native` (nothing listed after `native` is
// reachable, as in custom-op dispatch). Returns the new candidate count.
static int applyLegacyRoutingChoices(const sd::config::RoutingDecision& routing,
                                     platforms::PlatformHelperLegacy** candidates, int count) {
  platforms::PlatformHelperLegacy* ordered[platforms::KernelDispatchHelper::kMaxHelperEngines];
  int kept = 0;
  for (const std::string& choice : routing.choices) {
    if (sd::config::isNativeRoutingChoice(choice)) break;
    samediff::Engine engine;
    if (!samediff::tryParseEngineName(choice, engine)) continue;  // validated when the rule was set
    for (int i = 0; i < count; ++i) {
      if (candidates[i] == nullptr || candidates[i]->getEntry().engine != engine) continue;
      ordered[kept++] = candidates[i];
      candidates[i] = nullptr;  // an engine listed twice is still one candidate
      break;
    }
  }
  for (int i = 0; i < kept; ++i) candidates[i] = ordered[i];
  return kept;
}

// A legacy call no helper takes runs the native body (returns false to the hook's caller) -- unless
// the rule that matched it excludes `native`. Then it fails closed, naming the rule, the op, the
// listed choices and why none took the call: the same contract custom-op dispatch reports through
// recordEagerRoutingPolicyFailure. The hooks return a bool, so the failure is thrown.
static bool legacyCallStaysNative(const sd::config::RoutingDecision& routing, platforms::LegacyOpFamily family,
                                  int opNum, const char* why) {
  if (!routing.excludesNative()) return false;
  std::string choices;
  for (const std::string& choice : routing.choices) {
    if (!choices.empty()) choices += ", ";
    choices += choice;
  }
  const platforms::HookedLegacyFamily* hooked = hookedLegacyFamily(family);
  const std::string identity =
      hooked != nullptr ? sd::execution::legacyIdentityKey(hooked->prefix, opNum) : std::to_string(opNum);
  const std::string message = "nd4j.helpers.opPriority rule '" + routing.ruleText +
                              "' excludes 'native' for legacy op '" + identity + "' and lists [" + choices +
                              "], but " + why + "; failing closed instead of running the native body";
  THROW_EXCEPTION(message.c_str());
  return false;
}

bool OpRegistrator::tryInvokeHelperLegacy(platforms::LegacyOpFamily family, int opNum,
    LaunchContext* launchContext, const void* hX, const LongType* xShape, const void* dX,
    void* hZ, const LongType* zShape, void* dZ, void* extraParams, const std::vector<double>* hostTArgs) {
  // ADR-0167: the nd4j.helpers.opPriority rule for this op, if one is set. Every "no helper takes
  // this call" exit below goes through staysNative, which fails closed when that rule excludes
  // `native` and otherwise returns false exactly as before.
  const sd::config::RoutingDecision routing = resolveLegacyRoutingPolicy(family, opNum, xShape);
  const auto staysNative = [&](const char* why) { return legacyCallStaysNative(routing, family, opNum, why); };
  // Element-wise (x -> z of x's shape) families only; reduce3 has its own entry below.
  if (family == platforms::LegacyOpFamily::REDUCE3)
    return staysNative("this hook takes an element-wise transform; reduce3 has its own entry");
  bool useONEDNN = false, useMPS = false, useAccelerate = false;
  platforms::PlatformHelperLegacy* candidates[platforms::KernelDispatchHelper::kMaxHelperEngines];
  int admitted = collectLegacyHelpers(family, opNum, candidates, &useONEDNN, &useMPS, &useAccelerate);
  if (routing.hasRule) admitted = applyLegacyRoutingChoices(routing, candidates, admitted);
  if (admitted == 0)
    return staysNative("none of the listed helper engines is registered for this op, enabled and admitted "
                       "on this artifact");
  const auto nativeEngine = samediff::getPreferredParallelEngine();
  const auto dtype = ArrayOptions::dataType(xShape);
  // No dtype gate here: every registered legacy helper (ACL / MLIR / derived delegation) admits the
  // call's input and output dtypes itself, through its own per-dtype lane tokens or program mappings.
  // Packed operands of one rank and shape. Their orders may differ (a transposed view into a fresh result): each
  // helper's own admission decides whether it takes that (packedOperandsDisjointOrIdentical asks one order; the
  // oneDNN UNARY_MATH row reads each operand through its own strides). Packed keeps the byte extent below exact.
  if (shape::rank(xShape) < 1 || shape::rank(xShape) != shape::rank(zShape) ||
      shape::length(xShape) == 0 ||
      !platforms::isPackedLegacyShape(xShape) || !platforms::isPackedLegacyShape(zShape) ||
      shape::length(xShape) > std::numeric_limits<int>::max())
    return staysNative("the call's rank or layout is outside what a legacy transform helper takes "
                       "(packed, non-empty, x and z of one rank)");
  for (int i = 0; i < shape::rank(xShape); ++i)
    if (shape::sizeAt(xShape, i) != shape::sizeAt(zShape, i))
      return staysNative("x and z have different shapes");
  // Alias admission. The exact in-place alias -- x and z one buffer, one order, one element width, so element i of
  // each is the same memory -- is offered to the helpers, and each admits or declines it in its own admission (an
  // element-wise vendor kernel reads x before writing z; packedOperandsDisjointOrIdentical). A partial overlap is
  // never offered: no helper takes it. x and z may differ in dtype (TRANSFORM_FLOAT int -> float): the wider
  // extent bounds both buffers, and a dtype change is never the exact alias.
  const auto xWidth = DataTypeUtils::sizeOfElement(dtype);
  const auto zWidth = DataTypeUtils::sizeOfElement(ArrayOptions::dataType(zShape));
  const auto bytes = shape::length(xShape) * std::max(xWidth, zWidth);
  const bool exactAlias = hX == hZ && dX == dZ && shape::order(xShape) == shape::order(zShape) && xWidth == zWidth;
  if (!exactAlias && (platforms::legacyBuffersOverlap(hX, hZ, bytes) || platforms::legacyBuffersOverlap(dX, dZ, bytes)))
    return staysNative("x and z partially overlap, which no legacy transform helper takes");
  if (nativeEngine == samediff::ENGINE_CPU && (hX == nullptr || hZ == nullptr))
    return staysNative("the call has no host buffers");
  if (nativeEngine == samediff::ENGINE_CUDA && (dX == nullptr || dZ == nullptr))
    return staysNative("the call has no device buffers");
  // The op's own arguments (Swish's beta, ...). A helper answers on a Context built here, so
  // without them it would compute with the row's defaults. A caller that still holds them as
  // values (a legacy declarable op's Context) passes them as hostTArgs. Otherwise a legacy call
  // carries them as one raw extraParams buffer in the call's dtype, with no length: the
  // (family, opNum) row names the scalars it reads (ScalarParamSpec), and
  // legacyExtraParamsAsTArgs reads exactly that prefix, the same contract every other lane that
  // receives legacy calls sizes its tArgs by.
  std::vector<double> tArgs;
  if (hostTArgs != nullptr) {
    tArgs = *hostTArgs;
  } else if (extraParams != nullptr) {
    // On CPU the buffer is host memory (ExtraArguments on CPU, the Java executioner's host
    // DataBuffer). On CUDA it is the device copy, which the host reads only through a
    // synchronizing copy; the caller that holds the values passes them as hostTArgs.
    if (nativeEngine != samediff::ENGINE_CPU)
      return staysNative("the call's extra parameters reached the hook only as device memory, without host values");
    size_t familyCount = 0;
    const platforms::HookedLegacyFamily* families = platforms::hookedLegacyFamilies(familyCount);
    int code = -1;
    for (size_t i = 0; i < familyCount; ++i)
      if (families[i].family == family) code = families[i].code;
    if (code < 0 || kernelspec::KernelSpecRegistry::getInstance().findLegacy(code, opNum) == nullptr)
      return staysNative("the call carries extra parameters and no KernelSpec row names the ones it reads");
    tArgs = kernelspec::legacyExtraParamsAsTArgs(code, opNum, extraParams, ArrayOptions::dataType(zShape));
  }
  // No per-call input scan or fallback lives here: once a helper is invoked its
  // result is final, and it replaces native for every call its CHECK admits.
  // A helper declines only when its vendor/lane has no program for the call
  // (op, dtypes, layout); element values never decide admission. Where the
  // vendor's numerics differ from the native functor (vendor exp vs sd_exp's
  // clamp, log vs p_log's zero), that difference is a reported fact
  // (approximateTranscendental) bounded by test tolerances, not a decline.
  auto lc = launchContext == nullptr ? LaunchContext::defaultContext() : launchContext;
  NDArray x(const_cast<void*>(hX), const_cast<void*>(dX), const_cast<LongType*>(xShape), lc, false, false, 0);
  NDArray z(hZ, dZ, const_cast<LongType*>(zShape), lc, false, false, 0);
  graph::Context block(1);
  block.setUseONEDNN(useONEDNN);
  block.setUseMPS(useMPS);
  block.setUseAccelerate(useAccelerate);
  block.setInputArray(0, &x);
  block.setOutputArray(0, &z);
  if (!tArgs.empty()) block.setTArguments(tArgs);
#ifdef SD_CUDA
  block.setCudaContext(lc->getCudaStream(), lc->getReductionPointer(), lc->getAllocationPointer());
#endif
  if (invokeLegacyHelpers(candidates, admitted, block)) return true;
  return staysNative("none of the listed helpers admits this call");
}

bool OpRegistrator::tryInvokeHelperLegacyReduce3(int opNum, LaunchContext* launchContext,
    const void* hX, const LongType* xShape, const void* hY, const LongType* yShape,
    void* hZ, const LongType* zShape, void* extraParams) {
  // Host-only family: the CUDA artifact has no reduce3 helper and no hook.
  if (samediff::getPreferredParallelEngine() != samediff::ENGINE_CPU) return false;
  // ADR-0167: as in tryInvokeHelperLegacy, every "no helper takes this call" exit below fails closed
  // when the rule that matched this op excludes `native`.
  const sd::config::RoutingDecision routing =
      resolveLegacyRoutingPolicy(platforms::LegacyOpFamily::REDUCE3, opNum, xShape);
  const auto staysNative = [&](const char* why) {
    return legacyCallStaysNative(routing, platforms::LegacyOpFamily::REDUCE3, opNum, why);
  };
  if (extraParams != nullptr && !platforms::legacyReduce3IgnoresExtraParams(opNum))
    return staysNative("the call passes extra parameters this reduce3 op reads, which no helper takes");
  bool useONEDNN = false, useMPS = false, useAccelerate = false;
  platforms::PlatformHelperLegacy* candidates[platforms::KernelDispatchHelper::kMaxHelperEngines];
  int admitted = collectLegacyHelpers(platforms::LegacyOpFamily::REDUCE3, opNum, candidates,
                                      &useONEDNN, &useMPS, &useAccelerate);
  if (routing.hasRule) admitted = applyLegacyRoutingChoices(routing, candidates, admitted);
  if (admitted == 0)
    return staysNative("none of the listed helper engines is registered for this op, enabled and admitted "
                       "on this artifact");
  if (hX == nullptr || hY == nullptr || hZ == nullptr) return staysNative("the call has no host buffers");
  // Full reduction of two non-empty arrays paired element by element. Native
  // Reduce3::execScalar pairs x and y by LOGICAL index (each through its own shape and
  // strides); requiring the same shape and order on packed buffers makes buffer
  // position k the same logical element in both, so a contiguous vendor kernel
  // pairs exactly what native pairs.
  const auto dtype = ArrayOptions::dataType(xShape);
  // x and y share one dtype (native Reduce3 pairs them under one template type); z's dtype is
  // native's output type and every helper admits the (x, z) dtype pair through its own mappings.
  if (dtype != ArrayOptions::dataType(yShape) ||
      ArrayOptions::arrayType(xShape) == ArrayType::EMPTY || ArrayOptions::arrayType(yShape) == ArrayType::EMPTY ||
      ArrayOptions::arrayType(zShape) == ArrayType::EMPTY ||
      shape::rank(xShape) != shape::rank(yShape) || shape::order(xShape) != shape::order(yShape) ||
      shape::length(xShape) == 0 || shape::length(zShape) != 1 ||
      !platforms::isPackedLegacyShape(xShape) || !platforms::isPackedLegacyShape(yShape) ||
      shape::length(xShape) > std::numeric_limits<int>::max())
    return staysNative("the call's rank, order or layout is outside what a legacy reduce3 helper takes "
                       "(x and y of one dtype, packed non-empty operands, a scalar result)");
  for (int i = 0; i < shape::rank(xShape); ++i)
    if (shape::sizeAt(xShape, i) != shape::sizeAt(yShape, i))
      return staysNative("x and y have different shapes");
  // The scalar z must not alias either operand: native reads x/y to completion
  // before its single store. legacyBuffersOverlap is symmetric over the larger
  // (operand) extent, so it also rejects a z placed anywhere inside x or y.
  const auto bytes = shape::length(xShape) * DataTypeUtils::sizeOfElement(dtype);
  if (platforms::legacyBuffersOverlap(hX, hZ, bytes) || platforms::legacyBuffersOverlap(hY, hZ, bytes))
    return staysNative("the scalar result overlaps an operand, which no legacy reduce3 helper takes");
  // Exactness contract for reductions: native's own scalar is not a fixed function
  // of the inputs; Reduce3::execScalar splits [0, n) into
  // samediff::Threads::parallel_for(func, 0, n, 1, min(64, env_maxThreads())) chunks,
  // accumulates each chunk in Z, then merges the chunk partials serially in
  // thread order (reduce3.hpp:71-138). A REDUCE3 helper keeps that same chunking
  // and in-order Z merge and may differ from native only in the summation order
  // INSIDE a chunk (a vendor kernel's SIMD lanes), i.e. within the rounding
  // spread native already shows across thread counts.
  auto lc = launchContext == nullptr ? LaunchContext::defaultContext() : launchContext;
  NDArray x(const_cast<void*>(hX), nullptr, const_cast<LongType*>(xShape), lc, false, false, 0);
  NDArray y(const_cast<void*>(hY), nullptr, const_cast<LongType*>(yShape), lc, false, false, 0);
  NDArray z(hZ, nullptr, const_cast<LongType*>(zShape), lc, false, false, 0);
  graph::Context block(1);
  block.setUseONEDNN(useONEDNN);
  block.setUseMPS(useMPS);
  block.setUseAccelerate(useAccelerate);
  block.setInputArray(0, &x);
  block.setInputArray(1, &y);
  block.setOutputArray(0, &z);
  if (invokeLegacyHelpers(candidates, admitted, block)) return true;
  return staysNative("none of the listed helpers admits this call");
}

void OpRegistrator::registerHelper(platforms::PlatformHelper* op) {
  std::unique_lock<std::shared_mutex> tables(helperTableMutex());
  std::pair<LongType, samediff::Engine> p = {op->hash(), op->engine()};
  if (_helpersLH.count(p) > 0) THROW_EXCEPTION("Tried to double register PlatformHelper");

  _uniqueH.emplace_back(op);

  sd_debug("Adding helper for op \"%s\": [%lld - %i]\n", op->name().c_str(), op->hash(), (int)op->engine());

  std::pair<std::pair<std::string, samediff::Engine>, platforms::PlatformHelper*> pair(
      {op->name(), op->engine()}, op);
  _helpersH.insert(pair);

  std::pair<std::pair<LongType, samediff::Engine>, platforms::PlatformHelper*> pair2(p, op);
  _helpersLH.insert(pair2);
  _helperHashes.insert(op->hash());
  advanceOpRegistrationEpoch();
}



DeclarableOp* OpRegistrator::getOperation(const char* name) {
  std::string str(name);
  return getOperation(str);
}

/**
 * This method returns registered Op by name
 *
 * @param name
 * @return
 */
DeclarableOp* OpRegistrator::getOperation(LongType hash) {
  // All accesses to _declarablesLD must be under the lock because concurrent
  // insert() can trigger a rehash, invalidating iterators/buckets that a
  // lockless count()/at() is traversing → heap corruption.
  _locker.lock();

  auto it = _declarablesLD.find(hash);
  if (it != _declarablesLD.end()) {
    auto* op = it->second;
    _locker.unlock();
    return op;
  }

  // Not in the fast-lookup map — check the string-keyed map
  if (!_msvc.count(hash)) {
    _locker.unlock();
    // A miss is this lookup's nullptr answer, at the level the by-name
    // overload below reports its own: callers use it as "has this hash a
    // declarable op" for rows that have none (a transient KernelSpec row's
    // synthetic hash), where an unconditional line per query was 81% of a
    // probe run's log.
    sd_debug("Unknown D operation requested by hash: [%lld]\n", hash);
    return nullptr;
  }

  auto str = _msvc.at(hash);
  auto op = _declarablesD.at(str);
  auto oHash = op->getOpDescriptor()->getHash();

  std::pair<LongType, DeclarableOp*> pair(oHash, op);
  _declarablesLD.insert(pair);

  _locker.unlock();
  return op;
}

DeclarableOp* OpRegistrator::getOperation(std::string& name) {
  if (!_declarablesD.count(name)) {
    sd_debug("Unknown operation requested: [%s]\n", name.c_str());
    return nullptr;
  }

  return _declarablesD.at(name);
}

platforms::PlatformHelper* OpRegistrator::getPlatformHelper(LongType hash, samediff::Engine engine) {
  runDeferredHelperProviders();
  resolveDeferredHelpers(hash, static_cast<int>(engine));
  std::shared_lock<std::shared_mutex> tables(helperTableMutex());
  const auto it = _helpersLH.find(std::pair<LongType, samediff::Engine>(hash, engine));
  if (it == _helpersLH.end()) THROW_EXCEPTION("Requested helper can't be found");
  return it->second;
}

platforms::PlatformHelper* OpRegistrator::findPlatformHelper(LongType hash, samediff::Engine engine) {
  runDeferredHelperProviders();
  resolveDeferredHelpers(hash, static_cast<int>(engine));
  std::shared_lock<std::shared_mutex> tables(helperTableMutex());
  auto it = _helpersLH.find(std::pair<LongType, samediff::Engine>(hash, engine));
  return it == _helpersLH.end() ? nullptr : it->second;
}


bool OpRegistrator::hasHelper(LongType hash, samediff::Engine engine) {
  runDeferredHelperProviders();
  resolveDeferredHelpers(hash, static_cast<int>(engine));
  std::shared_lock<std::shared_mutex> tables(helperTableMutex());
  std::pair<LongType, samediff::Engine> p = {hash, engine};
  return _helpersLH.count(p) > 0;
}

bool OpRegistrator::hasAnyHelper(LongType hash) {
  runDeferredHelperProviders();
  resolveDeferredHelpers(hash, kAnyHelperEngine);
  std::shared_lock<std::shared_mutex> tables(helperTableMutex());
  // Filled by registerHelper: one lookup instead of a scan of every helper.
  return _helperHashes.count(hash) > 0;
}

std::vector<platforms::PlatformHelper*> OpRegistrator::getAllHelpersForOp(LongType hash) {
  runDeferredHelperProviders();
  resolveDeferredHelpers(hash, kAnyHelperEngine);
  std::shared_lock<std::shared_mutex> tables(helperTableMutex());
  std::vector<platforms::PlatformHelper*> result;

  for (const auto& entry : _helpersLH) {
    if (entry.first.first == hash) {
      result.push_back(entry.second);
    }
  }

  return result;
}

std::vector<platforms::PlatformHelper*> OpRegistrator::getAllHelpers() {
  runDeferredHelperProviders();
  resolveAllDeferredHelpers();
  std::shared_lock<std::shared_mutex> tables(helperTableMutex());
  return _uniqueH;
}

std::vector<samediff::Engine> OpRegistrator::getAvailableEnginesForOp(LongType hash) {
  runDeferredHelperProviders();
  resolveDeferredHelpers(hash, kAnyHelperEngine);
  std::shared_lock<std::shared_mutex> tables(helperTableMutex());
  std::vector<samediff::Engine> result;

  for (const auto& entry : _helpersLH) {
    if (entry.first.first == hash) {
      result.push_back(entry.first.second);
    }
  }

  return result;
}

int OpRegistrator::numberOfOperations() { return (int)_declarablesLD.size(); }

std::vector<std::string> OpRegistrator::getAllRegisteredOpNames() {
  std::vector<std::string> result;

  for (const auto& entry : _declarablesD) {
    result.push_back(entry.first);
  }

  return result;
}

std::vector<LongType> OpRegistrator::getAllHashes() {
  std::vector<LongType> result;

  for (auto& v : _declarablesLD) {
    result.emplace_back(v.first);
  }

  return result;
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

// HelperAdmissionScope.h: the calling thread's innermost isUsable -> invokeHelper span.
namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN
namespace {
thread_local HelperAdmissionScope* tl_admissionScope = nullptr;
}  // namespace

HelperAdmissionScope::HelperAdmissionScope(const void* block) : _outer(tl_admissionScope), _block(block) {
  tl_admissionScope = this;
}

HelperAdmissionScope::~HelperAdmissionScope() {
  drop();
  tl_admissionScope = _outer;
}

void HelperAdmissionScope::drop() {
  if (_payload != nullptr && _destroy != nullptr) _destroy(_payload);
  _payload = nullptr;
  _destroy = nullptr;
  _helper = nullptr;
}

bool HelperAdmissionScope::admitting(const void* block) {
  const HelperAdmissionScope* scope = tl_admissionScope;
  return scope != nullptr && !scope->_sealed && block != nullptr && scope->_block == block;
}

bool HelperAdmissionScope::carry(const void* helper, const void* block, void* payload, void (*destroy)(void*)) {
  if (!admitting(block) || payload == nullptr || destroy == nullptr) return false;
  HelperAdmissionScope* scope = tl_admissionScope;
  scope->drop();
  scope->_helper = helper;
  scope->_payload = payload;
  scope->_destroy = destroy;
  return true;
}

bool HelperAdmissionScope::holds(const void* helper, const void* block) {
  const HelperAdmissionScope* scope = tl_admissionScope;
  return scope != nullptr && scope->_payload != nullptr && scope->_helper == helper && scope->_block == block;
}

void* HelperAdmissionScope::take(const void* helper, const void* block) {
  HelperAdmissionScope* scope = tl_admissionScope;
  if (scope == nullptr || scope->_payload == nullptr || scope->_helper != helper || scope->_block != block)
    return nullptr;
  void* payload = scope->_payload;
  scope->_payload = nullptr;
  scope->_destroy = nullptr;
  scope->_helper = nullptr;
  return payload;
}

// LegacyHelperRouting.h: which legacy families this artifact's NativeOpExecutioner calls a helper hook
// for. hookedLegacyFamilies() (PlatformHelperLegacy.h) is the table of families that have a hook at
// all; the CUDA executioner calls only the transform hook (tryInvokeHelperLegacyReduce3 is host-only),
// and a device-only artifact's executioner calls none.
bool eagerLegacyHelperHookExists(int legacyFamilyCode) {
  const auto nativeEngine = samediff::getPreferredParallelEngine();
  if (nativeEngine != samediff::ENGINE_CPU && nativeEngine != samediff::ENGINE_CUDA) return false;
  size_t count = 0;
  const HookedLegacyFamily* table = hookedLegacyFamilies(count);
  for (size_t i = 0; i < count; ++i) {
    if (table[i].code != legacyFamilyCode) continue;
    return table[i].family != LegacyOpFamily::REDUCE3 || nativeEngine == samediff::ENGINE_CPU;
  }
  return false;
}
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

namespace std {
size_t hash<std::pair<sd::LongType, samediff::Engine>>::operator()(
    const std::pair<sd::LongType, samediff::Engine>& k) const {
  using std::hash;
  auto res = std::hash<sd::LongType>()(k.first);
  res ^= std::hash<sd::LongType>()((sd::LongType)k.second) + 0x9e3779b9 + (res << 6) + (res >> 2);
  return res;
}

size_t hash<std::pair<std::string, samediff::Engine>>::operator()(
    const std::pair<std::string, samediff::Engine>& k) const {
  using std::hash;
  auto res = std::hash<std::string>()(k.first);
  res ^= std::hash<sd::LongType>()((sd::LongType)k.second) + 0x9e3779b9 + (res << 6) + (res >> 2);
  return res;
}
}  // namespace std
