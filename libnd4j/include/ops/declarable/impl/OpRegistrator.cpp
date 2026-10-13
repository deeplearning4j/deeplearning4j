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

#include <mutex>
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
  std::string str(name);
  std::pair<std::string, DeclarableOp*> pair(str, op);
  _declarablesD.insert(pair);

  auto hash = HashHelper::getInstance().getLongHash(str);
  std::pair<LongType, DeclarableOp*> pair2(hash, op);
  _declarablesLD.insert(pair2);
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
}

platforms::PlatformHelperLegacy* OpRegistrator::getPlatformHelperLegacy(
    platforms::LegacyOpFamily family, int opNum, samediff::Engine engine) {
  std::lock_guard<std::mutex> lock(_locker);
  auto it = _legacyHelpers.find({family, opNum, engine});
  return it == _legacyHelpers.end() ? nullptr : it->second;
}

int OpRegistrator::collectLegacyHelpers(platforms::LegacyOpFamily family, int opNum,
    platforms::PlatformHelperLegacy** candidates, bool* useONEDNN, bool* useMPS, bool* useAccelerate) {
  if (!Environment::getInstance().helpersAllowed() || !platforms::LegacyHelperScope::allowed()) return 0;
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
  timing.record(record);
}

bool OpRegistrator::invokeLegacyHelpers(platforms::PlatformHelperLegacy** candidates, int count,
                                        graph::Context& block) {
  for (int i = 0; i < count; ++i) {
    auto helper = candidates[i];
    if (!helper->isUsableWithVersionCheck(block)) continue;
    auto& timing = graph::OpTimingTracker::getInstance();
    const bool doTiming = timing.isEnabled();
    const LongType traceStart = doTiming ? timing.getTraceTimestamp() : 0;
    const auto start = doTiming ? std::chrono::high_resolution_clock::now()
                                : std::chrono::high_resolution_clock::time_point{};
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

bool OpRegistrator::tryInvokeHelperLegacy(platforms::LegacyOpFamily family, int opNum,
    LaunchContext* launchContext, const void* hX, const LongType* xShape, const void* dX,
    void* hZ, const LongType* zShape, void* dZ, void* extraParams) {
  // Element-wise (x -> z of x's shape) families only; reduce3 has its own entry below.
  if (family == platforms::LegacyOpFamily::REDUCE3 || extraParams != nullptr) return false;
  bool useONEDNN = false, useMPS = false, useAccelerate = false;
  platforms::PlatformHelperLegacy* candidates[platforms::KernelDispatchHelper::kMaxHelperEngines];
  const int admitted = collectLegacyHelpers(family, opNum, candidates, &useONEDNN, &useMPS, &useAccelerate);
  if (admitted == 0) return false;
  const auto nativeEngine = samediff::getPreferredParallelEngine();
  const auto dtype = ArrayOptions::dataType(xShape);
  if ((dtype != FLOAT32 && dtype != DOUBLE) || dtype != ArrayOptions::dataType(zShape) ||
      shape::rank(xShape) < 1 || shape::rank(xShape) != shape::rank(zShape) ||
      shape::length(xShape) == 0 || shape::order(xShape) != shape::order(zShape) ||
      !platforms::isPackedLegacyShape(xShape) || !platforms::isPackedLegacyShape(zShape) ||
      shape::length(xShape) > std::numeric_limits<int>::max()) return false;
  for (int i = 0; i < shape::rank(xShape); ++i)
    if (shape::sizeAt(xShape, i) != shape::sizeAt(zShape, i)) return false;
  // Conservative alias admission: unsupported in-place/view contracts stay on
  // the fully view-safe native path; no fallback after a helper has started.
  const auto bytes = shape::length(xShape) * DataTypeUtils::sizeOfElement(dtype);
  if (platforms::legacyBuffersOverlap(hX, hZ, bytes) ||
      platforms::legacyBuffersOverlap(dX, dZ, bytes)) return false;
  if (nativeEngine == samediff::ENGINE_CPU && (hX == nullptr || hZ == nullptr)) return false;
  if (nativeEngine == samediff::ENGINE_CUDA && (dX == nullptr || dZ == nullptr)) return false;
  // No per-call input scan or fallback lives here: once a helper is invoked its
  // result is final, and it replaces native for every call its CHECK admits. A
  // legacy helper is therefore registered only when (1) its output equals the
  // native functor over the WHOLE domain its CHECK admits, either directly or
  // because its IMPL recomputes the elements its vendor kernel gets wrong
  // (legacy_transform_edges.h: fusedUnary per cache-resident block, or one
  // fixupEdges pass, e.g. vendor exp vs sd_exp's clamp, log vs p_log's zero), and
  // (2) it is faster than native at every size its CHECK admits: memory-bound
  // one-pass transforms have no helper, and compute-bound ones carry an element
  // threshold in their CHECK (PlatformLegacyHelperPerfTests measures both;
  // PlatformRegistrationSourceTest enforces the registrations).
  auto lc = launchContext == nullptr ? LaunchContext::defaultContext() : launchContext;
  NDArray x(const_cast<void*>(hX), const_cast<void*>(dX), const_cast<LongType*>(xShape), lc, false, false, 0);
  NDArray z(hZ, dZ, const_cast<LongType*>(zShape), lc, false, false, 0);
  graph::Context block(1);
  block.setUseONEDNN(useONEDNN);
  block.setUseMPS(useMPS);
  block.setUseAccelerate(useAccelerate);
  block.setInputArray(0, &x);
  block.setOutputArray(0, &z);
#ifdef SD_CUDA
  block.setCudaContext(lc->getCudaStream(), lc->getReductionPointer(), lc->getAllocationPointer());
#endif
  return invokeLegacyHelpers(candidates, admitted, block);
}

bool OpRegistrator::tryInvokeHelperLegacyReduce3(int opNum, LaunchContext* launchContext,
    const void* hX, const LongType* xShape, const void* hY, const LongType* yShape,
    void* hZ, const LongType* zShape, void* extraParams) {
  // Host-only family: the CUDA artifact has no reduce3 helper and no hook.
  if (samediff::getPreferredParallelEngine() != samediff::ENGINE_CPU) return false;
  if (extraParams != nullptr && !platforms::legacyReduce3IgnoresExtraParams(opNum)) return false;
  bool useONEDNN = false, useMPS = false, useAccelerate = false;
  platforms::PlatformHelperLegacy* candidates[platforms::KernelDispatchHelper::kMaxHelperEngines];
  const int admitted = collectLegacyHelpers(platforms::LegacyOpFamily::REDUCE3, opNum, candidates,
                                            &useONEDNN, &useMPS, &useAccelerate);
  if (admitted == 0) return false;
  if (hX == nullptr || hY == nullptr || hZ == nullptr) return false;
  // Full reduction of two non-empty arrays paired element by element. Native
  // Reduce3::execScalar pairs x and y by LOGICAL index (each through its own shape and
  // strides); requiring the same shape and order on packed buffers makes buffer
  // position k the same logical element in both, so a contiguous vendor kernel
  // pairs exactly what native pairs.
  const auto dtype = ArrayOptions::dataType(xShape);
  if ((dtype != FLOAT32 && dtype != DOUBLE) || dtype != ArrayOptions::dataType(yShape) ||
      dtype != ArrayOptions::dataType(zShape) ||
      ArrayOptions::arrayType(xShape) == ArrayType::EMPTY || ArrayOptions::arrayType(yShape) == ArrayType::EMPTY ||
      ArrayOptions::arrayType(zShape) == ArrayType::EMPTY ||
      shape::rank(xShape) != shape::rank(yShape) || shape::order(xShape) != shape::order(yShape) ||
      shape::length(xShape) == 0 || shape::length(zShape) != 1 ||
      !platforms::isPackedLegacyShape(xShape) || !platforms::isPackedLegacyShape(yShape) ||
      shape::length(xShape) > std::numeric_limits<int>::max()) return false;
  for (int i = 0; i < shape::rank(xShape); ++i)
    if (shape::sizeAt(xShape, i) != shape::sizeAt(yShape, i)) return false;
  // The scalar z must not alias either operand: native reads x/y to completion
  // before its single store. legacyBuffersOverlap is symmetric over the larger
  // (operand) extent, so it also rejects a z placed anywhere inside x or y.
  const auto bytes = shape::length(xShape) * DataTypeUtils::sizeOfElement(dtype);
  if (platforms::legacyBuffersOverlap(hX, hZ, bytes) || platforms::legacyBuffersOverlap(hY, hZ, bytes))
    return false;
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
  return invokeLegacyHelpers(candidates, admitted, block);
}

void OpRegistrator::registerHelper(platforms::PlatformHelper* op) {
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
    sd_printf("Unknown D operation requested by hash: [%lld]\n", hash);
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
  std::pair<LongType, samediff::Engine> p = {hash, engine};
  if (_helpersLH.count(p) == 0) THROW_EXCEPTION("Requested helper can't be found");

  return _helpersLH[p];
}

platforms::PlatformHelper* OpRegistrator::findPlatformHelper(LongType hash, samediff::Engine engine) {
  auto it = _helpersLH.find(std::pair<LongType, samediff::Engine>(hash, engine));
  return it == _helpersLH.end() ? nullptr : it->second;
}


bool OpRegistrator::hasHelper(LongType hash, samediff::Engine engine) {
  std::pair<LongType, samediff::Engine> p = {hash, engine};
  return _helpersLH.count(p) > 0;
}

bool OpRegistrator::hasAnyHelper(LongType hash) {
  // Filled by registerHelper: one lookup instead of a scan of every helper.
  return _helperHashes.count(hash) > 0;
}

std::vector<platforms::PlatformHelper*> OpRegistrator::getAllHelpersForOp(LongType hash) {
  std::vector<platforms::PlatformHelper*> result;

  for (const auto& entry : _helpersLH) {
    if (entry.first.first == hash) {
      result.push_back(entry.second);
    }
  }

  return result;
}

std::vector<platforms::PlatformHelper*> OpRegistrator::getAllHelpers() { return _uniqueH; }

std::vector<samediff::Engine> OpRegistrator::getAvailableEnginesForOp(LongType hash) {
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
