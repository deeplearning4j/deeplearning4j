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

#ifndef LIBND4J_OPREGISTRATOR_H
#define LIBND4J_OPREGISTRATOR_H

#include <execution/Engine.h>
#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/PlatformHelperLegacy.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// handlers part
#include <csignal>
#include <cstdlib>

#ifndef __JAVACPP_HACK__

namespace std {

template <>
class hash<std::pair<sd::LongType, samediff::Engine>> {
 public:
  size_t operator()(const std::pair<sd::LongType, samediff::Engine>& k) const;
};

template <>
class hash<std::pair<std::string, samediff::Engine>> {
 public:
  size_t operator()(const std::pair<std::string, samediff::Engine>& k) const;
};
};  // namespace std

#endif

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
/**
 *   This class provides runtime ops lookup, based on opName or opHash.
 *   To build lookup directory we use *_OP_IMPL macro, which puts static structs at compile time in .cpp files,
 *   so once binary is executed, static objects are initialized automatically, and we get list of all ops
 *   available at runtime via this singleton.
 *
 */
class SD_LIB_EXPORT OpRegistrator {
 private:
  static OpRegistrator* _INSTANCE;
  OpRegistrator() {
    sd_debug("OpRegistrator started\n", "");
  };

  SD_MAP_IMPL<LongType, std::string> _msvc;

  // pointers to our operations
  SD_MAP_IMPL<LongType, DeclarableOp*> _declarablesLD;
  SD_MAP_IMPL<std::string, DeclarableOp*> _declarablesD;
  std::vector<DeclarableOp*> _uniqueD;

  // pointers to platform-specific helpers
  SD_MAP_IMPL<std::pair<LongType, samediff::Engine>, platforms::PlatformHelper*> _helpersLH;
  SD_MAP_IMPL<std::pair<std::string, samediff::Engine>, platforms::PlatformHelper*> _helpersH;
  std::vector<platforms::PlatformHelper*> _uniqueH;
  std::unordered_map<platforms::PlatformHelperLegacyEntry, platforms::PlatformHelperLegacy*,
                     platforms::PlatformHelperLegacyEntryHasher> _legacyHelpers;
  // Presence sets filled at registration so dispatch answers "any helper for
  // this op?" with ONE lookup instead of probing every engine.
  std::unordered_set<LongType> _helperHashes;
  std::unordered_set<uint64_t> _legacyHelperOps;  // (family << 32) | opNum, see OpRegistrator.cpp


  std::mutex _locker;
  std::string _opsList;
  std::vector<OpExecTrace *> opexecTrace;

  bool isInit = false;
  bool isTrace = false;

  // Shared by every legacy family: the engine walk (fixed helperEngines order,
  // forced/disabled engines, runtime vendor flags, version/capability gates) and
  // the invoke-or-throw loop. Defined in OpRegistrator.cpp.
  int collectLegacyHelpers(platforms::LegacyOpFamily family, int opNum,
                           platforms::PlatformHelperLegacy** candidates, bool* useONEDNN, bool* useMPS,
                           bool* useAccelerate);
  bool invokeLegacyHelpers(platforms::PlatformHelperLegacy** candidates, int count, graph::Context& block);
 public:
  ~OpRegistrator();

  void purgeOpExecs();
  void registerOpExec(OpExecTrace *opExecTrace);
  std::vector<OpExecTrace *> * execTrace();

  static OpRegistrator& getInstance();

  void updateMSVC(LongType newHash, std::string& oldName);

  template <typename T>
  std::string local_to_string(T value);
  const char* getAllCustomOperations();

  /**
   * This method registers operation in our registry, so we can use them later
   *
   * @param op
   */
  bool registerOperation(const char* name, DeclarableOp* op);
  bool registerOperation(DeclarableOp* op);
  bool traceOps();
  void toggleTraceOps(bool traceOps);
  void registerHelper(platforms::PlatformHelper* op);
#ifndef __JAVACPP_HACK__
  // Legacy-family helper registry: native dispatch only, not part of the Java binding.
  void registerHelperLegacy(platforms::PlatformHelperLegacy* helper);
  platforms::PlatformHelperLegacy* getPlatformHelperLegacy(platforms::LegacyOpFamily family, int opNum,
                                                          samediff::Engine engine);

  // Shared by the raw JNI/NDArray and Context legacy execution paths. False
  // means an optional helper declined BEFORE invocation; failures after entry throw.
  // `hostTArgs`: the op's own arguments as host values, from a caller that still
  // holds them (a legacy declarable op's Context); then extraParams is not read.
  // Without them, a call's raw extraParams buffer is read only where it is host
  // memory.
  bool tryInvokeHelperLegacy(platforms::LegacyOpFamily family, int opNum, LaunchContext* launchContext,
                             const void* hX, const LongType* xShape, const void* dX,
                             void* hZ, const LongType* zShape, void* dZ, void* extraParams,
                             const std::vector<double>* hostTArgs = nullptr);

  // Full reduce3 (x, y -> scalar z) entry for LegacyOpFamily::REDUCE3, called from the
  // CPU execReduce3Scalar only. Same false/throw contract as tryInvokeHelperLegacy.
  bool tryInvokeHelperLegacyReduce3(int opNum, LaunchContext* launchContext,
                                    const void* hX, const LongType* xShape,
                                    const void* hY, const LongType* yShape,
                                    void* hZ, const LongType* zShape, void* extraParams);
#endif


  bool hasHelper(LongType hash, samediff::Engine engine);

  /**
   * Check if any helper exists for this operation (any engine)
   */
  bool hasAnyHelper(LongType hash);

  DeclarableOp* getOperation(const char* name);
  DeclarableOp* getOperation(LongType hash);
  DeclarableOp* getOperation(std::string& name);

  platforms::PlatformHelper* getPlatformHelper(LongType hash, samediff::Engine engine);

  /**
   * Single (hash, engine) lookup; nullptr when no helper is registered there.
   * Dispatch uses this instead of hasHelper + getPlatformHelper (two lookups).
   */
  platforms::PlatformHelper* findPlatformHelper(LongType hash, samediff::Engine engine);

  /**
   * Get all registered helpers for an operation across all engines.
   * Used by MultiPlatformDispatcher for kernel selection.
   */
  std::vector<platforms::PlatformHelper*> getAllHelpersForOp(LongType hash);

  /**
   * Every registered named helper, in registration order (diagnostics/tests:
   * reachability of each helper's (hash, engine) from the dispatch order).
   */
  std::vector<platforms::PlatformHelper*> getAllHelpers();

  /**
   * Get all available engines that have helpers for an operation
   */
  std::vector<samediff::Engine> getAvailableEnginesForOp(LongType hash);

  std::vector<LongType> getAllHashes();

  /**
   * Get all registered operation names
   */
  std::vector<std::string> getAllRegisteredOpNames();

  int numberOfOperations();
};

/*
 *  These structs are used to "register" our ops in OpRegistrator.
 */
template <typename OpName>
struct __registrator {
  __registrator();
};

template <typename OpName>
struct __registratorSynonym {
  __registratorSynonym(const char* name, const char* oname);
};

SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPREGISTRATOR_H
