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

// Meta-emitter side loader (ADR-0141 extension): loads external JSON kernel/op
// descriptors, translates them into standard KernelSpec / ExprGraph / RowGraph /
// NormProgram / LossElementProgram structures, and overlays them onto
// KernelSpecRegistry (plus OpRegistrator for brand-new custom ops) while keeping
// the in-tree C++ catalog as the immutable default.

#ifndef LIBND4J_GRAPH_KERNELSPEC_KERNELSPECSIDELOADER_H
#define LIBND4J_GRAPH_KERNELSPEC_KERNELSPECSIDELOADER_H

#include <graph/kernelspec/KernelSpec.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {
class Context;
}

namespace kernelspec {

struct NormProgram;
struct LossElementProgram;
struct RowGraph;

struct SideLoadResult {
  bool ok = false;
  std::string error;
  std::string bundleId;
  size_t loadedOps = 0;
  size_t newOps = 0;
  size_t overriddenOps = 0;
};

// Loads a JSON kernel-spec bundle string. Atomic: validates every op in the bundle
// before mutating OpRegistrator or KernelSpecRegistry.
SD_LIB_EXPORT SideLoadResult loadSideLoadedKernelSpecsFromJson(const std::string& json,
                                                               const std::string& sourceHint = "");

// Reads a JSON file from disk and delegates to loadSideLoadedKernelSpecsFromJson.
SD_LIB_EXPORT SideLoadResult loadSideLoadedKernelSpecsFromFile(const std::string& path);

// Loads a colon-separated (Unix) / semicolon-separated (Windows) list of JSON
// files or directories (every *.json inside a directory in lexical order).
// Stops on the first error and returns it.
SD_LIB_EXPORT SideLoadResult loadSideLoadedKernelSpecsFromPathList(const std::string& pathList);

// Auto-load hook invoked once at the end of registerBuiltinKernelSpecs() when
// SD_CUSTOM_KERNELS_PATH is set. No-op when unset/empty.
SD_LIB_EXPORT void autoLoadSideLoadedKernelSpecsFromEnv();

// Removes a previously loaded bundle by bundleId, restoring any overridden in-tree
// specs to their built-in definitions. Returns false with *error when bundleId is
// unknown.
SD_LIB_EXPORT bool unloadSideLoadedKernelSpecBundle(const std::string& bundleId, std::string* error = nullptr);

// Unloads all side-loaded bundles and restores all in-tree KernelSpec defaults.
SD_LIB_EXPORT void resetSideLoadedKernelSpecs();

// Diagnostic summary of currently loaded side-loaded bundles, op counts, overrides,
// and active content digest.
SD_LIB_EXPORT std::string describeSideLoadedKernelSpecs();

// Fast O(1) atomic check: true iff at least one in-tree op currently has an active
// side-loaded override.
SD_LIB_EXPORT bool hasAnySideLoadedOverride() noexcept;

// True iff the canonical op identified by `descriptorHash` currently has an active
// side-loaded override (not a brand-new side-loaded op, which already executes via
// SideLoadedDeclarableOp).
SD_LIB_EXPORT bool hasSideLoadedOverride(LongType descriptorHash);

// True iff the legacy tuple (legacyFamily, legacyOpNum) currently has an active
// side-loaded override.
SD_LIB_EXPORT bool hasSideLoadedLegacyOverride(int legacyFamily, int legacyOpNum);

// Monotonic counter incremented on every side-load, unload, or reset. Folded into
// emissionOracleStamp() so in-memory compiled artifacts revalidate immediately.
SD_LIB_EXPORT uint64_t sideLoadedGeneration() noexcept;

// Deterministic hex digest of all currently active side-loaded bundles (empty when
// no bundles are active, keeping catalogOracleDigest() bit-identical to in-tree).
SD_LIB_EXPORT std::string sideLoadedCatalogDigest();

// Executes a side-loaded new op or overridden in-tree op eagerly on `block`
// through EagerDispatch / ReferenceLaneHarness.
SD_LIB_EXPORT sd::Status executeSideLoadedOpEager(LongType descriptorHash, graph::Context& block);

// Sentinel function pointers installed in NormAuthoredSpec::build and
// LossReductionAuthoredSpec::build for side-loaded authored norm/loss programs.
// Checked by NormContract.cpp, LossReductionContract.cpp, and KernelSpec.cpp so
// KernelSpec.h remains ABI-unchanged.
SD_LIB_EXPORT NormProgram sideLoadedNormProgramSentinel(int numParams);
SD_LIB_EXPORT LossElementProgram sideLoadedLossElementProgramSentinel();

SD_LIB_EXPORT NormProgram resolveSideLoadedNormProgram(const KernelSpec& row, int numParams);
SD_LIB_EXPORT LossElementProgram resolveSideLoadedLossElementProgram(const KernelSpec& row);

namespace sideload_detail {

struct PreparedSideLoadedSpec {
  KernelSpec spec;
  bool isOverride = false;
  bool isLegacyOverride = false;
  int legacyFamily = graph::LEGACY_NOT_SET;
  int legacyOpNum = -1;
};

// Internal registry overlay hooks implemented in KernelSpec.cpp (keeps KernelSpec.h untouched).
const KernelSpec* findBuiltinSpecByName(const std::string& nameOrAlias);
const KernelSpec* findBuiltinSpecByHash(LongType descriptorHash);
const KernelSpec* findBuiltinSpecByLegacy(int legacyFamily, int legacyOpNum);

// Validates and prepares a single KernelSpec against the live OpRegistrator + KernelSpec::validate()
// without mutating KernelSpecRegistry.
bool validateAndPrepareSideLoadedSpec(const KernelSpec& spec, bool isOverride, KernelSpec* outResolved,
                                      std::string* error);

// Atomically installs a validated bundle into KernelSpecRegistry's overlay maps.
bool installSideLoadedBundleInRegistry(const std::string& bundleId,
                                       const std::vector<PreparedSideLoadedSpec>& entries,
                                       std::string* error);

// Removes a bundle from KernelSpecRegistry's overlay maps (preserving arena pointer stability).
bool removeSideLoadedBundleFromRegistry(const std::string& bundleId, std::string* error);

// Clears all overlay entries from KernelSpecRegistry (restoring in-tree defaults).
void resetSideLoadedBundlesInRegistry();

}  // namespace sideload_detail

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNELSPEC_KERNELSPECSIDELOADER_H
