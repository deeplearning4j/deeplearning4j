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

#ifndef SD_PLATFORM_HELPER_PROVIDERS_H
#define SD_PLATFORM_HELPER_PROVIDERS_H

#include <system/BackendNamespace.h>
#include <system/common.h>

// Deferred platform-helper providers.
//
// PLATFORM_IMPL registers one hand-written helper from a static initializer.
// A helper engine whose op coverage is DERIVED from the central KernelSpec
// table (the CPU-MLIR eager helpers: one helper per row the lane admits)
// cannot enumerate that table during static initialization: every canonical
// row is validated against its registered DeclarableOp, and the ops register
// from static initializers of other translation units in unspecified order.
//
// Such an engine registers a provider from the same static-init point its
// PLATFORM_IMPL helpers used to register from. OpRegistrator runs every
// pending provider exactly once, before the first helper lookup that follows
// the registration (every helper query: hasAnyHelper, findPlatformHelper,
// getPlatformHelper, getAllHelpers*, legacy collection), so dispatch never
// observes a partially populated registry. A provider registers its helpers
// through the ordinary OpRegistrator::registerHelper / registerHelperLegacy,
// i.e. it stays inside the existing registry.
//
// A provider that throws is a defect, never a decline: the failure is sticky
// and every later helper lookup rethrows it.

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

using DeferredHelperProvider = void (*)();

// The order providers run in, lowest first; registration order within a phase.
// MAPPED_DELEGATION providers register a vendor's ProgramApiMapping table
// (DerivedDelegationHelper); LANE_COVERAGE providers register one helper per
// row a compiled lane admits (ACL, CPU-MLIR) and skip every row already
// claimed. Running the tables first makes a mapped vendor entry win over lane
// coverage for the same (row, engine) regardless of static-init order.
enum class DeferredHelperPhase : uint8_t { MAPPED_DELEGATION = 0, LANE_COVERAGE = 1 };

// Adds `provider` (named for diagnostics) to the pending providers. Returns
// true so a translation unit can register from a namespace-scope
// `static const bool` initializer.
SD_LIB_EXPORT bool registerDeferredHelperProvider(const char* name, DeferredHelperProvider provider,
                                                  DeferredHelperPhase phase = DeferredHelperPhase::MAPPED_DELEGATION);

// Runs every pending provider once (OpRegistrator calls this before each
// helper lookup; it is one atomic load once nothing is pending). Re-entrant
// on the provider's own thread: a lookup issued while a provider runs sees
// the helpers registered so far.
SD_LIB_EXPORT void runDeferredHelperProviders();

// Deferred per-op resolution. A provider whose coverage is derived row by row
// from the KernelSpec catalog (registerDerivedDelegationHelpers) indexes its
// rows and registers a resolver instead of probing every row on the first
// lookup: OpRegistrator asks the resolvers for exactly the op a lookup names
// before it reads the registry, so a process probes only the ops it looks up.
// A query over every helper (getAllHelpers) and the delegation census resolve
// everything. A resolver registers through the ordinary registerHelper /
// registerHelperLegacy and keeps its own record of what it resolved; a
// lookup made while a resolution runs on the same thread resolves its own op
// first. Every helper lookup calls the resolvers, so one returns at once when
// it has nothing to resolve, and one that probes leaves the caller's error
// state as it found it (ErrorContextProbeGuard). A resolver that throws is a
// defect, sticky like a provider's.
constexpr int kAnyHelperEngine = -1;

struct DeferredHelperResolver {
  // Registers the helpers of op `hash` on `engine` (every engine for kAnyHelperEngine).
  void (*resolveOp)(LongType hash, int engine);
  // The same for the legacy (LegacyOpFamily, opNum) helpers.
  void (*resolveLegacy)(int family, int opNum, int engine);
  // Registers every helper still unresolved.
  void (*resolveAll)();
};

// Adds `resolver`; `name` must outlive the process (a literal). Returns true so a
// translation unit can register from a static initializer.
SD_LIB_EXPORT bool registerDeferredHelperResolver(const char* name, DeferredHelperResolver resolver);
SD_LIB_EXPORT void resolveDeferredHelpers(LongType hash, int engine);
SD_LIB_EXPORT void resolveDeferredLegacyHelpers(int family, int opNum, int engine);
SD_LIB_EXPORT void resolveAllDeferredHelpers();

SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // SD_PLATFORM_HELPER_PROVIDERS_H
