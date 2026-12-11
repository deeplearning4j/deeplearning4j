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

#ifndef LIBND4J_KERNELSPEC_DERIVEDDELEGATIONHELPER_H
#define LIBND4J_KERNELSPEC_DERIVEDDELEGATIONHELPER_H

#include <array/NDArray.h>
#include <execution/Engine.h>
#include <graph/Context.h>
#include <graph/kernelspec/DelegationCallState.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/TranscendentalUlpBounds.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/RowDispatch.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/common.h>

#include <set>
#include <string>
#include <utility>
#include <vector>

// ADR-0155 Section 9 step 1: the one eager PlatformHelper every derived
// delegation vendor shares -- MlirEagerHelper (platform/mlir/mlirUtils.cpp:
// 158-192) generalized onto the SAME central pieces a compiled DELEGATION
// lane already resolves through (KernelTemplates.h's ProgramApiMapping /
// ResolvedProgramCall, RowDispatch.h's resolveProgramMapping), instead of a
// second backend-local admission path or op list.
//
// An eager call becomes an EagerInvocation exactly as every other eager
// helper binds it (EagerDispatch.h); dispatchEager describes its central
// region (RowDispatch.h); resolveProgramMapping matches that region against
// the vendor's own declarative ProgramApiMapping table -- the SAME resolver
// a vendor's compiled graph lane would use for the identical semantic region.
// A vendor supplies only its own DeviceProfile (the API surface it enumerates
// for eager delegation, never a registered lane device), its
// ProgramApiMapping table and a DelegationMappedExecutor that runs one
// resolved call. No vendor writes its own identity, dispatch or pattern-match
// code.
namespace sd {
namespace kernelspec {

// The vendor-side half of a derived delegation helper: everything specific
// to one vendor ABI once the central pieces (identity, contract, pattern)
// have already resolved `call`. ADR-0155 Section 3's admission stack: steps
// 1-3 (identity, contract, pattern) are DerivedDelegationHelper's own
// dispatchEager + resolveProgramMapping; `capabilityRejection` is step 5
// (what the vendor primitive can express for THIS call's actual operands
// beyond the declarative pattern match -- never a second pattern match);
// `executeMappedCall` is steps 6+7 (build-or-reuse, then run). Step 4
// (operand admission) and step 6 (work floor) are folded into
// capabilityRejection for this pilot; a family with its own
// vendorOperandRejection rule or amortization floor runs it there too.
class DelegationMappedExecutor {
 public:
  virtual ~DelegationMappedExecutor() = default;

  // "" when this vendor's primitive can express `call` for these actual
  // operands; otherwise why not. Pure: no allocation, no vendor call that
  // executes anything.
  // `state` is the call's DelegationCallState: what the vendor primitive decodes here is kept for
  // executeMappedCall on the same call and state, so its region is decoded once per call. The
  // caller pairs one state with one resolved call and resets it when the call changes.
  virtual std::string capabilityRejection(const ResolvedProgramCall& call,
                                          const std::vector<NDArray*>& apiInputs,
                                          const std::vector<NDArray*>& apiOutputs,
                                          DelegationCallState& state) const = 0;
  // A check with no later execution to hand a state to (a registration probe).
  std::string capabilityRejection(const ResolvedProgramCall& call, const std::vector<NDArray*>& apiInputs,
                                  const std::vector<NDArray*>& apiOutputs) const {
    DelegationCallState state;
    return capabilityRejection(call, apiInputs, apiOutputs, state);
  }

  // Runs the vendor primitive for `call`. `apiInputs` / `apiOutputs` are in
  // the mapping's own API order (call.inputs / call.outputs already resolved
  // that indirection against the underlying EagerInvocation). A built
  // artifact an executor wants to reuse across calls (Section 5's bounded
  // per-thread cache) is keyed by `call.fingerprint` and never holds a buffer
  // address: `apiInputs` / `apiOutputs` are rebound from the live NDArrays on
  // every call.
  // `state` is the one capabilityRejection received for this same call.
  virtual Status executeMappedCall(const ResolvedProgramCall& call, const std::vector<NDArray*>& apiInputs,
                                   const std::vector<NDArray*>& apiOutputs, DelegationCallState& state) = 0;
  Status executeMappedCall(const ResolvedProgramCall& call, const std::vector<NDArray*>& apiInputs,
                           const std::vector<NDArray*>& apiOutputs) {
    DelegationCallState state;
    return executeMappedCall(call, apiInputs, apiOutputs, state);
  }
};

// Every array one admitted call's resolution creates, and what ADR-0159 §3w's central staging does with
// them (DerivedDelegationHelper.cpp's resolveDelegationCall / executeWithCompletions). `arrays` is reserved
// once before its first element is added, so every pointer into it (apiInputs / apiOutputs and the pairs
// below) stays valid; the caller keeps the scratch alive at least as long as apiInputs / apiOutputs.
struct DelegationCallScratch {
  // Materialized one-element operands (a bound tArg literal) and the §3w staged arrays.
  std::vector<NDArray> arrays;
  // {block array, staged array the vendor reads}: filled with native's own conversion of the block array
  // immediately before the vendor runs.
  std::vector<std::pair<NDArray*, NDArray*>> stagedInputs;
  // {staged array the vendor writes, block output}: committed (narrowed once, plus the storage-precision
  // epilogue) into the block output after the vendor ran.
  std::vector<std::pair<NDArray*, NDArray*>> stagedOutputs;
  // The block arrays the storage-precision epilogue reads (ResolvedProgramCall::widening.epilogueInputs).
  std::vector<NDArray*> epilogueInputs;
  // A widened call's block operands/results in API order: what completions read and fill.
  std::vector<NDArray*> realInputs;
  std::vector<NDArray*> realOutputs;

  // Empties the scratch. On a device backend the vendor and the commit ops read `arrays` asynchronously, so
  // each array owning its storage is first retired on its own stream (MmulHelper::deleteTemporary's rule).
  void clear();
};

// One ENGINE_<vendor> helper per canonical KernelSpec row whose central
// region the vendor's table matches -- MlirEagerHelper's identity shape,
// generalized onto the ProgramApiMapping / ResolvedProgramCall vocabulary
// instead of a lane compile. Each call is still admitted on its own operands
// in isUsable.
class DerivedDelegationHelper final : public ops::platforms::PlatformHelper {
 public:
  DerivedDelegationHelper(const KernelSpec& row, samediff::Engine engine, DeviceProfile device,
                          const std::vector<ProgramApiMapping>& mappings, DelegationMappedExecutor& executor);

  bool isUsable(graph::Context& block) override;
  Status invokeHelper(graph::Context& block) override;

 private:
  EagerIdentity _identity;
  DeviceProfile _device;
  const std::vector<ProgramApiMapping>& _mappings;
  DelegationMappedExecutor& _executor;

  // Resolves this call's outputs, identity, central dispatch and
  // ProgramApiMapping match, then the executor's own capability check.
  // "" and a filled `call` / `apiInputs` / `apiOutputs` on success; otherwise
  // the first decline reason, from whichever admission step produced it.
  // `scratch` is the caller's: any one-element array a bound (tArg-literal)
  // operand needed (resolveDelegationCall's central materialization) and every
  // ADR-0159 §3w staged array live there, and the caller must keep it alive at
  // least as long as `apiInputs` / `apiOutputs` are used. `state` is reset for
  // the new call and carries what the capability check decoded to the call's
  // execution.
  std::string resolve(graph::Context& block, ResolvedProgramCall& call, std::vector<NDArray*>& apiInputs,
                      std::vector<NDArray*>& apiOutputs, DelegationCallScratch& scratch, DelegationCallState& state);
};

// Registers one DerivedDelegationHelper for every CANONICAL KernelSpec row
// whose own sample (describeRowSample at one of its declared dtypes)
// dispatches to a central region `mappings` resolves -- the Section-9
// provider walker (registerDerivedMlirHelpers generalized: the DELEGATE
// mapping match is the census admission a lane's admit is for
// eagerRowsAdmittedOnLane). Adding a ProgramApiMapping entry is the only
// thing that grows coverage. A row that already has a hand-written helper on
// `engine` makes OpRegistrator::registerHelper throw: the hand-written
// helper must be removed when its row is derived. Call from a
// registerDeferredHelperProvider provider (PlatformHelperProviders.h).
void registerDerivedDelegationHelpers(samediff::Engine engine, const DeviceProfile& device,
                                      const std::vector<ProgramApiMapping>& mappings,
                                      DelegationMappedExecutor& executor);

// The eager-delegation census, the op-delegation counterpart of the lane
// coverage census: one entry per canonical row whose sample resolves a
// vendor's ProgramApiMapping table, recorded by
// registerDerivedDelegationHelpers. DERIVED rows receive their translated
// inputs from the central region through a DerivedDelegationHelper;
// HAND_WRITTEN rows are mapped but still served by a hand-written helper on
// the same engine -- the conversion backlog ADR-0155 Section 9 removes.
enum class DelegationCensusState : uint8_t { DERIVED, HAND_WRITTEN };

struct DelegationCensusEntry {
  std::string device;  // the vendor's eager API surface (DeviceProfile::engine)
  int engine = 0;      // samediff::Engine the helper registers on
  std::string row;
  DelegationCensusState state = DelegationCensusState::DERIVED;
  // The vendor function the row's registration sample resolved to (ProgramApiMapping::api / ::entry, the one
  // structural resolution that justified the registration): the one vendor call that serves the row.
  std::string api;
  std::string entry;
};

const char* delegationCensusStateName(DelegationCensusState state);

// Every entry, after all deferred helper providers have run.
std::vector<DelegationCensusEntry> derivedDelegationCensus();

// One admitted dtype of one censused row (derivedDelegationCensus's counterpart, split one row into
// one entry per dtype its own KernelSpec::dtypes bitmask declares AND that this vendor's
// ProgramApiMapping table actually resolves for -- not every declared dtype resolves; e.g. a row
// declaring F32|F16|BF16 may only resolve F32 through a given vendor's mapping). Asked of the helper
// registered to serve the row, whichever kind it is (single call, legacy,
// hand-written), at the moment the census is read: admission reads the approximate-transcendental
// permission, which a process grants and withdraws at run time, so an answer taken when the provider
// registered would state the permission of that moment for the rest of the process.
struct DelegationCensusDtypeEntry {
  std::string device;  // the vendor's eager API surface (DeviceProfile::engine)
  int engine = 0;       // samediff::Engine the helper registers on
  std::string row;
  std::string dtype;    // one kernelDTypeBitNames() spelling, e.g. "F32"
  std::string form;     // winning ProbeExtents::name when non-default (empty for the row's default sample)
};

// Every (device, engine, row, dtype) admission, after all deferred helper providers have run. One
// entry per admitted dtype of every row derivedDelegationCensus() also reports; a row with no
// admitted dtype (declared but never resolving any) contributes none here while still appearing
// once in derivedDelegationCensus(). `rows` (optional) restricts the census to the named rows, so
// asking a few rows costs those rows' probes only.
std::vector<DelegationCensusDtypeEntry> derivedDelegationCensusDtypes(const std::set<std::string>* rows = nullptr);

// The typed cause of one declined (device, engine, row, dtype) probe -- derivedDelegationCensusDtypes()'s
// complement: for every dtype a row DECLARES (effectiveKernelSpecDtypes) that the census sweep did NOT
// admit, the real rejection text the real isUsableWithVersionCheck path produced for that dtype's own
// sample (or the sample-build failure that kept the probe from reaching the gate). delegationLastDeclines()
// cannot carry this: it is keyed (engine, op) with no dtype and is silent under
// kernelSpecCensusProbeActive() by design. A hand-written PLATFORM_CHECK that declines without ever
// recording a reason contributes NO entry here -- the absence is the signal that the decline is unexplained.
struct DelegationCensusDtypeDeclineEntry {
  std::string device;  // the vendor's eager API surface (DeviceProfile::engine)
  int engine = 0;       // samediff::Engine the helper registers on
  std::string row;
  std::string dtype;    // one kernelDTypeBitNames() spelling, e.g. "F16"
  std::string reason;   // single-line rejection text
};

// Every (device, engine, row, dtype) decline cause, after all deferred helper providers have run,
// under the same liveness/permission semantics and the same optional row selection as
// derivedDelegationCensusDtypes().
std::vector<DelegationCensusDtypeDeclineEntry> derivedDelegationCensusDtypeDeclines(
    const std::set<std::string>* rows = nullptr);

// One DELEGATE-route ProgramApiMapping's own declared numerics facts (KernelTemplates.h:
// fmaPolicy / preservesSubnormals / approximateTranscendental), the eager-delegation counterpart
// of a compiled lane's LaneTableTraits::fmaPolicy / DeviceProfile FloatEnvironment
// ::arithmeticPreservesSubnormals / per-leaf declared-approximate ExprOp -- consumed by
// KernelCatalogComparison's `lane == null` branch (DelegationCatalogParityTest) the same way the
// compiled-lane facts feed ENGINE_FMA_POLICY/CONTRACT_ROW_ULP. Keyed by `device`
// (DeviceProfile::engine, e.g. "oneDNN"), never `ProgramApiMapping::api` (e.g.
// "onednn.elementwise"): `api` is a per-region-family namespace -- several different ones share
// one vendor -- while `device` is the one vendor-identity string DelegationCatalogParityTest's
// own `cases()` already carries end to end (its `VendorEngine.device`, the exact value its test
// method receives as `device`), so no new vendor-identity plumbing is needed on the Java side.
struct DelegationNumericsFactEntry {
  std::string device;  // DeviceProfile::engine
  std::string row;     // KernelSpec::name the resolved mapping serves
  NativeFmaPolicy fmaPolicy = NativeFmaPolicy::SEPARATE;
  bool preservesSubnormals = true;
  bool approximateTranscendental = false;
  // ProgramApiMapping::transcendentalEvaluator: whose declared leaf bounds state this row's ULP bound.
  TranscendentalEvaluator transcendentalEvaluator = TranscendentalEvaluator::EXACT;
  // The separately rounded accumulator-type operations the vendor's primitive performs after its fold, per side,
  // when it exceeds the fold family's own count (FoldUlpBounds.h foldEpilogueRoundings): the mapping's
  // "fold_epilogue_roundings" literal, 0 when it declares none (the family's count stands). oneDNN's softmax
  // rounds 1/S and then the product (jit_uni_softmax.cpp) where native divides once: 2 against SOFTMAX's 1.
  int foldEpilogueRoundings = 0;
  // ProgramApiMapping::vendorEdges: what the vendor computes differently from native (COVERAGE_DELEGATION_EDGE).
  std::vector<VendorEdgeFact> vendorEdges;
};

// Every DELEGATE-route mapping of every currently live registration
// (derivedRegistrations()), read fresh on each call -- never a process-lifetime snapshot -- so a
// caller regenerating the catalog report always reflects the registered mapping's CURRENT facts,
// the same liveness derivedDelegationCensusDtypes() itself now requires (ADR-0155 Section 9 item
// 1: a one-time snapshot of a permission-gated fact goes stale across a test fixture's own
// toggle). fmaPolicy/preservesSubnormals/approximateTranscendental are fixed literals on the
// mapping, never permission-gated, so no staleness class applies to them specifically; this stays
// live anyway so one call always answers for the registration set as it exists right now.
std::vector<DelegationNumericsFactEntry> derivedDelegationNumericsFacts();

// A delegation registration that can never take a call, or a broken shared admission gate (ADR-0159 item E). Each
// becomes one KernelSpec catalog ISSUE (crossCheckKernelSpecCatalog), so kernelspec_gate fails instead of every call
// silently running native:
//   DELEGATION_API_NOT_ENUMERATED -- a vendor row names an api/revision its own registered DeviceProfile does not
//     enumerate; resolveProgramRegionMapping's hasApi check rejects every call to it (oneDNN's dense_recurrence rows
//     and cuDNN's lrn rows were both dead this way).
//   DELEGATION_VALUE_GATE_SELF_CHECK -- valueBakedReplayRejection disagrees with its contract on a synthetic call.
//   DELEGATION_ROW_SHADOWED_BY_HAND_HELPER -- a derived row's (op, engine) is already occupied by a hand-written
//     PLATFORM_IMPL, so the row never registers (OpRegistrator admits one helper per (op, engine)).
//   DELEGATION_ROW_SAMPLE_UNRESOLVED -- the vendor serves the row's program kind, but the row's own registration
//     sample never reaches a program, so the row never registers.
//   DELEGATION_ROW_SAMPLE_DECLINED -- the row registered, but its own registration sample (or the optional-operand
//     variant the sample omits, e.g. a convolution's bias) then declines end-to-end through the same stack a real
//     call takes, so it claims a shape class it never takes.
//   DELEGATION_CALL_ATTRIBUTE_UNPROVIDED -- a vendor primitive reads an attribute its mapping neither projects nor
//     constrains, so every resolved call throws.
// The row-level kinds share one reviewed allow-list (DerivedDelegationHelper.cpp registrationGateAllowList); an
// entry there is a justified exception, anything else is an ISSUE.
struct DelegationRegistrationDefect {
  std::string subject;
  std::string kind;
  std::string detail;
};

// Every defect, after all deferred helper providers have run.
std::vector<DelegationRegistrationDefect> delegationRegistrationDefects();

// A row whose own registration sample never reaches a program -- its family's describer declines the
// sample -- in a family no vendor's samples show as served. DELEGATION_ROW_SAMPLE_UNRESOLVED above is
// raised only for a family some row's sample proves the vendor serves, and that proof comes from
// samples too: when EVERY row of a family has an unresolved sample there is no proof, no row of the
// family registers, and nothing reported it. These entries are that case, one per row. They are
// reported (COVERAGE_DELEGATION_SAMPLE_UNRESOLVED_UNSERVED, KernelLaneCoverage.cpp), not counted as
// defects: a family no vendor maps at all lands here as well.
struct DelegationUnservedSampleEntry {
  std::string row;
  std::string kind;     // rowProgramKindName of the family whose describer declined the sample
  std::string devices;  // comma-joined DeviceProfile::engine of every vendor whose walk saw it
  std::string reason;   // the describer's decline, on one line
};

// Every such row, after all deferred helper providers have run, in first-seen order.
std::vector<DelegationUnservedSampleEntry> delegationUnservedUnresolvedSamples();

// The latest admission decline of each derived delegation helper, so a decline's reason is queryable
// without a debug build or verbose logging: DerivedDelegationHelper / DerivedDelegationLegacyHelper
// isUsable() record the rejection resolve() returned, and the catalog report states every entry as a
// COVERAGE_DELEGATION_DECLINE line (KernelLaneCoverage.cpp). Bounded: one entry per (engine, op),
// overwritten in place, so a long run never grows it past the registered helper count.
struct DelegationDeclineEntry {
  std::string device;  // the vendor's eager API surface (DeviceProfile::engine)
  int engine = 0;      // samediff::Engine the helper registers on
  std::string op;      // the helper's op identity (EagerIdentity::opName)
  std::string reason;  // the most recent rejection text
  uint64_t count = 0;  // declines recorded for this (engine, op) since process start
};

// Every (engine, op) that has declined at least once, ordered by engine then op.
std::vector<DelegationDeclineEntry> delegationLastDeclines();

// Records `reason` as the latest admission decline of the helper serving `op` on `engine`. Every
// derived helper calls it from isUsable when it declines -- the single-call and legacy helpers
// (DerivedDelegationHelper.cpp) -- so no derived
// row declines without a stated reason. Inside the census's own probe the reason goes to the census
// and nothing is published.
void recordDelegationDecline(const DeviceProfile& device, samediff::Engine engine, const std::string& op,
                             const std::string& reason);

// ADR-0159 §3w: runtime evidence of the exact-widening adapter. One entry per (op, served boundary) an eager call
// actually ran through, counted, with the vendor API it ran on (ResolvedProgramCall::api). The census, the row
// sweep and the catalog report state each as a COVERAGE_DELEGATION_WIDENED line (KernelLaneCoverage.cpp), so a
// widened cell is visible as such and never reported as the narrow tuple. Bounded by the distinct boundaries an
// op can be served through; never erased.
struct DelegationWideningEntry {
  std::string api;     // the vendor API the call ran on
  std::string op;      // the helper's op identity (EagerIdentity::opName)
  std::string served;  // ResolvedProgramCall::WideningAdapter::servedBoundary
  uint64_t count = 0;  // calls committed through it
};

// Every (op, served boundary) committed at least once, ordered by op then boundary.
std::vector<DelegationWideningEntry> delegationWidenedCalls();

// Records one committed call of `op` on `api` through the boundary `served`. The central execution
// (executeWithCompletions) calls it after the widening commit succeeded. Silent inside the census's own probe.
void recordDelegationWidening(const std::string& api, const std::string& op, const std::string& served);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DERIVEDDELEGATIONHELPER_H
