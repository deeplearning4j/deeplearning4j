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

// ADR-0141 ("One Meta Emitter"): closing the direction predicates
// cannot close on their own.
//
// ADR-0141 (see its own W2 family inventory) found every
// admitXxx/emitXxx pair in scope already composed -- emission calls its own
// admission and throws on a non-empty answer, and every family's ExprGraph-
// level legality question answers through the one shared admitGraph /
// requireTokens. That closes "admission predicts yes, and a SEPARATE
// hand-written emission check disagrees" (the ordered-pick / chunks-guard /
// self-certifying-guard class of bug).
//
// It does NOT close the other direction: admission's predicates are static
// per-dtype/per-token facts (ExprLaneTable::legality, TensorLaneTable
// coverage, requireTokens), and a lane whose real token REALIZATION is a
// typed IR builder (MLIR, SPIR-V, a dnnl/ov graph partition) can still fail
// -- a verifier rejection, an internal "cannot order this fold" exception --
// for a reason that lives entirely inside the lane's own codegen, with no
// corresponding static table fact admission could have consulted in
// advance. Three confirmed instances: CPU-MLIR's MLIR verifier rejecting a
// leftPrologue mulf (kexprBroadcast, fixed at the emitter); kexprNarrow
// meeting a vector K-tile (fixed at the emitter); MLX admitting an
// association-sensitive SUM it could not order. Predicates cannot see any of
// these -- not because a predicate was missing, but because the fact only
// exists once the lane's real codegen runs. (An abort/assert inside that
// codegen, e.g. the getIntOrFloatBitWidth crash itself, is a different
// failure mode a try/catch cannot observe; that class is Agent W3's per-lane
// primitive conformance harness's job, not this probe's.)
//
// The fix here is not a parallel admission-only lane type: that approach is
// mechanically blocked by ExprLaneTable<Lane>'s raw function-pointer
// Statement typing (concretely bound to the real Lane type, not a template),
// and by admitDispatch's own documented contract that admission never
// builds IR, never compiles, never touches a device (RowDispatch.h:
// 833-842). It is the opposite move: let a lane run its REAL emission for a
// row into a disposable, throwaway context it never executes or lets reach
// a device, and convert a throw or a failed verify into a decline (or a
// SUPPLY, through the SAME existing sentinel-reclassification pipeline every
// other admission rejection already flows through -- no new SUPPLY logic
// lives here).
//
// This header defines the GENERIC mechanism only: the capability detection,
// the process-wide cache, the coverage-gap registry, and the one shared
// entry point (probeRowEmission) every admission path calls once its own
// predicates already answered "legal". It defines NO per-lane body. Each
// lane that opts in implements `probeEmission` once, generically (never per
// op), in its own .cpp -- the same shape as the existing optional per-lane
// capabilities this file's SFINAE detection is modeled on (RowDispatch.h's
// HasArgumentStride / HasArgumentBase, KernelTemplates.h's
// HasMappedProgramCall): a lane that does not implement it is not a compile
// error and not a decline, just "unavailable", tracked so the catalog gate
// can keep the coverage gap visible instead of silently treating "no probe"
// the same as "probe passed".
//
// WIRED IN. RowDispatchTemplates.h's admitSlot ends with exactly one call,
// `return probeRowEmission(lane, tables, d);`, after its existing predicate
// checks already answered "" -- the one place admission is allowed to ask
// the lane to run its real emission. admitOnRegisteredLane/
// admitMemberOnRegisteredLane (RowDispatch.h) and the plan's own
// lane-resolution admission entry reach the SAME admitSlot through
// admitDispatch, so there is one call site, not three, exactly as planned.
//
// Lane coverage, as of this writing: CPU-MLIR, MLX, Triton, StableHLO,
// Vulkan/Level Zero (both SpirvSimtLane flavors), the NVRTC/PTX source-gen
// lanes (JitSimtLane.h), OpenVINO, oneDNN Graph and ACL
// (graph/cpu/AclKernelExprLane.cpp's AclExprLane) each implement
// `probeEmission`. Hexagon re-registers CPU-MLIR's own tables under its own
// engine name (graph/hexagon/HexagonLaneTables.cpp's reRegisterLaneTablesAs)
// and so inherits CPU-MLIR's probeEmission unchanged -- not a separate
// implementation, not a gap. ACL's real emission issues the vendor
// arm_compute:: call directly, but that call is only ever
// IFunction::configure (AclKernelExprLane.cpp's appendFunction), never
// run() -- so a throwaway AclKernelExprContext whose sink is a disposable
// std::vector<AclKernelExprFunction>, discarded without ever being run or
// reaching a device, is exactly the same "build, never execute" disposable
// context OpenVINO's ov::Model and oneDNN Graph's dg::graph probes already
// use, not a structural exception. NNAPI
// (graph/cpu/NnapiKernelExprLane.cpp's NnapiExprLane) implements
// probeEmission for real wherever the Android NNAPI SDK is actually
// compiled in (`#if HAVE_NNAPI`). The catalog gate
// (KernelSpecConsistency.cpp's crossCheckProbeCoverage, folded into
// crossCheckKernelSpecCatalog()'s blocking issue count) walks
// registeredLaneTables() only and reports every registered lane whose
// hasProbeEmission is false. On an SDK build the real ACL / NNAPI lane is
// registered there, so its probe is checked. The SDK-free checkable twins
// (graph/kernelspec/AclLaneMetadata.h's AclMetadataLane and
// NnapiLaneMetadata.h's NnapiMetadataLane, registered through
// registerCheckableLaneTables) each declare a probe that delegates to that
// same real probe, so walking the checkable registry would only repeat it.
// Without the SDK (`#if HAVE_ARMCOMPUTE` / `#if HAVE_NNAPI` off) neither
// twin has the member, and the real lane is not built or registered, so
// the engine is not selectable. The list of registered lanes without a
// probe is empty on every backend.

#ifndef LIBND4J_KERNELSPEC_EMISSION_PROBE_H
#define LIBND4J_KERNELSPEC_EMISSION_PROBE_H

#include <graph/kernelspec/CensusProbeScope.h>
#include <graph/kernelspec/RowDispatch.h>

#include <array/DataType.h>
#include <system/common.h>

#include <algorithm>
#include <list>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

// ── 1. What a probe answers ─────────────────────────────────────────────────
//
// available=false: the lane has no probeEmission member at all (SFINAE-
// detected below) -- the row is admitted on predicates alone, exactly as
// before this mechanism existed; the gap is recorded (probeCoverageGaps)
// instead of being silently treated as a pass.
// available=true, rejection.empty(): the lane ran its real emission for this
// row into a disposable context, and it succeeded (and verified, for a
// context with its own verifier).
// available=true, !rejection.empty(): the lane's real emission threw, or its
// disposable context failed to verify; `rejection` is that error's own text.
//
// `ProbeResult` and `HasProbeEmission<Lane>` are defined in RowDispatch.h
// (section 6, just above its own `#include RowDispatchTemplates.h`), not
// here, to break a real circular dependency: this file's `probeRowEmission`
// needs `RowDispatch`'s full definition (a non-dependent parameter type, so
// two-phase lookup requires it at this template's definition point, not
// deferred to instantiation), while `RowDispatchTemplates.h`'s own
// `registerLaneTables<Lane>` needs `HasProbeEmission<Lane>` to set
// `RegisteredLaneTables::hasProbeEmission` -- and `RowDispatchTemplates.h`
// is unconditionally pulled in by `RowDispatch.h` itself. Defining both
// exactly once, in `RowDispatch.h`, after `KernelLane<Lane>`/`RowDispatch`
// are already complete there and before `RowDispatchTemplates.h` needs
// them, satisfies both sides with no duplicate definition. This file's own
// `#include <graph/kernelspec/RowDispatch.h>` above makes them visible here
// unchanged -- every existing use below (`ProbeResult`, `HasProbeEmission`)
// is untouched.

// ── 2. The per-lane capability ──────────────────────────────────────────────
//
// Modeled on RowDispatch.h's HasArgumentStride/HasArgumentBase and
// KernelTemplates.h's HasMappedProgramCall: an optional member, detected by
// its signature, never a virtual interface and never a per-op switch.
//
// Each lane that opts in implements, ONCE, in its own .cpp:
//
//   ProbeResult probeEmission(const KernelLane<Lane>& tables, const RowDispatch& d) {
//     // Build a throwaway context this lane's own emission already knows
//     // how to target (a disposable mlir::ModuleOp + OpBuilder for an MLIR
//     // lane; a disposable ov::Model / dnnl::graph::partition for OpenVINO/
//     // oneDNN; a disposable text buffer for an NVRTC/PTX source-generation
//     // lane -- no compilation, since running the generator alone already
//     // exercises every token the row reaches). Run THIS lane's own real
//     // emission entry point against it, inside a try/catch. On success,
//     // run the context's own verifier if it has one (mlir::verify, a
//     // SPIR-V validator, ov::Model's own build-time shape/type checks) and
//     // fold a verifier failure into the same catch path. Discard the
//     // context either way -- never execute it, never let it reach a
//     // device. Return {true, ""} on success, {true, message} on a caught
//     // exception or failed verify.
//   }
//
// A lane with no cheap way to build such a context (a pure delegation lane
// whose "emission" IS the final vendor call, or a lane this ADR has not yet
// reached) simply omits the member; HasProbeEmission<Lane> stays
// false_type, and probeRowEmission records the coverage gap instead of
// guessing at an answer.
//
// (ProbeResult and HasProbeEmission<Lane> themselves are defined in
// RowDispatch.h -- see section 1's note above -- and used here unchanged.)

// ── 3. Coverage visibility ──────────────────────────────────────────────────
//
// Which lane names have been asked to probe at least once this process
// without declaring probeEmission -- so the catalog gate can report "probe
// unavailable" as its own tracked category rather than conflating it with
// "probe passed". The catalog gate runs in its own process, so it always
// gets a fresh list for free; there is no separate reset path to maintain.
inline std::mutex& probeCoverageMutex() {
  static std::mutex m;
  return m;
}
inline std::vector<std::string>& probeCoverageGapsMutable() {
  static std::vector<std::string> gaps;
  return gaps;
}
inline void recordProbeCoverageGap(const std::string& laneName) {
  std::lock_guard<std::mutex> lock(probeCoverageMutex());
  std::vector<std::string>& gaps = probeCoverageGapsMutable();
  if (std::find(gaps.begin(), gaps.end(), laneName) == gaps.end()) gaps.push_back(laneName);
}
inline std::vector<std::string> probeCoverageGaps() {
  std::lock_guard<std::mutex> lock(probeCoverageMutex());
  return probeCoverageGapsMutable();
}

// ── 4. Caching ───────────────────────────────────────────────────────────────
//
// (row identity, RowProgramKind, lane, admission device, dtype signature,
// shape class, every slot attribute argument) -> the last probe's rejection
// ("" = passed).
// Process-wide, guarded by a mutex (DSP plan compilation probes concurrently
// -- DspConcurrentPlanSharingTest's own multi-threaded plan sharing).
//
// The shape class stays coarse ON PURPOSE: whole-vs-streamed
// (LaneWholeSpace<Lane>::value, compile-time per lane) plus each operand's
// rank bucket (0 / 1 / 2+), never an exact extent. Exact extents vary per
// decode step and per dynamic-shape prefill step, so keying on them would
// make the cache grow with every new shape a plan or a dynamic-shape prefill
// step ever produces, for no gain in what it can catch: the confirmed
// verifier rejections this mechanism exists for (this file's header
// comment; reference/KernelPrimitiveConformance.cpp's SCALAR_MEETS_TILE,
// fused_rms_norm_swiglu's leftPrologue broadcasting a reduce-pass scalar
// into a GEMM K-tile) are all a value FORM mismatch -- scalar vs tile, an
// association reordering -- tied to the row and its rank, never to a
// specific dimension's size.
//
// Slot attribute arguments (SlotDescriptor::iArgs/tArgs/bArgs/dArgs/sArgs,
// RowDispatch.h's SlotDescriptor: axis lists, transpose/keepDims/other
// flags, cast target dtypes, mode strings) are DIFFERENT from an exact
// extent: a row's argument tuple is fixed by the graph's structure at build
// time, not by whatever shape a decode step or a dynamic-shape prefill step
// happens to produce, so keying on them cannot reopen the per-decode-step
// growth exact extents were excluded to avoid.
// kernelspec/impl/ReduceContract.cpp's describeReduceContractCore
// (~1239-1244) already proves a row's CENTRAL admission legality can
// depend on an iArgs value alone -- a legacy index reduction's INT_MAX
// sentinel iArg is declined when it does not also cover every axis, while
// the same row with an explicit, non-sentinel axes list is admitted, same
// row/dtype/rank. A lane's own real emission (what this probe actually
// dry-runs, inside probeRowEmission below) is free to be exactly as
// argument-sensitive -- an axis position, a transpose flag, a padding mode
// changing which IR shape an IR builder or verifier sees -- and nothing
// before this fix could ever tell two such calls apart once their dtype
// signature and rank buckets happened to match: a probe result legally
// cached for one argument tuple would then be replayed, from the cache,
// for a different argument tuple on the same row/lane/dtype/rank. Included
// below unchanged from SlotDescriptor, never re-derived or normalized, so
// two RowDispatch values that bind the same arguments always hash and
// compare equal regardless of which admission path built them.
//
// The admission device is part of the key (DeviceProfile::profileKey(), the
// same text every compiled-artifact key carries): real emission asks the
// device what it has. A static view resolves to a mapped vendor call only on
// a device that enumerates the API (resolveStaticPresentation ->
// DeviceProfile::hasApi) and otherwise takes the lane's OFFSET/TAKE walk, so
// one row, lane, dtype signature and argument tuple emits two different
// programs on two devices of the same lane. The lane census asks every
// coverage profile of an engine in turn (coverageDeviceProfiles: the
// canonical samples, then the registered devices) with one sample that
// differs in its device only; without the device in the key each later
// profile was answered with the first profile's verdict.
//
// Bounded regardless of the key's own shape: a long-lived multi-tenant
// process can still see an unbounded NUMBER of distinct (row, lane, dtype,
// rank, args) combinations over its lifetime (a different axis, a
// different literal, a different model loaded later), even though no
// single field above is shape-unbounded on its own. kMaxProbeCacheEntries
// below turns the whole key into a bounded-memory LRU: an eviction is never
// a wrong answer, only a forced re-probe (deterministic, side-effect-free,
// into a disposable context) of whichever combination was least recently
// asked about.
struct ProbeKey {
  std::string row;                // memberName(d): slot.opName, else row->name
  RowProgramKind kind = RowProgramKind::NATIVE;
  std::string lane;               // tables.tensors.laneName()
  std::string device;             // the admission device's profileKey()
  std::vector<DataType> dtypes;   // compute, storage, each operand's type
  std::vector<int> rankBuckets;   // each operand's rank, clamped to {0, 1, 2}
  // Each RUNTIME_STATE operand's content (RuntimeStateContent) and storage type,
  // in operand order. A lane may bind no runtime operand at all (StableHLO
  // declines every stateful draw in its probe), and one row can be stateful or
  // stateless by policy (a stochastic bias-sum with or without dropout), so
  // the two must never share a cached verdict.
  std::vector<int> runtimeState;
  bool wholeSpace = false;
  // Some operand has a zero extent. Emptiness is a property of the call, unlike a
  // size: an empty output skips its stage's position program altogether
  // (RowDispatchTemplates.h emitStage returns before emitPosition), and an empty
  // read emits no load. So an empty call's verdict dry-ran a different emission
  // than a non-empty call of the same rank, and the two must never share it. One
  // bit, so the per-shape growth the comment above rules out does not return.
  bool hasEmptyOperand = false;
  // d.slot's own attribute operands, copied verbatim (SlotDescriptor,
  // RowDispatch.h): axis lists, transpose/keepDims/other flags, cast target
  // dtypes, mode strings. See this section's doc comment above for why
  // these belong in the key while exact extents do not.
  std::vector<LongType> iArgs;
  std::vector<double> tArgs;
  std::vector<uint8_t> bArgs;
  std::vector<DataType> dArgs;
  std::vector<std::string> sArgs;
  // The admitting plan's artifact policy (SlotDescriptor::compilation). A probe
  // that compiles answers from the bundle, the cache tier or a compile as the
  // policy allows, and exports into the policy's output directory, so a verdict
  // reached under one policy is never served to a plan under another: a
  // compile-backed ADMIT would otherwise admit a slot a bundle-only plan cannot
  // build, and a cached verdict would skip the export a bundle-generation plan
  // needs.
  bool runtimeCompilationAllowed = true;
  std::string runtimeArtifactDirectory;
  std::string artifactOutputDirectory;

  bool operator==(const ProbeKey& other) const {
    return row == other.row && kind == other.kind && lane == other.lane && device == other.device &&
           dtypes == other.dtypes &&
           rankBuckets == other.rankBuckets && runtimeState == other.runtimeState &&
           wholeSpace == other.wholeSpace && hasEmptyOperand == other.hasEmptyOperand && iArgs == other.iArgs &&
           tArgs == other.tArgs &&
           bArgs == other.bArgs && dArgs == other.dArgs && sArgs == other.sArgs &&
           runtimeCompilationAllowed == other.runtimeCompilationAllowed &&
           runtimeArtifactDirectory == other.runtimeArtifactDirectory &&
           artifactOutputDirectory == other.artifactOutputDirectory;
  }
};
struct ProbeKeyHash {
  size_t operator()(const ProbeKey& key) const {
    size_t h = std::hash<std::string>()(key.row);
    const auto mix = [&h](size_t v) { h ^= v + 0x9e3779b9 + (h << 6) + (h >> 2); };
    mix(static_cast<size_t>(key.kind));
    mix(std::hash<std::string>()(key.lane));
    mix(std::hash<std::string>()(key.device));
    for (DataType d : key.dtypes) mix(static_cast<size_t>(d));
    for (int r : key.rankBuckets) mix(static_cast<size_t>(r));
    mix(key.runtimeState.size());
    for (int s : key.runtimeState) mix(static_cast<size_t>(s));
    mix(key.wholeSpace ? 1u : 0u);
    mix(key.hasEmptyOperand ? 1u : 0u);
    for (LongType i : key.iArgs) mix(std::hash<LongType>()(i));
    for (double t : key.tArgs) mix(std::hash<double>()(t));
    for (uint8_t b : key.bArgs) mix(static_cast<size_t>(b));
    for (DataType d : key.dArgs) mix(static_cast<size_t>(d));
    for (const std::string& s : key.sArgs) mix(std::hash<std::string>()(s));
    mix(key.runtimeCompilationAllowed ? 1u : 0u);
    mix(std::hash<std::string>()(key.runtimeArtifactDirectory));
    mix(std::hash<std::string>()(key.artifactOutputDirectory));
    return h;
  }
};

// Fixed-cap LRU: bounded memory regardless of how many distinct (row, lane,
// dtype, rank, args) combinations a long-lived process ever probes (see the
// section doc comment above). 8192 is generously larger than any single
// loaded model needs (a few hundred KernelSpec rows, times lanes, times a
// handful of dtype/rank/argument combinations each), while still bounding a
// multi-tenant process that loads many distinct models over its lifetime.
constexpr size_t kMaxProbeCacheEntries = 8192;

struct ProbeCacheState {
  // Most-recently-used at the front. Holds the ProbeKey itself (not an
  // index into another container), so an eviction only ever erases its own
  // node and cannot dangle a reference held elsewhere.
  std::list<ProbeKey> order;
  std::unordered_map<ProbeKey, std::pair<RouteVerdict, std::list<ProbeKey>::iterator>, ProbeKeyHash> cache;
};

inline std::mutex& probeCacheMutex() {
  static std::mutex m;
  return m;
}
inline ProbeCacheState& probeCacheState() {
  static ProbeCacheState state;
  return state;
}
// The capacity in force (CoreConfig::kernelSpecProbeCacheCapacity, nd4j.kernelspec.probeCacheCapacity; default
// kMaxProbeCacheEntries). Defined in EmittedPrimitives.cpp so this header pulls no Environment.h.
size_t probeCacheCapacity();
// Persistent cross-process cache for verified ADMIT probe verdicts stored under
// either the lane's configured writable cache directory (configureProbeDiskCache) or
// key.runtimeArtifactDirectory, versioned by the runtime build stamp (EmittedPrimitives.cpp).
// Active only when a cache directory is available, artifactOutputDirectory is empty,
// probeCacheCapacity() > 0, and neither census nor emission oracle tape is active.
void configureProbeDiskCache(const std::string& lane, const std::string& directory,
                             const std::string& buildStamp);
bool lookupDiskProbeAdmit(const ProbeKey& key);
void storeDiskProbeAdmit(const ProbeKey& key);

inline bool lookupProbeCache(const ProbeKey& key, RouteVerdict& verdict) {
  // A zero capacity keeps no verdict, an entry stored before it was set included.
  if (probeCacheCapacity() == 0) return false;
  std::lock_guard<std::mutex> lock(probeCacheMutex());
  ProbeCacheState& state = probeCacheState();
  const auto it = state.cache.find(key);
  if (it == state.cache.end()) return false;
  state.order.splice(state.order.begin(), state.order, it->second.second);
  verdict = it->second.first;
  return true;
}
inline void storeProbeCache(const ProbeKey& key, const RouteVerdict& verdict) {
  const size_t capacity = probeCacheCapacity();
  std::lock_guard<std::mutex> lock(probeCacheMutex());
  ProbeCacheState& state = probeCacheState();
  // A lowered capacity trims the least recently used entries here; zero empties the cache and stores nothing.
  while (state.cache.size() > capacity) {
    const ProbeKey& lru = state.order.back();
    state.cache.erase(lru);
    state.order.pop_back();
  }
  if (capacity == 0) return;
  const auto it = state.cache.find(key);
  if (it != state.cache.end()) {
    it->second.first = verdict;
    state.order.splice(state.order.begin(), state.order, it->second.second);
    return;
  }
  if (state.cache.size() >= capacity) {
    const ProbeKey& lru = state.order.back();
    state.cache.erase(lru);
    state.order.pop_back();
  }
  state.order.push_front(key);
  state.cache.emplace(key, std::make_pair(verdict, state.order.begin()));
}
// Process-wide cache occupancy (at most the capacity in force when it last stored), for a
// caller to report alongside its own heap counters -- e.g. NativeOps_dsp.cu's
// emitPlanTeardownHeapEvent, the same DSP_DIAG(MEMORY) host-heap-attribution
// event that already reads other process-wide cache sizes.
inline size_t probeCacheSize() {
  std::lock_guard<std::mutex> lock(probeCacheMutex());
  return probeCacheState().cache.size();
}

inline int rankBucket(size_t rank) { return rank == 0 ? 0 : (rank == 1 ? 1 : 2); }

template <typename Lane>
ProbeKey makeProbeKey(const KernelLane<Lane>& tables, const RowDispatch& d) {
  ProbeKey key;
  key.row = !d.slot.opName.empty() ? d.slot.opName : (d.row != nullptr ? d.row->name : std::string("the op"));
  key.kind = d.kind;
  key.lane = tables.tensors.laneName();
  // The device emission will ask (row_dispatch::admissionDevice's rule): the
  // one bound for this admission, else the slot's own.
  const DeviceProfile* active = activeAdmissionDevice();
  key.device = (active != nullptr ? *active : d.slot.device).profileKey();
  key.dtypes.push_back(d.compute);
  key.dtypes.push_back(d.storage);
  for (const auto& input : d.slot.inputs) key.dtypes.push_back(input.type);
  for (const auto& output : d.slot.outputs) key.dtypes.push_back(output.type);
  for (const auto& input : d.slot.inputs) key.rankBuckets.push_back(rankBucket(input.shape.size()));
  for (const auto& output : d.slot.outputs) key.rankBuckets.push_back(rankBucket(output.shape.size()));
  for (size_t state = 0; state < d.runtimeState.size(); ++state) {
    key.runtimeState.push_back(state < d.runtimeStateContents.size()
                                   ? static_cast<int>(d.runtimeStateContents[state])
                                   : -1);
    key.runtimeState.push_back(static_cast<int>(d.runtimeState[state].type));
  }
  key.wholeSpace = tables.traits.wholeSpace;
  for (const auto& input : d.slot.inputs)
    for (LongType extent : input.shape)
      if (extent == 0) key.hasEmptyOperand = true;
  for (const auto& output : d.slot.outputs)
    for (LongType extent : output.shape)
      if (extent == 0) key.hasEmptyOperand = true;
  key.iArgs = d.slot.iArgs;
  key.tArgs = d.slot.tArgs;
  key.bArgs = d.slot.bArgs;
  key.dArgs = d.slot.dArgs;
  key.sArgs = d.slot.sArgs;
  key.runtimeCompilationAllowed = d.slot.compilation.runtimeCompilationAllowed;
  key.runtimeArtifactDirectory = d.slot.compilation.runtimeArtifactDirectory;
  key.artifactOutputDirectory = d.slot.compilation.artifactOutputDirectory;
  return key;
}

// ── 5. The one shared entry point ───────────────────────────────────────────
//
// Every admission path (RowDispatchTemplates.h's admitSlot, EagerDispatch.h's
// admitOnRegisteredLane, and the plan's own lane resolution -- not wired to
// any of them yet, see the file doc comment) calls this once its own
// predicates already answered "" (legal). Returns ADMIT when the row may run
// for real on `lane`; a lane's typed verdict (a measured vendor-library or
// device limit only that emission reaches) is returned as that decline. An
// untyped rejection -- the predicates answered legal and the real emission
// failed -- is an EMISSION_DEFECT: a bug in the lane, never a decline. In
// production it is thrown (productionEmissionVerdict), so the plan fails
// instead of running another engine in the lane's place; inside a
// KernelSpecCensusProbeScope (CensusProbeScope.h) it is returned as the
// classified verdict, the census cell that reports it. A lane with no
// probeEmission always returns "" (unavailable is not a decline) and is
// recorded in probeCoverageGaps().
// Every probe-driven decline carries this one fixed prefix, named once here
// so a caller (the coordinator triaging a build, the catalog gate) can grep
// a single pattern across every lane instead of each lane inventing its own
// wording: "ADR-0141 probe: <lane>: <the lane's own message>". A lane's own
// `probeEmission` never writes this prefix itself -- it returns its own
// message in `ProbeResult::rejection` unprefixed, and probeRowEmission below
// adds it centrally, exactly once, so the prefix cannot drift between lanes
// or be forgotten by one.
inline const char* kProbeDeclinePrefix = "ADR-0141 probe: ";
// Closes a probe-driven decline when a primitive was open at the throw:
// "<message> [failed in TENSOR LOOP compute=FLOAT32]" (KernelExpr.h's
// EmittingPrimitiveScope). The text up to the closing bracket is the defect's
// class: the primitive and compute binding, independent of the row.
inline const char* kProbeFailedInPrefix = " [failed in ";

// A probe runs the lane's REAL emission, and real emission re-asks admission
// before each stage (emitDispatchStage -> admitDispatch -> admitSlot -> here).
// Inside a probe that nested question is already being answered by the probe
// in flight -- it is running exactly that emission -- so it must not open a
// second probe (unbounded recursion), and its "" must not reach the cache as
// a verdict of its own. Per thread: concurrent plan compilation probes on
// independent threads.
inline int& probeDepth() {
  static thread_local int depth = 0;
  return depth;
}
struct ProbeDepthScope {
  ProbeDepthScope() { ++probeDepth(); }
  ~ProbeDepthScope() { --probeDepth(); }
  ProbeDepthScope(const ProbeDepthScope&) = delete;
  ProbeDepthScope& operator=(const ProbeDepthScope&) = delete;
};

// The dry-run emission's primitive record is its own (KernelExpr.h's suspendEmittedPrimitives): a probe re-run at a
// later stage of a real emission (a probe-cache miss, admitDispatch runs at every stage) would otherwise clear that
// emission's record at its own first stage and add its full emission to the stages left.
struct EmittedPrimitivesSuspendScope {
  EmittedPrimitivesSuspendScope() { suspendEmittedPrimitives(); }
  ~EmittedPrimitivesSuspendScope() { resumeEmittedPrimitives(); }
  EmittedPrimitivesSuspendScope(const EmittedPrimitivesSuspendScope&) = delete;
  EmittedPrimitivesSuspendScope& operator=(const EmittedPrimitivesSuspendScope&) = delete;
};

// An EMISSION_DEFECT outside the census is thrown with its full text (the
// lane, its message and the primitive it failed in); every other verdict, and
// a defect inside a KernelSpecCensusProbeScope, is returned unchanged. The
// probe cache keeps the classified verdict, so a cached defect throws again
// on every production admission that reaches it.
inline RouteVerdict productionEmissionVerdict(const RouteVerdict& verdict) {
  if (verdict.cause() == RouteCause::EMISSION_DEFECT && !kernelSpecCensusAbsorbsDefect())
    THROW_EXCEPTION(verdict.text().c_str());
  return verdict;
}

// A lane's typed ProbeResult::verdict (a measured vendor-library limit) is
// returned with its own cause, prefixed by the lane's name only: it is not a
// disagreement between admission and emission, so it carries neither
// kProbeDeclinePrefix nor the EMISSION_DEFECT classification its caller gives
// an untyped `rejection`.
template <typename Lane>
RouteVerdict probeRowEmission(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d) {
  if constexpr (!HasProbeEmission<Lane>::value) {
    // A lane whose probe is retired (LaneTableTraits::emissionProbeRetired, ADR-0202 CWU-4.1) has no gap: its
    // admission is compositional and its real emission fails loudly.
    if (!tables.traits.emissionProbeRetired) recordProbeCoverageGap(tables.tensors.laneName());
    return RouteVerdict::admit();
  } else {
    if (probeDepth() > 0) return RouteVerdict::admit();
    const ProbeKey key = makeProbeKey(tables, d);
    RouteVerdict cached;
    if (lookupProbeCache(key, cached)) return productionEmissionVerdict(cached);
    if (lookupDiskProbeAdmit(key)) {
      const RouteVerdict admitted = RouteVerdict::admit();
      storeProbeCache(key, admitted);
      return admitted;
    }
    ProbeResult result;
    (void)takeEmissionFailurePrimitive();
    {
      ProbeDepthScope scope;
      const EmittedPrimitivesSuspendScope ownRecord;
      // Counts the primitive bindings this dry-run emission reaches under the
      // lane's name (KernelExpr.h's formatPrimitiveBindingReport).
      const EmittingEngineScope engine(tables.tensors.laneName());
      result = lane.probeEmission(tables, d);
    }
    std::string rejection;
    RouteVerdict verdict;
    if (!result.available) {
      recordProbeCoverageGap(tables.tensors.laneName());
    } else if (!result.verdict.admitted()) {
      if (!result.rejection.empty())
        THROW_EXCEPTION("probeRowEmission: a lane's ProbeResult sets both a typed verdict and a defect rejection");
      verdict = result.verdict.within(std::string(tables.tensors.laneName()) + ": ");
      (void)takeEmissionFailurePrimitive();
    } else if (!result.rejection.empty()) {
      rejection = std::string(kProbeDeclinePrefix) + tables.tensors.laneName() + ": " + result.rejection;
      // A decline is one report line. A vendor exception that spans lines
      // (OpenVINO's node validation prints three) put the closing
      // "[failed in ...]" on a line of its own, where a line reader files the
      // defect under no primitive.
      for (char& ch : rejection)
        if (ch == '\n' || ch == '\r') ch = ' ';
      // The primitive and compute binding the emission failed in, stated here
      // so the cached answer carries it: a lane defect belongs to that pair,
      // and every row and dtype whose program reaches it then reports the
      // same pair instead of one unrelated-looking line per row.
      const std::string failedIn = takeEmissionFailurePrimitive();
      if (!failedIn.empty()) rejection += std::string(kProbeFailedInPrefix) + failedIn + "]";
      verdict = RouteVerdict(rejection).classifiedAs(RouteCause::EMISSION_DEFECT);
    }
    storeProbeCache(key, verdict);
    if (verdict.admitted()) storeDiskProbeAdmit(key);
    return productionEmissionVerdict(verdict);
  }
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EMISSION_PROBE_H
