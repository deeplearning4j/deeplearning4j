# ADR 0167: Per-op routing policy

## Status

Implemented (pending build/test) (2026-11-10). Extends ADR-0163 (eager helper-engine selection)
and the DSP backend priority described there; does not replace either. See "Implementation
notes" below for the as-built file list, the DSP graph-lane fail-closed path, the registry-derived
lane and backend names, and the design details this pass clarified or simplified relative to the
original decision text above.

## Context

An op that can be realized more than one way is routed by three independent decisions. None of
them can be configured for a single op today (audit: `/tmp/per-op-routing-audit.md`, 2026-11-10).

1. **Eager dispatch** (`DeclarableOp::execute` -> `KernelDispatchHelper::dispatchWithAutoTune`,
   `helpers/impl/KernelSelectionEnvironment.cpp`). The first usable `PlatformHelper` in a fixed
   per-artifact engine order wins (`{CPU, oneDNN, ARM, Accelerate, MLIR, MPS}` on a CPU artifact,
   `{DEFAULT_ENGINE}` on a device artifact); with none usable the native body runs.
   ADR-0163 made the engine order and disabled set runtime-configurable, but only per engine and
   globally (`nd4j.helpers.priority`, `nd4j.helpers.disabled`).
2. **DSP graph lane per segment** (`NativeDynamicShapePlan::segmentGraphBackendCandidates`,
   `GraphBackendResolver::resolve`). Candidates are stable-sorted by each backend's
   `resolutionPriority()`. On a CPU artifact in AUTO that is OpenVINO 600 > oneDNN Graph 500 >
   ACL 400 > NNAPI 300 > CPU-MLIR 100 (only when named in the plan priority) > MLX 50 on
   non-Apple hosts; an explicit `GraphExecutionMode` lifts its backend to 1000.
   `GraphBackendCostModel::rankForAuto` is consulted but leaves the order unchanged.
   Configuration is per plan (`setBackendPriority`, `GraphExecutionMode`) or per segment
   (`setSegmentBackendOverride`), and a segment is a compiler-chosen op range, so pinning one op
   pins its neighbours too.
3. **In-lane realization per (row, dtype)** (`row_dispatch::admitSlot<Lane>`,
   `RowDispatchTemplates.h`). A registered `ProgramApiMapping` that resolves always wins
   (`mappedCall` is tried first), with its `TRANSLATE`/`DELEGATE` route fixed at registration;
   the lane's own KernelSpec-derived EMIT/EXPAND tokens are reached only when no mapping
   matches. Nothing configures this, so a lane's own emitter is never exercised for a row that
   also has a mapping. The census (`KernelLaneCoverage.cpp`) classifies the route with the same
   function, so census and runtime agree, but the choice is not observable as a policy.

Consequences of the gap:

- A route cannot be tested in isolation. The lane emitter behind a mapped row has no coverage,
  and an eager oneDNN defect and an OpenVINO graph defect for the same op cannot be selected
  independently.
- Operators cannot work around a vendor defect for one op without disabling the vendor for every
  op. Disabling a whole vendor is the only lever, and it narrows functionality.
- Defaults are implicit in control flow and priority integers, and one header comment
  (`GraphExecutionMode::GEM_AUTO`, `NativeDynamicShapePlan.h`) describes the GPU order as if it
  were universal.

## Decision

### One rule grammar, one registry

Add a `RoutingPolicy` registry owned by `sd::config::CoreConfig`, in a new leaf header plus a .cpp
so no widely-included header changes. Every rule is keyed by:

- **Op:** the census identity key (`declarable/<name>`, `legacy/<FAMILY>/<opNum>`) or a row name.
- **Dtype:** the census dtype token (`NativeTypePolicy` `resolveCoverageDtypeCell`), or `*`.
- **Device:** artifact or device profile name, or `*`.

Every rule carries an ordered list of route choices for exactly one level. The most specific
matching rule wins, in the order op+dtype+device, op+dtype, op+device, op.

Text form, shared by all three properties: `op[:dtype[@device]]=choice,choice;...`, for example
`declarable/matmul:FLOAT=onednn,cpu;declarable/conv2d=acl`. Names are validated at set time
against the same tables ADR-0163 uses (`EngineNames.h`), the graph-backend catalog, and the
route names. An unknown or not-compiled-in name throws and is never ignored.

| Level | Property (`ND4JSystemProperties`) | Choices | Consulted at |
|---|---|---|---|
| Eager | `nd4j.helpers.opPriority` | helper engine names, plus `native` | `KernelDispatchHelper::selectUsableHelpers` |
| Graph lane | `nd4j.dsp.opBackendPriority` | graph backend names, plus `native` (slot region) | segmenter + `segmentGraphBackendCandidates` |
| In-lane | `nd4j.dsp.opLaneRoute` | `mapped`, `translated` (optionally qualified `lane/route`) | `admitSlot<Lane>` + census |

The three properties stay separate, as ADR-0163 requires. Each level names a different thing
(an eager engine, a graph backend, an in-lane realization), and none of them may implicitly drop
a choice at another level.

### Semantics

- **No rule matches:** today's behaviour, unchanged. The documented defaults are:
  - Eager: the engine order from ADR-0163.
  - Graph lane: `resolutionPriority()` tiers.
  - In-lane: mapping before lane tokens.
- **A matching rule is exclusive.** Only the listed choices are candidates, in the listed order.
  This is what makes a route testable. A rule that wants native as the last resort lists `native`
  explicitly.
- **Fail-closed.** If none of a rule's choices can realize the op, the op fails at admission or
  compile time with a reason naming the rule. Eager returns `BAD_INPUT`, as the forced-engine path
  does. A DSP segment gets `KERNEL_FAILURE` from `recordPlanFailureIfMissing`. In-lane gives a
  typed decline. There is never a silent fallback and never a mid-flight switch.
- **Graph-lane rules split segments.** The segmenter treats a change of applicable rule between
  adjacent slots as a capability boundary, so a single op can be pinned without dragging in
  its neighbours. Ops with no rule segment exactly as they do today.
- **In-lane rules do not mutate tables.** Mapping and token tables stay built once and audited
  by the KernelSpec registration gate (the ADR-0163 constraint). The policy only selects which of
  the already-admitted realizations `admitSlot` returns:
  - `translated` skips `mappedCall` and requires the lane's own token coverage.
  - `mapped` requires a resolving mapping.
- **Plan caching.** `RoutingPolicy` carries a generation counter, and the DSP plan shape key
  includes it. A policy change affects only plans compiled afterwards. Existing plans and
  captured graphs are not cleared, so the "never clear the plan cache mid-inference" rule holds.
  Change policy at generation boundaries.

### Observability

- The census evaluates the in-lane level under the active policy. Each cell exports the route it
  would take (`route`, already present) and `routePolicy` (the matching rule or `DEFAULT`), so
  `op_coverage.py` can report per-op routes and a rule that makes a cell undeliverable.
- Eager: `HelperEngineTiming` already records the engine that ran. A rule match is added to the
  `KernelDispatch` debug trace.
- Graph lane: `DSP_DIAG(BACKEND, ...)` logs the matching rule per segment, plus a structured
  per-segment receipt of the chosen backend and the reason. This is the "which backend won and
  why" record that is missing today.

### Clean-ups bundled with this change

- `GraphExecutionMode::GEM_AUTO`'s comment states that the order is per artifact and points at
  `getGraphBackendCandidates()`.
- `rankForAuto` stays as the stage that runs after the policy ordering. Its call-site comment
  says plainly that it does not reorder anything today. Implementing Stage 2 cost scoring is a
  separate decision; the policy takes precedence over any cost ranking.

## Consequences

- Every realization of an op (eager vendor, graph lane, lane emitter behind a mapping) can be
  selected deterministically, so each one can be covered by a test. This closes the blind spot
  where a lane's own emitter is shadowed by a mapping.
- A vendor defect in one op can be routed around for that op only, without disabling the
  vendor, and the routing is visible in reports. Routing is not a substitute for fixing the
  defect: coverage reports show a pinned-away cell as `routePolicy` != `DEFAULT`.
- Adds one leaf header and .cpp in `system/config`, edits in `KernelSelectionEnvironment.cpp`,
  `NativeDynamicShapePlan_segments.cpp` (candidates and segmentation), `RowDispatchTemplates.h`
  (`admitSlot`), and `KernelLaneCoverage.cpp`, plus Java `Environment`/`CoreEnvironmentConfig`,
  `ND4JSystemProperties` and the backend `Environment` constructors (same application pattern
  as ADR-0163, no swallow-all catch).
- Tests (`platform-tests`): for each level, pin one op to each available choice and assert the
  receipt. Eager uses `HelperEngineTiming`, graph lane uses the per-segment receipt, and in-lane
  uses the census route. Also assert that a rule naming an undeliverable choice fails closed
  with the rule in the message, and that an unknown name throws at set time.

## Implementation notes (2026-11-10)

Built as: a new leaf header/`.cpp` pair in `system/config/` (`RoutingPolicy.{h,cpp}`) owned by
`sd::config::CoreConfig`'s 9 new forwarding methods (`{op,dspOpBackend,dspOpLaneRoute}Priority`
getters/setters/clears); `execution/OpIdentityKey.h` and `graph/GraphBackendNames.h` (+`.cpp`) as
dependency-light leaf headers so the eager hot path and the validator never pull in
`graph/NativeDynamicShapePlan.h` or `graph/kernelspec/*`; `graph/RoutingPolicySegmentHelpers.h`
(+`.cpp`) shared between `NativeDynamicShapePlan.cpp` (segmentation boundary +
`routingPolicyRule` audit field) and `NativeDynamicShapePlan_segments.cpp`
(`segmentGraphBackendCandidates`, applied *before* `GraphBackendCostModel::rankForAuto` so a
future Stage-2 cost model only ever reorders what a rule already allowed); `RowDispatch.{h,cpp}`
(`resolveInLaneRouteDecision`/`describeInLaneRoutePolicy`) and the matching gate duplicated at
both `admitSlot<Lane>` (admission) and the real emitter call site in
`RowDispatchTemplates.h`, since `mappedCall()` is pure and would otherwise silently re-derive a
route admission had already decided against; `KernelLaneCoverage.cpp`'s per-cell `routePolicy`
export; a `routingPolicyGeneration` field added to `NativePlanCache::Key` (CPU/CUDA/Vulkan
`NativeOps_dsp*.{cpp,cu}`) so a policy change always misses the plan cache rather than reusing a
plan compiled under a stale policy; `ND4JSystemProperties.{HELPERS_OP_PRIORITY,
DSP_OP_BACKEND_PRIORITY,DSP_OP_LANE_ROUTE}` plus `CoreEnvironmentConfig` interface methods,
applied at construction in `CpuEnvironment`/`CudaEnvironment`/`VulkanEnvironment`/
`LevelZeroEnvironment` (same pattern as ADR-0163), with `MetalEnvironment` wired without
system-property application (matching that class's existing ADR-0163 precedent) and
`HexagonEnvironment` stubbed with its own stale-binding contract (matching its existing ADR-0163
stub for the same reason: the checked-in binding has not been regenerated). Comment-only fixes
to `GraphExecutionMode::GEM_AUTO` and the `rankForAuto` call site close out the clean-up item.
`system/Environment.h` was deliberately **not** touched: that header's own doc comment forbids
new flat forwarders, and `CoreConfig.h` is already a separately preset-parsed leaf header
reachable from Java as `env.core().opHelperPriority()` etc., matching the established
`approximateTranscendentalsAllowed()` precedent, not the (now-legacy) `helperEnginePriority()`
flat-forwarder precedent that predates that rule.

**DSP graph-lane fail-closed (completed, still pending a build).** A `nd4j.dsp.opBackendPriority`
rule that matches a slot and lists no `native` is a *pin*. A pin is treated as an explicit
segment override (`GraphBackendRequest.explicitSegmentOverride`, which implies `capabilityOnly`):
a listed backend that declines the slot or segment is a terminal rejection. Nothing absorbs it
into a replay, and the profitability floor and the native-capturability fallback do not apply. If
no listed backend admits and resolves the slot, the plan fails closed with `KERNEL_FAILURE` via
`recordPlanFailureIfMissing`, and the text names the rule, the op, and every listed backend with
its own rejection reason. A listed name that is not a candidate of the plan's execution mode says
so ("is not a graph backend candidate of this plan"). The failure is raised from plan
compile/admission, never mid-flight, and never by dropping to native slots or the non-capturable
path.

The proof is two-level and lives in `graph/RoutingPolicySegmentHelpers.{h,cpp}`:

- *Slot-level* (`graphLaneRoutingSlotFailure`): each pinned slot must be admitted by a listed
  backend (`GraphBackend::slotRejection` through `GraphBackendResolver::resolveSlot` under the
  pinned request). It runs at the top of `buildSegments()` and as a pre-mutation check in
  `resegmentForFreeze`, so a failed re-segmentation never discards the existing segments.
- *Segment-level* (`graphLaneRoutingSegmentFailure`): after merging and placement, every segment
  whose first slot is pinned must be placed on `GRAPH_BACKEND` and admitted as a whole by the
  policy-filtered candidates, and a caller `backendOverride` must not conflict with the rule. A
  rejection marks the segment lifecycle `routing_policy_pin_not_honored` and throws
  `GraphLanePolicyViolation`.

`execute()` and `precompilePlan()` catch `GraphLanePolicyViolation` around the provisional
re-admission and return `KERNEL_FAILURE`. The failure is sticky until the rule changes (a policy
change misses the plan cache through `routingPolicyGeneration`). The provisional build (no
external sources yet) defers the segment-level proof to the first admission with real sources.

Supporting changes: `routingPolicyBoundary` is no longer gated on `capabilityPartitioning`; the
range-lead resolution and the merge pass are policy-aware (a rule change between adjacent slots
is never merged across, and the lead's candidates are policy-filtered); `applyGraphLaneRoutingPolicy`
honors choice order through the first `native` and treats choices after it as unreachable (a rule
listing `native` keeps native a legitimate choice); `representativeOutputDtype` reads the cached
output shape first so a `:dtype` rule still matches before arrays exist; the post-admission
lowering rejection and the seal-time unresolved-segment error both name the rule. Pinned
rejections are reported with `DSP_DIAG` plus `THROW_EXCEPTION(std::string)` rather than the
512-byte-truncating `DSP_THROW`, so the full rule and reasons survive.

The eager level (`dispatchWithAutoTune`) now records the same information through the error
reference when a rule blocks native: `nd4j.helpers.opPriority rule '<rule>' excludes 'native' for
op '<op>' and lists [...], but ...`, with `BAD_INPUT` as before.

**Lane and backend names come from registries, not literals.** The in-lane route-choice validator
(`isValidLaneRouteChoice` in `RoutingPolicy.cpp`) checks the optional `<lane>/` prefix against
`sd::kernelspec::registeredLaneEngineNames()` (`graph/kernelspec/LaneEngineNames.h`, a leaf
header; defined in `ArtifactIdentity.cpp` from `registeredLaneTables()` after the artifact-export
and, under `SD_TPU`, the StableHLO lanes are registered). `RoutingPolicy.h` stays leaf-light; the
lookup runs only when a rule actually carries a qualifier. The hand-maintained `kKnownLanes[]` is
gone, so a lane added to the registry is accepted with no edit here. Compiled-in graph backend
names are exposed through `CoreConfig::compiledInGraphBackends()` (comma-joined,
`graph/GraphBackendNames.cpp`, with the same `HAVE_*`/`SD_CUDA`/`SD_TPU` guards as the candidate
catalogs in `DspDeviceDispatch.h`) and `CoreEnvironmentConfig.compiledInGraphBackends()` in Java
(`env.core().compiledInGraphBackends()` in each backend `Environment`; `HexagonEnvironment`
returns `""` under its stale-binding contract). The graph-lane tests use that API instead of
parsing a validator error message. `GraphBackendNames` still mirrors the catalog guards by hand
because it must stay instance-free; that duplication is tracked as an open item below.

**Legacy-family identities (2026-11-10).** The rule key is the op's census identity, so a legacy
native entry point is addressed as `legacy/<FAMILY>/<opNumber>` (`legacy/TRANSFORM_SAME/0` is
`Abs`, `legacy/PAIRWISE/0` is pairwise `Add`; the families and numbers are the ones in
`loops/legacy_ops.h`, as enumerated by the census). This closes a functional narrowing: the
retired `tritonExcludeOps` knob could exclude a scalar/pairwise/transform op by name, while the
first cut of this ADR keyed only `declarable/<name>` (a legacy slot has `ident.op == nullptr`, so
it never matched any rule).

| Level | Legacy key support | How it resolves |
|---|---|---|
| 1 eager (`nd4j.helpers.opPriority`) | Accepted for the families whose native executioner calls a helper hook on this artifact (`ops::platforms::eagerLegacyHelperHookExists`, `ops/declarable/LegacyHelperRouting.h`): `TRANSFORM_SAME`, `TRANSFORM_FLOAT`, `TRANSFORM_STRICT` on the CPU and CUDA artifacts, `REDUCE3` on the CPU artifact. **Rejected at set time** for every other family and on device-only artifacts: nothing there could honor the rule. (Until 2026-11-11 every legacy key was rejected at this level.) | `OpRegistrator::tryInvokeHelperLegacy` / `tryInvokeHelperLegacyReduce3` resolve the legacy key, then the row name, with the call's `x` dtype. The collected candidates are kept in the rule's order up to its first `native`. A call no listed helper takes runs native when the rule lists `native` and otherwise throws naming the rule, the op, the choices and the reason. The rule is not consulted where helper dispatch is not (helpers disallowed, a native op nested inside a running helper) or when an engine is forced, as for custom ops. |
| 2 graph lane (`nd4j.dsp.opBackendPriority`) | Accepted. Candidate filtering, boundary/segment split, receipt, pin proofs and the Triton scope lift all go through `resolveDecision` in `RoutingPolicySegmentHelpers.cpp`. | Slot key = `kernelspec::nativeCoverageLegacyKeyFor(slot.legacy.legacyOpType, slot.legacy.legacyOpNum)` (the index the ledger and census use; `OpIdentityKey.h legacyIdentityKey` formats the text), then `declarable/<wrapper>` as before, so no rule that matched earlier stops matching; since 2026-11-11 the KernelSpec row name is tried last, as in-lane. |
| 3 in-lane (`nd4j.dsp.opLaneRoute`) | Accepted. | Slot key = legacy key (from `SlotDescriptor.legacyFamily/legacyOpNum`), then `declarable/<opName>`, then the KernelSpec row name (the previous only key). The census applies the same identity-then-row order to `routePolicy`. |

Parser validation (`RoutingPolicy::setText`): any key beginning `legacy/` must be exactly an
identity of `nativeCoverageLegacyKeyIndex()` (`isNativeCoverageLegacyKey`, declared in the leaf
header `graph/kernelspec/LegacyIdentityKeys.h`), otherwise the whole `setText` throws naming the
key and the previous rules stay in force.

**One key list, one key validator (2026-11-11, compiler-verified only).** The three levels used to
build their lookup keys in three places, and only the in-lane level tried the row name. They now
share `graph/kernelspec/RoutingIdentityKeys.h` (defined in `impl/KernelLaneCoverage.cpp`):

- `routingIdentityKeys(legacyFamily, legacyOpNum, declarableOpName, rowName)` returns the ordered
  keys a rule is looked up under: legacy identity, `declarable/<primary op name>`, row name. The
  eager lookup (`resolveEagerRoutingPolicy`), the graph-lane lookup (`slotIdentityKeys`) and the
  in-lane lookup (`resolveInLaneRouteDecision`) all call it, so a key that matches at one level
  matches at the others. `routingRowNameFor` supplies the row a legacy or declarable identity
  lowers to where the caller has no row in hand.
- `routingKeyRejection(key, eagerHelperLevel, &canonicalKey)` is the set-time check. A
  `declarable/<name>` key must name a registered declarable op and is stored under the op's
  primary name, so an alias matches the same rule; a bare key must name a registered KernelSpec
  row; a `legacy/` key is validated as before. At the eager level a legacy key whose family has
  no helper hook on this artifact, and a row such an identity lowers to, are rejected for the
  reason in the table above. The `native` choice is tested by one function,
  `config::isNativeRoutingChoice`, and "the rule excludes native" by
  `RoutingDecision::excludesNative()`. An
  unknown key throws naming the key and leaves the previous rules in force.

A selective build that excludes an op therefore rejects a rule naming it, instead of accepting a
rule that can never match. That is the decision open item (9) was waiting for: a rule for an op
this artifact does not contain is a configuration error in this artifact.

**Ordered preference lifts the Triton default scope (2026-11-10).** `GraphLanePolicyPin` gains
`prefers` and `preferred`: a rule that matched and lists at least one non-`native` choice ahead of
the first `native` (a pin satisfies this too). `pinned` stays the exclusive, fail-closed subset
(no `native` listed). `TritonCompileScope` lifts its default scope floor for a slot where
`prefers` holds (`tritonSlotLiftedByRoutingPolicy`), exactly as for an explicit `tritonIncludeTypes`
entry, so `triton,native` is no longer treated like no rule. It stays non-fail-closed: `native`
remains a legitimate later choice. MATMUL under graph capture stays native regardless
(ADR-0136 C.7).

| Rule for a slot | `pinned` | `prefers` | Triton default scope | Fail-closed |
|---|---|---|---|---|
| none | no | no | applies | no |
| `native` / `native,triton` | no | no | applies | no |
| `triton,native` / `onednn,triton,native` | no | yes | lifted | no |
| `triton` / `onednn,triton` | yes | yes | lifted | yes |

**A pinned segment lifts the scope too (2026-11-16).** `dispatchAndAdmitSlots`
(`TritonSegmentPlanner.cpp`) skips both the default compile scope and the shape-control demotion
when `GraphBackendRequest::explicitSegmentOverride` is set. That flag covers a
`setSegmentBackendOverride` pin and an exclusive rule. Such a segment has no native competitor,
and its admission already answered on capability alone (`capabilityOnly`). Before this, the pin
was admitted and the build ran every slot natively. `where_np`'s 3-input forms (DATA_MOVEMENT
"always native-ordered") and `in_top_k` (ORDER "not compiled by default") captured as
native-only CUDA graphs, so what was admitted was not what ran.

**Open items.** (1) Nothing here has been built or run: the native changes (CPU, CUDA, Vulkan,
TPU guards) and the Java tests are unverified. (2) `KernelLaneCoverage.cpp` repeats the
lane-registration sequence (`ensureArtifactExportLanesRegistered` + `ensureStableHloLaneTables`)
at five sites, but `registeredLaneEngineNames()` is NOT a drop-in replacement: it returns the
deduplicated engine NAMES, whereas those sites need the `RegisteredLaneTables` entries
(`registeredLaneTables()`), and the report site also renders the registrar results
(`COVERAGE_LANE_EXPORT_REGISTRATION`). Left unchanged; a shared "prepare and return the entries"
helper beside `registeredLaneEngineNames()` is the real dedup. (3) A `PORTABLE_REPLAY`
empty-CUDA-graph handoff is not specially guarded. (4) `:dtype` rules rely on the cached output
shape dtype being available at final admission. (5) The `GraphBackend.h` and
`NativeDynamicShapePlan.h` comments on `explicitSegmentOverride` still describe the caller
override only; a routing-policy pin now sets it too. (6) The ABI `executePlanContext` catch maps
an uncaught exception to code -1 (the message is preserved). (7) `RowDispatch.h`'s doc comment for
`resolveInLaneRouteDecision` still says the rule matches by row; it now matches identity first
(not edited: header comment only, would invalidate the compiler cache of every includer).
(8) Closed 2026-11-11 (compiler-verified only): the two legacy helper hooks honor an eager rule;
see the level-1 row of the table above. A legacy family without a hook is still refused at set
time, because its executioner has no place to fail closed. (9) Closed 2026-11-11: every key
form is validated at set time (see "One key list, one key validator" above). (10) Eager helper
admission now goes through `isUsableWithVersionCheck`, and the dispatcher carries the admitted
helper's resolved call to `invokeHelper` in a `HelperAdmissionScope`
(`ops/declarable/HelperAdmissionScope.h`) instead of resolving it a second time; neither has been
built or run.

**Clarified/simplified relative to the original decision text:** the device key for all three
levels resolves to a coarse per-artifact profile name (`cuda`/`vulkan`/`cpu`,
`execution/OpIdentityKey.h`'s `currentArtifactDeviceProfileName()`), one of the two forms "Device:
artifact or device profile name" above already allows, not a literal per-GPU-ordinal profile;
multi-GPU-specific routing was not a goal of this change and the grammar does not foreclose
adding a finer device key later.

**Tests:** `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/linalg/mixed/AdrPerOpRoutingPolicyTest.java`,
run with:

```bash
cd platform-tests && /home/agibsonccc/dev-apps/mvn/bin/mvn test \
  -Dbackend.artifactId=nd4j-native -Dtest=AdrPerOpRoutingPolicyTest \
  2>&1 | tee /tmp/adr0167-routing-policy-test.log
```

The class covers: set-time validation for every level; the three receipts; eager fail-closed
(`declarable/matmul:I64=<vendor>`, with `I64` the routing policy's dtype token, not the
`INT64` enum name; skipped with an explicit `Assumptions` message naming
`compiledInHelperEngines()` when no vendor engine is compiled in);
`dspGraphLaneFailsClosedWhenPinnedBackendCannotRealizeTheOp` (probes every compiled-in graph
backend x dtype with `add`, requires each failure to name the rule and the backend, and requires
the same rule with `,native` appended to run and produce the right sum; skipped with a message if
no pair is unrealizable); the graph-lane receipt test (uses `compiledInGraphBackends()` and
asserts the plan has at least one segment before indexing segment 0);
`laneRouteQualifierIsValidatedAgainstTheLaneRegistry`;
`legacyIdentityRuleParsesAndAppearsInRoutingReceipts` (a `legacy/TRANSFORM_SAME/0` rule is
accepted at levels 2 and 3, shows in the legacy census cell's `routePolicy`, and an `abs` graph
under it runs correctly and carries the rule in its segment audit);
`unknownLegacyIdentityKeyIsRejectedAndLeavesRulesUnchanged` (unknown/malformed `legacy/` keys are
parse errors naming the key at levels 2 and 3, previous rules are untouched, and a legacy key is
rejected at level 1).

Also add `-Dtest=AdrPerOpRoutingPolicyTest` runs for `-Dbackend.artifactId=nd4j-cuda-12.9` once a
CUDA build is available, since the mechanism (not just the CPU vendor-engine set) is meant to be
backend-agnostic.
