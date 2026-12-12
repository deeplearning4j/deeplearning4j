# KernelSpec developer reference: Admission

This file is detail for [ADR 0141](../../ADRs/0141%20-%20KernelSpec%20IR%20and%20lowering.md). The ADR states
the model and the main decisions. This file holds the rules, contracts, named types, per-case decisions,
implementation state and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code
cites those ADRs by number and anchor (`ADR-0184 decision 5`); a heading here carries the anchor text
literally, and the [index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git
history: `git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0201 | Compositional admission and retirement of the decline infrastructure | Proposed (2026-11-27). |

## Compositional admission and retirement of the decline infrastructure (ADR-0201)

**Former status:** Proposed (2026-11-27). Companion to ADR-0200 (Decisions 6, 7). Supersedes the ADR-0184
"no vendor logical op" decline wherever an exact composition exists.

Ten decline gates in series reject rows that have a valid KernelSpec and `DECLARE_TYPES` signature. Admission is
derived from definitions and is binary; correctness belongs to backend lowering and parity tests; decline gates
are deleted.

### Decision 1: Pure two-condition admission

- Compiler lanes (CPU-MLIR, Triton, NVRTC, PTX, Vulkan, LevelZero, StableHLO, Hexagon) admit iff native
  `DECLARE_TYPES` accepts the dtypes, the row's primitives are supported at `RowTyping` types, and hard runtime
  invariants hold.
- Delegation backends (oneDNN, OpenVINO, ACL, NNAPI, cuDNN, MIOpen, Accelerate, MPS, MLX) admit iff
  `DECLARE_TYPES` accepts the dtypes and the canonical matcher (ADR-0200 Decision 4) matches the call.
- Otherwise the call is `NOT_ADMITTED`. The resolver routes it to the next backend or runs native. Routing is
  resolution, never silent fallback after a crash.
- Every `ADMIT` cell must reach native parity within the declared ulp bounds, including the NaN-first rules of
  INC-513fe7ccf87b. A wrong result is fixed in lowering, never with a decline gate.

### Decision 2: Binary outcome (ADR-0201 D2)

- `{ADMIT, SUPPLY, DECLINE}` becomes `{ADMIT, NOT_ADMITTED}`. The six `SUPPLY_*` causes and
  `LaneCoverageVerdict::SUPPLY` are deleted. Native slot interleaving (`NativeSlotRegion`) is a `GraphBackend`
  capability, not a verdict.
- `RouteCause` values are structured diagnostics, never prose-scraped. The source heading says four; its list
  gives five: `NONE`, `NO_SPEC`, `MISSING_PRIMITIVE`, `UNMAPPED_VENDOR_OP`, `RUNTIME_HAZARD`.

### Decision 3: Retire EmissionProbe as a runtime gate

- Before removal, `EmissionProbe` runs in strict mode on every backend, and each `EMISSION_DEFECT` is fixed until
  the count is zero (ADR-0200 Invariant 7).
- `probeRowEmission` leaves `admitSlot` (`RowDispatchTemplates.h:3531`). An admitted call that fails codegen throws
  as a backend defect.

### Decision 4: Delete residual correctness-by-decline gates (ADR-0201 Decision 4)

#### Decision 4.1: Vendor domain scans

- Remove every `vendordomain::*` admission call. Keep only the `packedOperandsDisjoint*` layout helpers, in
  `DelegationBackend.h`.

#### Decision 4.2: FusionHazards predicates (ADR-0201 Decision 4.2)

- `vendorPickAdmittedForFiniteInputs` and `orderedPickBindingRejection` are no longer declines. Declared parity
  bounds govern pick distance.

#### Decision 4.3: Carrier-rounding proofs

- `LANE_ROUNDING_HELD_WIDE`, `boundedInputCarrier` and `boundedOutputCarrier` are removed. Lanes declare types
  through `RowTyping` and `DeviceProfile`; `WIDEN` and `NARROW` convert.

#### Decision 4.4: platformHelperRejection (ADR-0201 Decision 4.4)

- Implemented 2026-11-27. A registered native helper no longer declines a lane. The oracle is libnd4j's kernel
  (ADR-0134); helper registration is routing policy, not admission.

### Decision 5: Row-level coverage and positive parity (ADR-0201 D5)

- Coverage is reported per row, never as a decline matrix. `KernelLaneCoverageTest` does not gate on decline
  buckets.
- The 77 decline-asserting test files become positive parity tests under `AUTO`. Negative tests remain only for
  true contract errors. Widening support must never break a test.

### Decision 6: Alignment with ADR-0200 invariants

Each unit keeps extent independence (ADR-0194), one entry point `admitDispatch`, and widen-only changes. A
same-device coverage check must precede dropping a `SUPPLY` or `EmissionProbe` path, and any changed admission or
lowering outcome bumps the artifact cache identity.

### Decision 7: Invariants from the k13 lane campaign (ADR-0201 Decision 7)

#### Decision 7.1: Fail closed on complete-lowering lanes (ADR-0201 D7.1)

- On lanes whose native backend sets `requiresCompleteLowering` (ONEDNN_GRAPH, TPU, HEXAGON), `NOT_ADMITTED` fails
  the plan with `no_backend_admitted_segment`; it never runs native. This is a lane property, not inferred from
  the lane name.

#### Decision 7.2: Per-call admission

- Admission is decided per call. A row admitted at its minimum operand arity is not admitted at a longer call.

#### Decision 7.3: One decision for census and runtime (ADR-0201 Decision 7.3)

- `UNMAPPED_VENDOR_OP` is keyed by (canonical op, dtype). Where a plugin cannot run an 8-byte type, a widen-only
  stage is used, never a narrowed row.
- No RNG sampler result is reproducible at a 4-byte compute type, so widening admits none of them. Item 7.7 gives
  exact integer formulations for uniform INT64/UINT64 and bernoulli DOUBLE.

#### Decision 7.4: Diagnostics never decide admission

- No verdict is derived from DSP_DIAG ring events.

#### Decision 7.5: DWU-1.3 gated on NaN correctness (ADR-0201 DWU-1.3)

- The oneDNN Graph NaN probe and host repair pass are removed only after the lane selects NaN before every clamp
  leaf.
- The lane never asks the library for a float extreme. `oneDnnExactExtreme` reduces exact integers instead, because
  `ReduceMax` and `ReduceMin` let a later element displace a NaN or zero.

#### Decision 7.6: Harness defects

- A harness-caused failure is fixed in the harness, never by a decline (ADR-0200 Decision 7.6).

#### Decision 7.7: 64-bit integers through one word pair

- `ExprOp::WORDS_TO_64(low, high)` and `ExprOp::HIGH_WORD_64(x)` are the only entry and exit for 64-bit storage.
  No lane writes a row for them.

#### Decision 7.8: Empty graph-backend chains name their category

- `describeEmptyGraphBackendChain` (observe-only) names which case holds. OPEN: the per-backend cause, via a planned
  `unavailableReason()` on `GraphBackend.h`.

#### Decision 7.9: One native-region rule (ADR-0201 Decision 7.9)

- `nativeRegionAdmission` (`RowDispatch.cpp`) is the only native-region rule, and the census books the runtime
  answer. A host native region on a device lacking the type's capability is SUPPLY (route `NATIVE_SUPPLY`), never a
  vendor admission (K3, option a).
- Metric `KernelLaneCoverageRuntimeInvariantTest#censusVerdictsAgreeWithRuntimeMemberAdmissionOnEveryEngine`
  requires zero disagreements and zero throws. It stays red until the `EMISSION_DEFECT` backlog is zero.

#### Decision 7.10: One exact comparison builder

- `oneDnnExactCompare` derives every comparison from word keys and a NaN mark, so results are IEEE on NaN and
  +/-0 on any build. The startup probe is deleted. AND, OR and NOT are exact on {0,1} keys, superseding the
  ADR-0184 logical-op decline.

#### Decision 7.11: One type authority (ADR-0201 Decision 11)

- Consumers never re-derive a type. A dtype defect is fixed through the central authority, never by a lane-local
  special case or decline. A cell the vendor cannot run at a dtype stays `NOT_ADMITTED` and runs native in AUTO.

### Sequencing

- D1 runs now, beside the k13 fix loop. A k13 red whose root is a decline gate is fixed by deleting the gate.
  DWU-1.3 runs after the open oneDNN k13 items. D2 opens at ADR-0200 HW-2.

**Implementation state:** Decision 4.4 is implemented. The 7.5 and 7.10 probe deletions and the 7.8 diagnostic are
recorded with witnesses. The 7.9 metric is red. The source does not state the status of Decisions 1 to 3, 4.1 to
4.3, 5 and 6.

**Open work:** Phase D1 (EMISSION_DEFECT to zero; residual vendor-domain scans); DWU-1.3; `unavailableReason()`.

**Rejected alternatives:** a new decline gate to clear a red test; a startup measurement deciding vendor NaN
behavior; narrowing `DECLARE_TYPES` or a dtype mask to fit a vendor.

### Emission defects to zero (ADR-0201 DWU-1.1)

`EMISSION_DEFECT` must be 0 on `cpu`, `cuda`, `vulkan` and `levelzero`. Each primitive lowering bug is
fixed at its root, with a regression case in `KernelPrimitiveConformanceTest`.

### Vendor domain declines (ADR-0201 DWU-1.2)

The ~35 `vendordomain::*` numeric declines in `onednnPrimitives.cpp`, `aclPrimitives.cpp` and
`acceleratePrimitives.cpp` are deleted. The buffer-alias checks `packedOperandsDisjoint` and
`packedOperandsDisjointOrIdentical` move to `DelegationBackend.h`, and `VendorDomainAdmission.h` is
deleted. The admission declines in `FusionHazards.h` (`vendorPickAdmittedForFiniteInputs`,
`orderedPickBindingRejection`) are removed.

### Admission reduced to primitives (ADR-0201 D2)

`admitSlot` and `admitDispatch` keep only compositional primitive admission (Decision 1). The routing types
shrink:

- `RouteOutcome` is `{ADMIT, NOT_ADMITTED}`.
- `RouteCause` is `{NONE, NO_SPEC, MISSING_PRIMITIVE, UNMAPPED_VENDOR_OP, RUNTIME_HAZARD}`, down from 35 values.

`probeRowEmission` is no longer called from `admitSlot` (`RowDispatchTemplates.h:3531`). An admitted cell
that fails real emission throws loudly. `SUPPLY` is removed in all forms, and `CoverageCheckpoint` (11
values) is deleted from `KernelLaneCoverage.h`. Per-lane `probeEmission` hooks and the `ProbeCompileVerdicts`
cache are deleted. `.supply(...)` entries become `.reject(...)` mapped to `MISSING_PRIMITIVE`.

### Coverage runtime agreement (ADR-0201 Decision 7.9)

Census cells must agree with runtime member admission, and no runtime answer may throw: 0 disagreeing and 0
threw on every engine. The source records 160 `EMISSION_DEFECT` cells in k13c and does not measure agreement.

**Implementation state:** Partly implemented. Already removed: `StaticKvCacheDecodeLoop`, the unreferenced
`RRWLock`, the bounded-carrier half of `operandStorageRejection`, three runtime mapping declines (`mappedCall`
kept), and the `describeRowGraph` restatement. The DWU and DHW units are planned; the source does not state
their completion.

**Open work:** DWU-1.1 to 1.3, then DHW-1 (`EmissionProbe.h` deleted, `RouteVerdict.h`,
`RowDispatchTemplates.h`), then DWU-2.1 to 2.3 (`KernelLaneCoverage.cpp` slimmed to a row-level reporter with
prose scraping deleted), then DWU-3.1 to 3.3 (decline tests converted to positive parity tests;
`DelegationDeclineAttributionTest` deleted), then DHW-2. Acceptance requires `/regress` and `/bench --tokens 250`.

**Rejected alternatives:** Excluding `ReduceMax`/`ReduceMin` from the oneDNN Graph lane. It narrows a
complete-lowering lane and fails softmax and attention closed.

*Backend-specific parts of this former ADR are in ADR 0159 (delegation backends).*
