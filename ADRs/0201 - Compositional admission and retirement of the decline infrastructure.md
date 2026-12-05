# ADR 0201: Compositional admission and retirement of the decline infrastructure

## Status

Proposed (2026-11-27).

Companion to **ADR 0200** (*KernelSpec primitive consolidation, RowGraph composition, and delegation boundary*), building directly on ADR-0200 Decisions 6 & 7 and enforcing the user's governing rulings:
- **2026-11-11 two-condition coverage contract** (`.kompile/memory/kernelspec_coverage_contract_two_conditions.md`): accept anything with a KernelSpec (or vendor mapping) whose dtype combination is listed by native `DECLARE_TYPES`; otherwise run native. No per-lane dtype decline guessing, no decline-expectation tables, no tests asserting declines.
- **2026-11-25 ADR-0184 / ADR-0155 amendment:** no pre-call per-element vendor domain scans; delegation is the vendor's op list, held to declared parity bounds (`TranscendentalUlpBounds.h`, `NumericsPermission.h`), never a decline.
- **ADR-0195:** scheduled header windows and per-backend pipelines (`cpu` → `cuda` → `vulkan` → `levelzero`).

---

## Context

Even after KernelSpec primitives and `RowGraph` compositions are consolidated under ADR-0200, the **decline infrastructure** creates a parallel source of op-by-op whack-a-mole. An audit of the live codebase on 2026-11-27 found that a single row with a valid KernelSpec and a valid native `DECLARE_TYPES` signature must currently survive a **10-gate decline gauntlet**:

1. **Op-family contract describers (`libnd4j/include/graph/kernelspec/impl/RowDispatchSelect.cpp`):** **190 `decline(d, ...)` sites** rejecting calls per op/family before any backend lane is asked.
2. **Operand storage & carrier-rounding proofs (`RowDispatchTemplates.h:5098-5153`):** `operandStorageRejection` rejects on `holdsInput`, `holdsOutput`, `boundedInputCarrier`, `boundedOutputCarrier`, `roundedOutputCarrier`, and `LANE_ROUNDING_HELD_WIDE`.
3. **Broadcast & dynamic-extent gates (`RowDispatchTemplates.h:5220-5224`):** `broadcastOutputRejection` + `OP_TRAIT_DYNAMIC_OUTPUT_SIZE` vs `dataDependentExtents`.
4. **Mapping + per-op routing policy (`RowDispatchTemplates.h:3444-3472`):** 16 `*RegionMapping` matchers + ADR-0167 `resolveInLaneRouteDecision` (`"mapped"` vs `"translated"`).
5. **Stage formation & width checks (`RowDispatchTemplates.h:3474-3488`):** `quantizedInputAdmitted`, `dispatchStages`, `dispatchStageWidthRejection`.
6. **Per-stage token/type admission (`RowDispatchTemplates.h:3489-3495`):** `bindLaneTypes` + `admitStage` (`ProgramAdmission`, 503 KB `ProgramPrimitives.cpp`, `admitGraph`, `requireTokens`, `coversType`, `dtypeDomain`, `positionSpanRejection`, `conversionRejection`).
7. **Post-walk device, working-set & `SUPPLY` reclassification (`RowDispatchTemplates.h:3508-3523`):** `unheldOperandSupply`, `dispatchDeviceRejection`, `dispatchWorkingSetRejection`.
8. **Live dry-run codegen probing (`EmissionProbe.h`, `RowDispatchTemplates.h:3531`):** `probeRowEmission` runs the lane's **actual codegen into a disposable IR context during admission, catches any exception or IR verifier failure, and converts a real backend bug into an `EMISSION_DEFECT` decline** (backed by per-lane LRU probe caches such as `OpenVinoKernelExprLane.cpp:9386`).
9. **Segment/range admission (`RowDispatchBackend.cpp:42-113`, `LaneSegmentAdmission.h:132-150`):** `admitRangeOnRegisteredLane`, `dispatchProfitabilityRejection`, `rangeStorageHazard`, `placementRejection`, `nativeSlotRegionRejection`, `bindsNativeRegionRandomGenerator`.
10. **Residual eager vendor domain & pick-hazard gates (`VendorDomainAdmission.h`, `FusionHazards.h`):** Despite the 2026-11-25 ruling withdrawing pre-call vendor domain scans, `vendordomain::*` is still called **~35 times** in `ops/declarable/platform/mkldnn/onednnPrimitives.cpp` plus `armcompute/aclPrimitives.cpp` (`vendorOperandNeverNaN`, `packedOperandsDisjointOrIdentical`) and `accelerate/acceleratePrimitives.cpp` (`vendorOperandNeverNaN`, `hostVendorPickRejection`).

Five structural pathologies lock this whack-a-mole in place:

- **35-cause taxonomy + prose scraping:** `RouteVerdict.h:48-112` defines 3 outcomes (`ADMIT`, `SUPPLY`, `DECLINE`) and **35 `RouteCause` values**; `KernelLaneCoverage.h:116-164` adds **5 `LaneCoverageVerdict`s**, **11 `CoverageCheckpoint`s**, and **5 `RowCoverageState`s**; `KernelLaneCoverage.cpp:212-301` (349 KB) still scrapes English prose (`" rejects "`, `" composes "`, `" supplies "`, `" cannot emit "`, `"dtype"`) to bucket declines.
- **Three overlapping "run native" states (`SUPPLY` vs `DECLINE` vs `NATIVE_DEFERRED`):** `SUPPLY` (6 separate `SUPPLY_*` causes) embeds a `NativeSlotRegion` inside a lane island, causing check-ordering bugs (`RowDispatchTemplates.h:3436-3511`) and special-case trait flags (`bindsNativeRegionRandomGenerator`).
- **`EmissionProbe` hides primitive bugs behind op-level declines:** Instead of failing loudly when an admitted primitive fails codegen, production admission silently turns it into a decline.
- **Reverse whack-a-mole in tests (77 files):** 77 files in `platform-tests` reference declines/exemptions, and multiple suites actively **assert that specific ops/dtypes decline with specific prose** (`OneDnnGraphKernelExprLaneParityTest.java:178-254` `Tier.DECLINED` ~35 ops + `matmul*IsDeclinedByTheLane`, `DspOpenVinoAccuracyTest.java:1911-3894` `test*DeclinedNatively`, `DelegationDeclineAttributionTest.java`). Widening backend support breaks those tests.
- **Correctness encoded as admission declines instead of backend parity:** Pre-flight numeric/NaN/rounding checks (`LANE_ROUNDING_HELD_WIDE`, `bounded*Carrier`, `FusionHazards`, `VendorDomainAdmission`, `oneDnnReduceMaxMinFacts` (removed by DWU-1.3)) try to prove parity inside admission rather than fixing primitive lowering and testing parity against native.

---

## Decisions

### Decision 1: Pure two-condition compositional admission (`ADMIT` vs `NOT_ADMITTED`)

Admission is derived algebraically from what is defined — never from op-specific decline predictors or correctness guesses:

1. **Compiler lane (`CPU-MLIR`, `Triton`, `NVRTC`, `PTX`, `Vulkan`, `LevelZero`, `StableHLO`, `Hexagon`):**
   A call is `ADMIT` iff:
   - Native `OpDescriptor::checkInputMatch` / `DECLARE_TYPES` accepts the call's dtype combination; **AND**
   - The op has a `KernelSpec` row whose core primitives (`RowProgramKind`, `ExprOp`, `TensorOp` — evaluated recursively over child nodes for `ROW_GRAPH`) are all supported by the lane at the types computed by `RowTyping` (ADR-0200 Decision 7.1); **AND**
   - Hard runtime invariants hold (target device placement, segment storage aliasing hazard, device working-set fit).
2. **Delegation backend (`oneDNN`, `OpenVINO`, `ACL`, `NNAPI`, `cuDNN`, `MIOpen`, `Accelerate`, `MPS`, `MLX`):**
   A call is `ADMIT` iff:
   - Native `DECLARE_TYPES` accepts the call's dtype combination; **AND**
   - The backend's canonical op/subgraph matcher (ADR-0200 Decision 4) matches the call for those dtypes.
3. **Otherwise (`NOT_ADMITTED`):**
   The resolver routes the slot to the next eligible backend on the same device (e.g., compiler lane) or runs the native op normally (ADR-0200 Decision 6 Invariant 5: routing is resolution, never silent fallback after a crash).
4. **Correctness belongs to backend lowering + parity tests, not admission:**
   Every `ADMIT` cell MUST achieve native parity (bit-exact or within the op's declared `TranscendentalUlpBounds` / `ContractionUlpBounds`, including `INC-513fe7ccf87b` NaN-first rules). If a backend produces wrong results on an admitted primitive cell, the fix is in that backend's primitive lowering — **never** adding a decline gate.

### Decision 2: Collapse the 35-cause taxonomy and retire `SUPPLY` as an admission state

1. **Binary `RouteOutcome`:** Replace `{ADMIT, SUPPLY, DECLINE}` with `{ADMIT, NOT_ADMITTED}`.
   - Delete all 6 `SUPPLY_*` `RouteCause`s, `unheldOperandSupply`, and `LaneCoverageVerdict::SUPPLY`.
   - Whether a graph backend can interleave a native slot between two compiled islands (`NativeSlotRegion`) is purely a **segment-partitioning capability** of the `GraphBackend`, not a third admission verdict.
2. **Four structured `RouteCause` values (diagnostics only — never prose-scraped):**
   - `NONE` (`ADMIT`)
   - `NO_SPEC` (op has no `KernelSpec` row, or is a plan-level `CONTROL`/`LIST`/`HOST_EFFECT` op or `CoverageExemptions` entry)
   - `MISSING_PRIMITIVE` (carries structured `(primitive, dtype)` — the lane does not implement that `ExprOp`/`TensorOp`/`RowProgramKind` at that dtype)
   - `UNMAPPED_VENDOR_OP` (delegation backend's vendor op/pattern table has no entry for this canonical op/subgraph + dtype)
   - `RUNTIME_HAZARD` (placement mismatch, storage aliasing hazard, working-set limit, or non-compilable dynamic shape constraint)
3. **Delete prose scraping in `KernelLaneCoverage.cpp`:**
   - Remove `classifyLaneCoverageCause` string parsing (`" rejects "`, `" composes "`, `" supplies "`, `" cannot emit "`, `"dtype"`) and shrink `CoverageCheckpoint` (11 → 0; `RouteCause` already states the layer).
   - `KernelLaneCoverage.cpp` drops from 349 KB to a thin reporter reading the single admission entry point (ADR-0200 Decision 7.3).

### Decision 3: Retire `EmissionProbe` as a production runtime decline gate

1. **Audit-to-zero phase-in (ADR-0200 Invariant 7):**
   - Before removing `probeRowEmission` from `admitSlot`, run `EmissionProbe` in **strict defect-reporting mode** across all backends (`cpu`, `cuda`, `vulkan`, `levelzero`, `tpu`) and fix every remaining `EMISSION_DEFECT` root cause in the lane's primitive lowering until `EMISSION_DEFECT == 0`.
2. **Remove `probeRowEmission` from production `admitSlot` (`RowDispatchTemplates.h:3531`):**
   - Production admission becomes a pure O(primitives) table check — zero IR construction, zero throwaway contexts, zero mutex-guarded LRU probe caches (`OpenVinoKernelExprLane.cpp:9386`, `EmissionProbe.h`).
   - If an admitted call throws or fails IR verification during real compilation, it fails **loudly** (`THROW` + diagnostic) as a backend defect rather than silently declining.
3. **Keep dry-run emission verification where it belongs — in primitive conformance tests:**
   - `KernelPrimitiveConformanceTest` tests every `(lane, primitive, dtype)` cell once (ADR-0200 Decision 7.5), guaranteeing by construction that any valid composition of admitted primitives emits valid IR.

### Decision 4: Delete residual correctness-by-decline gates

1. **Retire `VendorDomainAdmission.h` pre-call value scans:**
   - Remove all remaining `vendordomain::*` admission calls in `mkldnn/onednnPrimitives.cpp` (~35 sites), `armcompute/aclPrimitives.cpp`, and `accelerate/acceleratePrimitives.cpp` (`vendorOperandNeverNaN`, `vendorScalarUsable`, `hostVendorPickRejection`).
   - Keep only pure memory-safety layout helpers (`packedOperandsDisjoint*`) moved into `DelegationBackend.h` where a vendor API genuinely requires non-overlapping packed buffers (or handle non-packed staging via the shared operand adapter without declining).
2. **Retire `FusionHazards.h` pre-call decline predicates:**
   - Delete `vendorPickAdmittedForFiniteInputs` and `orderedPickBindingRejection` as admission declines; under ADR-0184 (2026-11-25 ruling), vendor pick/transcendental distance is governed by declared parity bounds, and ops requiring exact NaN-first bit semantics (`INC-513fe7ccf87b`) either implement it in lowering or are omitted from a vendor's op list if the vendor hardware cannot satisfy the contract.
3. **Retire carrier-rounding admission proofs (`operandStorageRejection`):**
   - Remove `LANE_ROUNDING_HELD_WIDE`, `boundedInputCarrier`, and `boundedOutputCarrier` decline checks from `RowDispatchTemplates.h:5098-5153`: a lane declares the storage and compute types it supports via `RowTyping` + `DeviceProfile`; widening/narrowing is handled by `WIDEN`/`NARROW` tokens, never by per-call value-bound proofs.
4. **Retire `platformHelperRejection` (done 2026-11-27, k13c proc-559):**
   - A registered native platform helper (`nativeHelperEngineFor`) accepting a call no longer declines a lane's attention or WINDOW program. The oracle every lane is held to is libnd4j's own kernel (ADR-0134: native under `ThreadDelegationOff`). The census admits under that scope, so the runtime-only helper decline was a census-vs-runtime disagreement by construction. It surfaced as an UNCLASSIFIED decline: the Triton CPU pooling cells failed closed under a pinned mode because oneDNN (engine 12) accepted `avgpool2d_bp`.
   - A helper's distance from the libnd4j kernel is the delegation's own declared envelope, tested by its own parity cases. Whether a helper is registered is routing policy, never lane admission.

### Decision 5: Row-level coverage reporting & positive-parity test suite

1. **Row-level coverage reporting (2026-11-11 user ruling):**
   - `KernelLaneCoverage.cpp` reports coverage at the **row level** per backend (`IMPLEMENTED` vs `NATIVE`), plus an optional compact `(lane, primitive, dtype)` gap table — never a 36,000-cell `(lane × row × dtype)` decline matrix.
   - `KernelLaneCoverageTest` checks: (a) catalog/registry completeness, (b) zero backend-only catalog entries, (c) zero census-vs-runtime disagreements (ADR-0200 Invariant 2), and (d) actual end-to-end emission witness. It no longer gates on decline-cause buckets.
2. **Convert decline-asserting tests into positive parity tests (no lost coverage):**
   - Audit all **77 test files** in `platform-tests` that reference declines:
     - **Delete prose-attribution tests** that assert English decline substrings (`DelegationDeclineAttributionTest.java`, `OneDnnGraphStorageOnlyCopyDeclineTest.java`).
     - **Convert `Tier.DECLINED` / `test*DeclinedNatively` tests** (`OneDnnGraphKernelExprLaneParityTest.java`, `DspOpenVinoAccuracyTest.java`, `OpenVinoIntegerBoolReductionParityTest.java`) into **positive parity tests**: run the op under `AUTO` and assert exact/bounded parity with native (and for ops on the backend's op list, assert the backend compiled/delegated them). Widening support on any backend must **never** break a test!
     - Keep explicit negative tests **only** for true contract errors (e.g., invalid user inputs like out-of-bounds indices in `IndexCheckGuardLaneParityTest`, `VulkanMatrixBandPartRuntimeGuardTest`, or uncompilable memory-aliasing hazards).

### Decision 6: Alignment with ADR-0200 Invariants

Every work unit in this ADR obeys ADR-0200 Decisions 6 & 7:
1. **Extent independence (ADR-0194):** Admission never inspects runtime tensor extents to bake extent-specific declines into compiled artifacts (only hard hardware limits like `INT32` index overflow checked against symbolic/dispatch bounds).
2. **One admission entry point:** Census, runtime DSP resolution, and emission call the exact same `admitDispatch` function (zero census-vs-runtime drift).
3. **Widen-only:** Removing a decline never narrows a `DECLARE_TYPES` declaration or a row's dtype mask; any parity failure exposed when a decline is removed is fixed by widening/fixing the backend's primitive lowering.
4. **Same-device coverage check:** Before dropping a `SUPPLY` or `EmissionProbe` path on a lane, verify the same-device compiler lane or native resolver handles every non-admitted cell cleanly with parity.
5. **Persisted-cache identity bump:** Any unit that changes admission or lowering outcomes for an existing row bumps the relevant artifact cache identity (DSP disk cache, Vulkan SPIR-V cache, OpenVINO compile cache, Triton/NVRTC/PTX cache).
6. **No silent test loss:** Every retired decline test file documents in its hand-off report how its positive parity coverage is preserved in `KernelSpecLaneRowParityTest` or a sibling parity test.

### Decision 7: Invariants added from the k13 lane campaign (coordinator amendment, 2026-11-27)

The k13 nd4j-native reruns (proc-547, proc-556, proc-559) found failure classes this ADR's collapse must not reintroduce.

1. **`NOT_ADMITTED` on a complete-lowering lane fails closed; it does not run native.** On a lane whose native backend sets `requiresCompleteLowering` (ONEDNN_GRAPH, TPU, HEXAGON), a `NOT_ADMITTED` cell fails the plan with `no_backend_admitted_segment` and the lane's quoted cause (draft `b10b9bb4-forced-complete-lowering-lanes-a`, `LaneUnderTest.declineFailsClosed`). Decision 1's "otherwise run native" holds only for lanes that run declined slots native (NVRTC/PTX/Triton/MLX/Vulkan/LZ/CPU-MLIR/OpenVINO in AUTO). The binary outcome must carry that lane property; it must not be inferred from the lane name.
2. **Admission is decided per call, never per row minimum.** A row admitted only at its minimum operand arity is not admitted at a longer call (sconv2d's 2-input census sample vs. its 4-input pointwise+bias call left MLX segment 0 with no backend). ADR-0194 §6e arity alternatives and the central Java resolver (`KernelSpecContract.censusCellOfCall`) stay. Decision 5's row-level report states coverage per call form and must not collapse arity alternatives back into the base row.
3. **Census and runtime read one decision, including vendor element-type support.** Decision 6.2 is necessary but not sufficient while a vendor table is not keyed by dtype. Example, proc-556 RandomBool: the census admitted OPENVINO DOUBLE/LONG/UINT64 samplers, and the runtime then failed closed because "OpenVINO's CPU plugin ... executes no Eltwise at an 8-byte element type". `UNMAPPED_VENDOR_OP` is keyed by (canonical op, dtype) from the vendor's own element-type support. Where the plugin cannot run an 8-byte type, the fix is to widen through the lowering's declared compute-type route (a widen-only conversion stage), never to narrow the row.
   - **RNG samplers, resolved 2026-11-27.** Native's 8-byte draw stream is reproducible bit for bit, because the Philox words are i32 arithmetic the lane already emits. No sampler *result* is reproducible at a 4-byte compute type:
     - `relativeT<double>` carries 52 draw bits (`RandomGenerator.h`).
     - uniform DOUBLE rounds `from + t·(to − from)` in double.
     - uniform INT64/UINT64 scales that 52-bit unit by the span rounded to a double (`scaleUnitIntoIntegerRange`).
     - normal and exponential evaluate `sd_log`/`cos`/`sin`/`sqrt` in double.
     - bernoulli DOUBLE compares `p` against the 52-bit unit.

     So the widen-only route admits none of them. OpenVINO's refusal is the vendor element-type entry `LIBRARY_LIMIT:OPENVINO_ELTWISE_PRECISION` (`openVinoUncomputablePrecision`), which collapses to `UNMAPPED_VENDOR_OP`. It is not a lane-side guess.

     Two cells have an exact integer formulation that a central RNG program could state for every lane without f64. Until that exists they stay out of the table:
     - bernoulli DOUBLE: `k ≤ ⌊p·2^52⌋`, taken from `p`'s bit fields.
     - uniform INT64/UINT64: the 52×53-bit product, rounded to 53 bits on 16-bit limbs, then truncated.
4. **Diagnostics never decide admission.** Census and registration probes stay out of the plan-execution DSP_DIAG ring (`kernelSpecCensusProbeActive`, `RegistrationProbeDiagnosticsScope`; `CensusProbeRingIsolationTest` and `RegistrationProbeRingIsolationTest` are GREEN). No collapsed verdict may be derived from ring events. Diagnostics stay strictly an output.
5. **DWU-1.3 is gated on in-lane NaN correctness.** The oneDNN Graph startup NaN probe and host repair pass are removed only after the lane selects NaN before every clamp leaf (ruling 2f876d43 D2a: exp/log epsilon, sigmoid/softplus clamps). Proof is the KPVT oneDNN NaN cases plus `INC-513fe7ccf87b` NaN-first parity, GREEN on nd4j-native. Removing the repair pass first would turn a corrected value into a silent wrong value.
   - **Unblocked by an exact in-lane composition (DWU-1.3, ruling 621142a8).** The library's `ReduceMax`/`ReduceMin` (vmaxps/vminps, or `a > b ? a : b`) let a later element displace an earlier NaN or zero. No fold of the float values themselves can recover an order-dependent answer. So the lane never asks the library for the extreme of a float value (`oneDnnExactExtreme`). Instead it reduces exact integers only:
     - **Halves.** Each element's word is read as two 16-bit halves through a u8 view, then Dequantize at scale 1 (`oneDnnWordHalves`).
     - **Order key.** For a non-NaN element the key is the pair `(s·magnitudeHigh, s·low)`, with `s = −1` where the sign bit is set, compared lexicographically. This is IEEE order on every non-NaN pair: `+0` and `−0` are equal, and a subnormal is ordered by its bits, unaffected by a denormals-are-zero mode.
     - **NaN mark.** NaN is marked by the word's own bits (`oneDnnNanMarkOfHalves`).
     - **Positions.** Each reduced axis's index is exact f32 digits built from 0-d constants and Concat: one digit up to 2^24, base-4096 digits beyond (`oneDnnPositionDigits`). The first element of a mask in C order is the lexicographic minimum of its digits.
     - **Kept element.** The first NaN where the row holds one, else the first element of the key's extreme tie set. Its word is rebuilt from its halves (a `ReduceSum` with one nonzero term per row) into the result's bytes.
     Every comparison is a `GreaterEqual` between two exact integers, so no measured fact decides a value (item 4). `FIRST_NAN_EXACT` is declared statically, at every reduced length. An empty reduced axis writes the monoid identity.
     Payload, NaN sign and zero sign are exact at F32. HALF/BFLOAT16 narrow the kept element once, writing the canonical NaN their storage permits, and keep the `±0` tie exact. The probe, the measured NaN test and the host pass are deleted.
6. **Harness defects are tagged HARNESS (ADR-0200 Decision 7.6) and never fixed by a decline.** Every k13 failure that looked like a lane bug and was a harness bug — census ring pollution, missing plan warm-up, a stale coverage pin, the census arity gap — was fixed in the harness or the census. A D3 conversion that hits such a failure fixes the harness root.
7. **64-bit integers move through one word pair, composed centrally (coordinator ruling 0910171e, 2026-11-27).** `ExprOp::WORDS_TO_64(low, high)` and `ExprOp::HIGH_WORD_64(x)` are the only way a program computing a 64-bit integer on UINT32 words enters from or leaves for 64-bit storage. The low word is the existing wrapping CONVERT to UINT32.
   - Each op has one central composition (`composeWordsTo64` / `composeHighWord64`: 64-bit SHL / BIT_OR / BIT_AND / SHR) that `seal()` derives on every lane mapping those ops. No lane writes a row for them.
   - A lane without 8-byte integer arithmetic maps them itself: OpenVINO through `StorageWordsOp`, as data movement.
   - First consumer: `wideIntegerRandomUniformProgram`, native `scaleUnitIntoIntegerRange<double>` for INT64/UINT64 computed exactly on words:
     - the span is normalized to 53 bits with RNE and carry;
     - a 128-bit MUL/MUL_HI product is rounded to 53 bits;
     - the result is shifted and then truncated.
   - This replaces the DOUBLE product, so uniform INT64/UINT64 no longer needs f64 on any lane (Decision 7.3).
   - Second consumer: bernoulli DOUBLE (Decision 7.3's other cell) is the integer test `k < T` on the draw's words, `T = ⌊p·2^52⌋ + 1`.
     - A tArg p folds T on the host (`randomBernoulliWordsProgram`).
     - A scalar DOUBLE p tensor computes T in-kernel from p's words (`randomBernoulliWordsTensorProgram`): NaN and a negative non-zero p give T = 0; ±0 and a subnormal T = 1; a normal p < 1 `(m >> (1023 − E)) + 1` on the word pair; p ≥ 1, +inf and the carry into 2^52 at p = 1 − 2^-53 keep every k.
     - p's words come from a TAKE of its storage bits, composed centrally (`Emitter::takeBits`, `kernel_templates::admitTakeBits`): the lane's TAKE then its ADR-0141 `retypeScratch`. A lane without one declares `TensorLaneTable::storageBitsTake()` and reads the bits in its own TAKE; OpenVINO, the only such lane, applies `StorageBitcastOp` (f64→i64, held StorageExact) before its Gather. The high word is `HIGH_WORD_64`, the low word the wrapping CONVERT.
8. **An empty graph-backend candidate chain names its category (coordinator ruling 95f5127b, 2026-11-27).** k13c `FoldUlpMeasurementTest` failed with status 50 "no candidates for mode=14": `GEM_HEXAGON` on nd4j-native, where `HAVE_HEXAGON_MLIR` (defined only for an `SD_HEXAGON` artifact) leaves no "Hexagon MLIR" catalog row. The failure said "no graph backend is compiled in or resolvable" and named nothing. `executeSegmentWithGraphBackend` now states which case holds (`describeEmptyGraphBackendChain`, observe-only): no backend compiled in; the compiled-in backends, none resolving the mode; the backends resolving it with `isAvailable()` false; or the plan's candidates removed for the segment by its pin or ADR-0167 rule. Witness: `EmptyGraphBackendChainDiagnosticTest` on nd4j-native. The harness half (an execution lane test requires its backend in `compiledInGraphBackends()`, not only its lane tables) is b10b9bb4's.
   - **OPEN ITEM: the per-backend cause.** The unavailable case prints "<name>: isAvailable() is false" with no cause, because `GraphBackend` has no cause channel. The unit adds `virtual std::string unavailableReason() const` to `GraphBackend.h` (empty when available), and `HexagonRuntimeManager` keeps the cause its `loadRuntime` already logs (dlopen failure, unresolved symbol, neither compile nor load entry point, device count). `HexagonGraphBackend` returns it, and the resolver quotes it here and in `GraphBackendResolver::segmentRejection`. It is a unit of its own because no artifact we run reaches the case: the Hexagon backend exists only in nd4j-hexagon. Its witness is a test on nd4j-hexagon on a host without an NPU, asserting the failure quotes the runtime's recorded cause. It is not dropped.
9. **The census books the runtime's member admission; one native-region rule (ADR-0200 WU-0.3, coordinator ruling a3f8ae7a, 2026-11-27).** The census (`centralLaneCoverage`) and the runtime already shared `admitSlot`. They disagreed in the wrappers around it:
   - **K1 (supply precedence).** The census asked the lane-wide `suppliesType` before admission, so a cell the lane translates was booked SUPPLY. The runtime admits it.
   - **K2.** On a device that computes on no host memory, the census booked a supplied decline as SUPPLY; the runtime declines it as `DEVICE_LIMIT`.
   - **K3.** The census declined a supply for a device capability (`deviceCapabilityDecline`, `stageStorageDeviceRejection`) before the runtime's region rule ran, and the runtime admits that slot as a native region.
   - **K4.** A probe throw was booked by the census as `EMISSION_DEFECT`, while production rethrows it.
   - **K5.** The member wrapper (`admitMemberOnRegisteredLane`: `suppliesType || suppliedToken`) and the range wrapper (`dispatchNativeRegion`: `nativeSupplyOf`) used different native-region rules.

   Resolution:
   - **One rule.** `nativeRegionAdmission` (`RowDispatch.cpp`) is the only native-region rule. It takes admission first, then the slot's native supply from `nativeSupplyOf`, the one supply source (the erased hook `RegisteredLaneTables::nativeSupply`), then the device. The member ask (`admitMemberOnLane`) and every member of a range (`admitDispatchRange`) both call it. The member-specific rule and both `dispatchNativeRegion` overloads are deleted (K5).
   - **The census books the runtime answer.** It calls `admitMemberOnLane`, the planner's per-slot ask, and maps the answer: native region → SUPPLY, admitted → `CENTRAL_TYPED_ADMISSION`, otherwise the decline. Its private `suppliesType` pre-check, `deviceCapabilityDecline`, the storage-only device decline, the `suppliedToken` path and `stageStorageDeviceRejection` are deleted (K1, K2).
   - **K3, option (a).** A host native region on a device that lacks the type's capability is admitted as a native region, and the census books it as SUPPLY (route `NATIVE_SUPPLY`). It never books it as a vendor `CENTRAL_TYPED_ADMISSION`. This is a planned route chosen before start, not a fallback after a throw.
   - **K4 is the only census-only outcome.** Every frame that swallows a defect inside the probe scope asks `kernelSpecCensusAbsorbsDefect()` (`CensusProbeScope.h`), which counts. A cell whose runtime ask advanced the count carries `runtimeThrew`.
   - **The metric is a test.** Each cell carries the runtime's class (`runtimeClass`). Per engine, the report prints `COVERAGE_RUNTIME_AGREEMENT <engine> <asked> <disagreeing> <threw>` and one `COVERAGE_RUNTIME_DISAGREEMENT` line per bad cell. `KernelLaneCoverageRuntimeInvariantTest#censusVerdictsAgreeWithRuntimeMemberAdmissionOnEveryEngine` requires every engine to have asked > 0, disagreeing == 0 and threw == 0. A throw counts as a disagreement, so the test also gates the D1 `EMISSION_DEFECT` burn-down. It is red until that backlog reaches 0.
   - **RESOLVED: whether a native region can be built is one question with one function.**
     - **The function.** `graph::admitSlotMemberOnLane` (`LaneSegmentAdmission.h`) runs `admitMemberOnLane`. For a member admitted as a native region, it then asks `nativeSlotRegionRejection(slot, bindsNativeRegionRandomGenerator)`, reading the lane's own trait. A rejection is a `CARRIED_REGION` decline.
     - **Planner callers.** The planner asks it of every slot it places: `admitLaneRange`, `kernelLaneSlotRejection` and `laneDispatchRuns` in `RowDispatchBackend.cpp`, plus the typed-verdict report in `NativeDynamicShapePlan_segments.cpp`. The inline two-step copies and `engineBindsNativeRegionRandomGenerator` are deleted.
     - **Census caller.** The census asks the same function of each cell's call slot (`bindCensusCallSlot`), built as follows:
       1. the row's probe slot (`buildKernelCoverageProbeSlot`);
       2. the cell's own identity and call arguments, which are the sample `dispatchSlot` was asked with;
       3. `resolveArgumentGatedRandomState()`, as every slot producer calls it.

       A rejection books the decline with `runtimeClass = DECLINED`, so `COVERAGE_RUNTIME_AGREEMENT` covers it.
     - **Reach today.** Only MLX declares `nativeRegions`, and MLX also binds the generator. So the unbound-generator branch has no lane to fire on. The reachable branches are an op the region cannot construct and control flow (`CONTROL` rows are `NATIVE_DEFERRED` before dispatch).
     - **Witness.** `KernelLaneCoverageRuntimeInvariantTest#mlxSuppliesStatefulRandomRowsAsNativeRegions`: MLX `random_poisson` FLOAT reads SUPPLY, and no MLX cell is declined for an unbound generator.
10. **Every oneDNN Graph comparison is one static exact builder (unit (ii), coordinator ruling 76cf1182, 2026-11-27).** The library's only comparison is `GreaterEqual`, and its answer on a NaN operand is the library's choice. The lane used to measure that answer at startup (`oneDnnComparisonFacts`) and list each comparison through whichever `GreaterEqual` form the probe found exact, each legal only as a Select condition and recorded in lane side tables. A measurement decided values (item 4), and admission and emission asked different questions (the select HALF / BFLOAT16 census cells were admitted and then failed emission on `CMP_NE` over a 16-bit predicate).
   - **The builder.** `oneDnnExactCompare` reads both operands' FLOAT32 words (item 5 halves, `oneDnnWordHalves`; BFLOAT16 / HALF widened exactly first, `oneDnnExactWiden`; lane constants keyed on the host). Keys `keyHigh = (h − 32768s)(1 − 2s)`, `keyLow = l(1 − 2s)`, ordered lexicographically, plus the item 5 NaN mark, give `geAB`, `geBA` and `ordered = (1 − nanA)(1 − nanB)`: GE = geAB·ordered, LE = geBA·ordered, GT = (1 − geBA)·ordered, LT = (1 − geAB)·ordered, EQ = geAB·geBA·ordered, NE = 1 − EQ; the result is `GreaterEqual(truth, 0.5)`. Every `GreaterEqual` compares two ordered integers, so each comparison is IEEE's on NaN, ±0, subnormals and ±inf on any build.
   - **Admission asks what emission does.** `admitOneDnnCompare` reads each operand's held type from the typed walk (`activeExprTypedWalkSlot`) and requires `oneDnnWordReadRejection` to pass. Readers: a Select condition or a declared output. A numeric NARROW to BOOL is `CMP_NE(x, 0)`; a boolean NARROW to a float is `Select(b, 1, 0)` (`tokenNarrow`). BOOL-input comparisons and exact AND / OR / NOT (a·b, a + b − a·b, 1 − a over {0,1} keys, then GE 0.5) are unit (iii), ruled in (coordinator 844f498b): ADR-0201 supersedes the ADR-0184 "no vendor logical op" decline wherever an exact composition exists.
   - **Unit (iii): BOOL operands and the logical ops (ADR-0184 amendment).** ADR-0184's decline of every logical op ("op::kind has no LogicalAnd, LogicalOr or LogicalNot, so no op reads two booleans") is superseded on oneDNN Graph: a missing vendor op is not a decline where an exact composition over listed ops exists.
     - A BOOL operand of a comparison is its number, `Select(b, 1, 0)` (`oneDnnBooleanAsNumber`), compared through the same word keys. The census's select cells over a BOOL condition (`CMP_NE` of the raw predicate) and the runtime now give the same answer instead of failing closed on "a BOOL value has none".
     - AND / OR / NOT (`kexprLogical`) read {0,1} keys: a boolean's `Select(b, 1, 0)`, or a number's `CMP_NE(x, 0)` (native's truthiness, NaN true). A raw truthy float is never a key. AND = a·b, OR = a + b − a·b, NOT = 1 − a, each exact on {0,1}, then `GreaterEqual(truth, 0.5)`.
     - Readers: a boolean may also be an operand of a comparison, AND, OR, NOT or TRUTH (`oneDnnReadsBooleanOperands`).
     - A BOOL source WIDENs as `Select(b, 1, 0)` (`tokenWiden`; `covers(WIDEN)` lists BOOL).
     - Witnesses (nd4j-native): `OneDnnGraphKernelExprLaneParityTest#booleanLogicStoresNativeBooleanBytes*` (truth tables and BOOL-input comparisons, raw BOOL bytes) and the LOGIC_AND / LOGIC_OR / LOGIC_NOT listed cells.
   - **Composition vs host libm (coordinator ruling 909f814a, 2026-11-27).** Once (ii) admitted comparisons, the oneDNN lane admitted the transcendental compositions that reach them, and their 0.0 declarations (`exprCompositionEntry`, KernelExprMath.cpp) met native's host libm for the first time on a CPU lane (the reference and CPU-MLIR lanes call libm; OpenVINO maps vendor ops). A composition that is a different algorithm from native's libm function cannot claim 0.0. It carries ADR-0141's `kNotSignificantUlpWide` designation, as COS / EXP / ERF / ERFC do. This is a parity tolerance, not an admission decision (item 4 holds). Each change names the algorithm on both sides (glibc 2.35 `sysdeps/ieee754/flt-32`):
     - ATAN: FreeBSD-msun 5-coefficient atanf table (`kAtanEvenF32` / `kAtanOddF32`) vs `s_atanf.c`'s 11-term fdlibm `aT[]`. Measured: `admissionDecidedRowMatchesNativeEitherWay[5]`, 4 / 1000 at 1 ulp.
     - COSH: h + 0.25/h over `EXP_SCALED` (Cody-Waite `expCore`) vs `e_coshf.c`'s expm1f / 0.5 t + 0.5 / t over its own expf. Measured: `[13]`, 18 / 1000 at 1 ulp.
     - SINH: a degree-13 odd polynomial and h − 0.25/h over `EXP_SCALED` vs `e_sinhf.c`'s fdlibm expm1f forms.
     - ASIN / ACOS: atan(x / sqrt((1−x)(1+x))) and 2 atan(sqrt((1−x)/(1+x))) over the ATAN composition vs `e_asinf.c` / `e_acosf.c`'s pS / qS rational forms.
     - ATAN2: `e_atan2f.c`'s quadrant folds over the ATAN composition vs `e_atan2f.c` over `__atanf` (the 11-term table).
     - TAN, ASINH, ACOSH, ATANH, TANH and EXPM1 keep 0.0 until a comparison shows a different algorithm.
   - **Deleted:** the probe and its forms; the `negatedConditions`, `nanCompletedConditions` and `equalityConditions` side tables; `oneDnnGreaterEqualTrueOnNan`; `oneDnnLogPlainGreaterEqual`. The `exp` / `log` NaN restoration and the exact narrowing's NaN patch read the word (`oneDnnSelectOnNan`); the composed log's positive gate is the builder (a denormals-are-zero `GreaterEqual` misreads a subnormal). `BELOW` expands through `admitBelow`.
   - **Cost.** About 60 unfused vendor ops per tensor-tensor comparison; accepted, because a value decided by a startup measurement is not (item 4).
   - **Witnesses (nd4j-native):** `OneDnnGraphKernelExprLaneParityTest#comparisonStoresNativeBooleanBytes*`; `KernelSpecLaneRowParityTest#oneDnnComparisonCensusCellsMatchNative*`; `DelegationVendorOpListTest`.
11. **One type authority; consumers never re-derive a type (coordinator, 2026-11-27, from the k13d witness batch proc-565).** Dtype support is the central machinery: native kernels for every `DECLARE_TYPES` dtype, widen-only VALUE-input promotion (`OpDescriptor::valueInputComputeType`, `ValueInputDtypeGuard`), the typed call graph (`rowGraphForCall`), and the typed plan (`typeExprWalk` / RowTyping, ADR-0200 7.1). A dtype defect is a consumer that computed a type itself instead of reading that authority; the fix routes it through the authority, never a lane-local dtype special case or decline. Two found in proc-565:
   - `describeRowGraph` restated `rowGraphForCall` but cast converted inputs to output 0's type while deciding *which* inputs convert against the widen-only compute type. When the join was wider than output 0, an input of output 0's type got a no-op cast and `describeConvertedRowCall` re-entered itself with the same slot until the JNI thread's stack overflowed (`log_softmax_bp`, oneDNN delegation sample). `describeRowGraph` now lowers `rowGraphForCall`'s graph; the duplicate is deleted.
   - `KernelExprEmitter` ordered an unscoped `CMP_*` by the walk's ambient type although the typed plan held its operands INT64 (`restateSliceWindow`'s position compares inside a FLOAT row), so CPU-MLIR emitted `arith.cmpf` on i64 and the registration probe failed the whole CPU-MLIR provider (643 tests). An unscoped comparison now orders in the integer type the plan reads its operands in (draft `adc177f3-unscoped-comparison-orders-in-th`).
   - A cell a vendor cannot run at a dtype (OpenVINO's CPU plugin at f64) stays `NOT_ADMITTED` and runs the native kernel in AUTO; its test asserts AUTO parity with native, never an `assumeTrue` skip (Decision 5) and never a lane-local emulation.
   - The one cell the vendor *does* run at f64 is admitted, keyed by (Convert, HALF → DOUBLE) on x86_64. A CAST pair's binding names its conversion's source (`LaneTypes::conversionSource`, set by `dispatchLaneTypes` / `castPairTypes`). OpenVINO's `bindTypes` admits DOUBLE compute for that source alone. Its emission is one held Convert f16 → f64 plus the HALF NaN pin on limbs and `StorageSelectOp`, with no 8-byte Eltwise. The plugin's x86_64 `ConvertPrecision<std::tuple<ov::float16, dst_t>>` widens without the clamp its generic path applies. Every integer source into DOUBLE is admitted on the same key. Its emission is one held Convert on the plugin's generic `ConvertPrecision`: with an f64 interim, `Range<src_t>` of an integral source never narrows, so the value is `static_cast<double>(src)`. That is exact up to 32 bits; for INT64 / UINT64 it is the one round-to-nearest-even of native's INTEGER_TO_FLOAT. UINT32 enters through its held UINT64 words (`StorageWordsOp`), because the precision pass re-types an in-island u32 node to i32 bits. Its former f32 hi/lo arithmetic rounded past 2^24, and it now serves only the 32-bit-and-narrower float targets. BOOL → DOUBLE is the same held Convert. A boolean Parameter keeps its type into it, and an in-island truth is re-typed to u8, so the plugin reads one byte holding 0 or 1 and produces native's FROM_BOOL 0.0 / 1.0. FLOAT32 / BFLOAT16 → DOUBLE (±inf → ±FLT_MAX) and every non-x86_64 build keep the decline (there HALF ±inf → ±65504, and the integer executor is unread). Witness: `OpenVinoDoubleConversionSpecialValueTest`, every source → DOUBLE in its admitted branch (INT64 extremes, 2^53 ± 1 and its ties, UINT32 / UINT64 past their signed halves, BOOL).
   - Decision 3.3's `KernelPrimitiveConformanceTest` covers each primitive at every operand dtype the typed plan can hold it in (e.g. an INT64 position compare inside a FLOAT row), not only the row's T.

Sequencing (user ruling 2026-11-27: this ADR is a priority, to cut the maintenance burden): D1 runs NOW, in parallel with the k13 fix loop, on files disjoint from in-flight k13 drafts. A k13 red whose root is a decline gate is fixed as a D1/D2 deletion, never as a new gate; the first was `platformHelperRejection`, retired in Decision 4 item 4. DWU-1.3 shares `OneDnnGraphBackend.cpp`/`OneDnnGraphKernelExprLane.cpp` with the open oneDNN k13 items, so it runs after them with the same owner. D2 opens at ADR-0200 HW-2; DHW-1 merges into HW-2 and DHW-2 into HW-3.

---

## Implementation Plan (Agent Work-Unit Ledger)

Coordinates directly with **ADR-0200** and follows **ADR-0195** (*scheduled header windows + disjoint-file working rounds*). Header windows `DHW-1` and `DHW-2` can be merged into ADR-0200's `HW-2` and `HW-3` if executed in the same campaign to avoid extra full rebuilds.

**Mandatory rules for every agent executing any unit below:**
- Never narrow `DECLARE_TYPES` or dtype masks; always widen or fix primitive lowering.
- Never force `GraphExecutionMode.SLOT_BY_SLOT`, disable DSP, or clear DSP plan cache mid-inference.
- Never run `ccache -C`, `git checkout <file>`, `git reset --hard`, `git stash`, or `make`.
- Syntax-check every backend that compiles a touched file (`cpu`, `cuda`, `vulkan`, `levelzero`, `tpu`, `cuda-cudnn`, `zluda-miopen`, `cpu-selective` per `.kompile/lsp-check.json`).
- Worker agents draft only: no builds, no test runs, no sub-agents. The coordinator applies accepted drafts in one batch, serializes every build (`tools/agent-workflow/native_build.sh`, then `pt_test_compile.sh`) and test lane (`run_test_batch.sh`, delta tests only, `-Dbackend.artifactId` set), and follows the build order `cpu` → `cuda` → `vulkan` → `levelzero`.
- Hand-off report states: census delta (rows/cells admitted per engine), `EMISSION_DEFECT` count, parity test results, and any cache-identity bump.

---

### Phase D1: Burn Down `EMISSION_DEFECT` to Zero & Strip Residual Vendor Domain Declines

**Goal:** Eliminate every real backend lowering defect currently masked by `EmissionProbe`, and finish the 2026-11-25 removal of pre-call `VendorDomainAdmission` / `FusionHazards` declines. **No header window needed.**

#### Working Round D1 (Parallelizable — 3 agents, disjoint files)

- **Unit `DWU-1.1`: Fix all `EMISSION_DEFECT` cells across all lanes (audit-to-zero)**
  - **Files:** Per-lane emitter `.cpp`/`.cu`/`.h` files (`CpuKernelExprLane.cpp`, `TritonKernelExprLane.cpp`, `NvrtcKernelExprLane.h`, `PtxKernelExprLane.h`, `VulkanOpLowerings.cpp`, `OpenVinoKernelExprLane.cpp`, `OneDnnGraphKernelExprLane.cpp`, `MlxKernelExprLane.cpp`, `StableHloKernelExprEmitter.cpp`) — strictly fixing primitive codegen bugs surfaced by `EMISSION_DEFECT` census entries.
  - **Scope:** Run the census `EMISSION_DEFECT` query on `cpu`, `cuda`, `vulkan`, `levelzero`; root-cause and fix every primitive lowering bug so `EMISSION_DEFECT == 0` on every registered lane. Add a regression case in `KernelPrimitiveConformanceTest` for each fixed primitive bug.
  - **Done when:** `EMISSION_DEFECT == 0` across `cpu`, `cuda`, `vulkan`, `levelzero`; `KernelPrimitiveConformanceTest` green.

- **Unit `DWU-1.2`: Delete residual `VendorDomainAdmission.h` & `FusionHazards.h` pre-call declines**
  - **Files:** `libnd4j/include/ops/declarable/platform/mkldnn/onednnPrimitives.cpp`, `onednnOps.cpp`, `armcompute/aclPrimitives.cpp`, `accelerate/acceleratePrimitives.cpp`, `accelerate/comparison.cpp`, `libnd4j/include/ops/declarable/platform/VendorDomainAdmission.h`, `libnd4j/include/graph/kernelspec/FusionHazards.h`, `impl/FusionHazards.cpp`.
  - **Scope:**
    - Remove all ~35 `vendordomain::*` scalar/NaN/domain admission declines in `onednnPrimitives.cpp`, `aclPrimitives.cpp`, and `acceleratePrimitives.cpp`.
    - Move `packedOperandsDisjoint` / `packedOperandsDisjointOrIdentical` (pure buffer-alias safety, not numeric domain scans) into `DelegationBackend.h` and delete `VendorDomainAdmission.h`.
    - Remove `vendorPickAdmittedForFiniteInputs` and `orderedPickBindingRejection` admission declines from `FusionHazards.h` (retain only pure metadata if needed by parity tolerance selection).
  - **Witness / Tests:** `DerivedDelegationHelperParityTest`, `OneDnnHelperParityTest`, `AclDerivedDelegationParityTest`, `AccelerateDerivedDelegationParityTest`, `DelegationValueSweepTest` (every delegated op hits declared parity bounds vs. native).

- **Unit `DWU-1.3`: Remove `OneDnnGraphKernelExprLane` startup NaN probe & host repair pass**
  - **Files:** `libnd4j/include/graph/cpu/OneDnnGraphKernelExprLane.cpp`, `OneDnnGraphBackend.cpp`.
  - **Scope:**
    - **Removed by DWU-1.3:** the `oneDnnReduceMaxMinFacts()` startup micro-benchmark probe and the host-side `ReduceMax`/`ReduceMin` repair pass (with `oneDnnNanTestAvailable` and `oneDnnFirstNanExtreme`).
    - **Resolved by an exact composition, not by exclusion:** `INC-513fe7ccf87b`'s NaN-first bit contract holds on oneDNN Graph through the in-lane integer-key composition (Decision 7 item 5). `ReduceMax`/`ReduceMin` therefore stay on the op list, with `FIRST_NAN_EXACT` declared statically, no host sync and no second pass. Excluding them would have narrowed the lane, failing softmax/attention closed on a complete-lowering lane.
  - **Witness / Tests:** `OnednnBlockersDelegationParityTest`, `OneDnnGraphKernelExprLaneParityTest`, `DelegationLaneRuntimeContractTest`.

---

### Phase D2: Simplify `admitSlot` / `admitDispatch` — Retire `EmissionProbe`, `SUPPLY`, and Carrier-Rounding Proofs

**Goal:** Collapse the 10-gate gauntlet in `RowDispatchTemplates.h` down to pure compositional primitive admission (Decision 1), removing `EmissionProbe`, `SUPPLY`, and `operandStorageRejection` carrier proofs.

#### Header Window `DHW-1` (Can piggyback on ADR-0200 `HW-2`; 1 agent)
- **Files:**
  - `libnd4j/include/graph/kernelspec/RouteVerdict.h`
  - `libnd4j/include/graph/kernelspec/RowDispatchTemplates.h`
  - `libnd4j/include/graph/kernelspec/EmissionProbe.h` (delete after moving any test-only dry-run helper to `graph/reference/`)
  - `libnd4j/include/graph/kernelspec/KernelLaneTables.h`
  - `libnd4j/include/graph/dispatch/KernelLaneCoverage.h`
- **Changes:**
  1. Collapse `RouteOutcome` to `{ADMIT, NOT_ADMITTED}` and `RouteCause` from **35 → 5** (`NONE`, `NO_SPEC`, `MISSING_PRIMITIVE`, `UNMAPPED_VENDOR_OP`, `RUNTIME_HAZARD`).
  2. Remove `probeRowEmission` call from `admitSlot` (`RowDispatchTemplates.h:3531`); an admitted cell that fails real emission throws loudly.
  3. Remove `SUPPLY` reclassification (`unheldOperandSupply`, `TensorTokenMode::SUPPLY`, `LaneCoverageVerdict::SUPPLY`).
  4. Simplify `operandStorageRejection` (`RowDispatchTemplates.h:5098-5153`) to check only `holdsInput`/`holdsOutput` (deleting `LANE_ROUNDING_HELD_WIDE`, `boundedInputCarrier`, `boundedOutputCarrier`, `roundedOutputCarrier`).
  5. Remove `CoverageCheckpoint` (11 values) from `KernelLaneCoverage.h`.

#### Working Round D2 (Parallelizable — 3 agents, disjoint files)

- **Unit `DWU-2.1`: Clean up per-lane `probeEmission` hooks, probe LRU caches, and `.supply(...)` declarations**
  - **Files:** `libnd4j/include/graph/cpu/{Cpu,OneDnnGraph,OpenVino,Mlx,Acl,Nnapi}KernelExprLane.cpp`, `libnd4j/include/graph/gpu/{TritonKernelExprLane.cpp,JitSimtLane.h}`, `libnd4j/include/graph/vulkan/VulkanOpLowerings.cpp`, `libnd4j/include/graph/tpu/StableHloKernelExprEmitter.cpp`, `libnd4j/include/graph/dispatch/impl/RowDispatchBackend.cpp`.
  - **Scope:**
    - Delete per-lane `probeEmission` implementations and `ProbeCompileVerdicts` LRU cache (`OpenVinoKernelExprLane.cpp:9386`).
    - Replace all `.supply(...)` table entries with clean `.reject(...)` (`NOT_ADMITTED` → `MISSING_PRIMITIVE`), letting the segment planner partition native slots cleanly without a `SUPPLY` admission state.
    - Simplify `RowDispatchBackend.cpp` (`admitLaneRange`, `nativeSlotRegionRejection`, `bindsNativeRegionRandomGenerator`).
  - **Witness / Tests:** `KernelSpecCatalogConsistencyTest`, `KernelSpecLaneTableCoherenceTest`, `KernelLaneCoverageRuntimeInvariantTest`, `KernelPrimitiveConformanceTest`.

- **Unit `DWU-2.2`: Trim `RowDispatchSelect.cpp` ad-hoc `decline(d, ...)` sites**
  - **Files:** `libnd4j/include/graph/kernelspec/impl/RowDispatchSelect.cpp`, `libnd4j/include/graph/kernelspec/impl/RowDispatch.cpp`.
  - **Scope:**
    - Audit all 190 `decline(d, ...)` calls in `RowDispatchSelect.cpp`.
    - Eliminate artificial declines where the op already has a valid `KernelSpec` / `RowGraph` (e.g., after ADR-0200 `WU-1.1..1.4` and `WU-2.1..2.3`), leaving only genuine invalid-call / arity-mismatch / uncomposed `NO_SPEC` exits.
    - Bump lowering/plan cache identity (ADR-0200 Invariant 6) for rows whose admission changed.
  - **Witness / Tests:** `KernelSpecLaneRowParityTest` (`--delta` on newly admitted rows), `RangeShapeTableWitnessTest`.

- **Unit `DWU-2.3`: Slim `KernelLaneCoverage.cpp` (349 KB → row-level reporter, zero prose scraping)**
  - **Files:** `libnd4j/include/graph/dispatch/impl/KernelLaneCoverage.cpp`, `libnd4j/include/graph/dispatch/impl/KernelSpecConsistency.cpp`, `libnd4j/include/graph/kernelspec/impl/DelegationVendorOpList.cpp`, `tools/coverage/op_coverage.py`.
  - **Scope:**
    - Delete `classifyLaneCoverageCause` prose-scraping logic (`" rejects "`, `" composes "`, `" supplies "`, `" cannot emit "`, `"dtype"`).
    - Emit row-level coverage (`IMPLEMENTED` vs `NATIVE`) per backend + compact `(lane, primitive, dtype)` gap summary — retiring the 36,000-cell `(lane × row × dtype)` decline matrix.
    - Keep `noCatalogEntryIsBackendOnly` and zero census-vs-runtime disagreement checks intact (ADR-0200 Decision 7.3).
  - **Witness / Tests:** `KernelLaneCoverageTest`, `KernelSpecCatalogConsistencyTest`, `DelegationVendorOpListTest`.

---

### Phase D3: Rewrite Decline-Asserting Tests into Positive Parity Tests

**Goal:** Eliminate reverse whack-a-mole across the 77 test files in `platform-tests` so improving backend coverage never breaks tests. **Java-only round — no native rebuild.**

#### Working Round D3 (Parallelizable — 3 agents, disjoint test packages)

- **Unit `DWU-3.1`: Convert oneDNN Graph & OpenVINO decline-asserting tests to positive parity tests**
  - **Files:**
    - `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/OneDnnGraphKernelExprLaneParityTest.java`
    - `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/OneDnnGraphStorageOnlyCopyDeclineTest.java` (retire → fold parity case into `OneDnnGraphKernelExprLaneParityTest`)
    - `platform-tests/src/test/java/org/nd4j/autodiff/samediff/dsp/DspOpenVinoAccuracyTest.java`
    - `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/OpenVinoIntegerBoolReductionParityTest.java`
  - **Scope:**
    - Remove `Tier.DECLINED` enum pinning and `matmul*IsDeclinedByTheLane` / `test*DeclinedNatively` assertions that fail when a lane adds support.
    - Replace with positive parity tests: run each op under `AUTO` (and under the backend where it is on the vendor op list) and assert exact/bounded parity with native.
  - **Witness / Tests:** `OneDnnGraphKernelExprLaneParityTest`, `DspOpenVinoAccuracyTest`, `OpenVinoIntegerBoolReductionParityTest` on `-Dbackend.artifactId=nd4j-native`.

- **Unit `DWU-3.2`: Retire prose-matching delegation decline tests & update coverage gate tests**
  - **Files:**
    - `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/linalg/mixed/DelegationDeclineAttributionTest.java` (delete)
    - `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/KernelLaneCoverageTest.java`
    - `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/KernelSpecLaneRowParityTest.java`
    - `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/LaneUnderTest.java`
    - `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/CentralRowGapKernelSpecLaneParityTest.java`
  - **Scope:**
    - Update `KernelLaneCoverageTest` and `KernelSpecLaneRowParityTest` to consume the new binary `ADMIT` / `NOT_ADMITTED` + row-level coverage format (no `SUPPLY` branch, no decline-cause buckets).
    - Delete `DelegationDeclineAttributionTest` (prose attribution no longer exists).
  - **Witness / Tests:** `KernelLaneCoverageTest`, `KernelSpecLaneRowParityTest` (`--delta`), `KernelSpecCatalogConsistencyTest`, `DelegationVendorOpListTest`.

- **Unit `DWU-3.3`: Sweep remaining ~65 test files referencing `DECLINED`/`SUPPLY`/`TYPED_LIMITS`**
  - **Files:** Remaining files from the 77-file inventory in `platform-tests/src/test/java/` (including `KernelPrimitiveConformanceTest`, `DerivedDelegationHelperParityTest`, `CudnnDerivedDelegationParityTest`, `AclDerivedDelegationParityTest`, `AccelerateDerivedDelegationParityTest`, `BlockDecodeKernelSpecLaneParityTest`, `DeviceBlockAttentionLoweringTest`, etc.).
  - **Scope:**
    - Remove any remaining `SUPPLY` or prose-decline expectations.
    - Preserve all true invalid-input runtime guard tests (`IndexCheckGuardLaneParityTest`, `VulkanMatrixBandPartRuntimeGuardTest`, `DspHostShapedExtentKeyTest`).
    - Document every modified/retired test case in the hand-off report (ADR-0200 Invariant 7: zero parity cases lost).
  - **Witness / Tests:** `pt_test_compile.sh` + targeted `run_test_batch.sh` across `cpu`, `cuda`, `vulkan`.

---

### Phase D4: Final Cleanup Header Window (`DHW-2`)

**Goal:** Remove any dead headers, deprecated compatibility shims, and ADR-0167 per-op `"mapped"`/`"translated"` decline rules rendered obsolete once canonical pre-expansion matching (ADR-0200 `WU-4.1`) lands.

#### Header Window `DHW-2` (Can piggyback on ADR-0200 `HW-3`; 1 agent)
- **Files:** `RowDispatch.h`, `RowDispatchTemplates.h`, `RoutingPolicySegmentHelpers.h`, `KernelSpecConsistency.h`, delete `CensusProbeScope.h` if unused.
- **Verification:** `lsp action=check` across all backends in `.kompile/lsp-check.json`; full per-backend build (`cpu` → `cuda` → `vulkan` → `levelzero`); run `KernelSpecCatalogConsistencyTest`, `KernelSpecLaneTableCoherenceTest`, `KernelLaneCoverageTest`, `KernelPrimitiveConformanceTest`, `DerivedDelegationHelperParityTest`, and `/regress` + `/bench --tokens 250`.

---

## Dependency Graph

```
ADR-0200 Phase 0 (WU-0.1 RowTyping + WU-0.3 One admission entry point)
  │
  ├── DWU-1.1 (Burn down EMISSION_DEFECT == 0 across all lanes)
  ├── DWU-1.2 (Delete residual VendorDomainAdmission.h & FusionHazards declines)
  └── DWU-1.3 (Remove oneDNN Graph startup NaN probe & host repair pass)
        │
        ▼
      DHW-1 (Mergeable with ADR-0200 HW-2: RouteOutcome binary, RouteCause 35->5,
             remove probeRowEmission from admitSlot, retire SUPPLY & carrier proofs)
        │
        ├── DWU-2.1 (Strip per-lane probeEmission / probe caches / .supply())
        ├── DWU-2.2 (Trim RowDispatchSelect.cpp 190 decline() sites)
        └── DWU-2.3 (Slim KernelLaneCoverage.cpp 349 KB; row-level report, zero prose scraping)
              │
              ├── DWU-3.1 (Rewrite oneDNN/OpenVINO decline tests -> positive parity)
              ├── DWU-3.2 (Delete DelegationDeclineAttributionTest; update coverage/parity harness)
              └── DWU-3.3 (Sweep remaining ~65 test files for SUPPLY/decline assumptions)
                    │
                    ▼
                  DHW-2 (Mergeable with ADR-0200 HW-3: final header/shim cleanup)
```

---

## Acceptance Metrics (Definition of Done)

| Metric | Baseline (2026-11-27) | Target after ADR-0201 |
|---|---|---|
| Admission gates per slot (`dispatchSlot` → `admitSlot` → vendor) | 10 separate gates | **3** (native `DECLARE_TYPES`, compositional primitive/vendor-table closure, hard runtime hazards) |
| `RouteOutcome` values (`RouteVerdict.h`) | 3 (`ADMIT`, `SUPPLY`, `DECLINE`) | **2** (`ADMIT`, `NOT_ADMITTED`) |
| `RouteCause` enum count (`RouteVerdict.h`) | 35 | **5** (`NONE`, `NO_SPEC`, `MISSING_PRIMITIVE`, `UNMAPPED_VENDOR_OP`, `RUNTIME_HAZARD`) |
| `CoverageCheckpoint` enum count (`KernelLaneCoverage.h`) | 11 | **0** (deleted) |
| Prose-scraping cause classifiers (`KernelLaneCoverage.cpp`) | 349 KB with string matching (`" rejects "`, `"dtype"`, ...) | **0** (structured `RouteCause` only; row-level coverage) |
| Runtime `EmissionProbe` catch-to-decline (`EmissionProbe.h`) | Active in production `admitSlot` + per-lane LRU caches | **0** in production (strictly primitive conformance tests; `EMISSION_DEFECT == 0`) |
| Residual `vendordomain::*` numeric domain calls (`platform/`) | ~45 call sites across `mkldnn`, `armcompute`, `accelerate` | **0** (`VendorDomainAdmission.h` deleted) |
| Tests asserting valid ops/dtypes *must* decline (`platform-tests`) | 77 files referencing declines (incl. ~35-op `Tier.DECLINED` & prose checks) | **0** decline-pinning tests (all converted to positive parity tests) |
| Census cells disagreeing with the runtime member admission, or whose runtime answer threw (`COVERAGE_RUNTIME_AGREEMENT`, per engine; Decision 7.9) | not measured (K1-K5; k13c: 160 `EMISSION_DEFECT` cells) | **0** disagreeing and **0** threw on every engine |

---

## Consequences

- **Positive:** Acceptance becomes purely compositional — fixing or widening a primitive automatically admits every `RowGraph` and `KernelSpec` built from it with zero decline-table edits, zero prose-classifier updates, and zero broken decline-asserting tests. Production admission becomes O(primitives) with no throwaway IR codegen or per-call host element scans. Backend codegen bugs surface loudly instead of hiding behind `EMISSION_DEFECT` declines.
- **Risks & Mitigations:**
  - *Hidden lowering bugs surfacing once `EmissionProbe` is removed:* Mitigated by `DWU-1.1` burning `EMISSION_DEFECT` down to **0** across all lanes *before* `DHW-1` removes the runtime probe, plus locking every fix in `KernelPrimitiveConformanceTest`.
  - *Silent accuracy regressions when removing `VendorDomainAdmission.h` / host NaN repair:* Mitigated by `DWU-1.2` and `DWU-1.3` verifying every affected op against `DelegationValueSweepTest`, `DerivedDelegationHelperParityTest`, and `INC-513fe7ccf87b` NaN-first contracts (omitting non-compliant ops from the vendor op list cleanly rather than keeping host scans).
  - *Header rebuild churn:* Mitigated by aligning `DHW-1` and `DHW-2` with ADR-0200's scheduled header windows `HW-2` and `HW-3`.

---

## Deletion log

- 2026-11-27: removed `StaticKvCacheDecodeLoop` (samediff-llm), which AGENTS.md bans and nothing in production called; the four `ND4JSystemProperties` keys only it read (`nd4j.decode.memoryDiag`, `nd4j.dsp.noPadded`, `vlm.benchmark.decodePhaseLogging`, `vlm.benchmark.decodeDiagnostics`); `TestFreshAllocOldDecoder`; and the four old-decoder and old-vs-new parity methods of `TestGenerationPipelineBenchmarkInputPipeline` (its five probe methods now run on `GenerationPipeline`). Also removed the unreferenced `RRWLock` and its only-implemented `Lock` interface (nd4j-cuda-backend-common `jita/allocator/concurrency`). The AGENTS.md ban row for `StaticKvCacheDecodeLoop` stays.
- 2026-11-27: the bounded-carrier half of `operandStorageRejection` was removed: `holdsBoundedInput`/`holdsBoundedOutput` and their carrier lookups, `boundedOperandRejection`, `boundedOutputRejection`, `integerCarrierRange` and `reduceMapIsZeroOneIndicator`. No lane declared a bounded carrier, so it decided no cell and no decline text changed. `broadcastOutputRejection` moved out of the per-lane `admitDispatch` into one slot-level check in `dispatchSlot`/`dispatchRowGraph`: a broadcast output view describes no program, so every lane declines it as `NO_PROGRAM`. The JIT execute-time backstop stays. Witness: `KernelSpecLaneRowParityTest#broadcastOutputViewIsRefusedAtTheSlot`.
- 2026-11-27 (gate 4): removed the three runtime declines "the lane declares API mappings but has no generic emitMappedCall hook" (`RowDispatchTemplates.h`: separable-convolution part, matmul part, `admitSlot` whole row). The `KernelLane<Lane>` constructor now rejects, at registration, any non-empty mapping list on a Lane type without `HasMappedProgramCall` (Decision 7.6). Every lane that registers mappings (ACL and its metadata twin, NNAPI and its metadata twin, MLX, oneDNN Graph, OpenVINO, StableHLO) has the hook, so no admitted cell changes. `mappedCall` and the ADR-0167 `nd4j.dsp.opLaneRoute` route decision stay: the first is the route choice emission shares, the second a user-facing policy.
- 2026-11-27 (item 11): `describeRowGraph`'s private restatement of the call's typed graph (DTYPE binding, converted-input set, input casts to output 0's type) was removed; it lowers `rowGraphForCall`'s graph.
