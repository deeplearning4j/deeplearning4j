# ADR 0168: Central dispatch graph

## Status

Accepted (2026-11-10); Phase 0 landed, Phase 1 in progress. Builds on ADR-0116 / ADR-0141 (kernel
expression DSL, one meta emitter), ADR-0151 (coverage reporting), ADR-0155 / ADR-0159 (derived
delegation), ADR-0163 (eager helper-engine selection) and ADR-0167 (per-op routing policy). It
replaces none of them; it gives their decisions one shared vocabulary.

## Context

An op is realized by one of several routes: the artifact's native kernel, a lane's translated
primitive program, a mapped vendor API (`ProgramApiMapping` `TRANSLATE`), a delegated vendor ABI
(`DELEGATE`), or a native-slot supply inside a lane's segment. The choice is made at three
independent levels (eager helper dispatch, DSP graph lane per segment, in-lane realization), and
each level has its own identity key, its own way of saying "no", and its own caching.

The 2026-11-10 audit (`/tmp/dispatch-audit-A-primitive-vocabulary.md`,
`/tmp/dispatch-audit-B-delegation-routing.md`, `/tmp/dispatch-audit-C-dispatch-graph-model.md`)
found that no single structure describes this, and that the pieces disagree:

1. **Outcomes are prose.** `row_dispatch::admitSlot<Lane>` and every function under it return
   `std::string` (empty means admitted). Whether a declined member runs as a native slot region is
   decided by `suppliedTokenOf` (`RowDispatchTemplates.h`) searching the admission text for
   sentinel substrings. `classifyLaneCoverageCause` and the census cell builder
   (`KernelLaneCoverage.cpp`) derive cause codes the same way: `find(" rejects ")`,
   `find(" cannot emit ")`, a lower-cased search for `"dtype"`, suffix comparison against
   `DeviceProfile::lacks` text, and equality against five whole vendor sentences. The coverage
   tools under `tools/coverage` then parse those cause strings again with regular expressions.
   Rewording one message changes segmentation or a coverage number.
2. **Identity has two namespaces and four dtype derivations.** Routing rules use
   `declarable/<name>` at the eager and graph-lane levels and the KernelSpec row name in-lane.
   The census, the eager level, the graph-lane level and the in-lane level each derive the dtype
   cell differently. A rule written in the wrong namespace is a silent no-op.
3. **Mutable routing inputs are not in the cache keys.** Only `RoutingPolicy` has a generation,
   and only `NativePlanCache::Key` reads it. Numerics permissions (approximate transcendentals,
   TF32, FMA), helper configuration, Triton compile scope and vendor availability are in no plan,
   segment, artifact or census key.
4. **There is no cost model.** Graph-lane order is a stable sort over hard-coded priority
   integers with exact ties; `GraphBackendCostModel::rankForAuto` is a no-op; in-lane mapping
   resolution takes the first registered mapping that resolves, with no ambiguity check.
5. **Nothing answers "which routes exist for this op, which is chosen, and why not the others".**
   The census covers lanes only, is cached without regard to policy or numerics state, and the
   eager level discards its rejection causes.
6. **The vocabulary has gaps.** Constants are `double` only (`ExprNode::f`), so a 64-bit integer
   literal cannot be written and a row loses a dtype cell when a constant does not fit; the
   primitive counts are anchored by hand to the last enumerator; and three tensor-level
   constructs are missing (a store at a computed index, a loop with a data-dependent trip count,
   a keyed fold), which is what keeps the segment ops, pivoting linear algebra, sparse formats
   and histogram/NMS families without a central program.
7. **385 declarable ops have no row at all**, so the census reports them as missing rather than
   as a routing decision. Their cell counts (4,117 op × dtype cells) are invisible to the
   remaining-work numbers, and backprop rows are hand-written one at a time although most are a
   function of their forward row.
8. **One registration file, one author.** Every KernelSpec row lives in the 474 KB
   `KernelSpecOpTable.cpp`, so two people cannot add rows in parallel.

## Decision

Introduce one centrally owned dispatch graph. Its nodes are dispatch cells; its edges are routes,
each carrying a typed verdict. Every level consults it rather than re-deriving its own answer.
The work is staged so the tree compiles and behaves identically after every phase until a phase
explicitly switches authority.

### 1. `RouteVerdict`: the typed outcome (Phases 0-2)

`graph/kernelspec/RouteVerdict.h` (a leaf header) defines:

- `RouteOutcome { ADMIT, SUPPLY, DECLINE }`.
- `RouteCause`: one closed enumeration of why a route was supplied or declined (primitive
  rejected, primitive unreachable through a composition, device capability missing, dtype domain,
  compute-type gate, lane-table conversion, carried region, emission defect, probe missing, no
  program, library limit, routing policy, numerics permission, profitability, ...).
  `UNCLASSIFIED` marks prose that no typed producer has claimed yet.
- `RoutePrimitive { kind, ordinal }` naming the ExprOp, TensorOp or REDUCE monoid involved,
  without including their headers.
- `RouteVerdict { outcome, cause, primitive, capability, token, text }`. `text` is the rendered
  explanation and stays byte-identical to today's wording while the migration runs.

Rules:

- Every producer fills the enumeration at the point where it knows the fact. A consumer never
  searches `text`.
- A plain string converts to `DECLINE / UNCLASSIFIED` (empty converts to `ADMIT`), so a lane
  predicate that only has prose keeps compiling and is honestly labelled.
- Context is added with `within(prefix)` / `because(suffix)`, which keep the typed fields.
- `text()` is for final sinks only: logs, exception messages, JSON. It is never the input of
  another admission answer.

Migration:

- **Phase 0.** The header, with implicit conversion to `std::string` so that changing one
  function's return type never breaks a caller.
- **Phase 1a.** Typed producers and typed carriage along the spine: `ExprLaneTable::legality`,
  the supply helpers (`admissionSuppliesComputeType` -- named `admissionSuppliesPrecision` when
  this phase landed; see the 2026-11-13 note at the end -- `orderedPickSupplyReason`,
  `TensorLaneTable::supplyReason`, `conversionRejection`, `wholeContractExpansionReason`, the
  association and monoid supplies), the prefix-tagged declines (`kDtypeDomainDeclinePrefix`,
  `kCentralComputeTypePrefix`, `kLaneComputeTypeGatePrefix`, `kLaneRoundingHeldWidePrefix`,
  `carried::carriedReason`, `kProbeDeclinePrefix`), `deviceTypeRejection`, and every function
  between them and `admitSlot` / `RegisteredLaneTables::admit`.
- **Phase 1b.** The census computes the cause and the supply decision twice, from the typed
  verdict and from the existing text classifier, and reports any disagreement as a catalog issue
  (`ROUTE_VERDICT_MISMATCH`). Runtime behaviour is unchanged. `KernelSpecCatalogConsistencyTest`
  must report zero mismatches on every artifact before the next phase.
- **Phase 1c.** Runtime (`admitMemberOnRegisteredLane`) and the census switch to the typed
  fields. `suppliedTokenOf`'s text search, `classifyLaneCoverageCause`'s text templates,
  `extractTokenAfter`, the sentinel prefix constants and the vendor-sentence comparisons are
  deleted. The conversion to `std::string` becomes explicit, so the compiler rejects any
  remaining place that drops the typed fields on the way to a consumer.
- **Phase 2.** The eager level (`selectUsableHelpers`, `PlatformHelper::isUsable`) and the
  graph-lane level (`GraphBackendResolver::segmentRejection`, the Triton compile scope, the
  routing-policy failures) return the same type. The census JSON exports `outcome`, `cause`,
  `primitive` and `capability` as fields; `KernelSpecContract.CoverageCell` and the tools under
  `tools/coverage` read those fields and drop their regular expressions.

Migration state (2026-11-11; one CPU catalog run, which lists 69 `ROUTE_VERDICT_TEXT_FALLBACK`
answers a consumer still decided from the wording where the verdict's fields name another cause.
They are three producers: the convolution schedules' dtype rule, whose verdict carries no `DTYPE`
qualifier (42, all six lanes); a lane's `bindTypes` compute-type answer, which the census files
under the row's template family (18: cpu_mlir, hexagon, triton); and the carried-region answer of
the whole-tensor lanes, typed as an unclassified template decline (9: mlx, onednn_graph,
openvino)):

- **Typed carriage is complete along the spine.** Every function from the lane tables to
  `RegisteredLaneTables::admit` / `admitRange` returns `RouteVerdict`, including the stage hooks,
  the map/token/contract/convolution templates and the `PositionRegion` / `AccumulatorRegion`
  functors. A backend that only reports the answer calls `text()`; OpenVINO and ACL, which pass the
  answer on to `dispatchNativeRegion`, keep it typed.
- **The compiler finds the remaining flatten sites.** `operator std::string()` is `explicit` when
  the include path provides `<sd_route_verdict_strict.h>`. Replaying a translation unit with that
  marker header on `CPLUS_INCLUDE_PATH` (`tools/agent-workflow/check_syntax.py`) lists every place
  that still turns a verdict into text implicitly; the ordinary build is unaffected. The hook is
  removed, and the conversion made explicit for good, once every lane replays clean. On
  2026-11-11 the strict replay was clean for every cpu dependent of the header (188 translation
  units), the Triton / NVRTC / PTX, StableHLO and Vulkan lanes, and the NNAPI, ACL and armcompute
  lanes through the `android-tensor-g3` database. MLX has no compile database on the Linux host
  and is the one lane still unchecked.
- **Phase 1b is one report, not a catalog issue.** `suppliedTokenOf` answers from the typed verdict
  and searches the text only when the verdict is not a supply; the census computes
  `typedLaneCoverageCause(row, verdict)` beside `classifyLaneCoverageCause`. Each answer the text
  decided differently is recorded (`recordRouteVerdictTextFallback`) and printed by the catalog
  check as a `ROUTE_VERDICT_TEXT_FALLBACK <lane>: <decided> [<cause>] <text>` line with a
  `ROUTE_VERDICT_TEXT_FALLBACK_TOTAL`. The lines do not count as issues: they are the list of
  producers left to type. A total of 0 on every artifact is the Phase 1c gate.
- **Two causes already read the verdict alone**, because every producer of them is typed:
  `DEVICE_LIMIT:<capability>` (the verdict's `capability`, whichever one it is, so `STORAGE8` is
  reported like `STORAGE16`) and `LIBRARY_LIMIT:<name>`. A vendor constraint is stated with
  `RouteVerdict::libraryLimit(name, text)` at the place that knows it; the census holds no vendor
  sentence. `LIBRARY_LIMIT:OPENVINO_INT64_ARITHMETIC` was removed: nothing produced its sentence.
- **Still prose:** lane `bindTypes` other than oneDNN Graph and NNAPI, `probeRowEmission` (its
  cache stores text), the convolution schedule's dtype rejections, the compute answers of
  `dispatchDeviceRejection`, `roundedOutputRejection`, `orderedPickRejection`, `admitFmaSum` and
  the free `conversionRejection`.
- **Device storage is typed.** `mappedCallDeviceRejection` / `dispatchDeviceRejection` return a
  `RouteVerdict`. A storage type the device's `storageTypes` list withholds declines as
  `DEVICE_LIMIT`, naming FP64 / INT64 / FP16 when the type is DOUBLE / a 64-bit integer / HALF and
  the device lacks that arithmetic, so the census keeps reporting `DEVICE_LIMIT:FP64` and its
  siblings. `deviceTypeRejection` asks FP64 / INT64 only of the compute type: whether a device holds
  a 64-bit storage type is its list, asked after the walk. The census does not read whether a device
  hosts native regions for the supplies it reports, so it asks that list itself of a supply on a
  device that hosts none (`stageStorageDeviceRejection`) and reports `DEVICE_LIMIT:<capability>`
  for it.

Maintainability changes made alongside the typed verdict (2026-11-11). Verified on the CPU
artifact only (`nd4j-native`): the registration check reports 0 issues over 359 specs,
`AdrPerOpRoutingPolicyTest` passes 18 of 18, and every report-only section renders
(`PROGRAM_SELECTOR_OVERLAP_TOTAL 0`, `DELEGATED_COMPOSITION_DECLARATION_TOTAL 0`). No CUDA,
Vulkan or TPU build has run any of them; the three new `NativeOps` entry points do not exist in
those bindings until their next native build.

- **Routing keys.** One ordered key list and one set-time key validator for all three levels
  (`RoutingIdentityKeys.h`; ADR-0167 "One key list, one key validator"). This is the first half of
  section 2 below: `RoutingPolicy::setText` now throws on an unknown key of any form.
- **Program selection is one table.** `RowProgramSelector.h` lists the row-declared program
  selectors in precedence order (`rowProgramSelectors()`), each with the predicate that says a row
  declares it. `selectProgram` walks that table and the overlap report reads the same table, so
  the precedence exists once. A row that declares two selectors is printed as
  `PROGRAM_SELECTOR_OVERLAP`.
- **Delegated compositions are one table.** `compositionDeclarations()` in
  `DelegatedComposition.cpp` names every composed row, its builders and its sample. The catalog
  check prints `DELEGATED_COMPOSITION_DECLARATION` lines for a row declared twice, not registered,
  named by an alias, without a row graph, or without a sample.
- **A row with both a single vendor call and a composition registers one helper.**
  `DelegationAlternativesHelper` tries the single call, then the composition, per call, and records
  one decline only when both decline. Before, whichever admitted the registration sample was the
  only one registered, so a call the sample did not resemble ran native.
- **One admission per eager call.** `HelperAdmissionScope` is held by the dispatcher for one
  block; a helper's `isUsable` leaves its resolved call there and `invokeHelper` takes it. The
  scope is bound to the dispatch block and sealed before the invoke, so a registration sample or a
  nested call cannot leave a result for a different block.
- **Mapping defects are found at registration.** `programApiMappingDefect`
  (`ProgramApiMappingCheck.h`) states the rules that make a `ProgramApiMapping` resolve no region
  whatever the call; a mapping that breaks one is a `DELEGATION_MAPPING_MALFORMED` registration
  defect. This one **does** count as a catalog issue. A per-call decline now names the attribute
  that did not match and both values.
- **Report-only lines** (never counted as issues): `DTYPE_SWEEP_GAP` (an operand dtype the op
  descriptor admits that the coverage sweep never binds), `DTYPE_PAIR_SWEEP_GAP` (two input
  positions whose descriptor types admit a mixed dtype pair that no probe ever binds mixed; an
  upper bound, since an op may reject the pair in its own validation),
  `COVERAGE_DELEGATION_SAMPLE_UNRESOLVED_UNSERVED` (an unresolved registration sample in a family
  with no served evidence, previously dropped silently), `COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE`.
  Each report-only section is appended under its own guard, so one that throws leaves a
  `<SECTION>_ERROR core` line and fails nothing;
  `KernelSpecCatalogConsistencyTest#reportOnlySectionsRender` asserts every section reached its
  `_TOTAL` line.
- **The operand-dtype census derives what the row sweep could not** (`OperandTypeSample.h`;
  built and run on the CPU artifact only). The row sweep binds one dtype cell per probe and types every other
  operand from it, so a call with INT32 indices, a BOOL mask or an integer exponent was never
  put through a lane's admission; what a lane did with it was found by running that lane on that
  op. The census takes every (row, input position, dtype) `DTYPE_SWEEP_GAP` lists, builds the
  row's own sample with that one position retyped, keeps it when native accepts the call, and
  runs the row sweep's exact admission on it for every registered lane and coverage profile.
  `OPERAND_DTYPE_DECLINE <engine> <row> base=<dtype> input<i>=<dtype> <cause> <reason>` is a call
  native accepts that the lane declines for a reason its base cell does not already state;
  `OPERAND_DTYPE_CENSUS_TOTAL` accounts for every lane cell. Amended by ADR-0184 (native supply
  is not admission): a lane admits a call only through its own typed translation, so a call it
  runs as a native region (`SUPPLY`) is a call it does not admit. It is counted in `supplied`, then
  compared with its base cell as a decline is: a `declines` line under its `NATIVE_SLOT:<row>`
  cause unless the base cell states the same, otherwise an `inheritedDeclines` entry. So
  `laneCells = admitted + declines + inheritedDeclines`, and `supplied` is a part of the last two.
  The first-run counts below partition the cells with `supplied` as a fourth bucket
  (3170 + 934 + 2155 + 1103 = 7362). Limits, stated so they are not
  mistaken for coverage: one operand is retyped at a time (not the cross product); it answers for
  the lanes registered in the artifact that runs it, so each artifact still has to load once;
  admission is not emission on a real device. Each lane cell is a dry-run emission, so the census
  is its own entry point (`kernelSpecOperandDtypeCensusReport`) and no part of the catalog report.
  First CPU run (nd4j-native, six registered lanes, 16.8 s): 99 rows, 1227 calls native accepts,
  7362 lane cells, 3170 admitted, 934 supplied, 2155 declines, 1103 inherited, 0 errors. The 2155
  decline lines are 34 (row, cause) pairs over 30 rows. 1500 of them are `CENTRAL_NO_PROGRAM`,
  the same line on every lane: the row declares no signature for the mixed-dtype call
  (`add_bp`, `subtract_bp`, `multiply_bp`, `maximum_bp`, `minimum_bp`, `biasadd_bp`, `axpy`,
  `realdiv`, `normalize_moments`; `dora_matmul` and `lokr_matmul` through a member), or a central
  contract fixes one index dtype native does not (`fused_mrope`, `broadcast_dynamic_shape`,
  `kv_scatter_dynamic`, `legacy_shuffle`, `gated_delta_rule_with_prefix`, `embedding_lookup`).
  636 are the convolution schedules' one-float-type rule (nine rows). Those are widened once,
  centrally, not per lane. A decline whose cause is `EMISSION_DEFECT` is a lane bug, not a
  decline: admission accepted the call and the dry-run emission threw. The first run had five,
  all `range` on Triton over an INT8 / INT16 / UINT8 / UINT16 / UINT32 output (Triton's
  STORAGE_ROUND lacked the INTEGRAL passthrough every other lane has);
  `KernelSpecCatalogConsistencyTest#operandDtypeCensusHasNoEmissionDefect` now fails on any.
- **The region attribute vocabulary is recorded, and mappings are checked against it.** Section 6
  asks for a registry of legal region keys and attribute names with kinds. The first step is the
  vocabulary as the central projections produce it: every region a registration sample resolves is
  recorded (`RegionVocabularyRecordingScope`, `ProgramApiMappingCheck.h`), and the catalog report
  prints it as `REGION_VOCABULARY <regionKey> <name>:<KIND>,...`. Every registered vendor mapping
  is checked against it: `DELEGATION_MAPPING_SEMANTIC_UNSEEN` (a region key no sample produces),
  `DELEGATION_MAPPING_ATTRIBUTE_UNSEEN` (a constraint or projection source no sample of that key
  projects), `DELEGATION_MAPPING_ATTRIBUTE_KIND` (a constraint stated with a kind the attribute is
  never projected with). Each of the last two makes the mapping decline every region of that key.
  Report-only, because the vocabulary holds what this process's samples projected; turning the
  printed vocabulary into a declared table that fails at seal time is the remaining step.
  First CPU run: 22 region keys, 189 mappings, 0 kind mismatches, and nine oneDNN mappings no
  registration sample exercises: `MatMulEpilogue` and `MatMulActivation` (no sample produces a
  `CONTRACT_EPILOGUE/1` region), `Conv2DBackwardBias`, `DepthwiseBackwardBias` and
  `DeconvBackwardBias` (input 3 and output 2: no sample carries a bias), `BatchNormInference` and
  `BatchNormBackward` (inputs 4 and 5, params 3 and 4), `axpy` and `axpy_scale_operand`
  (`idiom_scalar`, input 2). Each is a sample that is missing or a mapping that can never
  resolve; which one is not decided, so the table cannot fail at seal time yet.
- **The eager level routes legacy entry points** (ADR-0167 open item 8, closed): the two legacy
  helper hooks honor `nd4j.helpers.opPriority` with the same order, `native` and fail-closed rules
  as custom-op dispatch. `eagerLegacyHelperHookExists` (`ops/declarable/LegacyHelperRouting.h`)
  states which families have a hook on this artifact; the rule parser refuses the others.
- **Compute-type rules.** The review counted about fourteen per-family compute-type functions.
  Most are named wrappers over `floatAccumulatorOf(storage, FloatAccumulatorPolicy)` and
  `ElementTypeTable.h` (ADR-0166), so the rules already exist once. Three sites still wrote a
  policy inline (`reduceAccumulatorType`, `attentionAccumulatorBytes`, the `PROMOTED` case of the
  reduction accumulator in `NativeTypePolicy.cpp`); they now call the policy function.
- **The catalog cross-check is two functions**, `crossCheckKernelSpecCatalogRegistration()` and
  `crossCheckKernelSpecCatalogEmissionSweep()`; `crossCheckKernelSpecCatalog()` calls both in the
  previous order. The registration half has its own entry point,
  `kernelSpecCatalogRegistrationIssueCount` / `kernelSpecCatalogRegistrationReport`
  (`dsp/NativeOpsDsp.h`, `NativeOps`), and its own test,
  `KernelSpecCatalogConsistencyTest#catalogRegistrationHasNoIssues`, which runs no sweep. The
  declarations change `dsp/NativeOpsDsp.h`, so every backend's binding regenerates on its next
  native build and `nd4j-api` has to be installed once. `kernelspec_gate.sh` still runs the
  combined check, because it also records the coverage ledger from the full report;
  `tools/agent-workflow/kernelspec_registration_gate.sh` runs the registration test alone
  (0 issues over 359 specs in 1.9 s cold on CPU, against about ten minutes for the sweep).
- **The report a test reads per case is not the sweep.** `kernelSpecCatalogReport()` is the
  cross-check, the lane x row x dtype sweep and the inventory in one text, and tests read it for
  the inventory alone. `KernelCatalogComparison` asked for it once per output comparison (a
  thread dump of a parity run: 1956 of 1968 CPU seconds on the main thread inside that call; a
  case itself executes in 110-190 ms), and `KernelSpecLaneRowParityTest` generated its cases from
  it, so a display-name or case filter ran after the whole sweep had been paid. The inventory is
  now a function (`formatKernelSpecCatalogInventory`, `KernelSpecConsistency.h`) with its own
  entry, `kernelSpecCatalogInventoryReport()`, and a named set of rows has one,
  `kernelSpecRowSweepReport(rows)`: the inventory, the `COVERAGE` lines of those rows
  (`formatKernelLaneCoverageRows`, the same sweep loop restricted by row name) and the
  `COVERAGE_BUILD` section. A name that is not a registered row, or is an alias, is an error and
  not an empty selection. `-Dkernelspec.rowParity.rows=<row>,...` selects it for the parity
  matrix, and `primitiveConformanceCases` asks for exactly the rows it was given.
  Selecting the rows was not enough by itself. With the sweep down to 16 s for three rows, thread
  dumps of the same run showed the whole sweep paid three more times before and between cases:
  `KernelSpecContract.coverage(op, engine, dtype)` (nd4j-api) loaded the whole census to answer
  for one cell, and the test harness read the full report to learn whether a lane is registered
  and again for the row categories. Both are table facts or one row's cells:
  `kernelSpecRowCoverageCensusReport(rows)` is the census document for named rows and
  `KernelSpecContract.coverage` loads the row it is asked about (a census native could not
  compute is now an exception, not an empty census); the lane-table lines of the coverage report
  (`COVERAGE_TABLE_LANES`, `COVERAGE_LANE_PROFILES`, `COVERAGE_LANE_NATIVE_REGIONS`,
  `COVERAGE_LANE_KIND`, `COVERAGE_TENSOR_OP`) are one function
  (`formatKernelLaneTableReport`) that the inventory entry also prints. Measured on CPU after
  all four: 234 cases for three rows (`range`, `cumprod_bp`, `cumprod_bp_scan`) in 54.7 s end to
  end, against 18 to 25 minutes before the first case.
- **The harness makes the call the verdict was computed for.** The native sample types every
  operand that is not the row's dtype cell with `kernelCoverageProbeInputTypes` (a gradient that
  stays floating under a BOOL cell, an index operand, a BOOL condition). The Java harness typed
  every operand at the swept dtype and corrected that per op name (`select`, `where_np`,
  `gather`), so a row nobody had listed made a call native rejects: `cumprod_bp` at BOOL, six
  parity errors that are neither a lane's nor the row's. The catalog now states the type,
  `COVERAGE_BUILD_SAMPLE_DTYPE <row> <sweptDtype> <operandIndex> <dtype>`, for every operand
  whose sample type differs from the swept dtype, and `KernelCatalogConstruction.operandFor`
  builds that operand at the stated type. The per-op-name type overrides the line makes
  redundant are removed once a run shows the line present for each. The same holds for an
  operand a call may leave out: a scalar-bound input (`axpy`'s alpha, `clipbyvalue`'s bounds) is
  read from its tArg or the row's default when absent, and the catalog said so nowhere, so the
  one test that builds those forms failed while collecting its cases.
  `COVERAGE_BUILD_SCALAR_BOUND <row> <k> <inputIndex> <default|none>` states it. A type is
  named by the census's own short codes (`nativeCoverageDtypes()`: the `kernelDTypeBitNames()`
  codes, `F8` and `F8_E5M2` among them since the KDT vocabulary named the FP8 storages
  (`KDT_F8`, `KDT_F8_E5M2`, 2026-11-26), plus the string types), on a sample line and on a literal operand's
  `COVERAGE_BUILD_LITERAL_INT` line alike, and `KernelCatalogConstruction.dtypeFromCode` reads
  the numeric ones, the FP8 pair included. The literal line once named a type outside the KDT
  codes as `I32`, and a sample line named one as a long type name no reader parsed; a literal
  operand whose type has no code now fails the export, and an FP8 operand is named by its code
  on both lines.
- **A sample whose input type the op's descriptor rejects does not reach the shape function.**
  The native-mask probe (`nativeAcceptsRowSample`) ran each row's shape function at every dtype
  and applied the descriptor's input check afterwards; a shape function whose `REQUIRE_TRUE`
  restates the dtype rule printed an `Error at` line per dtype, 65 per JVM that initialises the
  catalog, which read as test errors. `buildNativeSampleCall` applies the descriptor's input
  check first and reports it as the sample's rejection; the mask is the same set.
- **An integer-only op at a float type is refused once.** `KernelSpec::validate` refuses a
  registered row whose described signature computes in float and reaches a bitwise op, a shift,
  a rotation, `MUL_HI` or `POSITION_WORD`. A body that does not go through `validate` was not
  checked by anything: a transient primitive row stated one float signature over integer
  storage, and `BIT_NOT` at INT8 reached the CPU MLIR lane's integer statement with FLOAT32
  operands and aborted the process. The producer is fixed (`TransientElementwiseRow.cpp` states
  INTEGRAL for integer storage), and the central admission walk (`checkComposedExprLane`) now
  declines such a node for every lane as `CENTRAL_COMPUTE_TYPE`, which the catalog gate counts
  as an issue. The node's own type decides, so a position word under a float row is not refused.
- **`indexReport` derives nothing under the registry mutex.** A spec row prints
  `effectiveKernelSpecDtypes(row)`, whose derivation looks rows up in the registry
  (`kernelCoverageNativeDtypeMask` -> `nativeCoverageIdentities` -> `KernelSpecRegistry::find`).
  `indexReport` held the registry mutex across that call. It worked only because every caller ran
  the cross-check first, which fills the caches behind the derivation; the first report that
  started at the inventory waited on its own thread. The spec rows' dtypes are derived before the
  lock is taken (`reportsAsSpecRow` states which rows those are, once).
- **A coverage cell is the same cell whoever asks first.** `cachedEngineLaneCoverage` cached a
  cell under (sweep, engine, row, dtype) and filled its per-profile lines only when the caller
  asked for them. The emission cross-check asks first and without them, so the report was served
  cells with no profile lines: 0 `COVERAGE_PROFILE` lines beside 36,300 `COVERAGE` lines, and
  `MiscRowsStrictLaneParityTest`, which builds every cell from `COVERAGE_PROFILE`, saw each one
  as unregistered. The parameter is gone; every cached cell records its profile lines.
- **Every test run shares `platform-tests/target`, `~/.m2/repository` and `~/.javacpp/cache`.**
  Private build directories, head Maven repositories (`maven.repo.local`) and private JavaCPP
  caches are not used: they duplicate gigabytes nothing deletes and test something other than what
  was installed. A plain `mvn test` compiles into the shared `target/` while another session's fork
  has its classes loaded, and an install replaces the `nd4j-native` jar another JVM mapped; both are
  handled by sequencing (the wrappers run `surefire:test` only, and installs wait for running test
  JVMs to exit), never by redirecting a run. The workflow wrappers refuse all three overrides
  (`tools/agent-workflow/workflow_common.sh`, `workflow_validate_define`).

- **A lane defect is reported by the primitive and binding it failed in, not by the row.** The
  row sweep, the operand-dtype census and the primitive witness tier all reach a lane's
  primitives through rows, so a defect in one (primitive, binding) surfaced once per row that
  happened to reach it, and each new sampling axis found more of the same. Two defects found
  this way were neither about the op that showed them: `STORAGE_ROUND` under integer compute
  over a narrower storage (`range`), and a `LOOP` round returning a one-element value into a
  slot seeded over the position block (`cumprod_bp`). `EmittingPrimitiveScope` (`KernelExpr.h`)
  is open while a primitive's lane statement runs, at the two central dispatch points
  (`ExprLaneTable::emitNode`, `kernel_templates::Emitter::apply`); the innermost one an
  exception leaves is recorded, and `probeRowEmission` closes its message with it:
  `... [failed in TENSOR LOOP compute=FLOAT32]`, `... [failed in EXPR storage_round compute=INT32
  integral]`. The suffix is in the cached probe answer, so the row sweep, the census and a runtime
  decline all carry it. `KernelSpecCatalogConsistencyTest#operandDtypeCensusHasNoEmissionDefect`
  lists defects by (lane, primitive, binding). A decline is one report line: a vendor exception
  that spans lines (OpenVINO's node validation) is flattened where `probeRowEmission` composes
  the message, since the suffix otherwise lands on a line of its own and the defect is filed
  under no primitive.
- **`STORAGE_ROUND` under integer compute has one definition, in the central walk.** The
  INTEGRAL contract (`KernelExpr.h`) makes it a narrowing to the value's storage that the
  producer of the body states itself (`composeIntegralPromotionGraph`) before a lane walks it;
  what a walk still meets is the identity. Lanes had each written that identity themselves, or
  not: six returned the operand, the reference lane converted through the bound storage (the
  output's type, which is not the value's on a predicate or index row), Triton and StableHLO
  passed the integer to `composeStorageRound`, which takes a float compute type. `emitNode` now
  returns the operand and `checkComposedExprLane` asks no lane, so no lane decides it. The
  producer that broke the contract is fixed where it was: `positionProgramOf`'s arithmetic
  sequence computed in its own type rule (INT32 for every output of four bytes or fewer, UINT32
  included) and did not prepare its body; it now uses `integralPromotedComputeType` and
  `composeIntegralPromotionGraph`, the pair `describeMap` uses for a MAP row. The branches the
  NVRTC, PTX, OpenVINO, MLX and SPIR-V lanes still carry for this are unreachable and are
  removed when each artifact next builds.

Not done, for the same class: a template that NARROWs a value into a compute type and then maps a
body over it hands the body a storage value. `RandomStageHooks.h`'s `convert` states the contract
(NARROW ends in storage; a storage value enters compute through WIDEN) and applies it;
`emitPosition` and the `ShapeConstantStageHooks.h` compare bodies do not. Lanes that hold storage
and compute in one representation never see the difference; OpenVINO computes UINT32 on an i32
carrier and fails `position * delta` for a U32 `range` whose delta is not 1 (one operand-dtype
census call on CPU, the only emission defect left there). The fix is one WIDEN after the rebind in
each such template plus its admission-side coverage check; it is not applied yet. Also not done:
the carried-type presentation of a LOOP / WHEN round is still
Triton's own (`tritonAtCarriedType`), where the central rule (`carryTypedBody`) compares element
types only; a primitive's legal bindings are not declared, so nothing enumerates them without a
row (the witness tier probes one row per primitive and dtype); and no walk asserts that the
bindings the rows reach are inside a declared set.

Not done: the operand-dtype census retypes one operand at a time, so a decline that needs two
operands retyped together is still only counted (`DTYPE_PAIR_SWEEP_GAP`); no artifact answers for
a lane it does not register, which needs lane admission tables that compile without the lane's
emitter (section 5); the attribute vocabulary is recorded and checked, not declared (section 6);
the emission sweep has no entry point of its own and is not sharded per lane.

### 2. `DispatchCell`: one identity and one dtype derivation (Phase 3)

`{op identity, dtype cell, device profile}`, where the op identity is the census identity key
(`declarable/<name>`, `legacy/<FAMILY>/<opNum>`) and a KernelSpec row is reached from it, never
used as a second key. One function derives the dtype cell for the census and for all three
routing levels. `RoutingPolicy::setText` validates the op key against the registry and throws on
an unknown key.

### 3. `DispatchEpoch`: one generation for every mutable routing input (Phase 4)

`system/config/DispatchEpoch.h` holds, per input class (routing policy, numerics permissions,
helper configuration, Triton compile scope; later lane registry, backend availability, device
topology), a hash of that input's current **value**, plus one combined fingerprint and a
monotonic generation. The owner of an input reports its value hash when it is initialized and
whenever it changes.

- Cache keys use the **fingerprint of values**, not the generation: it is deterministic across
  processes, so it can be part of a persisted identity, and returning an input to an earlier
  value legitimately finds the artifacts compiled under that value again. Hashes are FNV-1a over
  the canonical text of the value, never `std::hash`.
- The generation exists only to detect "something changed" cheaply.
- The fingerprint is part of `NativePlanCache::Key` (replacing `routingPolicyGeneration`), every
  `SegmentCacheKey`, the disk `ArtifactIdentity`, the census fingerprint and the Java census
  cache. A segment records the fingerprint it was compiled under.
- Reading the fingerprint is one atomic load; it is on the plan-acquire path.

Consistent with ADR-0167, a change affects plans and segments compiled afterwards; nothing is
cleared.

### 4. `DispatchGraph::routesFor`: the query (Phase 5)

`routesFor(DispatchCell, epoch)` returns the ordered candidate routes for a cell, each with its
level, lane or engine, `LaneRouteClass`, and `RouteVerdict`, plus the chosen route and the reason
it was chosen. Execution and the census call the same function. A Java facade exposes it. A
`RouteReceipt` stores the answer on the segment when it is lowered, so an audit reports the
decision that was made and not what the current policy would decide.

### 5. `CostPolicy` and `LaneCatalog` (Phase 6)

One declaration per lane or backend (engine id, display name, factory, build guard, `LaneKind`,
device-profile provider, eager engine mapping, default priority), from which the backend
catalog, the name tables and the policy validators are derived. Priorities are declared there,
ties are rejected at registration, and every profitability floor is a named entry.
`rankForAuto` is either implemented from this data or removed. In-lane mapping resolution
rejects two mappings that resolve the same region without a declared preference.

### 6. Region registry and vocabulary table (Phase 7)

- A registry of legal region keys and attribute names with kinds; a `ProgramApiMapping` naming
  an unknown key, attribute or kind fails at seal time.
- One table per primitive enumeration generating the enum, its count sentinel, names, arity and
  flags, replacing the hand-anchored `kExprOpCount` / `kTensorOpCount` and the parallel
  `switch` statements.
- A typed integer constant (`CONST_I`) so a 64-bit literal is exact and no dtype cell is lost to
  a constant that does not fit a `double`.
- New primitives are proposed in their own ADRs, each with its native consumers: a store at a
  computed index, a data-dependent trip-count loop, a keyed fold, `LOG2` / `LOG10`, `POPCOUNT`.

### 7. Missing-row campaign (R0 and the adjoint table, started 2026-11-10)

The 385 ops without a row, and the hand-written backprop rows, are closed in this order:

- **R0 (landed, census reporting still to come):** row registration is one file per batch
  (`impl/KernelSpecRows<Batch>.cpp`, listed once in `impl/KernelSpecBatchRows.cpp`, called from
  `registerOpTableKernelSpecs()` after the op-table rows), so batch authors never share a file.
  Three no-body categories exist in the row model — `CONTROL`, `LIST`, `HOST_EFFECT` — each
  still declaring arity and dtypes so delegation can query them. The census will report their
  cells as natively deferred, not declined or missing; test fixtures and string ops stay
  visible under named exemptions. ADR number for this campaign: ADR-0169 (to be written).
- **Adjoint table next:** one table maps every primitive op, reduction kind and data-movement
  op to its backward rule; `_bp` rows are generated from their forward rows through one entry
  point. Existing hand-written backprop (6 elementwise, 3 reductions, per-loss gradients) keeps
  its registered names, inputs and dtypes. Primitives with no backward rule are listed in the
  table. Prerequisite: the four native scalar-`y` gradient bugs found and fixed
  (`divide_bp`, `realdiv_bp`, `reversedivide_bp`, `squaredsubtract_bp` computed the wrong
  quantity; fixed 2026-11-10, unbuilt).
- **Then the independent row batches in parallel:** elementwise, layout, recurrence,
  normalization, convolution, losses.
- Deferred by decision: `SEARCH_SORTED`/sparse primitives and the structural-op programs each
  get their own design task, since each needs an implementation on every lane.

### 8. Acceptance and coverage (2026-11-11; governs every section above)

The kernel spec states that an op is implemented by a program. It is not a per-dtype prover, and
the census is not a list of expected refusals. Two conditions decide a call, for a lane and for
a delegation backend alike:

1. the native op's descriptor (`DECLARE_TYPES`) lists the call's data type combination, and
2. a kernel spec implementation exists for it on that backend (delegation: the mapping
   translates the call).

Both hold: the backend takes the call. Either fails: the native op runs it, as it always did.
Nothing else is recorded about the call.

**Coverage is row-level.** A backend covers an op when a kernel spec implementation exists for
it there, or a delegation mapping translates it. Which dtypes that implementation takes is not
part of the coverage answer.

**The descriptor is the only dtype list.** A central program, a row signature or a lane that
cannot take a combination the descriptor lists is narrower than the op. That is widened where
it is declared (the program, the template, the lane's type binding); it is never kept as a
declared limit, and no table anywhere lists it.

**"Exists" is read from declarations (2026-11-14).** Whether an implementation exists on a
backend is decided by the declared join of ADR-0151 section 7, read from source with no artifact
loaded. For a lane it is the primitives the row's program declares it needs against the primitives
the lane's table declares it translates or composes. For a delegation backend it is the row's
central region key against the backend's `ProgramApiMapping` entries. A mapping's type lists say
what the vendor API takes; they are not a list of refusals and are widened where the vendor takes
more. The census does not define coverage. It cross-checks the join, and a disagreement outside
ADR-0151 section 7's closed classes is a defect in a declaration or in admission.

What this removes:

- tables of expected declines, in native code or in tests, keyed by lane, row, dtype, cause or
  reason text;
- tests that fail because a lane declined a call, and tests that require a decline;
- dtype sweeps and operand-dtype censuses whose purpose is to enumerate declines;
- new decline cause codes added to explain one op.

What stays a failure: a backend that takes a call and computes something else than native; a
backend whose admission accepts a call and whose emission then fails (`EMISSION_DEFECT`); a
second authority vetoing a call the backend took (the plan's `isCapturable`, which reads traits
that describe native's own implementation).

Measured against this on the CPU artifact (2026-11-11, 623 rows, 36,408 lane x row x dtype
cells, 6,799 declines in about twenty cause classes):

| Lane | Rows implemented | Native region only | Native |
|---|---|---|---|
| cpu_mlir | 575 | 0 | 48 |
| triton (host) | 576 | 0 | 47 |
| hexagon | 571 | 0 | 52 |
| mlx | 522 | 0 | 101 |
| openvino | 396 | 115 | 112 |
| onednn_graph | 103 | 514 | 6 |

The per-dtype matrix hid that table. On cpu_mlir 392 of 803 declines sit inside rows that are
implemented; on openvino 1,043 of 2,443 do, 799 of them two lane-wide facts (`DOUBLE` compute,
half-precision outputs held wide) repeated once per row and dtype. The eager oneDNN delegation
has 97 translated rows, reported as 83 accepted and 816 declined dtype lines because its
mappings declare `FLOAT / FLOAT` only.

Where a descriptor dtype is refused inside an implemented row, by place of declaration (one
entry per declaration, not per op). These calls run on the native op; the list says where a
program or a mapping would have to be written to move them, it is not a list of failures:

- central programs: `NORM` integer data input; convolution column storage outside the float
  types and the gradient schedules' one-float-type rule; `MAP` signatures marked as not
  describing native's integer or mixed form (floordiv, FloorDiv, atan2, LogPoissonLossFull,
  Epsilon, adjust_hue, adjust_saturation, crop_and_resize);
- lanes: OpenVINO `DOUBLE` compute and held-wide half outputs; MLX without 64-bit float on the
  device;
- delegation: mappings that declare `FLOAT / FLOAT` where the vendor API takes more.

Two second authorities found by this measurement are removed (2026-11-11; not yet built):

- Plan capturability. In a mode that places compilers on capture topology (AUTO), a slot was
  eligible only when the native op can run inside a capture, so a slot whose native body reads
  device data on the host (`OP_TRAIT_HOST_READBACK`, a host loop, run-time slice controls) was
  refused with "the segment is not capturable" before any lane was asked, including a lane
  pinned by a segment override. Such a slot is now eligible when a lane the range would be
  placed on takes it (`isLaneProgramSlot`, `buildSegments` and `setSegmentBackendOverride` in
  `NativeDynamicShapePlan.cpp`). The build loop, a demotion pass and the merge pass keep it
  inside a range that placement admits; a range no lane takes returns the slot to live native
  execution. `NativeSlot::isCapturable()` is unchanged, so the slot still never enters a device
  capture. The decline text now names the slot, the trait and each lane's own reason.
- Storage-only bindings. The central dispatch binds a body-less movement's rest state as
  storage-only (no arithmetic, no conversion) and exempts it from the narrow-compute rule. The
  Triton and CPU-MLIR `bindTypes` applied their arithmetic rule to it anyway and refused `HALF`
  and `BFLOAT16` for 29 movement and layout rows on three lanes (cpu_mlir, hexagon, host
  triton). Both now take a storage-only binding of a narrow float as its own element.

A supplied type is an answer, not a rejection (2026-11-11; saved, in CPU build 7):

- A lane whose `bindTypes` cannot compute a type returns the `SUPPLY` verdict
  (`admissionSuppliesComputeType`). The central admission then keeps the member in the lane's
  segment as a native region. A lane's own gate must read the verdict, never its text:
  OpenVINO's `openVinoMappingRejection` read the text of the `DOUBLE` supply verdict as a
  rejection, so a range the central dispatch had admitted compiled to no island and threw
  ("admitted segment but produced no compiled island"; 344 cases on CPU build 5, and
  `realdiv (INT32, INT32) -> DOUBLE` under AUTO). `openVinoOperandTypeRejection` now returns the
  `RouteVerdict` and the gate rejects only a decline.
- A range in which every member is a native region is a native range: the lane computes nothing
  there, so placement declines it and the plan runs the ops natively. A caller that
  selects the lane for the range itself (`GraphBackendRequest::capabilityOnly`, a segment
  override) keeps the hosting it asked for. The rule lives with the other placement rule, the
  ADR-0142 floor, in `dispatchProfitabilityRejection`, which `admitLaneRange` asks once after the
  range is admitted.

One lane-wide fact above was a central over-ask, not a lane limit (2026-11-11; measured on CPU
builds 8 and 9):

- Held-wide half outputs. `operandStorageRejection` asked the one-rounding proof
  (`roundedOutputRejection`) of every program kind on a lane that declares
  `holdsRoundedOutput`, although only a MATMUL's emission holds the wide value; every other
  kind narrows to its storage inside the island. The proof is now asked of MATMUL only, and the
  other kinds' `HALF` / `BFLOAT16` outputs go to the lane's own admission (761 OpenVINO cells in
  the build-7 census). Each newly admitted cell is held to raw-bit parity with native.
  On build 8, 557 OpenVINO `HALF` / `BFLOAT16` cells ran and 541 matched native. The other 16
  came from two lane defects older than the change (7 of the 16 fail on build 7 too), both fixed
  in build 9:
  - On a host without a native FP16 ISA the backend binds a `HALF` array as an f32 Parameter. A
    dispatch that forwards its operand without arithmetic (assign, identity, a `HALF` to `HALF`
    cast, the position and static-view programs) then stored f32 where the row declares `HALF`.
    `emitOpenVinoDispatch` now presents that operand as the `HALF` value it is.
  - The narrowing overflow test compared against the largest finite value (65504 for `HALF`).
    Round-to-nearest-even overflows from (2 − 2^−(m+1))·2^emax (65520), so a value between the
    two became infinity where native stores the largest finite.

  On build 9, 36 of the 42 cells of those rows match (`HALF`, `BFLOAT16` and `FLOAT`). The six
  left have causes outside the lane's arithmetic:
  - matmul_bp (3 cells). The census answered SUPPLY and the device compiles the row. Two causes,
    both fixed after build 11. Measured on build 14: `matmul_bp` at `FLOAT`, `HALF` and
    `BFLOAT16` is admitted on `openvino:CPU`, `openvino:GPU` and `openvino:cpu` (it was an
    emission defect on each, "kernel input binding does not match its island operands"), and no
    profile line of any engine reports an emission defect (111 on build 10).
    - The emission probe's cache key named the row, lane, types, ranks and arguments but not the
      device. The census asks each coverage profile of an engine in turn with one sample that
      differs in its device only, so every profile after the first was answered with the first
      profile's probe verdict. The first OpenVINO profile is a sample that enumerates no vendor
      API, where a matmul view takes the OFFSET/TAKE walk instead of the mapped static view the
      real device uses. The key now carries the device's `profileKey()`.
    - On that walk the OpenVINO lane kept a stage's stream bindings into the next stage, so the
      backward pair's second part failed its operand count. A stage's bindings now end with the
      stage.

    Each profile now runs its own probe, so the whole-catalog census costs more: 32m46s on build
    14 against 10m48s on build 10, both on a loaded host.
  - dora_matmul (3 cells). The test's default MATMUL bound multiplies operands 0 and 1, which
    this row's operands are not. The LoRA-family rows now take the derived bounds of
    `PeftMatmulBound`, and a composite MATMUL row without a derived bound fails the comparison
    instead of reaching the pair bound. Not yet measured.

  An admitted program must also build. Two OpenVINO cases were admitted and failed in
  `compile_model`, which the emission probe does not call:
  - A `DOUBLE` movement program (kv_cache_update). The gate read the supplied-type text of an
    admitted program as a rejection, and once it compiled, the gather's `DOUBLE` detour lost its
    width: the f64 to i64 bitcast was not storage-exact, so the plugin narrowed its output to i32
    ahead of the gather. The gate now compiles what the dispatch admits and the bitcast is held.
    Measured on build 18: both `kv_cache_update` `DOUBLE` cells match native.
  - A truth test of an 8-byte operand (select with a `DOUBLE`, `INT64` or `UINT64` condition
    beside 32-bit values). `NotEqual` is an Eltwise node, which the plugin does not run at an
    8-byte precision. The lane now takes that truth from the operand's bytes (`StorageTruthOp`:
    either zero is false, every subnormal and NaN is true) and compares the one-byte result.
    Measured on build 19: select with those three condition types beside ten value types, on
    five lanes, 150 cells, all match native (24 OpenVINO cells failed to build on build 18).

  An output the plan itself publishes as its input is not caller memory the lane writes. OpenVINO
  refused an island output that shares an externally-sourced input's buffer unless its producer
  was a plan view; an identity is the same publication, so a lone identity of a placeholder under
  AUTO failed with status 50. An identity producer now takes the value-already-in-place arm.
  Measured on build 20: `DspSlotLifecycleAuditTest`, 361 run, 0 failures, 0 errors (1 error on
  builds 11 to 16).

  A lane's census cell answers for the row's sample call. kv_scatter's sample is the single-pair
  call, which writes only its output; the batched call writes each static input in place, and a
  lane without that primitive (MLX, OpenVINO) runs the native op for it. The native batched call
  now fills output 0 when the framework allocates it (ADR-0131), as the single-pair call does.

  OpenVINO registered its device profile in the backend's constructor, so a census taken before
  the first OpenVINO plan covered the sample devices only. It now registers at load, as oneDNN
  Graph, ACL and MLX do. Measured on build 10: the census lists `openvino:cpu`, and ten `FLOAT`
  convolution and pooling cells move to admitted on it (conv1d, conv2d, conv3dnew, deconv2d,
  deconv3d, depthwise_conv2d from supplied; avgpool2d, avgpool3dnew, maxpool2d, maxpool3dnew
  from declined). No cell leaves admitted or supplied.

Eager delegation, measured on the oneDNN vendor (CPU build 5, 97 listed rows):

- By default 24 listed rows translate no call. With the approximate-transcendental permission
  granted before registration all 24 translate `FLOAT`. 13 of them depend on the permission
  alone (elu, elu_bp, flash_attention, grouped_query_attention, gru, log_softmax, lrn, lrn_bp,
  lstmLayer, silu, softmax, softplus, softplus_bp).
- The other 11 (nine `transform_strict` legacy rows, `dot_product_attention_v2`,
  `onnx_multi_head_attention`) reported "no call" under any permission state. Cause: the census
  re-asked only single-call derived registrations at report time; a legacy row and a
  composition-only row kept the answer of the moment their provider registered. The census now
  keeps every censused helper and asks it at report time (`DerivedDelegationHelper.cpp`; saved
  after CPU build 7, not yet built).
- A composition helper declined without recording a reason, so its rows had neither an admitted
  dtype nor a decline line. `DelegatedCompositionHelper::isUsable` records it like the
  single-call helpers do (same state: not yet built).
- The row sweep (`kernelSpecRowSweepReport`) printed no delegation line, so a test that re-asked
  rows through it under the permission always read an empty answer. It now prints the
  `COVERAGE_DELEGATION_EAGER*` lines of the rows it is asked for (same state).
- `onnx_multi_head_attention`'s composition allocated its logits and scores as `FLOAT32` for
  every operand type, so a `DOUBLE` call asked the vendor for `DOUBLE x DOUBLE -> FLOAT` and was
  refused. They now take the reduction accumulator type of the query, as
  `dot_product_attention_v2`'s composition does (same state).

Tests follow the same rule. `KernelSpecLaneRowParityTest` generates a case for every call a
lane takes and proves it against native; a call the lane does not take is no case. Its
required-coverage factories require that the backend covers the row (it compiles a call of it,
or keeps it in its segment as a native region) and then prove every call it takes. The
hand-kept table of decline causes, each tied to a line of lane source text, is deleted, and so
are the expected-decline tables of `MiscRowsStrictLaneParityTest`,
`GatherCentralLaneParityTest`, `TritonReductionGapParityTest`, `RandomFamilyRawBitParityTest`,
`FusedLlmKernelSpecLaneParityTest` and `DelegationCatalogParityTest`.
`DeviceBlockAttentionLoweringTest` keeps its checks: they guard attention call forms for the
device-block fold, not dtypes. `KernelLaneCoverageTest` checks the registry manifest
(`COVERAGE_EXPECTED`), not declines.

The report states the row-level answer itself: `COVERAGE_ROW <engine> <row> <state>
compiled=<n> nativeRegion=<n> dtypes=<n>` per row and `COVERAGE_ROW_TOTAL <engine> ...` per
lane (`KernelLaneCoverage.cpp`). The coverage tools under `tools/coverage` follow it: a
`DECLINE` finding is raised only for an op no call of which the lane admits, the dtype-parity
rule is removed, and the per-backend report leads with ops covered and counts a declined call
of a covered op as a call native runs, not as remaining work.

Measured 2026-11-12 on CPU (`nd4j-native`):

- `FusedLlmKernelSpecLaneParityTest`, whole class, CPU build 24: 347 run, 2 failures, 0 errors
  (CPU build 14: 343 run, 26 failures, 14 errors). `OPENVINO/geglu`,
  `ONEDNN_GRAPH/fused_elementwise_chain` and both `kv_scatter_dynamic` sticky-status cases
  pass. The two failures are `TRITON` and `CPU_MLIR` `vision_embedding_merge`, a row neither
  lane has ever compiled. Three defects of its stage hook (`VisionEmbeddingMergeStageHooks.h`),
  each read out of source: the loop's carried continue flag was declared without its boolean
  type, so the body's `select` refused its own condition (fixed in CPU build 26, where the
  cells then failed with "its value is boolean"); admission stated the gather graph, whose
  root is the boolean choice, as a non-predicate while emission maps it as one; and the final
  merge was an expression-graph `select` whose condition was a graph input, which has no
  boolean type, so it could not plan on any lane. Admission now states the predicate and the
  merge is the `SELECT` tensor token (saved, not yet built).
- `DspOpenVinoIntegerPrecisionTest`, CPU build 25: 21 run, 1 failure. The test no longer
  expects OpenVINO to refuse a pin for a data type. The eight cases whose plugin op is
  measured broken on its own (INT64 add and right shift, INT64 to INT32 cast, FLOAT to INT64
  and to INT8 casts of special values, INT64 and UINT32 ranges across 2^31, DOUBLE add) and
  the two 32-bit divides are pinned to OpenVINO and must come back bit-exact with OpenVINO
  owning every segment; all ten do. The failure is the three-input `Where` with a FLOAT
  condition, which OpenVINO ran as a native slot region: its selection stage addressed its
  operands by INT64 position, and the lane supplies INT64 compute natively. On a whole-space
  lane the selection now runs on whole operands (truth of the condition in its own compare
  type, operands broadcast into the output, one `SELECT`), with no INT64 region and no `TAKE`
  (`IndexedWriteStageHooks.h`). CPU build 27 carries it: 21 run, 0 failures, the FLOAT, UINT32
  and INT32 conditions compiled by OpenVINO and bit-exact. The same change is expected to
  remove the `openvino:NPU` "addresses in exact INT64" decline and the oneDNN Graph "supplied
  OFFSET" cell for this form; neither is measured.
- `DspOpenVinoWhereNpCoordinatesTest`, CPU build 26: 2 run, 2 failures. The lane's
  coordinate reason read `CoordinateCompactionContract::fitsInt32Carrier`, which only the
  shape-only describer stated; the dispatch's describer left it false, so the lane refused
  every coordinate call. Both describers now state the carrier facts through one helper
  (`CoordinateCompactionContract.cpp`). CPU build 27 carries it: OpenVINO admits the slot and
  builds the island, and `compile_model` then refuses it (2 errors): the lane held its INT64
  `NonZero` against the plugin's precision pass, and the plugin's `NonZero` node writes 32-bit
  coordinates only. The coordinates are no longer held; the plugin computes them in 32 bits
  and returns the stated INT64, exact because the lane admits only a condition whose
  coordinate matrix fits the 32-bit carrier (`OpenVinoKernelExprLane.cpp`, saved, not yet
  built).

## Consequences

- Segment splitting and coverage numbers no longer depend on message wording.
- A routing rule that cannot match is an error when it is set.
- A numerics or policy change cannot leave a decision cached under the old value.
- Phase 1a changes return types in widely included headers (`KernelExprEmitter.h`,
  `KernelTemplates.h`, `RowDispatchTemplates.h`, `RowDispatch.h`), so it costs one wide native
  rebuild per artifact.
- Until Phase 1c the text classifier and the typed verdict coexist. That is deliberate: the
  census proves they agree on every (lane, row, dtype) cell before the text path is removed.
- Lane predicates that still return prose are reported as `UNCLASSIFIED`. That count is a
  worklist, not a coverage number.

## Completion gates

- Phase 1b: `KernelSpecCatalogConsistencyTest` reports zero `ROUTE_VERDICT_MISMATCH` issues on
  the CPU, CUDA and Vulkan artifacts.
- Phase 1c: no `find(`, `compare(` or equality test on admission text remains in
  `RowDispatchTemplates.h`, `RowDispatch.cpp` or `KernelLaneCoverage.cpp`; the census
  (verdict, cause, route) of every cell is unchanged against the Phase 1b run; the DSP regression
  gate in `AGENTS.md` passes.
- Each later phase states its own gate when it starts.

## 2026-11-13 compute-type migration: one supply marker, `admissionSuppliesComputeType`

A node's compute scope is now a `DataType` (`ExprNode::computeType`, `KernelExpr.h:632`; ADR 0141,
0154), so the supply that answers "this lane cannot compute that scope" is keyed by the type, not
by a width. The helper that builds the supply verdict is `admissionSuppliesComputeType(laneName,
DataType)` and it is the only one: `KernelExprEmitter.h:617-621` returns
`RouteVerdict::supply(RouteCause::SUPPLY_PRECISION, ...)` with the fixed
`uncomputablePrecisionMarker()` text (`:616`), which `suppliedTokenOf`
(`RowDispatchTemplates.h:239-245`) recognizes. The earlier width-keyed `admissionSuppliesPrecision`
no longer exists. Its callers use the new helper: the OpenVINO node policy and type bindings
(`cpu/OpenVinoKernelExprLane.cpp:2828`, `:2832`, `:2861`, `:2869`, `:3244`), oneDNN Graph
(`cpu/OneDnnGraphKernelExprLane.cpp:547`, `:568`), and the attention / random stage hooks
(`kernelspec/AttentionStageHooks.h:1563`, `kernelspec/RandomStageHooks.h:275`). The route cause
keeps its name, `SUPPLY_PRECISION` (`RouteVerdict.h:62`); only the helper changed, so the typed
verdict, the prefix and the census are unaffected. A source lint
(`ExprNodeComputeTypeContractTest`, `platform-tests/src/test/java/org/nd4j/dsp/model/`) forbids
the removed identifier from reappearing.
