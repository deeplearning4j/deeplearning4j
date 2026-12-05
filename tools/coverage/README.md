# Op/backend coverage (ADR-0151)

Answers "which ops run on which lane, in which dtypes, and did a test actually run them" from the
native coverage registry (ADR-0141), so nobody has to grep logs or guess.

## Collect

```bash
# One census per backend artifact; collect both GPU families or GPU_PARITY is "not evaluated".
bash tools/coverage/collect.sh --out /tmp/op-coverage --backend cuda --backend vulkan

# An auto-registered JUnit 5 extension enables the native ledger and drains it
# per test whenever nd4j.coverage.dir is set, without editing selected tests.
# Actual recorded lane events, not a passing selector alone, establish execution evidence.
bash tools/coverage/collect.sh --out /tmp/op-coverage --backend cuda \
  --with-tests KernelSpecLaneRowParityTest --with-tests 'Dsp*Test'
```

`collect.sh` runs each backend through `tools/agent-workflow/run_test_batch.sh` (serialized lane,
KernelSpec gate first), passing `--define nd4j.coverage.dir=<out>`, writes `<out>/run.json` with
the git commit and dirty state, then renders `<out>/report/`. To take a census by hand:

```bash
bash tools/agent-workflow/run_test_batch.sh nd4j-cuda-12.9 census \
  --define nd4j.coverage.dir=/tmp/op-coverage -- OpBackendCoverageCensusTest
```

## Report

```bash
python3 tools/coverage/op_coverage.py report /tmp/op-coverage --out /tmp/op-coverage/report
```

| File | Contents |
|---|---|
| `coverage.html` | op x lane matrix, filter by op regex / dtype / gaps / failures / no row; click a cell for per-dtype status, cause and tests |
| `summary.md` | inputs, lane totals, findings per rule, the ops each lane does not cover by decline cause |
| `cells.csv` | one row per artifact x lane x identity x dtype |
| `coverage.json` | the model; input to `query`, `ops`, `check`, `diff` |

## What counts as covered

Coverage is by op, not by dtype cell (ADR-0168 section 8). A lane covers an op when it admits some call
of it: a kernel spec program that compiles there, or a delegation mapping that translates it. The native
op descriptor is the only dtype list, and a call the lane does not take runs on the native op. So:

- a declined dtype cell of a covered op is not a finding and not remaining work; the per-backend report
  counts it under "calls native runs";
- a `DECLINE` finding is raised only for an op no call of which the lane admits;
- a native supply (`SUPPLY`, the lane running the slot's own native op) is not coverage: admission is
  `CENTRAL_TYPED_ADMISSION` alone, and a supply is reported beside it (ADR-0184, `NATIVE_SUPPLY` below);
- there is no dtype-parity rule.

The cell grid still shows every dtype cell with its status and cause.

## Ask questions

```bash
M=/tmp/op-coverage/report/coverage.json
python3 tools/coverage/op_coverage.py ops   $M --op '^gather'                       # lane x dtype grid
python3 tools/coverage/op_coverage.py query $M --lane vulkan --status DECLINED      # what Vulkan declines
python3 tools/coverage/op_coverage.py query $M --cause 'TOKEN_MISSING:*' --format csv
python3 tools/coverage/op_coverage.py query $M --artifact cuda --status ADMITTED_UNTESTED
python3 tools/coverage/op_coverage.py query $M --status DEVICE_UNVERIFIED          # device evidence unavailable; not admission

# Inspect actual raw native observations without dumping the full census/model.
python3 tools/coverage/op_coverage.py observations /tmp/op-coverage/census-cpu.json \
  --identity 'legacy:RANDOM:0' --lane cpu_mlir --dtype I16 --limit 20
```

`observations` accepts census JSON files or directories, validates them through the normal census loader, and
prints the original per-observation fields (including row, input/output/compute signatures, phase flags, and
artifact identifier) with the census artifact/path. Filters are exact. Results are deterministically ordered;
the default limit is 100, and matching, returned, and truncated counts are explicit. It does not rewrite identities,
infer dtype, or remove/alter findings. A census without raw observations returns an empty result.

`DEVICE_UNVERIFIED` means device-specific verification was unavailable on the current host. It is not an
admission, implementation, or coverage claim and is excluded from admitted totals. Without typed admission
evidence the report remains fail-closed; collect a census on the required device to establish support.

`SCOPE_EXCLUDED` (cause `SCOPE_EXCLUDED:<KernelCategory>`) is the opposite case: the lane admits the cell
(`CENTRAL_TYPED_ADMISSION`, counted in admitted totals) but its default compile scope does not run it unless asked
-- Triton compiles only elementwise/identity-like categories by default (ADR-0136 C.7). It is policy, not a decline
or an untested gap, raises no finding, and a test that forces the lane and executes it is `EXECUTED_*` as usual.

`NATIVE_SUPPLY` (census verdict `SUPPLY`, route `NATIVE_SUPPLY`, cause `NATIVE_SLOT:<row>`) is a lane serving the slot
with the slot's own native op (ADR-0184). Admission is `CENTRAL_TYPED_ADMISSION` alone, so a supply is reported beside
admission and never counted as it: the census exports the cell `admitted=false`, and it is in no admitted total, no
decline, no untested gap and no lane "own kernel" figure. Backend reports state it in its own `native-supply` column and
the `nativeRegion` / `suppliedNative*` counts. A test that executes a supply and fails it makes the cell
`NATIVE_SUPPLY_FAIL` (a defect that was never an admission); a census export that flags a `SUPPLY` cell admitted is an
`HONESTY` error. The ledger's `SUPPLY` execution mode only names how a test ran a cell.

## Separate semantic, lowering, and vendor-inventory evidence

The normal census remains backward compatible. New native census exports include per-identity/dtype
`native.centralProgramEvidence`; the report consumes this directly to derive artifact-scoped shared-program
semantics. A registered row or dtype admission cell is not proof of a shared KernelSpec program, a lowering
primitive, or a vendor-library implementation. Only lowering/vendor evidence not already in the census needs
the optional source-audited inventory:

```bash
python3 tools/coverage/op_coverage.py report /tmp/op-coverage \
  --layer-inventory /tmp/op-coverage/layer-inventory.json --out /tmp/op-coverage/report
```

The optional JSON uses schema `dl4j.op-coverage.layers` (version 1). Its `nativeOps` section remains supported
for older census producers lacking central program evidence; when both sources exist, contradictory manual
claims are rejected and producer evidence is authoritative.

Native primitive declaration reports may optionally include per-lane family-universe markers:
`PRIMITIVE_DECL_UNIVERSE <lane> EXPR <count>` and
`PRIMITIVE_DECL_UNIVERSE <lane> TENSOR <count>`. A matching unique declaration-row count, with no `NOT_RUN`
row, permits a **family declaration coverage** ratio of `(TRANSLATED + COMPOSED) / count`. This denominator
describes only that enum family for that artifact/lane; it is not the complete framework lowering-token universe,
and the ratio says nothing about typed admission, numerical implementation, compilation, or execution. Older
reports without markers retain observed declaration rows but have an unavailable family denominator. Missing
callbacks, `NOT_RUN`, duplicate rows/markers, and count mismatches do not yield a ratio. EXPR and TENSOR remain
separate; DTYPE declarations, native-op semantics, and vendor inventories are not part of these denominators.

`native.centralProgramEvidence` v1 is emitted by `KernelLaneCoverage.cpp` from
`dispatchSlot(sample).hasProgram()` before lane admission. It declares the `native identity x native descriptor dtype` unit and one status entry per native identity/dtype: `SHARED_PROGRAM`, `NO_ROW`, `NO_SHARED_PROGRAM`, or `UNKNOWN`. The consumer validates identity metadata, dtype masks, completeness flags, cardinality, duplicate keys, statuses, and summary counts. Declarable aliases deduplicate by primary name; legacy family/op identities remain distinct. Any proven shared-program dtype establishes a known-implemented unique op, even if another dtype is unknown. An op without a program is known only when its complete dtype/alias evidence is `NO_ROW` or `NO_SHARED_PROGRAM`. Missing or unknown evidence is never counted as false/zero. The exact headline count appears only when the producer reports a complete, fully classified matrix; otherwise the report shows the known implemented lower bound, unresolved ops, and unknown dtype entries. Results remain artifact-scoped; a global count appears only when artifacts have the same canonical identity sets and per-op classifications.

The optional inventory's other supported sections are:

* `nativeOps`: `{complete, source, ops}`; each op has a census `identity`, boolean
  `hasSharedKernelSpecProgram`, and per-op `evidence`. A complete list has one entry per unique native op;
  declarable aliases are deduplicated by primary name. `registeredNativeOps` is the denominator; only this
  explicit field supports the implemented-program numerator. Missing-row counts and rows with a proven false
  program field are separate measures.
* `lowering`: `tokenUniverse: {complete, source, tokens}` enumerates framework translation primitives; each
  token has `token`, `family` (for example Expr, Tensor, Program, control-flow, or storage), and `evidence`.
  `targets` are scoped by both `artifact` and `lane`, and include `{complete, source, tokenStatuses}`. Each
  status identifies a token and is `EMIT`, `EXPAND`, or `UNSUPPORTED`, with evidence and optional census
  identity names in `affectedOps`. Complete target maps classify every token; unsupported primitives are
  grouped separately from op admission.
* `delegation`: entries are scoped by `artifact` and `lane`, and include `library`, `version`, optional exact
  `inventory: {complete, source, operations: [{operation, implemented, evidence}]}`, where `implemented`
  is explicit and evidence points to the implementation (not merely a source/API enum), plus `mappings`,
  `mappingDefinition`, and `mappingCountUnit`. Delegation is the vendor operation list plus automatic
  translation (ADR-0184), so the mapping modes are `DELEGATE` and `MAPPED_TRANSLATE`, and both require an exact
  `vendorOperation`. A `SUPPLY` mapping is rejected: a lane running the slot's own native op is a native supply,
  never a delegation mapping. The inventory count is null unless the exact backend-library inventory is complete.
  Mapping/census counts never imply that the library's entire implementation inventory is known.
  A delegation lane's route counts come from the census `COVERAGE_LANE_ROUTES` line and are reported as
  `translatedCells` (`translated` + `mapped_translate` + `delegated`) with `nativeSupplyCells` (`native`) apart;
  native supply never joins the translated count.

Without source proof, lowering and vendor-inventory layers remain `UNAVAILABLE` with null counts rather than
inferring implementation from row registration, admission, source enumeration, or emitter tokens. When a census
lacks `centralProgramEvidence`, its shared-semantics layer also remains `UNAVAILABLE`. Per-artifact Triton (CPU
versus CUDA) inventories remain separate. Existing `coverage.json`, cell statuses, HTML, and ledger qualification
are retained; registration/admission never becomes compiled or executed numerical evidence.

## Primitives view (ADR-0151 addendum)

Everything above is keyed by native **op identity** (KernelSpec rows). The primitives view
answers a different, finer-grained question: of the 79 scalar `ExprOp` primitives
(`libnd4j/include/graph/kernelspec/KernelExpr.h`) and 21 `TensorOp` primitives
(`libnd4j/include/graph/kernelspec/KernelTemplates.h`), which ones does each lane *declare*
realized (`TRANSLATED`/`COMPOSED`) vs. decline (`NOT_TRANSLATED`), and which of those are backed
by a real *executed* per-lane test case, as opposed to merely declared?

Collect both layers before reporting:

```bash
# 1. The declaration + native-vs-reference conformance report: OpBackendCoverageCensusTest
#    already writes "primitiveDeclarationReport"/"primitiveConformanceReport" into each
#    census-*.json -- no extra collection step beyond the normal census above.

# 2. Per-lane EXECUTION evidence: KernelPrimitiveConformanceTest's own parameterized cases
#    (namedLanePrimitiveConformance, witnessPrimitiveConformance), recorded automatically by
#    TestResultRecorderExtension to ~/.dl4j/test-results/*.jsonl for every platform-tests run.
cd platform-tests && /path/to/mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
  -Dtest=KernelPrimitiveConformanceTest
```

Then join both into the report:

```bash
python3 tools/coverage/op_coverage.py report /tmp/op-coverage \
  --test-results ~/.dl4j/test-results --out /tmp/op-coverage/report
```

`--test-results` accepts one or more `.jsonl` files or directories of them. Without it, every
primitive that a lane declares realized is reported `DECLARED_UNEXECUTED` (declaration is never
treated as execution).

Outputs: a `## Primitives` section in `summary.md`, a `"primitives"` section in `coverage.json`
(own `schemaVersion`, see `PRIMITIVES_SCHEMA_VERSION`), and `primitives.csv` (one row per
artifact x lane x family x primitive x dtype). Query it directly:

```bash
python3 tools/coverage/op_coverage.py primitives $M --lane triton --state LANE_DEFECT
python3 tools/coverage/op_coverage.py primitives $M --primitive '^LGAMMA$' --format csv
```

Per `(artifact, lane, family, primitive)`, exactly one state:

| State | Meaning |
|---|---|
| `LANE_VERIFIED` | declared realized, and >=1 real per-lane case passed with none failing |
| `LANE_DEFECT` | >=1 per-lane case failed -- overrides declaration and any passing case |
| `DECLARED_UNEXECUTED` | declared realized, but no per-lane case evidence exists yet |
| `REJECTED` | the lane declares `NOT_TRANSLATED` (or `DECLINED` for a DTYPE cell) |
| `NOT_RUN` | the lane has no hook at all for this primitive family in this build |
| `UNAVAILABLE` | case evidence exists for a (artifact, lane, family, primitive) this build's own declaration report never named (e.g. evidence from a different build) |

`~/.dl4j/test-results/*.jsonl` accumulates evidence across many days and many builds, so a
state is never a blind union of every case ever recorded for that cell:

1. Evidence is first deduplicated to the single latest-by-timestamp (`"ts"`) record per concrete
   case (artifact/backend + test method + display name -- which already encodes lane/family/
   primitive/dtype/row): a rerun of the same case on a later day always supersedes an earlier one.
2. Those per-case-latest records are then grouped by the primitive cell they attribute to, and
   the cell's evidence is restricted to whichever single build (the record's `"commit"` field)
   has the most recent contributing record -- evidence from any other, older build for that same
   cell is excluded from the state, never mixed with the winning build's evidence, and reported
   separately as `staleEvidence`/`staleEvidenceCount` in `coverage.json` (so a primitive fixed by
   a later build eventually reports `LANE_VERIFIED`, not a permanent `LANE_DEFECT` from an old
   failure, and vice versa for a primitive broken by a later build).
3. A record with no parseable `"ts"` can never outrank a timestamped one in either step; if every
   candidate record genuinely lacks a timestamp, the first one scanned is kept and
   `recordsWithoutTimestamp` reports how often this happened. A record with no `"commit"` (no
   build identity) is its own build bucket (never merged with a build that does have a commit);
   `recordsWithoutBuildIdentity` reports how often that happened. Each cell's winning commit is
   exposed as `evidenceCommit`.

Per-lane case evidence is attributed from `KernelPrimitiveConformanceTest`'s own JUnit display
names, never guessed: `namedLanePrimitiveConformance` cases are `{LANE}/{row}/{DataType}` (plus
an optional `/{verdict}` suffix) and are mapped to a primitive through the native
`PRIMITIVE_PROBE_TARGET` table; `witnessPrimitiveConformance` cases already embed the primitive
directly, `{LANE}/{EXPR|TENSOR}/{primitive}/{DataType}/{row}`, and `WITNESS_GAP:{EXPR|TENSOR}/{primitive}`
cases name a primitive with no registered row's body using it at all (always skipped, never
executed -- these populate `noProbeRow`). A case this tool cannot parse into one of those shapes
is counted in `unattributedCases`, never silently dropped.

`PRIMITIVE_CELL`/`CONVERSION_CELL` rows in `primitiveConformanceReport` are native-vs-reference
only (no lane is involved) and are reported as `nativeReferenceByPrimitive`/`conversions`, tagged
`NATIVE_REFERENCE_MATCH`/`NATIVE_REFERENCE_MISMATCH` -- never conflated with the per-lane
execution states above.

`check --baseline`/`diff` additionally flag `PRIMITIVE_LANE_REGRESSED` (was `LANE_VERIFIED`, now
anything else) and `PRIMITIVE_LANE_DEFECT_NEW` (a new `LANE_DEFECT`) the same way they flag
`ADMISSION_LOST`/`CELL_REMOVED` for the op-identity view.

## Gate

```bash
python3 tools/coverage/op_coverage.py check $M                      # fail on any error-severity finding
python3 tools/coverage/op_coverage.py check $M --rule GPU_PARITY    # fails if parity was not evaluated
python3 tools/coverage/op_coverage.py check $M --baseline base.json # fail only on regressions/new findings
python3 tools/coverage/op_coverage.py diff  base.json $M
```

Statuses, rules and input schemas are defined in ADR-0151 and at the top of `op_coverage.py`.
Tests: `python3 -m unittest tools/coverage/test_op_coverage.py`.
