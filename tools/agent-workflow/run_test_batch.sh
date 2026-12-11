#!/usr/bin/env bash
# Canonical serialized correctness batch. Use tracked code, never /tmp copies.
# Usage: run_test_batch.sh <backend> <tag> [--continue-on-failure]
#        [--expected-count N] [--benchmark-selector SELECTOR]...
#        [--define NAME=VALUE]... [--gate] [--delta] -- SELECTOR...
# --gate runs the full KernelSpec registration gate (kernelspec_gate.sh, ~1 h on device
# backends) before the stages. It is OFF by default: a targeted batch runs only the selectors it
# names. Run the gate only when the user explicitly asks for it. A bad
# KernelSpec row fails catalog init, so the selected tests themselves fail loudly without it.
# --delta implies --gate (it narrows rows from the gate's catalog report).
# <backend>: cpu|cuda|cuda-cudnn|zluda-miopen|vulkan or an nd4j-* artifactId (see
# workflow_common.sh's workflow_backend()). cuda-cudnn/zluda-miopen select the
# classifier-distinct helper-variant jar native_build.sh's matching flavor installs,
# not a different artifactId.
# SELECTOR may be a bare Surefire selector or one quoted -Dtest=SELECTOR.
# --expected-count checks EACH correctness selector, not the whole batch.
# --define passes -DNAME=VALUE to every correctness/benchmark stage, e.g.
# --define nd4j.coverage.dir=/abs/dir for the native execution ledger (ADR-0151 section 3).
# The gate child gets none of them. The batch takes no lock (the kompile
# harness admits it). It never compiles platform-tests: it refuses to start when sources or jars
# changed since the last pt_test_compile.sh (run that alone first). It also refuses (exit 75,
# nothing ran) while a test compile, or a native build replacing this backend's jars, is alive
# (workflow_guard.sh).
# --delta narrows each KernelSpecLaneRowParityTest selector to the (lane, row) pairs that need a
# run (rowparity_delta.py; README, "Row-parity delta"). After the gate passes, the gate's
# catalog report is compared with the baseline of the last complete run and with the recorded
# per-case results; the narrowed stages get -Dkernelspec.rowParity.rows and -Dtest.cases.match,
# every other selector runs unchanged. An empty delta prints DELTA_EMPTY=true and records each
# row-parity stage in stages.tsv as skipped-delta. The report replaces the baseline
# (${WORKFLOW_DELTA_STATE_DIR:-$HOME/.dl4j/rowparity-baseline}/<backend>/catalog-report.txt) only
# after every row-parity stage finished and a second delta shows no changed or untested pair.
# --delta needs a selector that is exactly KernelSpecLaneRowParityTest (optionally with
# #methods; a list or pattern that names the class is refused), refuses --define of
# kernelspec.rowParity.rows or test.cases.match, and leaves the narrowed stages out of
# --expected-count: their invocation count follows the delta. Exit 4: the delta tool failed.
# --delta reads and extends the shared per-case result store; every other batch writes a private one.
# Shared catalog report (ADR-0202 Decision 6): when the selectors, counted across every stage, name two or
# more classes that read only static catalog-report sections (SHARED_REPORT_CONSUMERS), one fresh JVM renders
# the union of the sections those classes read, once, with the fingerprint of its jars and extracted native
# libraries (stage shared-report, SharedCatalogReportWriterTest), and those stages get
# -Dnd4j.kernelspec.sharedReportFile; each verifies the fingerprint and refuses a mismatch, and none renders a
# section itself. The batch owns nd4j.kernelspec.sharedReportFile and nd4j.kernelspec.sharedReportSections:
# --define of either is refused.
# Shared fork: a stage whose selector names two or more classes, every one on SHARED_FORK_CLASSES, runs them in
# one JVM (-Dsurefire.reuseForks=true; see SHARED_FORK_CLASSES). The batch owns surefire.reuseForks: --define of
# it is refused.
{
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/workflow_common.sh"

# delta helpers: begin (test_rowparity_delta.py runs this block on its own)
# Status of a -Dtest selector, without its -Dtest= prefix, against KernelSpecLaneRowParityTest:
# 0 it is exactly that class (simple or qualified name, optional #methods), 2 it names the class
# inside a list or pattern and so cannot be narrowed by itself, 1 it does not name the class.
delta_selector_kind() {
  local exact='^([A-Za-z_][A-Za-z0-9_]*\.)*KernelSpecLaneRowParityTest(#[^,]*)?$'
  local named='(^|[^A-Za-z0-9_])KernelSpecLaneRowParityTest($|[^A-Za-z0-9_])'
  if [[ $1 =~ $exact ]]; then return 0; fi
  if [[ $1 =~ $named ]]; then return 2; fi
  return 1
}

# Sets DELTA_STATE_ROOT: WORKFLOW_DELTA_STATE_DIR, else $HOME/.dl4j/rowparity-baseline. It must be
# an absolute one-line path that is, or can be created as, a writable directory.
delta_state_root() {
  local anchor
  if [[ -v WORKFLOW_DELTA_STATE_DIR ]]; then
    DELTA_STATE_ROOT=$WORKFLOW_DELTA_STATE_DIR
  else
    [[ -n ${HOME-} ]] || workflow_die 'HOME is unset: set WORKFLOW_DELTA_STATE_DIR for --delta'
    DELTA_STATE_ROOT=$HOME/.dl4j/rowparity-baseline
  fi
  [[ $DELTA_STATE_ROOT == /* && $DELTA_STATE_ROOT != *$'\n'* && $DELTA_STATE_ROOT != *$'\r'* &&
     $DELTA_STATE_ROOT != *$'\t'* ]] ||
    workflow_die 'WORKFLOW_DELTA_STATE_DIR must be an absolute path on one line'
  while [[ $DELTA_STATE_ROOT == */ && $DELTA_STATE_ROOT != / ]]; do DELTA_STATE_ROOT=${DELTA_STATE_ROOT%/}; done
  anchor=$DELTA_STATE_ROOT
  while [[ ! -e $anchor ]]; do
    anchor=${anchor%/*}
    [[ -n $anchor ]] || anchor=/
  done
  [[ -d $anchor && -w $anchor ]] ||
    workflow_die "WORKFLOW_DELTA_STATE_DIR must be, or be creatable under, a writable directory: $DELTA_STATE_ROOT"
}

# Prints one value of the delta tool's JSON result: a top-level key or a dotted path such as
# counts.changed. Booleans print as true/false.
delta_json() {
  python3 -I -c '
import functools, json, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    value = functools.reduce(lambda node, key: node[key], sys.argv[2].split("."), json.load(handle))
print(str(value).lower() if isinstance(value, bool) else value)
' "$1" "$2"
}
# delta helpers: end

[[ $# -ge 4 ]] || workflow_die 'usage: run_test_batch.sh <backend> <tag> [options] -- SELECTOR...'
workflow_backend "$1"
TAG=$2
shift 2
workflow_validate_tag "$TAG"
CONTINUE=false
EXPECTED=
BENCHMARKS=()
DEFINES=()
DELTA=false
GATE=false
while [[ $# -gt 0 && $1 != -- ]]; do
  case "$1" in
    --continue-on-failure) CONTINUE=true; shift ;;
    --expected-count)
      [[ $# -ge 2 ]] || workflow_die '--expected-count requires N'
      workflow_validate_count "$2"
      EXPECTED=$2; shift 2 ;;
    --benchmark-selector)
      [[ $# -ge 2 ]] || workflow_die '--benchmark-selector requires a selector'
      BENCHMARKS+=("$2"); shift 2 ;;
    --define)
      [[ $# -ge 2 ]] || workflow_die '--define requires NAME=VALUE'
      workflow_validate_define "$2"
      [[ ${2%%=*} != nd4j.kernelspec.sharedReportFile ]] ||
        workflow_die '--define may not override batch-owned property: nd4j.kernelspec.sharedReportFile'
      [[ ${2%%=*} != nd4j.kernelspec.sharedReportSections ]] ||
        workflow_die '--define may not override batch-owned property: nd4j.kernelspec.sharedReportSections'
      [[ ${2%%=*} != surefire.reuseForks ]] ||
        workflow_die '--define may not override batch-owned property: surefire.reuseForks'
      DEFINES+=("-D$2"); shift 2 ;;
    --gate) GATE=true; shift ;;
    --delta) DELTA=true; shift ;;
    *) workflow_die "unknown option: $1" ;;
  esac
done
if [[ $DELTA == true ]]; then GATE=true; fi
# The defines the user passed, before the batch adds its own (the private result store): the gate's JVM
# may write the batch's shared catalog report only when there are none (see GATE_SHARED_DEFINES).
USER_DEFINE_COUNT=${#DEFINES[@]}
[[ $# -ge 2 && $1 == -- ]] || workflow_die 'provide -- followed by at least one correctness selector'
shift
SELECTORS=("$@")
# Validate all input before starting the gate.
for selector in "${SELECTORS[@]}" "${BENCHMARKS[@]}"; do
  selector=${selector#-Dtest=}
  [[ -n $selector && $selector != -* && $selector != *$'\n'* && $selector != *$'\r'* && $selector != *$'\t'* ]] ||
    workflow_die 'selectors must be nonempty Surefire selectors (quote wildcards)'
done
# delta validation: begin (test_rowparity_delta.py runs this block on its own)
DELTA_STAGES=0
DELTA_STAGES_RUN=0
DELTA_STAGES_SKIPPED=0
DELTA_RESULTS_DIR=
if [[ $DELTA == true ]]; then
  for selector in "${SELECTORS[@]}"; do
    kind=0
    delta_selector_kind "${selector#-Dtest=}" || kind=$?
    case $kind in
      0) DELTA_STAGES=$((DELTA_STAGES + 1)) ;;
      2) workflow_die "--delta cannot narrow selector '$selector': it names KernelSpecLaneRowParityTest inside a list or pattern; give the class its own selector" ;;
    esac
  done
  (( DELTA_STAGES > 0 )) ||
    workflow_die '--delta needs a correctness selector that is exactly KernelSpecLaneRowParityTest'
  for define in "${DEFINES[@]}"; do
    name=${define#-D}
    name=${name%%=*}
    case $name in
      kernelspec.rowParity.rows|test.cases.match)
        workflow_die "--delta owns -D$name: do not pass it with --define" ;;
      dl4j.test.results.disabled)
        flag=${define#*=}
        [[ ${flag,,} != true ]] ||
          workflow_die '--delta reads the per-case results, so --define dl4j.test.results.disabled=true would leave it none' ;;
      dl4j.test.results.dir)
        DELTA_RESULTS_DIR=${define#*=} ;;
    esac
  done
  [[ -z $DELTA_RESULTS_DIR || $DELTA_RESULTS_DIR == /* ]] ||
    workflow_die "--define dl4j.test.results.dir must be an absolute directory: $DELTA_RESULTS_DIR"
  delta_state_root
fi
# delta validation: end
workflow_maven
# The stages read platform-tests/target and this backend's jars. LOW batches bypass the harness lane,
# so refuse here while a test compile or a native build replacing those jars is alive (workflow_guard.sh).
source "$WORKFLOW_DIR/workflow_guard.sh"
workflow_refuse_if_live run_test_batch.sh ptc any
workflow_refuse_if_live run_test_batch.sh build "$WORKFLOW_BACKEND"
workflow_require_current_test_classes "$WORKFLOW_BACKEND" "$TAG" "${DEFINES[@]}"
workflow_logs test-batch "$TAG"
BATCH_LOG_DIR=$WORKFLOW_LOG_DIR
# The stages' Maven properties. A batch also gets a result store of its own below its log
# directory and tallies only that (workflow_private_results); the gate child below does the same
# with its own log directory. --delta reads and extends the shared per-case result store instead.
WORKFLOW_TEST_DEFINES=("${DEFINES[@]}")
WORKFLOW_RESULTS_RUN_ARGS=()
if [[ $DELTA != true ]]; then workflow_private_results; fi
# The stages (and the delta's per-stage resets) start from DEFINES, so the private store joins it.
DEFINES=("${WORKFLOW_TEST_DEFINES[@]}")
SUMMARY="$BATCH_LOG_DIR/stages.tsv"
printf 'stage\tstatus\tselector\tlog\tbackend\n' > "$SUMMARY"
cd -- "$WORKFLOW_REPO/platform-tests"
# No user define is forwarded to the gate: the stages' own properties are not the gate's, and both
# resolve the same jars from the one local Maven repository (~/.m2/repository). The only properties it
# may get are the batch's shared catalog report location and sections (GATE_SHARED_DEFINES, below):
# outputs, not inputs, so kernelspec_gate.sh keeps them out of its reuse key.
# The gate is opt-in (--gate, or implied by --delta). When it runs, a registration failure
# ALWAYS stops the batch. run_gate is called once the shared sections are known, still before every
# stage and before the shared-report writer.
GATE_SHARED_DEFINES=()
run_gate() {
  local status=0
  if [[ $GATE != true ]]; then
    printf 'gate\tskipped\tregistration\t-\t-\n' >> "$SUMMARY"
    printf 'GATE_SKIPPED=true (pass --gate to run the full registration gate)\n'
    return 0
  fi
  workflow_run_logged "$BATCH_LOG_DIR/00-gate.log" "$BASH" \
    "$WORKFLOW_DIR/kernelspec_gate.sh" "$WORKFLOW_BACKEND" "$TAG" "${GATE_SHARED_DEFINES[@]}" || status=$?
  if (( status == 0 )); then
    printf 'gate\t0\tregistration\t%s\t-\n' "$BATCH_LOG_DIR/00-gate.log" >> "$SUMMARY"
    return 0
  fi
  printf 'gate\t%s\tregistration\t%s\t-\n' "$status" "$BATCH_LOG_DIR/00-gate.log" >> "$SUMMARY"
  printf 'BATCH_FAILED=gate SUMMARY=%s\n' "$SUMMARY" >&2
  exit "$status"
}
# Records this stage's log into the coverage ledger's per-class test history, pass or fail.
# A recorder failure stops the batch with exit 3, including continue-on-failure batches.
# A shared-fork stage passes its classes second: the classes a crashed shared fork never started are NOT_RUN.
record_test_ledger() {
  local log=$1 fork_classes=${2-}
  local -a fork_args=()
  if [[ -n $fork_classes ]]; then fork_args=(--shared-fork-classes "$fork_classes"); fi
  if ! python3 "$WORKFLOW_DIR/coverage_ledger.py" tests --log "$log" --backend "$WORKFLOW_BACKEND" --tag "$TAG" \
      "${fork_args[@]}"; then
    printf 'workflow: coverage ledger recording failed for %s (exiting 3)\n' "$log" >&2
    return 3
  fi
  # The emitter (ops), translator (delegation-grid) and primitive (primitives) tallies read this
  # batch's case evidence now, not at the next gate. A batch reads only its own result store and
  # tests entries (--run-dir), never a concurrent batch's.
  # Only a gate run records a catalog. A ledger without one gives ops and delegation-grid nothing to
  # join this batch's evidence to; that is not a recorder failure (--allow-no-catalog). The
  # primitives tally needs no catalog.
  local tally
  local -a tally_args
  for tally in ops delegation-grid primitives; do
    tally_args=()
    if [[ $tally != primitives ]]; then tally_args=(--allow-no-catalog); fi
    if ! python3 "$WORKFLOW_DIR/coverage_ledger.py" "$tally" --tag "$TAG" "${tally_args[@]}" \
        "${WORKFLOW_RESULTS_RUN_ARGS[@]}"; then
      printf 'workflow: %s tally recording failed after %s (exiting 3)\n' "$tally" "$log" >&2
      return 3
    fi
  done
  return 0
}

# delta stages: begin (test_rowparity_delta.py runs this block with stand-ins for Maven and the ledger)
# Row-parity delta (--delta). A failed delta stops the batch with exit 4: no stage may run on a
# selection nobody computed, and no baseline may be written from one.
delta_fail() {
  local status=$1 log=$2
  shift 2
  printf 'workflow: %s\n' "$*" >&2
  printf 'delta\t%s\trow-parity-delta\t%s\t-\n' "$status" "$log" >> "$SUMMARY"
  printf 'BATCH_FAILED=delta SUMMARY=%s\n' "$SUMMARY" >&2
  exit 4
}

# Runs the delta tool on the gate's catalog report and the results store: $1 is the JSON result,
# $2 the tee log. The baseline is passed only once a complete run has left one.
delta_evaluate() {
  local json=$1 log=$2
  local -a command=(python3 -I "$WORKFLOW_DIR/rowparity_delta.py" --backend "$WORKFLOW_BACKEND"
    --current "$DELTA_REPORT" --json "$json")
  if [[ -f $DELTA_BASELINE ]]; then command+=(--previous "$DELTA_BASELINE"); fi
  if [[ -n $DELTA_RESULTS_DIR ]]; then command+=(--results-dir "$DELTA_RESULTS_DIR"); fi
  workflow_run_logged "$log" "${command[@]}"
}

# Before the stages: finds the gate's catalog report (the gate prints its own log directory into
# its log, and writes or, for a reused pass, copies catalog-report.txt there) and computes the delta.
delta_prepare() {
  local gate_dir= line status=0 baseline=none
  local log=$BATCH_LOG_DIR/00-delta.log json=$BATCH_LOG_DIR/delta.json
  while IFS= read -r line || [[ -n $line ]]; do
    if [[ $line == WORKFLOW_LOG_DIR=* ]]; then gate_dir=${line#WORKFLOW_LOG_DIR=}; break; fi
  done < "$BATCH_LOG_DIR/00-gate.log"
  DELTA_REPORT=$gate_dir/catalog-report.txt
  if [[ -z $gate_dir || ! -s $DELTA_REPORT ]]; then
    delta_fail 1 - "no catalog report: the gate log $BATCH_LOG_DIR/00-gate.log names no WORKFLOW_LOG_DIR that holds catalog-report.txt"
  fi
  DELTA_BASELINE=$DELTA_STATE_ROOT/$WORKFLOW_BACKEND/catalog-report.txt
  if [[ -n $DELTA_RESULTS_DIR ]]; then
    mkdir -p -- "$DELTA_RESULTS_DIR" || delta_fail 1 - "cannot create the results directory $DELTA_RESULTS_DIR"
  fi
  delta_evaluate "$json" "$log" || status=$?
  if (( status != 0 )); then
    delta_fail "$status" "$log" "rowparity_delta.py failed with status $status: $log"
  fi
  DELTA_EMPTY=$(delta_json "$json" empty) && DELTA_ROWS=$(delta_json "$json" rows_csv) &&
    DELTA_MATCH=$(delta_json "$json" match) && DELTA_PAIRS=$(delta_json "$json" counts.run) ||
    delta_fail 1 "$log" "cannot read the delta result $json"
  if [[ $(delta_json "$json" match_oversize) == true ]]; then
    delta_fail 1 "$log" "the delta selects $DELTA_PAIRS pairs and its match regex is $(delta_json "$json" match_bytes) bytes, more than one command-line argument carries: run the class without --delta"
  fi
  printf 'delta\t0\trow-parity-delta\t%s\t-\n' "$log" >> "$SUMMARY"
  if [[ -f $DELTA_BASELINE ]]; then baseline=$DELTA_BASELINE; fi
  printf 'DELTA_REPORT=%s\nDELTA_BASELINE=%s\nDELTA_RESULT=%s\nDELTA_PAIRS=%s\n' \
    "$DELTA_REPORT" "$baseline" "$json" "$DELTA_PAIRS"
  if [[ $DELTA_EMPTY == true ]]; then printf 'DELTA_EMPTY=true\n'; fi
}

# After the correctness stages: the report becomes the baseline once every row-parity stage ran
# (or was skipped by an empty delta) and a second delta finds neither a changed nor an untested
# pair. Failing pairs do not block it: the results store tracks those. An aborted run therefore
# never hides a census change.
delta_finish() {
  local log=$BATCH_LOG_DIR/99-delta-after.log json=$BATCH_LOG_DIR/delta-after.json
  local status=0 changed untested
  if (( DELTA_STAGES_RUN + DELTA_STAGES_SKIPPED < DELTA_STAGES )); then
    printf 'DELTA_BASELINE_KEPT=%s REASON=row-parity-stage-not-run\n' "$DELTA_BASELINE"
    return 0
  fi
  delta_evaluate "$json" "$log" || status=$?
  if (( status != 0 )); then
    delta_fail "$status" "$log" "rowparity_delta.py failed with status $status after the stages: $log"
  fi
  changed=$(delta_json "$json" counts.changed) && untested=$(delta_json "$json" counts.untested) ||
    delta_fail 1 "$log" "cannot read the delta result $json"
  if (( changed != 0 || untested != 0 )); then
    printf 'DELTA_BASELINE_KEPT=%s REMAINING_CHANGED=%s REMAINING_UNTESTED=%s\n' \
      "$DELTA_BASELINE" "$changed" "$untested"
    return 0
  fi
  mkdir -p -- "${DELTA_BASELINE%/*}" && cp -- "$DELTA_REPORT" "$DELTA_BASELINE.tmp.$$" &&
    mv -f -- "$DELTA_BASELINE.tmp.$$" "$DELTA_BASELINE" ||
    delta_fail 1 "$log" "cannot write the baseline $DELTA_BASELINE"
  printf 'DELTA_BASELINE_PROMOTED=%s\n' "$DELTA_BASELINE"
}

# Shared catalog report (ADR-0202 Decision 6). Each consumer class reads only static report sections
# (registered rows, COVERAGE / COVERAGE_PROFILE cells, COVERAGE_EXPECTED, COVERAGE_NATIVE, COVERAGE_BUILD*,
# catalog issues, the census document), and reads them under the batch's default dispatch state, never
# per-JVM runtime evidence (COVERAGE_OBSERVED). An entry is <class>:<the sections it reads>. Surefire forks
# one JVM per test class (reuseForks=false), so without the file every consumer class of every stage re-runs
# the coverage sweep (~15 min on nd4j-native). The writer renders the union of the named classes' sections
# once; the whole catalog report (full) only for a class that scans every section; the census and the coverage section read one native cell cache, so
# carrying both costs one sweep. A class that reads KernelSpecContract's whole census (allCoverageCells,
# coverage, admits) lists census and installs it (SharedCatalogReport.useSharedCoverageCensus), or its JVM
# sweeps the whole census again at the first read. export is the whole report's coverage export document
# (kernelSpecCatalogReport(exportPath)), rendered after full. KernelLaneCoverageTest reads full, export and
# coverage from the file; its per-JVM runtime evidence (observedCoverageReport, COVERAGE_EVIDENCE) stays
# local. ScopedCoverageReportWitnessTest compares its own JVM's fresh scoped renders with the file: the
# writer stage itself is the batch's one fresh==shared witness (it reads every section back, and when it
# writes full it runs ScopedCoverageReportWitnessTest's two same-process whole-report witnesses).
# runtime_agreement is every lane's COVERAGE_LANE_TOTALS / COVERAGE_RUNTIME_(DIS)AGREEMENT lines
# (kernelSpecRuntimeAgreementReport(""), the coverage section's own identity cells). Deliberately
# not listed (it renders locally): DeviceTypeLegalizationTest (reads the coverage section after
# allowHelpers(false), a dispatch-epoch input of the sweep). KernelSpecCatalogConsistencyTest reads full and
# reference as a stage; as the gate's child it gets no file to read, and it is the batch's writer when the
# gate writes the file (below).
# With one consumer class the writer JVM would cost what it saves, so it runs for two or more. The file lives
# in this batch's log directory: every batch writes its own from the jars it runs.
SHARED_REPORT_CONSUMERS=(
  KernelSpecContractTest:inventory,coverage,census
  KernelExprLaneDtypeParityTest:census
  TpuLaneCoverageListedTest:census
  KernelSpecLegacyIdentityParityTest:coverage
  CoverageKeyBaselineTest:coverage,census
  DelegationCatalogParityTest:census
  KernelSpecLaneRowParityTest:inventory,coverage,census
  KernelSpecLaneTableCoherenceTest:inventory,consistency,coverage
  KernelExprTypePlanTest:full
  KernelLaneCoverageTest:full,export,coverage,census
  ScopedCoverageReportWitnessTest:full,export,coverage,census
  KernelLaneCoverageRuntimeInvariantTest:runtime_agreement,census
  KernelSpecCatalogConsistencyTest:full,reference
  OpCoverageLedgerTest:export
)
# SharedCatalogReport's section names, in the order its writer renders them.
SHARED_REPORT_SECTION_ORDER=(full export consistency coverage reference runtime_agreement census inventory)
SHARED_REPORT_FILE=
SHARED_REPORT_SECTIONS=
# Status 0 when the selector (without -Dtest=) names a consumer class. A --delta stage narrowed to rows reads
# row sweeps, never the shared sections, so it names none.
shared_report_consumer() {
  local entry pattern
  if [[ $DELTA == true ]] && delta_selector_kind "$1"; then return 1; fi
  for entry in "${SHARED_REPORT_CONSUMERS[@]}"; do
    pattern='(^|[^A-Za-z0-9_])'"${entry%%:*}"'($|[^A-Za-z0-9_])'
    if [[ $1 =~ $pattern ]]; then return 0; fi
  done
  return 1
}
# Shared fork (ADR-0202 Decision 6). Surefire starts a fresh JVM per test class (surefire.reuseForks=false,
# platform-tests/pom.xml): a crash takes down one class, and no class inherits the process state another changed.
# A stage whose selector names two or more classes, every one listed here, runs them in one JVM instead
# (-Dsurefire.reuseForks=true), so what they compute in process (the primitive declaration report, the installed
# shared census, the emission-probe verdicts) is computed once per stage, not once per class. A class is listed
# only when it changes no process state: SharedCatalogReportBypassGuardTest#everySharedForkClassLeavesProcessStateAlone
# scans each listed class's source and fails closed (no single source, a base class, @Isolated, a state-changing
# call, or a test that assumes a fresh JVM). The stage's fork timeout is the per-class budget times its classes.
# When the shared JVM crashes, every listed class it never started is recorded NOT_RUN
# (coverage_ledger.py tests --shared-fork-classes), never silently absent. A pattern is never a shared stage.
SHARED_FORK_CLASSES=(
  KernelSpecContractTest
  CoverageKeyBaselineTest
  KernelSpecLaneTableCoherenceTest
  KernelExprTypePlanTest
  KernelPrimitiveConformanceTest
  KernelPrimitiveAllLaneConformanceTest
  KernelPrimitiveLaneTierTest
  KernelPrimitiveTransientLaneProbeTest
  PoolRegionVocabularyTest
)
# The per-class fork budget: test.fork.timeout.seconds as --define passed it, else platform-tests/pom.xml's default.
SHARED_FORK_CLASS_TIMEOUT=3600
for fork_define in "${DEFINES[@]}"; do
  if [[ $fork_define == -Dtest.fork.timeout.seconds=* ]]; then SHARED_FORK_CLASS_TIMEOUT=${fork_define#*=}; fi
done
[[ $SHARED_FORK_CLASS_TIMEOUT =~ ^[1-9][0-9]*$ ]] ||
  workflow_die "--define test.fork.timeout.seconds must be a positive whole number of seconds: $SHARED_FORK_CLASS_TIMEOUT"
SHARED_FORK_STAGE_CLASSES=
SHARED_FORK_STAGE_COUNT=0
# Status 0 when the selector (without -Dtest=) names two or more distinct classes, simple or qualified, with or
# without #methods, and every one is on SHARED_FORK_CLASSES; SHARED_FORK_STAGE_CLASSES is then their simple names
# joined by commas and SHARED_FORK_STAGE_COUNT their number.
shared_fork_stage() {
  local item name entry listed seen=, count=0
  local -a items=()
  SHARED_FORK_STAGE_CLASSES=
  SHARED_FORK_STAGE_COUNT=0
  if [[ $1 == *[*%?!\[]* ]]; then return 1; fi
  IFS=, read -r -a items <<< "$1"
  for item in "${items[@]}"; do
    name=${item%%#*}
    name=${name##*.}
    listed=
    for entry in "${SHARED_FORK_CLASSES[@]}"; do
      if [[ $entry == "$name" ]]; then listed=$name; break; fi
    done
    if [[ -z $listed ]]; then SHARED_FORK_STAGE_CLASSES=; return 1; fi
    if [[ $seen == *,"$name",* ]]; then continue; fi
    seen+=$name,
    SHARED_FORK_STAGE_CLASSES+=${SHARED_FORK_STAGE_CLASSES:+,}$name
    count=$((count + 1))
  done
  if (( count < 2 )); then SHARED_FORK_STAGE_CLASSES=; return 1; fi
  SHARED_FORK_STAGE_COUNT=$count
}
# Counted across every stage, not within one: each (stage, consumer class) pair is its own JVM, so two
# classes in one stage and one class in two stages both render twice without the file.
shared_report_classes=0
declare -A shared_report_wanted=()
for selector in "${SELECTORS[@]}"; do
  selector=${selector#-Dtest=}
  if [[ $DELTA == true ]] && delta_selector_kind "$selector"; then continue; fi
  for entry in "${SHARED_REPORT_CONSUMERS[@]}"; do
    pattern='(^|[^A-Za-z0-9_])'"${entry%%:*}"'($|[^A-Za-z0-9_])'
    if [[ ! $selector =~ $pattern ]]; then continue; fi
    shared_report_classes=$((shared_report_classes + 1))
    IFS=, read -r -a entry_sections <<< "${entry#*:}"
    for section in "${entry_sections[@]}"; do shared_report_wanted[$section]=1; done
  done
done
for section in "${SHARED_REPORT_SECTION_ORDER[@]}"; do
  if [[ -n ${shared_report_wanted[$section]:-} ]]; then
    SHARED_REPORT_SECTIONS+=${SHARED_REPORT_SECTIONS:+,}$section
  fi
done
# The gate's JVM renders the whole report anyway, so in a --gate batch it writes the shared file itself
# (KernelSpecCatalogConsistencyTest's @AfterAll, through the writer's own witnessed path) when one consumer
# class or more reads it and the batch has no user --define: the gate gets no define, so only then is its
# JVM's dispatch state the stages'. The writer stage is skipped when the gate left the file; it runs
# otherwise (no --gate, a user define, or a reused gate pass, which starts no JVM).
GATE_SHARED_FILE=$BATCH_LOG_DIR/shared-catalog-report.txt
if [[ $GATE == true ]] && (( shared_report_classes >= 1 && USER_DEFINE_COUNT == 0 )); then
  GATE_SHARED_DEFINES=(--define "nd4j.kernelspec.sharedReportFile=$GATE_SHARED_FILE"
    --define "nd4j.kernelspec.sharedReportSections=$SHARED_REPORT_SECTIONS")
fi
run_gate
if [[ $DELTA == true ]]; then delta_prepare; fi
if (( ${#GATE_SHARED_DEFINES[@]} )) && [[ -s $GATE_SHARED_FILE ]]; then
  SHARED_REPORT_FILE=$GATE_SHARED_FILE
  printf 'shared-report\t0\tgate:KernelSpecCatalogConsistencyTest\t%s\t-\n' "$BATCH_LOG_DIR/00-gate.log" >> "$SUMMARY"
  printf 'SHARED_CATALOG_REPORT=%s CONSUMER_CLASSES=%s SECTIONS=%s WRITER=gate\n' "$SHARED_REPORT_FILE" \
    "$shared_report_classes" "$SHARED_REPORT_SECTIONS"
elif (( shared_report_classes >= 2 )); then
  SHARED_REPORT_FILE=$BATCH_LOG_DIR/shared-catalog-report.txt
  WORKFLOW_TEST_DEFINES=("${DEFINES[@]}" "-Dnd4j.kernelspec.sharedReportFile=$SHARED_REPORT_FILE"
    "-Dnd4j.kernelspec.sharedReportSections=$SHARED_REPORT_SECTIONS")
  status=0
  WORKFLOW_STAGE_BACKEND=-
  workflow_test_stage "$BATCH_LOG_DIR/00-shared-report.log" SharedCatalogReportWriterTest 1 || status=$?
  printf 'shared-report\t%s\tSharedCatalogReportWriterTest\t%s\t%s\n' "$status" \
    "$BATCH_LOG_DIR/00-shared-report.log" "$WORKFLOW_STAGE_BACKEND" >> "$SUMMARY"
  if (( status != 0 )) || [[ ! -s $SHARED_REPORT_FILE ]]; then
    printf 'BATCH_FAILED=shared-report SUMMARY=%s\n' "$SUMMARY" >&2
    exit $(( status != 0 ? status : 1 ))
  fi
  printf 'SHARED_CATALOG_REPORT=%s CONSUMER_CLASSES=%s SECTIONS=%s\n' "$SHARED_REPORT_FILE" \
    "$shared_report_classes" "$SHARED_REPORT_SECTIONS"
fi
FAILED=0
STAGE=0
for selector in "${SELECTORS[@]}"; do
  STAGE=$((STAGE + 1))
  selector=${selector#-Dtest=}
  printf -v log '%s/%02d-correctness.log' "$BATCH_LOG_DIR" "$STAGE"
  stage_expected=$EXPECTED
  WORKFLOW_TEST_DEFINES=("${DEFINES[@]}")
  if [[ -n $SHARED_REPORT_FILE ]] && shared_report_consumer "$selector"; then
    WORKFLOW_TEST_DEFINES+=("-Dnd4j.kernelspec.sharedReportFile=$SHARED_REPORT_FILE")
  fi
  stage_fork_classes=
  if shared_fork_stage "$selector"; then
    stage_fork_classes=$SHARED_FORK_STAGE_CLASSES
    stage_fork_timeout=$((SHARED_FORK_CLASS_TIMEOUT * SHARED_FORK_STAGE_COUNT))
    WORKFLOW_TEST_DEFINES+=("-Dsurefire.reuseForks=true" "-Dtest.fork.timeout.seconds=$stage_fork_timeout")
    printf 'SHARED_FORK_STAGE=%s CLASSES=%s TIMEOUT=%s\n' "$STAGE" "$stage_fork_classes" "$stage_fork_timeout"
  fi
  if [[ $DELTA == true ]] && delta_selector_kind "$selector"; then
    if [[ $DELTA_EMPTY == true ]]; then
      printf '%s\tskipped-delta\t%s\t-\t-\n' "$STAGE" "$selector" >> "$SUMMARY"
      printf 'DELTA_STAGE_SKIPPED=%s SELECTOR=%s\n' "$STAGE" "$selector"
      DELTA_STAGES_SKIPPED=$((DELTA_STAGES_SKIPPED + 1))
      continue
    fi
    WORKFLOW_TEST_DEFINES+=("-Dkernelspec.rowParity.rows=$DELTA_ROWS" "-Dtest.cases.match=$DELTA_MATCH")
    stage_expected=
    DELTA_STAGES_RUN=$((DELTA_STAGES_RUN + 1))
    printf 'DELTA_STAGE=%s SELECTOR=%s PAIRS=%s\n' "$STAGE" "$selector" "$DELTA_PAIRS"
  fi
  status=0
  WORKFLOW_STAGE_BACKEND=-
  workflow_test_stage "$log" "$selector" "$stage_expected" || status=$?
  # 143 is SIGTERM from outside the stage (an operator or a harness stopping the run), not a
  # test outcome: recording it would file every class it had not finished as failing. The
  # batch stops there, unrecorded. A SIGKILL (137, the memcg OOM killer included) is a crash
  # the run itself caused and is recorded like any other failure.
  if (( status == 143 )); then
    printf '%s\tinterrupted\t%s\t%s\t%s\n' "$STAGE" "$selector" "$log" "$WORKFLOW_STAGE_BACKEND" >> "$SUMMARY"
    printf 'BATCH_INTERRUPTED=true STAGE=%s NOT_RECORDED=%s SUMMARY=%s\n' "$STAGE" "$log" "$SUMMARY" >&2
    exit 143
  fi
  if ! record_test_ledger "$log" "$stage_fork_classes"; then
    printf '%s\t3\t%s\t%s\t%s\n' "$STAGE" "$selector" "$log" "$WORKFLOW_STAGE_BACKEND" >> "$SUMMARY"
    printf 'BATCH_FAILED=recorder STAGE_STATUS=%s SUMMARY=%s\n' "$status" "$SUMMARY" >&2
    exit 3
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$STAGE" "$status" "$selector" "$log" "$WORKFLOW_STAGE_BACKEND" >> "$SUMMARY"
  if (( status != 0 )); then
    FAILED=1
    if [[ $CONTINUE != true ]]; then break; fi
  fi
done
WORKFLOW_TEST_DEFINES=("${DEFINES[@]}")
if [[ $DELTA == true ]]; then delta_finish; fi
# delta stages: end
if (( FAILED != 0 )); then
  printf 'BATCH_FAILED=correctness BENCHMARKS_SKIPPED=true SUMMARY=%s\n' "$SUMMARY" >&2
  exit 1
fi
for selector in "${BENCHMARKS[@]}"; do
  STAGE=$((STAGE + 1))
  selector=${selector#-Dtest=}
  printf -v log '%s/%02d-benchmark.log' "$BATCH_LOG_DIR" "$STAGE"
  status=0
  WORKFLOW_STAGE_BACKEND=-
  workflow_test_stage "$log" "$selector" || status=$?
  if ! record_test_ledger "$log"; then
    printf '%s\t3\t%s\t%s\t%s\n' "$STAGE" "$selector" "$log" "$WORKFLOW_STAGE_BACKEND" >> "$SUMMARY"
    printf 'BATCH_FAILED=recorder STAGE_STATUS=%s SUMMARY=%s\n' "$status" "$SUMMARY" >&2
    exit 3
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$STAGE" "$status" "$selector" "$log" "$WORKFLOW_STAGE_BACKEND" >> "$SUMMARY"
  if (( status != 0 )); then
    printf 'BATCH_FAILED=benchmark SUMMARY=%s\n' "$SUMMARY" >&2
    exit "$status"
  fi
done
printf 'BATCH_PASSED=true SUMMARY=%s\n' "$SUMMARY"
exit "$?"
}
