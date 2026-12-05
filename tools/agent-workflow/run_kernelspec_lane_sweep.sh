#!/usr/bin/env bash
# Runs the FULL native + graph-lane + primitive + delegation coverage suite into one ledger with
# ONE documented command, then renders the op_coverage.py report over what it just produced.
# /tmp/coverage-remaining-plan.md section 1 names the exact set this closes:
#   Stage 1 (unchanged): KernelSpecLaneRowParityTest once per LaneUnderTest enum constant, each as
#     its own run_test_batch.sh invocation (one lane per stage, one log per lane) -- see
#     /tmp/full-sweep-ledger-stage-design.md Part A for why this cannot be one run_test_batch.sh
#     call with N selectors: --define is shared across every selector in a single invocation, so a
#     per-lane -Dtest.cases.match value needs a separate invocation per lane.
#   Stage 2 (new): ONE run_test_batch.sh invocation, --continue-on-failure, covering every other
#     class the plan names as currently missing from this sweep -- each selector below becomes its
#     OWN numbered stage/log inside that single invocation (run_test_batch.sh's own per-selector
#     loop, unmodified):
#       KernelSpecLegacyIdentityParityTest   -- native-admission LEGACY identities (never reached
#                                                by Stage 1's graph-lane-gated case source)
#       NativeDeclarableDtypeSweepTest       -- native-admission DECLARABLE identities x every
#                                                admitted dtype, gated on nothing but the native
#                                                census itself (shardable: pass
#                                                --define test.cases.match=^native/<prefix> to a
#                                                SEPARATE invocation of this script to split it,
#                                                the same CaseFilterExtension property every other
#                                                class in this package already honors)
#       KernelPrimitiveConformanceTest, KernelPrimitiveAllLaneConformanceTest,
#       KernelPrimitiveLaneTierTest, KernelPrimitiveValueTest,
#       KernelPrimitiveTransientLaneProbeTest -- the ExprOp/TensorOp primitives grid
#       DelegationCatalogParityTest           -- the 7 eager-vendor delegation lanes
#   Stage 3 (new): collect_coverage_run.sh assembles a fresh census plus every matching-fingerprint
#     ledger Stages 1-2 just wrote (passed as a LEDGER_SOURCE_DIR) -- reused, not duplicated: this
#     script calls that one, never reimplements its fingerprint-matching copy logic.
#   Stage 4 (new): tools/coverage/op_coverage.py report over the assembled run directory.
# Reuses run_test_batch.sh/workflow_common.sh verbatim: no edits to either, same backend
# verification and -Dbackend.artifactId wiring they already provide.
# Usage: run_kernelspec_lane_sweep.sh <backend> <tag> --define nd4j.coverage.dir=/abs/dir \
#          [--define NAME=VALUE]... [-- LANE...]
# <backend> is required and is passed straight through to run_test_batch.sh, which fails closed
# on anything other than cpu|native|nd4j-native|cuda|nd4j-cuda-12.9|cuda-cudnn|zluda-miopen|
# vulkan|nd4j-vulkan|tpu|nd4j-tpu|nd4j-* (workflow_common.sh's workflow_backend()) -- this
# wrapper does not re-validate it, it relies on that same fail-closed check.
# With no trailing "-- LANE...", every LaneUnderTest enum constant is swept (derived from the
# tracked enum source below, never a hand-maintained list).
# --define nd4j.coverage.dir=/abs/dir is now REQUIRED (fails closed, not silently defaulted):
# Stages 1-2 write their ledgers there, and Stage 3 needs that exact directory to find them.
{
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$HERE/workflow_common.sh"
[[ $# -ge 2 ]] || workflow_die 'usage: run_kernelspec_lane_sweep.sh <backend> <tag> [--define NAME=VALUE]... [-- LANE...]'
BACKEND=$1
TAG=$2
shift 2
workflow_validate_tag "$TAG"
DEFINES=()
while [[ $# -gt 0 && $1 != -- ]]; do
  case "$1" in
    --define)
      [[ $# -ge 2 ]] || workflow_die '--define requires NAME=VALUE'
      workflow_validate_define "$2"
      DEFINES+=(--define "$2"); shift 2 ;;
    *) workflow_die "unknown option: $1" ;;
  esac
done
COVERAGE_DIR=
for define in "${DEFINES[@]+"${DEFINES[@]}"}"; do
  [[ $define == --define ]] && continue
  if [[ $define == nd4j.coverage.dir=* ]]; then COVERAGE_DIR=${define#nd4j.coverage.dir=}; fi
done
[[ -n $COVERAGE_DIR ]] ||
  workflow_die 'run_kernelspec_lane_sweep.sh now requires --define nd4j.coverage.dir=/abs/dir: Stage 2 (full coverage classes) and Stage 3 (collect_coverage_run.sh) both need a known, fixed ledger directory to assemble the final report from'
[[ $COVERAGE_DIR == /* ]] ||
  workflow_die "--define nd4j.coverage.dir=$COVERAGE_DIR must be an absolute directory"
# collect_coverage_run.sh requires every LEDGER_SOURCE_DIR to already exist: a sweep in which no
# stage managed to write a ledger must still reach Stage 3/4 (zero matching ledgers is not an
# error there) instead of dying on a directory the JVM never created.
mkdir -p -- "$COVERAGE_DIR" || workflow_die "cannot create nd4j.coverage.dir $COVERAGE_DIR"
LANE_FILE="$WORKFLOW_REPO/platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/LaneUnderTest.java"
[[ -f $LANE_FILE ]] || workflow_die "LaneUnderTest.java not found at $LANE_FILE"
LANES=()
if [[ $# -gt 0 && $1 == -- ]]; then
  shift
  LANES=("$@")
else
  # Derived from the tracked enum source, not hand-maintained: one constant name per
  # "    NAME(" declaration line (LaneUnderTest.java's own 4-space indentation convention).
  while IFS= read -r lane; do LANES+=("$lane"); done < <(
    grep -oP '^    ([A-Z][A-Z0-9_]*)\(' -- "$LANE_FILE" | grep -oP '[A-Z][A-Z0-9_]*')
fi
[[ ${#LANES[@]} -gt 0 ]] || workflow_die "no LaneUnderTest constants parsed from $LANE_FILE"
ROOT=${WORKFLOW_LOG_ROOT-${TMPDIR:-/tmp}}
MANIFEST_DIR=$(mktemp -d -- "$ROOT/dl4j-lane-sweep-${TAG}.XXXXXX") ||
  workflow_die 'cannot create unique manifest directory'
MANIFEST="$MANIFEST_DIR/lanes.tsv"
printf 'lane\tbatch_status\ttests\tfailures\terrors\tskipped\tverdict\tstages_tsv\n' > "$MANIFEST"
OVERALL_STATUS=0
for lane in "${LANES[@]}"; do
  lane_tag="${TAG}-${lane,,}"
  lane_tag=${lane_tag//_/-}
  status=0
  # tee, not a bare redirect: the batch's progress stays visible and the complete output stays in a
  # named file. pipefail (set above) makes the pipeline status the batch's own, so a failing lane
  # is recorded in $status and the sweep continues with the next lane.
  # Run through bash, as every wrapper runs its children: tools/agent-workflow is not tracked by git,
  # so run_test_batch.sh's execute bit is not a recorded fact (it is 0644 in this checkout).
  bash "$HERE/run_test_batch.sh" "$BACKEND" "$lane_tag" --continue-on-failure \
    "${DEFINES[@]}" --define "test.cases.match=^${lane}/" \
    -- KernelSpecLaneRowParityTest 2>&1 | tee -- "$MANIFEST_DIR/${lane}.stdout" || status=$?
  stages_tsv=$(grep -oP 'SUMMARY=\K\S+' -- "$MANIFEST_DIR/${lane}.stdout" | awk 'END{print}' || true)
  log=
  if [[ -n $stages_tsv && -f $stages_tsv ]]; then
    log=$(awk -F'\t' '$1=="1"{print $4}' -- "$stages_tsv" 2>/dev/null || true)
  fi
  tests=0; failures=0; errors=0; skipped=0
  if [[ -n $log && -f $log ]]; then
    summary=$(grep -oP 'Tests run: \d+, Failures: \d+, Errors: \d+, Skipped: \d+' -- "$log" | awk 'END{print}' || true)
    if [[ -n $summary ]]; then
      tests=$(grep -oP 'Tests run: \K\d+' <<<"$summary")
      failures=$(grep -oP 'Failures: \K\d+' <<<"$summary")
      errors=$(grep -oP 'Errors: \K\d+' <<<"$summary")
      skipped=$(grep -oP 'Skipped: \K\d+' <<<"$summary")
    fi
  fi
  verdict=regression
  if (( failures == 0 && errors == 0 )); then
    if (( tests > 0 && tests == skipped )); then
      verdict=lane-not-on-host
    elif (( tests > skipped )); then
      verdict=ok
      status=0
    fi
  fi
  [[ $verdict == regression ]] && OVERALL_STATUS=1
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$lane" "$status" "$tests" "$failures" "$errors" "$skipped" "$verdict" "${stages_tsv:--}" >> "$MANIFEST"
done
printf 'LANE_SWEEP_MANIFEST=%s\n' "$MANIFEST"

# Stage 2: everything /tmp/coverage-remaining-plan.md section 1 names as still missing from this
# sweep -- one run_test_batch.sh invocation, --continue-on-failure, each selector below becoming
# its own numbered stage/log (run_test_batch.sh's own per-selector loop, unmodified). The native
# sweep is shardable by -Dtest.cases.match=^native/<prefix> -- rerun just that one selector in a
# SEPARATE invocation of this script with the same --define nd4j.coverage.dir to split it; this
# default (undivided) invocation runs the whole native cross product in one stage.
FULL_STATUS=0
bash "$HERE/run_test_batch.sh" "$BACKEND" "${TAG}-full" --continue-on-failure "${DEFINES[@]}" -- \
  KernelSpecLegacyIdentityParityTest \
  NativeDeclarableDtypeSweepTest \
  KernelPrimitiveConformanceTest \
  KernelPrimitiveAllLaneConformanceTest \
  KernelPrimitiveLaneTierTest \
  KernelPrimitiveValueTest \
  KernelPrimitiveTransientLaneProbeTest \
  DelegationCatalogParityTest \
  2>&1 | tee -- "$MANIFEST_DIR/full-coverage.stdout" || FULL_STATUS=$?
printf 'FULL_COVERAGE_STDOUT=%s\n' "$MANIFEST_DIR/full-coverage.stdout"
[[ $FULL_STATUS -eq 0 ]] || OVERALL_STATUS=1

# Stage 3: assemble a fresh census plus every matching-fingerprint ledger Stage 1/2 just wrote
# (COVERAGE_DIR, passed as a LEDGER_SOURCE_DIR) into one provenance-labeled run directory -- reuse
# collect_coverage_run.sh's own fingerprint-matching copy logic verbatim, never reimplement it here.
COVERAGE_RUN_DIR=$(mktemp -d -- "$ROOT/dl4j-coverage-run-${TAG}.XXXXXX") ||
  workflow_die 'cannot create unique coverage-run directory'
COLLECT_STATUS=0
bash "$HERE/collect_coverage_run.sh" "$BACKEND" "$COVERAGE_RUN_DIR" "$COVERAGE_DIR" \
  2>&1 | tee -- "$MANIFEST_DIR/collect-coverage-run.stdout" || COLLECT_STATUS=$?
printf 'COLLECT_COVERAGE_RUN_STDOUT=%s\n' "$MANIFEST_DIR/collect-coverage-run.stdout"
[[ $COLLECT_STATUS -eq 0 ]] || OVERALL_STATUS=1

# Stage 4: render the merged report over exactly what Stage 3 assembled.
REPORT_DIR="$COVERAGE_RUN_DIR/report"
REPORT_STATUS=0
if [[ $COLLECT_STATUS -eq 0 ]]; then
  python3 "$WORKFLOW_REPO/tools/coverage/op_coverage.py" report "$COVERAGE_RUN_DIR" --out "$REPORT_DIR" \
    2>&1 | tee -- "$MANIFEST_DIR/op-coverage-report.stdout" || REPORT_STATUS=$?
  printf 'OP_COVERAGE_REPORT_STDOUT=%s\n' "$MANIFEST_DIR/op-coverage-report.stdout"
  [[ $REPORT_STATUS -eq 0 ]] || OVERALL_STATUS=1
else
  printf 'OP_COVERAGE_REPORT_SKIPPED=collect_coverage_run.sh failed, see %s\n' \
    "$MANIFEST_DIR/collect-coverage-run.stdout"
fi

printf 'COVERAGE_RUN_DIR=%s\n' "$COVERAGE_RUN_DIR"
printf 'COVERAGE_REPORT_DIR=%s\n' "$REPORT_DIR"
exit "$OVERALL_STATUS"
}
