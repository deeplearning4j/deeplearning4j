#!/usr/bin/env bash
# Self-test for workflow_guard.sh: the refusal matrix against a stubbed process scan, plus one live
# scan (prints what it finds; asserts nothing about the host). Usage: bash tools/agent-workflow/test_workflow_guard.sh
{
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/workflow_common.sh"
source "$WORKFLOW_DIR/workflow_guard.sh"
TAB=$'\t'
FAILURES=0
STUB_ROWS=()

workflow_live_activities() { WORKFLOW_LIVE=("${STUB_ROWS[@]}"); }

# Usage: expect clear|refused WHO KINDS ARTIFACTS [ROW...] (a ROW is KIND|ARTIFACTS|PID|COMMAND)
expect() {
  local want=$1 who=$2 kinds=$3 arts=$4 got status=0 row
  shift 4
  STUB_ROWS=()
  for row in "$@"; do STUB_ROWS+=("${row//|/$TAB}"); done
  ( workflow_refuse_if_live "$who" "$kinds" "$arts" ) 2>/dev/null || status=$?
  case $status in
    0) got=clear ;;
    "$WORKFLOW_BUSY_STATUS") got=refused ;;
    *) got="exit $status" ;;
  esac
  if [[ $got == "$want" ]]; then
    printf 'ok    %-8s %s [%s | %s] vs %s\n' "$got" "$who" "$kinds" "$arts" "${*:-<nothing live>}"
  else
    printf 'FAIL  want %s got %s: %s [%s | %s] vs %s\n' "$want" "$got" "$who" "$kinds" "$arts" "${*:-<nothing live>}"
    FAILURES=$((FAILURES + 1))
  fi
}

CPU_SET='nd4j-native nd4j-levelzero nd4j-tpu'
CUDA_SET='nd4j-cuda-12.9 nd4j-zluda-12.9'
expect clear   pt_test_compile.sh 'test ptc' any
expect refused pt_test_compile.sh 'test ptc' any 'test|nd4j-native|1|cpu batch'
expect refused pt_test_compile.sh 'test ptc' any 'ptc|nd4j-cuda-12.9|1|another compile'
expect clear   pt_test_compile.sh build nd4j-native "build|$CUDA_SET|1|cuda build"
expect refused pt_test_compile.sh build nd4j-native "build|$CPU_SET|1|cpu build"
expect refused native_build.sh 'test ptc' "$CPU_SET" 'test|nd4j-native|1|cpu batch'
expect clear   native_build.sh 'test ptc' "$CUDA_SET" 'test|nd4j-native|1|cpu batch'
expect clear   native_build.sh 'test ptc' nd4j-vulkan 'test|nd4j-native|1|cpu batch'
expect refused native_build.sh 'test ptc' nd4j-vulkan 'test|unknown|1|bare mvn test in platform-tests'
expect refused native_build.sh 'test ptc' any 'test|nd4j-vulkan|1|vulkan batch'
expect refused native_build.sh 'test ptc' "$CUDA_SET" 'test|nd4j-zluda-12.9|1|zluda batch'
expect clear   native_build.sh 'test ptc' "$CPU_SET" "build|$CUDA_SET|1|cuda build (builds are not in KINDS)"
expect refused run_test_batch.sh ptc any 'ptc|nd4j-native|1|compile'
expect clear   run_test_batch.sh ptc any 'test|nd4j-native|1|another batch'
expect refused run_test_batch.sh build nd4j-vulkan 'build|any|1|cpu build --with-api'
expect refused run_test_batch.sh build nd4j-native "build|$CPU_SET|1|levelzero build"
expect clear   run_test_batch.sh build nd4j-native 'build|nd4j-vulkan|1|vulkan build'
expect clear   run_test_batch.sh build nd4j-native "build|$CUDA_SET|1|cuda build"

workflow__chip_installs cpu ''; [[ $REPLY == "$CPU_SET" ]] || { printf 'FAIL  chip_installs cpu = %s\n' "$REPLY"; FAILURES=$((FAILURES + 1)); }
workflow__chip_installs cpu --with-api; [[ $REPLY == any ]] || { printf 'FAIL  chip_installs cpu --with-api = %s\n' "$REPLY"; FAILURES=$((FAILURES + 1)); }
workflow__chip_installs cpu 'libnd4j,:nd4j-api,:nd4j-native'; [[ $REPLY == any ]] || { printf 'FAIL  chip_installs -pl with nd4j-api = %s\n' "$REPLY"; FAILURES=$((FAILURES + 1)); }
workflow__chip_installs cpu-selective ''; [[ -z $REPLY ]] || { printf 'FAIL  chip_installs cpu-selective = %s\n' "$REPLY"; FAILURES=$((FAILURES + 1)); }
workflow__artifact_of cuda-cudnn; [[ $REPLY == nd4j-cuda-12.9 ]] || { printf 'FAIL  artifact_of cuda-cudnn = %s\n' "$REPLY"; FAILURES=$((FAILURES + 1)); }
workflow__artifact_of --gate; [[ $REPLY == unknown ]] || { printf 'FAIL  artifact_of --gate = %s\n' "$REPLY"; FAILURES=$((FAILURES + 1)); }

# The real scan, for the record.
unset -f workflow_live_activities
source "$WORKFLOW_DIR/workflow_guard.sh"
workflow_live_activities
printf 'live activities on this host now: %s\n' "${#WORKFLOW_LIVE[@]}"
if (( ${#WORKFLOW_LIVE[@]} > 0 )); then printf '  %s\n' "${WORKFLOW_LIVE[@]}"; fi
(( FAILURES == 0 )) || { printf 'test_workflow_guard: %s FAILURE(S)\n' "$FAILURES"; exit 1; }
printf 'test_workflow_guard: all passed\n'
exit 0
}
