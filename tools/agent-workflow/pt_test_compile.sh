#!/usr/bin/env bash
# Java test-compile only: not linked native validation, and does not run tests.
# Usage: bash tools/agent-workflow/pt_test_compile.sh [backend] [tag]
# Default backend: nd4j-cuda-12.9. Default tag: adhoc.
# Run it alone, as its own launch, after any jar install or platform-tests save. Test wrappers never
# call it: they refuse a stale stamp (workflow_require_current_test_classes). On success it records
# the inputs it compiled in the stamp they compare.
# It refuses to start (exit 75, nothing ran) while a test run or another test compile is alive, or a
# native build is replacing this backend's jars (workflow_guard.sh): LOW batches bypass the lane.
# It always resolves from the one local Maven repository (~/.m2/repository); there is no override.
{
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/workflow_common.sh"
POSITIONAL=()
while (($#)); do
  case "$1" in
    --*) workflow_die "unknown option: $1" ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done
[[ ${#POSITIONAL[@]} -le 2 ]] || workflow_die 'usage: pt_test_compile.sh [backend] [tag]'
workflow_backend "${POSITIONAL[0]:-cuda}"
TAG=${POSITIONAL[1]:-adhoc}
workflow_validate_tag "$TAG"
source "$WORKFLOW_DIR/workflow_guard.sh"
workflow_refuse_if_live pt_test_compile.sh 'test ptc' any
workflow_refuse_if_live pt_test_compile.sh build "$WORKFLOW_BACKEND"
workflow_maven
workflow_logs pt-test-compile "$TAG"
# Read before compiling: an input that changes during the compile leaves the stamp behind it,
# so the next test wrapper compiles again.
workflow__test_inputs
SRC_INPUTS=$WORKFLOW_TEST_SRC_INPUTS
JAR_INPUTS=$WORKFLOW_TEST_JAR_INPUTS
cd -- "$WORKFLOW_REPO/platform-tests"
workflow_run_logged "$WORKFLOW_LOG_DIR/test-compile.log" "$MVN" test-compile \
  "${WORKFLOW_TEST_PROFILE[@]}" "-Dbackend.artifactId=$WORKFLOW_BACKEND"
workflow_write_test_stamp "$SRC_INPUTS" "$JAR_INPUTS"
printf 'TEST_CLASSES_STAMP=%s\n' "$WORKFLOW_TEST_STAMP"
exit "$?"
}
