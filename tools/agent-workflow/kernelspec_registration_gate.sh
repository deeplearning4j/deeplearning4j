#!/usr/bin/env bash
# Fast fail-closed builtin-registration check: the registration half of the
# catalog cross-check only (NativeOps.kernelSpecCatalogRegistrationIssueCount),
# with no lane emission and no coverage sweep. Seconds of test time where
# kernelspec_gate.sh's combined check takes minutes, so it is the check to run
# first after a native build. It records no coverage ledger and does NOT replace
# kernelspec_gate.sh: an emission defect is only found by the sweep.
# Usage: bash tools/agent-workflow/kernelspec_registration_gate.sh [backend] [tag] [--define NAME=VALUE]...
# Defaults: nd4j-native, adhoc. No skipped tests are accepted.
{
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/workflow_common.sh"
POSITIONAL=()
DEFINES=()
while (($#)); do
  case "$1" in
    --define)
      [[ $# -ge 2 ]] || workflow_die '--define requires NAME=VALUE'
      [[ $2 != --* ]] || workflow_die '--define requires NAME=VALUE'
      workflow_validate_define "$2"
      [[ ${2%%=*} != nd4j.kernelspec.reportFile ]] ||
        workflow_die '--define may not override gate-owned property: nd4j.kernelspec.reportFile'
      DEFINES+=("-D$2")
      shift 2 ;;
    --*) workflow_die "unknown option: $1" ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done
[[ ${#POSITIONAL[@]} -le 2 ]] ||
  workflow_die 'usage: kernelspec_registration_gate.sh [backend] [tag] [--define NAME=VALUE]...'
workflow_backend "${POSITIONAL[0]:-nd4j-native}"
TAG=${POSITIONAL[1]:-adhoc}
workflow_validate_tag "$TAG"
WORKFLOW_TEST_DEFINES=("${DEFINES[@]}")
workflow_maven
workflow_require_current_test_classes "$WORKFLOW_BACKEND" "$TAG" "${DEFINES[@]}"
workflow_logs kernelspec-registration-gate "$TAG"
cd -- "$WORKFLOW_REPO/platform-tests"
# The test writes "<reportFile>.registration" (the registration report, headed by its elapsed time).
WORKFLOW_TEST_DEFINES+=("-Dnd4j.kernelspec.reportFile=$WORKFLOW_LOG_DIR/catalog-report.txt")
workflow_test_stage "$WORKFLOW_LOG_DIR/gate.log" \
  'KernelSpecCatalogConsistencyTest#catalogRegistrationHasNoIssues' 1 true
exit "$?"
}
