#!/usr/bin/env bash
# Self-test for the content-hashed platform-tests stamp (workflow_common.sh). Reads only; writes nothing.
# Usage: bash tools/agent-workflow/test_content_stamp.sh [path to workflow_common.sh to test]
{
set -euo pipefail
COMMON=${1:-"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/workflow_common.sh"}
source "$COMMON"
START=$(date +%s.%N)
workflow__test_inputs
END=$(date +%s.%N)
workflow__test_src_inputs_mtime
workflow__read_test_stamp
printf 'content src hash : %s (%.2fs)\n' "$WORKFLOW_TEST_SRC_INPUTS" "$(echo "$END - $START" | bc)"
printf 'mtime src hash   : %s\n' "$WORKFLOW_TEST_SRC_INPUTS_MTIME"
printf 'stamp src        : %s\n' "${WORKFLOW_TEST_STAMP_SRC:-<none>}"
printf 'stamp jars match : %s\n' "$([[ $WORKFLOW_TEST_STAMP_JARS == "$WORKFLOW_TEST_JAR_INPUTS" ]] && echo yes || echo no)"
if [[ $WORKFLOW_TEST_STAMP_SRC == "$WORKFLOW_TEST_SRC_INPUTS" ]]; then
  printf 'stamp format     : content (current)\n'
elif [[ $WORKFLOW_TEST_STAMP_SRC == "$WORKFLOW_TEST_SRC_INPUTS_MTIME" ]]; then
  printf 'stamp format     : mtime (accepted by the fallback)\n'
else
  printf 'stamp format     : neither matches (sources changed since the last compile)\n'
fi
# A second content hash must equal the first: the hash depends on content only.
FIRST=$WORKFLOW_TEST_SRC_INPUTS
workflow__test_inputs
[[ $WORKFLOW_TEST_SRC_INPUTS == "$FIRST" ]] || { printf 'FAIL: content hash is not stable\n'; exit 1; }
printf 'test_content_stamp: content hash stable\n'
exit 0
}
