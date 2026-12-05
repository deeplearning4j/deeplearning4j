#!/usr/bin/env bash
# Collect op/backend coverage evidence per backend, then render the report (ADR-0151).
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: tools/coverage/collect.sh --out ABS_DIR --backend BACKEND [--backend BACKEND]...
                                 [--with-tests SELECTOR]...

For each BACKEND (cpu|cuda|vulkan or an nd4j-* artifactId) one serialized
tools/agent-workflow/run_test_batch.sh batch runs, with -Dnd4j.coverage.dir=ABS_DIR:
  1. OpBackendCoverageCensusTest  -> ABS_DIR/census-<artifact>.json (admission census)
  2. every --with-tests SELECTOR  -> ABS_DIR/ledger-<artifact>-*.jsonl (execution receipts)
Stages continue past failures so every backend reports. Then
  python3 tools/coverage/op_coverage.py report ABS_DIR --out ABS_DIR/report
writes coverage.json, summary.md, cells.csv and coverage.html.

Collect at least one CUDA and one Vulkan census for the GPU parity rule.
Exit status is non-zero when any stage or the report failed.
EOF
}

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$here/../.." && pwd -P)
out=
backends=()
tests=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; out=$2; shift 2 ;;
    --backend) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; backends+=("$2"); shift 2 ;;
    --with-tests) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; tests+=("$2"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'collect.sh: unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ $out == /* ]] || { printf 'collect.sh: --out must be an absolute directory\n' >&2; exit 2; }
(( ${#backends[@]} > 0 )) || { printf 'collect.sh: give at least one --backend\n' >&2; exit 2; }
mkdir -p -- "$out"

commit=$(git -C "$repo" rev-parse HEAD)
if [[ -n $(git -C "$repo" status --porcelain --untracked-files=no) ]]; then dirty=true; else dirty=false; fi
printf '{"schema":"dl4j.op-coverage.run","schemaVersion":1,"gitCommit":"%s","gitDirty":%s,"collectedAt":"%s"}\n' \
  "$commit" "$dirty" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$out/run.json"

status=0
for backend in "${backends[@]}"; do
  bash "$repo/tools/agent-workflow/run_test_batch.sh" "$backend" "coverage-${backend}" --continue-on-failure \
    --define "nd4j.coverage.dir=$out" -- OpBackendCoverageCensusTest "${tests[@]}" || status=$?
done
python3 "$here/op_coverage.py" report "$out" --out "$out/report" || status=$?
exit "$status"
