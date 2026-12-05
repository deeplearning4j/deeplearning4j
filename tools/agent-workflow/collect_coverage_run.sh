#!/usr/bin/env bash
# Collect one backend artifact's op/backend coverage census plus same-build-fingerprint
# ledgers into one provenance-labeled run directory (ADR-0151 section 3).
#
# Usage: collect_coverage_run.sh <backend> <run-dir> [LEDGER_SOURCE_DIR]...
#
#   <backend>          cpu|cuda|cuda-cudnn|zluda-miopen|vulkan|tpu or an nd4j-* artifactId
#                       (workflow_common.sh's workflow_backend()). Passed through to
#                       run_test_batch.sh VERBATIM (not the resolved artifactId) so a
#                       classifier-distinct flavor like cuda-cudnn keeps its classifier.
#   <run-dir>          Absolute directory to receive <run-dir>/<artifact>/{census-<artifact>.json,
#                       ledger-<artifact>-*.jsonl,manifest.json}. Created if absent. <artifact> is
#                       the short census name (cpu/cuda/vulkan/tpu -- OpCoverageOutput.artifactName,
#                       NOT the Maven artifactId), derived below from <backend>.
#   LEDGER_SOURCE_DIR...  Optional extra directories (e.g. an earlier correctness batch's own
#                       --define nd4j.coverage.dir=... output) to scan for this artifact's
#                       ledger-<artifact>-*.jsonl files written by a possibly different build.
#                       Each candidate is copied into <run-dir>/<artifact>/ ONLY if every
#                       buildFingerprint its own cells carry equals the FRESH census this run
#                       just captured; a mismatched or legacy (fingerprint-less) ledger is
#                       skipped and listed in manifest.json under "skippedLedgers" rather than
#                       silently copied or silently dropped -- the same STALE_LEDGER/
#                       UNSTAMPED_LEDGER distinction tools/coverage/op_coverage.py's
#                       load_ledger()/build_model() enforce when this run directory is later fed
#                       to `op_coverage.py report`.
#
# Reuses tools/agent-workflow/run_test_batch.sh / workflow_common.sh exactly: -Dbackend.artifactId
# backend selection (via
# run_test_batch.sh's own workflow_backend() call), and workflow_verify_backend's "the forked
# JVM actually loaded the requested backend" check (performed by run_test_batch.sh's own
# workflow_test_stage call).
#
# Runs OpBackendCoverageCensusTest -- the class that writes census-<artifact>.json
# (platform-tests/src/test/java/org/eclipse/deeplearning4j/tests/coverage/OpBackendCoverageCensusTest.java)
# -- for <backend> with -Dnd4j.coverage.dir=<run-dir>/<artifact>/raw, then assembles the final
# <run-dir>/<artifact>/ directory from that raw output plus any matching LEDGER_SOURCE_DIR ledgers.
#
# Exit status is non-zero if the census stage fails, or the fresh census
# carries no usable buildFingerprint. A LEDGER_SOURCE_DIR with zero matching ledgers is not an
# error (the raw/ self-ledger from the census run itself is always copied -- it came from the
# very JVM fork that just wrote the fresh census, so it is guaranteed to match).
#
# This script is NOT run as part of writing it (AGENTS.md: no build/test in this task). The
# exact intended invocation for a CPU run collecting one earlier correctness batch's ledgers
# alongside a fresh census:
#
#   bash tools/agent-workflow/collect_coverage_run.sh cpu /tmp/coverage-run-$(date +%Y%m%d) \
#     /tmp/dl4j-coverage-cpu-raw
{
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/workflow_common.sh"

[[ $# -ge 2 ]] || workflow_die 'usage: collect_coverage_run.sh <backend> <run-dir> [LEDGER_SOURCE_DIR]...'
BACKEND_ARG=$1
workflow_backend "$BACKEND_ARG"
RUN_DIR=$2
shift 2
LEDGER_SOURCE_DIRS=("$@")

[[ $RUN_DIR == /* ]] || workflow_die 'collect_coverage_run.sh: <run-dir> must be an absolute directory'
for src in "${LEDGER_SOURCE_DIRS[@]+"${LEDGER_SOURCE_DIRS[@]}"}"; do
  [[ $src == /* && -d $src ]] || workflow_die "collect_coverage_run.sh: LEDGER_SOURCE_DIR must be an existing absolute directory: $src"
done

# census-<artifact>.json names the artifact by OpCoverageOutput.artifactName (NativeOps class
# name with the "Nd4j" prefix stripped and lowercased), which is NOT the Maven artifactId
# workflow_backend() just resolved into WORKFLOW_BACKEND.
case "$WORKFLOW_BACKEND" in
  nd4j-native) ARTIFACT=cpu ;;
  nd4j-cuda-*) ARTIFACT=cuda ;;
  nd4j-zluda-*) ARTIFACT=zluda ;;
  nd4j-vulkan) ARTIFACT=vulkan ;;
  nd4j-tpu) ARTIFACT=tpu ;;
  nd4j-metal) ARTIFACT=metal ;;
  nd4j-hexagon) ARTIFACT=hexagon ;;
  *) workflow_die "collect_coverage_run.sh: no census artifact name known for $WORKFLOW_BACKEND" ;;
esac

workflow_maven

mkdir -p -- "$RUN_DIR/$ARTIFACT"
RAW_DIR="$RUN_DIR/$ARTIFACT/raw"
mkdir -p -- "$RAW_DIR"

TAG="coverage-run-${ARTIFACT}"
workflow_validate_tag "$TAG"
bash "$WORKFLOW_DIR/run_test_batch.sh" "$BACKEND_ARG" "$TAG" --define "nd4j.coverage.dir=$RAW_DIR" \
  -- OpBackendCoverageCensusTest

CENSUS_SRC="$RAW_DIR/census-${ARTIFACT}.json"
[[ -f $CENSUS_SRC ]] || workflow_die "collect_coverage_run.sh: $CENSUS_SRC was not written by OpBackendCoverageCensusTest"

FINGERPRINT=$(python3 -c '
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    doc = json.load(fh)
fingerprint = doc.get("buildFingerprint")
if not fingerprint:
    sys.exit("collect_coverage_run.sh: census has no buildFingerprint: " + sys.argv[1])
sys.stdout.write(fingerprint)
' "$CENSUS_SRC") || workflow_die "collect_coverage_run.sh: cannot read buildFingerprint from $CENSUS_SRC"

cp -p -- "$CENSUS_SRC" "$RUN_DIR/$ARTIFACT/census-${ARTIFACT}.json"

COPIED=()
SKIPPED=()

# Prints exactly one line: "COPY", or "SKIP <json object>" naming why (STALE_LEDGER: cells
# carry a buildFingerprint that disagrees with the fresh census; UNSTAMPED_LEDGER: no cell
# carries one at all, i.e. legacy/pre-fingerprint evidence). Mirrors the same distinction
# op_coverage.py's build_model() makes so a run directory this script assembles and a
# coverage.json op_coverage.py later builds from it never disagree about which ledger counted.
collect_ledger() {
  local src=$1
  local decision
  decision=$(python3 - "$src" "$FINGERPRINT" <<'PYEOF'
import json, sys
path, expected = sys.argv[1], sys.argv[2]
seen = set()
with open(path, "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        for cell in rec.get("cells", []):
            fp = cell.get("buildFingerprint")
            if fp:
                seen.add(fp)
if not seen:
    print("SKIP " + json.dumps({"path": path,
                                 "reason": "UNSTAMPED_LEDGER: no cell carries a buildFingerprint "
                                           "(legacy evidence); excluded from verification credit"}))
elif seen == {expected}:
    print("COPY")
else:
    print("SKIP " + json.dumps({"path": path,
                                 "reason": "STALE_LEDGER: fingerprint(s) %s != census %s" % (
                                     sorted(seen), expected)}))
PYEOF
  )
  if [[ $decision == COPY ]]; then
    cp -p -- "$src" "$RUN_DIR/$ARTIFACT/$(basename -- "$src")"
    COPIED+=("$src")
  else
    SKIPPED+=("${decision#SKIP }")
  fi
}

shopt -s nullglob
for f in "$RAW_DIR"/ledger-*.jsonl; do
  collect_ledger "$f"
done
for src_dir in "${LEDGER_SOURCE_DIRS[@]+"${LEDGER_SOURCE_DIRS[@]}"}"; do
  for f in "$src_dir"/ledger-"${ARTIFACT}"-*.jsonl; do
    collect_ledger "$f"
  done
done
shopt -u nullglob

COMMIT=$(git -C "$WORKFLOW_REPO" rev-parse HEAD)
if [[ -n $(git -C "$WORKFLOW_REPO" status --porcelain --untracked-files=no) ]]; then DIRTY=true; else DIRTY=false; fi

# The manifest-writer script is captured into a variable (its OWN self-contained heredoc,
# read by `cat`) and run via `python3 -c`, never `python3 - <<PYEOF`: a heredoc attached
# directly to the python3 command would BE that command's stdin, pre-empting the piped
# COPIED/SKIPPED data below before the script's own sys.stdin.readline() calls ever saw it.
# COPIED/SKIPPED go over stdin (0x1e-joined), not argv, because either list can be arbitrarily
# long and argv has a length limit.
MANIFEST_PY=$(cat <<'PYEOF'
import datetime
import json
import sys

run_dir, artifact, backend, commit, dirty, fingerprint, manifest_path = sys.argv[1:8]
copied = [line for line in sys.stdin.readline().rstrip("\n").split("\x1e") if line]
skipped = [json.loads(s) for s in sys.stdin.readline().rstrip("\n").split("\x1e") if s]
manifest = {
    "schema": "dl4j.op-coverage.collection-manifest",
    "schemaVersion": 1,
    "artifact": artifact,
    "backend": backend,
    "gitCommit": commit,
    "gitDirty": dirty == "true",
    "buildFingerprint": fingerprint,
    "collectedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "copiedLedgers": copied,
    "skippedLedgers": skipped,
}
with open(manifest_path, "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=2, sort_keys=True)
    fh.write("\n")
PYEOF
)
join_by_rs() { local IFS=$'\x1e'; printf '%s' "${*+"$*"}"; }
{ join_by_rs "${COPIED[@]+"${COPIED[@]}"}"; printf '\n'; join_by_rs "${SKIPPED[@]+"${SKIPPED[@]}"}"; printf '\n'; } | \
  python3 -c "$MANIFEST_PY" "$RUN_DIR" "$ARTIFACT" "$BACKEND_ARG" "$COMMIT" "$DIRTY" "$FINGERPRINT" \
    "$RUN_DIR/$ARTIFACT/manifest.json"

printf 'COLLECTED artifact=%s run_dir=%s fingerprint=%s copied=%d skipped=%d manifest=%s\n' \
  "$ARTIFACT" "$RUN_DIR/$ARTIFACT" "$FINGERPRINT" "${#COPIED[@]}" "${#SKIPPED[@]}" \
  "$RUN_DIR/$ARTIFACT/manifest.json"
exit "$?"
}
