#!/usr/bin/env bash
# Fail-closed builtin-registration gate, before ANY platform-tests batch.
# One bad KernelSpec row fails catalog init for every subsequent DSP plan.
# Usage: bash tools/agent-workflow/kernelspec_gate.sh [backend] [tag] [expected-count] [--define NAME=VALUE]... [--inputs]
# Defaults: nd4j-native, adhoc, 3. No skipped tests are accepted.
# The three tests: kernelSpecsMatchOpTable (registration issues), laneCoverageTablesBuild (lane tables seal)
# and referenceLaneAgreesWithNative (the reference oracle's values: a MISMATCH, MODE_DIVERGENCE,
# CONTRACT_VIOLATION, LANE_THREW or NATIVE_THREW cell fails the gate, so a cell that compared nothing
# never counts as clean). The native catalog report is built once per JVM and shared by all three.
#
# A gate that already PASSED for byte-identical inputs is not run again (README, "Gate reuse"):
# the pass is reported from its record and the wrapper exits 0 without starting Maven.
# DL4J_GATE_REUSE=0 forces a real run. --inputs prints the inputs and their key and exits.
# The batch wrapper hands over no --define but, in a batch with no user define, the shared catalog
# report's location and sections (outputs, kept out of the reuse key). Jars always resolve from the one local Maven repository
# (~/.m2/repository); workflow_validate_define refuses maven.repo.local (README, "Shared target and cache").
{
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/workflow_common.sh"
POSITIONAL=()
DEFINES=()
PRINT_INPUTS=false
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
    --inputs) PRINT_INPUTS=true; shift ;;
    --*) workflow_die "unknown option: $1" ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done
[[ ${#POSITIONAL[@]} -le 3 ]] ||
  workflow_die 'usage: kernelspec_gate.sh [backend] [tag] [expected-count] [--define NAME=VALUE]... [--inputs]'
workflow_backend "${POSITIONAL[0]:-nd4j-native}"
TAG=${POSITIONAL[1]:-adhoc}
EXPECTED=${POSITIONAL[2]:-3}
workflow_validate_tag "$TAG"
workflow_validate_count "$EXPECTED"
WORKFLOW_TEST_DEFINES=("${DEFINES[@]}")

# ── Gate reuse ───────────────────────────────────────────────────────────────────────────────
# The gate's verdict is decided by what the test JVM loads and runs: the classpath jars, the
# native libraries JavaCPP extracted from them, the gate test and the other platform-tests files
# its JVM uses (JUnit extensions, test resources), the platform-tests pom and its parent pom
# (which decide what the classpath is), this script and the shared library, and the backend /
# classifier / profile / expected count / properties of the invocation. A gate that passed for identical inputs has nothing new to find, so it is reported
# from its record instead of being run again.
#
# The key names the STATIC inputs (gate_inputs): scripts, pom, test sources and resources, goldens,
# backend, classifier, profile, expected count, defines. It deliberately names NO jar. The jars are
# the record's own evidence: a passing run keeps the exact classpath its test JVM had, read from
# that run's surefire report (gate_classpath extract), with the content (project jars) or size and
# modification time (other jars) of every entry and the state of the native libraries JavaCPP
# extracted from them, plus the installed pom of every project artifact on it (Maven resolves the
# next classpath from them). A later gate reuses the record only when the static inputs match AND
# every recorded classpath entry is unchanged (gate_classpath verify). So an install of a jar that is not
# on this gate's classpath (another backend, an unrelated module) ends nothing; a changed classpath
# jar, any pom/source/golden/script/define change, or missing evidence means the gate runs.
# Anything the wrapper cannot state or prove returns nonzero: no reuse, no record.
#
# Concurrent gates may share the record directory. (1) Every file of a record is written as a temp
# file in that directory and renamed into place, the .pass file last; it names the sha256 of the
# other four files. (2) A lookup copies the five files once into a private snapshot and trusts it
# only if each copy matches the sha256 the .pass file names, so it sees either one complete record
# or none, whatever writers do meanwhile; files of two interleaved writers fail that check and are
# simply not reused.
GATE_REUSE_DIR=${DL4J_GATE_REUSE_DIR-"$HOME/.cache/dl4j-kernelspec-gate"}
GATE_REUSE_MAX_AGE_MINUTES=1440
GATE_TEST_SOURCE=src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/KernelSpecCatalogConsistencyTest.java
GATE_GOLDEN_DIR=src/test/resources/kernelspec
# Besides the gate test, its JVM runs every JUnit extension registered in
# src/test/resources/META-INF/services (auto-detected; they can disable, fail or record tests) and
# reads the test resources. Hashed by content together with the gate test.
GATE_SUPPORT_PATHS=(
  src/test/resources
  src/test/java/org/eclipse/deeplearning4j/tests/extensions
  src/test/java/org/eclipse/deeplearning4j/tests/coverage/OpCoverageLedgerExtension.java
)
GATE_REPORT_NAME=TEST-org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelSpecCatalogConsistencyTest.xml
# Where Maven compiled the classes the gate JVM loads. The surefire report of the gate run is
# <its log directory>/surefire-reports/GATE_REPORT_NAME (workflow_test_stage).
GATE_BUILD_DIR=$WORKFLOW_REPO/platform-tests/target
# The JavaCPP cache the gate's JVM extracts native libraries into (JavaCPP's default). It is not
# in the key; gate_classpath verify takes it as the place to look.
GATE_CACHEDIR=$HOME/.javacpp/cache

# One program, two commands, both fail closed (exit 2 = cannot state it; exit 1 = changed).
#   extract REPORT BACKEND CLASSIFIER REPORT_FILE RUN_START BUILD_DIR OUT
#     Reads the classpath of the gate run from its surefire report and writes the record OUT. It
#     refuses a report that is not provably this run's clean pass on this backend, a classpath
#     entry that is not an existing jar or the module's own build output, a classpath without the
#     backend jar (or, for a classifier-distinct build, without its classifier jar), and any jar
#     modified after RUN_START.
#   verify RECORD [CACHEDIR]
#     Recomputes the state of every recorded entry; exit 0 only if all lines are identical. CACHEDIR
#     is the JavaCPP cache directory of the run asking: when it is not the recorded one, the
#     extracted-library lines are checked there instead (see verify()).
read -r -d '' GATE_CLASSPATH_PY <<'PY' || true
import hashlib
import os
import sys
import xml.etree.ElementTree as ET

PROJECT = '/org/eclipse/deeplearning4j/'
HEADER = 'kernelspec-gate-classpath 1'


def fail(message):
    sys.stderr.write('%s\n' % message)
    sys.exit(2)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def jar_line(path):
    try:
        status = os.stat(path)
        if PROJECT in path:
            return 'jar %s %d %s' % (sha256_of(path), status.st_size, path)
        return 'ext %d %d %s' % (status.st_size, status.st_mtime_ns, path)
    except OSError:
        return 'missing %s' % path


def cache_lines(cachedir, names):
    lines = []
    for name in sorted(names):
        root = os.path.join(cachedir, name)
        if not os.path.isdir(root):
            lines.append('cachemissing %s' % name)
            continue
        lines.append('cachejar %s' % name)
        for base, dirs, files in os.walk(root):
            dirs.sort()
            for entry in sorted(files):
                path = os.path.join(base, entry)
                status = os.lstat(path)
                lines.append('cache %s %d %d' % (os.path.relpath(path, cachedir), status.st_size, status.st_mtime_ns))
    return lines


def pom_lines(jars):
    # Maven resolves the next run's classpath from the installed poms of the project artifacts (and
    # the parent/BOM poms hashed by the wrapper). A changed pom can add, drop or re-version a jar
    # without any recorded jar changing, so each project artifact's installed pom is state too.
    poms = set()
    for jar in jars:
        if PROJECT in jar:
            folder = os.path.dirname(jar)
            poms.add(os.path.join(folder, '%s-%s.pom' % (
                os.path.basename(os.path.dirname(folder)), os.path.basename(folder))))
    lines = []
    for pom in sorted(poms):
        try:
            lines.append('pom %s %s' % (sha256_of(pom), pom))
        except OSError:
            lines.append('nopom %s' % pom)
    return lines


def state(cachedir, jars, names):
    return [HEADER, 'cachedir %s' % cachedir] + [jar_line(j) for j in jars] + pom_lines(jars) \
        + cache_lines(cachedir, names)


def describe(line):
    kind, _, rest = line.partition(' ')
    if kind in ('jar', 'ext'):
        return '%s %s' % (kind, rest.split(' ', 2)[2])
    if kind == 'pom':
        return 'pom %s' % rest.split(' ', 1)[1]
    return line


def extract(report, backend, classifier, report_file, run_start, build_dir, out):
    run_start = float(run_start)
    try:
        status = os.stat(report)
    except OSError as error:
        fail('no surefire report at %s (%s)' % (report, error))
    if status.st_mtime < run_start - 1.0:
        fail('the surefire report predates this run: %s' % report)
    try:
        root = ET.parse(report).getroot()
    except Exception as error:
        fail('unreadable surefire report %s: %s' % (report, error))
    if root.tag != 'testsuite' or root.get('failures') != '0' or root.get('errors') != '0' \
            or root.get('skipped') != '0':
        fail('the surefire report does not show a clean suite: %s' % report)
    props = {}
    for node in root.iter('property'):
        props[node.get('name')] = node.get('value') or ''
    if props.get('backend.artifactId') != backend:
        fail('the surefire report is for backend %r, not %r' % (props.get('backend.artifactId'), backend))
    if props.get('nd4j.kernelspec.reportFile') != report_file:
        fail('the surefire report belongs to another run (reportFile %r)' % props.get('nd4j.kernelspec.reportFile'))
    expected_build = props.get('platform.tests.buildDirectory') or os.path.join(props.get('basedir', ''), 'target')
    if os.path.normpath(expected_build) != os.path.normpath(build_dir):
        fail('the surefire report was forked from %s, not %s' % (expected_build, build_dir))
    if not props.get('surefire.test.class.path'):
        fail('the surefire report carries no surefire.test.class.path')
    entries = []
    for key in ('surefire.test.class.path', 'java.class.path', 'surefire.real.class.path'):
        for entry in props.get(key, '').split(os.pathsep):
            if entry and entry not in entries:
                entries.append(entry)
    own = {os.path.normpath(os.path.join(build_dir, 'test-classes')),
           os.path.normpath(os.path.join(build_dir, 'classes'))}
    jars = []
    for entry in entries:
        if not os.path.isabs(entry) or '\n' in entry:
            fail('unusable classpath entry %r' % entry)
        if os.path.isdir(entry):
            if os.path.normpath(entry) not in own:
                fail('classpath directory %s is not this module\'s build output' % entry)
        elif os.path.isfile(entry) and entry.endswith('.jar'):
            if os.stat(entry).st_mtime >= run_start:
                fail('classpath jar modified after the run began: %s' % entry)
            jars.append(os.path.normpath(entry))
        elif not os.path.exists(entry):
            fail('classpath entry no longer exists: %s' % entry)
        else:
            fail('classpath entry is neither a jar nor the build output: %s' % entry)
    jars = sorted(set(jars))
    backend_jars = [os.path.basename(j) for j in jars
                    if '%s%s/' % (PROJECT, backend) in j and os.path.basename(j).startswith(backend + '-')]
    if not backend_jars:
        fail('the classpath carries no %s jar' % backend)
    if classifier:
        tail = classifier.split('-')[-1]
        if not any(j.endswith('-%s.jar' % classifier) or j.endswith('-%s.jar' % tail) for j in backend_jars):
            fail('the classpath carries no %s jar of classifier %s' % (backend, classifier))
    cachedir = props.get('org.bytedeco.javacpp.cachedir') or \
        os.path.join(props.get('user.home') or os.path.expanduser('~'), '.javacpp', 'cache')
    names = sorted({os.path.basename(j) for j in jars if os.path.isdir(os.path.join(cachedir, os.path.basename(j)))})
    lines = state(cachedir, jars, names)
    if any(l.startswith(('missing ', 'cachemissing ')) for l in lines):
        fail('a classpath entry or extracted library vanished while it was read')
    with open(out, 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    sys.stdout.write('classpath: %d jars (%d project jars), %d jars with extracted native files\n' % (
        len(jars), sum(1 for l in lines if l.startswith('jar ')), len(names)))


def cache_owner(line):
    kind, _, rest = line.partition(' ')
    if kind == 'cachejar':
        return rest
    if kind == 'cache':
        return rest.rsplit(' ', 2)[0].split(os.sep)[0]
    return None


def verify(record, current_cachedir=None):
    try:
        with open(record) as handle:
            lines = handle.read().split('\n')
    except OSError as error:
        fail('unreadable classpath record: %s' % error)
    if lines and lines[-1] == '':
        lines.pop()
    if len(lines) < 3 or lines[0] != HEADER or not lines[1].startswith('cachedir '):
        fail('malformed classpath record %s' % record)
    recorded_cachedir = lines[1][len('cachedir '):]
    cachedir = current_cachedir or recorded_cachedir
    jars = []
    names = []
    for line in lines[2:]:
        kind, _, rest = line.partition(' ')
        if kind in ('jar', 'ext'):
            jars.append(rest.split(' ', 2)[2])
        elif kind == 'cachejar':
            names.append(rest)
        elif kind not in ('cache', 'pom', 'nopom'):
            fail('malformed classpath record line: %s' % line)
    if cachedir == recorded_cachedir:
        expected = lines
        keep = names
    else:
        # The record's extracted-library lines describe another JavaCPP cache: concurrent batches
        # with private cache directories share the pass of an equal gate. Where this cache holds
        # no extraction of a jar, JavaCPP extracts it from the jar, which the record has verified
        # (project jars by content, the others by size and time), so that is no change. Where it
        # holds one, it must equal the record's lines exactly. And it must not hold the
        # extraction of a jar the record never saw extracted: that content was never tested.
        holds = {os.path.basename(j) for j in jars if os.path.isdir(os.path.join(cachedir, os.path.basename(j)))}
        unseen = sorted(holds - set(names))
        if unseen:
            sys.stdout.write('classpath changed since the record (extracted libraries in %s that the record '
                             'never saw: %s)\n' % (cachedir, ', '.join(unseen)))
            sys.exit(1)
        keep = [n for n in names if n in holds]
        expected = [lines[0], 'cachedir %s' % cachedir] + [
            l for l in lines[2:] if cache_owner(l) is None or cache_owner(l) in keep]
    current = state(cachedir, jars, keep)
    if current == expected:
        sys.stdout.write('classpath unchanged: %d jars, %d extracted-library sets\n' % (len(jars), len(keep)))
        return
    now = set(current)
    was = set(expected)
    changed = [describe(l) for l in expected if l not in now] + ['now ' + describe(l) for l in current if l not in was]
    sys.stdout.write('classpath changed since the record (%d of %d lines):\n' % (len(changed), len(expected)))
    for line in changed[:8]:
        sys.stdout.write('  %s\n' % line)
    sys.exit(1)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'extract' and len(sys.argv) == 9:
        extract(*sys.argv[2:])
    elif command == 'verify' and len(sys.argv) in (3, 4):
        verify(*sys.argv[2:])
    else:
        fail('usage: extract REPORT BACKEND CLASSIFIER REPORT_FILE RUN_START BUILD_DIR OUT | verify RECORD [CACHEDIR]')
PY

gate_classpath() { python3 -I -c "$GATE_CLASSPATH_PY" "$@"; }

# Run from platform-tests/. The static inputs; no jar is named here (see above).
gate_inputs() {
  local repository=$HOME/.m2/repository define name hashed path
  local -a keyed=()
  for define in "${DEFINES[@]}"; do
    name=${define#-D}
    name=${name%%=*}
    case "$name" in
      # A location, not an input: where test results go.
      dl4j.test.results.dir) continue ;;
      # Outputs, not inputs: where the gate's JVM leaves the batch's shared catalog report and which sections
      # (run_test_batch.sh, ADR-0202 Decision 6). The verdict never reads them; a reused pass writes no file.
      nd4j.kernelspec.sharedReportFile|nd4j.kernelspec.sharedReportSections) continue ;;
    esac
    keyed+=("$define")
  done
  local group=$repository/org/eclipse/deeplearning4j
  [[ -d $group/$WORKFLOW_BACKEND && -f $GATE_TEST_SOURCE && -d $GATE_GOLDEN_DIR && -f pom.xml ]] || return 1
  # Maven resolves the classpath from platform-tests/pom.xml AND its parent (../pom.xml: dependency
  # management, BOMs, properties) and the project's .mvn/ configuration, so those are inputs too.
  local -a support=("${GATE_SUPPORT_PATHS[@]}" ../pom.xml)
  [[ ! -d ../.mvn ]] || support+=(../.mvn)
  for path in "${support[@]}"; do
    [[ -e $path ]] || return 1
  done
  printf 'kernelspec-gate-inputs 2\nbackend %s\nclassifier %s\nexpected %s\nprofile %s\n' \
    "$WORKFLOW_BACKEND" "${WORKFLOW_PLATFORM_CLASSIFIER:-none}" "$EXPECTED" "${WORKFLOW_TEST_PROFILE[*]-}"
  if ((${#keyed[@]})); then
    printf 'define %s\n' "${keyed[@]}" | LC_ALL=C sort || return 1
  fi
  # By content: the wrapper itself, the test, the pom.
  sha256sum -- "$WORKFLOW_DIR/kernelspec_gate.sh" "$WORKFLOW_DIR/workflow_common.sh" pom.xml "$GATE_TEST_SOURCE" ||
    return 1
  # By content: the golden files (inside src/test/resources), the other test resources, the JUnit
  # extensions the gate JVM auto-detects.
  hashed=$(find "$GATE_GOLDEN_DIR" -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum --) || return 1
  [[ -n $hashed ]] || return 1
  printf '%s\n' "$hashed"
  hashed=$(find "${support[@]}" -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum --) || return 1
  [[ -n $hashed ]] || return 1
  printf '%s\n' "$hashed"
}

gate_key() { printf '%s\n' "$1" | sha256sum | cut -d' ' -f1; }

# Is the record of key $1 reusable for the manifest in GATE_MANIFEST? On no, GATE_NOT_REUSED says why.
# Concurrent gates replace the record's files, so the directory is never trusted while it is read:
# each of the six files is copied once into a private snapshot (GATE_SNAP), and the snapshot is
# used only if every copy has the sha256 the snapshot's own .pass file names. On success the caller
# uses GATE_SNAP and drops it (gate_snapshot_drop); on failure it is already dropped.
# catalog-report.txt.cells.json is the per-cell coverage export kernelSpecsMatchOpTable writes next to
# the report (<report>.cells.json: each cell's route, the identity -> row table). A reused gate hands it
# on with the report, so a reader of a reused gate never lacks the route evidence a real run would give.
GATE_NOT_REUSED=
GATE_SNAP=
GATE_PARTS=(manifest classpath catalog-report.txt catalog-report.txt.cells.json gate.log)
gate_snapshot_drop() {
  if [[ -n $GATE_SNAP ]]; then rm -rf -- "$GATE_SNAP"; fi
  GATE_SNAP=
}
gate_sha() { sha256sum -- "$1" | cut -d' ' -f1; }
gate_record_reusable() {
  local record=$GATE_REUSE_DIR/$1 part kind name hex named
  GATE_NOT_REUSED=
  gate_snapshot_drop
  GATE_SNAP=$(mktemp -d -- "${TMPDIR:-/tmp}/dl4j-gate-record.XXXXXX") || {
    GATE_SNAP=
    GATE_NOT_REUSED='cannot create a scratch directory for the record'
    return 1
  }
  for part in pass "${GATE_PARTS[@]}"; do
    if ! cp -p -- "$record.$part" "$GATE_SNAP/$part" 2>/dev/null; then
      GATE_NOT_REUSED='no complete record for these inputs'
      gate_snapshot_drop
      return 1
    fi
  done
  for part in "${GATE_PARTS[@]}"; do
    named=
    while read -r kind name hex; do
      if [[ $kind == sha256 && $name == "$part" ]]; then named=$hex; fi
    done < "$GATE_SNAP/pass"
    if [[ -z $named || $named != "$(gate_sha "$GATE_SNAP/$part")" ]]; then
      GATE_NOT_REUSED='no complete record for these inputs (it was being replaced while it was read)'
      gate_snapshot_drop
      return 1
    fi
  done
  if [[ -z $(find "$GATE_SNAP/pass" -mmin "-$GATE_REUSE_MAX_AGE_MINUTES" -print) ]]; then
    GATE_NOT_REUSED="the record is older than $GATE_REUSE_MAX_AGE_MINUTES minutes"
    gate_snapshot_drop
    return 1
  fi
  if [[ $GATE_MANIFEST != "$(< "$GATE_SNAP/manifest")" ]]; then
    GATE_NOT_REUSED='the record manifest differs from the inputs'
    gate_snapshot_drop
    return 1
  fi
  GATE_NOT_REUSED=$(gate_classpath verify "$GATE_SNAP/classpath" "$GATE_CACHEDIR" 2>&1) || {
    gate_snapshot_drop
    return 1
  }
}

if [[ $PRINT_INPUTS == true ]]; then
  cd -- "$WORKFLOW_REPO/platform-tests"
  GATE_MANIFEST=$(gate_inputs) || workflow_die 'the gate inputs cannot be stated (no installed jar for the backend, or a missing file or tool)'
  GATE_KEY=$(gate_key "$GATE_MANIFEST")
  printf '%s\nGATE_KEY=%s\n' "$GATE_MANIFEST" "$GATE_KEY"
  # Informational: would a gate started now reuse the record of this key?
  if gate_record_reusable "$GATE_KEY"; then
    printf 'GATE_RECORD=reusable (%s)\n' "$GATE_NOT_REUSED"
  else
    printf 'GATE_RECORD=not reusable: %s\n' "$GATE_NOT_REUSED"
  fi
  gate_snapshot_drop
  exit 0
fi

workflow_maven
workflow_require_current_test_classes "$WORKFLOW_BACKEND" "$TAG" "${DEFINES[@]}"
workflow_logs kernelspec-gate "$TAG"
# The gate writes its test results to a store of its own and tallies only those (see
# workflow_private_results).
workflow_private_results
trap gate_snapshot_drop EXIT
cd -- "$WORKFLOW_REPO/platform-tests"
REPORT_FILE="$WORKFLOW_LOG_DIR/catalog-report.txt"
# After a final PASS only (fresh or reused): the source-only implementation census (source_census.py). A gate
# builds nothing, so every artifact section is carried from the previous entry and only the sources are re-read.
# Its failure never changes the gate's verdict: it exits 5, which no workflow outcome uses (run_test_batch.sh
# passes the gate's status through), and says GATE PASSED, SOURCE CENSUS FAILED.
gate_source_census() {
  local log=$WORKFLOW_LOG_DIR/source-census.log
  if ! python3 "$WORKFLOW_DIR/source_census.py" record --tag "$TAG" --carry-artifacts 2>&1 | tee -- "$log"; then
    printf 'workflow: GATE PASSED, SOURCE CENSUS FAILED (exiting 5); log=%s\n' "$log" >&2
    return 5
  fi
}

GATE_MANIFEST=
GATE_KEY=
if GATE_MANIFEST=$(gate_inputs 2>/dev/null) && [[ -n $GATE_MANIFEST ]]; then
  GATE_KEY=$(gate_key "$GATE_MANIFEST")
else
  GATE_MANIFEST=
  printf 'workflow: gate inputs cannot be stated; the gate runs and its result is not kept for reuse\n'
fi
if [[ ${DL4J_GATE_REUSE-1} != 0 && -n $GATE_KEY ]]; then
  # A pass record is valid only with its own manifest, byte-identical to the inputs just read,
  # with every recorded classpath entry unchanged, and for one day (the host's devices and drivers
  # are not among the inputs).
  if gate_record_reusable "$GATE_KEY"; then
    cp -- "$GATE_SNAP/catalog-report.txt" "$REPORT_FILE"
    cp -- "$GATE_SNAP/catalog-report.txt.cells.json" "$REPORT_FILE.cells.json"
    cp -- "$GATE_SNAP/gate.log" "$WORKFLOW_LOG_DIR/gate.passed-run.log"
    {
      printf 'GATE_REUSED=%s\n' "$GATE_KEY"
      printf 'No test ran in this invocation. The gate passed earlier for identical inputs:\n'
      sed 's/^/  /' -- "$GATE_SNAP/pass"
      printf 'That run is copied here: log %s, report %s\n' "$WORKFLOW_LOG_DIR/gate.passed-run.log" "$REPORT_FILE"
      printf 'Inputs: %s (DL4J_GATE_REUSE=0 forces a real run)\n' "$GATE_REUSE_DIR/$GATE_KEY.manifest"
      printf '%s (%s)\n' "$GATE_NOT_REUSED" "$GATE_REUSE_DIR/$GATE_KEY.classpath"
    } | tee -- "$WORKFLOW_LOG_DIR/gate.log"
    gate_snapshot_drop
    gate_source_census || exit 5
    exit 0
  fi
  printf 'workflow: gate record not reused: %s\n' "$GATE_NOT_REUSED"
fi

WORKFLOW_TEST_DEFINES+=("-Dnd4j.kernelspec.reportFile=$REPORT_FILE")
GATE_STATUS=0
GATE_RUN_START=$(date +%s.%N)
workflow_test_stage "$WORKFLOW_LOG_DIR/gate.log" \
  'KernelSpecCatalogConsistencyTest#kernelSpecsMatchOpTable+laneCoverageTablesBuild+referenceLaneAgreesWithNative' \
  "$EXPECTED" true ||
  GATE_STATUS=$?
# A run whose JVM loaded a different backend than requested (workflow_verify_backend)
# measured that other backend's catalog: never record it under this backend's name.
if ! workflow_verify_backend "$WORKFLOW_LOG_DIR/gate.log"; then
  printf 'workflow: not recording %s coverage from a run on another backend: %s\n' \
    "$WORKFLOW_BACKEND" "$WORKFLOW_LOG_DIR/gate.log" >&2
  exit 1
fi
# Every gate run on the requested backend appends report and source lineage, pass or
# fail; the report file above is written before either test's assertions.
# Recorder failure exits 3, even if the gate passed; both recorders always run.
RECORDER_STATUS=0
if ! python3 "$WORKFLOW_DIR/coverage_ledger.py" record --backend "$WORKFLOW_BACKEND" \
    --report "$REPORT_FILE" --gate-log "$WORKFLOW_LOG_DIR/gate.log" --tag "$TAG"; then
  RECORDER_STATUS=3
  printf 'workflow: coverage ledger recording failed (gate status %s; exiting 3); report=%s\n' \
    "$GATE_STATUS" "$REPORT_FILE" >&2
fi
if ! python3 "$WORKFLOW_DIR/coverage_ledger.py" delegation-src --backend "$WORKFLOW_BACKEND" --tag "$TAG"; then
  RECORDER_STATUS=3
  printf 'workflow: source delegation ledger recording failed (gate status %s; exiting 3)\n' "$GATE_STATUS" >&2
fi
# Refreshes the cross-backend per (row, lane) confirmed-working tally from every backend's
# latest catalog entry plus whatever per-case parity evidence already exists (~/.dl4j/test-
# results/*.jsonl and any `tests` entries' tee logs); never blocks on missing evidence.
if ! python3 "$WORKFLOW_DIR/coverage_ledger.py" ops --tag "$TAG" "${WORKFLOW_RESULTS_RUN_ARGS[@]}"; then
  RECORDER_STATUS=3
  printf 'workflow: ops tally recording failed (gate status %s; exiting 3)\n' "$GATE_STATUS" >&2
fi
# The same tally for vendor delegations: per (row, vendor) from every backend's delegation
# census and catalog records plus DelegationCatalogParityTest case evidence.
if ! python3 "$WORKFLOW_DIR/coverage_ledger.py" delegation-grid --tag "$TAG" "${WORKFLOW_RESULTS_RUN_ARGS[@]}"; then
  RECORDER_STATUS=3
  printf 'workflow: delegation grid tally recording failed (gate status %s; exiting 3)\n' "$GATE_STATUS" >&2
fi
# The same tally for KernelSpec primitives: per (lane, primitive) from the ExprOp/TensorOp enum
# catalog (libnd4j/include/graph/kernelspec) plus KernelPrimitiveValueTest/KernelPrimitiveConformanceTest/
# KernelPrimitiveAllLaneConformanceTest case evidence.
if ! python3 "$WORKFLOW_DIR/coverage_ledger.py" primitives --tag "$TAG" "${WORKFLOW_RESULTS_RUN_ARGS[@]}"; then
  RECORDER_STATUS=3
  printf 'workflow: primitives tally recording failed (gate status %s; exiting 3)\n' "$GATE_STATUS" >&2
fi
if (( RECORDER_STATUS != 0 )); then exit "$RECORDER_STATUS"; fi
# Keep a pass for reuse only when the inputs read before the run are still the inputs now: a
# test, golden file or script edited while the gate ran makes this pass a pass of neither state.
# The same holds for the classpath: it is read from this run's own surefire report right after the
# run, read again (verify) after everything above, and every jar must predate the run's start; a
# jar installed while the gate ran therefore also ends the record. No classpath evidence, no record.
# Every file of the record is a temp file in the record directory renamed into place, the .pass file
# last and naming the sha256 of the other four (see "Concurrent gates" above).
# A failure to keep the record never changes the gate's own status.
GATE_STAGED=()
gate_stage() {   # gate_stage PART -> GATE_TMP, a new temp file of this record
  GATE_TMP=$(mktemp -- "$GATE_REUSE_DIR/.$GATE_KEY.$1.XXXXXX.tmp") || return 1
  GATE_STAGED+=("$GATE_TMP")
}
gate_keep_pass() {
  local dir=$GATE_REUSE_DIR key=$GATE_KEY manifest_tmp classpath_tmp report_tmp cells_tmp log_tmp pass_tmp
  # A pass without its per-cell export is not a complete record (the test writes it with the report).
  if [[ ! -s $REPORT_FILE.cells.json ]]; then
    printf 'workflow: the gate wrote no per-cell export (%s); this pass is not kept for reuse\n' "$REPORT_FILE.cells.json"
    return 1
  fi
  if ! GATE_MANIFEST_AFTER=$(gate_inputs 2>/dev/null) || [[ $GATE_MANIFEST_AFTER != "$GATE_MANIFEST" ]]; then
    printf 'workflow: gate inputs changed while the gate ran; this pass is not kept for reuse\n'
    return 1
  fi
  if ! mkdir -p -- "$dir"; then
    printf 'workflow: could not keep the gate pass for reuse under %s\n' "$dir" >&2
    return 1
  fi
  # Leftovers of a gate that was killed mid-publication.
  find "$dir" -maxdepth 1 -type f -name '.*.tmp' -mmin +1440 -delete 2>/dev/null || true
  gate_stage classpath || { printf 'workflow: could not keep the gate pass for reuse under %s\n' "$dir" >&2; return 1; }
  classpath_tmp=$GATE_TMP
  if ! GATE_CLASSPATH_NOTE=$(gate_classpath extract "$WORKFLOW_LOG_DIR/surefire-reports/$GATE_REPORT_NAME" \
      "$WORKFLOW_BACKEND" "${WORKFLOW_PLATFORM_CLASSIFIER-}" "$REPORT_FILE" "$GATE_RUN_START" \
      "$GATE_BUILD_DIR" "$classpath_tmp" 2>&1); then
    printf 'workflow: no classpath evidence for this pass (%s); it is not kept for reuse\n' "$GATE_CLASSPATH_NOTE"
    return 1
  fi
  if ! GATE_CLASSPATH_NOTE=$(gate_classpath verify "$classpath_tmp" 2>&1); then
    printf 'workflow: the classpath changed while the gate ran; this pass is not kept for reuse: %s\n' "$GATE_CLASSPATH_NOTE"
    return 1
  fi
  if gate_stage manifest && manifest_tmp=$GATE_TMP && printf '%s\n' "$GATE_MANIFEST" > "$manifest_tmp" &&
     gate_stage report && report_tmp=$GATE_TMP && cp -- "$REPORT_FILE" "$report_tmp" &&
     gate_stage cells && cells_tmp=$GATE_TMP && cp -- "$REPORT_FILE.cells.json" "$cells_tmp" &&
     gate_stage log && log_tmp=$GATE_TMP && cp -- "$WORKFLOW_LOG_DIR/gate.log" "$log_tmp" &&
     gate_stage pass && pass_tmp=$GATE_TMP &&
     printf 'key %s\npassed %s\nbackend %s\ntag %s\nlogs %s\nsha256 manifest %s\nsha256 classpath %s\nsha256 catalog-report.txt %s\nsha256 catalog-report.txt.cells.json %s\nsha256 gate.log %s\n' \
       "$key" "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$WORKFLOW_BACKEND" "$TAG" "$WORKFLOW_LOG_DIR" \
       "$(gate_sha "$manifest_tmp")" "$(gate_sha "$classpath_tmp")" "$(gate_sha "$report_tmp")" \
       "$(gate_sha "$cells_tmp")" "$(gate_sha "$log_tmp")" \
       > "$pass_tmp" &&
     rm -f -- "$dir/$key.pass" &&
     mv -f -- "$manifest_tmp" "$dir/$key.manifest" &&
     mv -f -- "$classpath_tmp" "$dir/$key.classpath" &&
     mv -f -- "$report_tmp" "$dir/$key.catalog-report.txt" &&
     mv -f -- "$cells_tmp" "$dir/$key.catalog-report.txt.cells.json" &&
     mv -f -- "$log_tmp" "$dir/$key.gate.log" &&
     mv -f -- "$pass_tmp" "$dir/$key.pass"; then
    printf 'GATE_PASS_KEPT=%s\n' "$key"
    printf '%s\n' "$GATE_CLASSPATH_NOTE"
    return 0
  fi
  printf 'workflow: could not keep the gate pass for reuse under %s\n' "$dir" >&2
  return 1
}
if (( GATE_STATUS == 0 )) && [[ -n $GATE_KEY ]]; then
  gate_keep_pass || true
  # Whatever was staged and not renamed away is a leftover of a failed attempt.
  if ((${#GATE_STAGED[@]})); then rm -f -- "${GATE_STAGED[@]}"; fi
fi
# A failed gate keeps its own exit status; the source census runs only on its final PASS.
if (( GATE_STATUS == 0 )); then gate_source_census || exit 5; fi
exit "$GATE_STATUS"
}
