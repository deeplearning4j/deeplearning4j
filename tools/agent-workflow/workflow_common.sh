#!/usr/bin/env bash
# Shared implementation for the tracked workflow wrappers. Source, do not execute.
# Callers use set -euo pipefail. Admission and queueing are the kompile harness's job; the
# wrappers take no locks.
WORKFLOW_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
WORKFLOW_REPO=$(cd -- "$WORKFLOW_DIR/../.." && pwd -P)
# Extra -Dname=value properties for test stages (run_test_batch.sh --define).
WORKFLOW_TEST_DEFINES=()
# platform-tests selects a native artifact by (backend.artifactId, classifier) -- see
# platform-tests/pom.xml's "<classifier>${platform.classifier}</classifier>" dependency.
# A classifier-distinct helper variant (cuda-cudnn, zluda-miopen; see native_build.sh and
# workflow_backend() below) needs -Dplatform.classifier set on EVERY mvn test invocation,
# including kernelspec_gate.sh's own separate bash process -- this is exported (not just a
# shell variable) specifically so that child process inherits it rather than losing the
# flavor when run_test_batch.sh re-invokes workflow_backend with only the resolved
# artifactId string.
export WORKFLOW_PLATFORM_CLASSIFIER=${WORKFLOW_PLATFORM_CLASSIFIER-}

workflow_die() { printf 'workflow: %s\n' "$*" >&2; exit 2; }

workflow_validate_tag() {
  [[ $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || workflow_die "invalid log tag: $1"
}

# A test-stage Maven property. The wrapper owns backend and test selection, so
# those names are refused rather than silently overridden. Every batch runs from the one
# platform-tests/target, the default JavaCPP cache (~/.javacpp/cache, which JavaCPP locks
# itself) and the one local Maven repository (~/.m2/repository), so per-batch build, cache or
# repository directories are refused too: they only duplicate gigabytes of extracted libraries,
# compiled classes and jars that nothing deletes, and test something other than what was installed.
workflow_validate_define() {
  local name=${1%%=*}
  [[ $1 == *=* && $name =~ ^[A-Za-z][A-Za-z0-9_.-]*$ ]] || workflow_die "--define expects NAME=VALUE: $1"
  [[ $1 != *$'\n'* && $1 != *$'\r'* && $1 != *$'\t'* ]] || workflow_die "--define value must be one line: $name"
  case "$name" in
    backend.artifactId|test|failIfNoTests|surefire.failIfNoSpecifiedTests|platform.tests.reportsDirectory)
      workflow_die "--define may not override wrapper-owned property: $name" ;;
    platform.tests.buildDirectory|org.bytedeco.javacpp.cachedir|maven.repo.local|maven.repo.local.*)
      workflow_die "--define $name is refused: batches share platform-tests/target, ~/.javacpp/cache and ~/.m2/repository" ;;
  esac
}

workflow_validate_count() {
  [[ $1 =~ ^[1-9][0-9]{0,8}$ ]] || workflow_die "expected test count must be a positive integer (at most 9 digits): $1"
}

workflow_maven() {
  MVN=${MVN-"$HOME/dev-apps/mvn/bin/mvn"}
  [[ $MVN == /* && -f $MVN && -x $MVN ]] ||
    workflow_die 'MVN must name an absolute executable file (default: $HOME/dev-apps/mvn/bin/mvn)'
}

workflow_backend() {
  # Reset on every call: a prior cuda-cudnn/zluda-miopen call's classifier must not leak
  # into a later plain-artifactId call in the SAME process (run_test_batch.sh calls this
  # once itself, so this mainly guards repeat/test callers, not the gate subprocess case --
  # that one deliberately relies on the EXPORTED value surviving across processes, see above).
  WORKFLOW_PLATFORM_CLASSIFIER=
  case "$1" in
    cpu|native|nd4j-native) WORKFLOW_BACKEND=nd4j-native ;;
    cuda|nd4j-cuda-12.9) WORKFLOW_BACKEND=nd4j-cuda-12.9 ;;
    # cuda-cudnn/zluda-miopen select the SAME backend artifactId native_build.sh's matching
    # flavor installs (see its cuda-cudnn/zluda-miopen cases) but with the classifier-distinct
    # jar those flavors attach -Dlibnd4j.classifier=... under, so they never resolve to the
    # plain cuda (or zluda) build that happens to share the artifactId.
    cuda-cudnn)
      WORKFLOW_BACKEND=nd4j-cuda-12.9
      WORKFLOW_PLATFORM_CLASSIFIER=linux-x86_64-cuda-12.9-cudnn ;;
    zluda-miopen)
      # Untested/blocked: see native_build.sh's zluda-miopen comment (HAVE_MIOPEN detection,
      # owned by delegationCore1). Wired here so test selection is ready once that lands.
      WORKFLOW_BACKEND=nd4j-zluda-12.9
      WORKFLOW_PLATFORM_CLASSIFIER=linux-x86_64-cuda-12.9-miopen ;;
    vulkan|nd4j-vulkan) WORKFLOW_BACKEND=nd4j-vulkan ;;
    tpu|nd4j-tpu) WORKFLOW_BACKEND=nd4j-tpu ;;
    nd4j-*)
      [[ $1 =~ ^nd4j-[a-zA-Z0-9_.-]+$ ]] || workflow_die "invalid backend: $1"
      WORKFLOW_BACKEND=$1 ;;
    *) workflow_die "unknown backend: $1 (use cpu|cuda|cuda-cudnn|zluda-miopen|vulkan|tpu or nd4j-* artifactId)" ;;
  esac
  WORKFLOW_TEST_PROFILE=()
  if [[ $WORKFLOW_BACKEND == nd4j-vulkan ]]; then
    # test-vulkan narrows broad runs to the 'vulkan' JUnit tag. Every workflow
    # stage names its classes with -Dtest, so the tag filter would select none
    # of them (the gate and parity classes are not tagged): clear it.
    WORKFLOW_TEST_PROFILE=(-Ptest-vulkan -Dvulkan.test.groups=)
  elif [[ $WORKFLOW_BACKEND == nd4j-tpu ]]; then
    # test-tpu (platform-tests/pom.xml) sets backend.artifactId/platform.classifier for
    # nd4j-tpu AND narrows surefire to the 'tpu' JUnit tag the same way test-vulkan does;
    # clear it for the same reason -- the gate/catalog classes carry no such tag.
    WORKFLOW_TEST_PROFILE=(-Ptest-tpu -Dtpu.test.groups=)
  fi
  # Export (not just set) so a SEPARATE bash process -- kernelspec_gate.sh, invoked by
  # run_test_batch.sh with only the resolved artifactId string as $1 -- still has it when
  # its own workflow_backend() call hits the generic nd4j-* passthrough branch, which does
  # not know about any classifier.
  export WORKFLOW_PLATFORM_CLASSIFIER
}

workflow_logs() {
  local purpose=$1 tag=$2 root=${WORKFLOW_LOG_ROOT-${TMPDIR:-/tmp}}
  [[ $root == /* && -d $root && -w $root ]] ||
    workflow_die 'WORKFLOW_LOG_ROOT must be an existing writable absolute directory'
  WORKFLOW_LOG_DIR=$(mktemp -d -- "$root/dl4j-${purpose}-${tag}.XXXXXX") ||
    workflow_die 'cannot create unique log directory'
  printf 'WORKFLOW_LOG_DIR=%s\n' "$WORKFLOW_LOG_DIR"
}

# Batches may run side by side, and ~/.dl4j/test-results (written by every test JVM) does not say
# which batch wrote a line. A batch therefore gives its test JVMs a result store of its own, below
# its log directory, and hands the same directory to the coverage tallies
# (WORKFLOW_RESULTS_RUN_ARGS=(--run-dir DIR)), so a tally holds this batch's evidence and never a
# concurrent batch's. run_test_batch.sh --delta, which reads the shared store, does not call this.
# Call after workflow_logs and the WORKFLOW_TEST_DEFINES assignment.
workflow_private_results() {
  local define
  for define in "${WORKFLOW_TEST_DEFINES[@]}"; do
    [[ $define != -Ddl4j.test.results.dir=* ]] ||
      workflow_die 'the batch owns dl4j.test.results.dir (its evidence store); do not pass it'
  done
  WORKFLOW_TEST_DEFINES+=("-Ddl4j.test.results.dir=$WORKFLOW_LOG_DIR/test-results")
  WORKFLOW_RESULTS_RUN_ARGS=(--run-dir "$WORKFLOW_LOG_DIR")
}

# ---- Test classes ------------------------------------------------------------------------
# Test wrappers run `surefire:test` only (workflow_test_stage) and never compile, so platform-tests
# is compiled only by pt_test_compile.sh, run alone, whenever what the classes depend on changed:
#   WORKFLOW_TEST_SRC_INPUTS: the CONTENT of every file under platform-tests/src (relative path and
#     sha256) and of platform-tests/pom.xml, the root pom.xml and .mvn/. Content, not mtime: a touch, an
#     editor save without a change, or a revert that restores identical bytes keeps the classes current.
#     Hashing the ~50 MB tree costs well under a second.
#   WORKFLOW_TEST_JAR_INPUTS: the installed org.eclipse.deeplearning4j jars (path, size, mtime)
#     except backends, presets, backend-common and libnd4j. The test sources compile against
#     every backend, so a native build never makes the classes stale; an nd4j-api install does.
# The stamp pt_test_compile.sh writes records the inputs it compiled.
WORKFLOW_TEST_STAMP=$WORKFLOW_REPO/platform-tests/target/.workflow-test-classes

# Sets WORKFLOW_TEST_POMS to the build files every platform-tests compile reads.
workflow__test_poms() {
  WORKFLOW_TEST_POMS=("$WORKFLOW_REPO/platform-tests/pom.xml" "$WORKFLOW_REPO/pom.xml")
  [[ -d $WORKFLOW_REPO/.mvn ]] && WORKFLOW_TEST_POMS+=("$WORKFLOW_REPO/.mvn")
  return 0
}

# Usage: workflow__test_inputs
workflow__test_inputs() {
  local repo=$HOME/.m2/repository group
  workflow__test_poms
  WORKFLOW_TEST_SRC_INPUTS=$( { ( cd -- "$WORKFLOW_REPO/platform-tests/src" &&
        find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum -- );
      find "${WORKFLOW_TEST_POMS[@]}" -type f -exec sha256sum -- {} + | LC_ALL=C sort; } | sha256sum) ||
    workflow_die 'cannot hash the platform-tests sources'
  WORKFLOW_TEST_SRC_INPUTS=${WORKFLOW_TEST_SRC_INPUTS%% *}
  group=$repo/org/eclipse/deeplearning4j
  if [[ -d $group ]]; then
    WORKFLOW_TEST_JAR_INPUTS=$(find "$group" -mindepth 1 \( -path "$group/nd4j-native*" \
        -o -path "$group/nd4j-cuda*" -o -path "$group/nd4j-vulkan*" -o -path "$group/nd4j-zluda*" \
        -o -path "$group/nd4j-tpu*" -o -path "$group/nd4j-levelzero*" -o -path "$group/nd4j-metal*" \
        -o -path "$group/nd4j-hexagon*" -o -path "$group/*-preset" -o -path "$group/*backend-common" \
        -o -path "$group/libnd4j" \) -prune -o -name '*.jar' -type f -printf '%P\t%s\t%T@\n' |
      LC_ALL=C sort | sha256sum) || workflow_die "cannot hash the installed jars under $group"
  else
    WORKFLOW_TEST_JAR_INPUTS=$(printf '' | sha256sum)
  fi
  WORKFLOW_TEST_JAR_INPUTS=${WORKFLOW_TEST_JAR_INPUTS%% *}
}

# Sets WORKFLOW_TEST_SRC_INPUTS_MTIME to the source input in the stamp format that came before content
# hashing (path, size, mtime). A stamp in that format still names current classes while it matches, so
# the switch to content hashing does not by itself force a recompile; the next compile writes content.
workflow__test_src_inputs_mtime() {
  workflow__test_poms
  WORKFLOW_TEST_SRC_INPUTS_MTIME=$( { find "$WORKFLOW_REPO/platform-tests/src" -type f -printf '%P\t%s\t%T@\n' |
      LC_ALL=C sort; find "${WORKFLOW_TEST_POMS[@]}" -type f -exec sha256sum -- {} + | LC_ALL=C sort; } | sha256sum) ||
    workflow_die 'cannot hash the platform-tests sources'
  WORKFLOW_TEST_SRC_INPUTS_MTIME=${WORKFLOW_TEST_SRC_INPUTS_MTIME%% *}
}

# Sets WORKFLOW_TEST_STAMP_SRC and WORKFLOW_TEST_STAMP_JARS (empty without a stamp).
workflow__read_test_stamp() {
  WORKFLOW_TEST_STAMP_SRC=
  WORKFLOW_TEST_STAMP_JARS=
  local line
  [[ -f $WORKFLOW_TEST_STAMP ]] || return 0
  while IFS= read -r line || [[ -n $line ]]; do
    case $line in
      src=*) WORKFLOW_TEST_STAMP_SRC=${line#src=} ;;
      jars=*) WORKFLOW_TEST_STAMP_JARS=${line#jars=} ;;
    esac
  done < "$WORKFLOW_TEST_STAMP"
}

# pt_test_compile.sh, after a successful compile, with the inputs read before it started.
workflow_write_test_stamp() {
  mkdir -p -- "${WORKFLOW_TEST_STAMP%/*}" &&
    printf 'src=%s\njars=%s\n' "$1" "$2" > "$WORKFLOW_TEST_STAMP.tmp.$$" &&
    mv -f -- "$WORKFLOW_TEST_STAMP.tmp.$$" "$WORKFLOW_TEST_STAMP" ||
    workflow_die "cannot write $WORKFLOW_TEST_STAMP"
}

# Before a test wrapper runs Surefire: refuses (exit 2, no Maven started) unless the stamp names the
# current inputs. A test wrapper never compiles. A compile inside one batch rewrites
# platform-tests/target under every other batch's running Surefire scan and forks, and two batches
# that both find the stamp stale compile into the same tree at once. pt_test_compile.sh, launched alone
# after a jar install or a platform-tests save, is the only writer.
# Usage: workflow_require_current_test_classes BACKEND TAG [-Dname=value ...]
# (the defines are the stages' properties; none of them changes what the compile reads).
workflow_require_current_test_classes() {
  local backend=$1 tag=$2 stale=()
  workflow__test_inputs
  workflow__read_test_stamp
  if [[ $WORKFLOW_TEST_STAMP_SRC == "$WORKFLOW_TEST_SRC_INPUTS" &&
        $WORKFLOW_TEST_STAMP_JARS == "$WORKFLOW_TEST_JAR_INPUTS" ]]; then
    printf 'workflow: platform-tests classes are current; no compile\n'
    return 0
  fi
  if [[ -n $WORKFLOW_TEST_STAMP_SRC && $WORKFLOW_TEST_STAMP_JARS == "$WORKFLOW_TEST_JAR_INPUTS" ]]; then
    workflow__test_src_inputs_mtime
    if [[ $WORKFLOW_TEST_STAMP_SRC == "$WORKFLOW_TEST_SRC_INPUTS_MTIME" ]]; then
      printf 'workflow: platform-tests classes are current (stamp predates content hashing); no compile\n'
      return 0
    fi
  fi
  if [[ ! -f $WORKFLOW_TEST_STAMP ]]; then
    stale+=("no stamp at $WORKFLOW_TEST_STAMP")
  else
    [[ $WORKFLOW_TEST_STAMP_SRC == "$WORKFLOW_TEST_SRC_INPUTS" ]] || stale+=('platform-tests sources or poms changed')
    [[ $WORKFLOW_TEST_STAMP_JARS == "$WORKFLOW_TEST_JAR_INPUTS" ]] || stale+=('installed nd4j/dl4j jars changed')
  fi
  local reasons
  printf -v reasons '%s; ' "${stale[@]}"
  workflow_die "platform-tests classes are stale (${reasons%; }). Test wrappers never compile: run" \
    "bash tools/agent-workflow/pt_test_compile.sh $backend $tag alone, as its own launch, then relaunch"
}

workflow_run_logged() {
  local log=$1
  shift
  local -a status
  # The if condition prevents errexit from discarding PIPESTATUS. Both the
  # Maven exit and a failed tee (e.g. full disk) must fail the stage.
  if "$@" 2>&1 | tee -- "$log"; then
    status=("${PIPESTATUS[@]}")
  else
    status=("${PIPESTATUS[@]}")
  fi
  printf 'COMMAND_STATUS=%s TEE_STATUS=%s LOG=%s\n' "${status[0]}" "${status[1]}" "$log"
  if (( status[0] != 0 )); then return "${status[0]}"; fi
  if (( status[1] != 0 )); then return "${status[1]}"; fi
}

workflow_verify_tests() {
  # Surefire prints per-class rows then an aggregate row. Use the last row,
  # never sum both. Also reject failures/errors in ANY row. No report files.
  local log=$1 expected=${2:-} no_skips=${3:-false}
  local line tests=0 failures=0 errors=0 skipped=0 found=false bad=false
  local summary='Tests run: ([0-9]+), Failures: ([0-9]+), Errors: ([0-9]+), Skipped: ([0-9]+)'
  local ansi=$'\033''\[[0-?]*[ -/]*[@-~]'
  # A bash read loop runs at ~3 MB/s: a multi-GB diagnostics log held the lane ~15 minutes per scan.
  # sed strips the escape sequences exactly like the loop below (first match, repeated until none) and
  # grep passes on only the lines the summary pattern matches; the loop then sees exactly those lines.
  # LC_ALL=C is required, not cosmetic: under en_US.UTF-8 the range [0-?] matches no character at all
  # (not even 0), so the strip never removed an SGR code and a coloured "Tests run: 3, Failures: 1" row
  # passed unnoticed. In the C locale the ranges are byte ranges.
  while IFS= read -r line || [[ -n $line ]]; do
    while [[ $line =~ $ansi ]]; do line=${line/"${BASH_REMATCH[0]}"/}; done
    if [[ $line =~ $summary ]]; then
      found=true
      local value
      for value in "${BASH_REMATCH[@]:1}"; do
        [[ ${#value} -le 9 ]] || { printf 'workflow: invalid test summary in %s\n' "$log" >&2; return 1; }
      done
      tests=$((10#${BASH_REMATCH[1]}))
      failures=$((10#${BASH_REMATCH[2]}))
      errors=$((10#${BASH_REMATCH[3]}))
      skipped=$((10#${BASH_REMATCH[4]}))
      if (( failures != 0 || errors != 0 )); then bad=true; fi
    fi
  done < <(LC_ALL=C sed -E -e ':strip' -e "s#$ansi##" -e 't strip' -- "$log" | LC_ALL=C grep -a -E -- "$summary")
  if [[ $found != true || $bad == true ]] || (( tests <= skipped )); then
    printf 'workflow: missing/zero executed tests or failing test summary: %s\n' "$log" >&2
    return 1
  fi
  if [[ -n $expected ]] && (( tests != expected )); then
    printf 'workflow: expected %s tests, got %s: %s\n' "$expected" "$tests" "$log" >&2
    return 1
  fi
  if [[ $no_skips == true ]] && (( skipped != 0 )); then
    printf 'workflow: gate must not skip tests: %s\n' "$log" >&2
    return 1
  fi
  printf 'VERIFIED_TEST_COUNT=%s SKIPPED=%s LOG=%s\n' "$tests" "$skipped" "$log"
}

# The three lines by which a test JVM names the backend it initialized. workflow_verify_backend reads
# them; workflow_verify_no_backend requires their absence. grep -E and Python re accept all four patterns.
WORKFLOW_BACKEND_LOADED_PATTERN='Loaded \[([A-Za-z0-9_]+)\] backend'
WORKFLOW_BACKEND_PRIMARY_PATTERN='Nd4j - +Primary: ([A-Za-z0-9_]+) \(priority'
WORKFLOW_BACKEND_SINGLE_PATTERN='MultiBackendNativeOpsHolder - Single backend mode: .* \((nd4j-[A-Za-z0-9_]+)\) only'
WORKFLOW_BACKEND_LINE_PATTERN="$WORKFLOW_BACKEND_LOADED_PATTERN|$WORKFLOW_BACKEND_PRIMARY_PATTERN|$WORKFLOW_BACKEND_SINGLE_PATTERN"

workflow_verify_backend() {
  # Nd4jBackend loads the first AVAILABLE backend on the classpath, so a requested
  # backend whose device init fails (e.g. CUDA error 999 after a host suspend) still
  # yields a passing run on another one. A forked JVM names the backend it chose in
  # Nd4jBackend's "Loaded [<class>] backend" line -- unless BaseND4JTest.beforeTest already
  # set org.nd4j.log.initialization=false before ND4J first initialized -- and, in
  # multi-backend mode, in Nd4j's ungated "Primary: <class> (priority N)" line. In
  # single-backend mode with initialization logging off, neither appears; the native-ops
  # holder's ungated "Single backend mode: <name> (<artifact family>) only" line then names
  # the one backend that loaded (MultiBackendNativeOpsHolder's BACKEND_REGISTRY display
  # names). Every named backend must be the requested one.
  local log=$1 expected_class expected_family line loaded=0 primaries=0 singles=0 mismatched=false
  case "$WORKFLOW_BACKEND" in
    nd4j-native) expected_class=CpuBackend; expected_family=nd4j-native ;;
    nd4j-cuda-*) expected_class=JCublasBackend; expected_family=nd4j-cuda ;;
    nd4j-zluda-*) expected_class=JZludaBackend; expected_family=nd4j-zluda ;;
    nd4j-vulkan) expected_class=VulkanBackend; expected_family=nd4j-vulkan ;;
    nd4j-levelzero) expected_class=LevelZeroBackend; expected_family=nd4j-levelzero ;;
    nd4j-tpu) expected_class=JTpuBackend; expected_family=nd4j-tpu ;;
    nd4j-metal) expected_class=JMetalBackend; expected_family=nd4j-metal ;;
    nd4j-hexagon) expected_class=HexagonBackend; expected_family=nd4j-hexagon ;;
    *) printf 'workflow: no Nd4jBackend class known for %s\n' "$WORKFLOW_BACKEND" >&2; return 1 ;;
  esac
  local loaded_pattern=$WORKFLOW_BACKEND_LOADED_PATTERN
  local primary_pattern=$WORKFLOW_BACKEND_PRIMARY_PATTERN
  local single_pattern=$WORKFLOW_BACKEND_SINGLE_PATTERN
  local named expected
  # Only lines one of the three patterns matches can change the result; grep selects them at disk speed
  # (a bash read loop over a multi-GB diagnostics log held the lane ~15 minutes).
  while IFS= read -r line || [[ -n $line ]]; do
    named=
    expected=$expected_class
    if [[ $line =~ $loaded_pattern ]]; then
      loaded=$((loaded + 1))
      named=${BASH_REMATCH[1]}
    elif [[ $line =~ $primary_pattern ]]; then
      primaries=$((primaries + 1))
      named=${BASH_REMATCH[1]}
    elif [[ $line =~ $single_pattern ]]; then
      singles=$((singles + 1))
      named=${BASH_REMATCH[1]}
      expected=$expected_family
    fi
    if [[ -n $named && $named != "$expected" ]]; then
      mismatched=true
      printf 'workflow: %s requested but a test JVM chose [%s]: %s\n' "$WORKFLOW_BACKEND" "$named" "$log" >&2
    fi
  done < <(LC_ALL=C grep -a -E -- "$loaded_pattern|$primary_pattern|$single_pattern" "$log")
  if (( loaded == 0 && primaries == 0 && singles == 0 )); then
    printf 'workflow: no "Loaded [...] backend", "Primary: ..." or "Single backend mode: ..." backend line in %s\n' "$log" >&2
    return 1
  fi
  [[ $mismatched != true ]] || return 1
  # One JVM can log several of these lines; each line kind appears at most once per JVM.
  local jvms=$loaded
  (( primaries > jvms )) && jvms=$primaries
  (( singles > jvms )) && jvms=$singles
  printf 'VERIFIED_BACKEND=%s JVMS=%s LOG=%s\n' "$expected_class" "$jvms" "$log"
}

# ---- Backend-free stages -----------------------------------------------------------------------
# A test class whose JVM never initializes ND4J (a source pin that only walks libnd4j) logs no
# "Loaded [...] backend" line, so workflow_verify_backend would fail its stage. Such a class carries
# TagNames.BACKEND_FREE (nd4j-common-tests). The wrapper reads that tag from the COMPILED class under
# platform-tests/target/test-classes: class_tags.py parses the class file's RuntimeVisibleAnnotations, so no
# class-name pattern, comment or source text is trusted. The tag's value comes from the constant in
# TagNames.java, so the literal lives in one place. Only a @Tag on the class itself (or on an enclosing
# class, which JUnit inherits into @Nested classes) counts: a tag inherited from a superclass or reached
# through a meta-annotation reads as untagged, which keeps the stage on the backend-line check (fail
# closed). A stage's classes are the "[INFO] Running <class>" lines of its log. A stage is all tagged (no
# backend line allowed) or all untagged (a backend line required); a mix fails.
WORKFLOW_TAG_NAMES_SOURCE=$WORKFLOW_REPO/nd4j/nd4j-common-tests/src/main/java/org/nd4j/common/tests/tags/TagNames.java
WORKFLOW_TEST_CLASSES_DIR=$WORKFLOW_REPO/platform-tests/target/test-classes
# What the last workflow_test_stage verified, for the stages.tsv backend column: "none" (backend-free), the
# requested backend artifactId, "mixed" or "unreadable" (the stage failed before any backend check), or "-"
# (no test stage ran). WORKFLOW_STAGE_TAGGED names the backend-free classes of a "none" stage.
WORKFLOW_STAGE_BACKEND=-
WORKFLOW_STAGE_TAGGED=

# Sets WORKFLOW_BACKEND_FREE_TAG from TagNames.BACKEND_FREE. Returns 1, naming the file, when it cannot.
workflow__backend_free_tag() {
  local line pattern='String[[:space:]]+BACKEND_FREE[[:space:]]*=[[:space:]]*"([^"]+)"'
  WORKFLOW_BACKEND_FREE_TAG=
  if [[ ! -f $WORKFLOW_TAG_NAMES_SOURCE ]]; then
    printf 'workflow: TagNames.BACKEND_FREE: no such file: %s\n' "$WORKFLOW_TAG_NAMES_SOURCE" >&2
    return 1
  fi
  while IFS= read -r line || [[ -n $line ]]; do
    if [[ $line =~ $pattern ]]; then WORKFLOW_BACKEND_FREE_TAG=${BASH_REMATCH[1]}; break; fi
  done < "$WORKFLOW_TAG_NAMES_SOURCE"
  if [[ -z $WORKFLOW_BACKEND_FREE_TAG ]]; then
    printf 'workflow: TagNames.BACKEND_FREE is not declared in %s\n' "$WORKFLOW_TAG_NAMES_SOURCE" >&2
    return 1
  fi
}

# Sets WORKFLOW_STAGE_BACKEND for the stage whose tee log is $1: "none" when every class that ran carries
# TagNames.BACKEND_FREE, else the requested backend. Returns 1, naming the classes, for a mixed stage or
# when the class tags cannot be read. A log that names no class keeps the backend-line check unchanged.
workflow_stage_backend_mode() {
  local log=$1 listing kind name tags
  local -a tagged=() untagged=()
  WORKFLOW_STAGE_BACKEND=$WORKFLOW_BACKEND
  WORKFLOW_STAGE_TAGGED=
  # grep keeps only the candidate lines (a multi-GB diagnostics log is not read by Python); class_tags.py
  # strips colour codes and keeps the exact "[INFO] Running <class>" lines.
  if ! listing=$( { LC_ALL=C grep -a -E -- 'INFO.{0,16} Running ' "$log" || true; } |
      python3 -I "$WORKFLOW_DIR/class_tags.py" tags --classes "$WORKFLOW_TEST_CLASSES_DIR" ); then
    printf 'workflow: cannot read the test class tags for %s\n' "$log" >&2
    WORKFLOW_STAGE_BACKEND=unreadable
    return 1
  fi
  [[ -n $listing ]] || return 0
  if ! workflow__backend_free_tag; then
    WORKFLOW_STAGE_BACKEND=unreadable
    return 1
  fi
  while IFS=' ' read -r kind name tags; do
    if [[ $kind == CLASS && ,$tags, == *",$WORKFLOW_BACKEND_FREE_TAG,"* ]]; then
      tagged+=("$name")
    else
      untagged+=("$name")
    fi
  done <<< "$listing"
  if (( ${#tagged[@]} != 0 && ${#untagged[@]} != 0 )); then
    printf 'workflow: stage mixes backend-free classes (%s) with classes that are not (%s); give each kind its own selector: %s\n' \
      "${tagged[*]}" "${untagged[*]}" "$log" >&2
    WORKFLOW_STAGE_BACKEND=mixed
    return 1
  fi
  if (( ${#tagged[@]} != 0 )); then
    WORKFLOW_STAGE_BACKEND=none
    WORKFLOW_STAGE_TAGGED=${tagged[*]}
  fi
}

# A backend-free stage must log no backend line: its classes never touch ND4J. A line means a tagged
# class does; the stage fails naming the class that was running when the first such line appeared.
workflow_verify_no_backend() {
  local log=$1 hits first
  hits=$(LC_ALL=C grep -a -c -E -- "$WORKFLOW_BACKEND_LINE_PATTERN" "$log" || true)
  if (( ${hits:-0} != 0 )); then
    first=$( { LC_ALL=C grep -a -n -E -- "INFO.{0,16} Running |$WORKFLOW_BACKEND_LINE_PATTERN" "$log" || true; } |
      python3 -I "$WORKFLOW_DIR/class_tags.py" first-line --pattern "$WORKFLOW_BACKEND_LINE_PATTERN" ) || first=
    printf 'workflow: backend-free stage (%s) initialized a backend: %s backend line(s), %s: %s\n' \
      "$WORKFLOW_STAGE_TAGGED" "$hits" "${first:-first line unattributed}" "$log" >&2
    return 1
  fi
  printf 'VERIFIED_BACKEND=none LOG=%s\n' "$log"
}

# Runs one Surefire stage. `surefire:test` alone, never the lifecycle: the lifecycle re-runs
# delombok and the compiler into platform-tests/target, which would rewrite classes under any
# other batch's running fork. workflow_require_current_test_classes checked them first. Reports go to this wrapper's log directory, not the shared target/surefire-reports.
workflow_test_stage() {
  local log=$1 selector=$2 expected=${3:-} no_skips=${4:-false} command_status=0 summary_status=0
  local classifier_arg=()
  WORKFLOW_STAGE_BACKEND=$WORKFLOW_BACKEND
  [[ -z ${WORKFLOW_PLATFORM_CLASSIFIER-} ]] || classifier_arg=("-Dplatform.classifier=$WORKFLOW_PLATFORM_CLASSIFIER")
  workflow_run_logged "$log" "$MVN" surefire:test "${WORKFLOW_TEST_PROFILE[@]}" "${WORKFLOW_TEST_DEFINES[@]}" \
    "-Dbackend.artifactId=$WORKFLOW_BACKEND" "${classifier_arg[@]}" \
    "-Dplatform.tests.reportsDirectory=$WORKFLOW_LOG_DIR/surefire-reports" \
    -DfailIfNoTests=true -Dsurefire.failIfNoSpecifiedTests=true \
    "-Dtest=$selector" || command_status=$?
  workflow_verify_tests "$log" "$expected" "$no_skips" || summary_status=$?
  local mode_status=0
  workflow_stage_backend_mode "$log" || mode_status=$?
  if (( mode_status != 0 )); then
    summary_status=1
  elif [[ $WORKFLOW_STAGE_BACKEND == none ]]; then
    workflow_verify_no_backend "$log" || summary_status=1
  else
    workflow_verify_backend "$log" || summary_status=1
  fi
  if (( command_status != 0 )); then return "$command_status"; fi
  return "$summary_status"
}
