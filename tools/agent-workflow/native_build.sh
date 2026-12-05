#!/usr/bin/env bash
# Canonical native build; see README.md. No tests run here. Backend flags and the
# compiler-cache contract are fixed. Build threads default to 12; DL4J_BUILD_THREADS=<n>
# overrides them for one run (16 needs ~80 GB free RAM: exit 143 is the OOM killer).
{
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/workflow_common.sh"
CHIPS='cpu|cpu-selective|cuda|cuda-cudnn|zluda-miopen|vulkan|levelzero|tpu'
[[ $# -ge 2 && $# -le 3 ]] || workflow_die "usage: native_build.sh <$CHIPS> <tag> [--with-api | --types=<list>]"
CHIP=$1
TAG=$2
WITH_API=
# cpu-selective (INC-6d39a6852ec3): the datatype list it builds. The default avoids every string
# TypeValidation.cmake treats as a debug profile; the read-back below proves the list was honored.
SELECTIVE_TYPES='bool;int32;int64;float32'
case "${3:-}" in
  '') ;;
  --with-api) WITH_API=--with-api ;;
  --types=?*)
    [[ $CHIP == cpu-selective ]] || workflow_die '--types= applies to the cpu-selective chip only'
    SELECTIVE_TYPES=${3#--types=}
    [[ $SELECTIVE_TYPES =~ ^[a-z0-9_]+(\;[a-z0-9_]+)*$ ]] ||
      workflow_die '--types= takes a ;-separated list of lower-case type names' ;;
  *) workflow_die 'the only optional arguments are --with-api (cpu; nd4j-api is not built by default, java_install.sh installs it alone) and --types=<list> (cpu-selective)' ;;
esac
workflow_validate_tag "$TAG"
[[ $CHIP =~ ^($CHIPS)$ ]] || workflow_die "chip must be $CHIPS"
[[ -z $WITH_API || $CHIP == cpu ]] || workflow_die '--with-api applies to the cpu chip only'
# The install replaces backend jars in ~/.m2 that live test runs and test compiles read. Refuse
# (exit 75, nothing ran) while one of an affected backend is alive: LOW batches bypass the lane,
# so the lane alone does not exclude them (workflow_guard.sh). Builds of other chips do not conflict:
# each chip has its own blasbuild directory and buildnativeoperations.sh locks it.
source "$WORKFLOW_DIR/workflow_guard.sh"
workflow__chip_installs "$CHIP" "$WITH_API"
[[ -z $REPLY ]] || workflow_refuse_if_live native_build.sh 'test ptc' "$REPLY"
# Durable evidence root (INC-6947e2d81ad8): checked before anything runs, so a relative root never costs a build.
EVIDENCE_ROOT=${WORKFLOW_EVIDENCE_ROOT-"$HOME/.cache/dl4j-workflow-evidence"}
[[ $EVIDENCE_ROOT == /* ]] || workflow_die 'WORKFLOW_EVIDENCE_ROOT must be an absolute path'
workflow_maven
DL4J_COMPILER_CACHE=${DL4J_COMPILER_CACHE-"$HOME/miniconda3/bin/ccache"}
[[ $DL4J_COMPILER_CACHE == /* && -f $DL4J_COMPILER_CACHE && -x $DL4J_COMPILER_CACHE ]] ||
  workflow_die 'DL4J_COMPILER_CACHE must name an absolute executable file (default: $HOME/miniconda3/bin/ccache)'
# buildnativeoperations.sh splits CMAKE_ARGUMENTS on whitespace.
[[ $DL4J_COMPILER_CACHE != *[[:space:]\*\?\[]* ]] ||
  workflow_die 'DL4J_COMPILER_CACHE cannot contain whitespace or glob characters in CMAKE_ARGUMENTS'
# CCACHE_PROGRAM is the input libnd4j/CMakeLists.txt reads: it FORCE-sets the C/CXX
# launchers from it (SmartCcache.cmake then wraps it in smart_ccache.sh), so launcher
# -D values are overwritten, and without this find_program takes the first ccache on
# PATH and keeps it in CMakeCache.txt. buildnativeoperations.sh's contract check
# compares the wrapper's binary against DL4J_COMPILER_CACHE after configure.
CMAKE_ARGS="-DCCACHE_PROGRAM:FILEPATH=$DL4J_COMPILER_CACHE -DSD_PACKAGE_SDX_RUNTIME_BINDINGS=OFF"
# The compiler JavaCPP would run itself (its linux-x86_64 platform.compiler is g++), resolved once so
# javacpp_cached_cxx.sh compiles and links with exactly that binary.
DL4J_JNI_COMPILER=$(command -v g++) || workflow_die 'g++ is not on PATH (JavaCPP compiles the JNI library with it)'
BUILD_THREADS=${DL4J_BUILD_THREADS-12}
[[ $BUILD_THREADS =~ ^[1-9][0-9]*$ ]] || workflow_die 'DL4J_BUILD_THREADS must be a positive integer'
COMMON=(-Dlibnd4j.buildthreads="$BUILD_THREADS" -Dlibnd4j.log=libnd4j-build.log -Dlibnd4j.oom.velocity.threshold=15)
# The libnd4j source-tree zip (~5 GB; assembly.xml and CUDA's assembly-cuda.xml) is
# release packaging, about 5 of 8.5 minutes per rebuild. nd4j-api's cpu profile
# depends on it, so it is built exactly when :nd4j-api is in the reactor.
SKIP_ASSEMBLY=(-Dassembly.skipAssembly=true -Dlibnd4j.cuda.assembly.skip=true)
CUDA_MODULES=libnd4j,:nd4j-cuda-12.9-preset,:nd4j-cuda-12.9-backend-common
# javacpp_cached_cxx.sh splits JavaCPP's one-call JNI compile+link so ccache caches the JNI objects.
CPU_ARGS=(-Pnative,cpu -Dlibnd4j.triton=ON -Dlibnd4j.mlx=ON
  -Djavacpp.platform.compiler="$WORKFLOW_REPO/tools/agent-workflow/javacpp_cached_cxx.sh")
GOAL=install
case "$CHIP" in
  cpu)
    MODULES=libnd4j,:nd4j-native-preset,:nd4j-cpu-backend-common,:nd4j-native
    [[ -z $WITH_API ]] || MODULES=libnd4j,:nd4j-api,:nd4j-native-preset,:nd4j-cpu-backend-common,:nd4j-native
    ARGS=("${CPU_ARGS[@]}") ;;
  # Selective-datatype CPU lane (INC-6d39a6852ec3): the cpu flags plus -Dlibnd4j.datatypes, in its OWN
  # blasbuild directory (own CMakeCache.txt, smart_ccache.sh, .ccache_hashes, compile_commands.json), so
  # blasbuild/cpu is never touched. NATIVE-ONLY and NEVER INSTALLED: a selective artifact in ~/.m2 that tests
  # consumed would silently narrow every type they exercise. Goal `compile` runs libnd4j's native build (the
  # javacpp build execution is bound to compile, libnd4j/pom.xml:1411-1416) and no package/install/deploy phase.
  cpu-selective)
    MODULES=libnd4j
    GOAL=compile
    ARGS=("${CPU_ARGS[@]}" -Dlibnd4j.outputPath="$WORKFLOW_REPO/libnd4j/blasbuild/cpu-selective"
      -Dlibnd4j.datatypes="$SELECTIVE_TYPES") ;;
  cuda)
    MODULES=$CUDA_MODULES,:nd4j-cuda-12.9
    ARGS=(-Pnative,cuda -Dlibnd4j.triton=ON -Dlibnd4j.chip=cuda) ;;
  # Helper flavors: own blasbuild directory and classifier, so they never
  # reconfigure blasbuild/cuda or replace the plain cuda jar
  # (workflow_backend selects them in platform-tests). -Dlibnd4j.compute stays unset.
  # cuda-cudnn also carries the MLX lane on MLX's CUDA backend (-Dlibnd4j.mlx=ON), as the cpu chip carries it on
  # MLX's CPU backend: MLX_BUILD_CUDA requires cuDNN unconditionally (setup_mlx, cmake/Dependencies.cmake), which
  # this flavor already links and the plain cuda chip does not.
  cuda-cudnn)
    MODULES=$CUDA_MODULES,:nd4j-cuda-12.9
    ARGS=(-Pnative,cuda -Dlibnd4j.triton=ON -Dlibnd4j.mlx=ON -Dlibnd4j.chip=cuda -Dlibnd4j.helper=cudnn
      -Dlibnd4j.outputPath="$WORKFLOW_REPO/libnd4j/blasbuild/cuda-cudnn"
      -Djavacpp.platform.extension=-cudnn -Dlibnd4j.classifier=linux-x86_64-cuda-12.9-cudnn) ;;
  zluda-miopen)
    MODULES=$CUDA_MODULES,:nd4j-zluda-12.9,:nd4j-zluda-12.9-platform
    ARGS=(-Pnative,cuda,zluda,zluda-platform -Dlibnd4j.triton=ON -Dlibnd4j.chip=cuda
      -Dlibnd4j.zluda=AMD -Dlibnd4j.helper=miopen
      -Dlibnd4j.outputPath="$WORKFLOW_REPO/libnd4j/blasbuild/zluda-miopen"
      -Djavacpp.platform.extension=-miopen -Dlibnd4j.classifier=linux-x86_64-cuda-12.9-miopen) ;;
  vulkan)
    MODULES=libnd4j,:nd4j-vulkan-preset,:nd4j-vulkan
    ARGS=(-Pnative,vulkan -Dlibnd4j.vulkan) ;;
  # Level Zero is a CPU-family build (host op tree + graph/levelzero, Triton ON).
  levelzero)
    MODULES=libnd4j,:nd4j-levelzero-preset,:nd4j-cpu-backend-common,:nd4j-levelzero
    ARGS=(-Pnative,levelzero -Dlibnd4j.levelzero -Dlibnd4j.triton=ON) ;;
  # -Dlibnd4j.tpu activates libnd4j/pom.xml's tpu profile (chip=tpu); no TPU needed to compile.
  tpu)
    MODULES=libnd4j,:nd4j-tpu-preset,:nd4j-cpu-backend-common,:nd4j-tpu
    ARGS=(-Pnative,tpu -Dlibnd4j.tpu=true) ;;
esac
ARGS+=("${COMMON[@]}" -pl "$MODULES")
[[ $MODULES == *:nd4j-api,* ]] || ARGS+=("${SKIP_ASSEMBLY[@]}")
# Fail closed (INC-6d39a6852ec3): the selective chip never reaches a phase that packages, installs or deploys.
if [[ $CHIP == cpu-selective ]]; then
  for a in "$GOAL" "${ARGS[@]}"; do
    [[ $a != install && $a != deploy && $a != package && $a != verify && $a != *:install* && $a != *:deploy* ]] ||
      workflow_die "cpu-selective must not run '$a': the selective build is never installed (INC-6d39a6852ec3)"
  done
fi
workflow_logs "$CHIP-build" "$TAG"
cd -- "$WORKFLOW_REPO"
BUILD_STATUS=0
CMAKE_ARGUMENTS="$CMAKE_ARGS" SD_REQUIRE_COMPILER_CACHE=ON DL4J_COMPILER_CACHE="$DL4J_COMPILER_CACHE" \
  DL4J_JNI_COMPILER="$DL4J_JNI_COMPILER" workflow_run_logged "$WORKFLOW_LOG_DIR/build.log" "$MVN" "${ARGS[@]}" "$GOAL" -DskipTests || BUILD_STATUS=$?
# The next build overwrites blasbuild's native log; keep this run's copy.
NATIVE_LOG="$WORKFLOW_REPO/libnd4j/blasbuild/$CHIP/libnd4j-build.log"
[[ $CHIP != vulkan ]] || NATIVE_LOG="$WORKFLOW_REPO/libnd4j/blasbuild/vulkan/linux-x86_64/libnd4j-build.log"
if [[ -f $NATIVE_LOG ]]; then
  cp -- "$NATIVE_LOG" "$WORKFLOW_LOG_DIR/libnd4j-build.log"
  printf 'NATIVE_LOG=%s\n' "$WORKFLOW_LOG_DIR/libnd4j-build.log"
fi
# cpu-selective read-back (INC-6d39a6852ec3). Evidence is ALWAYS recorded: the first run, before the
# type-availability unit lands, is expected red, and its recorded tree is that unit's "before". The
# assertions read the build's own resolved type record (type_availability.resolved, written by
# cmake/TypeAvailability.cmake), never a second name->HAS table here. --types is compared to REQUESTED,
# never to AVAILABLE (naming one FP8 format makes both available).
selective_verify() {
  local dir=$1 types=$2 evidence=$3 flags cache config resolved f got want line
  flags=$dir/CMakeFiles/nd4jcpu_object.dir/flags.make cache=$dir/CMakeCache.txt
  config=$dir/include/config.h resolved=$dir/type_availability.resolved
  mkdir -p -- "$evidence"
  for f in "$flags" "$config" "$resolved"; do [[ ! -f $f ]] || cp -- "$f" "$evidence/"; done
  [[ ! -f $cache ]] || { grep -E '^SRCORE_(USE_SELECTIVE|VALIDATED)_TYPES:' "$cache" || true; } > "$evidence/CMakeCache.SRCORE.txt"
  printf 'SELECTIVE_EVIDENCE=%s\n' "$evidence"
  for f in "$flags" "$cache" "$config"; do
    [[ -f $f ]] || { printf 'workflow: cpu-selective: %s is missing after the build\n' "$f" >&2; return 1; }
  done
  [[ -f $resolved ]] ||
    { printf 'workflow: cpu-selective: no %s (the type-availability unit has not landed)\n' "$resolved" >&2; return 1; }
  { grep -Fxq 'MODE=SELECTIVE' "$resolved" && grep -Fxq "REQUESTED=$types" "$resolved"; } ||
    { printf 'workflow: cpu-selective: %s does not record MODE=SELECTIVE with REQUESTED=%s\n' "$resolved" "$types" >&2; return 1; }
  got=$( { grep -Eo -- '-DHAS_[A-Z0-9_]+' "$flags" || true; } | LC_ALL=C sort -u | tr '\n' ' ')
  want=
  while IFS= read -r line; do
    [[ $line == HAS=* ]] || continue
    for f in ${line#HAS=}; do want+="-D$f"$'\n'; done
  done < "$resolved"
  want=$(printf '%s' "$want" | LC_ALL=C sort -u | tr '\n' ' ')
  [[ -n $want && $got == "$want" ]] ||
    { printf 'workflow: cpu-selective: flags.make defines [%s], the resolved table says [%s]\n' "$got" "$want" >&2; return 1; }
  grep -Eq -- '(^| )-DSD_SELECTIVE_TYPES=1( |$)' "$flags" ||
    { printf 'workflow: cpu-selective: %s lacks -DSD_SELECTIVE_TYPES=1\n' "$flags" >&2; return 1; }
  grep -Fxq '#define SD_SELECTIVE_TYPES 1' "$config" ||
    { printf 'workflow: cpu-selective: %s does not say SD_SELECTIVE_TYPES 1\n' "$config" >&2; return 1; }
  grep -Fxq 'SRCORE_USE_SELECTIVE_TYPES:INTERNAL=TRUE' "$cache" ||
    { printf 'workflow: cpu-selective: %s does not record the selective decision\n' "$cache" >&2; return 1; }
}
if [[ $CHIP == cpu-selective && $BUILD_STATUS == 0 ]]; then
  if selective_verify "$WORKFLOW_REPO/libnd4j/blasbuild/cpu-selective" "$SELECTIVE_TYPES" "$WORKFLOW_LOG_DIR/selective-evidence"; then
    printf 'SELECTIVE_TYPES_VERIFIED=%s\n' "$SELECTIVE_TYPES"
  else
    BUILD_STATUS=1
  fi
fi
# Source-only implementation census (source_census.py: declarations, no JVM). It runs only after a green build of an
# installed chip (cpu-selective is never installed), re-reads this chip's compile database, carries the other
# artifacts from its previous ledger entry, and appends a source-summary entry plus latest-source-summary.md. It never
# changes the build's own verdict: a failure sets CENSUS_FAILED, and the run exits 5 (no other workflow outcome uses 5)
# only after the evidence copy below and only when the build itself passed. Its log is copied with the rest.
CENSUS_FAILED=0
if [[ $BUILD_STATUS == 0 && $CHIP != cpu-selective ]]; then
  CENSUS_LOG="$WORKFLOW_LOG_DIR/source-census.log"
  if ! python3 "$WORKFLOW_REPO/tools/agent-workflow/source_census.py" record --tag "$TAG" --chip "$CHIP" 2>&1 |
      tee -- "$CENSUS_LOG"; then
    printf 'workflow: BUILD OK, SOURCE CENSUS FAILED (exiting 5); log=%s\n' "$CENSUS_LOG" >&2
    CENSUS_FAILED=1
  fi
fi
# Durable by default (INC-6947e2d81ad8): WORKFLOW_LOG_DIR lives under ${TMPDIR:-/tmp}, which is the only home of a
# run's evidence unless something copies it. Every run, of every chip, copies its whole log directory (build.log,
# libnd4j-build.log, selective-evidence/) to a deterministic directory named by chip and tag: the basename of the
# mktemp directory is dl4j-<chip>-build-<tag>.XXXXXX, so a rerun of the same tag never clobbers an earlier run.
# WORKFLOW_EVIDENCE_ROOT only moves the root. A failed copy fails the run; a build failure code is kept. No pruning:
# retention is the user's decision.
EVIDENCE_DIR=$EVIDENCE_ROOT/$CHIP-build/$(basename -- "$WORKFLOW_LOG_DIR")
if mkdir -p -- "$EVIDENCE_DIR" && cp -R -- "$WORKFLOW_LOG_DIR"/. "$EVIDENCE_DIR"/; then
  read -r EVIDENCE_BYTES _ < <(du -sb -- "$EVIDENCE_DIR")
  printf 'DURABLE_EVIDENCE=%s\nDURABLE_EVIDENCE_BYTES=%s\n' "$EVIDENCE_DIR" "$EVIDENCE_BYTES"
else
  printf 'workflow: cannot copy the run evidence to %s\n' "$EVIDENCE_DIR" >&2
  [[ $BUILD_STATUS != 0 ]] || BUILD_STATUS=1
fi
(( BUILD_STATUS == 0 )) || exit "$BUILD_STATUS"
(( CENSUS_FAILED == 0 )) || exit 5
exit 0
}
