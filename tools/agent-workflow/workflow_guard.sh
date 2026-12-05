#!/usr/bin/env bash
# Live-activity guard for the tracked workflow wrappers. Source after workflow_common.sh; do not execute.
#
# The kompile harness serializes only `high` launches through its lane. Plain cpu batches and
# `kompile.footprint=small` batches are `low` (.kompile/resource-policy.json), so a clear lane does
# not mean that nothing reads platform-tests/target or a backend's jars (INC-d78c01ece10f). The
# wrappers that write or read them check the process table themselves before they start:
#   pt_test_compile.sh  rewrites platform-tests/target: refuses while any test run or test compile is
#                       alive, or while a native build installs the jars of the backend it compiles for
#   native_build.sh     replaces a backend's jars in ~/.m2: refuses while a test run or test compile of
#                       a backend whose classpath it replaces is alive
#   run_test_batch.sh   reads both: refuses while a test compile is alive, or while a native build
#                       installs its backend's jars
# A refusal exits 75 (EX_TEMPFAIL) before anything ran: relaunch once the listed processes exit.
# The check runs once, at start; what launches after it is ordered by the harness and the launcher.
WORKFLOW_BUSY_STATUS=75

# Sets REPLY to the backend artifactId that a wrapper backend argument or a -Dbackend.artifactId value
# selects (workflow_backend()'s names), else 'unknown'.
workflow__artifact_of() {
  case "${1-}" in
    cpu|native|nd4j-native) REPLY=nd4j-native ;;
    cuda|cuda-cudnn|nd4j-cuda-12.9) REPLY=nd4j-cuda-12.9 ;;
    zluda-miopen|nd4j-zluda-12.9) REPLY=nd4j-zluda-12.9 ;;
    vulkan|nd4j-vulkan) REPLY=nd4j-vulkan ;;
    tpu|nd4j-tpu) REPLY=nd4j-tpu ;;
    levelzero|nd4j-levelzero) REPLY=nd4j-levelzero ;;
    nd4j-*) REPLY=$1 ;;
    *) REPLY=unknown ;;
  esac
}

# Usage: workflow__chip_installs CHIP [OPTION_OR_PL_LIST]
# Sets REPLY to the backend artifactIds whose test classpath a native build of CHIP replaces in ~/.m2:
# 'any' when it installs nd4j-api (on every backend's classpath), '' for cpu-selective (never installed).
# cpu, levelzero and tpu all install nd4j-cpu-backend-common, which nd4j-native, nd4j-levelzero and
# nd4j-tpu depend on. cuda, cuda-cudnn and zluda-miopen all install the cuda preset and
# nd4j-cuda-12.9-backend-common, which nd4j-cuda-12.9 and nd4j-zluda-12.9 depend on.
workflow__chip_installs() {
  if [[ ${2-} == --with-api || ${2-} == *:nd4j-api* ]]; then REPLY=any; return 0; fi
  case "${1-}" in
    cpu|levelzero|tpu) REPLY='nd4j-native nd4j-levelzero nd4j-tpu' ;;
    cuda|cuda-cudnn|zluda-miopen) REPLY='nd4j-cuda-12.9 nd4j-zluda-12.9' ;;
    vulkan) REPLY=nd4j-vulkan ;;
    cpu-selective) REPLY= ;;
    *) REPLY=any ;;
  esac
}

# Sets WORKFLOW_LIVE to one line per live activity on this host: KIND<TAB>ARTIFACTS<TAB>PID<TAB>COMMAND.
#   test   a test wrapper (run_test_batch, the kernelspec gates, coverage run, lane sweep), or a Maven
#          run in platform-tests other than test-compile (surefire:test, the test lifecycle)
#   ptc    pt_test_compile.sh, or a Maven test-compile in platform-tests
#   build  native_build.sh, or a Maven build with the native profile; ARTIFACTS is its install set
# A Maven run in platform-tests without -Dbackend.artifactId reports 'unknown'. Forked Surefire JVMs
# are not listed: the Maven run that owns them is. Nothing forks during the scan, so it never lists a
# transient copy of the calling wrapper.
workflow_live_activities() {
  local pt=$WORKFLOW_REPO/platform-tests dir pid i n kind arts maven value pl chip in_pt
  local -a argv profile
  WORKFLOW_LIVE=()
  for dir in /proc/[0-9]*; do
    pid=${dir#/proc/}
    [[ $pid != "$$" && $pid != "$BASHPID" ]] || continue
    mapfile -d '' -t argv 2>/dev/null < "$dir/cmdline" || continue
    n=${#argv[@]}
    (( n > 0 )) || continue
    kind= arts= maven=false
    for (( i = 0; i < n; i++ )); do
      case ${argv[i]##*/} in
        run_test_batch.sh|kernelspec_gate.sh|kernelspec_registration_gate.sh|collect_coverage_run.sh|run_kernelspec_lane_sweep.sh)
          workflow__artifact_of "${argv[i+1]-}"; kind=test arts=$REPLY; break ;;
        pt_test_compile.sh)
          workflow__artifact_of "${argv[i+1]-cuda}"; kind=ptc arts=$REPLY; break ;;
        native_build.sh)
          workflow__chip_installs "${argv[i+1]-}" "${argv[i+3]-}"; kind=build arts=$REPLY; break ;;
      esac
      [[ ${argv[i]} != org.codehaus.plexus.classworlds.launcher.Launcher ]] || maven=true
    done
    if [[ -z $kind && $maven == true ]]; then
      pl= chip= in_pt=false
      [[ ! $dir/cwd -ef $pt ]] || in_pt=true
      for (( i = 0; i < n; i++ )); do
        value=${argv[i]}
        case $value in
          -pl) pl=${argv[i+1]-} ;;
          -P*native*)
            IFS=, read -r -a profile <<< "${value#-P}"
            for value in "${profile[@]}"; do
              case $value in cpu|cuda|vulkan|levelzero|tpu) [[ -n $chip ]] || chip=$value ;; esac
            done ;;
          -Dbackend.artifactId=*) workflow__artifact_of "${value#*=}"; arts=$REPLY ;;
          */platform-tests/pom.xml|platform-tests/pom.xml) in_pt=true ;;
        esac
      done
      [[ $pl != *platform-tests* ]] || in_pt=true
      if [[ -n $chip ]]; then
        workflow__chip_installs "$chip" "$pl"; kind=build arts=$REPLY
      elif [[ $in_pt == true ]]; then
        kind=test
        for value in "${argv[@]}"; do [[ $value != test-compile ]] || kind=ptc; done
        [[ -n $arts ]] || arts=unknown
      fi
    fi
    [[ -n $kind ]] || continue
    value="${argv[*]}"
    WORKFLOW_LIVE+=("$kind"$'\t'"$arts"$'\t'"$pid"$'\t'"${value:0:220}")
  done
}

# Usage: workflow_refuse_if_live WHO KINDS ARTIFACTS
# Exits WORKFLOW_BUSY_STATUS when a live activity of one of KINDS (space-separated: test ptc build)
# touches ARTIFACTS (space-separated artifactIds, or 'any'). 'any' or 'unknown' on either side always
# conflicts: an activity whose backend cannot be read is assumed to touch everything.
workflow_refuse_if_live() {
  local who=$1 kinds=" $2 " want=" $3 " line kind arts a
  local -a conflicts=()
  workflow_live_activities
  for line in "${WORKFLOW_LIVE[@]}"; do
    kind=${line%%$'\t'*}
    arts=${line#*$'\t'}
    arts=${arts%%$'\t'*}
    [[ $kinds == *" $kind "* ]] || continue
    if [[ $want == *" any "* || " $arts " == *" any "* || " $arts " == *" unknown "* ]]; then
      conflicts+=("$line")
      continue
    fi
    for a in $arts; do
      if [[ $want == *" $a "* ]]; then conflicts+=("$line"); break; fi
    done
  done
  if (( ${#conflicts[@]} == 0 )); then return 0; fi
  printf 'workflow: %s refused before starting (exit %s, nothing ran). It conflicts with these live\n' \
    "$who" "$WORKFLOW_BUSY_STATUS" >&2
  printf 'processes (KIND, ARTIFACTS, PID, COMMAND); relaunch once they exit:\n' >&2
  printf '  %s\n' "${conflicts[@]}" >&2
  exit "$WORKFLOW_BUSY_STATUS"
}
