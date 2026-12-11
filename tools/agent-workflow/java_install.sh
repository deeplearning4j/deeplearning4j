#!/usr/bin/env bash
# Java-only install (no native compile).
# Usage: bash tools/agent-workflow/java_install.sh <tag> [:module ...]
# Default modules: :nd4j-common :nd4j-api.
{
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/workflow_common.sh"
[[ $# -ge 1 ]] || workflow_die 'usage: java_install.sh <tag> [:module ...]'
TAG=$1
shift
workflow_validate_tag "$TAG"
MODULES=("$@")
if (( ${#MODULES[@]} == 0 )); then MODULES=(:nd4j-common :nd4j-api); fi
for module in "${MODULES[@]}"; do
  [[ $module =~ ^:[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || workflow_die "module must be :artifactId, got: $module"
  case "$module" in
    :libnd4j|*-preset|*-backend-common|:nd4j-native|:nd4j-cuda-*|:nd4j-vulkan)
      workflow_die "native module $module must be built with native_build.sh" ;;
  esac
done
PL=$(IFS=,; printf '%s' "${MODULES[*]}")
# A module that a Maven profile adds to the reactor is selectable with -pl only under that profile.
# -P deactivates activeByDefault profiles only in the POM that declares the activated profile, and the POMs listed here
# have none.
PROFILES=()
for module in "${MODULES[@]}"; do
  case "$module" in
    # nd4j/pom.xml lists nd4j-common-tests (the test-result store, extensions) only under profile platform-tests.
    :nd4j-common-tests) PROFILES+=(platform-tests) ;;
    # nd4j-backend-impls/pom.xml lists nd4j-sdx-model / nd4j-sdx-litertlm only under profile sdx.
    :nd4j-sdx-model|:nd4j-sdx-litertlm) PROFILES+=(sdx) ;;
  esac
done
MVN_ARGS=(install -DskipTests)
if (( ${#PROFILES[@]} )); then MVN_ARGS+=("-P$(IFS=,; printf '%s' "${PROFILES[*]}")"); fi
MVN_ARGS+=(-pl "$PL")
workflow_maven
workflow_logs java-install "$TAG"
cd -- "$WORKFLOW_REPO"
workflow_run_logged "$WORKFLOW_LOG_DIR/install.log" "$MVN" "${MVN_ARGS[@]}"
exit "$?"
}
