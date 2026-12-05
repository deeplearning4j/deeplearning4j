#!/usr/bin/env bash
# javac-only compile check (no Maven, no tests) of in-tree Java sources, with lombok.
# Classpath: every org.eclipse.deeplearning4j 1.0.0-SNAPSHOT jar in ~/.m2 (read-only; the explicit sources shadow
# them) plus junit / javacpp / slf4j / gson / commons-collections4 / lombok. Classes go to a fresh temp directory that
# is deleted afterwards, so nothing in the tree or ~/.m2 changes.
#
# Usage: javac_check.sh <repo-relative .java>...
# Exit status = javac's. Stale ~/.m2 jars can produce "cannot find symbol" for API added in this tree but not yet
# installed: add the defining source file to the argument list.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
m2="${HOME}/.m2/repository"
javac="${JAVAC:-${HOME}/.sdkman/candidates/java/17.0.17-amzn/bin/javac}"
lombok="${m2}/org/projectlombok/lombok/1.18.42/lombok-1.18.42.jar"
third_party=(
  com/google/code/gson/gson/2.8.0/gson-2.8.0.jar
  org/junit/jupiter/junit-jupiter-api/5.11.0-M1/junit-jupiter-api-5.11.0-M1.jar
  org/junit/jupiter/junit-jupiter-params/5.11.0-M1/junit-jupiter-params-5.11.0-M1.jar
  org/junit/platform/junit-platform-commons/1.11.0-M1/junit-platform-commons-1.11.0-M1.jar
  org/opentest4j/opentest4j/1.3.0/opentest4j-1.3.0.jar
  org/apiguardian/apiguardian-api/1.1.2/apiguardian-api-1.1.2.jar
  org/bytedeco/javacpp/1.5.13/javacpp-1.5.13.jar
  org/slf4j/slf4j-api/2.0.18/slf4j-api-2.0.18.jar
  org/apache/commons/commons-collections4/4.5.0/commons-collections4-4.5.0.jar
  commons-io/commons-io/2.22.0/commons-io-2.22.0.jar
  org/apache/commons/commons-lang3/3.20.0/commons-lang3-3.20.0.jar
)

[[ $# -ge 1 ]] || { echo "usage: javac_check.sh <repo-relative .java>..."; exit 2; }
sources=()
for rel in "$@"; do
  [[ "${rel}" != /* && "${rel}" != *..* && "${rel}" == *.java && -f "${root}/${rel}" ]] \
    || { echo "REFUSED: not a repo-relative existing .java file: ${rel}"; exit 2; }
  sources+=("${root}/${rel}")
done

cp_entries=()
group="${m2}/org/eclipse/deeplearning4j"
for dir in "${group}"/*/; do
  artifact="$(basename "${dir}")"
  case "${artifact}" in platform-tests*|nd4j-cuda*|*platform*) continue ;; esac
  jar="${dir}1.0.0-SNAPSHOT/${artifact}-1.0.0-SNAPSHOT.jar"
  [[ -f "${jar}" ]] && cp_entries+=("${jar}")
done
project_jars=${#cp_entries[@]}
for j in "${third_party[@]}"; do cp_entries+=("${m2}/${j}"); done
cp_entries+=("${lombok}")
for p in "${cp_entries[@]}"; do [[ -e "${p}" ]] || { echo "MISSING classpath entry: ${p}"; exit 3; }; done

out="$(mktemp -d)"
trap 'rm -rf "${out}"' EXIT
classpath="$(IFS=:; echo "${cp_entries[*]}")"
echo "PROJECT JARS: ${project_jars}  SOURCES: ${#sources[@]}"
set +e
# -sourcepath: referenced platform-tests classes resolve from source (platform-tests is never installed to ~/.m2);
# -implicit:none keeps them from being emitted. Library modules (nd4j-api etc.) resolve from their ~/.m2 jars: their
# source trees need their own third-party classpath. A library API newer than the installed jar shows as
# "cannot find symbol"; pass that module's defining source file explicitly.
sourcepath="${root}/platform-tests/src/test/java:${root}/platform-tests/src/main/java"
# JAVAC_LINT (default none) selects javac's -Xlint keys, e.g. JAVAC_LINT=deprecation to name a deprecated API.
"${javac}" -processorpath "${lombok}" -source 11 -target 11 -encoding UTF-8 -Xlint:"${JAVAC_LINT:-none}" -implicit:none \
  -cp "${classpath}" -sourcepath "${sourcepath}" -d "${out}" "${sources[@]}"
rc=$?
set -e
echo "RC=${rc}"
exit ${rc}
