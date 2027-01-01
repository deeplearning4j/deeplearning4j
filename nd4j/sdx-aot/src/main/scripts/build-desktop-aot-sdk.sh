#!/usr/bin/env bash
# Build desktop GraalVM Native Image SDX AOT artifacts (sdx-llm CLI + libsdx_llm shared lib + SDK zip).
# Mirrors src/main/android/build-android-sdx-sdk.sh and src/main/ios/build-ios-xcframework.sh.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: build-desktop-aot-sdk.sh [options]

Options:
  --variant cpu|cuda|vulkan   ND4J backend variant (default: cpu)
  --cuda-version VER          CUDA major.minor for --variant cuda (default: 12.9)
  --graalvm-home DIR          GraalVM 21+ JDK home (auto-discovered from GRAALVM_HOME / SDKMAN)
  --maven FILE                Maven binary (default: $HOME/dev-apps/mvn/bin/mvn or mvn on PATH)
  --compiler FILE             C compiler for native-image link (auto-avoids Linuxbrew gcc)
  --dev                       Fast dev build (-Ob)
  --production                Optimized production build (-O2, default)
  --cli-only                  Build only sdx-llm CLI executable
  --shared-only               Build only libsdx_llm shared library
  --offline                   Pass -o to Maven
  -h, --help                  Show this help
USAGE
}

fail() {
  printf 'build-desktop-aot-sdk: ERROR: %s\n' "$*" >&2
  exit 1
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

VARIANT="cpu"
CUDA_VERSION="12.9"
GRAALVM_HOME="${GRAALVM_HOME:-}"
MAVEN_BIN="${MAVEN_BIN:-}"
COMPILER="${SDX_DESKTOP_COMPILER:-}"
OPT_ARG="-O2"
SKIP_CLI="false"
SKIP_SHARED="false"
OFFLINE="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant) VARIANT="${2:?}"; shift 2 ;;
    --cuda-version) CUDA_VERSION="${2:?}"; shift 2 ;;
    --graalvm-home) GRAALVM_HOME="${2:?}"; shift 2 ;;
    --maven) MAVEN_BIN="${2:?}"; shift 2 ;;
    --compiler) COMPILER="${2:?}"; shift 2 ;;
    --dev) OPT_ARG="-Ob"; shift ;;
    --production) OPT_ARG="-O2"; shift ;;
    --cli-only) SKIP_CLI="false"; SKIP_SHARED="true"; shift ;;
    --shared-only) SKIP_CLI="true"; SKIP_SHARED="false"; shift ;;
    --offline) OFFLINE="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) fail "Unknown option: $1" ;;
  esac
done

case "$VARIANT" in
  cpu|cuda|vulkan) ;;
  *) fail "Unsupported --variant '$VARIANT' (expected cpu, cuda, or vulkan)" ;;
esac

if [[ -z "$GRAALVM_HOME" ]]; then
  for candidate in \
    "${JAVA_HOME:-}" \
    "$HOME/.sdkman/candidates/java/21.0.10-graal" \
    "$HOME/.sdkman/candidates/java/21."*graal* \
    "$HOME/.sdkman/candidates/java/24."*graal*; do
    if [[ -n "$candidate" && -x "$candidate/bin/native-image" ]]; then
      GRAALVM_HOME="$candidate"
      break
    fi
  done
fi
[[ -n "$GRAALVM_HOME" && -x "$GRAALVM_HOME/bin/native-image" ]] || \
  fail "Could not locate GraalVM native-image; pass --graalvm-home DIR"

if [[ -z "$MAVEN_BIN" ]]; then
  if [[ -x "$HOME/dev-apps/mvn/bin/mvn" ]]; then
    MAVEN_BIN="$HOME/dev-apps/mvn/bin/mvn"
  else
    MAVEN_BIN="$(command -v mvn 2>/dev/null || true)"
  fi
fi
[[ -n "$MAVEN_BIN" && -x "$MAVEN_BIN" ]] || fail "Could not locate mvn; pass --maven FILE"

if [[ "$(uname -s)" == "Linux" && -z "$COMPILER" ]]; then
  for candidate in \
    /usr/bin/x86_64-redhat-linux-gcc \
    /usr/bin/x86_64-linux-gnu-gcc \
    /usr/bin/aarch64-linux-gnu-gcc \
    /usr/bin/gcc; do
    [[ -x "$candidate" ]] || continue
    resolved="$(realpath -e "$candidate" 2>/dev/null || printf '%s' "$candidate")"
    if [[ "$resolved" == *linuxbrew* ]]; then
      continue
    fi
    COMPILER="$candidate"
    break
  done
  [[ -n "$COMPILER" ]] || fail "No non-Linuxbrew distro gcc found; pass --compiler /path/to/gcc"
fi

PROFILES="native"
MVN_ARGS=(
  -f "$MODULE_DIR/pom.xml"
  -DskipTests
  "-Dsdx.aot.opt.arg=$OPT_ARG"
  "-Dsdx.aot.skip.cli=$SKIP_CLI"
  "-Dsdx.aot.skip.shared=$SKIP_SHARED"
)

if [[ "$VARIANT" == "cuda" ]]; then
  PROFILES="${PROFILES},cuda"
  MVN_ARGS+=("-Dsdx.aot.cuda.version=$CUDA_VERSION")
elif [[ "$VARIANT" == "vulkan" ]]; then
  PROFILES="${PROFILES},vulkan"
fi

if [[ -n "$COMPILER" ]]; then
  MVN_ARGS+=("-Djavacpp.platform.compiler=$COMPILER")
fi

if [[ "$OFFLINE" == "1" ]]; then
  MVN_ARGS+=(-o)
fi

printf 'build-desktop-aot-sdk: variant=%s opt=%s graalvm=%s compiler=%s skipCli=%s skipShared=%s\n' \
  "$VARIANT" "$OPT_ARG" "$GRAALVM_HOME" "${COMPILER:-<default>}" "$SKIP_CLI" "$SKIP_SHARED"

exec env \
  JAVA_HOME="$GRAALVM_HOME" \
  PATH="$GRAALVM_HOME/bin:/usr/bin:/bin" \
  "$MAVEN_BIN" -P"$PROFILES" "${MVN_ARGS[@]}" package
