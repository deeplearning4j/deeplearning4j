#!/usr/bin/env bash
# JavaCPP compiler driver that makes the JNI library compile cacheable.
#
# JavaCPP's Builder.compile() (javacpp 1.5.13, tools/Builder.java:205-306) passes every generated JNI
# source and the link of the shared library to ONE compiler call:
#   g++ -I... jnind4jcpu.cpp jnijavacpp.cpp <options> -shared -olibjnind4jcpu.so -L... -Wl,-rpath,... -l...
# ccache refuses that call (multiple source files, called for link), so the ~2 minute -O3 compile of the
# generated JNI source re-ran on every native build even when the bindings were unchanged.
#
# This driver runs the same call in two cacheable steps: each source is compiled with
# "$DL4J_COMPILER_CACHE $DL4J_JNI_COMPILER -c" (link-only arguments removed), then the objects are linked
# with every original argument except the sources. native_build.sh selects it through
# -Djavacpp.platform.compiler and exports both variables; there is no default for either.
set -euo pipefail
CXX=${DL4J_JNI_COMPILER:?DL4J_JNI_COMPILER must name the real compiler}
CACHE=${DL4J_COMPILER_CACHE:?DL4J_COMPILER_CACHE must name the compiler cache}

SOURCES=()
REST=()
OUT=
ARGV=("$@")
for ((i = 0; i < ${#ARGV[@]}; i++)); do
  a=${ARGV[i]}
  case $a in
    -o)
      ((i + 1 < ${#ARGV[@]})) || { echo "javacpp_cached_cxx: -o without a value" >&2; exit 2; }
      OUT=${ARGV[i + 1]}
      i=$((i + 1)) ;;
    -o?*) OUT=${a#-o} ;;
    *.cpp | *.cc | *.cxx | *.c)
      if [[ -f $a ]]; then SOURCES+=("$a"); else REST+=("$a"); fi ;;
    *) REST+=("$a") ;;
  esac
done

# Not a compile+link of sources (no source or no output): run the compiler exactly as asked.
if ((${#SOURCES[@]} == 0)) || [[ -z $OUT ]]; then
  exec "$CXX" "$@"
fi

# Compile step: drop the arguments that only affect linking; everything else (includes, defines,
# -O/-march/-std, -fPIC, -pthread, warnings) is kept so the object is identical to the one-call build.
COMPILE=()
for a in "${REST[@]}"; do
  case $a in
    -L* | -l* | -Wl,* | -shared | -s | -rdynamic) ;;
    *) COMPILE+=("$a") ;;
  esac
done

OBJDIR=$(mktemp -d -- "${TMPDIR:-/tmp}/javacpp-jni-objs.XXXXXX")
trap 'rm -rf -- "$OBJDIR"' EXIT
OBJECTS=()
for ((k = 0; k < ${#SOURCES[@]}; k++)); do
  src=${SOURCES[k]}
  obj="$OBJDIR/$k-$(basename -- "${src%.*}").o"
  "$CACHE" "$CXX" "${COMPILE[@]}" -c "$src" -o "$obj"
  OBJECTS+=("$obj")
done

# Link step: objects take the sources' place, ahead of the -L/-l arguments, as in the original call.
"$CXX" "${OBJECTS[@]}" "${REST[@]}" -o "$OUT"
