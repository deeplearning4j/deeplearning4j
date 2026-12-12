#!/usr/bin/env bash
# Install the MSYS2 MINGW64 packages of a Windows release worker, with the compiler
# at exact builds.
#
# MSYS2 is a rolling distribution: "pacman -S mingw-w64-x86_64-gcc" installs whatever
# build was published last, and a new gcc build changes every compiler-cache key. The
# sync database lists only the newest build, so the pinned packages are installed from
# their files on repo.msys2.org, which keeps superseded builds. They go in first; the
# remaining packages then find them present and leave them alone, and the installed
# builds are verified at the end. Move a pin deliberately, all packages of one build
# together. Run inside the MSYS2 shell after msys2/setup-msys2.
set -Eeuo pipefail

MSYS2_MINGW64_REPO=https://repo.msys2.org/mingw/mingw64
GCC_BUILD=16.2.0-7
BINUTILS_BUILD=2.47-5
MINGW_W64_BUILD=14.0.0.r777.g38da246f8-2

pinned=(
  "gcc ${GCC_BUILD}" "gcc-fortran ${GCC_BUILD}" "cc-libs ${GCC_BUILD}" "libgcc ${GCC_BUILD}"
  "libstdc++ ${GCC_BUILD}" "libgomp ${GCC_BUILD}" "libgfortran ${GCC_BUILD}"
  "libquadmath ${GCC_BUILD}" "binutils ${BINUTILS_BUILD}" "headers ${MINGW_W64_BUILD}"
  "crt ${MINGW_W64_BUILD}" "winpthreads ${MINGW_W64_BUILD}" "libwinpthread ${MINGW_W64_BUILD}"
)
# Everything else the worker needs, at the current build. gdb completes what the
# mingw-w64-x86_64-toolchain group used to provide.
unpinned=(
  base-devel git tar pkg-config unzip p7zip zip autoconf autoconf-archive automake patch
  mingw-w64-x86_64-gdb mingw-w64-x86_64-gnupg mingw-w64-x86_64-make mingw-w64-x86_64-cmake
  mingw-w64-x86_64-nasm mingw-w64-x86_64-libtool mingw-w64-x86_64-ragel
  mingw-w64-x86_64-vulkan-headers mingw-w64-x86_64-vulkan-loader
)

log() { printf '[dl4j-msys2-toolchain] %s\n' "$*"; }
fail() { printf '[dl4j-msys2-toolchain] ERROR: %s\n' "$*" >&2; exit 1; }

urls=()
for entry in "${pinned[@]}"; do
  read -r name build <<<"${entry}"
  urls+=("${MSYS2_MINGW64_REPO}/mingw-w64-x86_64-${name}-${build}-any.pkg.tar.zst")
done
pacman -U --noconfirm --needed "${urls[@]}"
pacman -S --noconfirm --needed "${unpinned[@]}"

wrong=""
for entry in "${pinned[@]}"; do
  read -r name build <<<"${entry}"
  installed=$(pacman -Q "mingw-w64-x86_64-${name}" 2>/dev/null || true)
  [ "${installed}" = "mingw-w64-x86_64-${name} ${build}" ] || wrong+=" ${name}=${installed:-missing}"
done
[ -z "${wrong}" ] || fail "MinGW64 compiler builds differ from the pins:${wrong}"
log "gcc=${GCC_BUILD} binutils=${BINUTILS_BUILD} mingw-w64=${MINGW_W64_BUILD} ($(command -v gcc))"
