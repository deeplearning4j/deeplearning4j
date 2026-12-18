#!/usr/bin/env bash
# Exact compiler builds of the Linux release workers.
#
# Every compiler-cache key includes a hash of the compiler binary, so installing
# "gcc" by name moves every key whenever the distribution publishes a new build of
# it. On 2026-12-11, Ubuntu replaced gcc-11 11.4.0-1ubuntu1~22.04.3 with ~22.04.4
# between two release rounds, and every Linux lane compiled cold. Each build is named
# here and checked after installation. When a distribution drops a pinned build from
# its index, the install fails instead of silently moving; bump the pin deliberately.
# On Ubuntu, keep it equal to what UBUNTU_APT_SNAPSHOT in ubuntu-apt-snapshot.sh
# resolves. ports.ubuntu.com (arm64) has no snapshot, so this pin alone freezes it.
#
#   linux-compiler-pins.sh specs    print the installer package specs on one line
#   linux-compiler-pins.sh verify   fail unless the installed builds are the pinned ones
set -Eeuo pipefail

fail() { printf '[dl4j-compiler-pins] ERROR: %s\n' "$*" >&2; exit 1; }

mode=${1:-}
os_release=${DL4J_OS_RELEASE:-/etc/os-release}
arch=${DL4J_COMPILER_PIN_ARCH:-$(uname -m)}
[ -r "${os_release}" ] || fail "${os_release} is missing"
distribution=$(. "${os_release}" && printf '%s:%s' "${ID:-}" "${VERSION_ID:-}")

case "${distribution}" in
  ubuntu:22.04)
    installer=apt
    case "${arch}" in
      aarch64|arm64)
        # ports.ubuntu.com has no snapshot.ubuntu.com service, so Jammy arm64 tracks
        # its current published security/updates gcc-11 build independently of x86_64's
        # UBUNTU_APT_SNAPSHOT.
        build=11.4.0-1ubuntu1~22.04.5
        ;;
      *)
        build=11.4.0-1ubuntu1~22.04.4
        ;;
    esac
    packages=(gcc-11 g++-11 cpp-11 gfortran-11)
    ;;
  ubuntu:24.04)
    installer=apt
    build=13.3.0-6ubuntu2~24.04.2
    packages=(gcc-13 g++-13 cpp-13 gfortran-13)
    ;;
  almalinux:8.*)
    installer=dnf
    build=8.5.0-31.el8_10.alma.1
    packages=(gcc gcc-c++ cpp gcc-gfortran)
    ;;
  *)
    fail "no pinned compiler build for ${distribution}"
    ;;
esac

case "${mode}" in
  specs)
    specs=()
    for package in "${packages[@]}"; do
      if [ "${installer}" = apt ]; then
        specs+=("${package}=${build}")
      else
        specs+=("${package}-${build}")
      fi
    done
    printf '%s\n' "${specs[*]}"
    ;;
  verify)
    wrong=""
    for package in "${packages[@]}"; do
      if [ "${installer}" = apt ]; then
        installed=$(dpkg-query -W -f='${Version}' "${package}" 2>/dev/null || true)
      elif rpm -q --quiet "${package}"; then
        installed=$(rpm -q --qf '%{VERSION}-%{RELEASE}' "${package}")
      else
        installed=""
      fi
      [ "${installed}" = "${build}" ] || wrong+=" ${package}=${installed:-missing}"
    done
    [ -z "${wrong}" ] || fail "compiler builds differ from the pin ${build}:${wrong}"
    printf '[dl4j-compiler-pins] %s %s = %s\n' "${distribution}" "${packages[*]}" "${build}"
    ;;
  *)
    fail "usage: linux-compiler-pins.sh specs|verify"
    ;;
esac
