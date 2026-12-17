#!/usr/bin/env bash
set -Eeuo pipefail

shard=${1:?shard is required}
ndk_version=${2:-}
variant=${3:-}
toolchain_root=${DL4J_TOOLCHAIN_ROOT:-/opt}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

as_root() {
  if [ "$(id -u)" -eq 0 ]; then
    "$@"
  else
    sudo "$@"
  fi
}

APT_CACHE_BUCKET="dl4j-cache"
APT_CACHE_ENDPOINT="https://318204901782458555a243ad96f80e3f.r2.cloudflarestorage.com"
APT_CACHE_PREFIX="deeplearning4j/releases/toolchain-cache/v1"
APT_CACHE_HIT=0
APT_CACHE_DIRTY=0
APT_CACHE_IDENTITY=""

apt_cache_ready() {
  [ -n "${R2_ACCESS_KEY_ID:-}" ] &&
    [ -n "${R2_SECRET_ACCESS_KEY:-}" ] &&
    [ -n "${SETUP_PYTHON:-}" ] && [ -x "${SETUP_PYTHON}" ] &&
    [ -n "${DL4J_DEPENDENCY_CACHE_HELPER:-}" ] && [ -r "${DL4J_DEPENDENCY_CACHE_HELPER}" ] &&
    [ -n "${DL4J_CLOUD_IO:-}" ] && [ -r "${DL4J_CLOUD_IO}" ]
}

apt_cache_ensure_boto3() {
  "${SETUP_PYTHON}" -c 'import boto3' >/dev/null 2>&1 && return 0
  "${SETUP_PYTHON}" -m pip install --disable-pip-version-check --quiet 'boto3==1.40.76'
}

apt_cache_compute_identity() {
  local os_id="" os_ver="" apt_variant="base"
  if [ -r /etc/os-release ]; then
    os_id=$(. /etc/os-release && printf '%s' "${ID:-}")
    os_ver=$(. /etc/os-release && printf '%s' "${VERSION_ID:-}")
  fi
  [ "${variant}" = cudnn ] && apt_variant="cudnn"
  {
    printf 'v1\n%s\n%s\n%s\n%s\n%s\n' \
      "${os_id}" "${os_ver}" "$(uname -m)" "${shard}" "${apt_variant}"
    sha256sum \
      "${script_dir}/ubuntu-apt-snapshot.sh" \
      "${script_dir}/linux-compiler-pins.sh" \
      "${script_dir}/bootstrap-worker.sh"
  } | sha256sum | awk '{print $1}'
}

apt_cache_restore() {
  apt_cache_ready || return 0
  apt_cache_ensure_boto3 || {
    printf '[dl4j-apt-cache] WARN: boto3 unavailable; skipping R2 apt-archives restore\n' >&2
    return 0
  }
  APT_CACHE_IDENTITY=$(apt_cache_compute_identity)
  local stage="${RUNNER_TEMP:-/tmp}/dl4j-apt-cache-${APT_CACHE_IDENTITY}"
  local rc=0
  env \
    PYTHON="${SETUP_PYTHON}" \
    DL4J_CACHE_BACKEND=r2 \
    DL4J_S3_ENDPOINT="${APT_CACHE_ENDPOINT}" \
    DL4J_S3_REGION=auto \
    "${SETUP_PYTHON}" "${DL4J_DEPENDENCY_CACHE_HELPER}" restore \
      --cloud-io "${DL4J_CLOUD_IO}" \
      --bucket "${APT_CACHE_BUCKET}" \
      --prefix "${APT_CACHE_PREFIX}" \
      --name apt-archives \
      --identity "${APT_CACHE_IDENTITY}" \
      --destination "${stage}" || rc=$?
  if [ "${rc}" -eq 0 ] && [ -d "${stage}/archives" ] && [ -d "${stage}/lists" ]; then
    as_root mkdir -p /var/cache/apt/archives/partial /var/lib/apt/lists/partial
    as_root cp -a "${stage}/archives/." /var/cache/apt/archives/
    as_root cp -a "${stage}/lists/." /var/lib/apt/lists/
    APT_CACHE_HIT=1
    printf '[dl4j-apt-cache] restored identity=%s (skipping snapshot.ubuntu.com download)\n' "${APT_CACHE_IDENTITY}"
  elif [ "${rc}" -eq 3 ]; then
    printf '[dl4j-apt-cache] miss identity=%s (will populate R2 after apt-get install)\n' "${APT_CACHE_IDENTITY}"
  else
    printf '[dl4j-apt-cache] WARN: restore exited %d for identity=%s; continuing with live snapshot\n' "${rc}" "${APT_CACHE_IDENTITY}" >&2
  fi
  rm -rf "${stage}"
}

apt_cache_publish() {
  command -v apt-get >/dev/null 2>&1 || return 0
  apt_cache_ready || return 0
  [ "${APT_CACHE_HIT}" = "1" ] && [ "${APT_CACHE_DIRTY}" != "1" ] && return 0
  [ -n "${APT_CACHE_IDENTITY}" ] || APT_CACHE_IDENTITY=$(apt_cache_compute_identity)
  apt_cache_ensure_boto3 || return 0
  local stage
  stage=$(mktemp -d "${RUNNER_TEMP:-/tmp}/dl4j-apt-publish-XXXXXX")
  mkdir -p "${stage}/archives" "${stage}/lists"
  find /var/cache/apt/archives -maxdepth 1 -type f -name '*.deb' -exec cp -a {} "${stage}/archives/" \;
  find /var/lib/apt/lists -maxdepth 1 -type f ! -name 'lock' -exec cp -a {} "${stage}/lists/" \;
  local deb_count
  deb_count=$(find "${stage}/archives" -maxdepth 1 -type f -name '*.deb' | wc -l | tr -d ' ')
  if [ "${deb_count}" -eq 0 ]; then
    printf '[dl4j-apt-cache] WARN: no .deb files in /var/cache/apt/archives; skipping publish\n' >&2
    rm -rf "${stage}"
    return 0
  fi
  if env \
    PYTHON="${SETUP_PYTHON}" \
    DL4J_CACHE_BACKEND=r2 \
    DL4J_S3_ENDPOINT="${APT_CACHE_ENDPOINT}" \
    DL4J_S3_REGION=auto \
    "${SETUP_PYTHON}" "${DL4J_DEPENDENCY_CACHE_HELPER}" publish \
      --cloud-io "${DL4J_CLOUD_IO}" \
      --bucket "${APT_CACHE_BUCKET}" \
      --prefix "${APT_CACHE_PREFIX}" \
      --name apt-archives \
      --identity "${APT_CACHE_IDENTITY}" \
      --source "${stage}"; then
    printf '[dl4j-apt-cache] published identity=%s debs=%s\n' "${APT_CACHE_IDENTITY}" "${deb_count}"
  else
    printf '[dl4j-apt-cache] WARN: publish failed for identity=%s (continuing)\n' "${APT_CACHE_IDENTITY}" >&2
  fi
  rm -rf "${stage}"
}

apt_get_retry() {
  local attempt=1 max_attempts=5 delay=10
  while true; do
    if as_root env DEBIAN_FRONTEND=noninteractive "$@"; then
      return 0
    fi
    if [ "${attempt}" -ge "${max_attempts}" ]; then
      printf '[bootstrap-worker] ERROR: %s failed after %d attempts\n' "$*" "${max_attempts}" >&2
      return 1
    fi
    printf '[bootstrap-worker] WARN: %s failed (attempt %d/%d); retrying in %ds\n' \
      "$*" "${attempt}" "${max_attempts}" "${delay}" >&2
    sleep "${delay}"
    attempt=$((attempt + 1))
    delay=$((delay + 10))
  done
}

apt_install_cached() {
  if [ "${APT_CACHE_HIT}" = "1" ]; then
    if as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --no-download "$@"; then
      return 0
    fi
    printf '[dl4j-apt-cache] WARN: --no-download install incomplete; refreshing from snapshot\n' >&2
    APT_CACHE_DIRTY=1
    apt_get_retry apt-get update
  fi
  apt_get_retry apt-get install -y --no-install-recommends "$@"
}

install_linux_packages() {
  # The exact compiler build (a gcc update changes every compiler-cache key).
  local compiler_specs compiler_pins
  compiler_specs=$(bash "${script_dir}/linux-compiler-pins.sh" specs)
  read -r -a compiler_pins <<<"${compiler_specs}"
  if command -v apt-get >/dev/null 2>&1; then
    # Install the toolchain from a fixed archive state, not whatever Ubuntu published
    # today.
    as_root bash "${script_dir}/ubuntu-apt-snapshot.sh"
    apt_cache_restore
    if [ "${APT_CACHE_HIT}" != "1" ]; then
      apt_get_retry apt-get update
    fi
    apt_install_cached \
      "${compiler_pins[@]}" \
      autoconf automake build-essential ca-certificates ccache cmake curl gfortran git \
      gnupg jq libdwarf-dev libdw-dev libelf-dev libgomp1 libomp-dev libopenblas-dev \
      libssl-dev libtool libusb-1.0-0-dev libvulkan-dev libvulkan1 maven mesa-vulkan-drivers \
      nasm ninja-build openjdk-11-jdk pinentry-curses pkg-config python3 python3-pip \
      swig tar unzip vulkan-tools wget xz-utils zip zlib1g-dev
    # Native builds provision their pinned, patched LLVM/MLIR producer. Distro
    # packages cannot satisfy that compiler-package contract.
  elif command -v dnf >/dev/null 2>&1; then
    as_root dnf install -y dnf-plugins-core epel-release
    as_root dnf config-manager --set-enabled powertools ||
      as_root dnf config-manager --set-enabled crb
    # The pinned compiler first: the group and the installs below find it present
    # and leave it alone (verified at the end of the bootstrap).
    as_root dnf install -y "${compiler_pins[@]}"
    as_root dnf groupinstall -y "Development Tools"
    as_root dnf install -y \
      autoconf automake ca-certificates ccache cmake curl findutils gcc-gfortran git \
      java-11-openjdk-devel jq libtool libusb-devel libusbx-devel make maven nasm \
      ninja-build openblas-devel openssl-devel patch pkgconfig python3 python3.11 python3.11-pip swig tar unzip wget which xz \
      zip zlib-devel
  else
    printf 'Unsupported Linux package manager\n' >&2
    exit 2
  fi
}

# The macOS compiler is the Apple clang of the selected Xcode. Name the Xcode instead
# of taking the runner image's default, which GitHub moves between image releases; a
# runner image without it fails here.
DL4J_XCODE_APP=/Applications/Xcode_16.4.app

select_pinned_xcode() {
  [ -d "${DL4J_XCODE_APP}" ] || {
    printf 'Pinned %s is not on this runner image; installed: %s\n' "${DL4J_XCODE_APP}" \
      "$(ls -d /Applications/Xcode*.app 2>/dev/null | tr '\n' ' ')" >&2
    exit 1
  }
  as_root xcode-select --switch "${DL4J_XCODE_APP}/Contents/Developer"
  printf 'DEVELOPER_DIR=%s\n' "${DL4J_XCODE_APP}/Contents/Developer" >>"${GITHUB_ENV}"
  printf '[dl4j-bootstrap] xcode=%s %s\n' "${DL4J_XCODE_APP}" "$(clang --version | head -n 1)"
}

install_macos_packages() {
  brew install \
    autoconf automake autoconf-archive cmake gcc gnu-sed libomp libtool libusb \
    maven nasm ninja openblas pkg-config rust swig wget xz
  printf '%s\n' "$(brew --prefix)/opt/gnu-sed/libexec/gnubin" >>"${GITHUB_PATH}"
}

# curl gained --retry-all-errors in 7.71; containers such as almalinux:8 ship
# curl 7.61 and reject the option outright, so probe for support once and reuse
# the result for every download in this script.
if curl --retry-all-errors --help >/dev/null 2>&1; then
  CURL_RETRY_ALL=(--retry-all-errors)
else
  CURL_RETRY_ALL=()
fi

ensure_modern_maven() {
  maven_version=3.9.9
  target="${toolchain_root}/apache-maven-${maven_version}"
  if [ ! -x "${target}/bin/mvn" ]; then
    work=$(mktemp -d)
    trap 'rm -rf "${work}"' RETURN
    maven_archive="apache-maven-${maven_version}-bin.tar.gz"
    maven_sha512=a555254d6b53d267965a3404ecb14e53c3827c09c3b94b5678835887ab404556bfaf78dcfe03ba76fa2508649dca8531c74bca4d5846513522404d48e8c4ac8b
    maven_downloaded=0
    for maven_url in \
      "https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/${maven_version}/${maven_archive}" \
      "https://dlcdn.apache.org/maven/maven-3/${maven_version}/binaries/${maven_archive}" \
      "https://archive.apache.org/dist/maven/maven-3/${maven_version}/binaries/${maven_archive}"; do
      if curl --fail --location --retry 5 "${CURL_RETRY_ALL[@]}" \
          --connect-timeout 20 --max-time 300 \
          "${maven_url}" -o "${work}/maven.tar.gz"; then
        maven_downloaded=1
        break
      fi
    done
    [ "${maven_downloaded}" -eq 1 ] || {
      printf 'Failed to download Maven %s from all configured mirrors\n' "${maven_version}" >&2
      return 1
    }
    if command -v sha512sum >/dev/null 2>&1; then
      printf '%s  %s\n' "${maven_sha512}" "${work}/maven.tar.gz" | sha512sum --check --status
    else
      printf '%s  %s\n' "${maven_sha512}" "${work}/maven.tar.gz" | shasum -a 512 --check --status
    fi
    as_root tar -xzf "${work}/maven.tar.gz" -C "${toolchain_root}"
    trap - RETURN
    rm -rf "${work}"
  fi
  "${target}/bin/mvn" --version
  printf '%s\n' "${target}/bin" >>"${GITHUB_PATH}"
}

ensure_protobuf() {
  if [ "$(uname -s)" != Linux ] || [ -x "${toolchain_root}/protobuf/bin/protoc" ]; then
    return
  fi
  work=$(mktemp -d)
  trap 'rm -rf "${work}"' RETURN
  curl --fail --location --retry 5 "${CURL_RETRY_ALL[@]}" \
    --connect-timeout 20 --max-time 300 \
    https://github.com/google/protobuf/releases/download/v3.8.0/protobuf-cpp-3.8.0.tar.gz \
    -o "${work}/protobuf.tar.gz"
  tar -xzf "${work}/protobuf.tar.gz" -C "${work}"
  (
    cd "${work}/protobuf-3.8.0"
    ./configure --prefix="${toolchain_root}/protobuf"
    make -j2
    as_root make install
  )
  trap - RETURN
  rm -rf "${work}"
}

ensure_protoc_21() {
  if [ -x "${toolchain_root}/protoc-21.7/bin/protoc" ]; then
    return
  fi
  case "$(uname -s):$(uname -m)" in
    Linux:aarch64|Linux:arm64) protoc_target=linux-aarch_64 ;;
    Linux:*) protoc_target=linux-x86_64 ;;
    Darwin:arm64) protoc_target=osx-aarch_64 ;;
    Darwin:*) protoc_target=osx-x86_64 ;;
    *) return ;;
  esac
  work=$(mktemp -d)
  trap 'rm -rf "${work}"' RETURN
  curl --fail --location --retry 5 "${CURL_RETRY_ALL[@]}" \
    --connect-timeout 20 --max-time 300 \
    "https://github.com/protocolbuffers/protobuf/releases/download/v21.7/protoc-21.7-${protoc_target}.zip" \
    -o "${work}/protoc.zip"
  as_root mkdir -p "${toolchain_root}/protoc-21.7"
  as_root unzip -qo "${work}/protoc.zip" bin/protoc -d "${toolchain_root}/protoc-21.7"
  as_root chmod +x "${toolchain_root}/protoc-21.7/bin/protoc"
  "${toolchain_root}/protoc-21.7/bin/protoc" --version
  trap - RETURN
  rm -rf "${work}"
}

ensure_android_ndk() {
  [ -n "${ndk_version}" ] || return 0
  target="${toolchain_root}/android/android-ndk-${ndk_version}"
  if [ ! -d "${target}" ]; then
    work=$(mktemp -d)
    trap 'rm -rf "${work}"' RETURN
    curl --fail --location --retry 5 "${CURL_RETRY_ALL[@]}" \
      --connect-timeout 20 --max-time 1800 \
      "https://dl.google.com/android/repository/android-ndk-${ndk_version}-linux.zip" \
      -o "${work}/android-ndk.zip"
    as_root mkdir -p "${toolchain_root}/android"
    as_root unzip -q "${work}/android-ndk.zip" -d "${toolchain_root}/android"
    trap - RETURN
    rm -rf "${work}"
  fi
  printf 'ANDROID_NDK=%s\n' "${target}" >>"${GITHUB_ENV}"
  printf 'ANDROID_NDK_HOME=%s\n' "${target}" >>"${GITHUB_ENV}"
}

ensure_rust_toolchain() {
  command -v cargo >/dev/null 2>&1 && return 0

  work=$(mktemp -d)
  trap 'rm -rf "${work}"' RETURN
  # curl <7.71 does not retry TLS handshake resets with --retry alone.
  # Retry exit 35 explicitly on those hosts; never execute a partial installer.
  local attempt=1 download_status
  while true; do
    if curl --proto '=https' --tlsv1.2 --fail --silent --show-error --location \
        --retry 5 "${CURL_RETRY_ALL[@]}" --connect-timeout 20 --max-time 300 \
        https://sh.rustup.rs -o "${work}/rustup-init.sh"; then
      break
    else
      download_status=$?
    fi
    if [ "${download_status}" -ne 35 ] || [ "${#CURL_RETRY_ALL[@]}" -ne 0 ] || [ "${attempt}" -ge 6 ]; then
      return "${download_status}"
    fi
    printf 'Rust installer TLS handshake failed; retry %s/5\n' "${attempt}" >&2
    sleep "$((attempt * 2))"
    attempt=$((attempt + 1))
  done
  sh "${work}/rustup-init.sh" -y --default-toolchain stable
  export PATH="${HOME}/.cargo/bin:${PATH}"
  printf '%s\n' "${HOME}/.cargo/bin" >>"${GITHUB_PATH}"
  trap - RETURN
  rm -rf "${work}"
}

ensure_cuda_sbsa_cross() {
  [ "${shard}" = linux-arm64-cuda-13-1 ] || return 0
  case "$(uname -m)" in
    x86_64|amd64) ;;
    *) return 0 ;;
  esac

  apt_install_cached \
    gcc-aarch64-linux-gnu g++-aarch64-linux-gnu

  work=$(mktemp -d)
  trap 'rm -rf "${work}"' RETURN
  curl --fail --location --retry 5 "${CURL_RETRY_ALL[@]}" \
    --connect-timeout 20 --max-time 300 \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/cross-linux-sbsa/cuda-keyring_1.1-1_all.deb \
    -o "${work}/cuda-keyring.deb"
  as_root dpkg -i "${work}/cuda-keyring.deb"
  if [ "${APT_CACHE_HIT}" != "1" ]; then
    apt_get_retry apt-get update
  fi
  # Triton/LLVM objects reference zlib symbols; the amd64-only zlib1g-dev
  # installed for the host toolchain does not satisfy the aarch64 cross
  # linker, which needs an arm64 libz in /usr/lib/aarch64-linux-gnu. A dpkg
  # multiarch install would take the arm64 packages from ports.ubuntu.com,
  # which has no snapshot service, and Multi-Arch: same requires them to equal
  # their snapshot-frozen amd64 twins, so the next Ubuntu update would break
  # this lane. Instead unpack the arm64 build of the zlib the snapshot installs
  # for amd64, from Launchpad (which keeps every published file), verified by
  # SHA-256. The headers are architecture-independent and come with the amd64
  # zlib1g-dev; only the libraries are architecture-specific. Move this build
  # with UBUNTU_APT_SNAPSHOT.
  local zlib_build=1.3.dfsg-3.1ubuntu2.3 zlib_package zlib_deb zlib_sha256
  for zlib_package in \
    "zlib1g 84536bcf440cf0f988899b24b6c7df32cb9ff9f0dfa97d5e7efcc2dc088d15dc" \
    "zlib1g-dev 5ad30e35e9bb0a66a1af4d1bac3d9f2035658040affec533e058001259e2796f"; do
    read -r zlib_package zlib_sha256 <<<"${zlib_package}"
    zlib_deb="${zlib_package}_${zlib_build}_arm64.deb"
    curl --fail --location --retry 5 "${CURL_RETRY_ALL[@]}" \
      --connect-timeout 20 --max-time 300 \
      "https://launchpad.net/ubuntu/+archive/primary/+files/${zlib_deb}" \
      -o "${work}/${zlib_deb}"
    printf '%s  %s\n' "${zlib_sha256}" "${work}/${zlib_deb}" | sha256sum --check --status
    dpkg-deb -x "${work}/${zlib_deb}" "${work}/zlib-arm64"
  done
  as_root mkdir -p /usr/lib/aarch64-linux-gnu
  as_root cp -a "${work}/zlib-arm64/usr/lib/aarch64-linux-gnu/." /usr/lib/aarch64-linux-gnu/
  # The metapackage depends on its components with ">=", so pinning it alone would let
  # a later CUDA 13.1 update move them. Every component is named at the build that
  # matches the container's CUDA 13.1.2 (nvcc 13.1.115); NVIDIA's repository keeps
  # superseded builds.
  apt_install_cached \
    cuda-cross-sbsa-13-1=13.1.2-1 \
    cuda-cccl-cross-sbsa-13-1=13.1.115-1 cuda-crt-cross-sbsa-13-1=13.1.115-1 \
    cuda-culibos-cross-sbsa-13-1=13.1.115-1 cuda-cupti-cross-sbsa-13-1=13.1.115-1 \
    cuda-cudart-cross-sbsa-13-1=13.1.80-1 cuda-driver-cross-sbsa-13-1=13.1.80-1 \
    cuda-nvcc-cross-sbsa-13-1=13.1.115-1 cuda-nvml-cross-sbsa-13-1=13.1.115-1 \
    cuda-nvrtc-cross-sbsa-13-1=13.1.115-1 cuda-nvtx-cross-sbsa-13-1=13.1.115-1 \
    cuda-profiler-api-cross-sbsa-13-1=13.1.115-1 \
    libcublas-cross-sbsa-13-1=13.2.2.2-1 libcufft-cross-sbsa-13-1=12.1.0.78-1 \
    libcurand-cross-sbsa-13-1=10.4.1.81-1 libcusolver-cross-sbsa-13-1=12.0.9.81-1 \
    libcusparse-cross-sbsa-13-1=12.7.3.1-1 libnpp-cross-sbsa-13-1=13.0.3.3-1 \
    libnvfatbin-cross-sbsa-13-1=13.1.115-1 libnvjitlink-cross-sbsa-13-1=13.1.115-1 \
    libnvjpeg-cross-sbsa-13-1=13.0.3.75-1 libnvptxcompiler-cross-sbsa-13-1=13.1.115-1 \
    libnvvm-cross-sbsa-13-1=13.1.115-1
  if [ "${variant}" = cudnn ]; then
    apt_install_cached \
      cudnn9-cross-sbsa=9.19.1-1 libcudnn9-cross-sbsa-cuda-13=9.19.1.2-1
  fi
  trap - RETURN
  rm -rf "${work}"

  sbsa_root=/usr/local/cuda/targets/sbsa-linux
  [ -d "${sbsa_root}/include" ] && [ -d "${sbsa_root}/lib" ] || {
    printf 'CUDA 13.1 SBSA cross target is incomplete: %s\n' "${sbsa_root}" >&2
    return 1
  }
  printf 'CUDA_SBSA_TARGET_ROOT=%s\n' "${sbsa_root}" >>"${GITHUB_ENV}"
  printf 'LIBRARY_PATH=%s:%s\n' "${sbsa_root}/lib" "${LIBRARY_PATH:-}" >>"${GITHUB_ENV}"
  printf 'CUDNN_ROOT=%s\n' "${sbsa_root}" >>"${GITHUB_ENV}"

  if [ "${variant}" = cudnn ]; then
    export_cuda_sbsa_cudnn_paths "${sbsa_root}"
  fi

  target_jdk="${toolchain_root}/temurin-11-aarch64"
  if [ ! -f "${target_jdk}/include/jni.h" ] || [ ! -f "${target_jdk}/lib/server/libjvm.so" ]; then
    jdk_archive=OpenJDK11U-jdk_aarch64_linux_hotspot_11.0.32.1_1.tar.gz
    jdk_sha256=f27033e6f7523c1b0b2565a78e9c0e0abe5596a854ce00ca04ec1b06ece7a935
    work=$(mktemp -d)
    trap 'rm -rf "${work}"' RETURN
    curl --fail --location --retry 5 "${CURL_RETRY_ALL[@]}" \
      --connect-timeout 20 --max-time 300 \
      "https://github.com/adoptium/temurin11-binaries/releases/download/jdk-11.0.32.1%2B1/${jdk_archive}" \
      -o "${work}/${jdk_archive}"
    printf '%s  %s\n' "${jdk_sha256}" "${work}/${jdk_archive}" | sha256sum --check --status
    as_root mkdir -p "${target_jdk}"
    as_root tar -xzf "${work}/${jdk_archive}" -C "${target_jdk}" --strip-components=1
    trap - RETURN
    rm -rf "${work}"
  fi
  printf 'JAVA_AARCH64_HOME=%s\n' "${target_jdk}" >>"${GITHUB_ENV}"
}

export_cuda_sbsa_cudnn_paths() {
  local sbsa_root="$1"
  # Discover the exact installed SBSA cuDNN header and AArch64 shared library from dpkg
  # rather than assuming a single path (libcudnn9-cross-sbsa-cuda-13 may install under
  # /usr/local/cuda/targets/sbsa-linux or /usr/{include,lib}/aarch64-linux-gnu, and CMake
  # cross toolchains set CMAKE_FIND_ROOT_PATH_MODE_INCLUDE/LIBRARY=ONLY).
  local cudnn_pkg_files cudnn_header="" cudnn_lib="" cand
  cudnn_pkg_files="$(dpkg -L libcudnn9-cross-sbsa-cuda-13 cudnn9-cross-sbsa 2>/dev/null || true)"
  for cand in \
    $(printf '%s\n' "${cudnn_pkg_files}" | grep -E '/cudnn(_v9)?\.h$' || true) \
    "${sbsa_root}/include/cudnn.h" \
    /usr/local/cuda-13.1/targets/sbsa-linux/include/cudnn.h \
    /usr/include/aarch64-linux-gnu/cudnn.h \
    /usr/aarch64-linux-gnu/include/cudnn.h \
    /usr/include/cudnn.h; do
    if [ -f "${cand}" ]; then
      if [ -f "$(dirname "${cand}")/cudnn.h" ]; then
        cudnn_header="$(dirname "${cand}")/cudnn.h"
      else
        cudnn_header="${cand}"
      fi
      break
    fi
  done
  for cand in \
    $(printf '%s\n' "${cudnn_pkg_files}" | grep -E '/libcudnn(_v9)?\.so(\.9(\.[0-9]+)*)?$' || true) \
    "${sbsa_root}/lib/libcudnn.so" \
    "${sbsa_root}/lib/libcudnn.so.9" \
    /usr/local/cuda-13.1/targets/sbsa-linux/lib/libcudnn.so \
    /usr/local/cuda-13.1/targets/sbsa-linux/lib/libcudnn.so.9 \
    /usr/lib/aarch64-linux-gnu/libcudnn.so \
    /usr/lib/aarch64-linux-gnu/libcudnn.so.9 \
    /usr/aarch64-linux-gnu/lib/libcudnn.so \
    /usr/aarch64-linux-gnu/lib/libcudnn.so.9; do
    if [ -f "${cand}" ] && readelf -h "${cand}" 2>/dev/null | grep -qi 'AArch64'; then
      cudnn_lib="${cand}"
      break
    fi
  done
  if [ -z "${cudnn_header}" ] || [ -z "${cudnn_lib}" ]; then
    printf 'SBSA cuDNN cross target incomplete: header=%s lib=%s\n' "${cudnn_header:-<missing>}" "${cudnn_lib:-<missing>}" >&2
    printf 'dpkg -L libcudnn9-cross-sbsa-cuda-13:\n%s\n' "${cudnn_pkg_files}" >&2
    return 1
  fi
  local cudnn_inc_dir
  cudnn_inc_dir="$(dirname "${cudnn_header}")"
  printf '[dl4j-sbsa-cudnn] header=%s library=%s\n' "${cudnn_header}" "${cudnn_lib}"
  printf 'CUDNN_INCLUDE_DIR=%s\n' "${cudnn_inc_dir}" >>"${GITHUB_ENV}"
  printf 'CUDNN_LIBRARY=%s\n' "${cudnn_lib}" >>"${GITHUB_ENV}"
  printf 'LIBRARY_PATH=%s:%s:%s\n' "$(dirname "${cudnn_lib}")" "${sbsa_root}/lib" "${LIBRARY_PATH:-}" >>"${GITHUB_ENV}"
}

case "$(uname -s)" in
  Linux)
    install_linux_packages
    ensure_modern_maven
    ensure_protobuf
    ensure_protoc_21
    ensure_android_ndk
    ensure_cuda_sbsa_cross
    apt_cache_publish
    # No later install may have moved the compiler off its pinned build.
    bash "${script_dir}/linux-compiler-pins.sh" verify
    printf '%s\n' "${toolchain_root}/protobuf/bin" "${toolchain_root}/protoc-21.7/bin" >>"${GITHUB_PATH}"
    ;;
  Darwin)
    select_pinned_xcode
    install_macos_packages
    ensure_protoc_21
    printf '%s\n' "${toolchain_root}/protoc-21.7/bin" >>"${GITHUB_PATH}"
    ;;
  *)
    printf 'Unsupported Unix host: %s\n' "$(uname -s)" >&2
    exit 2
    ;;
esac

ensure_rust_toolchain
if ! command -v cbindgen >/dev/null 2>&1; then
  cargo install --locked cbindgen
fi

printf '[dl4j-bootstrap] shard=%s ndk=%s status=complete\n' "${shard}" "${ndk_version:-none}"
