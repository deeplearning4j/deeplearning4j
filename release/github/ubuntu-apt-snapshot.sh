#!/usr/bin/env bash
# Resolve every Ubuntu archive package of a release worker from one point in time.
#
# Linux release lanes install their toolchain with apt when the job starts. Against
# the live archive every job gets whatever Ubuntu has published by then: the gcc-11
# security update 11.4.0-1ubuntu1~22.04.4 (published 2026-12-11 16:04 UTC) reached the
# evening round of that day but not the morning one. The compiler cache keys include
# the compiler binary, so every Linux lane then compiled from scratch.
#
# snapshot.ubuntu.com serves archive.ubuntu.com and security.ubuntu.com as they were at
# UBUNTU_APT_SNAPSHOT. Move the timestamp deliberately: it brings in security fixes and,
# when the compiler changes, invalidates the compiler cache of every Linux lane once.
# ports.ubuntu.com (the arm64 archive) has no snapshot service, so its sources stay on
# the live archive; the script names them in its summary. The arm64 container lane
# still installs its compiler at a named build (linux-compiler-pins.sh). When the
# timestamp moves, move those pins and the arm64 zlib build of the CUDA SBSA cross lane
# (bootstrap-worker.sh) to what the new snapshot resolves.
#
# Run as root before the first `apt-get update` that installs build packages.
set -Eeuo pipefail

UBUNTU_APT_SNAPSHOT=20261211T220000Z
MINIMUM_APT_VERSION=2.4.11
APT_DIR=${DL4J_APT_DIR:-/etc/apt}

log() { printf '[dl4j-apt-snapshot] %s\n' "$*"; }
fail() { printf '[dl4j-apt-snapshot] ERROR: %s\n' "$*" >&2; exit 1; }

[[ "${UBUNTU_APT_SNAPSHOT}" =~ ^[0-9]{8}T[0-9]{6}Z$ ]] ||
  fail "snapshot id ${UBUNTU_APT_SNAPSHOT} is not YYYYMMDDTHHMMSSZ"
[ -r /etc/os-release ] || fail "/etc/os-release is missing"
distribution=$(. /etc/os-release && printf '%s' "${ID:-}")
[ "${distribution}" = ubuntu ] || fail "apt distribution '${distribution}' is not Ubuntu; no snapshot service is configured for it"

apt_version=$(dpkg-query -W -f='${Version}' apt)
dpkg --compare-versions "${apt_version}" ge "${MINIMUM_APT_VERSION}" ||
  fail "apt ${apt_version} predates snapshot support (${MINIMUM_APT_VERSION})"

# snapshot.ubuntu.com answers plain HTTP with a redirect to HTTPS, and the bare ubuntu
# image carries no CA bundle. ca-certificates takes no part in any compilation.
if [ ! -s /etc/ssl/certs/ca-certificates.crt ]; then
  log "installing ca-certificates from the live archive to reach the HTTPS snapshot service"
  DEBIAN_FRONTEND=noninteractive apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates
fi

# Hosts apt knows a snapshot URI for (apt-config dump Acquire::Snapshots).
host_re='https?://(([a-z0-9-]+\.)?archive|security)\.ubuntu\.com/'

shopt -s nullglob
one_line_files=()
[ -f "${APT_DIR}/sources.list" ] && one_line_files+=("${APT_DIR}/sources.list")
one_line_files+=("${APT_DIR}"/sources.list.d/*.list)
deb822_files=("${APT_DIR}"/sources.list.d/*.sources)

for file in "${one_line_files[@]}"; do
  sed -E -i \
    -e '/snapshot=/b' \
    -e "s#^(deb(-src)?)[[:space:]]+\[([^]]*)\][[:space:]]+(${host_re})#\1 [\3 snapshot=${UBUNTU_APT_SNAPSHOT}] \4#" \
    -e 't' \
    -e "s#^(deb(-src)?)[[:space:]]+(${host_re})#\1 [snapshot=${UBUNTU_APT_SNAPSHOT}] \3#" \
    "${file}"
done

for file in "${deb822_files[@]}"; do
  sed -E -i \
    -e '/^Snapshot:/d' \
    -e "\\#^URIs:[[:space:]].*${host_re}#a Snapshot: ${UBUNTU_APT_SNAPSHOT}" \
    "${file}"
done

# Every archive or security source must now carry the snapshot id.
pinned=0
unpinned=""
for file in "${one_line_files[@]}"; do
  while IFS= read -r line; do
    case "${line}" in
      *"snapshot=${UBUNTU_APT_SNAPSHOT}"*) pinned=$((pinned + 1)) ;;
      *) unpinned+="${file}: ${line}"$'\n' ;;
    esac
  done < <(sed -E -n "\\#^deb(-src)?[[:space:]].*${host_re}#p" "${file}")
done
if [ "${#deb822_files[@]}" -gt 0 ]; then
  deb822_report=$(HOST_RE="${host_re}" SNAPSHOT_ID="${UBUNTU_APT_SNAPSHOT}" awk '
    BEGIN { host = ENVIRON["HOST_RE"]; id = ENVIRON["SNAPSHOT_ID"] }
    function flush() {
      if (archive) {
        if (snapshot == id) pinned++
        else unpinned = unpinned file ": " uris "\n"
      }
      archive = 0; snapshot = ""; uris = ""
    }
    FNR == 1 { flush(); file = FILENAME }
    /^[[:space:]]*$/ { flush(); next }
    /^URIs:/ { if ($0 ~ host) { archive = 1; uris = $0 } }
    /^Snapshot:/ { snapshot = $2 }
    END { flush(); printf "%d\n%s", pinned, unpinned }
  ' "${deb822_files[@]}")
  pinned=$((pinned + $(printf '%s\n' "${deb822_report}" | sed -n 1p)))
  unpinned+=$(printf '%s\n' "${deb822_report}" | sed -n '2,$p')
fi
[ -z "${unpinned}" ] || fail "archive sources without snapshot ${UBUNTU_APT_SNAPSHOT}:"$'\n'"${unpinned}"

live_ports=()
for file in "${one_line_files[@]}" "${deb822_files[@]}"; do
  if [ -n "$(sed -E -n '/^(deb|URIs:).*ports\.ubuntu\.com/p' "${file}")" ]; then
    live_ports+=("${file}")
  fi
done

if [ "${pinned}" -eq 0 ] && [ "${#live_ports[@]}" -eq 0 ]; then
  fail "no archive.ubuntu.com, security.ubuntu.com or ports.ubuntu.com source found under ${APT_DIR}"
fi
mkdir -p "${APT_DIR}/apt.conf.d"
# Ubuntu/NVIDIA base containers ship docker-clean, which deletes downloaded .deb
# archives after every apt-get install and would empty the R2 apt-archives cache.
rm -f "${APT_DIR}/apt.conf.d/docker-clean"
cat >"${APT_DIR}/apt.conf.d/99dl4j-snapshot-retries" <<'EOF'
Acquire::Retries "8";
Acquire::http::Timeout "60";
Acquire::https::Timeout "60";
APT::Keep-Downloaded-Packages "true";
Binary::apt::APT::Keep-Downloaded-Packages "true";
EOF
log "snapshot=${UBUNTU_APT_SNAPSHOT} pinned_sources=${pinned}"
for file in "${live_ports[@]}"; do
  log "${file} uses ports.ubuntu.com, which has no snapshot service: these packages come from the live archive"
done
