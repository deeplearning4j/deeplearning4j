#!/usr/bin/env bash
# Syntax-only check of one libnd4j source file against a backend compile database.
# Replays the file's compile_commands.json entry (or a sibling TU's, with the file substituted, for headers or files
# the database does not list) with -fsyntax-only and no ccache, so nothing is built and no object is written.
# nvcc entries keep -c and write to /dev/null (nvcc has no syntax-only mode that skips the device link).
#
# Usage: syntax_check.sh <cpu|cuda|vulkan|tpu|levelzero> <file relative to repo root> [sibling TU basename]
# Prints: backend=<b> file=<f> rc=<rc> errors=<n>, then each error line. Exit status = the compiler's.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
backend="$1"
target="$(realpath -m "${root}/$2")"
sibling="${3:-}"
db="${root}/libnd4j/blasbuild/${backend}/compile_commands.json"
# Platform-suffixed build trees (vulkan configures in blasbuild/vulkan/<platform>) keep the database there.
if [[ ! -f "${db}" ]]; then
  for candidate in "${root}/libnd4j/blasbuild/${backend}"/*/compile_commands.json; do
    [[ -f "${candidate}" ]] && { db="${candidate}"; break; }
  done
fi
[[ -f "${db}" ]] || { echo "NO DATABASE ${db}"; exit 3; }

entry="$(jq -c --arg t "${target}" 'map(select(.file == $t)) | first // empty' "${db}")"
if [[ -z "${entry}" && -n "${sibling}" ]]; then
  entry="$(jq -c --arg s "${sibling}" 'map(select(.file | endswith("/" + $s))) | first // empty' "${db}")"
fi
[[ -n "${entry}" ]] || { echo "NO TU MATCHED for ${target} in ${db}"; exit 3; }

dir="$(jq -r '.directory' <<<"${entry}")"
src="$(jq -r '.file' <<<"${entry}")"
if jq -e 'has("arguments")' <<<"${entry}" >/dev/null; then
  mapfile -t args < <(jq -r '.arguments[]' <<<"${entry}")
else
  eval "args=( $(jq -r '.command' <<<"${entry}") )"
fi

out=()
skip=0
is_nvcc=0
for a in "${args[@]}"; do
  base="$(basename -- "${a}")"
  if [[ "${base}" == "ccache" || "${base}" == "sccache" ]]; then continue; fi
  if [[ ${#out[@]} -eq 0 && "${base}" == "nvcc" ]]; then is_nvcc=1; fi
  if [[ ${skip} -eq 1 ]]; then skip=0; continue; fi
  case "${a}" in
    -o|-MF|-MT|-MQ) skip=1; continue ;;
    -MD|-MMD) continue ;;
    -c) [[ ${is_nvcc} -eq 1 ]] || continue ;;
  esac
  if [[ "$(realpath -m "${dir}/${a}" 2>/dev/null || true)" == "${src}" || "${a}" == "${src}" ]]; then a="${target}"; fi
  out+=("${a}")
done
[[ ${is_nvcc} -eq 1 ]] && out+=("-o" "/dev/null")
out+=("-fsyntax-only")
printf '%s\n' "${out[@]}" | grep -qxF -- "${target}" || out+=("${target}")

set +e
stderr="$(cd "${dir}" && "${out[@]}" 2>&1 >/dev/null)"
rc=$?
set -e
errs="$(printf '%s\n' "${stderr}" | grep -E -i '(\berror\b( #[[:alnum:]]+-D)?:|\bfatal\b)' || true)"
count=0
[[ -n "${errs}" ]] && count="$(printf '%s\n' "${errs}" | wc -l)"
echo "backend=${backend} file=$2 rc=${rc} errors=${count}"
[[ -n "${errs}" ]] && printf '%s\n' "${errs}"
exit ${rc}
