# cmake/PatchelfResolution.cmake
#
# The ONE definition of how the build and its contract tooling obtain patchelf:
# the pinned version, asset, URL and SHA256, the build-host condition under which
# that pinned asset can be used at all, the host-tool version check, and the
# resolution order (explicit, DL4J_ZLUDA_PATCHELF, pinned download). It is used by
#   - ZludaConfiguration.cmake      (resolve_zluda_host_tools calls
#                                    dl4j_resolve_patchelf; zluda_require_host_tool
#                                    is a thin wrapper over dl4j_require_host_tool)
#   - CMakeLists.txt                (the SD_BUILD_TESTS contract registration:
#                                    dl4j_patchelf_contracts_registered decides
#                                    whether the patchelf contracts are registered,
#                                    dl4j_resolve_patchelf resolves the executable)
#   - tests/SharedRuntimeAliasContractTest.cmake
#   - ResolvePatchelf.cmake         (the `cmake -P` entry the platform-tests
#                                    harness uses)
#
# patchelf is never taken from PATH, a host install, or a cached program-search
# result. A value that is set but wrong fails; it never falls through to the next
# source.
#
# HOST_OS / HOST_CPU, accepted by the functions below, name the build host to decide
# for (default: this host). They exist so the contract tests can exercise the
# aarch64 and non-Linux rows on any machine; no production caller passes them.

include("${CMAKE_CURRENT_LIST_DIR}/ElfPackagingHost.cmake")
include_guard(GLOBAL)

# The first line of `patchelf --version` must match this.
set(DL4J_PATCHELF_VERSION_PATTERN "^patchelf [0-9]")

# dl4j_patchelf_pinned_host(<out_var> [HOST_OS <os> HOST_CPU <cpu>] [DESCRIPTION <out_var>])
#
# TRUE iff the pinned patchelf asset (patchelf-<version>-x86_64.tar.gz, a Linux
# x86_64 binary) runs on the build host: host OS Linux and host CPU x86_64/amd64.
# The single definition of that predicate: the download calls it for its host check
# and dl4j_patchelf_select_source calls it for the registration decision, so the
# two cannot disagree. It is a property of the BUILD HOST. Whether a given
# packaging step edits ELF files (and so needs a patchelf at all) is a different
# question, answered once by dl4j_elf_packaging_host() (ElfPackagingHost.cmake), which
# StageSharedRuntime.cmake, CudaConfiguration.cmake, BuildSDX.cmake and
# dl4j_patchelf_contracts_registered() below all call.
function(dl4j_patchelf_pinned_host out_var)
    cmake_parse_arguments(PARSE_ARGV 1 _host "" "HOST_OS;HOST_CPU;DESCRIPTION" "")
    if(NOT "${_host_HOST_OS}" STREQUAL "" AND NOT "${_host_HOST_CPU}" STREQUAL "")
        set(_patchelf_host_os "${_host_HOST_OS}")
        set(_patchelf_host_cpu "${_host_HOST_CPU}")
    else()
        cmake_host_system_information(RESULT _patchelf_host_os QUERY OS_NAME)
        cmake_host_system_information(RESULT _patchelf_host_cpu QUERY OS_PLATFORM)
    endif()
    set(_patchelf_host_description "${_patchelf_host_os}/${_patchelf_host_cpu}")
    if(_patchelf_host_os STREQUAL "Linux" AND
       _patchelf_host_cpu MATCHES "^(x86_64|amd64|AMD64)$")
        set(_patchelf_pinned_host TRUE)
    else()
        set(_patchelf_pinned_host FALSE)
    endif()
    set(${out_var} "${_patchelf_pinned_host}" PARENT_SCOPE)
    if(NOT "${_host_DESCRIPTION}" STREQUAL "")
        set(${_host_DESCRIPTION} "${_patchelf_host_description}" PARENT_SCOPE)
    endif()
endfunction()

# dl4j_require_host_tool(<label> <tool> <pattern>)
#
# Run <tool> --version and require its first line to match <pattern>. One check
# body, shared by ZludaConfiguration.cmake's tool checks and the patchelf
# resolution; a configured path must be an absolute path to a file that runs on
# this host and identifies itself as the expected tool.
function(dl4j_require_host_tool label tool pattern)
    if(NOT IS_ABSOLUTE "${tool}" OR NOT EXISTS "${tool}" OR IS_DIRECTORY "${tool}")
        message(FATAL_ERROR "${label} '${tool}' is not an absolute path to a file")
    endif()
    execute_process(
        COMMAND "${tool}" --version
        RESULT_VARIABLE _tool_result
        OUTPUT_VARIABLE _tool_output
        ERROR_VARIABLE _tool_error
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _tool_result EQUAL 0 OR NOT _tool_output MATCHES "${pattern}")
        message(FATAL_ERROR
            "${label} '${tool}' did not run as expected "
            "(exit ${_tool_result}): ${_tool_output}${_tool_error}")
    endif()
    string(REGEX REPLACE "\n.*" "" _tool_banner "${_tool_output}")
    message(STATUS "${label}: ${tool} (${_tool_banner})")
endfunction()

# dl4j_require_patchelf(<tool>)
function(dl4j_require_patchelf tool)
    dl4j_require_host_tool("patchelf" "${tool}" "${DL4J_PATCHELF_VERSION_PATTERN}")
endfunction()

# dl4j_patchelf_download(<output_executable> <dependency_root>
#                        [HOST_OS <os> HOST_CPU <cpu>])
#
# Download, verify and extract the pinned patchelf binary below <dependency_root>.
# The pinned asset is a Linux x86_64 binary, so this fails closed on any other
# build host; DL4J_ZLUDA_PATCHELF is the remedy. Upstream publishes no digest for
# its release assets; the pin was taken from the official TLS download of the
# 0.18.0 asset (2026-11-14) and makes every later download fail closed if those
# bytes ever change.
#
# <dependency_root> is the directory that owns downloads/ and dependencies/ (the
# CMake binary directory for the build; a harness-owned directory for tests).
function(dl4j_patchelf_download output_executable dependency_root)
    cmake_parse_arguments(PARSE_ARGV 2 _download "" "HOST_OS;HOST_CPU" "")
    if("${dependency_root}" STREQUAL "")
        message(FATAL_ERROR "dl4j_patchelf_download needs a dependency root directory")
    endif()
    dl4j_patchelf_pinned_host(_patchelf_pinned_host
        HOST_OS "${_download_HOST_OS}" HOST_CPU "${_download_HOST_CPU}"
        DESCRIPTION _patchelf_host_description)
    if(NOT _patchelf_pinned_host)
        message(FATAL_ERROR
            "The pinned patchelf is published for Linux x86_64 build hosts only "
            "(this host: ${_patchelf_host_description}); "
            "set DL4J_ZLUDA_PATCHELF to a patchelf executable")
    endif()

    set(_patchelf_version "0.18.0")
    set(_patchelf_asset "patchelf-${_patchelf_version}-x86_64.tar.gz")
    set(_patchelf_sha256 "ce84f2447fb7a8679e58bc54a20dc2b01b37b5802e12c57eece772a6f14bf3f0")
    set(_patchelf_url
        "https://github.com/NixOS/patchelf/releases/download/${_patchelf_version}/${_patchelf_asset}")
    set(_patchelf_download_dir "${dependency_root}/downloads")
    set(_patchelf_archive "${_patchelf_download_dir}/${_patchelf_asset}")
    set(_patchelf_extract_root
        "${dependency_root}/dependencies/patchelf-${_patchelf_version}-linux-x86_64")
    set(_patchelf_marker "${_patchelf_extract_root}/.dl4j-patchelf-${_patchelf_sha256}")

    file(MAKE_DIRECTORY "${_patchelf_download_dir}")
    message(STATUS "Resolving pinned patchelf ${_patchelf_version}")
    file(DOWNLOAD "${_patchelf_url}" "${_patchelf_archive}"
        EXPECTED_HASH "SHA256=${_patchelf_sha256}"
        STATUS _patchelf_download_status
        TLS_VERIFY ON
        TIMEOUT 600)
    list(GET _patchelf_download_status 0 _patchelf_download_code)
    list(GET _patchelf_download_status 1 _patchelf_download_message)
    if(NOT _patchelf_download_code EQUAL 0)
        message(FATAL_ERROR
            "Failed to download pinned patchelf ${_patchelf_version}: ${_patchelf_download_message}")
    endif()

    if(NOT EXISTS "${_patchelf_marker}")
        file(REMOVE_RECURSE "${_patchelf_extract_root}")
        file(MAKE_DIRECTORY "${_patchelf_extract_root}")
        file(ARCHIVE_EXTRACT
            INPUT "${_patchelf_archive}"
            DESTINATION "${_patchelf_extract_root}")
        file(WRITE "${_patchelf_marker}" "${_patchelf_sha256}\n")
    endif()

    set(_patchelf_executable "${_patchelf_extract_root}/bin/patchelf")
    if(NOT EXISTS "${_patchelf_executable}" OR IS_DIRECTORY "${_patchelf_executable}")
        message(FATAL_ERROR
            "Pinned patchelf ${_patchelf_version} archive has no bin/patchelf")
    endif()
    set(${output_executable} "${_patchelf_executable}" PARENT_SCOPE)
endfunction()

# dl4j_patchelf_select_source(<out_source> <out_path>
#                             [EXPLICIT <path>] [HOST_OS <os> HOST_CPU <cpu>])
#
# Decides, WITHOUT downloading or running anything, where patchelf comes from.
# <out_source> is one of
#   explicit     EXPLICIT is non-empty               (<out_path> = that path)
#   environment  DL4J_ZLUDA_PATCHELF is set          (<out_path> = that value)
#   pinned       the build host can run the pinned asset (<out_path> = "")
#   ""           no source (a non-x86_64 or non-Linux build host with nothing set)
# This is the only place the resolution order is written and the only place the
# environment variable is read. dl4j_resolve_patchelf acts on the answer; the
# SD_BUILD_TESTS registration of the patchelf contracts asks it and registers
# them when the answer is non-empty, so "registered" and "resolvable" are the
# same decision and the registration never restates the host expression.
function(dl4j_patchelf_select_source out_source out_path)
    cmake_parse_arguments(PARSE_ARGV 2 _select "" "EXPLICIT;HOST_OS;HOST_CPU" "")
    set(_env_patchelf "$ENV{DL4J_ZLUDA_PATCHELF}")
    set(_source "")
    set(_path "")
    if(NOT "${_select_EXPLICIT}" STREQUAL "")
        set(_source "explicit")
        set(_path "${_select_EXPLICIT}")
    elseif(NOT "${_env_patchelf}" STREQUAL "")
        set(_source "environment")
        set(_path "${_env_patchelf}")
    else()
        dl4j_patchelf_pinned_host(_pinned_host
            HOST_OS "${_select_HOST_OS}" HOST_CPU "${_select_HOST_CPU}")
        if(_pinned_host)
            set(_source "pinned")
        endif()
    endif()
    set(${out_source} "${_source}" PARENT_SCOPE)
    set(${out_path} "${_path}" PARENT_SCOPE)
endfunction()

# dl4j_resolve_patchelf(<out_var> <dependency_root>
#                       [EXPLICIT <path>] [HOST_OS <os> HOST_CPU <cpu>])
#
# Acts on dl4j_patchelf_select_source: the explicit path, the environment value, or
# the pinned download below <dependency_root>. The source is logged and the result
# is run-checked (dl4j_require_patchelf) before it is returned. When nothing is
# selected (a non-x86_64 or non-Linux build host with neither source set) the
# download's host check fails with the instruction to set DL4J_ZLUDA_PATCHELF.
function(dl4j_resolve_patchelf output_executable dependency_root)
    cmake_parse_arguments(PARSE_ARGV 2 _resolve "" "EXPLICIT;HOST_OS;HOST_CPU" "")
    dl4j_patchelf_select_source(_source _selected
        EXPLICIT "${_resolve_EXPLICIT}"
        HOST_OS "${_resolve_HOST_OS}" HOST_CPU "${_resolve_HOST_CPU}")
    if(_source STREQUAL "explicit")
        set(_patchelf "${_selected}")
        message(STATUS "patchelf source: explicit property -> ${_patchelf}")
    elseif(_source STREQUAL "environment")
        set(_patchelf "${_selected}")
        message(STATUS "patchelf source: DL4J_ZLUDA_PATCHELF -> ${_patchelf}")
    else()
        message(STATUS
            "patchelf source: no explicit property and DL4J_ZLUDA_PATCHELF is unset; "
            "using the pinned download below ${dependency_root}")
        dl4j_patchelf_download(_patchelf "${dependency_root}"
            HOST_OS "${_resolve_HOST_OS}" HOST_CPU "${_resolve_HOST_CPU}")
    endif()
    dl4j_require_patchelf("${_patchelf}")
    set(${output_executable} "${_patchelf}" PARENT_SCOPE)
endfunction()

# dl4j_patchelf_contracts_registered(<out_var> [REASON <out_reason>]
#                                    [EXPLICIT <path>] [HOST_OS <os> HOST_CPU <cpu>])
#
# The SD_BUILD_TESTS registration condition of the patchelf contracts
# (shared_runtime_alias_contract, sdx_zluda_patchelf_contract):
#
#   ELF packaging host  AND  (an explicit patchelf OR DL4J_ZLUDA_PATCHELF OR a pinned-capable host)
#
# <out_var> is TRUE or FALSE. <out_reason> is empty when registered, `not-elf-host`
# when dl4j_elf_packaging_host() is FALSE (macOS, Windows: the contracts need ELF
# fixtures, readelf and patchelf, so an explicit patchelf there does NOT register them),
# or `no-patchelf-source` when no source can supply patchelf. Neither outcome is an
# error: an unregistered contract is a status message, never a FATAL_ERROR. The
# ELF test is dl4j_elf_packaging_host() and the source test is
# dl4j_patchelf_select_source(); this function only combines them, so the registration
# cannot disagree with either. The ELF test is not skipped by HOST_OS: it reads UNIX
# and APPLE from the caller's scope, which the contract tests set per platform.
function(dl4j_patchelf_contracts_registered out_var)
    cmake_parse_arguments(PARSE_ARGV 1 _contracts "" "REASON;EXPLICIT;HOST_OS;HOST_CPU" "")
    set(_registered FALSE)
    set(_reason "")
    dl4j_elf_packaging_host(_contracts_elf_host)
    if(NOT _contracts_elf_host)
        set(_reason "not-elf-host")
    else()
        dl4j_patchelf_select_source(_contracts_source _contracts_path
            EXPLICIT "${_contracts_EXPLICIT}"
            HOST_OS "${_contracts_HOST_OS}" HOST_CPU "${_contracts_HOST_CPU}")
        if(_contracts_source)
            set(_registered TRUE)
        else()
            set(_reason "no-patchelf-source")
        endif()
    endif()
    set(${out_var} "${_registered}" PARENT_SCOPE)
    if(NOT "${_contracts_REASON}" STREQUAL "")
        set(${_contracts_REASON} "${_reason}" PARENT_SCOPE)
    endif()
endfunction()
