cmake_minimum_required(VERSION 3.18)

# Contract: where patchelf comes from, per build host (PatchelfResolution.cmake).
#
# The pinned patchelf asset is a Linux x86_64 binary. dl4j_patchelf_pinned_host is the
# one definition of "this build host can use it"; the pinned download's host check and
# the SD_BUILD_TESTS registration of the patchelf contracts (via
# dl4j_patchelf_select_source) both go through it. This script runs the decision for
# hosts it does not run on, by naming the host (HOST_OS / HOST_CPU), so the aarch64 and
# non-Linux rows are executed on any machine. No download is attempted; the only
# executable it runs is a stub that prints "patchelf 0.18.0".
#
# Rows (EXPLICIT = the -DSD_TEST_PATCHELF value; ENV = DL4J_ZLUDA_PATCHELF):
#   Linux x86_64 / amd64 / AMD64, nothing set      -> pinned        (registered)
#   Linux aarch64, nothing set                     -> none          (NOT registered; no failure)
#   Linux aarch64 + EXPLICIT                       -> explicit      (registered)
#   Linux aarch64 + ENV                            -> environment   (registered)
#   Darwin / Windows, nothing set                  -> none
#   EXPLICIT beats ENV; ENV beats the pinned asset on an x86_64 host
#   Linux aarch64, nothing set, resolver           -> fails, names the host, never downloads
#
# R6 rows, dl4j_patchelf_contracts_registered (registration = ELF packaging host AND a
# patchelf source; the source question and the ELF question are separate):
#   Linux x86_64, nothing set                      -> registered
#   Linux aarch64, nothing set                     -> ELF host TRUE: reason no-patchelf-source
#   Linux aarch64 + EXPLICIT                       -> registered
#   Darwin / Windows + EXPLICIT                    -> NOT registered, reason not-elf-host, no failure
#                                                     (the user R6 row: macOS/Windows + explicit patchelf
#                                                      + SD_BUILD_TESTS=ON registers nothing and fails nothing)

if(NOT UNIX OR APPLE)
    message(FATAL_ERROR "The patchelf source-selection contract needs a Linux host (shell stub)")
endif()
foreach(_required_variable IN ITEMS LIBND4J_SOURCE_DIR TEST_BINARY_DIR)
    if(NOT DEFINED ${_required_variable} OR
       "${${_required_variable}}" STREQUAL "")
        message(FATAL_ERROR "${_required_variable} is required")
    endif()
endforeach()

include("${LIBND4J_SOURCE_DIR}/cmake/PatchelfResolution.cmake")

set(_root "${TEST_BINARY_DIR}/patchelf-source-selection-contract")
file(REMOVE_RECURSE "${_root}")
file(MAKE_DIRECTORY "${_root}/stub-env" "${_root}/stub-explicit")
foreach(_stub IN ITEMS stub-env stub-explicit)
    file(WRITE "${_root}/${_stub}/patchelf" "#!/bin/sh\necho 'patchelf 0.18.0'\n")
    file(COPY "${_root}/${_stub}/patchelf" DESTINATION "${_root}/${_stub}/bin"
        FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
endforeach()
set(_explicit_patchelf "${_root}/stub-explicit/bin/patchelf")
set(_env_patchelf "${_root}/stub-env/bin/patchelf")

function(_expect_selection label expected_source expected_path)
    dl4j_patchelf_select_source(_actual_source _actual_path ${ARGN})
    if(NOT "${_actual_source}" STREQUAL "${expected_source}" OR
       NOT "${_actual_path}" STREQUAL "${expected_path}")
        message(FATAL_ERROR
            "${label}: expected source '${expected_source}' path '${expected_path}', got "
            "source '${_actual_source}' path '${_actual_path}' (arguments: ${ARGN})")
    endif()
endfunction()

function(_expect_pinned_host label expected host_os host_cpu expected_description)
    dl4j_patchelf_pinned_host(_actual HOST_OS "${host_os}" HOST_CPU "${host_cpu}"
        DESCRIPTION _actual_description)
    if(NOT "${_actual}" STREQUAL "${expected}" OR
       NOT "${_actual_description}" STREQUAL "${expected_description}")
        message(FATAL_ERROR
            "${label}: dl4j_patchelf_pinned_host(${host_os}/${host_cpu}) gave '${_actual}' "
            "(${_actual_description}), expected '${expected}' (${expected_description})")
    endif()
endfunction()

# R6: the registration decision runs under this script's real UNIX/APPLE values. On a
# Linux host that is TRUE; the Darwin/Windows rows set the variables per platform inside
# the wrapper, exactly as the Java harness does for its platform rows.
function(_expect_registered label expected expected_reason)
    cmake_parse_arguments(PARSE_ARGV 3 _er "" "UNIX;APPLE;EXPLICIT;HOST_OS;HOST_CPU" "")
    set(UNIX "${_er_UNIX}")
    set(APPLE "${_er_APPLE}")
    dl4j_patchelf_contracts_registered(_actual REASON _actual_reason
        EXPLICIT "${_er_EXPLICIT}" HOST_OS "${_er_HOST_OS}" HOST_CPU "${_er_HOST_CPU}")
    if(NOT "${_actual}" STREQUAL "${expected}" OR
       NOT "${_actual_reason}" STREQUAL "${expected_reason}")
        message(FATAL_ERROR
            "${label}: dl4j_patchelf_contracts_registered gave '${_actual}' reason "
            "'${_actual_reason}', expected '${expected}' reason '${expected_reason}'")
    endif()
endfunction()

# --- the predicate itself ----------------------------------------------------
_expect_pinned_host("linux x86_64" TRUE Linux x86_64 "Linux/x86_64")
_expect_pinned_host("linux amd64" TRUE Linux amd64 "Linux/amd64")
_expect_pinned_host("linux AMD64" TRUE Linux AMD64 "Linux/AMD64")
_expect_pinned_host("linux aarch64" FALSE Linux aarch64 "Linux/aarch64")
_expect_pinned_host("linux arm64" FALSE Linux arm64 "Linux/arm64")
_expect_pinned_host("linux riscv64" FALSE Linux riscv64 "Linux/riscv64")
_expect_pinned_host("darwin x86_64" FALSE Darwin x86_64 "Darwin/x86_64")
_expect_pinned_host("darwin arm64" FALSE Darwin arm64 "Darwin/arm64")
_expect_pinned_host("windows AMD64" FALSE Windows AMD64 "Windows/AMD64")

# --- registration decision: nothing set --------------------------------------
unset(ENV{DL4J_ZLUDA_PATCHELF})
_expect_selection("x86_64 Linux registers" pinned ""
    HOST_OS Linux HOST_CPU x86_64)
_expect_selection("amd64 Linux registers" pinned ""
    HOST_OS Linux HOST_CPU amd64)
# Reaching the next line IS the "configure does not fail" row: an unsupported host with
# no explicit patchelf selects nothing and raises no error.
_expect_selection("aarch64 Linux without patchelf does not register" "" ""
    HOST_OS Linux HOST_CPU aarch64)
_expect_selection("darwin does not register" "" ""
    HOST_OS Darwin HOST_CPU arm64)
_expect_selection("windows does not register" "" ""
    HOST_OS Windows HOST_CPU AMD64)

# --- explicit -D patchelf ----------------------------------------------------
_expect_selection("aarch64 Linux with explicit patchelf registers"
    explicit "${_explicit_patchelf}"
    EXPLICIT "${_explicit_patchelf}" HOST_OS Linux HOST_CPU aarch64)
_expect_selection("darwin with explicit patchelf registers"
    explicit "${_explicit_patchelf}"
    EXPLICIT "${_explicit_patchelf}" HOST_OS Darwin HOST_CPU arm64)

# --- environment variable ----------------------------------------------------
set(ENV{DL4J_ZLUDA_PATCHELF} "${_env_patchelf}")
_expect_selection("aarch64 Linux with DL4J_ZLUDA_PATCHELF registers"
    environment "${_env_patchelf}"
    HOST_OS Linux HOST_CPU aarch64)
_expect_selection("environment beats the pinned asset on x86_64 Linux"
    environment "${_env_patchelf}"
    HOST_OS Linux HOST_CPU x86_64)
_expect_selection("explicit beats the environment"
    explicit "${_explicit_patchelf}"
    EXPLICIT "${_explicit_patchelf}" HOST_OS Linux HOST_CPU x86_64)
# An empty environment variable is the same as unset.
set(ENV{DL4J_ZLUDA_PATCHELF} "")
_expect_selection("empty environment variable is unset" "" ""
    HOST_OS Linux HOST_CPU aarch64)
unset(ENV{DL4J_ZLUDA_PATCHELF})

# --- R6: the registration decision (ELF host AND a patchelf source) -------------
# These rows decide registration for hosts this script may not run on: they set
# UNIX/APPLE per platform, as the Java harness does. The HOST_OS/HOST_CPU values
# come from the rows above and are passed through unchanged.
_expect_registered("R6: linux x86_64 registers" TRUE ""
    UNIX TRUE APPLE FALSE EXPLICIT "" HOST_OS Linux HOST_CPU x86_64)
_expect_registered("R6: linux aarch64 without a source does not register" FALSE "no-patchelf-source"
    UNIX TRUE APPLE FALSE EXPLICIT "" HOST_OS Linux HOST_CPU aarch64)
_expect_registered("R6: linux aarch64 + explicit registers" TRUE ""
    UNIX TRUE APPLE FALSE EXPLICIT "${_explicit_patchelf}" HOST_OS Linux HOST_CPU aarch64)
_expect_registered("R6: darwin + explicit does NOT register" FALSE "not-elf-host"
    UNIX FALSE APPLE TRUE EXPLICIT "${_explicit_patchelf}" HOST_OS Darwin HOST_CPU arm64)
_expect_registered("R6: windows + explicit does NOT register" FALSE "not-elf-host"
    UNIX FALSE APPLE FALSE EXPLICIT "${_explicit_patchelf}" HOST_OS Windows HOST_CPU AMD64)
_expect_registered("R6: darwin without a source does not register" FALSE "not-elf-host"
    UNIX FALSE APPLE TRUE EXPLICIT "" HOST_OS Darwin HOST_CPU arm64)

# --- this host, nothing named -------------------------------------------------
# The unforced path queries cmake_host_system_information(); compare with an
# independent reading of the same two values.
cmake_host_system_information(RESULT _this_os QUERY OS_NAME)
cmake_host_system_information(RESULT _this_cpu QUERY OS_PLATFORM)
if(_this_os STREQUAL "Linux" AND _this_cpu MATCHES "^(x86_64|amd64|AMD64)$")
    set(_this_expected "pinned")
else()
    set(_this_expected "")
endif()
_expect_selection("this host (${_this_os}/${_this_cpu})" "${_this_expected}" "")

# --- the resolver acts on the same decision (no download in any row) -----------
dl4j_resolve_patchelf(_resolved_explicit "${_root}/never-downloaded"
    EXPLICIT "${_explicit_patchelf}" HOST_OS Linux HOST_CPU aarch64)
if(NOT _resolved_explicit STREQUAL "${_explicit_patchelf}")
    message(FATAL_ERROR "aarch64 + explicit resolved '${_resolved_explicit}', not the explicit patchelf")
endif()
set(ENV{DL4J_ZLUDA_PATCHELF} "${_env_patchelf}")
dl4j_resolve_patchelf(_resolved_env "${_root}/never-downloaded"
    HOST_OS Linux HOST_CPU aarch64)
if(NOT _resolved_env STREQUAL "${_env_patchelf}")
    message(FATAL_ERROR "aarch64 + environment resolved '${_resolved_env}', not DL4J_ZLUDA_PATCHELF")
endif()
# A set-but-wrong explicit value fails; it does not fall through to the environment.
execute_process(
    COMMAND "${CMAKE_COMMAND}"
        "-DPATCHELF_DEPENDENCY_ROOT=${_root}/never-downloaded"
        "-DPATCHELF_EXPLICIT=${_root}/does-not-exist/patchelf"
        -P "${LIBND4J_SOURCE_DIR}/cmake/ResolvePatchelf.cmake"
    RESULT_VARIABLE _wrong_result
    OUTPUT_VARIABLE _wrong_output
    ERROR_VARIABLE _wrong_error)
if(_wrong_result EQUAL 0 OR
   NOT "${_wrong_output}${_wrong_error}" MATCHES "is not an absolute path to a file")
    message(FATAL_ERROR
        "A wrong explicit patchelf must fail without falling through "
        "(exit ${_wrong_result}):\n${_wrong_output}${_wrong_error}")
endif()
unset(ENV{DL4J_ZLUDA_PATCHELF})

# Linux aarch64, nothing set: the resolver (not the registration) fails loudly, names
# the host and the remedy, and never reaches the download.
execute_process(
    COMMAND "${CMAKE_COMMAND}"
        "-DPATCHELF_DEPENDENCY_ROOT=${_root}/never-downloaded"
        -DPATCHELF_HOST_OS=Linux -DPATCHELF_HOST_CPU=aarch64
        -P "${LIBND4J_SOURCE_DIR}/cmake/ResolvePatchelf.cmake"
    RESULT_VARIABLE _aarch64_result
    OUTPUT_VARIABLE _aarch64_output
    ERROR_VARIABLE _aarch64_error)
set(_aarch64_text "${_aarch64_output}${_aarch64_error}")
if(_aarch64_result EQUAL 0 OR
   NOT _aarch64_text MATCHES "Linux x86_64 build hosts only" OR
   NOT _aarch64_text MATCHES "Linux/aarch64" OR
   NOT _aarch64_text MATCHES "DL4J_ZLUDA_PATCHELF")
    message(FATAL_ERROR
        "The aarch64 resolver must fail naming the host and DL4J_ZLUDA_PATCHELF "
        "(exit ${_aarch64_result}):\n${_aarch64_text}")
endif()
if(EXISTS "${_root}/never-downloaded/downloads")
    message(FATAL_ERROR "The aarch64 resolver reached the download step")
endif()

file(REMOVE_RECURSE "${_root}")
message(STATUS "patchelf source-selection contract passed")
