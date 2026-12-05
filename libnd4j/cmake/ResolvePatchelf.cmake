# cmake/ResolvePatchelf.cmake
#
# `cmake -P` entry that resolves patchelf through the one production path
# (PatchelfResolution.cmake) and prints the executable on a marker line:
#
#   cmake -DPATCHELF_DEPENDENCY_ROOT=<dir> [-DPATCHELF_EXPLICIT=<path>] \
#         [-DPATCHELF_HOST_OS=<os> -DPATCHELF_HOST_CPU=<cpu>] \
#         -P ResolvePatchelf.cmake
#
#   -- DL4J_PATCHELF_RESOLVED=/abs/path/to/patchelf
#
# PATCHELF_DEPENDENCY_ROOT owns downloads/ and dependencies/ (script mode has no
# meaningful CMAKE_BINARY_DIR). The order is PATCHELF_EXPLICIT, then the
# DL4J_ZLUDA_PATCHELF environment variable, then the pinned download (Linux x86_64
# build hosts only). Any failure is a FATAL_ERROR (non-zero exit); there is no PATH
# lookup and no fallback. PATCHELF_HOST_OS / PATCHELF_HOST_CPU name the build host to
# decide for (default: this host); the contract tests use them to exercise the
# non-x86_64 rows, nothing else does.
cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED PATCHELF_DEPENDENCY_ROOT OR "${PATCHELF_DEPENDENCY_ROOT}" STREQUAL "")
    message(FATAL_ERROR "PATCHELF_DEPENDENCY_ROOT is required")
endif()
foreach(_optional IN ITEMS PATCHELF_EXPLICIT PATCHELF_HOST_OS PATCHELF_HOST_CPU)
    if(NOT DEFINED ${_optional})
        set(${_optional} "")
    endif()
endforeach()

include("${CMAKE_CURRENT_LIST_DIR}/PatchelfResolution.cmake")

dl4j_resolve_patchelf(_resolved_patchelf "${PATCHELF_DEPENDENCY_ROOT}"
    EXPLICIT "${PATCHELF_EXPLICIT}"
    HOST_OS "${PATCHELF_HOST_OS}" HOST_CPU "${PATCHELF_HOST_CPU}")
message(STATUS "DL4J_PATCHELF_RESOLVED=${_resolved_patchelf}")
