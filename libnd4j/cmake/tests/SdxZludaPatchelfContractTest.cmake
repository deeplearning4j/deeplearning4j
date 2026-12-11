cmake_minimum_required(VERSION 3.18)

# Contract: the standalone SDX target of a Linux ZLUDA (zluda-amd) build is staged with
# the patchelf the configure resolved.
#
# Defect this guards: BuildSDX.cmake's POST_BUILD passed -DRUNTIME_POLICY=zluda-amd to
# StageSharedRuntime.cmake but no -DPATCHELF_EXECUTABLE (configure_cuda_linking() does).
# The ELF block of StageSharedRuntime.cmake then called _set_zluda_origin_runpath, which
# FATAL_ERRORs "Linux ZLUDA runtime packaging requires the patchelf executable".
#
# What runs here, with nothing mocked on the production side:
#   1. A child CMake project includes the REAL BuildSDX.cmake and calls the REAL
#      configure_sdx_triton_linking() on a fixture shared library, with SD_ZLUDA=ON and
#      ZLUDA_PATCHELF set at directory scope exactly as setup_zluda() leaves it, two
#      function calls above the call (build_sdx_library -> configure_sdx_cuda_linking ->
#      configure_sdx_triton_linking), so the function-scope reach of ZLUDA_PATCHELF is
#      part of the contract. The project only overrides add_custom_command() to record the
#      evaluated POST_BUILD argv; it does not alter it.
#   2. That recorded argv carries -DPATCHELF_EXECUTABLE=<the resolved patchelf> and
#      -DRUNTIME_POLICY=zluda-amd.
#   3. The recorded argv is then run, unchanged, against StageSharedRuntime.cmake with a
#      real DSO closure fixture and the real patchelf: it must succeed, reach
#      _set_zluda_origin_runpath, and leave a $ORIGIN RUNPATH on the primary and on a
#      staged runtime.
#   4. Negative control: the same argv without the PATCHELF_EXECUTABLE entry (the
#      pre-fix argv) must fail with the patchelf FATAL. A contract that cannot go red
#      proves nothing.
#   5. A configure with ZLUDA_PATCHELF empty on Linux must fail at configure time.
#   6. BuildSDX.cmake must not resolve patchelf itself (one resolution).

if(NOT UNIX OR APPLE)
    message(FATAL_ERROR "The SDX ZLUDA patchelf contract needs a Linux host (ELF, readelf, patchelf)")
endif()
foreach(_required_variable IN ITEMS
        LIBND4J_SOURCE_DIR TEST_BINARY_DIR TEST_CXX_COMPILER TEST_READELF TEST_PATCHELF)
    if(NOT DEFINED ${_required_variable} OR
       "${${_required_variable}}" STREQUAL "")
        message(FATAL_ERROR "${_required_variable} is required")
    endif()
endforeach()

include("${LIBND4J_SOURCE_DIR}/cmake/PatchelfResolution.cmake")
dl4j_require_patchelf("${TEST_PATCHELF}")

# --- 6. one resolution: BuildSDX.cmake only forwards the variable ------------------
file(READ "${LIBND4J_SOURCE_DIR}/cmake/BuildSDX.cmake" _build_sdx)
# The environment read is spelled in two pieces so this script itself does not add a
# second occurrence of it to the one-definition count in CmakeScriptContractTest.
string(CONCAT _environment_read "$" "ENV{DL4J_ZLUDA_PATCHELF}")
foreach(_forbidden IN ITEMS
        "dl4j_resolve_patchelf(" "dl4j_patchelf_download("
        "${_environment_read}" "file(DOWNLOAD")
    string(FIND "${_build_sdx}" "${_forbidden}" _forbidden_position)
    if(NOT _forbidden_position EQUAL -1)
        message(FATAL_ERROR
            "BuildSDX.cmake must use the patchelf setup_zluda() resolved, not resolve one "
            "itself; found '${_forbidden}'")
    endif()
endforeach()
if(_build_sdx MATCHES "find_program\\([^)]*[pP][aA][tT][cC][hH][eE][lL][fF]")
    message(FATAL_ERROR
        "BuildSDX.cmake must use the patchelf setup_zluda() resolved, not call find_program() for patchelf")
endif()
foreach(_required IN ITEMS
        [=[set(_sdx_patchelf_executable "${ZLUDA_PATCHELF}")]=]
        [=["-DPATCHELF_EXECUTABLE=${_sdx_patchelf_executable}"]=])
    string(FIND "${_build_sdx}" "${_required}" _required_position)
    if(_required_position EQUAL -1)
        message(FATAL_ERROR "BuildSDX.cmake is missing: ${_required}")
    endif()
endforeach()

set(_root "${TEST_BINARY_DIR}/sdx-zluda-patchelf-contract")
set(_runtime "${_root}/runtime")
set(_project "${_root}/project")
file(REMOVE_RECURSE "${_root}")
file(MAKE_DIRECTORY "${_runtime}" "${_project}")

# --- closure fixture: three runtimes whose file name is their SONAME ------------------
function(_sdx_fixture_dso output soname symbol)
    file(WRITE "${_root}/${symbol}.cpp" "extern \"C\" int ${symbol}() { return 1; }\n")
    execute_process(
        COMMAND "${TEST_CXX_COMPILER}" -shared -fPIC "-Wl,-soname,${soname}"
            -o "${output}" "${_root}/${symbol}.cpp"
        RESULT_VARIABLE _dso_result
        ERROR_VARIABLE _dso_error)
    if(NOT _dso_result EQUAL 0)
        message(FATAL_ERROR "Failed to compile fixture ${soname}: ${_dso_error}")
    endif()
endfunction()
_sdx_fixture_dso("${_runtime}/libnvcuda.so" libnvcuda.so dl4j_sdx_fixture_nvcuda)
_sdx_fixture_dso("${_runtime}/libamdhip64.so" libamdhip64.so dl4j_sdx_fixture_hip)
_sdx_fixture_dso("${_runtime}/libhsa-runtime64.so.1" libhsa-runtime64.so.1 dl4j_sdx_fixture_hsa)

# --- 1. the child project ---------------------------------------------------------------
# StageSharedRuntime.cmake is addressed as ${CMAKE_SOURCE_DIR}/cmake/... by the POST_BUILD.
file(CREATE_LINK "${LIBND4J_SOURCE_DIR}/cmake" "${_project}/cmake" SYMBOLIC)
set(LIBND4J_ROOT_DIR "${LIBND4J_SOURCE_DIR}")
set(RUNTIME_DIR "${_runtime}")
set(_project_cmakelists [=[
cmake_minimum_required(VERSION 3.18)
project(sdx_zluda_patchelf_contract CXX)

# Record the evaluated argv of every TARGET ... POST_BUILD command, then forward it
# unchanged. This is the only thing the fixture overrides.
function(add_custom_command)
    if("${ARGV0}" STREQUAL "TARGET")
        file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/post-build-${ARGV1}.txt"
            CONTENT "$<JOIN:${ARGN},\n>\n")
    endif()
    _add_custom_command(${ARGV})
endfunction()

set(SD_ZLUDA ON)
include("@LIBND4J_ROOT_DIR@/cmake/BuildSDX.cmake")

set(ZLUDA_RUNTIME_LIBRARIES "@RUNTIME_DIR@/libnvcuda.so")
set(ZLUDA_RUNTIME_ROOT "@RUNTIME_DIR@")
set(ROCM_HIP_RUNTIME_LIBRARY "@RUNTIME_DIR@/libamdhip64.so")
set(ROCM_HSA_RUNTIME_LIBRARY "@RUNTIME_DIR@/libhsa-runtime64.so.1")
set(ZLUDA_HSAKMT_REQUIRED FALSE)
# What setup_zluda() leaves at directory scope (set(ZLUDA_PATCHELF ... PARENT_SCOPE)).
set(ZLUDA_PATCHELF "${FIXTURE_ZLUDA_PATCHELF}")

file(WRITE "${CMAKE_BINARY_DIR}/sdxfake.cpp" "extern \"C\" int sdxfake() { return 0; }\n")
add_library(sdxfake SHARED "${CMAKE_BINARY_DIR}/sdxfake.cpp")

function(sdx_scope_inner)
    configure_sdx_triton_linking(sdxfake)
endfunction()
function(sdx_scope_outer)
    sdx_scope_inner()
endfunction()
sdx_scope_outer()
]=])
string(CONFIGURE "${_project_cmakelists}" _configured_project_cmakelists @ONLY)
file(WRITE "${_project}/CMakeLists.txt" "${_configured_project_cmakelists}")

function(_sdx_configure build_dir patchelf out_result out_text)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -S "${_project}" -B "${build_dir}"
            "-DCMAKE_CXX_COMPILER=${TEST_CXX_COMPILER}"
            "-DCMAKE_READELF=${TEST_READELF}"
            "-DFIXTURE_ZLUDA_PATCHELF=${patchelf}"
        RESULT_VARIABLE _configure_result
        OUTPUT_VARIABLE _configure_out
        ERROR_VARIABLE _configure_err)
    set(${out_result} "${_configure_result}" PARENT_SCOPE)
    set(${out_text} "${_configure_out}${_configure_err}" PARENT_SCOPE)
endfunction()

set(_build "${_root}/build")
_sdx_configure("${_build}" "${TEST_PATCHELF}" _configure_result _configure_text)
if(NOT _configure_result EQUAL 0)
    message(FATAL_ERROR
        "SDX ZLUDA fixture configure failed (exit ${_configure_result}):\n${_configure_text}")
endif()

# --- 2. the recorded POST_BUILD argv ----------------------------------------------------
set(_argv_file "${_build}/post-build-sdxfake.txt")
if(NOT EXISTS "${_argv_file}")
    message(FATAL_ERROR
        "configure_sdx_triton_linking() recorded no POST_BUILD command:\n${_configure_text}")
endif()
file(STRINGS "${_argv_file}" _argv_lines)
set(_stage_args "")
set(_stage_args_without_patchelf "")
set(_primary_runtime "")
foreach(_line IN LISTS _argv_lines)
    if(_line MATCHES "^-[DP]")
        list(APPEND _stage_args "${_line}")
        if(NOT _line MATCHES "^-DPATCHELF_EXECUTABLE=")
            list(APPEND _stage_args_without_patchelf "${_line}")
        endif()
    endif()
    if(_line MATCHES "^-DPRIMARY_RUNTIME=(.+)$")
        set(_primary_runtime "${CMAKE_MATCH_1}")
    endif()
    if(_line MATCHES "^-DOUTPUT_DIR=(.+)$")
        set(_output_dir "${CMAKE_MATCH_1}")
    endif()
endforeach()
list(FIND _stage_args "-DRUNTIME_POLICY=zluda-amd" _policy_index)
if(_policy_index EQUAL -1)
    message(FATAL_ERROR "SDX POST_BUILD did not select the zluda-amd policy:\n${_argv_lines}")
endif()
list(FIND _stage_args "-DPATCHELF_EXECUTABLE=${TEST_PATCHELF}" _patchelf_index)
if(_patchelf_index EQUAL -1)
    message(FATAL_ERROR
        "SDX POST_BUILD does not pass the patchelf setup_zluda() resolved "
        "(expected -DPATCHELF_EXECUTABLE=${TEST_PATCHELF}), so StageSharedRuntime.cmake's "
        "ELF block would FATAL in _set_zluda_origin_runpath:\n${_argv_lines}")
endif()
if("${_primary_runtime}" STREQUAL "" OR "${_output_dir}" STREQUAL "")
    message(FATAL_ERROR "SDX POST_BUILD argv lacks PRIMARY_RUNTIME/OUTPUT_DIR:\n${_argv_lines}")
endif()

# --- 3. run that argv through StageSharedRuntime.cmake --------------------------------
# The primary links libnvcuda (a GPU-family DT_NEEDED the closure must provide).
file(MAKE_DIRECTORY "${_output_dir}")
file(WRITE "${_root}/primary.cpp" "extern \"C\" int sdxfake() { return 0; }\n")
execute_process(
    COMMAND "${TEST_CXX_COMPILER}" -shared -fPIC -Wl,-soname,libsdxfake.so
        -Wl,--no-as-needed "-L${_runtime}" -lnvcuda
        -o "${_primary_runtime}" "${_root}/primary.cpp"
    RESULT_VARIABLE _primary_result
    ERROR_VARIABLE _primary_error)
if(NOT _primary_result EQUAL 0)
    message(FATAL_ERROR "Failed to compile the SDX primary fixture: ${_primary_error}")
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" ${_stage_args}
    RESULT_VARIABLE _stage_result
    OUTPUT_VARIABLE _stage_out
    ERROR_VARIABLE _stage_err)
set(_stage_text "${_stage_out}${_stage_err}")
if(NOT _stage_result EQUAL 0)
    message(FATAL_ERROR
        "Staging the SDX argv failed (exit ${_stage_result}); the patchelf was passed but "
        "the zluda-amd ELF block did not complete:\n${_stage_text}")
endif()
if(NOT _stage_text MATCHES "Set self-contained ZLUDA RUNPATH: ")
    message(FATAL_ERROR
        "The zluda-amd ELF block never reached _set_zluda_origin_runpath:\n${_stage_text}")
endif()
foreach(_edited IN ITEMS "${_primary_runtime}" "${_output_dir}/libnvcuda.so")
    execute_process(
        COMMAND "${TEST_PATCHELF}" --print-rpath "${_edited}"
        RESULT_VARIABLE _rpath_result
        OUTPUT_VARIABLE _rpath_value
        ERROR_VARIABLE _rpath_error)
    string(STRIP "${_rpath_value}" _rpath_value)
    if(NOT _rpath_result EQUAL 0 OR NOT _rpath_value STREQUAL "$ORIGIN")
        message(FATAL_ERROR
            "'${_edited}' RUNPATH is '${_rpath_value}', expected exactly $ORIGIN (${_rpath_error})")
    endif()
endforeach()

# --- 4. negative control: the pre-fix argv (no PATCHELF_EXECUTABLE) ---------------------
execute_process(
    COMMAND "${CMAKE_COMMAND}" ${_stage_args_without_patchelf}
    RESULT_VARIABLE _prefix_result
    OUTPUT_VARIABLE _prefix_out
    ERROR_VARIABLE _prefix_err)
if(_prefix_result EQUAL 0 OR
   NOT "${_prefix_out}${_prefix_err}" MATCHES
       "Linux ZLUDA runtime packaging requires the patchelf executable")
    message(FATAL_ERROR
        "The pre-fix SDX argv (no PATCHELF_EXECUTABLE) must fail with the patchelf FATAL, "
        "otherwise this contract cannot detect the defect (exit ${_prefix_result}):\n"
        "${_prefix_out}${_prefix_err}")
endif()

# --- 5. no patchelf resolved: the configure fails, not the build --------------------------
_sdx_configure("${_root}/build-without-patchelf" "" _missing_result _missing_text)
if(_missing_result EQUAL 0 OR
   NOT _missing_text MATCHES "Linux ZLUDA SDX packaging requires patchelf")
    message(FATAL_ERROR
        "An empty ZLUDA_PATCHELF must fail the SDX configure (exit ${_missing_result}):\n"
        "${_missing_text}")
endif()

file(REMOVE_RECURSE "${_root}")
message(STATUS "SDX ZLUDA patchelf contract passed")
