# Contract: partial linking (PartialLinking.cmake, SD_GCC_FUNCTRACE + SD_CUDA)
# links exactly the OBJECT library's own objects, the same set the normal link
# (add_library(<lib> SHARED $<TARGET_OBJECTS:<object library>>)) uses.
#
# It configures a tiny fixture project that calls
# sd_create_library_with_partial_linking() for an OBJECT library, builds the
# objects, plants stray objects (one directly in, one nested below, the object
# library's CMakeFiles/<name>.dir) that belong to no source of the target, then
# builds the partially linked library next to a normally linked one. The stray
# symbols must be absent from both libraries and the two libraries must export
# the same set of fixture symbols.
#
# Linux only: the generated link script is bash and the output is an ELF DSO.
# The platform-tests harness (CmakeScriptContractTest) runs it on Linux hosts.
foreach(_required_variable IN ITEMS
        LIBND4J_SOURCE_DIR TEST_BINARY_DIR TEST_CXX_COMPILER TEST_READELF)
    if(NOT DEFINED ${_required_variable} OR
       "${${_required_variable}}" STREQUAL "")
        message(FATAL_ERROR "${_required_variable} is required")
    endif()
endforeach()

if(NOT CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR
        "The partial-linking contract needs a Linux host (bash link script, ELF output)")
endif()
if(NOT EXISTS "/bin/bash")
    message(FATAL_ERROR
        "The generated partial-linking script has a /bin/bash shebang and /bin/bash does not exist")
endif()

set(_root "${TEST_BINARY_DIR}/partial-linking-object-list-contract")
set(_src "${_root}/fixture")
set(_build "${_root}/build")
file(REMOVE_RECURSE "${_root}")
file(MAKE_DIRECTORY "${_src}" "${_build}")

# The two real objects of the target.
file(WRITE "${_src}/own_a.cpp"
    "extern \"C\" int pl_contract_own_a() { return 1; }\n")
file(WRITE "${_src}/own_b.cpp"
    "extern \"C\" int pl_contract_own_b() { return 2; }\n")
# Sources of the stray objects. They are NOT listed in the fixture's CMakeLists.
file(WRITE "${_src}/stray_top.cpp"
    "extern \"C\" int pl_contract_stray_top() { return 3; }\n")
file(WRITE "${_src}/stray_nested.cpp"
    "extern \"C\" int pl_contract_stray_nested() { return 4; }\n")

file(WRITE "${_src}/CMakeLists.txt"
"cmake_minimum_required(VERSION 3.19)
project(partial_linking_object_list_contract LANGUAGES CXX)
include(\"${LIBND4J_SOURCE_DIR}/cmake/PartialLinking.cmake\")
add_library(pl_objects OBJECT own_a.cpp own_b.cpp)
set_target_properties(pl_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
sd_create_library_with_partial_linking(pl_main pl_objects)
add_library(pl_normal SHARED $<TARGET_OBJECTS:pl_objects>)
")

function(_run description)
    execute_process(
        COMMAND ${ARGN}
        RESULT_VARIABLE _result
        OUTPUT_VARIABLE _output
        ERROR_VARIABLE _error
        TIMEOUT 600)
    if(NOT _result EQUAL 0)
        message(FATAL_ERROR
            "${description} failed (${_result}):\n${_output}\n${_error}")
    endif()
    set(_last_output "${_output}${_error}" PARENT_SCOPE)
endfunction()

# SD_LINKER=bfd keeps the contract independent of which fast linkers the host
# has: the link script falls back to the default linker when ld.bfd is absent.
_run("Fixture configure"
    "${CMAKE_COMMAND}" -S "${_src}" -B "${_build}"
    "-DCMAKE_CXX_COMPILER=${TEST_CXX_COMPILER}"
    -DCMAKE_BUILD_TYPE=Release -DSD_LINKER=bfd)

# 1. Compile only the object library, so its directory exists and holds the
#    real objects, but nothing has been linked yet.
_run("Fixture object build"
    "${CMAKE_COMMAND}" --build "${_build}" --target pl_objects)

set(_object_dir "${_build}/CMakeFiles/pl_objects.dir")
file(GLOB_RECURSE _own_objects "${_object_dir}/*own_a*.o" "${_object_dir}/*own_b*.o")
list(LENGTH _own_objects _own_count)
if(NOT _own_count EQUAL 2)
    message(FATAL_ERROR
        "Fixture object layout changed: expected the two real objects below "
        "${_object_dir}, found: ${_own_objects}. Update this contract.")
endif()

# 2. Plant the strays: directly in the object directory and nested below it.
file(MAKE_DIRECTORY "${_object_dir}/nested")
_run("Stray object compile (top level)"
    "${TEST_CXX_COMPILER}" -fPIC -c "${_src}/stray_top.cpp"
    -o "${_object_dir}/stray_top.cpp.o")
_run("Stray object compile (nested)"
    "${TEST_CXX_COMPILER}" -fPIC -c "${_src}/stray_nested.cpp"
    -o "${_object_dir}/nested/stray_nested.cpp.o")

# 3. Link both libraries (the default target builds pl_main_final and pl_normal).
_run("Fixture link" "${CMAKE_COMMAND}" --build "${_build}")

function(_exported_fixture_symbols out_var library)
    if(NOT EXISTS "${library}")
        message(FATAL_ERROR "Fixture library was not produced: ${library}")
    endif()
    execute_process(
        COMMAND "${TEST_READELF}" -W --dyn-syms "${library}"
        RESULT_VARIABLE _result
        OUTPUT_VARIABLE _output
        ERROR_VARIABLE _error)
    if(NOT _result EQUAL 0)
        message(FATAL_ERROR "readelf failed on ${library}: ${_error}")
    endif()
    string(REGEX MATCHALL "pl_contract_[a-z_]+" _symbols "${_output}")
    list(REMOVE_DUPLICATES _symbols)
    list(SORT _symbols)
    set(${out_var} "${_symbols}" PARENT_SCOPE)
endfunction()

_exported_fixture_symbols(_partial_symbols "${_build}/libpl_main.so")
_exported_fixture_symbols(_normal_symbols "${_build}/libpl_normal.so")

foreach(_stray IN ITEMS pl_contract_stray_top pl_contract_stray_nested)
    list(FIND _partial_symbols "${_stray}" _partial_stray_index)
    if(NOT _partial_stray_index EQUAL -1)
        message(FATAL_ERROR
            "Partial linking linked a stray object that is not part of the "
            "object library: '${_stray}' is exported by libpl_main.so "
            "(${_partial_symbols})")
    endif()
    list(FIND _normal_symbols "${_stray}" _normal_stray_index)
    if(NOT _normal_stray_index EQUAL -1)
        message(FATAL_ERROR
            "The normal link picked up a stray object: '${_stray}' "
            "(${_normal_symbols})")
    endif()
endforeach()

set(_expected_symbols pl_contract_own_a pl_contract_own_b)
if(NOT "${_partial_symbols}" STREQUAL "${_expected_symbols}")
    message(FATAL_ERROR
        "Partial link exports ${_partial_symbols}, expected ${_expected_symbols}")
endif()
if(NOT "${_partial_symbols}" STREQUAL "${_normal_symbols}")
    message(FATAL_ERROR
        "Partial link and normal link disagree: partial=${_partial_symbols} "
        "normal=${_normal_symbols}")
endif()

file(REMOVE_RECURSE "${_root}")
message(STATUS "Partial linking links only the object library's own objects")
