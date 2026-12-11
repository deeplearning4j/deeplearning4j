# Contract: a generator that re-runs with a smaller layout leaves no orphaned
# generated files, never touches files it does not own, and the set of
# generated sources that remain is exactly the set the generator produced (the
# set that compile_commands.json is built from).
#
# Hermetic: exercises GeneratedChunkPruning.cmake, which TemplateProcessing.cmake
# and SplitHeavyInstantiations.cmake call with the same pattern builders.
foreach(_required_variable IN ITEMS LIBND4J_SOURCE_DIR TEST_BINARY_DIR)
    if(NOT DEFINED ${_required_variable} OR
       "${${_required_variable}}" STREQUAL "")
        message(FATAL_ERROR "${_required_variable} is required")
    endif()
endforeach()

include("${LIBND4J_SOURCE_DIR}/cmake/GeneratedChunkPruning.cmake")

set(_test_root "${TEST_BINARY_DIR}/generated-chunk-pruning-contract")
file(REMOVE_RECURSE "${_test_root}")
file(MAKE_DIRECTORY "${_test_root}")
# The helper confines itself to CMAKE_BINARY_DIR, exactly as in a configure.
set(CMAKE_BINARY_DIR "${_test_root}")

function(_touch path)
    get_filename_component(_parent "${path}" DIRECTORY)
    file(MAKE_DIRECTORY "${_parent}")
    file(WRITE "${path}" "// generated\n")
endfunction()

function(_assert_exists path)
    if(NOT EXISTS "${path}")
        message(FATAL_ERROR "Expected to survive pruning: ${path}")
    endif()
endfunction()

function(_assert_absent path)
    if(EXISTS "${path}")
        message(FATAL_ERROR "Orphan left behind by pruning: ${path}")
    endif()
endfunction()

function(_assert_same_list what actual expected)
    set(_actual "${actual}")
    set(_expected "${expected}")
    list(SORT _actual)
    list(SORT _expected)
    if(NOT "${_actual}" STREQUAL "${_expected}")
        message(FATAL_ERROR "${what}\n  actual:   ${_actual}\n  expected: ${_expected}")
    endif()
endfunction()

# Files in <dir> whose name matches <pattern>, as full paths.
function(_matching out_var dir pattern)
    file(GLOB _all LIST_DIRECTORIES false "${dir}/*")
    set(_hits "")
    foreach(_file IN LISTS _all)
        get_filename_component(_leaf "${_file}" NAME)
        if("${_leaf}" MATCHES "${pattern}")
            list(APPEND _hits "${_file}")
        endif()
    endforeach()
    set(${out_var} "${_hits}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# 1. Direct chunks: layout shrinks from 12 chunks + _final to 6 chunks. This is
#    the on-disk state observed for broadcast_int_instantiation_template_1.
# ---------------------------------------------------------------------------
set(_cpu "${_test_root}/cpu_instantiations")
set(_objects "${_test_root}/CMakeFiles/nd4jcpu_object.dir/cpu_instantiations")
set(_t "broadcast_int_instantiation_template_1")
foreach(_i RANGE 0 11)
    _touch("${_cpu}/${_t}_direct_${_i}.cpp")
    _touch("${_objects}/${_t}_direct_${_i}.cpp.o")
    _touch("${_objects}/${_t}_direct_${_i}.cpp.o.d")
endforeach()
_touch("${_cpu}/${_t}_direct_final.cpp")
# Files the broadcast_int_1 generator does not own and must never delete.
_touch("${_cpu}/broadcast_int_instantiation_template_10_direct_0.cpp")
_touch("${_cpu}/broadcast_int_instantiation_template_10_direct_final.cpp")
_touch("${_cpu}/${_t}_direct_0.cu")
_touch("${_cpu}/${_t}_direct_3.cpp.tmp")
_touch("${_cpu}/${_t}_direct_x.cpp")
_touch("${_cpu}/${_t}_extra_direct_0.cpp")
_touch("${_cpu}/notes.txt")

set(_keep "")
foreach(_i RANGE 0 5)
    list(APPEND _keep "${_cpu}/${_t}_direct_${_i}.cpp")
endforeach()
sd_direct_chunk_pattern(_pattern "${_t}" "cpp")
sd_prune_orphaned_generated_files(
    DIRECTORY "${_cpu}"
    PATTERN "${_pattern}"
    KEEP ${_keep}
    REMOVED_VAR _removed)

_assert_same_list("direct chunks removed"
    "${_removed}"
    "${_t}_direct_6.cpp;${_t}_direct_7.cpp;${_t}_direct_8.cpp;${_t}_direct_9.cpp;${_t}_direct_10.cpp;${_t}_direct_11.cpp;${_t}_direct_final.cpp")
foreach(_i RANGE 6 11)
    _assert_absent("${_cpu}/${_t}_direct_${_i}.cpp")
    _assert_absent("${_objects}/${_t}_direct_${_i}.cpp.o")
    _assert_absent("${_objects}/${_t}_direct_${_i}.cpp.o.d")
endforeach()
_assert_absent("${_cpu}/${_t}_direct_final.cpp")
foreach(_i RANGE 0 5)
    _assert_exists("${_cpu}/${_t}_direct_${_i}.cpp")
    _assert_exists("${_objects}/${_t}_direct_${_i}.cpp.o")
    _assert_exists("${_objects}/${_t}_direct_${_i}.cpp.o.d")
endforeach()
foreach(_survivor IN ITEMS
        broadcast_int_instantiation_template_10_direct_0.cpp
        broadcast_int_instantiation_template_10_direct_final.cpp
        ${_t}_direct_0.cu
        ${_t}_direct_3.cpp.tmp
        ${_t}_direct_x.cpp
        ${_t}_extra_direct_0.cpp
        notes.txt)
    _assert_exists("${_cpu}/${_survivor}")
endforeach()

# 0 orphans and the same source set: the remaining chunks of this template are
# exactly the files the generator wrote, i.e. exactly the manifest entries.
_matching(_remaining "${_cpu}" "${_pattern}")
_assert_same_list("remaining chunks differ from the generated set" "${_remaining}" "${_keep}")

# Idempotent: a second configure with the same layout removes nothing.
sd_prune_orphaned_generated_files(
    DIRECTORY "${_cpu}" PATTERN "${_pattern}" KEEP ${_keep} REMOVED_VAR _removed_again)
if(NOT "${_removed_again}" STREQUAL "")
    message(FATAL_ERROR "Second prune removed files: ${_removed_again}")
endif()

# A template that now emits nothing loses all of its own chunks and nothing else.
sd_prune_orphaned_generated_files(
    DIRECTORY "${_cpu}" PATTERN "${_pattern}" REMOVED_VAR _removed_all)
_matching(_remaining "${_cpu}" "${_pattern}")
if(NOT "${_remaining}" STREQUAL "")
    message(FATAL_ERROR "Empty layout left chunks behind: ${_remaining}")
endif()
_assert_exists("${_cpu}/broadcast_int_instantiation_template_10_direct_0.cpp")

# ---------------------------------------------------------------------------
# 2. genCompilation units: type range shrinks from 14 units (0..13) to 13.
# ---------------------------------------------------------------------------
set(_units "${_test_root}/compilation_units")
foreach(_i RANGE 0 13)
    _touch("${_units}/argmax_${_i}.cpp")
    _touch("${_units}/IndexReductionLoops_index0_${_i}.cpp")
endforeach()
_touch("${_units}/argmax_bool_0.cpp")
_touch("${_units}/argmax_1_0.cpp")
_touch("${_units}/argmax_0.cu")
set(_keep "")
foreach(_i RANGE 0 12)
    list(APPEND _keep "${_units}/argmax_${_i}.cpp")
endforeach()
sd_indexed_unit_pattern(_pattern "argmax" "cpp")
sd_prune_orphaned_generated_files(
    DIRECTORY "${_units}" PATTERN "${_pattern}" KEEP ${_keep} REMOVED_VAR _removed)
_assert_same_list("compilation units removed" "${_removed}" "argmax_13.cpp")
_assert_absent("${_units}/argmax_13.cpp")
foreach(_survivor IN ITEMS argmax_bool_0.cpp argmax_1_0.cpp argmax_0.cu
        IndexReductionLoops_index0_13.cpp IndexReductionLoops_index0_0.cpp)
    _assert_exists("${_units}/${_survivor}")
endforeach()
_matching(_remaining "${_units}" "${_pattern}")
_assert_same_list("remaining compilation units differ from the generated set"
    "${_remaining}" "${_keep}")

# ---------------------------------------------------------------------------
# 3. split_heavy_op units: max_idx lowered from 12 to 9 for one op only.
# ---------------------------------------------------------------------------
set(_split "${_test_root}/split_instantiations")
foreach(_i RANGE 0 12)
    _touch("${_split}/transform_strict_${_i}.cu")
    _touch("${_split}/transform_same_${_i}.cu")
endforeach()
set(_keep "")
foreach(_i RANGE 0 9)
    list(APPEND _keep "${_split}/transform_strict_${_i}.cu")
endforeach()
sd_indexed_unit_pattern(_pattern "transform_strict" ".cu")
sd_prune_orphaned_generated_files(
    DIRECTORY "${_split}" PATTERN "${_pattern}" KEEP ${_keep} REMOVED_VAR _removed)
_assert_same_list("split units removed"
    "${_removed}" "transform_strict_10.cu;transform_strict_11.cu;transform_strict_12.cu")
foreach(_i RANGE 0 12)
    _assert_exists("${_split}/transform_same_${_i}.cu")
endforeach()

# ---------------------------------------------------------------------------
# 4. Names are matched literally: '.' in a template name is not a wildcard.
# ---------------------------------------------------------------------------
set(_lit "${_test_root}/host_instantiations")
_touch("${_lit}/a.b+c_direct_0.cpp")
_touch("${_lit}/a.b+c_direct_1.cpp")
_touch("${_lit}/aXb+c_direct_1.cpp")
sd_direct_chunk_pattern(_pattern "a.b+c" "cpp")
sd_prune_orphaned_generated_files(
    DIRECTORY "${_lit}" PATTERN "${_pattern}" KEEP "${_lit}/a.b+c_direct_0.cpp"
    REMOVED_VAR _removed)
_assert_same_list("literal-name prune" "${_removed}" "a.b+c_direct_1.cpp")
_assert_exists("${_lit}/aXb+c_direct_1.cpp")

# ---------------------------------------------------------------------------
# 5. Fail-closed guards (each runs in a child cmake and must exit non-zero).
# ---------------------------------------------------------------------------
function(_expect_failure label expected_text body)
    set(_script "${_test_root}/guard-${label}.cmake")
    file(WRITE "${_script}" "include(\"${LIBND4J_SOURCE_DIR}/cmake/GeneratedChunkPruning.cmake\")\nset(CMAKE_BINARY_DIR \"${_test_root}\")\n${body}\n")
    execute_process(COMMAND "${CMAKE_COMMAND}" -P "${_script}"
        RESULT_VARIABLE _result OUTPUT_QUIET ERROR_VARIABLE _stderr)
    if(_result EQUAL 0)
        message(FATAL_ERROR "Guard '${label}' did not fail the configure")
    endif()
    string(REGEX REPLACE "[ \t\r\n]+" " " _stderr_flat "${_stderr}")
    string(FIND "${_stderr_flat}" "${expected_text}" _reason)
    if(_reason EQUAL -1)
        message(FATAL_ERROR
            "Guard '${label}' failed for the wrong reason (wanted '${expected_text}'):\n${_stderr}")
    endif()
endfunction()

_touch("${_test_root}/outside_root_victim/x_direct_0.cpp")
_expect_failure(unanchored "must start with ^ and end with $"
    "sd_prune_orphaned_generated_files(DIRECTORY \"${_cpu}\" PATTERN \"x_direct_[0-9]+\")")
_expect_failure(build-root-itself "is not a directory inside"
    "sd_prune_orphaned_generated_files(DIRECTORY \"${_test_root}\" PATTERN \"^x_direct_[0-9]+\\\\.cpp$\")")
_expect_failure(outside-build-tree "is not a directory inside"
    "sd_prune_orphaned_generated_files(DIRECTORY \"${TEST_BINARY_DIR}\" PATTERN \"^x_direct_[0-9]+\\\\.cpp$\" BINARY_ROOT \"${_test_root}/cpu_instantiations\")")
_expect_failure(keep-not-matching-pattern "does not match"
    "sd_prune_orphaned_generated_files(DIRECTORY \"${_cpu}\" PATTERN \"^x_direct_[0-9]+\\\\.cpp$\" KEEP \"${_cpu}/y_direct_0.cpp\")")
_expect_failure(keep-in-other-directory "is outside"
    "sd_prune_orphaned_generated_files(DIRECTORY \"${_cpu}\" PATTERN \"^x_direct_[0-9]+\\\\.cpp$\" KEEP \"${_units}/x_direct_0.cpp\")")
_assert_exists("${_test_root}/outside_root_victim/x_direct_0.cpp")

message(STATUS "Generated chunk pruning contract passed")
