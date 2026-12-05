# GeneratedChunkPruning.cmake
# ----------------------------------------------------------------------------
# Generated-source directories under CMAKE_BINARY_DIR are filled by
# write_file_if_changed() / configure_file(), which only ever add or update
# files. When a later configure produces a smaller layout (fewer chunks, a
# narrower type range, a lower split index) the files of the old layout stay on
# disk. They are not in the source manifest, so the compiler never sees them,
# but they are visible to directory globs (ExtractInstantiations.cmake) and,
# once compiled, to the `find CMakeFiles/<target>.dir -name '*.o'` link step
# (PartialLinking.cmake, SD_GCC_FUNCTRACE + SD_CUDA).
#
# sd_prune_orphaned_generated_files() deletes exactly the files that
#   1. live directly in DIRECTORY, which must be inside the build tree,
#   2. have a name matching PATTERN, a fully anchored regex built by one of the
#      sd_*_pattern() builders below for ONE generator call, and
#   3. are not in KEEP, the files that same call has just produced.
# Every KEEP file must match PATTERN, so a pattern that does not describe the
# generator's real output fails the configure instead of silently pruning.
# Objects (<file>.o, .o.d, .obj under CMakeFiles/*.dir) of a pruned file are
# removed with it.

include_guard(GLOBAL)

# Escape CMake-regex metacharacters so a generator name is matched literally.
function(sd_regex_escape out_var text)
    string(REGEX REPLACE "([][+.*()^$|?\\\\])" "\\\\\\1" _escaped "${text}")
    set(${out_var} "${_escaped}" PARENT_SCOPE)
endfunction()

# <template>_direct_<n|final>.<ext>
# Owner: create_direct_instantiation_file_impl (TemplateProcessing.cmake).
function(sd_direct_chunk_pattern out_var template_name extension)
    sd_regex_escape(_name "${template_name}")
    string(REGEX REPLACE "^\\." "" _ext "${extension}")
    sd_regex_escape(_ext "${_ext}")
    set(${out_var} "^${_name}_direct_(final|[0-9]+)\\.${_ext}$" PARENT_SCOPE)
endfunction()

# <stem>_<n>.<ext>
# Owners: genCompilation (TemplateProcessing.cmake), split_heavy_op
# (SplitHeavyInstantiations.cmake).
function(sd_indexed_unit_pattern out_var stem extension)
    sd_regex_escape(_name "${stem}")
    string(REGEX REPLACE "^\\." "" _ext "${extension}")
    sd_regex_escape(_ext "${_ext}")
    set(${out_var} "^${_name}_[0-9]+\\.${_ext}$" PARENT_SCOPE)
endfunction()

# sd_prune_orphaned_generated_files(
#     DIRECTORY <dir> PATTERN <anchored-regex> [KEEP <file>...]
#     [BINARY_ROOT <root>] [REMOVED_VAR <var>])
function(sd_prune_orphaned_generated_files)
    cmake_parse_arguments(PARSE_ARGV 0 _prune ""
        "DIRECTORY;PATTERN;BINARY_ROOT;REMOVED_VAR" "KEEP")

    if("${_prune_DIRECTORY}" STREQUAL "" OR "${_prune_PATTERN}" STREQUAL "")
        message(FATAL_ERROR
            "sd_prune_orphaned_generated_files: DIRECTORY and PATTERN are required")
    endif()
    if(NOT "${_prune_PATTERN}" MATCHES "^\\^.*\\$$")
        message(FATAL_ERROR
            "sd_prune_orphaned_generated_files: PATTERN must start with ^ and end with $: ${_prune_PATTERN}")
    endif()

    if("${_prune_BINARY_ROOT}" STREQUAL "")
        set(_prune_BINARY_ROOT "${CMAKE_BINARY_DIR}")
    endif()
    get_filename_component(_root "${_prune_BINARY_ROOT}" ABSOLUTE)
    get_filename_component(_dir "${_prune_DIRECTORY}" ABSOLUTE)
    string(FIND "${_dir}/" "${_root}/" _inside)
    if(NOT _inside EQUAL 0 OR "${_dir}" STREQUAL "${_root}")
        message(FATAL_ERROR
            "sd_prune_orphaned_generated_files: ${_dir} is not a directory inside ${_root}")
    endif()

    set(_kept_names "")
    foreach(_kept IN LISTS _prune_KEEP)
        get_filename_component(_kept_dir "${_kept}" DIRECTORY)
        get_filename_component(_kept_dir "${_kept_dir}" ABSOLUTE)
        get_filename_component(_kept_name "${_kept}" NAME)
        if(NOT "${_kept_dir}" STREQUAL "${_dir}")
            message(FATAL_ERROR
                "sd_prune_orphaned_generated_files: KEEP entry ${_kept} is outside ${_dir}")
        endif()
        if(NOT "${_kept_name}" MATCHES "${_prune_PATTERN}")
            message(FATAL_ERROR
                "sd_prune_orphaned_generated_files: KEEP entry ${_kept_name} does not match ${_prune_PATTERN}")
        endif()
        list(APPEND _kept_names "${_kept_name}")
    endforeach()

    file(GLOB _candidates LIST_DIRECTORIES false RELATIVE "${_dir}" "${_dir}/*")
    set(_removed "")
    foreach(_name IN LISTS _candidates)
        if(NOT "${_name}" MATCHES "${_prune_PATTERN}")
            continue()
        endif()
        list(FIND _kept_names "${_name}" _kept_index)
        if(NOT _kept_index EQUAL -1)
            continue()
        endif()
        file(REMOVE "${_dir}/${_name}")
        file(RELATIVE_PATH _rel "${_root}" "${_dir}/${_name}")
        file(GLOB _objects
            "${_root}/CMakeFiles/*.dir/${_rel}.o"
            "${_root}/CMakeFiles/*.dir/${_rel}.o.d"
            "${_root}/CMakeFiles/*.dir/${_rel}.obj")
        if(_objects)
            file(REMOVE ${_objects})
        endif()
        list(APPEND _removed "${_name}")
    endforeach()

    list(LENGTH _removed _removed_count)
    if(_removed_count GREATER 0)
        set(_shown "${_removed}")
        if(_removed_count GREATER 8)
            list(SUBLIST _removed 0 8 _shown)
        endif()
        list(JOIN _shown ", " _shown_text)
        message(STATUS
            "Pruned ${_removed_count} orphaned generated file(s) from ${_dir}: ${_shown_text}")
    endif()
    if(NOT "${_prune_REMOVED_VAR}" STREQUAL "")
        set(${_prune_REMOVED_VAR} "${_removed}" PARENT_SCOPE)
    endif()
endfunction()
