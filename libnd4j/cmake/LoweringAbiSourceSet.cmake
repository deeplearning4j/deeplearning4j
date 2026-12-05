# cmake/LoweringAbiSourceSet.cmake  (ADR-0115, INC-e19c86da9f8a)
#
# The shared lowering-ABI engine: resolves a consumer's hashed set from its data file and wires the digest
# into the build graph. Consumers are rows of cmake/LoweringAbiConsumers.cmake; nothing here names one.
# Shared by MainBuildFlow.cmake (configure), cmake/CheckLoweringAbiClosure.cmake (-P) and
# cmake/GenerateLoweringAbi.cmake (-P), so the digest and the closure check can never see two different sets.
#
# Data files use the neutral schema SD_LOWERING_* (ROOTS, FILES, GLOB_DIRS_RECURSIVE, GLOB_DIRS_FLAT,
# EXTENSIONS, INCLUDE_ROOTS, EXTERNAL_PREFIXES, VENDORED_PREFIXES, TYPE_MACRO_SOURCES, UNHASHED_ALLOWLIST,
# GENERATED_HEADERS, CONSTANT_GATES, VALUE_HASHED_NAMES, GENERATOR_SCRIPTS, RECORDED_CMAKE_VARIABLES,
# GENERATOR_MESSAGE_ONLY_VARIABLES, EXTERNAL_HAS_NAMES, VARIABLE_GATE, VARIABLE_GATE_FORM). Each data file is
# included in function scope, so two consumers never see each other's values.

include("${CMAKE_CURRENT_LIST_DIR}/LoweringAbiConsumers.cmake")
# The engine's own directory, captured at include time (CMAKE_CURRENT_FUNCTION_LIST_DIR needs CMake 3.17).
set(SD_LOWERING_ABI_ENGINE_DIR "${CMAKE_CURRENT_LIST_DIR}")

# sd_lowering_abi_field(<consumer> <FIELD> <out_var>): one field of one table row. Fails on an unknown
# consumer or an unset field (no defaults: every row states every field).
function(sd_lowering_abi_field consumer field out_var)
    if(NOT consumer IN_LIST SD_LOWERING_ABI_CONSUMERS)
        message(FATAL_ERROR "Lowering ABI: unknown consumer '${consumer}' (rows: ${SD_LOWERING_ABI_CONSUMERS})")
    endif()
    if(NOT DEFINED SD_LOWERING_ABI_${consumer}_${field})
        message(FATAL_ERROR "Lowering ABI: consumer '${consumer}' row has no ${field} field")
    endif()
    set(${out_var} "${SD_LOWERING_ABI_${consumer}_${field}}" PARENT_SCOPE)
endfunction()

# sd_lowering_resolve(<source_root> <data_file> <out_var>)
#   <out_var>: sorted, de-duplicated list of paths relative to <source_root>.
#   Fails if an explicit file is missing or a glob directory matches no file.
function(sd_lowering_resolve source_root data_file out_var)
    if(NOT EXISTS "${data_file}")
        message(FATAL_ERROR "Lowering ABI: data file is missing: ${data_file}")
    endif()
    include("${data_file}")

    set(_configure_depends "")
    if(NOT CMAKE_SCRIPT_MODE_FILE)
        set(_configure_depends CONFIGURE_DEPENDS)
    endif()

    set(_hashed "")
    foreach(_file IN LISTS SD_LOWERING_FILES)
        if(NOT EXISTS "${source_root}/${_file}")
            message(FATAL_ERROR "Lowering ABI (${data_file}): listed file is missing: ${_file}")
        endif()
        list(APPEND _hashed "${_file}")
    endforeach()

    foreach(_mode RECURSIVE FLAT)
        foreach(_dir IN LISTS SD_LOWERING_GLOB_DIRS_${_mode})
            set(_patterns "")
            foreach(_ext IN LISTS SD_LOWERING_EXTENSIONS)
                list(APPEND _patterns "${source_root}/${_dir}/*.${_ext}")
            endforeach()
            if(_mode STREQUAL "RECURSIVE")
                file(GLOB_RECURSE _found RELATIVE "${source_root}" ${_configure_depends} ${_patterns})
            else()
                file(GLOB _found RELATIVE "${source_root}" ${_configure_depends} ${_patterns})
            endif()
            if(NOT _found)
                message(FATAL_ERROR "Lowering ABI (${data_file}): glob directory matches no file: ${_dir}")
            endif()
            list(APPEND _hashed ${_found})
        endforeach()
    endforeach()

    list(REMOVE_DUPLICATES _hashed)
    list(SORT _hashed)
    set(${out_var} "${_hashed}" PARENT_SCOPE)
endfunction()

# sd_lowering_type_universe(<source_root> <data_file> <out_var>)
#   Every HAS_<type> name the type-availability producers can emit, read from the literal tokens of
#   SD_LOWERING_TYPE_MACRO_SOURCES; sorted. Shared by the closure check (admission) and the configure-time
#   config-file writer (one recorded HAS_X=0/1 line per universe name). Empty when the data file lists none.
function(sd_lowering_type_universe source_root data_file out_var)
    include("${data_file}")
    set(_universe "")
    foreach(_type_source IN LISTS SD_LOWERING_TYPE_MACRO_SOURCES)
        if(NOT EXISTS "${source_root}/${_type_source}")
            message(FATAL_ERROR "Lowering ABI (${data_file}): type-macro source is missing: ${_type_source}")
        endif()
        file(READ "${source_root}/${_type_source}" _type_text)
        string(REGEX MATCHALL "HAS_[A-Z0-9_]+[A-Z0-9]" _type_names "${_type_text}")
        list(APPEND _universe ${_type_names})
    endforeach()
    list(REMOVE_DUPLICATES _universe)
    list(SORT _universe)
    set(${out_var} "${_universe}" PARENT_SCOPE)
endfunction()

# sd_lowering_write_list(<file> <list...>): one path per line, rewritten only on change so a
# CONFIGURE_DEPENDS re-glob with an unchanged set does not re-run the digest.
function(sd_lowering_write_list list_file)
    string(REPLACE ";" "\n" _content "${ARGN}")
    string(APPEND _content "\n")
    set(_existing "")
    if(EXISTS "${list_file}")
        file(READ "${list_file}" _existing)
    endif()
    if(NOT _existing STREQUAL _content)
        file(WRITE "${list_file}" "${_content}")
    endif()
endfunction()

# sd_lowering_add_abi_command(<consumer> <source_root> <binary_dir> <config_content> <target_name> <relative_sources...>)
#   The ONE place a consumer's digest is wired into the build graph (MainBuildFlow.cmake and the build-graph
#   fixture of VulkanLoweringAbiScriptContractTest both call it, so the fixture proves the production wiring):
#   - <binary_dir>/<stem>_sources.txt (write-if-different, configure time);
#   - <binary_dir>/<stem>_config.txt via file(GENERATE) (generate time, so $<TARGET_PROPERTY> genexes in
#     <config_content> see final per-target definitions; rewritten only when its content changes);
#   - the custom command producing <binary_dir>/include/<stem>_abi.h, which DEPENDS on the engine, the
#     consumer table, both files and every hashed source, so a changed input re-runs the digest;
#   - custom target <target_name> that depends on the header.
function(sd_lowering_add_abi_command consumer source_root binary_dir config_content target_name)
    sd_lowering_abi_field("${consumer}" FILE_STEM _stem)
    sd_lowering_abi_field("${consumer}" LABEL _label)
    set(_sources_file "${binary_dir}/${_stem}_sources.txt")
    sd_lowering_write_list("${_sources_file}" ${ARGN})
    set(_config_file "${binary_dir}/${_stem}_config.txt")
    file(GENERATE OUTPUT "${_config_file}" CONTENT "${config_content}")
    set(_engine_dir "${SD_LOWERING_ABI_ENGINE_DIR}")
    set(_dependencies "${_engine_dir}/GenerateLoweringAbi.cmake" "${_engine_dir}/LoweringAbiConsumers.cmake"
        "${_sources_file}" "${_config_file}")
    foreach(_relative IN LISTS ARGN)
        list(APPEND _dependencies "${source_root}/${_relative}")
    endforeach()
    set(_abi_file "${binary_dir}/include/${_stem}_abi.h")
    file(MAKE_DIRECTORY "${binary_dir}/include")
    add_custom_command(
        OUTPUT "${_abi_file}"
        COMMAND ${CMAKE_COMMAND}
            "-DCONSUMER=${consumer}"
            "-DOUT_FILE=${_abi_file}"
            "-DSOURCE_ROOT=${source_root}"
            "-DLOWERING_SOURCES_FILE=${_sources_file}"
            "-DLOWERING_CONFIG_FILE=${_config_file}"
            -P "${_engine_dir}/GenerateLoweringAbi.cmake"
        DEPENDS ${_dependencies}
        COMMENT "Hashing ${_label} lowering inputs (${_stem}_abi.h)"
        VERBATIM)
    add_custom_target(${target_name} DEPENDS "${_abi_file}")
endfunction()

# sd_lowering_configure_consumer(<consumer> <object_target> <main_target> <extra_config>)
#   The whole configure-time wiring of one consumer (MainBuildFlow.cmake calls it once per row):
#   1. resolves the row's hashed set and runs CheckLoweringAbiClosure.cmake (configure fails on a violation);
#   2. builds the lowering configuration: the EFFECTIVE value of every name the closure may reference, one
#      canonical line each. Every universe name is explicit (HAS_X=0|1): a disabled type is a recorded 0, never
#      absent.
#        effective(HAS_X) = TYPE_DEFINES (config.h) OR directory COMPILE_DEFINITIONS OR <object_target>'s
#                           COMPILE_DEFINITIONS ($<TARGET_PROPERTY>, transitive usage requirements included)
#      then <extra_config> (consumer-specific canonical lines, e.g. the Triton toolchain identity);
#   3. wires generate_<stem>_abi into the build graph and gives both targets the generated include dir.
#   Must be called from the libnd4j source directory (CMAKE_CURRENT_SOURCE_DIR is the source root).
function(sd_lowering_configure_consumer consumer object_target main_target extra_config)
    sd_lowering_abi_field("${consumer}" LABEL _label)
    sd_lowering_abi_field("${consumer}" DATA_FILE _data_rel)
    sd_lowering_abi_field("${consumer}" FILE_STEM _stem)
    set(_source_root "${CMAKE_CURRENT_SOURCE_DIR}")
    set(_data "${_source_root}/${_data_rel}")
    sd_lowering_resolve("${_source_root}" "${_data}" _relative_sources)
    execute_process(
        COMMAND ${CMAKE_COMMAND}
            "-DCONSUMER=${consumer}"
            "-DSOURCE_ROOT=${_source_root}"
            "-DDATA_FILE=${_data}"
            -P "${SD_LOWERING_ABI_ENGINE_DIR}/CheckLoweringAbiClosure.cmake"
        RESULT_VARIABLE _closure_result
        OUTPUT_VARIABLE _closure_output
        ERROR_VARIABLE _closure_output)
    if(NOT _closure_result EQUAL 0)
        message(FATAL_ERROR "${_closure_output}")
    endif()
    message(STATUS "${_closure_output}")

    # Written by file(GENERATE) at generate time, so the per-target compile definitions the lowering TUs
    # really compile with are final whatever order they were added in.
    sd_lowering_type_universe("${_source_root}" "${_data}" _type_universe)
    get_directory_property(_dir_defs COMPILE_DEFINITIONS)
    set(_target_defs "$<TARGET_PROPERTY:${object_target},COMPILE_DEFINITIONS>")
    set(_config "")
    foreach(_name IN LISTS _type_universe ITEMS SD_SELECTIVE_TYPES)
        set(_known 0)
        if(TYPE_DEFINES MATCHES "#define[ \t]+${_name}([ \t]+1)?\n" OR "${_name}" IN_LIST _dir_defs
           OR "${_name}=1" IN_LIST _dir_defs OR (_name STREQUAL "SD_SELECTIVE_TYPES" AND SD_SELECTIVE_TYPES))
            set(_known 1)
        endif()
        if(_known)
            string(APPEND _config "${_name}=1\n")
        else()
            string(APPEND _config
                "${_name}=$<IF:$<OR:$<IN_LIST:${_name},${_target_defs}>,$<IN_LIST:${_name}=1,${_target_defs}>>,1,0>\n")
        endif()
    endforeach()
    # DEFAULT_ENGINE is a directory compile definition (MainBuildFlow.cmake setup of the main targets),
    # recorded verbatim.
    set(_default_engine "")
    foreach(_def IN LISTS _dir_defs)
        if(_def MATCHES "^DEFAULT_ENGINE=(.*)$")
            set(_default_engine "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    if(_default_engine STREQUAL "")
        message(FATAL_ERROR "${_label} lowering ABI: DEFAULT_ENGINE is not a directory compile definition")
    endif()
    string(APPEND _config "DEFAULT_ENGINE=${_default_engine}\n")
    # Every other SD_LOWERING_VALUE_HASHED_NAMES entry is a #cmakedefine01 name of include/config.h.in: its
    # resolved 0|1, read from the CMake variable configure_file reads. Data-driven, so every name the closure
    # check admits as value-hashed is recorded; a name with no recording rule fails configure.
    file(STRINGS "${_source_root}/include/config.h.in" _cmakedefine01_lines REGEX "^#cmakedefine01[ \t]+")
    set(_cmakedefine01_names "")
    foreach(_line IN LISTS _cmakedefine01_lines)
        if(_line MATCHES "^#cmakedefine01[ \t]+([A-Za-z_][A-Za-z0-9_]*)")
            list(APPEND _cmakedefine01_names "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    include("${_data}")
    foreach(_name IN LISTS SD_LOWERING_VALUE_HASHED_NAMES)
        if(_name STREQUAL "SD_SELECTIVE_TYPES" OR _name STREQUAL "DEFAULT_ENGINE")
            continue()
        endif()
        if(NOT _name IN_LIST _cmakedefine01_names)
            message(FATAL_ERROR "${_label} lowering ABI: value-hashed name ${_name} is not a #cmakedefine01 name "
                "of include/config.h.in, and no other rule records its value")
        endif()
        if(${_name})
            string(APPEND _config "${_name}=1\n")
        else()
            string(APPEND _config "${_name}=0\n")
        endif()
    endforeach()
    # Inputs of the selective_rendering.h generator (SD_LOWERING_RECORDED_CMAKE_VARIABLES; the check proves
    # SelectiveRenderingCore.cmake reads no other SD_ variable except the message-only SD_ENABLE_DIAGNOSTICS).
    # SD_TYPES_LIST is recorded VERBATIM: the generator is order-sensitive (type indices follow the user order
    # and feed SD_PAIR_TYPE_i_j numbering) and case-sensitive (the type_mapping lookup runs before the TOUPPER
    # fallback). Normalizing would alias two configurations that generate different headers.
    list(JOIN SD_TYPES_LIST "," _types_list)
    string(APPEND _config "SD_TYPES_LIST=${_types_list}\n")
    string(APPEND _config "SD_TYPES_LIST_COUNT=${SD_TYPES_LIST_COUNT}\n")
    string(APPEND _config "SD_TYPE_PROFILE=${SD_TYPE_PROFILE}\n")
    # The resolved type availability record (cmake/TypeAvailability.cmake) is also an input of the generator:
    # its mode and RENDERED set drive the single-type flags and the carrier macros of selective_rendering.h.
    list(JOIN SD_TYPE_AVAIL_RENDERED "," _avail_rendered)
    string(APPEND _config "SD_TYPE_AVAIL_MODE=${SD_TYPE_AVAIL_MODE}\n")
    string(APPEND _config "SD_TYPE_AVAIL_RENDERED=${_avail_rendered}\n")
    foreach(_bool_input IN ITEMS SD_ENABLE_SEMANTIC_FILTERING SD_GCC_FUNCTRACE)
        if(${_bool_input})
            string(APPEND _config "${_bool_input}=1\n")
        else()
            string(APPEND _config "${_bool_input}=0\n")
        endif()
    endforeach()
    string(APPEND _config "${extra_config}")

    sd_lowering_add_abi_command("${consumer}" "${_source_root}" "${CMAKE_CURRENT_BINARY_DIR}"
        "${_config}" generate_${_stem}_abi ${_relative_sources})
    if(TARGET ${object_target})
        target_include_directories(${object_target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/include")
        add_dependencies(${object_target} generate_${_stem}_abi)
    endif()
    # A partially linked main target is IMPORTED (PartialLinking.cmake): it compiles nothing, so only the
    # object target above needs the include directory; the dependency still orders the link after the digest.
    get_target_property(_main_imported ${main_target} IMPORTED)
    if(NOT _main_imported)
        target_include_directories(${main_target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/include")
    endif()
    add_dependencies(${main_target} generate_${_stem}_abi)
endfunction()
