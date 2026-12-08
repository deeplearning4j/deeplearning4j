# Stage concrete non-system shared runtimes beside a backend library.
#
# A target path may be an unversioned regular file even though its embedded
# loader name is versioned (for example libLLVM.so with SONAME
# libLLVM.so.22.0git). The classifier must carry the embedded loader name:
# that is the exact name recorded in the backend's dynamic dependencies.
#
# RUNTIME_LIBRARIES_PIPE carries every project-managed runtime path selected by
# the backend, separated by '|', which is not valid in Windows file names. An
# explicitly empty set is valid and still produces a manifest, ensuring a reused
# backend output directory cannot retain runtimes from an earlier configuration.
#
# "This packaging edits ELF files" (patchelf, RUNPATH, DT_NEEDED) is a target-platform
# question answered once by dl4j_elf_packaging_host() (ElfPackagingHost.cmake); the
# zluda-amd block below gates on it instead of restating UNIX AND NOT APPLE.
include("${CMAKE_CURRENT_LIST_DIR}/ElfPackagingHost.cmake")
if(POLICY CMP0009)
    cmake_policy(SET CMP0009 NEW)
endif()

if(DEFINED RUNTIME_LIBRARIES_FILE AND
   NOT RUNTIME_LIBRARIES_FILE STREQUAL "")
    if(NOT EXISTS "${RUNTIME_LIBRARIES_FILE}")
        message(FATAL_ERROR
            "Runtime library list file does not exist: '${RUNTIME_LIBRARIES_FILE}'")
    endif()
    file(READ "${RUNTIME_LIBRARIES_FILE}" _runtime_libraries_contents)
    string(REPLACE "\r\n" "\n" _runtime_libraries_contents
        "${_runtime_libraries_contents}")
    string(REPLACE "\n" ";" _runtime_libraries
        "${_runtime_libraries_contents}")
    set(_runtime_libraries_without_empty "")
    foreach(_runtime_library IN LISTS _runtime_libraries)
        string(STRIP "${_runtime_library}" _runtime_library)
        if(NOT _runtime_library STREQUAL "")
            list(APPEND _runtime_libraries_without_empty "${_runtime_library}")
        endif()
    endforeach()
    set(_runtime_libraries "${_runtime_libraries_without_empty}")
elseif(DEFINED RUNTIME_LIBRARIES_PIPE)
    string(REPLACE "|" ";" _runtime_libraries "${RUNTIME_LIBRARIES_PIPE}")
else()
    message(FATAL_ERROR
        "RUNTIME_LIBRARIES_PIPE or RUNTIME_LIBRARIES_FILE must be defined "
        "when staging shared runtimes")
endif()
list(REMOVE_DUPLICATES _runtime_libraries)

foreach(_runtime_library IN LISTS _runtime_libraries)
    if(NOT EXISTS "${_runtime_library}")
        message(FATAL_ERROR
            "Cannot stage shared runtime: '${_runtime_library}' does not exist")
    endif()
endforeach()

if(NOT DEFINED CXX_COMPILER OR CXX_COMPILER STREQUAL "")
    message(FATAL_ERROR
        "CXX_COMPILER is required so JavaCPP uses the same compiler as CMake")
endif()
get_filename_component(_cxx_compiler_real "${CXX_COMPILER}" REALPATH)
if(NOT EXISTS "${_cxx_compiler_real}" OR IS_DIRECTORY "${_cxx_compiler_real}")
    message(FATAL_ERROR
        "CMake C++ compiler '${CXX_COMPILER}' does not resolve to a compiler executable")
endif()

function(_shared_runtime_loader_name _out_var _library_path)
    if(WIN32)
        get_filename_component(_loader_name "${_library_path}" NAME)
    elseif(APPLE)
        if(NOT DEFINED OTOOL OR OTOOL STREQUAL "" OR NOT EXISTS "${OTOOL}")
            message(FATAL_ERROR
                "OTOOL from the active CMake toolchain is required to stage '${_library_path}'")
        endif()
        execute_process(
            COMMAND "${OTOOL}" -D "${_library_path}"
            RESULT_VARIABLE _metadata_result
            OUTPUT_VARIABLE _metadata_output
            ERROR_VARIABLE _metadata_error)
        if(NOT _metadata_result EQUAL 0)
            message(FATAL_ERROR
                "Failed to read install name from '${_library_path}': ${_metadata_error}")
        endif()
        string(REGEX MATCH "\n[ \t]*([^ \t\r\n]+)" _install_name_match "${_metadata_output}")
        if(CMAKE_MATCH_1 STREQUAL "")
            message(FATAL_ERROR
                "Shared runtime '${_library_path}' has no Mach-O install name")
        endif()
        get_filename_component(_loader_name "${CMAKE_MATCH_1}" NAME)
    else()
        if(NOT DEFINED READELF OR READELF STREQUAL "" OR NOT EXISTS "${READELF}")
            message(FATAL_ERROR
                "READELF from the active CMake toolchain is required to stage '${_library_path}'")
        endif()
        execute_process(
            COMMAND "${READELF}" -d "${_library_path}"
            RESULT_VARIABLE _metadata_result
            OUTPUT_VARIABLE _metadata_output
            ERROR_VARIABLE _metadata_error)
        if(NOT _metadata_result EQUAL 0)
            message(FATAL_ERROR
                "Failed to read SONAME from '${_library_path}': ${_metadata_error}")
        endif()
        string(REGEX MATCH "\\(SONAME\\)[^\n]*\\[([^]]+)\\]" _soname_match "${_metadata_output}")
        if(_soname_match STREQUAL "")
            # An ELF DSO is not required to declare DT_SONAME. In that case the
            # filename used by the link/load contract is its only loader name.
            # Several upstream ZLUDA CUDA-ABI replacement DSOs intentionally use
            # this form, so preserve the managed filename instead of rejecting it.
            get_filename_component(_loader_name "${_library_path}" NAME)
        else()
            set(_loader_name "${CMAKE_MATCH_1}")
        endif()
    endif()

    set(${_out_var} "${_loader_name}" PARENT_SCOPE)
endfunction()

# Best-effort loader-name inspection for files discovered under a declared
# runtime root. Development packages may expose only an unversioned linker alias
# and a concrete file whose basename differs from its SONAME. Invalid linker
# scripts and non-library files are skipped here; explicitly selected runtimes
# still use the strict helper above.
function(_try_shared_runtime_loader_name _out_var _success_var _library_path)
    set(_loader_name "")
    set(_loader_success FALSE)
    if(WIN32)
        get_filename_component(_loader_name "${_library_path}" NAME)
        set(_loader_success TRUE)
    elseif(APPLE)
        if(DEFINED OTOOL AND EXISTS "${OTOOL}")
            execute_process(
                COMMAND "${OTOOL}" -D "${_library_path}"
                RESULT_VARIABLE _metadata_result
                OUTPUT_VARIABLE _metadata_output
                ERROR_QUIET)
            if(_metadata_result EQUAL 0)
                string(REGEX MATCH "\n[ \t]*([^ \t\r\n]+)"
                    _install_name_match "${_metadata_output}")
                if(NOT CMAKE_MATCH_1 STREQUAL "")
                    get_filename_component(_loader_name
                        "${CMAKE_MATCH_1}" NAME)
                    set(_loader_success TRUE)
                endif()
            endif()
        endif()
    else()
        if(DEFINED READELF AND EXISTS "${READELF}")
            execute_process(
                COMMAND "${READELF}" -d "${_library_path}"
                RESULT_VARIABLE _metadata_result
                OUTPUT_VARIABLE _metadata_output
                ERROR_QUIET)
            if(_metadata_result EQUAL 0)
                string(REGEX MATCH
                    "\\(SONAME\\)[^\n]*\\[([^]]+)\\]"
                    _soname_match "${_metadata_output}")
                if(NOT CMAKE_MATCH_1 STREQUAL "")
                    set(_loader_name "${CMAKE_MATCH_1}")
                    set(_loader_success TRUE)
                endif()
            endif()
        endif()
    endif()
    set(${_out_var} "${_loader_name}" PARENT_SCOPE)
    set(${_success_var} "${_loader_success}" PARENT_SCOPE)
endfunction()

function(_shared_runtime_needed_names _out_var _library_path)
    if(WIN32)
        # MSVC generators do not define CMAKE_OBJDUMP. Prefer it when a
        # MinGW/LLVM toolchain supplied one, but use the matching Visual Studio
        # dumpbin executable for the normal MSVC path. dumpbin lives beside
        # cl.exe, so this remains tied to the active CMake compiler rather than
        # depending on a machine-specific PATH entry.
        set(_windows_dependency_inspector "")
        set(_windows_dependency_mode "")
        if(DEFINED OBJDUMP AND NOT OBJDUMP STREQUAL "" AND EXISTS "${OBJDUMP}")
            set(_windows_dependency_inspector "${OBJDUMP}")
            set(_windows_dependency_mode "objdump")
        else()
            get_filename_component(_cxx_compiler_dir "${CXX_COMPILER}" DIRECTORY)
            find_program(_dumpbin_executable
                NAMES dumpbin.exe dumpbin
                HINTS "${_cxx_compiler_dir}")
            if(_dumpbin_executable)
                set(_windows_dependency_inspector "${_dumpbin_executable}")
                set(_windows_dependency_mode "dumpbin")
            endif()
        endif()
        if(_windows_dependency_inspector STREQUAL "")
            message(FATAL_ERROR
                "A Windows dependency inspector is required to inspect '${_library_path}': "
                "CMAKE_OBJDUMP/OBJDUMP was not configured and dumpbin.exe was not found beside CXX_COMPILER")
        endif()
        if(_windows_dependency_mode STREQUAL "objdump")
            execute_process(
                COMMAND "${_windows_dependency_inspector}" -p "${_library_path}"
                RESULT_VARIABLE _needed_result
                OUTPUT_VARIABLE _needed_output
                ERROR_VARIABLE _needed_error)
            set(_needed_pattern "DLL Name:[ \t]*[^\r\n]+")
        else()
            execute_process(
                COMMAND "${_windows_dependency_inspector}" /DEPENDENTS "${_library_path}"
                RESULT_VARIABLE _needed_result
                OUTPUT_VARIABLE _needed_output
                ERROR_VARIABLE _needed_error)
            # dumpbin prints one DLL basename per indented line after
            # "Image has the following dependencies:". Parse only those lines
            # so the header and summary text cannot become runtime names.
            string(REPLACE "\r\n" "\n" _needed_output "${_needed_output}")
            string(REPLACE "\n" ";" _needed_lines "${_needed_output}")
            set(_needed_entries "")
            foreach(_needed_line IN LISTS _needed_lines)
                string(STRIP "${_needed_line}" _needed_line)
                if(_needed_line MATCHES "^[^ \t/\\\\]+\\\\.(dll|DLL)$")
                    list(APPEND _needed_entries "${_needed_line}")
                endif()
            endforeach()
        endif()
    elseif(APPLE)
        if(NOT DEFINED OTOOL OR OTOOL STREQUAL "" OR NOT EXISTS "${OTOOL}")
            message(FATAL_ERROR
                "OTOOL from the active CMake toolchain is required to inspect '${_library_path}'")
        endif()
        execute_process(
            COMMAND "${OTOOL}" -L "${_library_path}"
            RESULT_VARIABLE _needed_result
            OUTPUT_VARIABLE _needed_output
            ERROR_VARIABLE _needed_error)
        set(_needed_pattern "\n[ \t]*[^ \t\r\n]+")
    else()
        if(NOT DEFINED READELF OR READELF STREQUAL "" OR NOT EXISTS "${READELF}")
            message(FATAL_ERROR
                "READELF from the active CMake toolchain is required to inspect '${_library_path}'")
        endif()
        execute_process(
            COMMAND "${READELF}" -d "${_library_path}"
            RESULT_VARIABLE _needed_result
            OUTPUT_VARIABLE _needed_output
            ERROR_VARIABLE _needed_error)
        set(_needed_pattern "\\(NEEDED\\)[^\n]*\\[[^]]+\\]")
    endif()
    if(NOT _needed_result EQUAL 0)
        message(FATAL_ERROR
            "Failed to inspect runtime dependencies of '${_library_path}': ${_needed_error}")
    endif()

    if(NOT (WIN32 AND _windows_dependency_mode STREQUAL "dumpbin"))
        string(REGEX MATCHALL "${_needed_pattern}" _needed_entries "${_needed_output}")
    endif()
    set(_needed_names "")
    foreach(_needed_entry IN LISTS _needed_entries)
        if(WIN32 AND _windows_dependency_mode STREQUAL "dumpbin")
            set(_needed_name "${_needed_entry}")
        elseif(WIN32)
            string(REGEX REPLACE ".*DLL Name:[ \t]*" "" _needed_name "${_needed_entry}")
        elseif(APPLE)
            string(STRIP "${_needed_entry}" _needed_name)
            string(REGEX REPLACE "[ \t].*" "" _needed_name "${_needed_name}")
            get_filename_component(_needed_name "${_needed_name}" NAME)
        else()
            string(REGEX REPLACE ".*\\[([^]]+)\\].*" "\\1"
                _needed_name "${_needed_entry}")
        endif()
        string(STRIP "${_needed_name}" _needed_name)
        if(NOT _needed_name STREQUAL "")
            list(APPEND _needed_names "${_needed_name}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _needed_names)
    set(${_out_var} "${_needed_names}" PARENT_SCOPE)
endfunction()

function(_set_zluda_origin_runpath _library_path)
    if(NOT DEFINED PATCHELF_EXECUTABLE OR
       PATCHELF_EXECUTABLE STREQUAL "" OR
       NOT EXISTS "${PATCHELF_EXECUTABLE}")
        message(FATAL_ERROR
            "Linux ZLUDA runtime packaging requires the patchelf executable")
    endif()
    execute_process(
        COMMAND "${PATCHELF_EXECUTABLE}" --set-rpath "$ORIGIN" "${_library_path}"
        RESULT_VARIABLE _runpath_result
        ERROR_VARIABLE _runpath_error)
    if(NOT _runpath_result EQUAL 0)
        message(FATAL_ERROR
            "Failed to set the self-contained ZLUDA RUNPATH on "
            "'${_library_path}': ${_runpath_error}")
    endif()
    execute_process(
        COMMAND "${PATCHELF_EXECUTABLE}" --print-rpath "${_library_path}"
        RESULT_VARIABLE _runpath_verify_result
        OUTPUT_VARIABLE _runpath_value
        ERROR_VARIABLE _runpath_verify_error)
    string(STRIP "${_runpath_value}" _runpath_value)
    if(NOT _runpath_verify_result EQUAL 0 OR
       NOT _runpath_value STREQUAL "$ORIGIN")
        message(FATAL_ERROR
            "Self-contained ZLUDA RUNPATH verification failed for "
            "'${_library_path}': expected '$ORIGIN', found "
            "'${_runpath_value}' (${_runpath_verify_error})")
    endif()
endfunction()

# A classifier archive cannot preserve the symlink topology used by ELF
# development packages. When two alias filenames are extracted as regular
# files, dlopen treats them as independent DSOs even though their bytes and
# SONAME match. Normalize every managed dependency to the concrete library's
# loader name before packaging so the process has one runtime identity.
function(_normalize_zluda_needed_aliases _library_path)
    _shared_runtime_needed_names(_needed_names "${_library_path}")
    set(_replaced_aliases "")
    foreach(_runtime_alias_entry IN LISTS _runtime_alias_entries)
        string(REPLACE "|" ";" _runtime_alias_parts "${_runtime_alias_entry}")
        list(GET _runtime_alias_parts 0 _runtime_alias_source)
        list(GET _runtime_alias_parts 1 _runtime_alias_name)
        _shared_runtime_loader_name(_runtime_canonical_name
            "${_runtime_alias_source}")
        if(_runtime_alias_name STREQUAL _runtime_canonical_name)
            continue()
        endif()

        list(FIND _needed_names "${_runtime_alias_name}" _needed_alias_index)
        if(_needed_alias_index EQUAL -1)
            continue()
        endif()
        execute_process(
            COMMAND "${PATCHELF_EXECUTABLE}" --replace-needed
                "${_runtime_alias_name}" "${_runtime_canonical_name}"
                "${_library_path}"
            RESULT_VARIABLE _replace_needed_result
            ERROR_VARIABLE _replace_needed_error)
        if(NOT _replace_needed_result EQUAL 0)
            message(FATAL_ERROR
                "Failed to normalize ZLUDA runtime dependency "
                "'${_runtime_alias_name}' to '${_runtime_canonical_name}' in "
                "'${_library_path}': ${_replace_needed_error}")
        endif()
        list(APPEND _replaced_aliases
            "${_runtime_alias_name}|${_runtime_canonical_name}")
        list(REMOVE_ITEM _needed_names "${_runtime_alias_name}")
        list(APPEND _needed_names "${_runtime_canonical_name}")
        message(STATUS
            "Normalized ZLUDA runtime dependency: ${_runtime_alias_name} -> "
            "${_runtime_canonical_name} in ${_library_path}")
    endforeach()

    if(_replaced_aliases)
        _shared_runtime_needed_names(_normalized_needed_names "${_library_path}")
        foreach(_replaced_alias IN LISTS _replaced_aliases)
            string(REPLACE "|" ";" _replaced_alias_parts "${_replaced_alias}")
            list(GET _replaced_alias_parts 0 _replaced_alias_name)
            list(GET _replaced_alias_parts 1 _replaced_canonical_name)
            list(FIND _normalized_needed_names "${_replaced_alias_name}"
                _stale_alias_index)
            list(FIND _normalized_needed_names "${_replaced_canonical_name}"
                _canonical_needed_index)
            if(NOT _stale_alias_index EQUAL -1 OR
               _canonical_needed_index EQUAL -1)
                message(FATAL_ERROR
                    "ZLUDA runtime dependency normalization did not produce "
                    "'${_replaced_canonical_name}' without stale alias "
                    "'${_replaced_alias_name}' in '${_library_path}': "
                    "${_normalized_needed_names}")
            endif()
        endforeach()
    endif()
endfunction()

function(_is_managed_gpu_runtime_name _out_var _runtime_name)
    string(TOLOWER "${_runtime_name}" _runtime_name_lower)
    if(_runtime_name_lower MATCHES
            "^(lib)?(amd|hsa-runtime|hsakmt|miopen|roc|hip|cuda|nvcuda|cublas|cublaslt|cusparse|cufft|cudnn|nvrtc|nvjitlink|curand|nvptxcompiler).*")
        set(${_out_var} TRUE PARENT_SCOPE)
    else()
        set(${_out_var} FALSE PARENT_SCOPE)
    endif()
endfunction()

# Some backends ship a project-managed user-space driver stack rather than a
# single DSO. RUNTIME_SEARCH_ROOTS_PIPE makes that dependency closure explicit:
# only dependencies resolved below one of these roots are bundled, so ordinary
# operating-system libraries remain host-provided. This is used by ZLUDA to
# carry its version-matched ROCm/HIP/HSA/ROCt/MIOpen user-space closure
# without copying glibc or the kernel driver. The amdgpu/KFD kernel driver
# remains host-owned; HIP, HSA, and HSAKMT come from one selected ROCM_PATH.
set(_runtime_search_roots "")
if(DEFINED RUNTIME_SEARCH_ROOTS_FILE AND
   NOT RUNTIME_SEARCH_ROOTS_FILE STREQUAL "")
    if(NOT EXISTS "${RUNTIME_SEARCH_ROOTS_FILE}")
        message(FATAL_ERROR
            "Runtime search-root list file does not exist: '${RUNTIME_SEARCH_ROOTS_FILE}'")
    endif()
    file(READ "${RUNTIME_SEARCH_ROOTS_FILE}" _runtime_search_roots_contents)
    string(REPLACE "\r\n" "\n" _runtime_search_roots_contents
        "${_runtime_search_roots_contents}")
    string(REPLACE "\n" ";" _runtime_search_roots
        "${_runtime_search_roots_contents}")
    set(_runtime_search_roots_without_empty "")
    foreach(_runtime_search_root IN LISTS _runtime_search_roots)
        string(STRIP "${_runtime_search_root}" _runtime_search_root)
        if(NOT _runtime_search_root STREQUAL "")
            list(APPEND _runtime_search_roots_without_empty "${_runtime_search_root}")
        endif()
    endforeach()
    set(_runtime_search_roots "${_runtime_search_roots_without_empty}")
elseif(DEFINED RUNTIME_SEARCH_ROOTS_PIPE AND
       NOT RUNTIME_SEARCH_ROOTS_PIPE STREQUAL "")
    string(REPLACE "|" ";" _runtime_search_roots
        "${RUNTIME_SEARCH_ROOTS_PIPE}")
endif()
if(_runtime_search_roots)
    set(_normalized_runtime_search_roots "")
    foreach(_runtime_search_root IN LISTS _runtime_search_roots)
        if(NOT IS_DIRECTORY "${_runtime_search_root}")
            message(FATAL_ERROR
                "Shared-runtime search root does not exist: '${_runtime_search_root}'")
        endif()
        get_filename_component(_runtime_search_root_real
            "${_runtime_search_root}" REALPATH)
        list(APPEND _normalized_runtime_search_roots
            "${_runtime_search_root_real}")
    endforeach()
    list(REMOVE_DUPLICATES _normalized_runtime_search_roots)
    set(_runtime_search_roots "${_normalized_runtime_search_roots}")
endif()

set(_runtime_alias_entries "")
if(_runtime_search_roots)
    # Build a deterministic filename index for the permitted roots once. The
    # dependency walk below may inspect many ROCm libraries, so rescanning the
    # complete runtime tree for every DT_NEEDED entry would be unnecessarily slow.
    set(_runtime_root_files "")
    foreach(_runtime_search_root IN LISTS _runtime_search_roots)
        # Keep direct entries as spelled so ABI symlink names remain searchable.
        # The recursive index supplies transitive libraries in nested ROCm roots.
        file(GLOB _runtime_root_direct_candidates LIST_DIRECTORIES FALSE
            "${_runtime_search_root}/*")
        file(GLOB_RECURSE _runtime_root_recursive_candidates
            LIST_DIRECTORIES FALSE "${_runtime_search_root}/*")
        list(APPEND _runtime_root_files
            ${_runtime_root_direct_candidates}
            ${_runtime_root_recursive_candidates})
    endforeach()
    list(REMOVE_DUPLICATES _runtime_root_files)
    list(SORT _runtime_root_files)

    set(_runtime_queue ${_runtime_libraries})
    set(_primary_runtime_real "")
    if(DEFINED PRIMARY_RUNTIME AND NOT PRIMARY_RUNTIME STREQUAL "" AND
       EXISTS "${PRIMARY_RUNTIME}")
        get_filename_component(_primary_runtime_real
            "${PRIMARY_RUNTIME}" REALPATH)
        list(PREPEND _runtime_queue "${PRIMARY_RUNTIME}")
    endif()
    set(_runtime_inspected "")
    set(_runtime_libraries "")
    while(_runtime_queue)
        list(POP_FRONT _runtime_queue _runtime_candidate)
        get_filename_component(_runtime_candidate_real
            "${_runtime_candidate}" REALPATH)
        set(_runtime_candidate_is_primary FALSE)
        if(_primary_runtime_real AND
           _runtime_candidate_real STREQUAL _primary_runtime_real)
            set(_runtime_candidate_is_primary TRUE)
        endif()

        # Preserve the filename of every explicitly selected symlink before
        # canonical-path deduplication. ZLUDA exposes multiple CUDA ABI names
        # (for example libcuda.so and libcuda.so.1) through one libnvcuda DSO;
        # resolving those seeds first would otherwise discard the ABI aliases.
        if(NOT _runtime_candidate_is_primary)
            get_filename_component(_runtime_candidate_name
                "${_runtime_candidate}" NAME)
            _shared_runtime_loader_name(_runtime_candidate_loader_name
                "${_runtime_candidate_real}")
            if(NOT _runtime_candidate_name STREQUAL
               _runtime_candidate_loader_name)
                list(APPEND _runtime_alias_entries
                    "${_runtime_candidate_real}|${_runtime_candidate_name}")
            endif()
        endif()

        list(FIND _runtime_inspected "${_runtime_candidate_real}"
            _runtime_candidate_index)
        if(NOT _runtime_candidate_index EQUAL -1)
            continue()
        endif()
        list(APPEND _runtime_inspected "${_runtime_candidate_real}")
        if(NOT _runtime_candidate_is_primary)
            list(APPEND _runtime_libraries "${_runtime_candidate_real}")
        endif()

        _shared_runtime_needed_names(_needed_names "${_runtime_candidate_real}")
        foreach(_needed_name IN LISTS _needed_names)
            set(_needed_path "")
            if(WIN32)
                string(TOLOWER "${_needed_name}" _needed_name_compare)
            else()
                set(_needed_name_compare "${_needed_name}")
            endif()

            # Prefer an explicitly seeded runtime with the requested loader name.
            foreach(_seed_runtime IN LISTS _runtime_libraries _runtime_queue)
                _shared_runtime_loader_name(_seed_loader_name "${_seed_runtime}")
                if(WIN32)
                    string(TOLOWER "${_seed_loader_name}" _seed_loader_compare)
                    string(TOLOWER "${_needed_name}" _needed_name_compare)
                else()
                    set(_seed_loader_compare "${_seed_loader_name}")
                    set(_needed_name_compare "${_needed_name}")
                endif()
                if(_seed_loader_compare STREQUAL _needed_name_compare)
                    set(_needed_path "${_seed_runtime}")
                    break()
                endif()
            endforeach()

            _is_managed_gpu_runtime_name(_managed_gpu_runtime "${_needed_name}")
            if(NOT _needed_path AND _managed_gpu_runtime)
                foreach(_root_runtime_file IN LISTS _runtime_root_files)
                    get_filename_component(_root_runtime_name
                        "${_root_runtime_file}" NAME)
                    if(WIN32)
                        string(TOLOWER "${_root_runtime_name}" _root_runtime_lower)
                    else()
                        set(_root_runtime_lower "${_root_runtime_name}")
                    endif()
                    if(_root_runtime_lower STREQUAL _needed_name_compare)
                        set(_needed_path "${_root_runtime_file}")
                        break()
                    endif()
                endforeach()
            endif()

            # If no file is spelled with the requested loader name, resolve by
            # embedded SONAME. ROCm packages such as MIOpen can install a
            # concrete versioned DSO whose filename and SONAME differ.
            if(NOT _needed_path AND _managed_gpu_runtime)
                foreach(_root_runtime_file IN LISTS _runtime_root_files)
                    get_filename_component(_root_runtime_name
                        "${_root_runtime_file}" NAME)
                    if(WIN32)
                        if(NOT _root_runtime_name MATCHES "\\.[Dd][Ll][Ll]$")
                            continue()
                        endif()
                    elseif(APPLE)
                        if(NOT _root_runtime_name MATCHES "\\.dylib($|\\.)")
                            continue()
                        endif()
                    else()
                        if(NOT _root_runtime_name MATCHES "\\.so($|\\.)")
                            continue()
                        endif()
                    endif()
                    _try_shared_runtime_loader_name(
                        _root_loader_name _root_loader_success
                        "${_root_runtime_file}")
                    if(NOT _root_loader_success)
                        continue()
                    endif()
                    if(WIN32)
                        string(TOLOWER "${_root_loader_name}"
                            _root_loader_compare)
                    else()
                        set(_root_loader_compare "${_root_loader_name}")
                    endif()
                    if(_root_loader_compare STREQUAL _needed_name_compare)
                        set(_needed_path "${_root_runtime_file}")
                        break()
                    endif()
                endforeach()
            endif()
            if(_needed_path)
                list(APPEND _runtime_queue "${_needed_path}")
                _shared_runtime_loader_name(_needed_loader_name "${_needed_path}")
                if(NOT _needed_loader_name STREQUAL _needed_name)
                    list(APPEND _runtime_alias_entries
                        "${_needed_path}|${_needed_name}")
                endif()
            elseif(_managed_gpu_runtime)
                message(FATAL_ERROR
                    "Project-managed GPU runtime '${_runtime_candidate_real}' requires "
                    "'${_needed_name}', but it was not found below the declared runtime roots: "
                    "${_runtime_search_roots}")
            endif()
        endforeach()
    endwhile()
    list(REMOVE_DUPLICATES _runtime_alias_entries)
endif()

# On macOS, staged runtimes (for example a cached LLVM/MLIR build linked against
# Homebrew's /opt/homebrew/opt/zstd/lib/libzstd.1.dylib) can carry non-system
# absolute LC_LOAD_DYLIB dependencies outside /usr/lib and /System/Library.
# Walk their transitive closure BEFORE topological ordering so every non-system
# dylib is staged in dependency-first preload order and rewritten to @rpath.
if(APPLE AND (DEFINED OTOOL AND NOT OTOOL STREQUAL "" AND EXISTS "${OTOOL}"))
    set(_macos_closure_queue ${_runtime_libraries})
    if(DEFINED PRIMARY_RUNTIME AND NOT PRIMARY_RUNTIME STREQUAL "" AND
       EXISTS "${PRIMARY_RUNTIME}" AND NOT IS_DIRECTORY "${PRIMARY_RUNTIME}")
        list(PREPEND _macos_closure_queue "${PRIMARY_RUNTIME}")
    endif()
    set(_macos_closure_seen "")
    while(_macos_closure_queue)
        list(POP_FRONT _macos_closure_queue _macos_cand)
        if(NOT EXISTS "${_macos_cand}" OR IS_DIRECTORY "${_macos_cand}")
            continue()
        endif()
        get_filename_component(_macos_cand_real "${_macos_cand}" REALPATH)
        list(FIND _macos_closure_seen "${_macos_cand_real}" _macos_seen_idx)
        if(NOT _macos_seen_idx EQUAL -1)
            continue()
        endif()
        list(APPEND _macos_closure_seen "${_macos_cand_real}")

        execute_process(
            COMMAND "${OTOOL}" -D "${_macos_cand_real}"
            RESULT_VARIABLE _macos_cd_res
            OUTPUT_VARIABLE _macos_cd_out
            ERROR_QUIET)
        set(_macos_cand_id "")
        if(_macos_cd_res EQUAL 0)
            string(REGEX MATCH "\n[ \t]*([^ \t\r\n]+)" _macos_cd_match "${_macos_cd_out}")
            set(_macos_cand_id "${CMAKE_MATCH_1}")
        endif()

        execute_process(
            COMMAND "${OTOOL}" -L "${_macos_cand_real}"
            RESULT_VARIABLE _macos_cl_res
            OUTPUT_VARIABLE _macos_cl_out
            ERROR_VARIABLE _macos_cl_err)
        if(NOT _macos_cl_res EQUAL 0)
            message(FATAL_ERROR
                "Failed to inspect Mach-O closure of '${_macos_cand_real}': ${_macos_cl_err}")
        endif()
        string(REPLACE "\r\n" "\n" _macos_cl_out "${_macos_cl_out}")
        string(REPLACE "\n" ";" _macos_cl_lines "${_macos_cl_out}")
        set(_macos_cl_idx 0)
        foreach(_macos_cl_line IN LISTS _macos_cl_lines)
            if(_macos_cl_idx EQUAL 0)
                math(EXPR _macos_cl_idx "${_macos_cl_idx} + 1")
                continue()
            endif()
            math(EXPR _macos_cl_idx "${_macos_cl_idx} + 1")
            string(STRIP "${_macos_cl_line}" _macos_dep)
            if(_macos_dep STREQUAL "")
                continue()
            endif()
            string(REGEX REPLACE "[ \t]+\\(compatibility version.*$" "" _macos_dep "${_macos_dep}")
            string(STRIP "${_macos_dep}" _macos_dep)
            if(_macos_dep STREQUAL "" OR _macos_dep STREQUAL _macos_cand_id)
                continue()
            endif()
            # Keep system libraries and relocatable @-references as-is.
            if(NOT _macos_dep MATCHES "^/" OR
               _macos_dep MATCHES "^/usr/lib/" OR
               _macos_dep MATCHES "^/System/Library/")
                continue()
            endif()
            get_filename_component(_macos_dep_name "${_macos_dep}" NAME)
            # JVM and JavaCPP OpenBLAS runtimes are provided by their own loaders.
            if(_macos_dep_name MATCHES "^libjvm\\.dylib$" OR
               _macos_dep_name MATCHES "^libopenblas")
                continue()
            endif()
            if(NOT EXISTS "${_macos_dep}")
                message(FATAL_ERROR
                    "macOS runtime '${_macos_cand_real}' depends on non-system dylib "
                    "'${_macos_dep}', which does not exist on the build host")
            endif()
            get_filename_component(_macos_dep_real "${_macos_dep}" REALPATH)
            list(FIND _runtime_libraries "${_macos_dep_real}" _macos_dep_idx)
            if(_macos_dep_idx EQUAL -1)
                list(APPEND _runtime_libraries "${_macos_dep_real}")
                message(STATUS
                    "Discovered macOS transitive non-system runtime: ${_macos_dep_real} (via ${_macos_cand_real})")
            endif()
            list(APPEND _macos_closure_queue "${_macos_dep_real}")
        endforeach()
    endwhile()
    list(REMOVE_DUPLICATES _runtime_libraries)
endif()

# JavaCPP preloads the manifest entries in order. The closure walk above is
# intentionally breadth-first so it can discover every transitive dependency,
# but breadth-first order is unsafe for ELF constructors: a consumer such as
# MIOpen may be loaded before libamd_comgr or librocprofiler-register. Build the
# dependency graph from each staged library's DT_NEEDED names and emit a stable
# dependency-first topological order. The graph is derived from the binaries and
# aliases; no ROCm library names are hardcoded here.
if(_runtime_libraries)
    set(_runtime_dependency_edges "")
    foreach(_runtime_consumer IN LISTS _runtime_libraries)
        get_filename_component(_runtime_consumer_real
            "${_runtime_consumer}" REALPATH)
        _shared_runtime_needed_names(_runtime_consumer_needed
            "${_runtime_consumer_real}")
        foreach(_runtime_needed_name IN LISTS _runtime_consumer_needed)
            set(_runtime_dependency_real "")
            foreach(_runtime_dependency IN LISTS _runtime_libraries)
                _shared_runtime_loader_name(_runtime_dependency_loader
                    "${_runtime_dependency}")
                if(WIN32)
                    string(TOLOWER "${_runtime_dependency_loader}"
                        _runtime_dependency_loader_compare)
                    string(TOLOWER "${_runtime_needed_name}"
                        _runtime_needed_compare)
                else()
                    set(_runtime_dependency_loader_compare
                        "${_runtime_dependency_loader}")
                    set(_runtime_needed_compare "${_runtime_needed_name}")
                endif()
                if(_runtime_dependency_loader_compare STREQUAL
                   _runtime_needed_compare)
                    get_filename_component(_runtime_dependency_real
                        "${_runtime_dependency}" REALPATH)
                    break()
                endif()
            endforeach()

            # A DT_NEEDED entry may use a compatibility filename whose target has
            # a different SONAME. Resolve that alias to its canonical staged path.
            if(NOT _runtime_dependency_real)
                foreach(_runtime_alias_entry IN LISTS _runtime_alias_entries)
                    string(REPLACE "|" ";" _runtime_alias_parts
                        "${_runtime_alias_entry}")
                    list(GET _runtime_alias_parts 0 _runtime_alias_source)
                    list(GET _runtime_alias_parts 1 _runtime_alias_name)
                    if(WIN32)
                        string(TOLOWER "${_runtime_alias_name}"
                            _runtime_alias_compare)
                        string(TOLOWER "${_runtime_needed_name}"
                            _runtime_needed_compare)
                    else()
                        set(_runtime_alias_compare "${_runtime_alias_name}")
                        set(_runtime_needed_compare "${_runtime_needed_name}")
                    endif()
                    if(_runtime_alias_compare STREQUAL _runtime_needed_compare)
                        get_filename_component(_runtime_dependency_real
                            "${_runtime_alias_source}" REALPATH)
                        break()
                    endif()
                endforeach()
            endif()

            if(_runtime_dependency_real AND
               NOT _runtime_dependency_real STREQUAL _runtime_consumer_real)
                list(APPEND _runtime_dependency_edges
                    "${_runtime_consumer_real}|${_runtime_dependency_real}")
            endif()
        endforeach()
    endforeach()
    list(REMOVE_DUPLICATES _runtime_dependency_edges)

    set(_runtime_ordered_libraries "")
    set(_runtime_remaining_libraries "${_runtime_libraries}")
    while(_runtime_remaining_libraries)
        set(_runtime_order_progress FALSE)
        foreach(_runtime_candidate IN LISTS _runtime_remaining_libraries)
            get_filename_component(_runtime_candidate_real
                "${_runtime_candidate}" REALPATH)
            set(_runtime_candidate_blocked FALSE)
            foreach(_runtime_edge IN LISTS _runtime_dependency_edges)
                string(REPLACE "|" ";" _runtime_edge_parts "${_runtime_edge}")
                list(GET _runtime_edge_parts 0 _runtime_edge_consumer)
                list(GET _runtime_edge_parts 1 _runtime_edge_dependency)
                if(NOT _runtime_edge_consumer STREQUAL
                   _runtime_candidate_real)
                    continue()
                endif()
                list(FIND _runtime_remaining_libraries
                    "${_runtime_edge_dependency}" _runtime_dependency_index)
                if(NOT _runtime_dependency_index EQUAL -1)
                    set(_runtime_candidate_blocked TRUE)
                    break()
                endif()
            endforeach()
            if(NOT _runtime_candidate_blocked)
                list(APPEND _runtime_ordered_libraries
                    "${_runtime_candidate_real}")
                list(REMOVE_ITEM _runtime_remaining_libraries
                    "${_runtime_candidate}")
                set(_runtime_order_progress TRUE)
            endif()
        endforeach()
        if(NOT _runtime_order_progress)
            message(FATAL_ERROR
                "Shared-runtime dependency graph contains a cycle; cannot produce "
                "a dependency-first preload manifest")
        endif()
    endwhile()
    set(_runtime_libraries "${_runtime_ordered_libraries}")
endif()

# ZLUDA classifiers may use CUDA headers and implementation libraries at build
# time. Every CUDA/ROCm runtime needed by the final backend must be explicitly
# staged into the classifier closure; an AMD consumer must not need a host CUDA
# or ROCm installation.
if(DEFINED RUNTIME_POLICY AND RUNTIME_POLICY STREQUAL "zluda-amd")
    if(NOT DEFINED PRIMARY_RUNTIME OR PRIMARY_RUNTIME STREQUAL "" OR
       NOT EXISTS "${PRIMARY_RUNTIME}")
        message(FATAL_ERROR
            "zluda-amd runtime policy requires the linked PRIMARY_RUNTIME")
    endif()

    set(_available_runtime_names "")
    foreach(_available_runtime IN LISTS _runtime_libraries)
        _shared_runtime_loader_name(_available_loader_name "${_available_runtime}")
        list(APPEND _available_runtime_names "${_available_loader_name}")
    endforeach()
    foreach(_runtime_alias_entry IN LISTS _runtime_alias_entries)
        string(REPLACE "|" ";" _runtime_alias_parts "${_runtime_alias_entry}")
        list(GET _runtime_alias_parts 1 _runtime_alias_name)
        list(APPEND _available_runtime_names "${_runtime_alias_name}")
    endforeach()
    list(REMOVE_DUPLICATES _available_runtime_names)

    _shared_runtime_needed_names(_primary_needed_names "${PRIMARY_RUNTIME}")
    foreach(_primary_needed_name IN LISTS _primary_needed_names)
        string(TOLOWER "${_primary_needed_name}" _primary_needed_lower)
        if(WIN32)
            set(_primary_needed_compare "${_primary_needed_lower}")
        else()
            # ELF SONAMEs and Mach-O install names are case-sensitive. Keep the
            # original spelling for closure membership while using the lowercase
            # copy only for case-insensitive policy-family classification below.
            set(_primary_needed_compare "${_primary_needed_name}")
        endif()
        set(_packaged_gpu_runtime FALSE)
        if(_primary_needed_lower MATCHES
                "^(lib)?(cuda|nvcuda|cublas|cublaslt|cusparse|cufft|cudnn|cudart|cusolver|nvrtc|nvjitlink|curand|nvptxcompiler|amd|hsa-runtime|hsakmt|miopen|roc|hip).*")
            set(_packaged_gpu_runtime TRUE)
        endif()
        if(_packaged_gpu_runtime)
            set(_primary_runtime_found FALSE)
            foreach(_available_runtime_name IN LISTS _available_runtime_names)
                if(WIN32)
                    string(TOLOWER "${_available_runtime_name}" _available_runtime_lower)
                else()
                    set(_available_runtime_lower "${_available_runtime_name}")
                endif()
                if(_available_runtime_lower STREQUAL _primary_needed_compare)
                    set(_primary_runtime_found TRUE)
                    break()
                endif()
            endforeach()
            if(NOT _primary_runtime_found)
                message(FATAL_ERROR
                    "ZLUDA backend requires '${_primary_needed_name}', but the classifier runtime closure does not provide it")
            endif()
        endif()
    endforeach()
endif()

if(NOT DEFINED OUTPUT_DIR OR OUTPUT_DIR STREQUAL "")
    message(FATAL_ERROR "OUTPUT_DIR is required when staging shared runtimes")
endif()
file(MAKE_DIRECTORY "${OUTPUT_DIR}")

# nd4jcpu and the standalone SDX target can finish linking concurrently and
# stage the same LLVM/MLIR closure into one classifier directory. Serialize the
# complete cleanup/copy/manifest transaction: copy_if_different alone is not
# sufficient because another stager may remove the destination between its copy
# and verification. GUARD PROCESS releases the lock even on a fatal error.
set(_runtime_stage_lock "${OUTPUT_DIR}/.shared-runtime-stage.lock")
file(LOCK "${_runtime_stage_lock}" GUARD PROCESS TIMEOUT 300
    RESULT_VARIABLE _runtime_stage_lock_result)
if(NOT _runtime_stage_lock_result STREQUAL "0")
    message(FATAL_ERROR
        "Could not acquire shared-runtime staging lock '${_runtime_stage_lock}': "
        "${_runtime_stage_lock_result}")
endif()

# Backend build directories are reusable. Remove only files recorded by the
# previous staging pass; broad LLVM/MLIR globs would erase a second legitimate
# runtime version before the complete current dependency set is staged.
set(_runtime_manifest_path "${OUTPUT_DIR}/shared-runtime-manifest.txt")
if(EXISTS "${_runtime_manifest_path}")
    file(STRINGS "${_runtime_manifest_path}" _previous_runtime_names)
    foreach(_previous_runtime_name IN LISTS _previous_runtime_names)
        if(_previous_runtime_name MATCHES "^# resource=([^/\\\\]+)$")
            file(REMOVE "${OUTPUT_DIR}/${CMAKE_MATCH_1}")
        elseif(NOT _previous_runtime_name STREQUAL "" AND
           NOT _previous_runtime_name MATCHES "^#" AND
           NOT _previous_runtime_name MATCHES "[/\\\\]")
            file(REMOVE "${OUTPUT_DIR}/${_previous_runtime_name}")
        endif()
    endforeach()
endif()

set(_staged_runtime_names "")
set(_staged_resource_names "")
set(_staged_package_names "")
set(_staged_runtime_alias_names "")
set(_staged_runtime_alias_targets "")
set(_staged_runtime_alias_mappings "")
foreach(_runtime_library IN LISTS _runtime_libraries)
    get_filename_component(_runtime_real_path "${_runtime_library}" REALPATH)
    if(NOT EXISTS "${_runtime_real_path}" OR IS_DIRECTORY "${_runtime_real_path}")
        message(FATAL_ERROR
            "Cannot stage shared runtime: resolved path '${_runtime_real_path}' is not a file")
    endif()
    _shared_runtime_loader_name(_runtime_name "${_runtime_real_path}")
    set(_runtime_output "${OUTPUT_DIR}/${_runtime_name}")

    list(FIND _staged_runtime_names "${_runtime_name}" _runtime_name_index)
    if(NOT _runtime_name_index EQUAL -1)
        file(SHA256 "${_runtime_real_path}" _runtime_source_hash)
        file(SHA256 "${_runtime_output}" _runtime_staged_hash)
        if(NOT _runtime_source_hash STREQUAL _runtime_staged_hash)
            message(FATAL_ERROR
                "Two shared runtime targets resolve to different libraries with the "
                "same loader name '${_runtime_name}'. A classifier cannot represent "
                "that ambiguous dynamic-link closure.")
        endif()
        continue()
    endif()

    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_FILE=${_runtime_real_path}"
            "-DOUTPUT_FILE=${_runtime_output}"
            -P "${CMAKE_CURRENT_LIST_DIR}/StageArtifact.cmake"
        RESULT_VARIABLE _copy_result)
    if(NOT _copy_result EQUAL 0 OR NOT EXISTS "${_runtime_output}")
        message(FATAL_ERROR
            "Failed to stage shared runtime '${_runtime_real_path}' at '${_runtime_output}'")
    endif()
    list(APPEND _staged_runtime_names "${_runtime_name}")
    list(APPEND _staged_package_names "${_runtime_name}")
    message(STATUS "Staged shared runtime: ${_runtime_output}")

    # MLX on Apple Silicon loads its compiled Metal shader library (mlx.metallib)
    # from beside libmlx.dylib. Stage it as a manifest-tracked resource so
    # SharedCompilerRuntime extracts it into the same cache directory at runtime.
    if(APPLE AND _runtime_name STREQUAL "libmlx.dylib")
        get_filename_component(_mlx_runtime_dir "${_runtime_real_path}" DIRECTORY)
        set(_mlx_metallib_src "${_mlx_runtime_dir}/mlx.metallib")
        if(EXISTS "${_mlx_metallib_src}")
            set(_mlx_metallib_dst "${OUTPUT_DIR}/mlx.metallib")
            execute_process(
                COMMAND "${CMAKE_COMMAND}"
                    "-DINPUT_FILE=${_mlx_metallib_src}"
                    "-DOUTPUT_FILE=${_mlx_metallib_dst}"
                    -P "${CMAKE_CURRENT_LIST_DIR}/StageArtifact.cmake"
                RESULT_VARIABLE _metallib_copy_result)
            if(NOT _metallib_copy_result EQUAL 0 OR NOT EXISTS "${_mlx_metallib_dst}")
                message(FATAL_ERROR
                    "Failed to stage MLX Metal shader library '${_mlx_metallib_src}' at '${_mlx_metallib_dst}'")
            endif()
            list(APPEND _staged_resource_names "mlx.metallib")
            message(STATUS "Staged MLX Metal shader resource: ${_mlx_metallib_dst}")
        endif()
    endif()
endforeach()

# Preserve compatibility filenames that intentionally differ from a library's
# SONAME in the classifier payload. They are package-only aliases: the preload
# manifest contains only canonical loader identities, and the ZLUDA policy below
# rewrites managed DT_NEEDED aliases to those canonical identities. This avoids
# loading byte-identical alias copies as independent HIP/ZLUDA runtimes.
foreach(_runtime_alias_entry IN LISTS _runtime_alias_entries)
    string(REPLACE "|" ";" _runtime_alias_parts "${_runtime_alias_entry}")
    list(GET _runtime_alias_parts 0 _runtime_alias_source)
    list(GET _runtime_alias_parts 1 _runtime_alias_name)
    if(_runtime_alias_name MATCHES "[/\\\\]")
        message(FATAL_ERROR
            "Unsafe runtime dependency alias '${_runtime_alias_name}'")
    endif()
    get_filename_component(_runtime_alias_real "${_runtime_alias_source}" REALPATH)
    _shared_runtime_loader_name(_runtime_alias_target
        "${_runtime_alias_real}")
    list(FIND _staged_runtime_names "${_runtime_alias_target}"
        _runtime_alias_target_index)
    if(_runtime_alias_target_index EQUAL -1)
        message(FATAL_ERROR
            "Runtime alias '${_runtime_alias_name}' targets canonical runtime "
            "'${_runtime_alias_target}', which was not staged")
    endif()
    list(FIND _staged_runtime_alias_names "${_runtime_alias_name}"
        _runtime_alias_mapping_index)
    if(_runtime_alias_mapping_index EQUAL -1)
        list(APPEND _staged_runtime_alias_names "${_runtime_alias_name}")
        list(APPEND _staged_runtime_alias_targets "${_runtime_alias_target}")
        list(APPEND _staged_runtime_alias_mappings
            "${_runtime_alias_name}->${_runtime_alias_target}")
    else()
        list(GET _staged_runtime_alias_targets
            ${_runtime_alias_mapping_index} _previous_runtime_alias_target)
        if(NOT _previous_runtime_alias_target STREQUAL _runtime_alias_target)
            message(FATAL_ERROR
                "Runtime alias '${_runtime_alias_name}' maps to both "
                "'${_previous_runtime_alias_target}' and "
                "'${_runtime_alias_target}'")
        endif()
    endif()
    set(_runtime_alias_output "${OUTPUT_DIR}/${_runtime_alias_name}")
    list(FIND _staged_package_names "${_runtime_alias_name}"
        _runtime_alias_index)
    if(NOT _runtime_alias_index EQUAL -1)
        file(SHA256 "${_runtime_alias_real}" _runtime_alias_source_hash)
        file(SHA256 "${_runtime_alias_output}" _runtime_alias_output_hash)
        if(NOT _runtime_alias_source_hash STREQUAL _runtime_alias_output_hash)
            message(FATAL_ERROR
                "Runtime alias '${_runtime_alias_name}' resolves to conflicting libraries")
        endif()
        continue()
    endif()
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_FILE=${_runtime_alias_real}"
            "-DOUTPUT_FILE=${_runtime_alias_output}"
            -P "${CMAKE_CURRENT_LIST_DIR}/StageArtifact.cmake"
        RESULT_VARIABLE _runtime_alias_copy_result)
    if(NOT _runtime_alias_copy_result EQUAL 0 OR
       NOT EXISTS "${_runtime_alias_output}")
        message(FATAL_ERROR
            "Failed to stage runtime alias '${_runtime_alias_name}'")
    endif()
    list(APPEND _staged_package_names "${_runtime_alias_name}")
    message(STATUS "Staged package-only runtime alias: ${_runtime_alias_output}")
endforeach()

# JavaCPP extracts every classifier member into one directory, but the dynamic
# loader does not search a DSO's sibling directory unless that DSO says so.
# Normalize every Linux ZLUDA/ROCm library, including the linked backend, to
# canonical managed DT_NEEDED names and a relocatable RUNPATH before
# materializing the classifier package. This keeps build-host CUDA/ROCm paths
# out of the consumer contract and guarantees a single runtime identity.
dl4j_elf_packaging_host(_zluda_elf_packaging_host)
if(DEFINED RUNTIME_POLICY AND RUNTIME_POLICY STREQUAL "zluda-amd" AND
   _zluda_elf_packaging_host)
    set(_zluda_runpath_files "")
    foreach(_staged_runtime_name IN LISTS _staged_package_names)
        list(APPEND _zluda_runpath_files
            "${OUTPUT_DIR}/${_staged_runtime_name}")
    endforeach()
    if(DEFINED PRIMARY_RUNTIME AND
       NOT PRIMARY_RUNTIME STREQUAL "" AND
       EXISTS "${PRIMARY_RUNTIME}" AND
       NOT IS_DIRECTORY "${PRIMARY_RUNTIME}")
        list(APPEND _zluda_runpath_files "${PRIMARY_RUNTIME}")
    endif()
    list(REMOVE_DUPLICATES _zluda_runpath_files)
    foreach(_zluda_runpath_file IN LISTS _zluda_runpath_files)
        _normalize_zluda_needed_aliases("${_zluda_runpath_file}")
        _set_zluda_origin_runpath("${_zluda_runpath_file}")
        message(STATUS
            "Set self-contained ZLUDA RUNPATH: ${_zluda_runpath_file}")
    endforeach()
endif()

# On macOS, Homebrew/build-tree dylibs (such as libomp.dylib from
# /opt/homebrew/opt/libomp/lib/libomp.dylib) embed absolute install names that
# do not exist on end-user machines. Normalize every staged dylib's LC_ID_DYLIB
# and every matching LC_LOAD_DYLIB reference in PRIMARY_RUNTIME and staged
# dylibs to @rpath/<name>, breaking any StageArtifact hardlink first so build-host
# files are never mutated, then ad-hoc re-sign modified Mach-O binaries for Apple
# Silicon signature verification.
if(APPLE AND _staged_runtime_names)
    find_program(_macos_install_name_tool NAMES install_name_tool)
    find_program(_macos_codesign NAMES codesign)
    if(NOT _macos_install_name_tool)
        message(FATAL_ERROR
            "macOS shared-runtime staging requires install_name_tool")
    endif()
    if(NOT DEFINED OTOOL OR OTOOL STREQUAL "" OR NOT EXISTS "${OTOOL}")
        message(FATAL_ERROR
            "macOS shared-runtime staging requires OTOOL")
    endif()

    function(_macos_ensure_writable_copy _file_path)
        string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef _macos_copy_nonce)
        set(_macos_tmp "${_file_path}.macos-copy-${_macos_copy_nonce}")
        execute_process(
            COMMAND "${CMAKE_COMMAND}" -E copy "${_file_path}" "${_macos_tmp}"
            RESULT_VARIABLE _macos_copy_res)
        if(NOT _macos_copy_res EQUAL 0 OR NOT EXISTS "${_macos_tmp}")
            message(FATAL_ERROR "Failed to create writable copy of '${_file_path}'")
        endif()
        file(REMOVE "${_file_path}")
        file(RENAME "${_macos_tmp}" "${_file_path}")
        file(CHMOD "${_file_path}" PERMISSIONS
            OWNER_READ OWNER_WRITE OWNER_EXECUTE
            GROUP_READ GROUP_EXECUTE
            WORLD_READ WORLD_EXECUTE)
    endfunction()

    set(_macos_detached_files "")
    set(_macos_modified_binaries "")

    foreach(_staged_dylib_name IN LISTS _staged_runtime_names)
        if(NOT _staged_dylib_name MATCHES "\\.dylib$")
            continue()
        endif()
        set(_staged_dylib_path "${OUTPUT_DIR}/${_staged_dylib_name}")
        execute_process(
            COMMAND "${OTOOL}" -D "${_staged_dylib_path}"
            RESULT_VARIABLE _otool_d_res
            OUTPUT_VARIABLE _otool_d_out
            ERROR_VARIABLE _otool_d_err)
        if(NOT _otool_d_res EQUAL 0)
            message(FATAL_ERROR
                "Failed to read Mach-O install name of '${_staged_dylib_path}': ${_otool_d_err}")
        endif()
        string(REGEX MATCH "\n[ \t]*([^ \t\r\n]+)" _otool_d_match "${_otool_d_out}")
        set(_staged_current_id "${CMAKE_MATCH_1}")
        set(_staged_desired_id "@rpath/${_staged_dylib_name}")
        if(NOT _staged_current_id STREQUAL _staged_desired_id)
            _macos_ensure_writable_copy("${_staged_dylib_path}")
            list(APPEND _macos_detached_files "${_staged_dylib_path}")
            execute_process(
                COMMAND "${_macos_install_name_tool}" -id "${_staged_desired_id}" "${_staged_dylib_path}"
                RESULT_VARIABLE _id_res
                ERROR_VARIABLE _id_err)
            if(NOT _id_res EQUAL 0)
                message(FATAL_ERROR
                    "install_name_tool -id failed for '${_staged_dylib_path}': ${_id_err}")
            endif()
            list(APPEND _macos_modified_binaries "${_staged_dylib_path}")
        endif()
    endforeach()

    set(_macos_check_files "")
    foreach(_staged_dylib_name IN LISTS _staged_runtime_names)
        if(_staged_dylib_name MATCHES "\\.dylib$")
            list(APPEND _macos_check_files "${OUTPUT_DIR}/${_staged_dylib_name}")
        endif()
    endforeach()
    if(DEFINED PRIMARY_RUNTIME AND
       NOT PRIMARY_RUNTIME STREQUAL "" AND
       EXISTS "${PRIMARY_RUNTIME}" AND
       NOT IS_DIRECTORY "${PRIMARY_RUNTIME}")
        list(APPEND _macos_check_files "${PRIMARY_RUNTIME}")
    endif()
    list(REMOVE_DUPLICATES _macos_check_files)

    foreach(_macho_file IN LISTS _macos_check_files)
        execute_process(
            COMMAND "${OTOOL}" -D "${_macho_file}"
            RESULT_VARIABLE _self_d_res
            OUTPUT_VARIABLE _self_d_out
            ERROR_QUIET)
        set(_self_id "")
        if(_self_d_res EQUAL 0)
            string(REGEX MATCH "\n[ \t]*([^ \t\r\n]+)" _self_d_match "${_self_d_out}")
            set(_self_id "${CMAKE_MATCH_1}")
        endif()

        execute_process(
            COMMAND "${OTOOL}" -L "${_macho_file}"
            RESULT_VARIABLE _otool_l_res
            OUTPUT_VARIABLE _otool_l_out
            ERROR_VARIABLE _otool_l_err)
        if(NOT _otool_l_res EQUAL 0)
            message(FATAL_ERROR
                "Failed to inspect Mach-O dependencies of '${_macho_file}': ${_otool_l_err}")
        endif()

        string(REPLACE "\r\n" "\n" _otool_l_out "${_otool_l_out}")
        string(REPLACE "\n" ";" _otool_l_lines "${_otool_l_out}")
        list(LENGTH _otool_l_lines _otool_l_len)
        set(_line_idx 0)
        foreach(_otool_line IN LISTS _otool_l_lines)
            if(_line_idx EQUAL 0)
                math(EXPR _line_idx "${_line_idx} + 1")
                continue()
            endif()
            math(EXPR _line_idx "${_line_idx} + 1")
            string(STRIP "${_otool_line}" _dep_line)
            if(_dep_line STREQUAL "")
                continue()
            endif()
            string(REGEX REPLACE "[ \t]+\\(compatibility version.*$" "" _dep_path "${_dep_line}")
            string(STRIP "${_dep_path}" _dep_path)
            if(_dep_path STREQUAL "" OR _dep_path STREQUAL _self_id)
                continue()
            endif()
            get_filename_component(_dep_basename "${_dep_path}" NAME)
            set(_staged_dep_target_name "${_dep_basename}")
            list(FIND _staged_runtime_names "${_staged_dep_target_name}" _staged_dep_idx)
            if(_staged_dep_idx EQUAL -1 AND _dep_path MATCHES "^/" AND EXISTS "${_dep_path}")
                get_filename_component(_dep_real_path "${_dep_path}" REALPATH)
                _try_shared_runtime_loader_name(_dep_real_loader _dep_real_ok "${_dep_real_path}")
                if(_dep_real_ok)
                    set(_staged_dep_target_name "${_dep_real_loader}")
                    list(FIND _staged_runtime_names "${_staged_dep_target_name}" _staged_dep_idx)
                endif()
            endif()
            if(_staged_dep_idx EQUAL -1)
                continue()
            endif()
            set(_dep_desired "@rpath/${_staged_dep_target_name}")
            if(_dep_path STREQUAL _dep_desired OR _dep_path STREQUAL "@loader_path/${_staged_dep_target_name}")
                continue()
            endif()
            if(NOT DEFINED PRIMARY_RUNTIME OR NOT _macho_file STREQUAL PRIMARY_RUNTIME)
                list(FIND _macos_detached_files "${_macho_file}" _detached_idx)
                if(_detached_idx EQUAL -1)
                    _macos_ensure_writable_copy("${_macho_file}")
                    list(APPEND _macos_detached_files "${_macho_file}")
                endif()
            endif()
            execute_process(
                COMMAND "${_macos_install_name_tool}" -change "${_dep_path}" "${_dep_desired}" "${_macho_file}"
                RESULT_VARIABLE _chg_res
                ERROR_VARIABLE _chg_err)
            if(NOT _chg_res EQUAL 0)
                message(FATAL_ERROR
                    "install_name_tool -change '${_dep_path}' -> '${_dep_desired}' failed for '${_macho_file}': ${_chg_err}")
            endif()
            list(APPEND _macos_modified_binaries "${_macho_file}")
        endforeach()

        # Ensure every staged dylib (e.g. libMLIR.dylib, libMLIRExecutionEngineShared.dylib,
        # libLLVM.dylib) and PRIMARY_RUNTIME has @loader_path in LC_RPATH so JavaCPP's
        # individual dlopen() preload calls resolve sibling @rpath/<lib>.dylib files in the
        # JavaCPP extraction directory (not only @loader_path/../lib from upstream LLVM).
        execute_process(
            COMMAND "${OTOOL}" -l "${_macho_file}"
            RESULT_VARIABLE _otool_rpath_res
            OUTPUT_VARIABLE _otool_rpath_out
            ERROR_VARIABLE _otool_rpath_err)
        if(NOT _otool_rpath_res EQUAL 0)
            message(FATAL_ERROR
                "Failed to inspect Mach-O load commands of '${_macho_file}': ${_otool_rpath_err}")
        endif()
        if(NOT _otool_rpath_out MATCHES "path @loader_path \\(offset")
            if(NOT DEFINED PRIMARY_RUNTIME OR NOT _macho_file STREQUAL PRIMARY_RUNTIME)
                list(FIND _macos_detached_files "${_macho_file}" _detached_rpath_idx)
                if(_detached_rpath_idx EQUAL -1)
                    _macos_ensure_writable_copy("${_macho_file}")
                    list(APPEND _macos_detached_files "${_macho_file}")
                endif()
            endif()
            execute_process(
                COMMAND "${_macos_install_name_tool}" -add_rpath "@loader_path" "${_macho_file}"
                RESULT_VARIABLE _rpath_add_res
                ERROR_VARIABLE _rpath_add_err)
            if(NOT _rpath_add_res EQUAL 0)
                message(FATAL_ERROR
                    "install_name_tool -add_rpath @loader_path failed for '${_macho_file}': ${_rpath_add_err}")
            endif()
            list(APPEND _macos_modified_binaries "${_macho_file}")
        endif()
    endforeach()

    list(REMOVE_DUPLICATES _macos_modified_binaries)
    foreach(_modified_macho IN LISTS _macos_modified_binaries)
        if(_macos_codesign)
            execute_process(
                COMMAND "${_macos_codesign}" --force --sign - "${_modified_macho}"
                RESULT_VARIABLE _sign_res
                ERROR_VARIABLE _sign_err)
            if(NOT _sign_res EQUAL 0)
                message(FATAL_ERROR
                    "codesign --force --sign - failed for '${_modified_macho}': ${_sign_err}")
            endif()
        endif()
        message(STATUS "Normalized macOS @rpath install names and re-signed: ${_modified_macho}")
    endforeach()

    # Fail-closed check: verify zero non-system absolute LC_LOAD_DYLIB paths
    # (e.g. /opt/homebrew/... or build-host paths) remain in any staged Mach-O.
    foreach(_verify_macho IN LISTS _macos_check_files)
        execute_process(
            COMMAND "${OTOOL}" -D "${_verify_macho}"
            RESULT_VARIABLE _verify_d_res
            OUTPUT_VARIABLE _verify_d_out
            ERROR_QUIET)
        set(_verify_self_id "")
        if(_verify_d_res EQUAL 0)
            string(REGEX MATCH "\n[ \t]*([^ \t\r\n]+)" _verify_d_match "${_verify_d_out}")
            set(_verify_self_id "${CMAKE_MATCH_1}")
        endif()
        execute_process(
            COMMAND "${OTOOL}" -L "${_verify_macho}"
            RESULT_VARIABLE _verify_l_res
            OUTPUT_VARIABLE _verify_l_out
            ERROR_VARIABLE _verify_l_err)
        if(NOT _verify_l_res EQUAL 0)
            message(FATAL_ERROR
                "Failed to verify Mach-O dependencies of '${_verify_macho}': ${_verify_l_err}")
        endif()
        string(REPLACE "\r\n" "\n" _verify_l_out "${_verify_l_out}")
        string(REPLACE "\n" ";" _verify_l_lines "${_verify_l_out}")
        set(_verify_idx 0)
        foreach(_verify_line IN LISTS _verify_l_lines)
            if(_verify_idx EQUAL 0)
                math(EXPR _verify_idx "${_verify_idx} + 1")
                continue()
            endif()
            math(EXPR _verify_idx "${_verify_idx} + 1")
            string(STRIP "${_verify_line}" _verify_dep)
            if(_verify_dep STREQUAL "")
                continue()
            endif()
            string(REGEX REPLACE "[ \t]+\\(compatibility version.*$" "" _verify_dep "${_verify_dep}")
            string(STRIP "${_verify_dep}" _verify_dep)
            if(_verify_dep STREQUAL "" OR _verify_dep STREQUAL _verify_self_id)
                continue()
            endif()
            if(_verify_dep MATCHES "^/" AND
               NOT _verify_dep MATCHES "^/usr/lib/" AND
               NOT _verify_dep MATCHES "^/System/Library/")
                message(FATAL_ERROR
                    "macOS packaged binary '${_verify_macho}' still references non-system "
                    "absolute dependency '${_verify_dep}' after runtime normalization")
            endif()
        endforeach()
    endforeach()
endif()

# A binding module must not rediscover native dependencies or copy broad build
# directory globs.  When PACKAGE_DIR is supplied, materialize the exact package
# payload selected above: the linked backend, every canonical manifest-owned
# runtime, compatibility aliases, and the manifest itself. Keeping this
# operation in CMake makes native dependency
# resolution and classifier contents one fail-closed contract.
if(DEFINED PACKAGE_DIR AND NOT PACKAGE_DIR STREQUAL "")
    get_filename_component(_runtime_output_dir_absolute "${OUTPUT_DIR}" ABSOLUTE)
    get_filename_component(_runtime_package_dir_absolute "${PACKAGE_DIR}" ABSOLUTE)
    file(RELATIVE_PATH _runtime_package_relative
        "${_runtime_output_dir_absolute}" "${_runtime_package_dir_absolute}")
    if(_runtime_package_relative STREQUAL "" OR
       _runtime_package_relative STREQUAL "." OR
       _runtime_package_relative MATCHES "^\\.\\.[/\\\\]" OR
       IS_ABSOLUTE "${_runtime_package_relative}")
        message(FATAL_ERROR
            "PACKAGE_DIR must be a dedicated child of OUTPUT_DIR: "
            "'${PACKAGE_DIR}' is not safely contained by '${OUTPUT_DIR}'")
    endif()

    file(REMOVE_RECURSE "${_runtime_package_dir_absolute}")
    file(MAKE_DIRECTORY "${_runtime_package_dir_absolute}")

    set(_runtime_package_sources "")
    if(DEFINED PRIMARY_RUNTIME AND
       NOT PRIMARY_RUNTIME STREQUAL "" AND
       EXISTS "${PRIMARY_RUNTIME}" AND
       NOT IS_DIRECTORY "${PRIMARY_RUNTIME}")
        list(APPEND _runtime_package_sources "${PRIMARY_RUNTIME}")
    endif()
    foreach(_staged_runtime_name IN LISTS _staged_package_names)
        list(APPEND _runtime_package_sources
            "${OUTPUT_DIR}/${_staged_runtime_name}")
    endforeach()

    foreach(_runtime_package_source IN LISTS _runtime_package_sources)
        get_filename_component(_runtime_package_name
            "${_runtime_package_source}" NAME)
        set(_runtime_package_output
            "${_runtime_package_dir_absolute}/${_runtime_package_name}")
        execute_process(
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${_runtime_package_source}" "${_runtime_package_output}"
            RESULT_VARIABLE _runtime_package_copy_result)
        if(NOT _runtime_package_copy_result EQUAL 0 OR
           NOT EXISTS "${_runtime_package_output}")
            message(FATAL_ERROR
                "Failed to copy classifier runtime '${_runtime_package_source}' "
                "to '${_runtime_package_output}'")
        endif()
    endforeach()

    foreach(_staged_resource_name IN LISTS _staged_resource_names)
        set(_staged_resource_src "${OUTPUT_DIR}/${_staged_resource_name}")
        if(EXISTS "${_staged_resource_src}" AND NOT IS_DIRECTORY "${_staged_resource_src}")
            set(_staged_resource_dst "${_runtime_package_dir_absolute}/${_staged_resource_name}")
            get_filename_component(_staged_resource_dst_dir "${_staged_resource_dst}" DIRECTORY)
            file(MAKE_DIRECTORY "${_staged_resource_dst_dir}")
            execute_process(
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${_staged_resource_src}" "${_staged_resource_dst}"
                RESULT_VARIABLE _staged_resource_copy_result)
            if(NOT _staged_resource_copy_result EQUAL 0 OR
               NOT EXISTS "${_staged_resource_dst}")
                message(FATAL_ERROR
                    "Failed to copy classifier resource '${_staged_resource_src}' "
                    "to '${_staged_resource_dst}'")
            endif()
        endif()
    endforeach()

    # rocBLAS loads its Tensile dispatch data relative to a bundled
    # rocblas/library directory. Shared-library dependency closure alone cannot
    # discover these non-ELF resources, so copy the version-matched ROCm data
    # tree into the classifier at the path expected by librocblas.so.
    set(_rocblas_resource_dirs "")
    foreach(_runtime_search_root IN LISTS _runtime_search_roots)
        foreach(_rocblas_candidate
                "${_runtime_search_root}/rocblas/library"
                "${_runtime_search_root}/lib/rocblas/library"
                "${_runtime_search_root}/lib64/rocblas/library"
                "${_runtime_search_root}/lib/x86_64-linux-gnu/rocblas/library")
            if(IS_DIRECTORY "${_rocblas_candidate}")
                list(APPEND _rocblas_resource_dirs "${_rocblas_candidate}")
            endif()
        endforeach()
    endforeach()

    # ROCm package revisions differ on whether the install step preserves the
    # intermediate `library` directory. Locate the sentinel recursively so both
    # lib/rocblas/TensileLibrary.dat and lib/rocblas/library/TensileLibrary.dat
    # layouts are accepted while the classifier path remains canonical.
    foreach(_runtime_search_root IN LISTS _runtime_search_roots)
        file(GLOB_RECURSE _rocblas_tensile_candidates LIST_DIRECTORIES FALSE
            "${_runtime_search_root}/TensileLibrary.dat"
            "${_runtime_search_root}/*/TensileLibrary.dat")
        foreach(_rocblas_tensile_candidate IN LISTS _rocblas_tensile_candidates)
            get_filename_component(_rocblas_tensile_dir
                "${_rocblas_tensile_candidate}" DIRECTORY)
            list(APPEND _rocblas_resource_dirs "${_rocblas_tensile_dir}")
        endforeach()
    endforeach()
    list(REMOVE_DUPLICATES _rocblas_resource_dirs)

    # TheRock-based ROCm Core SDKs replace the legacy Tensile directory with
    # architecture-specific kernel packs. Preserve the SDK-relative .kpack
    # layout in the classifier and copy exactly the groups attested by the
    # release SDK contract. The declared resource format and group list come
    # from release attestation; never infer a fallback from partial contents.
    set(_rocm_kpack_dirs "")
    set(_rocm_kpack_groups "")
    if(DEFINED ROCM_RESOURCE_FORMAT AND ROCM_RESOURCE_FORMAT STREQUAL "kpack")
        if(NOT DEFINED ROCM_RUNTIME_ARCH OR ROCM_RUNTIME_ARCH STREQUAL "")
            message(FATAL_ERROR
                "ROCm kpack runtime staging requires an attested ROCM_RUNTIME_ARCH")
        endif()
        if(NOT DEFINED ROCM_KERNEL_PACK_GROUPS_CSV OR
           ROCM_KERNEL_PACK_GROUPS_CSV STREQUAL "")
            message(FATAL_ERROR
                "ROCm kpack runtime staging requires attested kernel-pack groups")
        endif()
        string(REPLACE "," ";" _rocm_kpack_groups
            "${ROCM_KERNEL_PACK_GROUPS_CSV}")
        list(REMOVE_DUPLICATES _rocm_kpack_groups)
        foreach(_rocm_kpack_group IN LISTS _rocm_kpack_groups)
            if(NOT _rocm_kpack_group MATCHES "^[A-Za-z0-9_-]+$")
                message(FATAL_ERROR
                    "Invalid ROCm kernel-pack group '${_rocm_kpack_group}'")
            endif()
        endforeach()
        foreach(_runtime_search_root IN LISTS _runtime_search_roots)
            if(IS_DIRECTORY "${_runtime_search_root}/.kpack")
                list(APPEND _rocm_kpack_dirs "${_runtime_search_root}/.kpack")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _rocm_kpack_dirs)
        list(LENGTH _rocm_kpack_dirs _rocm_kpack_dir_count)
        if(NOT _rocm_kpack_dir_count EQUAL 1)
            message(FATAL_ERROR
                "ROCm ${ROCM_RUNTIME_ARCH} requires exactly one canonical .kpack root; found ${_rocm_kpack_dir_count}")
        endif()
    endif()

    set(_rocblas_runtime_present FALSE)
    foreach(_staged_runtime_name IN LISTS _staged_runtime_names)
        if(_staged_runtime_name MATCHES "^librocblas[.]so($|[.])")
            set(_rocblas_runtime_present TRUE)
            break()
        endif()
    endforeach()
    set(_rocblas_tensile_found FALSE)
    set(_rocblas_resource_count 0)
    foreach(_rocblas_resource_dir IN LISTS _rocblas_resource_dirs)
        file(GLOB_RECURSE _rocblas_resource_files LIST_DIRECTORIES FALSE
            "${_rocblas_resource_dir}/*")
        foreach(_rocblas_resource_file IN LISTS _rocblas_resource_files)
            file(RELATIVE_PATH _rocblas_resource_relative
                "${_rocblas_resource_dir}" "${_rocblas_resource_file}")
            set(_rocblas_resource_output
                "${_runtime_package_dir_absolute}/rocblas/library/${_rocblas_resource_relative}")
            get_filename_component(_rocblas_resource_output_dir
                "${_rocblas_resource_output}" DIRECTORY)
            file(MAKE_DIRECTORY "${_rocblas_resource_output_dir}")
            execute_process(
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${_rocblas_resource_file}" "${_rocblas_resource_output}"
                RESULT_VARIABLE _rocblas_resource_copy_result)
            if(NOT _rocblas_resource_copy_result EQUAL 0 OR
               NOT EXISTS "${_rocblas_resource_output}")
                message(FATAL_ERROR
                    "Failed to stage rocBLAS resource '${_rocblas_resource_file}'")
            endif()
            get_filename_component(_rocblas_resource_name
                "${_rocblas_resource_file}" NAME)
            if(_rocblas_resource_name STREQUAL "TensileLibrary.dat")
                set(_rocblas_tensile_found TRUE)
            endif()
            list(APPEND _staged_resource_names
                "rocblas/library/${_rocblas_resource_relative}")
            math(EXPR _rocblas_resource_count "${_rocblas_resource_count} + 1")
        endforeach()
    endforeach()

    set(_rocm_kpack_resource_count 0)
    if(_rocm_kpack_dirs)
        list(GET _rocm_kpack_dirs 0 _rocm_kpack_dir)
        foreach(_rocm_kpack_group IN LISTS _rocm_kpack_groups)
            set(_rocm_kpack_name
                "${_rocm_kpack_group}_lib_${ROCM_RUNTIME_ARCH}.kpack")
            set(_rocm_kpack_file
                "${_rocm_kpack_dir}/${_rocm_kpack_name}")
            if(NOT EXISTS "${_rocm_kpack_file}" OR
               IS_DIRECTORY "${_rocm_kpack_file}")
                message(FATAL_ERROR
                    "ROCm ${ROCM_RUNTIME_ARCH} canonical ${_rocm_kpack_group} kernel pack is missing: ${_rocm_kpack_file}")
            endif()
            file(SIZE "${_rocm_kpack_file}" _rocm_kpack_size)
            if(_rocm_kpack_size EQUAL 0)
                message(FATAL_ERROR
                    "ROCm kernel pack is empty: ${_rocm_kpack_file}")
            endif()
            set(_rocm_kpack_output
                "${_runtime_package_dir_absolute}/.kpack/${_rocm_kpack_name}")
            get_filename_component(_rocm_kpack_output_dir
                "${_rocm_kpack_output}" DIRECTORY)
            file(MAKE_DIRECTORY "${_rocm_kpack_output_dir}")
            execute_process(
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${_rocm_kpack_file}" "${_rocm_kpack_output}"
                RESULT_VARIABLE _rocm_kpack_copy_result)
            if(NOT _rocm_kpack_copy_result EQUAL 0 OR
               NOT EXISTS "${_rocm_kpack_output}")
                message(FATAL_ERROR
                    "Failed to stage ROCm kernel pack '${_rocm_kpack_file}'")
            endif()
            list(APPEND _staged_resource_names
                ".kpack/${_rocm_kpack_name}")
            math(EXPR _rocm_kpack_resource_count
                "${_rocm_kpack_resource_count} + 1")
        endforeach()
    endif()
    list(REMOVE_DUPLICATES _staged_resource_names)
    if(NOT (DEFINED ROCM_RESOURCE_FORMAT AND
            ROCM_RESOURCE_FORMAT STREQUAL "kpack") AND
       _rocblas_runtime_present AND NOT _rocblas_tensile_found)
        message(FATAL_ERROR
            "librocblas.so is staged but its rocblas/library/TensileLibrary.dat "
            "resource tree was not found in the declared ROCm runtime roots")
    endif()
    if(_rocblas_resource_count GREATER 0)
        message(STATUS
            "Staged rocBLAS dispatch resources: ${_rocblas_resource_count} files")
    endif()
    if(_rocm_kpack_resource_count GREATER 0)
        message(STATUS
            "Staged ROCm ${ROCM_RUNTIME_ARCH} kernel packs: ${_rocm_kpack_resource_count} files")
    endif()

    list(LENGTH _runtime_package_sources _runtime_package_file_count)
    message(STATUS
        "Materialized classifier runtime package at "
        "${_runtime_package_dir_absolute} (${_runtime_package_file_count} libraries)")
endif()

# Preserve the dependency-first order produced above. Resource entries are
# extraction metadata, not preload entries; SharedCompilerRuntime materializes
# them beside the classifier libraries before rocBLAS is loaded.
list(LENGTH _staged_runtime_names _runtime_count)
set(_runtime_manifest
    "# nd4j-shared-runtime-manifest-v1\n# runtime-count=${_runtime_count}\n")
if(DEFINED PACKAGE_DIR AND NOT PACKAGE_DIR STREQUAL "")
    list(SORT _staged_runtime_alias_mappings)
    list(LENGTH _staged_runtime_alias_mappings _runtime_alias_count)
    string(APPEND _runtime_manifest
        "# runtime-alias-count=${_runtime_alias_count}\n")
    foreach(_runtime_alias_mapping IN LISTS _staged_runtime_alias_mappings)
        string(APPEND _runtime_manifest
            "# runtime-alias=${_runtime_alias_mapping}\n")
    endforeach()
endif()
list(REMOVE_DUPLICATES _staged_resource_names)
list(SORT _staged_resource_names)
list(LENGTH _staged_resource_names _resource_count)
string(APPEND _runtime_manifest "# resource-count=${_resource_count}\n")
foreach(_staged_resource_name IN LISTS _staged_resource_names)
    string(APPEND _runtime_manifest
        "# resource=${_staged_resource_name}\n")
endforeach()
if(_staged_runtime_names)
    string(REPLACE ";" "\n" _runtime_entries "${_staged_runtime_names}")
    string(APPEND _runtime_manifest "${_runtime_entries}\n")
endif()
file(WRITE "${_runtime_manifest_path}" "${_runtime_manifest}")
if(DEFINED PACKAGE_DIR AND NOT PACKAGE_DIR STREQUAL "")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${_runtime_manifest_path}"
            "${_runtime_package_dir_absolute}/shared-runtime-manifest.txt"
        RESULT_VARIABLE _runtime_package_manifest_copy_result)
    if(NOT _runtime_package_manifest_copy_result EQUAL 0 OR
       NOT EXISTS "${_runtime_package_dir_absolute}/shared-runtime-manifest.txt")
        message(FATAL_ERROR
            "Failed to copy the classifier shared-runtime manifest")
    endif()
endif()

# Build-only metadata: JavaCPP consumes this from platform.linkpath to compile its
# JNI wrapper with the exact C++ driver selected by CMake. The binding POM copies
# only shared-runtime-manifest.txt, so no build-host compiler path enters the jar.
file(WRITE "${OUTPUT_DIR}/javacpp-build-toolchain.properties"
    "platform.compiler=${_cxx_compiler_real}\n")
