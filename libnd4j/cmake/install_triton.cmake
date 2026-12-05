# install_triton.cmake — Cross-platform Triton install script
#
# Usage: cmake -DBINARY_DIR=<build> -DSOURCE_DIR=<src> -DINSTALL_DIR=<install> -P install_triton.cmake
#
# Triton v3.2.0+ uses OBJECT libraries (no install() rules, no libtriton.a).
# This script archives all .o/.obj files into a static library and copies headers.
# Replaces the bash-only install_triton.sh with a portable CMake script.

cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED BINARY_DIR)
    message(FATAL_ERROR "BINARY_DIR must be defined")
endif()
if(NOT DEFINED SOURCE_DIR)
    message(FATAL_ERROR "SOURCE_DIR must be defined")
endif()
if(NOT DEFINED INSTALL_DIR)
    message(FATAL_ERROR "INSTALL_DIR must be defined")
endif()

message(STATUS "Triton custom install: BINARY_DIR=${BINARY_DIR} SOURCE_DIR=${SOURCE_DIR} INSTALL_DIR=${INSTALL_DIR}")

# Create output directories
file(MAKE_DIRECTORY "${INSTALL_DIR}/lib")
file(MAKE_DIRECTORY "${INSTALL_DIR}/include")

# === Step 1: Find all object files and archive into a static library ===
file(GLOB_RECURSE _OBJ_FILES
    "${BINARY_DIR}/lib/*.o"
    "${BINARY_DIR}/lib/*.obj"
    "${BINARY_DIR}/third_party/*.o"
    "${BINARY_DIR}/third_party/*.obj"
)
list(LENGTH _OBJ_FILES _obj_count)
message(STATUS "Triton: found ${_obj_count} object files to archive")

if(_obj_count EQUAL 0)
    message(FATAL_ERROR "No object files found in ${BINARY_DIR}/lib or ${BINARY_DIR}/third_party")
endif()

# Determine platform and create static library
if(WIN32)
    set(_LIB_NAME "triton.lib")
    set(_LIB_PATH "${INSTALL_DIR}/lib/${_LIB_NAME}")
    # Use lib.exe on Windows (MSVC)
    find_program(_LIB_EXE lib HINTS ENV PATH)
    if(NOT _LIB_EXE)
        find_program(_LIB_EXE llvm-lib HINTS ENV PATH)
    endif()
    if(NOT _LIB_EXE)
        message(FATAL_ERROR "Cannot find lib.exe or llvm-lib for creating static library on Windows")
    endif()
    execute_process(
        COMMAND "${_LIB_EXE}" "/OUT:${_LIB_PATH}" ${_OBJ_FILES}
        RESULT_VARIABLE _result
    )
    if(NOT _result EQUAL 0)
        message(FATAL_ERROR "lib.exe failed with exit code ${_result}")
    endif()
else()
    set(_LIB_NAME "libtriton.a")
    set(_LIB_PATH "${INSTALL_DIR}/lib/${_LIB_NAME}")
    # Use ar on Unix
    find_program(_AR_EXE ar HINTS ENV PATH)
    if(NOT _AR_EXE AND DEFINED CMAKE_AR)
        set(_AR_EXE "${CMAKE_AR}")
    endif()
    if(NOT _AR_EXE)
        message(FATAL_ERROR "Cannot find ar for creating static library")
    endif()
    # ar has argument length limits; use response file approach
    set(_OBJ_LIST_FILE "${BINARY_DIR}/_triton_obj_files.txt")
    string(REPLACE ";" "\n" _obj_file_content "${_OBJ_FILES}")
    file(WRITE "${_OBJ_LIST_FILE}" "${_obj_file_content}")
    # Some ar implementations don't support @file, so we use xargs-style batching via cmake
    # First remove any existing archive
    file(REMOVE "${_LIB_PATH}")
    # Create archive in batches. Triton's own tree (and especially the CPU
    # patch's restored lib/Analysis + lib/Conversion/TritonGPUToLLVM
    # directories, see patch_triton_cpu.cmake) legitimately produces several
    # same-basename objects from different directories (e.g. two distinct
    # Utility.cpp.o). `ar r` (replace) treats the archive as keyed by member
    # NAME: a later batch's Utility.cpp.o silently REPLACES an earlier
    # batch's same-named member, so one of the two never makes it into the
    # final archive at all, even though both compiled successfully -- this
    # is exactly how ModuleAxisInfoAnalysis::update/initialize and
    # mlir::createDataFlowSolver went missing despite lib/Analysis
    # compiling. `ar q` (quick append) never checks for an existing member
    # of the same name, so every object -- including duplicate basenames --
    # actually lands in the archive; the linker resolves symbols through the
    # archive's symbol index (member name is cosmetic only), so duplicate
    # names cause no ambiguity once that index is correct. The index itself
    # is rebuilt once at the end (`ar s`) over every member from every
    # batch, rather than per-batch (which would also be wasted work).
    set(_batch_size 500)
    set(_batch_start 0)
    list(LENGTH _OBJ_FILES _total)
    while(_batch_start LESS _total)
        math(EXPR _batch_end "${_batch_start} + ${_batch_size} - 1")
        if(_batch_end GREATER_EQUAL _total)
            math(EXPR _batch_end "${_total} - 1")
        endif()
        list(SUBLIST _OBJ_FILES ${_batch_start} ${_batch_size} _batch)
        execute_process(
            COMMAND "${_AR_EXE}" qc "${_LIB_PATH}" ${_batch}
            RESULT_VARIABLE _result
        )
        if(NOT _result EQUAL 0)
            message(FATAL_ERROR "ar qc failed with exit code ${_result}")
        endif()
        math(EXPR _batch_start "${_batch_end} + 1")
    endwhile()
    # Build the symbol index once, over every member from every batch
    # (equivalent to `ranlib`; `ar q` above intentionally skipped the
    # per-batch 's' so a duplicate-name member could never cause an index
    # built against only the LAST same-named member to silently win).
    execute_process(
        COMMAND "${_AR_EXE}" s "${_LIB_PATH}"
        RESULT_VARIABLE _result
    )
    if(NOT _result EQUAL 0)
        message(FATAL_ERROR "ar s (symbol index) failed with exit code ${_result}")
    endif()
    file(REMOVE "${_OBJ_LIST_FILE}")
endif()

# === Step 1b: fail closed if the archive is missing a required symbol ===
# An incomplete libtriton.a (whole object sets dropped by a CMakeLists.txt
# add_subdirectory() gap, or a member silently replaced by an `ar r`
# basename collision -- see above) must never be installed or cached: a
# missing symbol here only surfaces as a link error in a DOWNSTREAM
# consumer (libnd4jcpu.so), far from this script and far from the actual
# cause. These four are the ones a real link failure has already surfaced
# as missing; extend this list if another one surfaces rather
# than special-casing it at the consumer.
if(NOT WIN32)
    find_program(_NM_EXE nm HINTS ENV PATH)
    if(_NM_EXE)
        set(_REQUIRED_SYMBOLS
            "ModuleAxisInfoAnalysis.*update"
            "ModuleAxisInfoAnalysis.*initialize"
            "createDataFlowSolver"
            "addStringToModule"
        )
        # The Intel backend's SPIR-V emission entry point (TritonSPIRV, Intel fork
        # only); the lowering calls it for every Intel kernel (ADR-0193).
        if(EXISTS "${BINARY_DIR}/third_party/intel")
            list(APPEND _REQUIRED_SYMBOLS "triton::translateLLVMIRToSPIRV")
        endif()
        execute_process(
            COMMAND "${_NM_EXE}" -C --defined-only "${_LIB_PATH}"
            OUTPUT_VARIABLE _nm_output
            RESULT_VARIABLE _nm_result
        )
        if(NOT _nm_result EQUAL 0)
            message(FATAL_ERROR "nm failed to inspect ${_LIB_PATH} (exit ${_nm_result})")
        endif()
        set(_missing_symbols "")
        foreach(_sym IN LISTS _REQUIRED_SYMBOLS)
            string(REGEX MATCH "${_sym}" _found "${_nm_output}")
            if(NOT _found)
                list(APPEND _missing_symbols "${_sym}")
            endif()
        endforeach()
        if(_missing_symbols)
            message(FATAL_ERROR
                "Triton install: ${_LIB_PATH} is missing required symbol(s): "
                "${_missing_symbols}. This archive must never be installed or "
                "cached -- fix the CMakeLists.txt add_subdirectory()/archiving "
                "gap that dropped them (see patch_triton_cpu.cmake and this "
                "script's Step 1 comments) rather than skip this check.")
        endif()
        list(LENGTH _REQUIRED_SYMBOLS _required_symbol_count)
        message(STATUS "Triton: verified all ${_required_symbol_count} required symbols are defined in ${_LIB_PATH}")
    else()
        message(WARNING "Triton install: 'nm' not found; skipping the required-symbol fail-closed check")
    endif()
endif()

file(SIZE "${_LIB_PATH}" _lib_size)
math(EXPR _lib_size_mb "${_lib_size} / 1048576")
message(STATUS "Triton: created ${_LIB_PATH} (${_lib_size_mb} MB)")

# === Step 2: Copy core Triton headers ===
if(EXISTS "${SOURCE_DIR}/include/triton")
    file(COPY "${SOURCE_DIR}/include/triton" DESTINATION "${INSTALL_DIR}/include")
    message(STATUS "Triton: installed core source headers")
endif()

# Overlay generated headers from build dir
if(EXISTS "${BINARY_DIR}/include/triton")
    file(COPY "${BINARY_DIR}/include/triton/" DESTINATION "${INSTALL_DIR}/include/triton")
    message(STATUS "Triton: installed core generated headers")
endif()

# === Step 3: Copy NVIDIA backend headers ===
if(EXISTS "${BINARY_DIR}/third_party/nvidia/include")
    if(EXISTS "${SOURCE_DIR}/third_party/nvidia/include")
        file(GLOB _nvidia_src_dirs "${SOURCE_DIR}/third_party/nvidia/include/*")
        foreach(_dir ${_nvidia_src_dirs})
            file(COPY "${_dir}" DESTINATION "${INSTALL_DIR}/include")
        endforeach()
        message(STATUS "Triton: installed NVIDIA source headers")
    endif()
    file(GLOB _nvidia_build_dirs "${BINARY_DIR}/third_party/nvidia/include/*")
    foreach(_dir ${_nvidia_build_dirs})
        file(COPY "${_dir}" DESTINATION "${INSTALL_DIR}/include")
    endforeach()
    message(STATUS "Triton: installed NVIDIA generated headers")
endif()

# Create nvidia/include/ mirror for internal relative includes.
# Triton's NVIDIA headers use #include "nvidia/include/.../Passes.h.inc"
if(EXISTS "${INSTALL_DIR}/include/TritonNVIDIAGPUToLLVM")
    file(MAKE_DIRECTORY "${INSTALL_DIR}/include/nvidia/include")
    if(WIN32)
        # Windows: copy instead of symlink (symlinks require elevated privileges)
        if(EXISTS "${INSTALL_DIR}/include/TritonNVIDIAGPUToLLVM")
            file(COPY "${INSTALL_DIR}/include/TritonNVIDIAGPUToLLVM"
                 DESTINATION "${INSTALL_DIR}/include/nvidia/include")
        endif()
        if(EXISTS "${INSTALL_DIR}/include/NVGPUToLLVM")
            file(COPY "${INSTALL_DIR}/include/NVGPUToLLVM"
                 DESTINATION "${INSTALL_DIR}/include/nvidia/include")
        endif()
        if(EXISTS "${INSTALL_DIR}/include/Dialect")
            file(COPY "${INSTALL_DIR}/include/Dialect"
                 DESTINATION "${INSTALL_DIR}/include/nvidia/include")
        endif()
        message(STATUS "Triton: created nvidia/include/ copies for relative includes (Windows)")
    else()
        # Unix: use symlinks for efficiency
        # Remove any pre-existing directory/symlink to avoid CREATE_LINK failure
        if(EXISTS "${INSTALL_DIR}/include/nvidia/include/TritonNVIDIAGPUToLLVM")
            file(REMOVE_RECURSE "${INSTALL_DIR}/include/nvidia/include/TritonNVIDIAGPUToLLVM")
        endif()
        file(CREATE_LINK "../../TritonNVIDIAGPUToLLVM"
             "${INSTALL_DIR}/include/nvidia/include/TritonNVIDIAGPUToLLVM" SYMBOLIC)
        if(EXISTS "${INSTALL_DIR}/include/NVGPUToLLVM")
            if(EXISTS "${INSTALL_DIR}/include/nvidia/include/NVGPUToLLVM")
                file(REMOVE_RECURSE "${INSTALL_DIR}/include/nvidia/include/NVGPUToLLVM")
            endif()
            file(CREATE_LINK "../../NVGPUToLLVM"
                 "${INSTALL_DIR}/include/nvidia/include/NVGPUToLLVM" SYMBOLIC)
        endif()
        if(EXISTS "${INSTALL_DIR}/include/Dialect")
            if(EXISTS "${INSTALL_DIR}/include/nvidia/include/Dialect")
                file(REMOVE_RECURSE "${INSTALL_DIR}/include/nvidia/include/Dialect")
            endif()
            file(CREATE_LINK "../../Dialect"
                 "${INSTALL_DIR}/include/nvidia/include/Dialect" SYMBOLIC)
        endif()
        message(STATUS "Triton: created nvidia/include/ symlinks for relative includes")
    endif()
endif()

# === Step 4: Copy AMD backend headers ===
if(EXISTS "${BINARY_DIR}/third_party/amd/include")
    if(EXISTS "${SOURCE_DIR}/third_party/amd/include")
        file(GLOB _amd_src_dirs "${SOURCE_DIR}/third_party/amd/include/*")
        foreach(_dir ${_amd_src_dirs})
            file(COPY "${_dir}" DESTINATION "${INSTALL_DIR}/include")
        endforeach()
        message(STATUS "Triton: installed AMD source headers")
    endif()
    file(GLOB _amd_build_dirs "${BINARY_DIR}/third_party/amd/include/*")
    foreach(_dir ${_amd_build_dirs})
        file(COPY "${_dir}" DESTINATION "${INSTALL_DIR}/include")
    endforeach()
    message(STATUS "Triton: installed AMD generated headers")
endif()

# AMD headers contain relative includes rooted at third_party/amd/include/...
if(EXISTS "${INSTALL_DIR}/include/TritonAMDGPUToLLVM")
    file(MAKE_DIRECTORY "${INSTALL_DIR}/include/third_party/amd")
    if(WIN32)
        # Windows: copy the include dir contents
        file(GLOB _amd_install_dirs "${INSTALL_DIR}/include/TritonAMDGPU*")
        foreach(_dir ${_amd_install_dirs})
            file(COPY "${_dir}" DESTINATION "${INSTALL_DIR}/include/third_party/amd/include")
        endforeach()
        message(STATUS "Triton: created third_party/amd/include copy mirror (Windows)")
    else()
        file(CREATE_LINK "../../" "${INSTALL_DIR}/include/third_party/amd/include" SYMBOLIC)
        message(STATUS "Triton: created third_party/amd/include symlink mirror")
    endif()
endif()

# === Step 5: Optional Intel backend headers ===
if(EXISTS "${BINARY_DIR}/third_party/intel/include")
    if(EXISTS "${SOURCE_DIR}/third_party/intel/include")
        file(GLOB _intel_src_dirs "${SOURCE_DIR}/third_party/intel/include/*")
        foreach(_dir ${_intel_src_dirs})
            file(COPY "${_dir}" DESTINATION "${INSTALL_DIR}/include")
        endforeach()
        message(STATUS "Triton: installed Intel source headers")
    endif()
    file(GLOB _intel_build_dirs "${BINARY_DIR}/third_party/intel/include/*")
    foreach(_dir ${_intel_build_dirs})
        file(COPY "${_dir}" DESTINATION "${INSTALL_DIR}/include")
    endforeach()
    message(STATUS "Triton: installed Intel generated headers")
endif()

# Intel headers include each other through the fork's own include roots:
# "intel/include/..." (the Passes.h.inc includes, rooted at third_party/) and
# "third_party/intel/include/...". Mirror both onto the install include dir, the
# same way the NVIDIA and AMD roots are mirrored above (ADR-0193).
if(EXISTS "${BINARY_DIR}/third_party/intel/include")
    foreach(_intel_root IN ITEMS "intel" "third_party/intel")
        set(_intel_mirror "${INSTALL_DIR}/include/${_intel_root}/include")
        get_filename_component(_intel_mirror_parent "${_intel_mirror}" DIRECTORY)
        file(MAKE_DIRECTORY "${_intel_mirror_parent}")
        if(EXISTS "${_intel_mirror}" OR IS_SYMLINK "${_intel_mirror}")
            file(REMOVE_RECURSE "${_intel_mirror}")
        endif()
        if(WIN32)
            # Windows: copy (symlinks require elevated privileges).
            foreach(_intel_include_dir IN ITEMS "${SOURCE_DIR}/third_party/intel/include"
                                                "${BINARY_DIR}/third_party/intel/include")
                if(EXISTS "${_intel_include_dir}")
                    file(GLOB _intel_mirror_dirs "${_intel_include_dir}/*")
                    foreach(_dir ${_intel_mirror_dirs})
                        file(COPY "${_dir}" DESTINATION "${_intel_mirror}")
                    endforeach()
                endif()
            endforeach()
        else()
            # Relative to the link's own directory: include/intel -> include,
            # include/third_party/intel -> include.
            if(_intel_root STREQUAL "intel")
                file(CREATE_LINK "../" "${_intel_mirror}" SYMBOLIC)
            else()
                file(CREATE_LINK "../../" "${_intel_mirror}" SYMBOLIC)
            endif()
        endif()
    endforeach()
    message(STATUS "Triton: mirrored the Intel include roots (intel/include, third_party/intel/include)")

    # SPIRV-LLVM-Translator (LLVMSPIRVLib): the Intel backend FetchContent-builds
    # it under <build>/_deps, outside Step 1's object glob. TritonSPIRV in
    # libtriton.a calls it, so it ships beside libtriton.a and triton_interface
    # links it (Dependencies.cmake).
    file(GLOB_RECURSE _spirv_translator_libs
        "${BINARY_DIR}/_deps/*/libLLVMSPIRVLib.a"
        "${BINARY_DIR}/_deps/*/LLVMSPIRVLib.lib")
    list(LENGTH _spirv_translator_libs _spirv_translator_count)
    if(NOT _spirv_translator_count EQUAL 1)
        message(FATAL_ERROR
            "Triton install: the Intel backend was built, so exactly one LLVMSPIRVLib static library must exist "
            "under ${BINARY_DIR}/_deps; found ${_spirv_translator_count}: ${_spirv_translator_libs}")
    endif()
    file(COPY ${_spirv_translator_libs} DESTINATION "${INSTALL_DIR}/lib")
    message(STATUS "Triton: installed ${_spirv_translator_libs} into ${INSTALL_DIR}/lib")

    # The SYCL device library the fork links into every Intel kernel (compiler.py's extern_libs "libdevice"):
    # the __imf_* functions its math lowering calls exist only there. TritonLowering.cpp links it into each
    # kernel from a byte array, so libnd4j needs no file at run time (ADR-0193).
    set(_intel_libdevice "${SOURCE_DIR}/third_party/intel/backend/lib/libsycl-spir64-unknown-unknown.bc")
    if(NOT EXISTS "${_intel_libdevice}")
        message(FATAL_ERROR
            "Triton install: the Intel backend was built but its SYCL device library ${_intel_libdevice} is missing")
    endif()
    file(READ "${_intel_libdevice}" _intel_libdevice_hex HEX)
    string(LENGTH "${_intel_libdevice_hex}" _intel_libdevice_hex_length)
    if(_intel_libdevice_hex_length EQUAL 0)
        message(FATAL_ERROR "Triton install: the SYCL device library ${_intel_libdevice} is empty")
    endif()
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _intel_libdevice_bytes "${_intel_libdevice_hex}")
    file(MAKE_DIRECTORY "${INSTALL_DIR}/include/nd4j_triton")
    file(WRITE "${INSTALL_DIR}/include/nd4j_triton/intel_libdevice.inc"
        "// Generated by install_triton.cmake from ${_intel_libdevice}; do not edit.\n${_intel_libdevice_bytes}\n")
    math(EXPR _intel_libdevice_bytes_count "${_intel_libdevice_hex_length} / 2")
    message(STATUS "Triton: embedded the SYCL device library (${_intel_libdevice_bytes_count} bytes) as "
                   "${INSTALL_DIR}/include/nd4j_triton/intel_libdevice.inc")
endif()

# === Step 6: CPU backend headers (triton-lang/triton-cpu's third_party/cpu) ===
# Same source+generated overlay as the NVIDIA/AMD/Intel steps above: the CPU
# backend's TritonCPU dialect headers (third_party/cpu/include/triton/...) and
# any generated .inc files it produces under BINARY_DIR. Guarded by EXISTS
# exactly like the Intel step, so this is a no-op until a CPU-enabled Triton
# ExternalProject configure actually populates third_party/cpu (it does not
# today in every SOURCE_DIR -- a CPU-only build is this script's one new
# consumer, via HAVE_TRITON_CPU).
if(EXISTS "${BINARY_DIR}/third_party/cpu/include")
    if(EXISTS "${SOURCE_DIR}/third_party/cpu/include")
        file(GLOB _cpu_src_dirs "${SOURCE_DIR}/third_party/cpu/include/*")
        foreach(_dir ${_cpu_src_dirs})
            file(COPY "${_dir}" DESTINATION "${INSTALL_DIR}/include")
        endforeach()
        message(STATUS "Triton: installed CPU source headers")
    endif()
    file(GLOB _cpu_build_dirs "${BINARY_DIR}/third_party/cpu/include/*")
    foreach(_dir ${_cpu_build_dirs})
        file(COPY "${_dir}" DESTINATION "${INSTALL_DIR}/include")
    endforeach()
    message(STATUS "Triton: installed CPU generated headers")
endif()

message(STATUS "Triton custom install complete: ${_LIB_PATH}")
