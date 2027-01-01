################################################################################
# Native AMD ROCm/HIP Single-Source Backend Configuration
#
# Compiles libnd4j's existing `.cu` kernels directly for AMD RDNA 2/3/3.5/4 GPUs
# via HIP (`LANGUAGE HIP`) using `include/hip_shim/` + `include/gpu/HipRuntimeCompat.h`
# + `include/gpu/HipMmaPrimitives.cuh` without forking CUDA kernel sources.
#
# Toolchain & Windows HIP SDK hardening adapted from yassinsolim/caldera (MIT).
################################################################################

# Default RDNA 2 / 3 / 3.5 / 4 target set (mirrors Caldera hip-all-rdna).
set(SD_HIP_DEFAULT_ARCHITECTURES
    "gfx1201;gfx1200;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1030")

# Resolve the target HIP architecture list from explicit SD_HIP_ARCHITECTURES,
# CMake's CMAKE_HIP_ARCHITECTURES, or ROCm's AMDGPU_TARGETS / GPU_TARGETS.
function(sd_resolve_hip_architectures output_var)
    if(DEFINED SD_HIP_ARCHITECTURES AND NOT "${SD_HIP_ARCHITECTURES}" STREQUAL "")
        set(_hip_arches "${SD_HIP_ARCHITECTURES}")
    elseif(DEFINED CMAKE_HIP_ARCHITECTURES AND NOT "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
        set(_hip_arches "${CMAKE_HIP_ARCHITECTURES}")
    elseif(DEFINED AMDGPU_TARGETS AND NOT "${AMDGPU_TARGETS}" STREQUAL "")
        set(_hip_arches "${AMDGPU_TARGETS}")
    elseif(DEFINED GPU_TARGETS AND NOT "${GPU_TARGETS}" STREQUAL "")
        set(_hip_arches "${GPU_TARGETS}")
    else()
        set(_hip_arches "${SD_HIP_DEFAULT_ARCHITECTURES}")
    endif()
    set(${output_var} "${_hip_arches}" PARENT_SCOPE)
endfunction()

# Side-effect-free ROCm / AMD HIP SDK root resolution (Linux & Windows).
function(sd_resolve_hip_rocm_root explicit_root hip_compiler output_root)
    set(_root "")
    foreach(_cand IN ITEMS
            "${explicit_root}"
            "$ENV{ROCM_PATH}"
            "$ENV{HIP_PATH}"
            "$ENV{ROCM_DEVEL}")
        if(NOT "${_cand}" STREQUAL "" AND IS_DIRECTORY "${_cand}")
            file(TO_CMAKE_PATH "${_cand}" _root)
            break()
        endif()
    endforeach()

    if("${_root}" STREQUAL "" AND NOT "${hip_compiler}" STREQUAL "")
        get_filename_component(_hip_bin "${hip_compiler}" DIRECTORY)
        if(EXISTS "${_hip_bin}/../include/hip/hip_runtime.h")
            get_filename_component(_root "${_hip_bin}/.." ABSOLUTE)
        elseif(EXISTS "${_hip_bin}/../../../include/hip/hip_runtime.h")
            get_filename_component(_root "${_hip_bin}/../../.." ABSOLUTE)
        endif()
    endif()

    if("${_root}" STREQUAL "" AND NOT WIN32 AND IS_DIRECTORY "/opt/rocm")
        set(_root "/opt/rocm")
    endif()

    set(${output_root} "${_root}" PARENT_SCOPE)
endfunction()

# Resolve Windows HIP SDK device bitcode path, clang_rt builtins archive, and
# amdhip64*.dll runtime binaries (mitigates ROCm/TheRock#10710 blit-kernel init failure).
function(sd_resolve_hip_windows_sdk_layout rocm_root
         out_bitcode_dir out_clang_rt_lib out_runtime_dlls)
    set(_bitcode "")
    foreach(_bc_cand IN ITEMS
            "${rocm_root}/lib/llvm/amdgcn/bitcode"
            "${rocm_root}/amdgcn/bitcode")
        if(IS_DIRECTORY "${_bc_cand}")
            set(_bitcode "${_bc_cand}")
            break()
        endif()
    endforeach()

    set(_clang_rt "")
    file(GLOB _clang_rt_cands LIST_DIRECTORIES FALSE
        "${rocm_root}/lib/llvm/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib"
        "${rocm_root}/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
    list(SORT _clang_rt_cands)
    if(_clang_rt_cands)
        list(GET _clang_rt_cands 0 _clang_rt)
    endif()

    set(_dlls "")
    if(IS_DIRECTORY "${rocm_root}/bin")
        file(GLOB _dlls LIST_DIRECTORIES FALSE "${rocm_root}/bin/amdhip64*.dll")
        list(SORT _dlls)
    endif()

    set(${out_bitcode_dir} "${_bitcode}" PARENT_SCOPE)
    set(${out_clang_rt_lib} "${_clang_rt}" PARENT_SCOPE)
    set(${out_runtime_dlls} "${_dlls}" PARENT_SCOPE)
endfunction()

# Mark single-source `.cu` files for native HIP compilation when SD_HIP=ON.
function(sd_mark_hip_sources)
    if(SD_HIP)
        set_source_files_properties(${ARGN} PROPERTIES LANGUAGE HIP)
    endif()
endfunction()

# Configure CMake HIP language, include order (hip_shim first), PIC, Release -O3
# guard, and runtime interface target `sd_hip_runtime`.
function(setup_hip_environment)
    if(NOT SD_HIP)
        return()
    endif()

    sd_resolve_hip_architectures(_hip_arches)
    set(SD_HIP_ARCHITECTURES "${_hip_arches}" CACHE STRING
        "Target AMD RDNA/CDNA architectures for native HIP build" FORCE)
    set(CMAKE_HIP_ARCHITECTURES "${_hip_arches}" CACHE STRING
        "HIP architectures" FORCE)

    # Host compilers on non-PIE distros emit non-PIC objects that fail to link
    # under ROCm's PIE-default clang++/lld HIP linker.
    if(NOT DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON PARENT_SCOPE)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    endif()

    enable_language(HIP)
    set(CMAKE_HIP_STANDARD 17 PARENT_SCOPE)
    set(CMAKE_HIP_STANDARD_REQUIRED ON PARENT_SCOPE)
    set(CMAKE_HIP_EXTENSIONS OFF PARENT_SCOPE)

    find_package(hip REQUIRED)
    find_package(hipblas QUIET)
    find_package(hipblaslt QUIET)

    sd_resolve_hip_rocm_root("${ROCM_PATH}" "${CMAKE_HIP_COMPILER}" _hip_rocm_root)
    if("${_hip_rocm_root}" STREQUAL "")
        message(FATAL_ERROR
            "SD_HIP=ON requires ROCm / AMD HIP SDK (set ROCM_PATH or HIP_PATH)")
    endif()
    set(SD_HIP_ROCM_ROOT "${_hip_rocm_root}" PARENT_SCOPE)

    if(NOT TARGET sd_hip_runtime)
        add_library(sd_hip_runtime INTERFACE)
    endif()

    # Prepend hip_shim BEFORE ROCm headers so single-source `.cu` files including
    # <cuda_runtime.h>, <cublas_v2.h>, <cuda_fp8.h>, etc. compile natively via HIP.
    set(_hip_includes
        "${CMAKE_CURRENT_SOURCE_DIR}/include/hip_shim"
        "${_hip_rocm_root}/include")
    find_path(_sd_hipcub_include hipcub/block/block_merge_sort.hpp
              HINTS "${_hip_rocm_root}/include")
    if(_sd_hipcub_include AND NOT _sd_hipcub_include IN_LIST _hip_includes)
        list(APPEND _hip_includes "${_sd_hipcub_include}")
    endif()
    find_path(_sd_rocprim_include rocprim/rocprim.hpp
              HINTS "${_hip_rocm_root}/include" "${_sd_hipcub_include}")
    if(_sd_rocprim_include AND NOT _sd_rocprim_include IN_LIST _hip_includes)
        list(APPEND _hip_includes "${_sd_rocprim_include}")
    endif()
    target_include_directories(sd_hip_runtime INTERFACE ${_hip_includes})

    target_compile_definitions(sd_hip_runtime INTERFACE
        SD_HIP=1
        __HIP_PLATFORM_AMD__=1)

    # Guard against ROCm toolchains that omit CMAKE_HIP_FLAGS_RELEASE (silent -O0).
    target_compile_options(sd_hip_runtime INTERFACE
        $<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Release>>:-O3>
        $<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Release>>:-DNDEBUG>)

    if(WIN32)
        sd_resolve_hip_windows_sdk_layout(
            "${_hip_rocm_root}" _hip_bitcode _hip_clang_rt _hip_win_dlls)
        if(EXISTS "${_hip_rocm_root}/lib/amdhip64.lib")
            target_link_libraries(sd_hip_runtime INTERFACE "${_hip_rocm_root}/lib/amdhip64.lib")
        endif()
        if(_hip_clang_rt)
            target_link_libraries(sd_hip_runtime INTERFACE "${_hip_clang_rt}")
        endif()
        target_compile_options(sd_hip_runtime INTERFACE
            $<$<COMPILE_LANGUAGE:HIP>:--rocm-path=${_hip_rocm_root}>)
        if(_hip_bitcode)
            target_compile_options(sd_hip_runtime INTERFACE
                $<$<COMPILE_LANGUAGE:HIP>:--rocm-device-lib-path=${_hip_bitcode}>)
        endif()
        set(SD_HIP_WINDOWS_RUNTIME_DLLS "${_hip_win_dlls}" PARENT_SCOPE)
    else()
        target_link_libraries(sd_hip_runtime INTERFACE hip::host)
    endif()

    if(TARGET roc::hipblas)
        target_link_libraries(sd_hip_runtime INTERFACE roc::hipblas)
    endif()
    if(TARGET roc::hipblaslt)
        target_link_libraries(sd_hip_runtime INTERFACE roc::hipblaslt)
    endif()

    message(STATUS "✅ Native HIP configured: arches=${_hip_arches} (ROCm root: ${_hip_rocm_root})")
endfunction()
