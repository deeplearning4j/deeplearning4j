# cmake/ZludaConfiguration.cmake
# ZLUDA Transpiler Configuration for AMD GPU Support
#
# ZLUDA is a drop-in CUDA replacement that translates CUDA API calls to HIP
# for AMD GPUs through ROCm.
#
# This module provides:
#   - CMake-owned, pinned ZLUDA acquisition and build-input resolution
#   - MIOpen configuration for AMD (cuDNN alternative)
#   - CUDA ABI compatibility flags for the AMD ZLUDA runtime

include("${CMAKE_CURRENT_LIST_DIR}/PatchelfResolution.cmake")

function(zluda_find_first_existing output_var)
    set(_zluda_match "")
    foreach(_zluda_candidate IN LISTS ARGN)
        if(NOT "${_zluda_candidate}" STREQUAL "" AND EXISTS "${_zluda_candidate}")
            set(_zluda_match "${_zluda_candidate}")
            break()
        endif()
    endforeach()
    set(${output_var} "${_zluda_match}" PARENT_SCOPE)
endfunction()

# Resolve a runtime DSO by its exact packaged filename. CMake's find_library()
# may return a static archive when a development package has no shared object;
# static archives are link inputs, not loadable classifier runtimes.
function(resolve_zluda_rocm_shared_runtime rocm_root output_runtime)
    unset(_zluda_rocm_shared_runtime CACHE)
    unset(_zluda_rocm_shared_runtime)
    find_file(_zluda_rocm_shared_runtime
        NAMES ${ARGN}
        HINTS "${rocm_root}"
        PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu
        NO_DEFAULT_PATH)
    if(_zluda_rocm_shared_runtime)
        set(${output_runtime} "${_zluda_rocm_shared_runtime}" PARENT_SCOPE)
    else()
        set(${output_runtime} "" PARENT_SCOPE)
    endif()
    unset(_zluda_rocm_shared_runtime CACHE)
endfunction()

# Resolve the runtime independently from the link input. Official Windows
# packages contain nvcuda.dll but no import library: Windows builds link the
# CUDA SDK's ABI-compatible nvcuda.lib and ZLUDA replaces it at runtime through
# zluda.exe or the documented application-local DLL layout. Unix can link the
# ZLUDA shared object directly. Keeping this helper side-effect free also makes
# release layouts testable without configuring the complete native build.
function(resolve_zluda_runtime zluda_root windows_layout output_link output_runtime)
    set(_zluda_link "")
    if(windows_layout)
        set(_zluda_runtime "")
        foreach(_zluda_layout_root
                "${zluda_root}" "${zluda_root}/bin" "${zluda_root}/lib")
            if(EXISTS "${_zluda_layout_root}/nvcuda.dll"
                    AND EXISTS "${_zluda_layout_root}/nvcudart_hybrid64.dll"
                    AND EXISTS "${_zluda_layout_root}/zluda.exe"
                    AND EXISTS "${_zluda_layout_root}/zluda_redirect.dll")
                set(_zluda_runtime "${_zluda_layout_root}/nvcuda.dll")
                break()
            endif()
        endforeach()
    else()
        zluda_find_first_existing(_zluda_runtime
            "${zluda_root}/libcuda.so"
            "${zluda_root}/lib/libcuda.so"
            "${zluda_root}/lib64/libcuda.so"
            "${zluda_root}/libnvcuda.so"
            "${zluda_root}/lib/libnvcuda.so"
            "${zluda_root}/lib64/libnvcuda.so")
        set(_zluda_link "${_zluda_runtime}")
    endif()
    set(${output_link} "${_zluda_link}" PARENT_SCOPE)
    set(${output_runtime} "${_zluda_runtime}" PARENT_SCOPE)
endfunction()

# Locate the actual distribution directory below CMake's managed extraction
# root.  Release archives may add a top-level directory, so callers must not
# depend on archive layout details.
function(resolve_zluda_distribution_root extraction_root windows_layout output_root)
    if(windows_layout)
        file(GLOB_RECURSE _zluda_runtime_candidates LIST_DIRECTORIES FALSE
            "${extraction_root}/nvcuda.dll")
    else()
        file(GLOB_RECURSE _zluda_runtime_candidates LIST_DIRECTORIES FALSE
            "${extraction_root}/libcuda.so"
            "${extraction_root}/libnvcuda.so")
    endif()
    list(SORT _zluda_runtime_candidates)

    set(_zluda_distribution_root "")
    foreach(_zluda_runtime_candidate IN LISTS _zluda_runtime_candidates)
        get_filename_component(_zluda_candidate_root
            "${_zluda_runtime_candidate}" DIRECTORY)
        resolve_zluda_runtime("${_zluda_candidate_root}" "${windows_layout}"
            _zluda_candidate_link _zluda_candidate_runtime)
        if(_zluda_candidate_runtime)
            set(_zluda_distribution_root "${_zluda_candidate_root}")
            break()
        endif()
    endforeach()
    set(${output_root} "${_zluda_distribution_root}" PARENT_SCOPE)
endfunction()

# Return every shared library distributed beside the selected ZLUDA driver.
# The platform classifier must carry the complete pinned runtime, not merely the
# link input used while compiling libnd4j. Executables such as zluda.exe are not
# preloadable libraries and therefore remain outside this JavaCPP runtime list.
function(resolve_zluda_runtime_bundle zluda_root windows_layout
        output_libraries output_root)
    resolve_zluda_runtime("${zluda_root}" "${windows_layout}"
        _zluda_bundle_link _zluda_bundle_runtime)
    if(NOT _zluda_bundle_runtime)
        set(${output_libraries} "" PARENT_SCOPE)
        set(${output_root} "" PARENT_SCOPE)
        return()
    endif()

    get_filename_component(_zluda_bundle_root
        "${_zluda_bundle_runtime}" DIRECTORY)
    if(windows_layout)
        file(GLOB _zluda_bundle_libraries LIST_DIRECTORIES FALSE
            "${_zluda_bundle_root}/*.dll")
    else()
        file(GLOB _zluda_bundle_libraries LIST_DIRECTORIES FALSE
            "${_zluda_bundle_root}/*.so"
            "${_zluda_bundle_root}/*.so.*")
    endif()
    list(APPEND _zluda_bundle_libraries "${_zluda_bundle_runtime}")
    list(REMOVE_DUPLICATES _zluda_bundle_libraries)
    list(SORT _zluda_bundle_libraries)
    set(${output_libraries} "${_zluda_bundle_libraries}" PARENT_SCOPE)
    set(${output_root} "${_zluda_bundle_root}" PARENT_SCOPE)
endfunction()

# Select the CUDA ABI libraries implemented by the pinned ZLUDA distribution.
# Unix links these implementations directly. Windows uses CUDA SDK import
# libraries while the matching ZLUDA DLLs are staged application-local.
function(resolve_zluda_cuda_abi_libraries runtime_libraries
        output_libraries output_cudnn_libraries)
    # Link exactly one file per CUDA ABI family. Official ZLUDA archives carry
    # several compatibility symlinks for each implementation; passing every
    # alias to the linker is redundant and can make the selected SONAME depend
    # on archive ordering.
    set(_zluda_cublas "")
    set(_zluda_cublaslt "")
    set(_zluda_cusparse "")
    set(_zluda_cufft "")
    set(_zluda_cudnn_libraries "")
    if(NOT WIN32)
        foreach(_zluda_runtime IN LISTS runtime_libraries)
            get_filename_component(_zluda_runtime_name "${_zluda_runtime}" NAME)
            string(TOLOWER "${_zluda_runtime_name}" _zluda_runtime_lower)
            foreach(_zluda_family IN ITEMS cublas cublaslt cusparse cufft)
                if(_zluda_runtime_lower MATCHES
                        "^lib${_zluda_family}\\.so($|\\.)" AND
                   NOT _zluda_${_zluda_family})
                    set(_zluda_${_zluda_family} "${_zluda_runtime}")
                endif()
            endforeach()
            if(_zluda_runtime_lower MATCHES "^libcudnn\\.so($|\\.)")
                list(APPEND _zluda_cudnn_libraries "${_zluda_runtime}")
            endif()
        endforeach()
    endif()

    set(_zluda_abi_libraries "")
    foreach(_zluda_family IN ITEMS cublas cublaslt cusparse cufft)
        if(_zluda_${_zluda_family})
            list(APPEND _zluda_abi_libraries "${_zluda_${_zluda_family}}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _zluda_abi_libraries)
    list(REMOVE_DUPLICATES _zluda_cudnn_libraries)
    set(${output_libraries} "${_zluda_abi_libraries}" PARENT_SCOPE)
    set(${output_cudnn_libraries} "${_zluda_cudnn_libraries}" PARENT_SCOPE)
endfunction()

################################################################################
# Main ZLUDA Setup Function
################################################################################

# Run <tool> --version and require its first line to match <pattern>, so a
# configured path is proven to be the expected tool and to execute on this host.
# The check itself is dl4j_require_host_tool (PatchelfResolution.cmake): one
# definition, shared with patchelf resolution and the contract tooling.
function(zluda_require_host_tool label tool pattern)
    dl4j_require_host_tool("ZLUDA ${label}" "${tool}" "${pattern}")
endfunction()

# Build-host tools of the Linux ZLUDA classifier. ld.lld links the >2 GiB
# all-ops image (CudaConfiguration.cmake routes -fuse-ld=lld through
# ${CMAKE_BINARY_DIR}/dl4j_lld) and patchelf gives every bundled runtime an
# $ORIGIN RUNPATH (StageSharedRuntime.cmake). Release workers provision both and
# attest them as DL4J_ZLUDA_LINKER / DL4J_ZLUDA_PATCHELF (build-platform.py), so
# those are authoritative when set. Otherwise the linker is the selected ROCm
# SDK's own LLVM ld.lld (TheRock lib/llvm, legacy llvm layout) and patchelf is
# the pinned build dependency. Nothing is taken from PATH or from a cached
# find_program() result, so an earlier configure in another environment cannot
# leave a stale tool behind.
function(resolve_zluda_host_tools rocm_path out_linker out_patchelf)
    set(_zluda_linker "$ENV{DL4J_ZLUDA_LINKER}")
    if(_zluda_linker STREQUAL "")
        if(NOT rocm_path)
            message(FATAL_ERROR
                "Linux ZLUDA builds need ld.lld: no ROCm SDK was selected and "
                "DL4J_ZLUDA_LINKER is unset")
        endif()
        foreach(_zluda_sdk_linker IN ITEMS
                "${rocm_path}/lib/llvm/bin/ld.lld" "${rocm_path}/llvm/bin/ld.lld")
            if(EXISTS "${_zluda_sdk_linker}" AND NOT IS_DIRECTORY "${_zluda_sdk_linker}")
                set(_zluda_linker "${_zluda_sdk_linker}")
                break()
            endif()
        endforeach()
        if(_zluda_linker STREQUAL "")
            message(FATAL_ERROR
                "Linux ZLUDA builds need ld.lld: the selected ROCm SDK '${rocm_path}' "
                "ships no lib/llvm/bin/ld.lld or llvm/bin/ld.lld; set DL4J_ZLUDA_LINKER")
        endif()
    endif()
    zluda_require_host_tool("linker" "${_zluda_linker}" "LLD [0-9]")

    # patchelf: the one resolution order (explicit, DL4J_ZLUDA_PATCHELF, then the
    # pinned download) and its run-check are dl4j_resolve_patchelf, PatchelfResolution.cmake.
    dl4j_resolve_patchelf(_zluda_patchelf "${CMAKE_BINARY_DIR}")

    set(${out_linker} "${_zluda_linker}" PARENT_SCOPE)
    set(${out_patchelf} "${_zluda_patchelf}" PARENT_SCOPE)
endfunction()

function(setup_zluda)
    set(HAVE_ZLUDA FALSE PARENT_SCOPE)
    set(ZLUDA_TARGET_BACKEND "" PARENT_SCOPE)

    if(NOT SD_ZLUDA)
        message(STATUS "ZLUDA: Disabled (SD_ZLUDA=${SD_ZLUDA})")
        return()
    endif()

    print_status_colored("INFO" "=== ZLUDA Transpiler Configuration ===")

    # ZLUDA is a native dependency.  Dependencies.cmake owns the pinned asset,
    # checksum, download cache, and extraction; release orchestration supplies
    # no filesystem root and consumers need no loader environment variable.
    setup_zluda_download(ZLUDA_MANAGED_ROOT)
    resolve_zluda_distribution_root(
        "${ZLUDA_MANAGED_ROOT}" "${WIN32}" ZLUDA_DISTRIBUTION_ROOT)

    set(ZLUDA_LINK_LIBRARY "")
    set(ZLUDA_RUNTIME_LIBRARY "")
    set(ZLUDA_RUNTIME_LIBRARIES "")
    set(ZLUDA_RUNTIME_ROOT "")
    set(ZLUDA_CUDA_ABI_LIBRARIES "")
    set(ZLUDA_CUDNN_RUNTIME_LIBRARIES "")
    if(ZLUDA_DISTRIBUTION_ROOT)
        resolve_zluda_runtime("${ZLUDA_DISTRIBUTION_ROOT}" "${WIN32}"
            ZLUDA_LINK_LIBRARY ZLUDA_RUNTIME_LIBRARY)
        resolve_zluda_runtime_bundle(
            "${ZLUDA_DISTRIBUTION_ROOT}" "${WIN32}"
            ZLUDA_RUNTIME_LIBRARIES ZLUDA_RUNTIME_ROOT)
    endif()

    # Preserve the historic variable for consumers that report or inspect it.
    set(ZLUDA_LIBRARY "${ZLUDA_LINK_LIBRARY}")
    if(NOT ZLUDA_LIBRARY)
        set(ZLUDA_LIBRARY "${ZLUDA_RUNTIME_LIBRARY}")
    endif()

    if(NOT ZLUDA_RUNTIME_LIBRARY)
        message(FATAL_ERROR
            "Pinned ZLUDA ${SD_ZLUDA_VERSION} contains no valid ${CMAKE_SYSTEM_NAME} runtime")
    endif()

    resolve_zluda_cuda_abi_libraries("${ZLUDA_RUNTIME_LIBRARIES}"
        ZLUDA_CUDA_ABI_LIBRARIES ZLUDA_CUDNN_RUNTIME_LIBRARIES)
    if(NOT WIN32)
        foreach(_zluda_required_abi IN ITEMS cublas cublaslt cusparse)
            set(_zluda_required_found FALSE)
            foreach(_zluda_abi_library IN LISTS ZLUDA_CUDA_ABI_LIBRARIES)
                get_filename_component(_zluda_abi_name
                    "${_zluda_abi_library}" NAME)
                string(TOLOWER "${_zluda_abi_name}" _zluda_abi_lower)
                if(_zluda_abi_lower MATCHES
                        "^lib${_zluda_required_abi}\\.so($|\\.)")
                    set(_zluda_required_found TRUE)
                    break()
                endif()
            endforeach()
            if(NOT _zluda_required_found)
                message(FATAL_ERROR
                    "Pinned ZLUDA runtime is missing AMD-backed CUDA ABI library ${_zluda_required_abi}")
            endif()
        endforeach()
        if(NOT ZLUDA_CUDNN_RUNTIME_LIBRARIES)
            message(FATAL_ERROR
                "Pinned ZLUDA runtime is missing its AMD-backed cuDNN ABI libraries")
        endif()
    endif()

    message(STATUS "Found ZLUDA runtime: ${ZLUDA_RUNTIME_LIBRARY}")
    if(ZLUDA_LINK_LIBRARY)
        message(STATUS "Found ZLUDA link library: ${ZLUDA_LINK_LIBRARY}")
        get_filename_component(ZLUDA_LIB_DIR "${ZLUDA_LINK_LIBRARY}" DIRECTORY)
    else()
        message(STATUS "Windows will link the CUDA SDK driver import library")
        get_filename_component(ZLUDA_LIB_DIR "${ZLUDA_RUNTIME_LIBRARY}" DIRECTORY)
    endif()
    set(ZLUDA_LIB_DIR "${ZLUDA_LIB_DIR}" PARENT_SCOPE)
    set(ZLUDA_LIBRARY "${ZLUDA_LIBRARY}" PARENT_SCOPE)
    set(ZLUDA_LINK_LIBRARY "${ZLUDA_LINK_LIBRARY}" PARENT_SCOPE)
    set(ZLUDA_RUNTIME_LIBRARY "${ZLUDA_RUNTIME_LIBRARY}" PARENT_SCOPE)
    set(ZLUDA_RUNTIME_LIBRARIES "${ZLUDA_RUNTIME_LIBRARIES}" PARENT_SCOPE)
    set(ZLUDA_RUNTIME_ROOT "${ZLUDA_RUNTIME_ROOT}" PARENT_SCOPE)
    set(ZLUDA_CUDA_ABI_LIBRARIES
        "${ZLUDA_CUDA_ABI_LIBRARIES}" PARENT_SCOPE)
    set(ZLUDA_CUDNN_RUNTIME_LIBRARIES
        "${ZLUDA_CUDNN_RUNTIME_LIBRARIES}" PARENT_SCOPE)

    if(NOT (SD_ZLUDA_TARGET STREQUAL "AMD" OR SD_ZLUDA_TARGET STREQUAL "amd"))
        message(FATAL_ERROR
            "The published ZLUDA backend is AMD-only; set SD_ZLUDA_TARGET=AMD")
    endif()
    set(ZLUDA_TARGET_BACKEND "AMD" PARENT_SCOPE)
    set(ZLUDA_TARGET_BACKEND "AMD")
    message(STATUS "ZLUDA target: AMD (ROCm/HIP)")
    setup_zluda_amd()
    foreach(_zluda_amd_variable
            ROCM_PATH ROCM_INCLUDE_DIR ROCM_LIB_DIR ROCM_HIP_RUNTIME_LIBRARY
            ROCM_HSA_RUNTIME_LIBRARY ROCM_HSAKMT_RUNTIME_LIBRARY HAVE_MIOPEN
            ZLUDA_MIOPEN_HELPERS_ENABLED MIOPEN_LIBRARY MIOPEN_INCLUDE_DIR
            ROCM_COMGR_LIBRARY ROCM_COMGR_INCLUDE_DIR
            ZLUDA_HSAKMT_REQUIRED)
        set(${_zluda_amd_variable} "${${_zluda_amd_variable}}" PARENT_SCOPE)
    endforeach()

    # ZLUDA's NVML replacement (libnvml.so) is a standalone monitoring shim that
    # is hard-linked to ROCm SMI (librocm_smi64.so). Nothing in the CUDA ABI
    # chain libnd4j loads depends on it (libnvcuda needs HIP, libcublas rocBLAS,
    # libcudnn MIOpen) and DL4J has no NVML consumer. ROCm Core SDK 10 publishes
    # only AMD SMI (libamd_smi), so on such an SDK the shim cannot load and the
    # classifier's runtime closure cannot be completed with it. Carry the shim
    # exactly when the selected ROCm provides ROCm SMI.
    if(NOT WIN32)
        set(_zluda_rocm_smi_runtime "")
        if(ROCM_PATH)
            file(GLOB _zluda_rocm_smi_runtime LIST_DIRECTORIES FALSE
                "${ROCM_PATH}/lib/librocm_smi64.so*"
                "${ROCM_PATH}/lib64/librocm_smi64.so*"
                "${ROCM_PATH}/lib/x86_64-linux-gnu/librocm_smi64.so*")
        endif()
        if(NOT _zluda_rocm_smi_runtime)
            # The shim is shipped under several ABI names (libnvml.so plus the
            # libnvidia-ml.so / libnvidia-ml.so.1 aliases), so match on the
            # file each entry resolves to, not on the entry's own name.
            set(_zluda_runtime_libraries_without_nvml "")
            set(_zluda_nvml_entries "")
            foreach(_zluda_runtime_entry IN LISTS ZLUDA_RUNTIME_LIBRARIES)
                get_filename_component(_zluda_runtime_entry_real
                    "${_zluda_runtime_entry}" REALPATH)
                get_filename_component(_zluda_runtime_entry_real_name
                    "${_zluda_runtime_entry_real}" NAME)
                if(_zluda_runtime_entry_real_name MATCHES "^libnvml\\.so(\\.[0-9.]+)?$")
                    list(APPEND _zluda_nvml_entries "${_zluda_runtime_entry}")
                else()
                    list(APPEND _zluda_runtime_libraries_without_nvml
                        "${_zluda_runtime_entry}")
                endif()
            endforeach()
            if(_zluda_nvml_entries)
                message(STATUS
                    "ZLUDA NVML shim not bundled (${_zluda_nvml_entries}): it requires "
                    "ROCm SMI (librocm_smi64), which the selected ROCm '${ROCM_PATH}' "
                    "does not provide")
            endif()
            set(ZLUDA_RUNTIME_LIBRARIES "${_zluda_runtime_libraries_without_nvml}")
            set(ZLUDA_RUNTIME_LIBRARIES "${ZLUDA_RUNTIME_LIBRARIES}" PARENT_SCOPE)
        endif()
    endif()

    # StageSharedRuntime needs the selected ROCm's rocBLAS/MIOpen kernel-resource
    # contract: legacy SDKs ship rocblas/library/TensileLibrary.dat, TheRock Core
    # SDKs (ROCm 10+) ship <group>_lib_<gfx>.kpack under <root>/.kpack instead.
    # Release workers attest it through DL4J_ROCM_RESOURCE_FORMAT / DL4J_ROCM_ARCH /
    # DL4J_ROCM_KERNEL_PACK_GROUPS; when they are absent the SDK this function
    # selected is the authority, so read the contract from its layout.
    set(DL4J_ROCM_RESOURCE_FORMAT "$ENV{DL4J_ROCM_RESOURCE_FORMAT}")
    set(DL4J_ROCM_RUNTIME_ARCH "$ENV{DL4J_ROCM_ARCH}")
    set(DL4J_ROCM_KERNEL_PACK_GROUPS "$ENV{DL4J_ROCM_KERNEL_PACK_GROUPS}")
    if(DL4J_ROCM_RESOURCE_FORMAT STREQUAL "" AND ROCM_PATH AND IS_DIRECTORY "${ROCM_PATH}/.kpack")
        file(GLOB _zluda_blas_kpacks LIST_DIRECTORIES FALSE "${ROCM_PATH}/.kpack/blas_lib_*.kpack")
        set(_zluda_kpack_architectures "")
        foreach(_zluda_blas_kpack IN LISTS _zluda_blas_kpacks)
            get_filename_component(_zluda_blas_kpack_name "${_zluda_blas_kpack}" NAME)
            string(REGEX REPLACE "^blas_lib_(.+)\\.kpack$" "\\1" _zluda_kpack_architecture
                "${_zluda_blas_kpack_name}")
            list(APPEND _zluda_kpack_architectures "${_zluda_kpack_architecture}")
        endforeach()
        list(REMOVE_DUPLICATES _zluda_kpack_architectures)
        if(DL4J_ROCM_RUNTIME_ARCH STREQUAL "")
            list(LENGTH _zluda_kpack_architectures _zluda_kpack_architecture_count)
            if(NOT _zluda_kpack_architecture_count EQUAL 1)
                message(FATAL_ERROR
                    "ROCm '${ROCM_PATH}' ships rocBLAS kernel packs for "
                    "'${_zluda_kpack_architectures}'; set DL4J_ROCM_ARCH to the target architecture")
            endif()
            set(DL4J_ROCM_RUNTIME_ARCH "${_zluda_kpack_architectures}")
        endif()
        set(DL4J_ROCM_RESOURCE_FORMAT "kpack")
        if(DL4J_ROCM_KERNEL_PACK_GROUPS STREQUAL "")
            # rocBLAS backs ZLUDA's cuBLAS; MIOpen backs its cuDNN when the MIOpen
            # helpers are compiled. Each staged library needs its own device pack.
            set(DL4J_ROCM_KERNEL_PACK_GROUPS "blas")
            if(HAVE_MIOPEN)
                string(APPEND DL4J_ROCM_KERNEL_PACK_GROUPS ",miopen")
            endif()
        endif()
        message(STATUS
            "ROCm runtime resources: kpack, arch ${DL4J_ROCM_RUNTIME_ARCH}, "
            "groups ${DL4J_ROCM_KERNEL_PACK_GROUPS} (from ${ROCM_PATH}/.kpack)")
    endif()
    set(DL4J_ROCM_RESOURCE_FORMAT "${DL4J_ROCM_RESOURCE_FORMAT}" PARENT_SCOPE)
    set(DL4J_ROCM_RUNTIME_ARCH "${DL4J_ROCM_RUNTIME_ARCH}" PARENT_SCOPE)
    set(DL4J_ROCM_KERNEL_PACK_GROUPS "${DL4J_ROCM_KERNEL_PACK_GROUPS}" PARENT_SCOPE)

    if(NOT WIN32)
        resolve_zluda_host_tools("${ROCM_PATH}" ZLUDA_LINKER ZLUDA_PATCHELF)
        # GCC resolves -fuse-ld=lld by the name "ld.lld" on its program path at
        # link time, so expose exactly the resolved linker through the private -B
        # directory that build_cuda_compiler_flags() put on the link line.
        set(_zluda_lld_dir "${CMAKE_BINARY_DIR}/dl4j_lld")
        file(MAKE_DIRECTORY "${_zluda_lld_dir}")
        file(CREATE_LINK "${ZLUDA_LINKER}" "${_zluda_lld_dir}/ld.lld" SYMBOLIC)
        set(ZLUDA_LINKER "${ZLUDA_LINKER}" PARENT_SCOPE)
        set(ZLUDA_PATCHELF "${ZLUDA_PATCHELF}" PARENT_SCOPE)
    endif()

    # nd4j-zluda's runtime-package verifier checks the staged closure against the
    # decision this configure made for the selected SDK instead of re-deriving it:
    # whether the ROCt thunk (libhsakmt) is a separate runtime or is consolidated
    # into libhsa-runtime64 (ROCm 10 TheRock). Release workers pin that decision
    # through DL4J_ZLUDA_REQUIRE_HSAKMT, which setup_zluda_amd() applies before any
    # SDK detection, so for them this record equals their attestation.
    if(ZLUDA_HSAKMT_REQUIRED)
        set(_zluda_contract_hsakmt "true")
    else()
        set(_zluda_contract_hsakmt "false")
    endif()
    # The ROCm release this build compiled and staged against, read from the
    # selected SDK's own rocm-core version header. nd4j-zluda stamps it into the
    # classifier jar's ND4J-ZLUDA-ROCm-Version and rejects a release attestation
    # (DL4J_ROCM_VERSION) that names a different SDK. Empty when the SDK ships no
    # rocm-core header; the verifier then stamps the release's -Drocm.version.
    set(_zluda_contract_rocm_version "")
    set(_zluda_rocm_version_header "${ROCM_PATH}/include/rocm-core/rocm_version.h")
    if(ROCM_PATH AND EXISTS "${_zluda_rocm_version_header}")
        file(STRINGS "${_zluda_rocm_version_header}" _zluda_rocm_version_lines
             REGEX "^#define[ \t]+ROCM_VERSION_(MAJOR|MINOR|PATCH)[ \t]+[0-9]+")
        set(_zluda_rocm_version_parts "")
        foreach(_zluda_rocm_part IN ITEMS MAJOR MINOR PATCH)
            set(_zluda_rocm_part_value "")
            foreach(_zluda_rocm_version_line IN LISTS _zluda_rocm_version_lines)
                if(_zluda_rocm_version_line MATCHES "ROCM_VERSION_${_zluda_rocm_part}[ \t]+([0-9]+)")
                    set(_zluda_rocm_part_value "${CMAKE_MATCH_1}")
                endif()
            endforeach()
            if(_zluda_rocm_part_value STREQUAL "")
                message(FATAL_ERROR
                    "ROCm version header '${_zluda_rocm_version_header}' defines no "
                    "ROCM_VERSION_${_zluda_rocm_part}")
            endif()
            list(APPEND _zluda_rocm_version_parts "${_zluda_rocm_part_value}")
        endforeach()
        list(JOIN _zluda_rocm_version_parts "." _zluda_contract_rocm_version)
        message(STATUS "ZLUDA ROCm SDK version: ${_zluda_contract_rocm_version} (${_zluda_rocm_version_header})")
    endif()
    # Triton kernel disk cache identity (MainBuildFlow.cmake configure_triton_lowering_abi): when the
    # dispatcher compiles the amd_comgr AMDGCN->HSACO link (setup_zluda_amd staged <amd_comgr/amd_comgr.h> for
    # TritonLowering.cpp), the ROCm release that comgr comes from shapes every stored HSACO. Published as
    # the release version only (possibly empty: the consumer fails closed), never a path, so the key stays
    # portable across machines.
    if(ROCM_COMGR_INCLUDE_DIR)
        set_property(GLOBAL PROPERTY SD_TRITON_AMD_COMGR_ROCM_VERSION "${_zluda_contract_rocm_version}")
    endif()
    file(WRITE "${CMAKE_BINARY_DIR}/zluda-runtime-contract.properties"
        "# Written by ZludaConfiguration.cmake setup_zluda() for nd4j-zluda's\n"
        "# verify-zluda-cmake-runtime-package. Regenerated on every configure.\n"
        "rocm.path=${ROCM_PATH}\n"
        "rocm.version=${_zluda_contract_rocm_version}\n"
        "hsakmt.required=${_zluda_contract_hsakmt}\n")

    set(HAVE_ZLUDA TRUE PARENT_SCOPE)
    add_compile_definitions(HAVE_ZLUDA=1)
    add_compile_definitions(ZLUDA_TARGET_${ZLUDA_TARGET_BACKEND}=1)
    # A ZLUDA artifact remains a CUDA build. Never select a HIP platform at
    # directory scope: AMD-native translation units must opt in explicitly so
    # CUDA and ROCm cannot declare their vector types in the same source file.

    print_status_colored("SUCCESS" "ZLUDA configuration complete (target: ${ZLUDA_TARGET_BACKEND})")
endfunction()

################################################################################
# AMD-specific ZLUDA Configuration (ROCm/HIP backend)
################################################################################

function(setup_zluda_amd)
    message(STATUS "Configuring ZLUDA for AMD GPUs...")

    # Do not pre-seed find_library/find_path outputs with empty strings.
    # CMake treats any defined value other than *-NOTFOUND as resolved and
    # skips the filesystem search entirely.
    set(HAVE_MIOPEN FALSE)
    set(ZLUDA_MIOPEN_HELPERS_ENABLED FALSE)
    # Default fails closed (TRUE); the auto-detection below (after
    # ROCM_HSAKMT_RUNTIME_LIBRARY is resolved) overrides this from what the
    # selected ROCm SDK actually packages, unless DL4J_ZLUDA_REQUIRE_HSAKMT
    # pins an explicit decision -- in which case auto-detection is skipped
    # entirely and this env var is the only thing that can change the result.
    set(ZLUDA_HSAKMT_REQUIRED TRUE)
    set(_zluda_hsakmt_required_overridden FALSE)
    if(DEFINED ENV{DL4J_ZLUDA_REQUIRE_HSAKMT} AND
       NOT "$ENV{DL4J_ZLUDA_REQUIRE_HSAKMT}" STREQUAL "")
        set(_zluda_hsakmt_required_overridden TRUE)
        string(TOLOWER "$ENV{DL4J_ZLUDA_REQUIRE_HSAKMT}"
            _zluda_hsakmt_required)
        if(_zluda_hsakmt_required MATCHES "^(0|off|false)$")
            set(ZLUDA_HSAKMT_REQUIRED FALSE)
        elseif(NOT _zluda_hsakmt_required MATCHES "^(1|on|true)$")
            message(FATAL_ERROR
                "DL4J_ZLUDA_REQUIRE_HSAKMT must be 0/1, OFF/ON, or FALSE/TRUE")
        endif()
    endif()

    # Find ROCm installation
    # ROCM_PATH is the sole version selector. Keep the unversioned /opt/rocm
    # symlink only as a conventional fallback; release workers set ROCM_PATH to
    # the attested, versioned SDK root before configuring CMake. A host with no
    # system ROCm install (no ROCM_PATH/ROCM_HOME/HIP_PATH env var, no /opt/rocm)
    # can still provision ROCm through this project's own dep-cache convention
    # (~/.libnd4j/dep-cache/rocm-<version>-<gfx>/install, the same root
    # Dependencies.cmake's setup_miopen_download() comment already documents) --
    # glob every such install and add it as a lower-priority fallback so this
    # function finds it instead of silently deciding "ROCm not found" and
    # leaving HAVE_MIOPEN FALSE despite a valid, already-installed SDK.
    file(GLOB _rocm_dep_cache_candidates
        "$ENV{HOME}/.libnd4j/dep-cache/rocm-*/install")
    list(SORT _rocm_dep_cache_candidates COMPARE NATURAL ORDER DESCENDING)
    set(ROCM_SEARCH_PATHS
        $ENV{ROCM_PATH}
        $ENV{ROCM_HOME}
        $ENV{HIP_PATH}
        ${ROCM_PATH}
        /opt/rocm
        ${_rocm_dep_cache_candidates}
    )

    set(_zluda_selected_rocm_path "")
    foreach(_rocm_candidate IN LISTS ROCM_SEARCH_PATHS)
        if(NOT "${_rocm_candidate}" STREQUAL "" AND
           EXISTS "${_rocm_candidate}/include/hip/hip_runtime.h")
            get_filename_component(_zluda_selected_rocm_path
                "${_rocm_candidate}" REALPATH)
            break()
        endif()
    endforeach()
    unset(ROCM_PATH CACHE)
    set(ROCM_PATH "${_zluda_selected_rocm_path}")

    if(ROCM_PATH)
        message(STATUS "Found ROCm: ${ROCM_PATH}")
        set(ROCM_INCLUDE_DIR "${ROCM_PATH}/include")
        set(ROCM_LIB_DIR "${ROCM_PATH}/lib")

        if(NOT WIN32)
            foreach(_rocm_cached_lookup IN ITEMS
                    ROCM_HIP_RUNTIME_LIBRARY ROCM_HSA_RUNTIME_LIBRARY
                    ROCM_HSAKMT_RUNTIME_LIBRARY ROCM_COMGR_LIBRARY
                    ROCM_COMGR_INCLUDE_DIR)
                unset(${_rocm_cached_lookup} CACHE)
                unset(${_rocm_cached_lookup})
            endforeach()
            find_library(ROCM_HIP_RUNTIME_LIBRARY
                NAMES amdhip64
                HINTS ${ROCM_PATH}
                PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu
                NO_DEFAULT_PATH
            )
            find_library(ROCM_HSA_RUNTIME_LIBRARY
                NAMES hsa-runtime64 libhsa-runtime64.so.1
                HINTS ${ROCM_PATH}
                PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu
                NO_DEFAULT_PATH
            )
            resolve_zluda_rocm_shared_runtime(
                "${ROCM_PATH}" ROCM_HSAKMT_RUNTIME_LIBRARY
                libhsakmt.so.1 libhsakmt.so)

            # Decide ZLUDA_HSAKMT_REQUIRED from what this SDK actually ships, unless
            # DL4J_ZLUDA_REQUIRE_HSAKMT already pinned an explicit answer above. A shared
            # libhsakmt DSO just resolved above means the normal, older ROCm layout applies
            # and the requirement stays TRUE. Its absence is ambiguous on its own (it could
            # mean no hsakmt at all, or a newer ROCm Core SDK that consolidated the KFD ioctl
            # thunk into libhsa-runtime64 and kept only a vestigial static libhsakmt.a as a
            # link input, never a loadable runtime) -- resolve that ambiguity by checking for
            # the static archive plus the already-resolved ROCR runtime together: both
            # present means the consolidated layout, so hsakmt is satisfied by
            # ROCM_HSA_RUNTIME_LIBRARY and no longer required; neither the shared DSO nor
            # that combination means an unrecognized/unpackaged SDK, so this keeps failing
            # closed exactly as before.
            if(NOT _zluda_hsakmt_required_overridden AND NOT ROCM_HSAKMT_RUNTIME_LIBRARY)
                find_file(_zluda_rocm_static_hsakmt
                    NAMES libhsakmt.a
                    HINTS "${ROCM_PATH}"
                    PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu
                    NO_DEFAULT_PATH)
                if(_zluda_rocm_static_hsakmt AND ROCM_HSA_RUNTIME_LIBRARY)
                    set(ZLUDA_HSAKMT_REQUIRED FALSE)
                endif()
                unset(_zluda_rocm_static_hsakmt CACHE)
                unset(_zluda_rocm_static_hsakmt)
            endif()
            find_library(ROCM_COMGR_LIBRARY
                NAMES amd_comgr
                HINTS ${ROCM_PATH}
                PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu
                NO_DEFAULT_PATH
            )
            find_path(ROCM_COMGR_INCLUDE_DIR
                NAMES amd_comgr/amd_comgr.h
                HINTS ${ROCM_PATH}
                PATH_SUFFIXES include
                NO_DEFAULT_PATH
            )

            # Only the isolated host API TU sees HIP. The CUDA-facing Triton
            # lowering (TritonLowering.cpp, split from TritonTargetDispatch.cpp
            # by ADR-0191) still uses COMGR for AMDGCN-to-HSACO linking.
            set(_ZLUDA_TRITON_TARGET_SOURCE
                "${CMAKE_CURRENT_SOURCE_DIR}/include/graph/gpu/TritonLowering.cpp")
            set(_ZLUDA_TRITON_HIP_SOURCE
                "${CMAKE_CURRENT_SOURCE_DIR}/include/graph/gpu/TritonHipDispatch.cpp")
            if(ROCM_HIP_RUNTIME_LIBRARY)
                set_property(SOURCE "${_ZLUDA_TRITON_HIP_SOURCE}" APPEND
                    PROPERTY COMPILE_DEFINITIONS "__HIP_PLATFORM_AMD__=1")
                set_property(SOURCE "${_ZLUDA_TRITON_HIP_SOURCE}" APPEND
                    PROPERTY INCLUDE_DIRECTORIES "${ROCM_INCLUDE_DIR}")
                if(ROCM_COMGR_INCLUDE_DIR)
                    # The dispatcher needs only <amd_comgr/amd_comgr.h>. ROCM_COMGR_INCLUDE_DIR
                    # is the whole ROCm include root, which also ships third-party headers
                    # (flatbuffers 2x.9 in ROCm 10.1), and a source-level include directory is
                    # searched before the target's own, so exposing the root shadowed libnd4j's
                    # pinned flatbuffers and failed the generated-header version assertion.
                    # Stage just the amd_comgr directory and expose that.
                    set(_ZLUDA_COMGR_STAGED_INCLUDE "${CMAKE_BINARY_DIR}/zluda_comgr_include")
                    file(MAKE_DIRECTORY "${_ZLUDA_COMGR_STAGED_INCLUDE}")
                    file(COPY "${ROCM_COMGR_INCLUDE_DIR}/amd_comgr"
                        DESTINATION "${_ZLUDA_COMGR_STAGED_INCLUDE}")
                    set_property(SOURCE "${_ZLUDA_TRITON_TARGET_SOURCE}" APPEND
                        PROPERTY INCLUDE_DIRECTORIES "${_ZLUDA_COMGR_STAGED_INCLUDE}")
                endif()
                set_source_files_properties("${_ZLUDA_TRITON_TARGET_SOURCE}" PROPERTIES
                    SKIP_UNITY_BUILD_INCLUSION ON)
            endif()

            # HIP, HSA, and ROCt are one versioned ROCm user-space contract. Resolve
            # all three below the selected SDK so a classifier cannot combine
            # newer HIP/HSA libraries with an older host HSA or ROCt thunk.
            get_filename_component(_rocm_path_real "${ROCM_PATH}" REALPATH)
            foreach(_rocm_runtime_variable IN ITEMS
                    ROCM_HIP_RUNTIME_LIBRARY ROCM_HSA_RUNTIME_LIBRARY
                    ROCM_HSAKMT_RUNTIME_LIBRARY ROCM_COMGR_LIBRARY)
                if(${_rocm_runtime_variable})
                    get_filename_component(_rocm_runtime_real
                        "${${_rocm_runtime_variable}}" REALPATH)
                    file(RELATIVE_PATH _rocm_runtime_relative
                        "${_rocm_path_real}" "${_rocm_runtime_real}")
                    if(_rocm_runtime_relative STREQUAL ".." OR
                       _rocm_runtime_relative MATCHES "^[.][.]/" OR
                       IS_ABSOLUTE "${_rocm_runtime_relative}")
                        message(FATAL_ERROR
                            "${_rocm_runtime_variable} must resolve below the selected ROCM_PATH '${ROCM_PATH}', got '${${_rocm_runtime_variable}}'")
                    endif()
                endif()
            endforeach()
        endif()

        # ROCm headers are scoped to the MIOpen translation units in
        # MainBuildFlow.cmake. The primary nd4jcuda object target stays CUDA-only.

        # Set up MIOpen for DNN operations (cuDNN replacement)
        setup_miopen()
        set(ZLUDA_MIOPEN_HELPERS_ENABLED ${HAVE_MIOPEN})
        if(DEFINED ENV{DL4J_ZLUDA_MIOPEN_ACCELERATION} AND
           NOT "$ENV{DL4J_ZLUDA_MIOPEN_ACCELERATION}" STREQUAL "")
            string(TOLOWER "$ENV{DL4J_ZLUDA_MIOPEN_ACCELERATION}"
                _zluda_miopen_acceleration)
            if(_zluda_miopen_acceleration MATCHES "^(0|off|false)$")
                set(ZLUDA_MIOPEN_HELPERS_ENABLED FALSE)
                message(STATUS
                    "MIOpen runtime ABI is present; libnd4j MIOpen helpers are disabled for this ROCm target")
            elseif(NOT _zluda_miopen_acceleration MATCHES "^(1|on|true)$")
                message(FATAL_ERROR
                    "DL4J_ZLUDA_MIOPEN_ACCELERATION must be 0/1, OFF/ON, or FALSE/TRUE")
            endif()
        endif()
        if(ZLUDA_MIOPEN_HELPERS_ENABLED)
            add_compile_definitions(HAVE_MIOPEN=1)
        endif()

        # Only SDK-neutral bridge implementations see AMD HIP/MIOpen. All
        # other ZLUDA sources remain CUDA-only, so CUDA and AMD HIP declarations
        # can never collide in one translation unit.
        if(ROCM_HIP_RUNTIME_LIBRARY)
            set(_ZLUDA_HIP_MEMORY_BRIDGE_SOURCE
                "${CMAKE_CURRENT_SOURCE_DIR}/include/memory/cuda/ZludaHipMemoryBridge.cpp")
            set_source_files_properties("${_ZLUDA_HIP_MEMORY_BRIDGE_SOURCE}" PROPERTIES
                COMPILE_DEFINITIONS "__HIP_PLATFORM_AMD__=1"
                INCLUDE_DIRECTORIES "${ROCM_INCLUDE_DIR}"
                SKIP_UNITY_BUILD_INCLUSION ON)
            add_compile_definitions(HAVE_ZLUDA_HIP_MEMORY_BRIDGE=1)
        endif()

        if(ZLUDA_MIOPEN_HELPERS_ENABLED)
            set(_ZLUDA_MIOPEN_BRIDGE_SOURCE
                "${CMAKE_CURRENT_SOURCE_DIR}/include/ops/declarable/platform/miopen/miopenBridge.cpp")
            set(_ZLUDA_MIOPEN_INCLUDE_DIRS "${ROCM_INCLUDE_DIR}" "${MIOPEN_INCLUDE_DIR}")
            list(REMOVE_DUPLICATES _ZLUDA_MIOPEN_INCLUDE_DIRS)
            set(_ZLUDA_MIOPEN_BRIDGE_DEFS "__HIP_PLATFORM_AMD__=1")
            if(EXISTS "${MIOPEN_INCLUDE_DIR}/miopen/miopen.h")
                file(READ "${MIOPEN_INCLUDE_DIR}/miopen/miopen.h" _sd_miopen_header)
                if(_sd_miopen_header MATCHES "MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE" AND
                   _sd_miopen_header MATCHES "miopenMathPedantic")
                    list(APPEND _ZLUDA_MIOPEN_BRIDGE_DEFS "SD_MIOPEN_HAS_MATH_TYPE=1")
                endif()
                if(_sd_miopen_header MATCHES "miopenExecuteFusionPlan_v2")
                    list(APPEND _ZLUDA_MIOPEN_BRIDGE_DEFS "SD_MIOPEN_HAS_EXECUTE_FUSION_PLAN_V2=1")
                endif()
                unset(_sd_miopen_header)
            endif()
            set_source_files_properties("${_ZLUDA_MIOPEN_BRIDGE_SOURCE}" PROPERTIES
                COMPILE_DEFINITIONS "${_ZLUDA_MIOPEN_BRIDGE_DEFS}"
                INCLUDE_DIRECTORIES "${_ZLUDA_MIOPEN_INCLUDE_DIRS}"
                SKIP_UNITY_BUILD_INCLUSION ON)
        endif()

        if(DEFINED ENV{DL4J_ZLUDA_REQUIRE_ROCM}
                AND NOT "$ENV{DL4J_ZLUDA_REQUIRE_ROCM}" STREQUAL ""
                AND NOT "$ENV{DL4J_ZLUDA_REQUIRE_ROCM}" STREQUAL "0"
                AND NOT WIN32 AND
                (NOT ROCM_HIP_RUNTIME_LIBRARY OR
                 NOT ROCM_HSA_RUNTIME_LIBRARY))
            message(FATAL_ERROR
                "Build-only ZLUDA contract requires version-matched libamdhip64 and libhsa-runtime64 below ${ROCM_PATH}")
        endif()
        if(ZLUDA_HSAKMT_REQUIRED AND NOT WIN32 AND
           NOT ROCM_HSAKMT_RUNTIME_LIBRARY)
            message(FATAL_ERROR
                "This ROCm release requires version-matched libhsakmt below ${ROCM_PATH}")
        elseif(NOT ZLUDA_HSAKMT_REQUIRED AND NOT ROCM_HSAKMT_RUNTIME_LIBRARY)
            message(STATUS
                "ROCm Core SDK uses the consolidated ROCR runtime without a separate libhsakmt DSO")
        endif()
        if(DEFINED ENV{DL4J_ZLUDA_REQUIRE_MIOPEN}
                AND NOT "$ENV{DL4J_ZLUDA_REQUIRE_MIOPEN}" STREQUAL ""
                AND NOT "$ENV{DL4J_ZLUDA_REQUIRE_MIOPEN}" STREQUAL "0"
                AND NOT HAVE_MIOPEN)
            message(FATAL_ERROR
                "Build-only ZLUDA contract requires MIOpen headers and library below ${ROCM_PATH}")
        endif()
        if(DEFINED ENV{DL4J_ZLUDA_REQUIRE_COMGR}
                AND NOT "$ENV{DL4J_ZLUDA_REQUIRE_COMGR}" STREQUAL ""
                AND NOT "$ENV{DL4J_ZLUDA_REQUIRE_COMGR}" STREQUAL "0"
                AND (NOT ROCM_COMGR_LIBRARY OR NOT ROCM_COMGR_INCLUDE_DIR))
            message(FATAL_ERROR
                "Build-only ZLUDA contract requires AMD COMGR headers and library below ${ROCM_PATH}")
        endif()

        foreach(_zluda_amd_variable
                ROCM_PATH ROCM_INCLUDE_DIR ROCM_LIB_DIR ROCM_HIP_RUNTIME_LIBRARY
                ROCM_HSA_RUNTIME_LIBRARY ROCM_HSAKMT_RUNTIME_LIBRARY HAVE_MIOPEN
                ZLUDA_MIOPEN_HELPERS_ENABLED MIOPEN_LIBRARY MIOPEN_INCLUDE_DIR
                ROCM_COMGR_LIBRARY ROCM_COMGR_INCLUDE_DIR
                ZLUDA_HSAKMT_REQUIRED)
            set(${_zluda_amd_variable} "${${_zluda_amd_variable}}" PARENT_SCOPE)
        endforeach()
    else()
        if(DEFINED ENV{DL4J_ZLUDA_REQUIRE_ROCM}
                AND NOT "$ENV{DL4J_ZLUDA_REQUIRE_ROCM}" STREQUAL ""
                AND NOT "$ENV{DL4J_ZLUDA_REQUIRE_ROCM}" STREQUAL "0")
            message(FATAL_ERROR
                "Build-only ZLUDA contract requires ROCm headers below ROCM_PATH")
        endif()
        print_status_colored("WARNING" "ROCm not found. AMD ZLUDA DNN operations may fall back to CPU.")
        print_status_colored("WARNING" "Install ROCm and set ROCM_PATH for full AMD GPU support.")
    endif()
endfunction()

################################################################################
# MIOpen Setup for AMD GPUs (cuDNN replacement)
################################################################################

function(setup_miopen)
    set(HAVE_MIOPEN FALSE PARENT_SCOPE)

    if(NOT ROCM_PATH)
        message(STATUS "MIOpen: Skipped (ROCm not found)")
        return()
    endif()

    unset(MIOPEN_LIBRARY CACHE)
    unset(MIOPEN_LIBRARY)
    unset(MIOPEN_INCLUDE_DIR CACHE)
    unset(MIOPEN_INCLUDE_DIR)
    find_library(MIOPEN_LIBRARY
        NAMES MIOpen miopen
        HINTS ${ROCM_PATH}
        PATH_SUFFIXES lib lib64
        NO_DEFAULT_PATH
    )

    find_path(MIOPEN_INCLUDE_DIR
        NAMES miopen/miopen.h
        HINTS ${ROCM_PATH}
        PATH_SUFFIXES include
        NO_DEFAULT_PATH
    )

    if(MIOPEN_LIBRARY AND MIOPEN_INCLUDE_DIR)
        message(STATUS "Found MIOpen:")
        message(STATUS "   Library: ${MIOPEN_LIBRARY}")
        message(STATUS "   Include: ${MIOPEN_INCLUDE_DIR}")

        set(HAVE_MIOPEN TRUE PARENT_SCOPE)
        set(MIOPEN_LIBRARY "${MIOPEN_LIBRARY}" PARENT_SCOPE)
        set(MIOPEN_INCLUDE_DIR "${MIOPEN_INCLUDE_DIR}" PARENT_SCOPE)
        # Get MIOpen version
        if(EXISTS "${MIOPEN_INCLUDE_DIR}/miopen/version.h")
            file(READ "${MIOPEN_INCLUDE_DIR}/miopen/version.h" MIOPEN_VERSION_CONTENT)
            string(REGEX MATCH "MIOPEN_VERSION_MAJOR[ \t]+([0-9]+)" _ "${MIOPEN_VERSION_CONTENT}")
            set(MIOPEN_VERSION_MAJOR "${CMAKE_MATCH_1}")
            string(REGEX MATCH "MIOPEN_VERSION_MINOR[ \t]+([0-9]+)" _ "${MIOPEN_VERSION_CONTENT}")
            set(MIOPEN_VERSION_MINOR "${CMAKE_MATCH_1}")
            message(STATUS "   Version: ${MIOPEN_VERSION_MAJOR}.${MIOPEN_VERSION_MINOR}")
        endif()
    else()
        print_status_colored("WARNING" "MIOpen not found in ROCm installation.")
        print_status_colored("WARNING" "AMD GPU DNN operations will fall back to CPU implementations.")
        message(STATUS "   Searched in: ${ROCM_PATH}")
    endif()
endfunction()

################################################################################
# Configure CUDA Flags for ZLUDA Compatibility
################################################################################

function(configure_zluda_cuda_flags)
    if(NOT HAVE_ZLUDA)
        return()
    endif()

    message(STATUS "Configuring CUDA flags for ZLUDA compatibility...")

    # ZLUDA links the CUDA toolkit's static archives on Windows. Keep
    # the native CMake targets and JavaCPP-generated launcher on the same
    # static MSVC CRT so the linker does not mix libcpmt with msvcprt.
    if(MSVC)
        set(CMAKE_MSVC_RUNTIME_LIBRARY
            "MultiThreaded$<$<CONFIG:Debug>:Debug>" PARENT_SCOPE)
        message(STATUS "   Windows ZLUDA MSVC runtime: static (/MT)")
    endif()

    # =========================================================================
    # NOTE: Architecture flags (-arch=sm_50) and --relocatable-device-code=false
    # are now handled centrally in CudaConfiguration.cmake when SD_ZLUDA is set.
    # This function now only handles additional ZLUDA-specific flags that aren't
    # part of the core CUDA build configuration.
    # =========================================================================

    set(ZLUDA_CUDA_FLAGS "")

    # Report that architecture is handled by CudaConfiguration.cmake.
    message(STATUS "   Target: AMD (ROCm/HIP) - sm_50 baseline set in CudaConfiguration")

    # Additional ZLUDA-specific flags can be added here if needed in the future
    # For example, disabling specific PTX optimizations that don't translate well:
    # list(APPEND ZLUDA_CUDA_FLAGS "-Xptxas" "-dlcm=cg")

    # Only append if we have additional flags
    if(ZLUDA_CUDA_FLAGS)
        string(REPLACE ";" " " ZLUDA_CUDA_FLAGS_STR "${ZLUDA_CUDA_FLAGS}")
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${ZLUDA_CUDA_FLAGS_STR}" PARENT_SCOPE)
        message(STATUS "   Additional ZLUDA CUDA flags: ${ZLUDA_CUDA_FLAGS_STR}")
    else()
        message(STATUS "   No additional ZLUDA flags needed (core flags in CudaConfiguration)")
    endif()
endfunction()

################################################################################
# Configure ZLUDA Linking for a Target
################################################################################

function(configure_zluda_linking target_name)
    if(NOT HAVE_ZLUDA)
        return()
    endif()

    message(STATUS "Configuring ZLUDA linking for ${target_name}...")

    if(ZLUDA_LINK_LIBRARY)
        target_link_libraries(${target_name} PUBLIC "${ZLUDA_LINK_LIBRARY}")
        message(STATUS "   Linked ZLUDA import/shared library: ${ZLUDA_LINK_LIBRARY}")
    endif()

    if(ZLUDA_CUDA_ABI_LIBRARIES)
        target_link_libraries(${target_name} PUBLIC
            ${ZLUDA_CUDA_ABI_LIBRARIES})
        message(STATUS
            "   Linked ZLUDA AMD CUDA ABI libraries: ${ZLUDA_CUDA_ABI_LIBRARIES}")
    endif()

    if(WIN32)
        message(STATUS
            "   Using build-only CUDA SDK import libraries; the classifier carries the matching ZLUDA DLLs")
    endif()

    # Add ZLUDA library path (takes precedence over system CUDA)
    if(ZLUDA_LIB_DIR)
        target_link_directories(${target_name} BEFORE PUBLIC ${ZLUDA_LIB_DIR})
        message(STATUS "   Added ZLUDA lib path: ${ZLUDA_LIB_DIR}")
    endif()

    # The stream-ordered memory bridge always calls the AMD HIP runtime;
    # MIOpen is an additional optional private dependency.
    if(ROCM_HIP_RUNTIME_LIBRARY)
        target_link_libraries(${target_name} PRIVATE ${ROCM_HIP_RUNTIME_LIBRARY})
        message(STATUS "   Linked isolated AMD HIP runtime: ${ROCM_HIP_RUNTIME_LIBRARY}")
    endif()
    if(ROCM_COMGR_LIBRARY)
        target_link_libraries(${target_name} PRIVATE ${ROCM_COMGR_LIBRARY})
        message(STATUS "   Linked AMD COMGR runtime: ${ROCM_COMGR_LIBRARY}")
    endif()
    if(ZLUDA_MIOPEN_HELPERS_ENABLED)
        target_link_libraries(${target_name} PRIVATE ${MIOPEN_LIBRARY})
        message(STATUS "   Linked isolated MIOpen runtime: ${MIOPEN_LIBRARY}")
    endif()

    # Add ROCm library path privately for the AMD-only runtime dependency.
    if(ROCM_LIB_DIR)
        target_link_directories(${target_name} PRIVATE ${ROCM_LIB_DIR})
    endif()

    # Add compile definition for ZLUDA backend
    target_compile_definitions(${target_name} PUBLIC ZLUDA_BACKEND=1)
    target_compile_definitions(${target_name} PUBLIC ZLUDA_TARGET_${ZLUDA_TARGET_BACKEND}=1)
endfunction()

################################################################################
# Print ZLUDA Configuration Summary
################################################################################

function(print_zluda_summary)
    if(NOT HAVE_ZLUDA)
        return()
    endif()

    message(STATUS "")
    message(STATUS "=== ZLUDA Configuration Summary ===")
    message(STATUS "Target Backend: ${ZLUDA_TARGET_BACKEND}")
    message(STATUS "ZLUDA Link Library: ${ZLUDA_LINK_LIBRARY}")
    message(STATUS "ZLUDA Runtime Library: ${ZLUDA_RUNTIME_LIBRARY}")

    message(STATUS "ROCm Path: ${ROCM_PATH}")
    if(HAVE_MIOPEN)
        message(STATUS "MIOpen: Enabled (${MIOPEN_LIBRARY})")
    else()
        message(STATUS "MIOpen: Not available (cuDNN ops will use fallback)")
    endif()

    message(STATUS "=====================================")
    message(STATUS "")
endfunction()
