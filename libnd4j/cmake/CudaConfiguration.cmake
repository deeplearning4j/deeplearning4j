################################################################################
# CUDA Configuration Functions
# Functions for CUDA-specific build configuration and optimization
################################################################################

# "This target's packaging edits ELF files" is a target-platform question, answered
# once in cmake/ElfPackagingHost.cmake (dl4j_elf_packaging_host) and shared with
# StageSharedRuntime.cmake and BuildSDX.cmake; it decides whether patchelf is
# required here. It is not the pinned-asset build-host question, which lives in
# PatchelfResolution.cmake.
include("${CMAKE_CURRENT_LIST_DIR}/ElfPackagingHost.cmake")

# CUDA toolkit detection with proper include path setup
function(link_cuda_cross_openmp_runtime target_name)
    if(NOT CMAKE_CROSSCOMPILING OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        return()
    endif()

    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libgomp.so
        RESULT_VARIABLE _cross_gomp_result
        OUTPUT_VARIABLE _cross_gomp_library
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _cross_gomp_result EQUAL 0 OR
       NOT IS_ABSOLUTE "${_cross_gomp_library}" OR
       NOT EXISTS "${_cross_gomp_library}")
        message(FATAL_ERROR
            "GNU CUDA cross-build requires the target libgomp runtime; "
            "${CMAKE_CXX_COMPILER} returned '${_cross_gomp_library}'")
    endif()
    target_link_libraries(${target_name} PUBLIC "${_cross_gomp_library}")
    message(STATUS "🔗 Cross OpenMP runtime: ${target_name} -> ${_cross_gomp_library}")
endfunction()


function(setup_cuda_toolkit_paths)
    find_package(CUDAToolkit REQUIRED)

    if(NOT CUDAToolkit_FOUND)
        message(FATAL_ERROR "CUDA toolkit not found. Please install CUDA toolkit or set CUDA_PATH environment variable.")
    endif()

    # Get CUDA include directories
    get_target_property(CUDA_INCLUDE_DIRS CUDA::toolkit INTERFACE_INCLUDE_DIRECTORIES)

    if(NOT CUDA_INCLUDE_DIRS)
        set(CUDA_INCLUDE_DIRS "${CUDAToolkit_INCLUDE_DIRS}")
    endif()

    # Still not found? Try environment variables and common paths
    if(NOT CUDA_INCLUDE_DIRS)
        set(CUDA_SEARCH_PATHS
                $ENV{CUDA_PATH}
                $ENV{CUDA_HOME}
                $ENV{CUDA_ROOT}
                ${CUDAToolkit_ROOT}
        )

        if(WIN32)
            list(APPEND CUDA_SEARCH_PATHS
                    "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.6"
                    "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.5"
                    "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.4"
                    "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.3"
                    "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.2"
                    "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.1"
                    "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.0"
                    "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v11.8"
                    "C:/tools/cuda"
            )
        else()
            list(APPEND CUDA_SEARCH_PATHS
                    /usr/local/cuda
                    /opt/cuda
                    /usr/cuda
            )
        endif()

        foreach(search_path ${CUDA_SEARCH_PATHS})
            if(EXISTS "${search_path}/include/cuda.h")
                set(CUDA_INCLUDE_DIRS "${search_path}/include")
                break()
            endif()
        endforeach()
    endif()

    if(NOT CUDA_INCLUDE_DIRS)
        message(FATAL_ERROR "CUDA include directories not found. Please ensure CUDA toolkit is properly installed.")
    endif()

    # Verify cuda.h exists
    set(CUDA_H_FOUND FALSE)
    foreach(include_dir ${CUDA_INCLUDE_DIRS})
        if(EXISTS "${include_dir}/cuda.h")
            set(CUDA_H_FOUND TRUE)
            break()
        endif()
    endforeach()

    if(NOT CUDA_H_FOUND)
        message(FATAL_ERROR "cuda.h not found in CUDA include directories: ${CUDA_INCLUDE_DIRS}")
    endif()

    set(CUDA_INCLUDE_DIRS "${CUDA_INCLUDE_DIRS}" PARENT_SCOPE)
    set(CUDA_TOOLKIT_ROOT_DIR "${CUDAToolkit_ROOT}" PARENT_SCOPE)
endfunction()

# cuDNN detection
function(setup_modern_cudnn)
    set(HAVE_CUDNN FALSE PARENT_SCOPE)

    if(NOT (HELPERS_cudnn AND SD_CUDA))
        return()
    endif()

    if(SD_ZLUDA AND
       DEFINED ENV{DL4J_ZLUDA_MIOPEN_ACCELERATION} AND
       "$ENV{DL4J_ZLUDA_MIOPEN_ACCELERATION}" MATCHES "^(0|[Oo][Ff][Ff]|[Ff][Aa][Ll][Ss][Ee])$")
        set(HAVE_CUDNN FALSE PARENT_SCOPE)
        set(CUDNN_FOUND FALSE PARENT_SCOPE)
        message(STATUS
            "ZLUDA cuDNN/MIOpen execution is unavailable for this ROCm target; retaining runtime ABI closure only")
        return()
    endif()

    find_package(CUDAToolkit REQUIRED)

    # Honor explicit CUDNN_INCLUDE_DIR / CUDNN_LIBRARY (CLI or env) before searching,
    # e.g. cross-compilation toolchains where CMAKE_FIND_ROOT_PATH_MODE_* is ONLY.
    if(NOT CUDNN_INCLUDE_DIR AND DEFINED ENV{CUDNN_INCLUDE_DIR} AND EXISTS "$ENV{CUDNN_INCLUDE_DIR}/cudnn.h")
        set(CUDNN_INCLUDE_DIR "$ENV{CUDNN_INCLUDE_DIR}" CACHE PATH "cuDNN include directory" FORCE)
    endif()
    if(NOT CUDNN_LIBRARY AND DEFINED ENV{CUDNN_LIBRARY} AND EXISTS "$ENV{CUDNN_LIBRARY}")
        set(CUDNN_LIBRARY "$ENV{CUDNN_LIBRARY}" CACHE FILEPATH "cuDNN library" FORCE)
    endif()

    # Explicit user/toolchain target roots searched directly (without CMAKE_FIND_ROOT_PATH
    # re-rooting, which otherwise double-prefixes paths like /usr/local/cuda/targets/sbsa-linux
    # under CMAKE_FIND_ROOT_PATH_MODE_INCLUDE/LIBRARY=ONLY cross-compilation toolchains).
    set(_CUDNN_EXPLICIT_PATHS
            $ENV{CUDNN_ROOT_DIR}
            $ENV{CUDNN_ROOT}
            $ENV{CUDA_SBSA_TARGET_ROOT}
            ${CUDNN_ROOT_DIR}
            ${CUDAToolkit_TARGET_DIR}
    )

    # Search paths for cuDNN
    set(CUDNN_SEARCH_PATHS
            ${_CUDNN_EXPLICIT_PATHS}
            $ENV{CUDA_PATH}
            $ENV{CUDA_HOME}
            ${CUDAToolkit_ROOT}
    )

    if(WIN32)
        list(APPEND CUDNN_SEARCH_PATHS
                "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.6"
                "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.5"
                "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.4"
                "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.3"
                "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.2"
                "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.1"
                "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v12.0"
                "$ENV{ProgramFiles}/NVIDIA GPU Computing Toolkit/CUDA/v11.8"
                "C:/tools/cuda"
        )
    else()
        list(APPEND CUDNN_SEARCH_PATHS
                /usr/local/cuda-12.6
                /usr/local/cuda-12.5
                /usr/local/cuda-12.4
                /usr/local/cuda
                /usr/include/cudnn
                /usr/local/include/cudnn
                /opt/cuda
                /opt/cudnn
                /usr
                /usr/local
        )
    endif()

    set(_CUDNN_INCLUDE_SUFFIXES
            include
            include/aarch64-linux-gnu
            include/sbsa-linux
            targets/sbsa-linux/include
            targets/x86_64-linux/include
            targets/aarch64-linux/include
    )
    set(_CUDNN_LIB_SUFFIXES
            lib64
            lib
            lib/x64
            lib/aarch64-linux-gnu
            lib/sbsa-linux
            targets/sbsa-linux/lib
            targets/x86_64-linux/lib
            targets/aarch64-linux/lib
    )

    if(NOT CUDNN_INCLUDE_DIR AND _CUDNN_EXPLICIT_PATHS)
        find_path(CUDNN_INCLUDE_DIR
                NAMES cudnn.h
                HINTS ${_CUDNN_EXPLICIT_PATHS}
                PATHS ${_CUDNN_EXPLICIT_PATHS}
                PATH_SUFFIXES ${_CUDNN_INCLUDE_SUFFIXES}
                NO_DEFAULT_PATH
                NO_CMAKE_FIND_ROOT_PATH
        )
    endif()

    if(NOT CUDNN_INCLUDE_DIR)
        find_path(CUDNN_INCLUDE_DIR
                NAMES cudnn.h
                HINTS ${CUDNN_SEARCH_PATHS}
                PATHS ${CUDNN_SEARCH_PATHS}
                PATH_SUFFIXES ${_CUDNN_INCLUDE_SUFFIXES}
                NO_DEFAULT_PATH
        )
    endif()

    if(NOT CUDNN_INCLUDE_DIR)
        find_path(CUDNN_INCLUDE_DIR
                NAMES cudnn.h
                PATHS / /usr/include /usr/local/include
                PATH_SUFFIXES cudnn include include/aarch64-linux-gnu aarch64-linux-gnu
        )
    endif()

    if(NOT CUDNN_LIBRARY AND _CUDNN_EXPLICIT_PATHS)
        find_library(CUDNN_LIBRARY
                NAMES cudnn libcudnn cudnn8 libcudnn8
                HINTS ${_CUDNN_EXPLICIT_PATHS}
                PATHS ${_CUDNN_EXPLICIT_PATHS}
                PATH_SUFFIXES ${_CUDNN_LIB_SUFFIXES}
                NO_DEFAULT_PATH
                NO_CMAKE_FIND_ROOT_PATH
        )
    endif()

    if(NOT CUDNN_LIBRARY)
        find_library(CUDNN_LIBRARY
                NAMES cudnn libcudnn cudnn8 libcudnn8
                HINTS ${CUDNN_SEARCH_PATHS}
                PATHS ${CUDNN_SEARCH_PATHS}
                PATH_SUFFIXES ${_CUDNN_LIB_SUFFIXES}
                NO_DEFAULT_PATH
        )
    endif()

    if(NOT CUDNN_LIBRARY)
        find_library(CUDNN_LIBRARY
                NAMES cudnn libcudnn
                PATHS / /usr/lib64 /usr/lib /usr/local/lib64 /usr/local/lib
                PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu aarch64-linux-gnu
        )
    endif()

    # The CUDA SDK supplies headers while compiling a ZLUDA classifier, but its
    # NVIDIA cuDNN DSO must never enter the runtime link. Select the matching
    # AMD-backed cuDNN ABI implementation from the pinned ZLUDA bundle instead.
    if(SD_ZLUDA AND HAVE_ZLUDA AND NOT WIN32)
        if(NOT CUDNN_INCLUDE_DIR)
            message(FATAL_ERROR
                "ZLUDA cuDNN support requires build-time cuDNN headers")
        endif()
        file(READ "${CUDNN_INCLUDE_DIR}/cudnn.h" _zluda_cudnn_header)
        string(REGEX MATCH "define CUDNN_MAJOR[ \t]+([0-9]+)"
            _zluda_cudnn_major_match "${_zluda_cudnn_header}")
        set(_zluda_cudnn_major "${CMAKE_MATCH_1}")
        set(_zluda_selected_cudnn "")
        foreach(_zluda_cudnn_runtime IN LISTS ZLUDA_CUDNN_RUNTIME_LIBRARIES)
            get_filename_component(_zluda_cudnn_name
                "${_zluda_cudnn_runtime}" NAME)
            if(_zluda_cudnn_major AND
               _zluda_cudnn_name MATCHES
                   "^libcudnn\\.so\\.${_zluda_cudnn_major}($|\\.)")
                set(_zluda_selected_cudnn "${_zluda_cudnn_runtime}")
                break()
            elseif(NOT _zluda_selected_cudnn)
                set(_zluda_selected_cudnn "${_zluda_cudnn_runtime}")
            endif()
        endforeach()
        if(NOT _zluda_selected_cudnn)
            message(FATAL_ERROR
                "Pinned ZLUDA bundle has no cuDNN ABI implementation")
        endif()
        set(CUDNN_LIBRARY "${_zluda_selected_cudnn}")
        message(STATUS
            "ZLUDA cuDNN runtime: ${CUDNN_LIBRARY} (CUDA SDK headers only)")
    endif()

    if(CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
        # Extract version (cuDNN 8/9 split version macros into cudnn_version.h)
        set(_cudnn_ver_header "")
        if(EXISTS "${CUDNN_INCLUDE_DIR}/cudnn_version.h")
            set(_cudnn_ver_header "${CUDNN_INCLUDE_DIR}/cudnn_version.h")
        elseif(EXISTS "${CUDNN_INCLUDE_DIR}/cudnn.h")
            set(_cudnn_ver_header "${CUDNN_INCLUDE_DIR}/cudnn.h")
        endif()
        if(_cudnn_ver_header)
            file(READ "${_cudnn_ver_header}" CUDNN_HEADER_CONTENTS)
            string(REGEX MATCH "define CUDNN_MAJOR[ \t]+([0-9]+)" CUDNN_VERSION_MAJOR_MATCH "${CUDNN_HEADER_CONTENTS}")
            string(REGEX MATCH "define CUDNN_MINOR[ \t]+([0-9]+)" CUDNN_VERSION_MINOR_MATCH "${CUDNN_HEADER_CONTENTS}")
            string(REGEX MATCH "define CUDNN_PATCHLEVEL[ \t]+([0-9]+)" CUDNN_VERSION_PATCH_MATCH "${CUDNN_HEADER_CONTENTS}")

            if(CUDNN_VERSION_MAJOR_MATCH)
                string(REGEX REPLACE "define CUDNN_MAJOR[ \t]+([0-9]+)" "\\1" CUDNN_VERSION_MAJOR "${CUDNN_VERSION_MAJOR_MATCH}")
                string(REGEX REPLACE "define CUDNN_MINOR[ \t]+([0-9]+)" "\\1" CUDNN_VERSION_MINOR "${CUDNN_VERSION_MINOR_MATCH}")
                string(REGEX REPLACE "define CUDNN_PATCHLEVEL[ \t]+([0-9]+)" "\\1" CUDNN_VERSION_PATCH "${CUDNN_VERSION_PATCH_MATCH}")
                set(CUDNN_VERSION_STRING "${CUDNN_VERSION_MAJOR}.${CUDNN_VERSION_MINOR}.${CUDNN_VERSION_PATCH}")
            else()
                set(CUDNN_VERSION_STRING "Unknown")
            endif()
        else()
            set(CUDNN_VERSION_STRING "Unknown")
        endif()

        if(NOT TARGET CUDNN::cudnn)
            add_library(CUDNN::cudnn UNKNOWN IMPORTED)
            set_target_properties(CUDNN::cudnn PROPERTIES
                    IMPORTED_LOCATION "${CUDNN_LIBRARY}"
            )
            if(CUDNN_INCLUDE_DIR AND NOT CUDNN_INCLUDE_DIR STREQUAL "/usr/include")
                set_target_properties(CUDNN::cudnn PROPERTIES
                        INTERFACE_INCLUDE_DIRECTORIES "${CUDNN_INCLUDE_DIR}"
                )
            endif()
        endif()

        message(STATUS "cuDNN: ${CUDNN_VERSION_STRING} (${CUDNN_LIBRARY})")

        set(HAVE_CUDNN TRUE PARENT_SCOPE)
        set(CUDNN_FOUND TRUE PARENT_SCOPE)
        set(CUDNN_INCLUDE_DIR "${CUDNN_INCLUDE_DIR}" PARENT_SCOPE)
        set(CUDNN_LIBRARIES "${CUDNN_LIBRARY}" PARENT_SCOPE)
        set(CUDNN_LIBRARY "${CUDNN_LIBRARY}" PARENT_SCOPE)
        set(CUDNN_VERSION_STRING "${CUDNN_VERSION_STRING}" PARENT_SCOPE)
        return()
    endif()

    # Try pkg-config fallback
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(PC_CUDNN QUIET cudnn)
        if(PC_CUDNN_FOUND)
            set(HAVE_CUDNN TRUE PARENT_SCOPE)
            set(CUDNN_INCLUDE_DIR "${PC_CUDNN_INCLUDE_DIRS}" PARENT_SCOPE)
            set(CUDNN_LIBRARIES "${PC_CUDNN_LIBRARIES}" PARENT_SCOPE)
            set(CUDNN_VERSION_STRING "${PC_CUDNN_VERSION}" PARENT_SCOPE)
            return()
        endif()
    endif()

    # Check if cuDNN is embedded in CUDA
    if(CUDAToolkit_FOUND AND CUDAToolkit_INCLUDE_DIRS)
        foreach(cuda_include_dir ${CUDAToolkit_INCLUDE_DIRS})
            if(EXISTS "${cuda_include_dir}/cudnn.h")
                set(HAVE_CUDNN TRUE PARENT_SCOPE)
                set(CUDNN_INCLUDE_DIR "${cuda_include_dir}" PARENT_SCOPE)
                set(CUDNN_LIBRARIES "" PARENT_SCOPE)
                set(CUDNN_VERSION_STRING "Embedded" PARENT_SCOPE)
                return()
            endif()
        endforeach()
    endif()

    message(STATUS "cuDNN: Not found (disable with -DHELPERS_cudnn=OFF)")
endfunction()

# Resolve and link a CUDA SDK shared runtime for a ZLUDA classifier. The
# shared implementation keeps the large CUDA compiler/runtime implementation
# out of the all-ops backend link and is staged into the classifier below.
function(link_zluda_cuda_shared_library main_target_name imported_target library_name required)
    # Find the Windows SDK import library by its exact shared-library name.
    # CMake's CUDA imported targets are normally shared, but their transitive
    # interface can select static toolkit archives on some CUDA/CMake combinations.
    # Linking the import file directly keeps the ZLUDA DLL boundary explicit and
    # prevents MSVC from expanding a 65,535-object static archive.
    unset(_zluda_cuda_shared_library CACHE)
    # FindCUDAToolkit names the Windows driver import target
    # CUDA::cuda_driver and searches both cuda_driver and cuda. Keep the
    # direct-link path aligned with that lookup because the physical import
    # filename differs across CUDA toolkit revisions.
    set(_zluda_cuda_library_names ${library_name})
    if(WIN32 AND imported_target STREQUAL "CUDA::cuda_driver")
        set(_zluda_cuda_library_names cuda_driver cuda)
    endif()
    if(WIN32)
        find_library(_zluda_cuda_shared_library
            NAMES ${_zluda_cuda_library_names}
            HINTS
                "${CUDAToolkit_LIBRARY_DIR}"
                "${CUDAToolkit_LIBRARY_ROOT}"
                "${CUDAToolkit_ROOT}"
                "${CUDA_TOOLKIT_ROOT_DIR}"
            PATH_SUFFIXES
                lib/x64 lib64 lib
            NO_DEFAULT_PATH)
        if(NOT _zluda_cuda_shared_library)
            find_library(_zluda_cuda_shared_library NAMES ${_zluda_cuda_library_names})
        endif()
    elseif(TARGET ${imported_target})
        target_link_libraries(${main_target_name} PUBLIC ${imported_target})
        unset(_zluda_cuda_shared_library CACHE)
        return()
    else()
        find_library(_zluda_cuda_shared_library
            NAMES ${library_name} lib${library_name}
            HINTS
                "${CUDAToolkit_LIBRARY_DIR}"
                "${CUDAToolkit_LIBRARY_ROOT}"
                "${CUDAToolkit_ROOT}"
                "${CUDA_TOOLKIT_ROOT_DIR}"
            PATH_SUFFIXES
                lib64 lib
                targets/x86_64-linux/lib
                targets/aarch64-linux/lib
            NO_DEFAULT_PATH)
        if(NOT _zluda_cuda_shared_library)
            find_library(_zluda_cuda_shared_library NAMES ${library_name} lib${library_name})
        endif()
    endif()

    if(_zluda_cuda_shared_library)
        message(STATUS
            "Resolved ${imported_target} shared compatibility library: ${_zluda_cuda_shared_library}")
        target_link_libraries(${main_target_name} PUBLIC
            "${_zluda_cuda_shared_library}")
    elseif(required)
        message(FATAL_ERROR
            "ZLUDA build requires ${imported_target} (${library_name}); install the CUDA runtime toolkit")
    endif()
    unset(_zluda_cuda_shared_library CACHE)
endfunction()

# Link CUDA implementation pieces that ZLUDA does not implement as CUDA ABI
# replacements into the backend at build time. Every platform uses shared CUDA
# runtime/compiler libraries so the all-ops link never embeds NVIDIA's large
# prebuilt static compiler archives (which exceed MSVC's 65,535-object limit).
function(configure_zluda_cuda_toolkit_linking main_target_name)
    if(NOT (SD_ZLUDA AND HAVE_ZLUDA))
        message(FATAL_ERROR
            "configure_zluda_cuda_toolkit_linking requires an active ZLUDA build")
    endif()

    configure_zluda_linking(${main_target_name})

    # Keep the classifier-owned shared CUDART in the final target on every
    # platform. On Linux this prevents --as-needed from selecting a host runtime;
    # on Windows it avoids embedding the enormous cudart_static archive.
    if(UNIX AND NOT APPLE)
        target_link_options(${main_target_name} PRIVATE "LINKER:--no-as-needed")
    endif()
    link_zluda_cuda_shared_library(
        ${main_target_name} CUDA::cudart cudart TRUE)

    # ZLUDA does not implement the cuSolver ABI. Solver-backed operations are
    # compiled out for this target, so retaining NVIDIA's static cuSolver/LAPACK
    # archives would make the supposedly AMD-only classifier toolkit-dependent.
    # NVRTC itself remains shared on every platform: its static compiler archive
    # is the source of the Windows LNK1189 object-count failure and the Linux
    # small-code-model relocation overflow.
    link_zluda_cuda_shared_library(
        ${main_target_name} CUDA::nvrtc nvrtc TRUE)

    if(WIN32)
        # Official Windows ZLUDA distributions carry DLLs with the CUDA ABI
        # names. Resolve the matching SDK import files directly so none of the
        # imported targets can pull a static CUDA archive transitively.
        link_zluda_cuda_shared_library(
            ${main_target_name} CUDA::cublas cublas TRUE)
        link_zluda_cuda_shared_library(
            ${main_target_name} CUDA::cublasLt cublasLt TRUE)
        link_zluda_cuda_shared_library(
            ${main_target_name} CUDA::cusparse cusparse TRUE)
        link_zluda_cuda_shared_library(
            ${main_target_name} CUDA::cuda_driver cuda TRUE)
    endif()
endfunction()

function(configure_cuda_linking main_target_name)
    setup_cuda_toolkit_paths()
    find_package(CUDAToolkit REQUIRED)
    setup_modern_cudnn()

    if(CUDA_INCLUDE_DIRS)
        target_include_directories(${main_target_name} PUBLIC ${CUDA_INCLUDE_DIRS})
    endif()

    # RPATH Configuration
    if(NOT WIN32 AND NOT APPLE)
        set_target_properties(${main_target_name} PROPERTIES
            BUILD_WITH_INSTALL_RPATH FALSE
            BUILD_RPATH_USE_ORIGIN TRUE
            INSTALL_RPATH_USE_LINK_PATH TRUE
        )
    elseif(APPLE)
        set_target_properties(${main_target_name} PROPERTIES
            BUILD_WITH_INSTALL_RPATH FALSE
            INSTALL_RPATH_USE_LINK_PATH TRUE
            MACOSX_RPATH TRUE
        )
    endif()

    if(SD_ZLUDA AND HAVE_ZLUDA)
        configure_zluda_cuda_toolkit_linking(${main_target_name})
    else()
        # Normal CUDA classifiers deliberately retain the toolkit's shared
        # runtime dependencies and Bytedeco platform resources.  CUDA helper
        # objects reference cuBLASLt through generated CUDA host objects; GNU
        # ld may otherwise discard libcublasLt under its default --as-needed
        # policy before those references are resolved.
        if(UNIX AND NOT APPLE)
            target_link_options(${main_target_name} PRIVATE "LINKER:--no-as-needed")
        endif()
        target_link_libraries(${main_target_name} PUBLIC CUDA::toolkit CUDA::cudart)
        foreach(_sd_cuda_lib CUDA::cublas CUDA::cublasLt CUDA::cusolver CUDA::cusparse CUDA::nvrtc CUDA::cuda_driver)
            if(TARGET ${_sd_cuda_lib})
                target_link_libraries(${main_target_name} PUBLIC ${_sd_cuda_lib})
            else()
                message(WARNING "CUDA imported target ${_sd_cuda_lib} not found for ${main_target_name}; "
                                "relying on CUDA::toolkit umbrella (verify the toolkit provides it).")
            endif()
        endforeach()
    endif()

    # SD_GCC_FUNCTRACE: Link libdw for stack traces
    if(SD_GCC_FUNCTRACE AND NOT WIN32)
        find_library(LIBDW_LIBRARY NAMES dw)
        find_library(LIBELF_LIBRARY NAMES elf)
        find_path(LIBDW_INCLUDE_DIR NAMES elfutils/libdw.h)

        if(LIBDW_LIBRARY AND LIBELF_LIBRARY)
            target_link_libraries(${main_target_name} PUBLIC ${LIBDW_LIBRARY} ${LIBELF_LIBRARY})
            if(LIBDW_INCLUDE_DIR)
                target_include_directories(${main_target_name} PUBLIC ${LIBDW_INCLUDE_DIR})
            endif()
            target_compile_definitions(${main_target_name} PUBLIC BACKWARD_HAS_DW=1)
        else()
            message(WARNING "SD_GCC_FUNCTRACE enabled but libdw/libelf not found. Install elfutils-devel.")
        endif()
    endif()

    # Link cuDNN if found
    if(HAVE_CUDNN AND TARGET CUDNN::cudnn)
        target_link_libraries(${main_target_name} PUBLIC CUDNN::cudnn)
        target_compile_definitions(${main_target_name} PUBLIC HAVE_CUDNN=1)
    elseif(HAVE_CUDNN AND CUDNN_LIBRARIES)
        target_link_libraries(${main_target_name} PUBLIC ${CUDNN_LIBRARIES})
        if(CUDNN_INCLUDE_DIR AND NOT CUDNN_INCLUDE_DIR STREQUAL "/usr/include")
            target_include_directories(${main_target_name} PUBLIC ${CUDNN_INCLUDE_DIR})
        endif()
        target_compile_definitions(${main_target_name} PUBLIC HAVE_CUDNN=1)
    elseif(HAVE_CUDNN AND CUDNN_INCLUDE_DIR)
        if(NOT CUDNN_INCLUDE_DIR STREQUAL "/usr/include")
            target_include_directories(${main_target_name} PUBLIC ${CUDNN_INCLUDE_DIR})
        endif()
        target_compile_definitions(${main_target_name} PUBLIC HAVE_CUDNN=1)
    else()
        target_compile_definitions(${main_target_name} PUBLIC HAVE_CUDNN=0)
    endif()

    target_link_libraries(${main_target_name} PUBLIC flatbuffers_interface)


    # Link OpenBLAS for CUDA builds (needed by BlasHelper.cpp for openblas_set_num_threads)
    if(OPENBLAS_LIBRARIES)
        target_link_libraries(${main_target_name} PUBLIC ${OPENBLAS_LIBRARIES})
        message(STATUS "✅ Linking CUDA build with OpenBLAS: ${OPENBLAS_LIBRARIES}")
    endif()

    # Project-managed shared runtime closure for CUDA-family classifiers.
    # ZLUDA is a runtime distribution, not merely a build-time link input: ship
    # its complete library set plus the ROCm/HIP/MIOpen user-space closure so the
    # resulting JavaCPP classifier does not require ZLUDA_PATH or a ROCm SDK.
    set(_cuda_shared_runtimes "")
    set(_cuda_shared_runtime_roots "")
    if(SD_ZLUDA)
        if(NOT HAVE_ZLUDA OR NOT ZLUDA_RUNTIME_LIBRARIES OR
           NOT IS_DIRECTORY "${ZLUDA_RUNTIME_ROOT}")
            message(FATAL_ERROR
                "ZLUDA classifier requires a complete resolved runtime bundle")
        endif()
        list(APPEND _cuda_shared_runtimes ${ZLUDA_RUNTIME_LIBRARIES})
        list(APPEND _cuda_shared_runtime_roots "${ZLUDA_RUNTIME_ROOT}")

        # Stage the same shared CUDA runtime/compiler images that are linked
        # above. This is platform-independent: Windows needs the toolkit DLLs
        # as much as Linux needs the corresponding shared objects.
        if(TARGET CUDA::cudart)
            list(APPEND _cuda_shared_runtimes "$<TARGET_FILE:CUDA::cudart>")
        endif()
        if(TARGET CUDA::nvrtc)
            list(APPEND _cuda_shared_runtimes "$<TARGET_FILE:CUDA::nvrtc>")
        endif()
        foreach(_cuda_runtime_root IN ITEMS
                "${CUDAToolkit_LIBRARY_DIR}" "${CUDAToolkit_LIBRARY_ROOT}")
            if(IS_DIRECTORY "${_cuda_runtime_root}")
                list(APPEND _cuda_shared_runtime_roots "${_cuda_runtime_root}")
            endif()
        endforeach()

        dl4j_elf_packaging_host(_cuda_elf_packaging_host)
        if(_cuda_elf_packaging_host)
            # Resolved and run-checked by setup_zluda() (DL4J_ZLUDA_PATCHELF, else the
            # pinned dependency), never found on PATH.
            set(_cuda_patchelf_executable "${ZLUDA_PATCHELF}")
            if(NOT _cuda_patchelf_executable)
                message(FATAL_ERROR
                    "Linux ZLUDA classifier packaging requires patchelf so every "
                    "bundled CUDA-ABI and AMD runtime can use a relocatable $ORIGIN RUNPATH; "
                    "setup_zluda() resolved none")
            endif()
        endif()

        # Linux classifiers bundle the project-pinned ROCm user-space
        # closure. Official Windows ZLUDA packages instead target AMD's Windows
        # HIP SDK: no HIP headers or amdhip64 import/runtime library participate
        # in this CUDA-ABI build, and the release plan deliberately carries no
        # Linux ROCm SDK contract for that shard.
        if(ZLUDA_TARGET_BACKEND STREQUAL "AMD" AND NOT WIN32)
            if(NOT ROCM_HIP_RUNTIME_LIBRARY OR
               NOT EXISTS "${ROCM_HIP_RUNTIME_LIBRARY}")
                message(FATAL_ERROR
                    "AMD ZLUDA classifier requires libamdhip64 from the selected ROCm SDK")
            endif()
            if(NOT ROCM_HSA_RUNTIME_LIBRARY OR
               NOT EXISTS "${ROCM_HSA_RUNTIME_LIBRARY}")
                message(FATAL_ERROR
                    "AMD ZLUDA classifier requires the matching libhsa-runtime64 from the selected ROCm SDK")
            endif()
            if(ZLUDA_HSAKMT_REQUIRED AND
               (NOT ROCM_HSAKMT_RUNTIME_LIBRARY OR
                NOT EXISTS "${ROCM_HSAKMT_RUNTIME_LIBRARY}"))
                message(FATAL_ERROR
                    "AMD ZLUDA classifier requires the matching libhsakmt from the selected ROCm SDK")
            endif()
            list(APPEND _cuda_shared_runtimes
                "${ROCM_HIP_RUNTIME_LIBRARY}"
                "${ROCM_HSA_RUNTIME_LIBRARY}")
            if(ROCM_HSAKMT_RUNTIME_LIBRARY)
                list(APPEND _cuda_shared_runtimes
                    "${ROCM_HSAKMT_RUNTIME_LIBRARY}")
            endif()
            if(ROCM_COMGR_LIBRARY)
                list(APPEND _cuda_shared_runtimes "${ROCM_COMGR_LIBRARY}")
            endif()
            if(HAVE_MIOPEN)
                if(NOT MIOPEN_LIBRARY OR NOT EXISTS "${MIOPEN_LIBRARY}")
                    message(FATAL_ERROR
                        "HAVE_MIOPEN is set but its runtime library is unavailable")
                endif()
                list(APPEND _cuda_shared_runtimes "${MIOPEN_LIBRARY}")
            endif()
            foreach(_rocm_runtime_root IN ITEMS "${ROCM_PATH}" "${ROCM_LIB_DIR}")
                if(IS_DIRECTORY "${_rocm_runtime_root}")
                    list(APPEND _cuda_shared_runtime_roots
                        "${_rocm_runtime_root}")
                endif()
            endforeach()
        endif()
    endif()

    # Triton GPU Compiler linking (for CUDA builds)
    if(HAVE_TRITON AND TARGET triton_interface)
        target_link_libraries(${main_target_name} PUBLIC triton_interface)
        # HAVE_TRITON is provided via generated config.h, not as a global -D flag.
        message(STATUS "🔗 Linking Triton GPU compiler backend to ${main_target_name}")

    elseif(HAVE_TRITON)
        message(FATAL_ERROR
            "HAVE_TRITON=${HAVE_TRITON}, but the required triton_interface target is missing")
    endif()

    # MLIR/LLVM JIT linking (for CUDA/ZLUDA builds with HELPERS_mlir=ON).
    # MLIR::MLIR carries the package-scoped SD_MLIR_HAS_* header capability definitions
    # (needed by SpirvModuleCompiler.cpp / MLIREngine.cpp) and MLIRExecutionEngineShared.
    if(HAVE_MLIR AND DEFINED MLIR)
        set(_mlir_object_target "${main_target_name}_object")
        if(TARGET ${_mlir_object_target})
            target_include_directories(${_mlir_object_target} BEFORE PRIVATE ${MLIR_INCLUDE_DIRS})
            target_link_libraries(${_mlir_object_target} PUBLIC ${MLIR})
            target_compile_definitions(${_mlir_object_target} PUBLIC HAVE_MLIR=1)
        endif()
        target_link_libraries(${main_target_name} PUBLIC ${MLIR})
        target_compile_definitions(${main_target_name} PUBLIC HAVE_MLIR=1)
        message(STATUS "🔗 Linking MLIR helper to ${main_target_name}")
    endif()

    # MLIR-only consumers need the same managed package without enabling Triton,
    # including the execution-engine DSO linked by MLIR::MLIR.
    set(_cuda_compiler_runtime_targets "")
    if(HAVE_MLIR)
        set(_cuda_compiler_runtime_targets MLIR MLIRExecutionEngineShared LLVM)
    elseif(HAVE_TRITON)
        set(_cuda_compiler_runtime_targets triton_mlir_shared triton_llvm_shared)
    endif()
    foreach(_compiler_runtime_target IN LISTS _cuda_compiler_runtime_targets)
        if(NOT TARGET ${_compiler_runtime_target})
            message(FATAL_ERROR
                "CUDA compiler helpers require shared runtime target ${_compiler_runtime_target}")
        endif()
        list(APPEND _cuda_shared_runtimes "$<TARGET_FILE:${_compiler_runtime_target}>")
    endforeach()

    if(APPLE AND (HAVE_TRITON OR HAVE_MLIR OR SD_ZLUDA))
        set_target_properties(${main_target_name} PROPERTIES
            BUILD_WITH_INSTALL_RPATH TRUE
            INSTALL_RPATH "@loader_path"
            INSTALL_RPATH_USE_LINK_PATH FALSE)
    elseif(UNIX AND (HAVE_TRITON OR HAVE_MLIR OR SD_ZLUDA))
        set_target_properties(${main_target_name} PROPERTIES
            BUILD_WITH_INSTALL_RPATH TRUE
            INSTALL_RPATH "$ORIGIN"
            INSTALL_RPATH_USE_LINK_PATH FALSE)
    endif()

    list(REMOVE_DUPLICATES _cuda_shared_runtimes)
    list(REMOVE_DUPLICATES _cuda_shared_runtime_roots)
    list(JOIN _cuda_shared_runtimes "|"
        _cuda_shared_runtimes_pipe)
    list(JOIN _cuda_shared_runtime_roots "|"
        _cuda_shared_runtime_roots_pipe)
    set(_cuda_runtime_stage_args
        "-DRUNTIME_LIBRARIES_PIPE=${_cuda_shared_runtimes_pipe}"
        "-DRUNTIME_SEARCH_ROOTS_PIPE=${_cuda_shared_runtime_roots_pipe}"
        "-DROCM_RUNTIME_ARCH=${DL4J_ROCM_RUNTIME_ARCH}"
        "-DROCM_RESOURCE_FORMAT=${DL4J_ROCM_RESOURCE_FORMAT}"
        "-DROCM_KERNEL_PACK_GROUPS_CSV=${DL4J_ROCM_KERNEL_PACK_GROUPS}")
    if(WIN32)
        # A pipe-delimited value is safe as a CMake argument on POSIX, but it is
        # a cmd.exe metacharacter. Passing the resolved generator-expression
        # values through generated files keeps the post-link command valid on
        # Windows even when paths contain spaces or other shell punctuation.
        set(_cuda_runtime_libraries_file
            "${CMAKE_CURRENT_BINARY_DIR}/${main_target_name}-runtime-libraries.txt")
        set(_cuda_runtime_search_roots_file
            "${CMAKE_CURRENT_BINARY_DIR}/${main_target_name}-runtime-search-roots.txt")
        file(GENERATE OUTPUT "${_cuda_runtime_libraries_file}"
            CONTENT "$<JOIN:${_cuda_shared_runtimes},\n>")
        file(GENERATE OUTPUT "${_cuda_runtime_search_roots_file}"
            CONTENT "$<JOIN:${_cuda_shared_runtime_roots},\n>")
        set(_cuda_runtime_stage_args
            "-DRUNTIME_LIBRARIES_FILE=${_cuda_runtime_libraries_file}"
            "-DRUNTIME_SEARCH_ROOTS_FILE=${_cuda_runtime_search_roots_file}")
    endif()
    set(_cuda_classifier_runtime_dir "")
    if(SD_ZLUDA)
        set(_cuda_classifier_runtime_dir
            "$<TARGET_FILE_DIR:${main_target_name}>/zluda-runtime-package")
    endif()

    # Always refresh the manifest and build-toolchain metadata. This also clears
    # compiler runtimes left by a previous Triton-enabled configuration.
    add_custom_command(TARGET ${main_target_name} POST_BUILD
        COMMAND "${CMAKE_COMMAND}"
            ${_cuda_runtime_stage_args}
            "-DPRIMARY_RUNTIME=$<TARGET_FILE:${main_target_name}>"
            "-DRUNTIME_POLICY=$<IF:$<BOOL:${SD_ZLUDA}>,zluda-amd,default>"
            "-DREADELF=${CMAKE_READELF}"
            "-DOBJDUMP=${CMAKE_OBJDUMP}"
            "-DOTOOL=${CMAKE_OTOOL}"
            "-DPATCHELF_EXECUTABLE=${_cuda_patchelf_executable}"
            "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DOUTPUT_DIR=$<TARGET_FILE_DIR:${main_target_name}>"
            "-DPACKAGE_DIR=${_cuda_classifier_runtime_dir}"
            "-P${CMAKE_SOURCE_DIR}/cmake/StageSharedRuntime.cmake"
        VERBATIM)

    # JVM library
    if(JVM_LIBRARY)
        target_link_libraries(${main_target_name} PUBLIC ${JVM_LIBRARY})
    endif()

    # OpenMP
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(${main_target_name} PUBLIC OpenMP::OpenMP_CXX)
    else()
        target_link_libraries(${main_target_name} PUBLIC "-fopenmp")
    endif()
    link_cuda_cross_openmp_runtime(${main_target_name})

    # SDZ SameDiff archives are ZIP/DEFLATE by default, so link zlib when available.
    if(WIN32 AND MINGW)
        set(ZLIB_USE_STATIC_LIBS ON)
    endif()
    find_package(ZLIB QUIET)
    if(ZLIB_FOUND)
        set(_sdx_object_target "${main_target_name}_object")
        if(TARGET ${_sdx_object_target})
            target_compile_definitions(${_sdx_object_target} PUBLIC HAVE_ZLIB=1)
            target_link_libraries(${_sdx_object_target} PUBLIC ZLIB::ZLIB)
        endif()
        target_link_libraries(${main_target_name} PUBLIC ZLIB::ZLIB)
        target_compile_definitions(${main_target_name} PUBLIC HAVE_ZLIB=1)
        message(STATUS "🔗 Linking zlib for SDZ DEFLATE support")
    else()
        message(WARNING "⚠️ zlib not found - SDZ reader supports STORED ZIP entries only")
    endif()

    install(TARGETS ${main_target_name} DESTINATION .)
endfunction()

function(setup_cuda_language)
    if(NOT DEFINED _CMAKE_CUDA_WHOLE_FLAG)
        if(WIN32)
            set(_CMAKE_CUDA_WHOLE_FLAG "/WHOLEARCHIVE:" CACHE INTERNAL "CUDA whole archive flag")
        else()
            set(_CMAKE_CUDA_WHOLE_FLAG "-Wl,--whole-archive" CACHE INTERNAL "CUDA whole archive flag")
        endif()
    endif()

    include(CheckLanguage)
    check_language(CUDA)

    if(NOT CMAKE_CUDA_COMPILER)
        find_program(NVCC_EXECUTABLE nvcc)
        if(NVCC_EXECUTABLE)
            set(CMAKE_CUDA_COMPILER ${NVCC_EXECUTABLE} PARENT_SCOPE)
        else()
            message(FATAL_ERROR "CUDA compiler not found. Please ensure CUDA toolkit is installed and nvcc is in PATH.")
        endif()
    endif()
endfunction()

function(configure_windows_cuda_build)
    if(NOT WIN32)
        return()
    endif()

    set(CMAKE_VERBOSE_MAKEFILE "${SD_VERBOSE_BUILD}" PARENT_SCOPE)
    set(CMAKE_CUDA_VERBOSE_FLAG "${SD_VERBOSE_BUILD}" PARENT_SCOPE)

    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_OBJECTS OFF PARENT_SCOPE)
    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF PARENT_SCOPE)
    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES OFF PARENT_SCOPE)
    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LINK_OBJECTS OFF PARENT_SCOPE)

    set(CMAKE_CUDA_DEPFILE_FORMAT "" PARENT_SCOPE)
    set(CMAKE_CUDA_DEPENDS_USE_COMPILER OFF PARENT_SCOPE)

    set(CMAKE_CUDA_COMPILE_OPTIONS_MSVC_RUNTIME_LIBRARY_MultiThreaded "" PARENT_SCOPE)
    set(CMAKE_CUDA_COMPILE_OPTIONS_MSVC_RUNTIME_LIBRARY_MultiThreadedDLL "" PARENT_SCOPE)
    set(CMAKE_CUDA_COMPILE_OPTIONS_MSVC_RUNTIME_LIBRARY_MultiThreadedDebug "" PARENT_SCOPE)
    set(CMAKE_CUDA_COMPILE_OPTIONS_MSVC_RUNTIME_LIBRARY_MultiThreadedDebugDLL "" PARENT_SCOPE)

    set(CMAKE_CXX_FLAGS "" PARENT_SCOPE)
    set_property(GLOBAL PROPERTY RULE_MESSAGES ON)
    set_property(GLOBAL PROPERTY TARGET_MESSAGES ON)
endfunction()

# Resolve the PTX images used by ZLUDA without changing ordinary CUDA
# architecture selection. ZLUDA translates virtual PTX at runtime; emitting
# NVIDIA SASS or silently forcing an unrelated legacy target makes the runtime
# choose an invalid payload on modern AMD GPUs.
function(resolve_zluda_ptx_architectures COMPUTE_VALUE)
    if(NOT SD_ZLUDA)
        return()
    endif()

    set(_requested "${COMPUTE_VALUE}")
    string(STRIP "${_requested}" _requested)
    string(TOLOWER "${_requested}" _requested_lower)
    # The CUDA profile keywords (see resolve_cuda_architectures) name no PTX
    # target, so they select the ZLUDA default below.
    set(_explicit TRUE)
    if(_requested STREQUAL "" OR
       _requested_lower STREQUAL "dev" OR
       _requested_lower STREQUAL "native" OR
       _requested_lower STREQUAL "auto" OR
       _requested_lower STREQUAL "release" OR
       _requested_lower STREQUAL "all")
        set(_explicit FALSE)
    endif()

    # An explicit user/build value is authoritative. Only the ZLUDA fallback
    # is ROCm-aware; normal CUDA continues through the existing code below.
    if(NOT _explicit)
        set(_rocm_root "")
        set(_rocm_major "")
        set(_rocm_minor "")
        set(_rocm_candidates
            "${ROCM_PATH}"
            "$ENV{ROCM_PATH}"
            "$ENV{ROCM_HOME}"
            "$ENV{HIP_PATH}"
            "/opt/rocm")
        foreach(_rocm_candidate IN LISTS _rocm_candidates)
            if(NOT _rocm_candidate STREQUAL "" AND
               EXISTS "${_rocm_candidate}/include/hip/hip_runtime.h")
                get_filename_component(_rocm_root "${_rocm_candidate}" REALPATH)
                break()
            endif()
        endforeach()

        # Release workers normally use a versioned ROCm root (for example
        # /opt/rocm-6.2.4). Also accept the canonical ROCm version header when
        # /opt/rocm is an unversioned installation.
        if(_rocm_root)
            get_filename_component(_rocm_root_name "${_rocm_root}" NAME)
            if(_rocm_root_name MATCHES "^rocm[-_]([0-9]+)[.]([0-9]+)")
                set(_rocm_major "${CMAKE_MATCH_1}")
                set(_rocm_minor "${CMAKE_MATCH_2}")
            endif()

            if(_rocm_major STREQUAL "")
                foreach(_rocm_version_header IN ITEMS
                        "${_rocm_root}/include/rocm-core/rocm_version.h"
                        "${_rocm_root}/include/hip/hip_version.h")
                    if(EXISTS "${_rocm_version_header}")
                        file(STRINGS "${_rocm_version_header}" _rocm_version_lines
                             REGEX "ROCM_VERSION_(MAJOR|MINOR)")
                        foreach(_rocm_version_line IN LISTS _rocm_version_lines)
                            if(_rocm_version_line MATCHES
                               "ROCM_VERSION_MAJOR[ \\t]+([0-9]+)")
                                set(_rocm_major "${CMAKE_MATCH_1}")
                            elseif(_rocm_version_line MATCHES
                                   "ROCM_VERSION_MINOR[ \\t]+([0-9]+)")
                                set(_rocm_minor "${CMAKE_MATCH_1}")
                            endif()
                        endforeach()
                    endif()
                endforeach()
            endif()
        endif()

        # ZLUDA's documented CUDA virtual-architecture contract is compute_80,
        # compute_86, or compute_89. Keep both ROCm 6 and ROCm 7 on the
        # conservative compute_86 baseline; newer virtual targets (notably
        # compute_90) are not translated reliably by ZLUDA and must not leak
        # into an automatic release build.
        if(_rocm_major STREQUAL "6" OR _rocm_major STREQUAL "7")
            set(_requested "8.6")
        else()
            set(_requested "8.6")
            if(_rocm_major STREQUAL "")
                message(WARNING
                    "ZLUDA ROCm version could not be detected; defaulting PTX target to compute_86")
            else()
                message(WARNING
                    "ZLUDA ROCm ${_rocm_major}.${_rocm_minor} is outside the validated 6.x/7.x policy; "
                    "defaulting PTX target to compute_86")
            endif()
        endif()
        message(STATUS
            "ZLUDA PTX defaults: ROCm=${_rocm_major}.${_rocm_minor}, targets='${_requested}'")
    else()
        message(STATUS "ZLUDA PTX targets requested by build: '${_requested}'")
    endif()

    # Normalize both comma- and whitespace-separated libnd4j.compute values.
    string(REGEX REPLACE "[ \\t,]+" ";" _arch_list "${_requested}")
    set(_arch_flags "")
    set(_normalized_targets "")
    foreach(_arch IN LISTS _arch_list)
        string(STRIP "${_arch}" _arch)
        if(_arch STREQUAL "")
            continue()
        endif()
        string(REPLACE "." "" _arch_clean "${_arch}")
        if(NOT _arch_clean MATCHES "^[0-9][0-9]$")
            message(FATAL_ERROR
                "Invalid ZLUDA PTX compute target '${_arch}'; use values such as 8.0, 8.6, or 8.9")
        endif()
        set(_zluda_supported FALSE)
        foreach(_supported_arch IN ITEMS 80 86 89)
            if(_arch_clean STREQUAL "${_supported_arch}")
                set(_zluda_supported TRUE)
                break()
            endif()
        endforeach()
        if(NOT _zluda_supported)
            message(FATAL_ERROR
                "Unsupported ZLUDA PTX compute target '${_arch}'; ZLUDA supports compute_80, compute_86, and compute_89")
        endif()
        list(APPEND _normalized_targets "${_arch_clean}")
        list(APPEND _arch_flags
            "-gencode arch=compute_${_arch_clean},code=compute_${_arch_clean}")
    endforeach()

    if(NOT _arch_flags)
        message(FATAL_ERROR "ZLUDA requires at least one PTX compute target")
    endif()

    list(REMOVE_DUPLICATES _normalized_targets)
    list(REMOVE_DUPLICATES _arch_flags)
    string(REPLACE ";" " " _arch_flags_string "${_arch_flags}")
    string(REPLACE ";" "," _normalized_targets_string "${_normalized_targets}")
    set(CUDA_ARCH_FLAGS "${_arch_flags_string}" PARENT_SCOPE)
    set(ZLUDA_PTX_TARGETS "${_normalized_targets_string}" PARENT_SCOPE)
    set(CMAKE_CUDA_ARCHITECTURES "OFF" PARENT_SCOPE)
    message(STATUS
        "ZLUDA PTX flags: ${_arch_flags_string} (targets=${_normalized_targets_string})")
endfunction()

# CUDA architectures (ADR 0124). COMPUTE, which Maven sets from
# libnd4j.compute, is an explicit list of compute capabilities such as
# "8.6 9.0", "12.1" or "80,86": SASS for exactly those targets and no PTX.
# When COMPUTE is empty, the profile in SD_COMPUTE_PROFILE (Maven
# libnd4j.compute.profile) picks the targets for the toolkit being used:
#
#   dev      The default. SASS for each distinct GPU architecture on the build
#            machine and no PTX, so each kernel compiles once and nothing is
#            JIT-compiled at load. With no visible GPU, or when
#            cross-compiling, it builds sm_86 SASS plus compute_86 PTX, which
#            runs on every GPU from compute capability 8.6 on.
#   release  SASS for each SD_CUDA_RELEASE_ARCHITECTURES target the toolkit
#            can generate, plus PTX for the newest of them so GPUs released
#            after the build can JIT-compile it. CUDA 12.9 and 13.1 build
#            sm_80/86/90/100/120 plus compute_120 PTX; CUDA 12.6, which
#            predates Blackwell, builds sm_80/86/90 plus compute_90 PTX.
#
# COMPUTE also accepts a profile name, and the older keywords "auto"/"native"
# (dev) and "all" (release).
#
# SASS for X.Y also runs on X.Z when Z >= Y, so the release targets cover
# compute capability 8.0 (A100), 8.6 and 8.9 (RTX 30/40, A10, L4, L40),
# 9.0 (H100/H200), 10.0 and 10.3 (B200/B300), and 12.0 and 12.1 (RTX 50,
# RTX PRO Blackwell, DGX Spark). Turing (7.5) and older are not release
# targets (ADR 0041).
set(SD_COMPUTE_PROFILE "dev" CACHE STRING
    "CUDA architecture profile used when COMPUTE is empty: dev or release")
set_property(CACHE SD_COMPUTE_PROFILE PROPERTY STRINGS dev release)
set(SD_CUDA_RELEASE_ARCHITECTURES 80 86 90 100 120)

# Sets OUT_VAR to the SASS targets (for example 80;86;90) the CUDA compiler
# can generate, or to an empty list when nvcc cannot be queried.
function(sd_cuda_compiler_sass_architectures OUT_VAR)
    set(_supported "")
    if(CMAKE_CUDA_COMPILER)
        execute_process(
            COMMAND "${CMAKE_CUDA_COMPILER}" --list-gpu-code
            RESULT_VARIABLE _result
            OUTPUT_VARIABLE _output
            ERROR_QUIET)
        if(_result EQUAL 0)
            string(REPLACE "\n" ";" _lines "${_output}")
            foreach(_line IN LISTS _lines)
                string(STRIP "${_line}" _line)
                if(_line MATCHES "^sm_([0-9]+)$")
                    list(APPEND _supported "${CMAKE_MATCH_1}")
                endif()
            endforeach()
        endif()
    endif()
    set(${OUT_VAR} "${_supported}" PARENT_SCOPE)
endfunction()

# Sets OUT_VAR to the distinct SASS targets of the GPUs on this machine (121
# on DGX Spark, 86;89 on a machine with an RTX 3090 and an RTX 4090), or to an
# empty list when no GPU is visible or the build is cross-compiling.
function(sd_cuda_native_architectures OUT_VAR)
    set(_native "")
    foreach(_entry IN LISTS CMAKE_CUDA_ARCHITECTURES_NATIVE)
        if(_entry MATCHES "^([0-9]+)")
            list(APPEND _native "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    # CMake detects native architectures only from 3.24 on, and only when the
    # CUDA runtime works, which a driver older than the toolkit prevents.
    # nvidia-smi still reports the GPU in both cases.
    if(NOT _native AND NOT CMAKE_CROSSCOMPILING)
        find_program(SD_NVIDIA_SMI_EXECUTABLE nvidia-smi)
        mark_as_advanced(SD_NVIDIA_SMI_EXECUTABLE)
        if(SD_NVIDIA_SMI_EXECUTABLE)
            execute_process(
                COMMAND "${SD_NVIDIA_SMI_EXECUTABLE}" --query-gpu=compute_cap --format=csv,noheader
                RESULT_VARIABLE _result
                OUTPUT_VARIABLE _output
                ERROR_QUIET
                TIMEOUT 60)
            if(_result EQUAL 0)
                string(REPLACE "\n" ";" _lines "${_output}")
                foreach(_line IN LISTS _lines)
                    string(STRIP "${_line}" _line)
                    if(_line MATCHES "^([0-9]+)[.]([0-9])$")
                        list(APPEND _native "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
                    endif()
                endforeach()
            endif()
        endif()
    endif()
    if(_native)
        list(REMOVE_DUPLICATES _native)
    endif()
    set(${OUT_VAR} "${_native}" PARENT_SCOPE)
endfunction()

# Resolves COMPUTE_VALUE, or PROFILE_VALUE when COMPUTE_VALUE is empty, to
# nvcc -gencode flags as described above. Sets CUDA_ARCH_FLAGS and
# SD_CUDA_ARCH_SUMMARY in the caller.
function(resolve_cuda_architectures COMPUTE_VALUE PROFILE_VALUE)
    string(STRIP "${PROFILE_VALUE}" _profile_value)
    string(TOLOWER "${_profile_value}" _profile_value)
    if(_profile_value STREQUAL "")
        set(_profile_value "dev")
    elseif(NOT _profile_value STREQUAL "dev" AND NOT _profile_value STREQUAL "release")
        message(FATAL_ERROR "Unknown CUDA compute profile '${PROFILE_VALUE}'; use dev or release")
    endif()
    string(STRIP "${COMPUTE_VALUE}" _requested)
    string(TOLOWER "${_requested}" _requested_lower)
    # Targets in COMPUTE override the profile.
    if(_requested_lower STREQUAL "")
        set(_requested_lower "${_profile_value}")
    endif()
    set(_toolkit "CUDA ${CMAKE_CUDA_COMPILER_VERSION}")
    # An empty list means nvcc could not be queried; nvcc then reports any
    # unsupported target itself.
    sd_cuda_compiler_sass_architectures(_supported)
    string(REPLACE ";" " " _supported_text "${_supported}")

    set(_sass "")
    set(_ptx "")
    if(_requested_lower STREQUAL "dev" OR
       _requested_lower STREQUAL "native" OR
       _requested_lower STREQUAL "auto")
        set(_profile "dev")
        sd_cuda_native_architectures(_native)
        foreach(_arch IN LISTS _native)
            if(NOT _supported OR _arch IN_LIST _supported)
                list(APPEND _sass "${_arch}")
                continue()
            endif()
            # A GPU newer than the toolkit runs the closest older SASS of its
            # major version (sm_120 on a 12.1 GPU with CUDA 12.8).
            math(EXPR _major "${_arch} / 10")
            math(EXPR _minor "${_arch} % 10")
            set(_closest "")
            foreach(_candidate IN LISTS _supported)
                math(EXPR _candidate_major "${_candidate} / 10")
                math(EXPR _candidate_minor "${_candidate} % 10")
                if(_candidate_major EQUAL _major AND _candidate_minor LESS_EQUAL _minor)
                    if(_closest STREQUAL "" OR _candidate GREATER _closest)
                        set(_closest "${_candidate}")
                    endif()
                endif()
            endforeach()
            if(_closest STREQUAL "")
                message(WARNING
                    "${_toolkit} cannot generate code for the sm_${_arch} GPU on this machine "
                    "(it supports ${_supported_text}); the dev build will not run on that GPU")
            else()
                message(STATUS
                    "${_toolkit} has no sm_${_arch} target; building sm_${_closest}, which runs on sm_${_arch}")
                list(APPEND _sass "${_closest}")
            endif()
        endforeach()
        if(_sass)
            list(REMOVE_DUPLICATES _sass)
        elseif(_native)
            message(FATAL_ERROR
                "${_toolkit} cannot generate code for any GPU on this machine (it supports ${_supported_text}). "
                "Use a toolkit that supports the GPU or set libnd4j.compute to explicit targets.")
        else()
            # Nothing to target natively: the baseline runs on every GPU from
            # compute capability 8.6 on, directly or through PTX JIT.
            set(_profile "dev, no GPU detected")
            set(_sass 86)
            set(_ptx 86)
        endif()
    elseif(_requested_lower STREQUAL "release" OR _requested_lower STREQUAL "all")
        set(_profile "release")
        set(_release_arches "${SD_CUDA_RELEASE_ARCHITECTURES}")
        if(CMAKE_CUDA_COMPILER_VERSION AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "12.8")
            # CUDA toolkits before 12.8 lack ZSTD --compress-mode=size fatbin
            # compression and fall back to LZ4, pushing sm_80/86/90 + compute_90
            # past the 2 GiB image/relocation ceiling on both Windows PE32+
            # (LINK fatal error LNK1248) and Linux x86_64 ELF (R_X86_64_PC32 /
            # R_X86_64_REX_GOTPCRELX relocation truncated to fit).
            # Per NVIDIA binary compatibility (sm_X.Y runs natively with zero JIT
            # on all sm_X.Z where Z >= Y), sm_80 covers 8.0/8.6/8.7/8.9 natively
            # while sm_90 covers Hopper and compute_90 PTX covers newer GPUs.
            list(REMOVE_ITEM _release_arches 86)
        endif()
        foreach(_arch IN LISTS _release_arches)
            if(NOT _supported OR _arch IN_LIST _supported)
                list(APPEND _sass "${_arch}")
            endif()
        endforeach()
        if(NOT _sass)
            string(REPLACE ";" " " _release_text "${SD_CUDA_RELEASE_ARCHITECTURES}")
            message(FATAL_ERROR
                "${_toolkit} supports none of the release targets ${_release_text} (it supports ${_supported_text})")
        endif()
        # PTX of the newest target lets GPUs newer than every SASS target
        # JIT-compile the library.
        foreach(_arch IN LISTS _sass)
            if(_ptx STREQUAL "" OR _arch GREATER _ptx)
                set(_ptx "${_arch}")
            endif()
        endforeach()
    else()
        set(_profile "explicit")
        string(REGEX REPLACE "[ \t,]+" ";" _arch_list "${_requested}")
        foreach(_arch IN LISTS _arch_list)
            if(_arch STREQUAL "")
                continue()
            endif()
            string(REPLACE "." "" _arch_clean "${_arch}")
            if(NOT _arch MATCHES "^[0-9]+([.][0-9]+)?$" OR NOT _arch_clean MATCHES "^[0-9][0-9][0-9]?$")
                message(FATAL_ERROR
                    "Invalid CUDA compute target '${_arch}'; use targets such as 8.6, 9.0, or 12.1, "
                    "or leave libnd4j.compute empty to use libnd4j.compute.profile")
            endif()
            if(_supported AND NOT _arch_clean IN_LIST _supported)
                message(FATAL_ERROR
                    "${_toolkit} cannot generate sm_${_arch_clean} for compute target '${_arch}' "
                    "(it supports ${_supported_text})")
            endif()
            list(APPEND _sass "${_arch_clean}")
        endforeach()
        if(NOT _sass)
            message(FATAL_ERROR "No CUDA compute target in '${COMPUTE_VALUE}'")
        endif()
        list(REMOVE_DUPLICATES _sass)
    endif()

    set(_flags "")
    set(_sass_text "")
    foreach(_arch IN LISTS _sass)
        string(APPEND _flags " -gencode arch=compute_${_arch},code=sm_${_arch}")
        string(APPEND _sass_text " sm_${_arch}")
    endforeach()
    if(_ptx STREQUAL "")
        set(_ptx_text "none")
    else()
        string(APPEND _flags " -gencode arch=compute_${_ptx},code=compute_${_ptx}")
        set(_ptx_text "compute_${_ptx}")
    endif()
    string(STRIP "${_flags}" _flags)
    string(STRIP "${_sass_text}" _sass_text)
    set(CUDA_ARCH_FLAGS "${_flags}" PARENT_SCOPE)
    set(SD_CUDA_ARCH_SUMMARY "profile=${_profile}, SASS=${_sass_text}, PTX=${_ptx_text}" PARENT_SCOPE)
endfunction()

function(configure_cuda_architecture_flags COMPUTE)
    if(SD_ZLUDA)
        resolve_zluda_ptx_architectures("${COMPUTE}")
        set(CUDA_ARCH_FLAGS "${CUDA_ARCH_FLAGS}" PARENT_SCOPE)
        set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}" PARENT_SCOPE)
        set(ZLUDA_PTX_TARGETS "${ZLUDA_PTX_TARGETS}" PARENT_SCOPE)
        set(SD_CUDA_ARCH_SUMMARY "ZLUDA PTX=${ZLUDA_PTX_TARGETS}" PARENT_SCOPE)
        return()
    endif()

    # SD_GCC_FUNCTRACE: sm_86
    if(SD_GCC_FUNCTRACE)
        set(CUDA_ARCH_FLAGS "-gencode arch=compute_86,code=sm_86" PARENT_SCOPE)
        set(CMAKE_CUDA_ARCHITECTURES "86" PARENT_SCOPE)
        set(SD_CUDA_ARCH_SUMMARY "functrace, SASS=sm_86" PARENT_SCOPE)
        return()
    endif()

    resolve_cuda_architectures("${COMPUTE}" "${SD_COMPUTE_PROFILE}")
    set(CUDA_ARCH_FLAGS "${CUDA_ARCH_FLAGS}" PARENT_SCOPE)
    set(SD_CUDA_ARCH_SUMMARY "${SD_CUDA_ARCH_SUMMARY}" PARENT_SCOPE)
endfunction()

function(build_cuda_compiler_flags CUDA_ARCH_FLAGS)
    set(LOCAL_CUDA_FLAGS "")

    # ZLUDA compatibility
    set(ZLUDA_MODE OFF)
    if(SD_ZLUDA)
        set(ZLUDA_MODE ON)
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --relocatable-device-code=false")
    endif()

    if(WIN32 AND MSVC)
        set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER} PARENT_SCOPE)
        set(LOCAL_CUDA_FLAGS "-maxrregcount=128")

        # Verbose flags only when requested
        if(SD_VERBOSE_CUDA)
            set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --verbose --ptxas-options=-v --resource-usage")
            set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-showIncludes -Xcompiler=-verbose")
            set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xlinker=-VERBOSE -Xlinker=-TIME")
        endif()

        # Use hyphen prefix (-std:c++17) not slash (/std:c++17) for all MSVC flags
        # passed via -Xcompiler. sccache wraps nvcc and misparses slash-prefixed flags
        # as drive-relative paths on Windows (e.g. /bigobj → D:\bigobj).
        # MSVC cl.exe accepts both / and - as option prefixes.
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-std:c++17")

        if(WIN32 AND NOT CMAKE_CUDA_HOST_COMPILER)
            find_program(CL_IN_PATH cl.exe)
            if(CL_IN_PATH)
                get_filename_component(CL_DIR ${CL_IN_PATH} DIRECTORY)
                if(CL_DIR MATCHES "x64")
                    set(CMAKE_CUDA_HOST_COMPILER ${CL_IN_PATH})
                else()
                    get_filename_component(CL_PARENT ${CL_DIR} DIRECTORY)
                    if(EXISTS "${CL_PARENT}/x64/cl.exe")
                        set(CMAKE_CUDA_HOST_COMPILER "${CL_PARENT}/x64/cl.exe")
                    endif()
                endif()
            endif()
        endif()

        if(WIN32 AND NOT CMAKE_CUDA_HOST_COMPILER)
            set(COMMON_PATHS
                    "C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC"
                    "C:/Program Files (x86)/Microsoft Visual Studio/2019/BuildTools/VC/Tools/MSVC"
                    "C:/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC"
            )

            foreach(BASE_PATH ${COMMON_PATHS})
                if(EXISTS ${BASE_PATH})
                    file(GLOB MSVC_VERSIONS "${BASE_PATH}/*")
                    if(MSVC_VERSIONS)
                        list(SORT MSVC_VERSIONS)
                        list(REVERSE MSVC_VERSIONS)
                        list(GET MSVC_VERSIONS 0 LATEST_MSVC)
                        set(CANDIDATE_COMPILER "${LATEST_MSVC}/bin/Hostx64/x64/cl.exe")
                        if(EXISTS ${CANDIDATE_COMPILER})
                            set(CMAKE_CUDA_HOST_COMPILER ${CANDIDATE_COMPILER})
                            break()
                        endif()
                    endif()
                endif()
            endforeach()
        endif()

        if(WIN32 AND CMAKE_CUDA_HOST_COMPILER AND NOT EXISTS ${CMAKE_CUDA_HOST_COMPILER})
            message(WARNING "CUDA host compiler path does not exist: ${CMAKE_CUDA_HOST_COMPILER}")
            unset(CMAKE_CUDA_HOST_COMPILER)
        endif()

        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-std:c++17 -Xcompiler=-bigobj -Xcompiler=-EHsc -Xcompiler=-Zc:preprocessor")
        set(CMAKE_CXX_FLAGS "" PARENT_SCOPE)
    else()
        # Unix/Linux
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -maxrregcount=128")

        # Verbose flags only when requested
        if(SD_VERBOSE_CUDA)
            set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --verbose --ptxas-options=-v --resource-usage")
        endif()

        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            if(SD_VERBOSE_CUDA)
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-v -Xcompiler=-H -Xlinker=-v -Xlinker=--verbose")
            endif()

            if(SD_GCC_FUNCTRACE OR SD_ZLUDA)
                # Large binary support flags. ZLUDA's all-ops CUDA library can
                # span more than 2 GiB between code and read-only data, which
                # requires the large model. Lifecycle tracing builds retain the
                # established medium model.
                if(SD_ZLUDA)
                    set(DL4J_LARGE_BINARY_CODE_MODEL "large")
                else()
                    set(DL4J_LARGE_BINARY_CODE_MODEL "medium")
                endif()
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-fPIC")
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-mcmodel=${DL4J_LARGE_BINARY_CODE_MODEL}")
                if(SD_ZLUDA)
                    # GCC 11 emits 32-bit jump-table references at the project's
                    # -O level even under the large code model. They overflow
                    # once ZLUDA's all-ops image separates text and rodata by
                    # more than 2 GiB.
                    set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-fno-jump-tables")
                endif()
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-fno-plt")
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-fno-asynchronous-unwind-tables")
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-fno-omit-frame-pointer")
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-gsplit-dwarf")
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -lineinfo")

                # Linker selection for large binaries. Gold overflows its
                # APLT and .eh_frame relocations on ZLUDA's >2 GiB all-ops
                # image, so that classifier requires LLD. Keep the established
                # Gold-first fallback for lifecycle tracing builds.
                find_program(GOLD_LINKER ld.gold)
                find_program(LLD_LINKER ld.lld)
                find_program(MOLD_LINKER mold)

                set(LINKER_FLAG "")
                set(LINKER_PATH_FLAG "")
                set(LINKER_EXTRA_FLAGS "")
                if(SD_ZLUDA)
                    # The ZLUDA linker is not searched for here: setup_zluda() resolves it
                    # (DL4J_ZLUDA_LINKER, else the selected ROCm SDK's own ld.lld), proves it
                    # runs, and links it into this private -B directory as ld.lld. That runs
                    # after this function because the ROCm SDK is selected there.
                    # -fuse-ld=lld makes GCC resolve "ld.lld" by name on its program path at
                    # link time, so the directory holds only that one name; every other tool
                    # GCC looks up falls through to its normal search. Link flags only:
                    # compile flags would change every object's compiler-cache key.
                    set(LINKER_FLAG "-fuse-ld=lld")
                    set(LINKER_PATH_FLAG "-B${CMAKE_BINARY_DIR}/dl4j_lld/")
                    set(LINKER_EXTRA_FLAGS
                        "-Wl,--icf=all -Wl,--gc-sections -Wl,--as-needed -Wl,-z,notext")
                elseif(GOLD_LINKER)
                    set(LINKER_FLAG "-fuse-ld=gold")
                    set(LINKER_EXTRA_FLAGS "-Wl,--icf=safe -Wl,--no-keep-memory -Wl,-z,notext -Wl,--no-relax -Wl,--sort-section=name")
                elseif(LLD_LINKER)
                    set(LINKER_FLAG "-fuse-ld=lld")
                    set(LINKER_EXTRA_FLAGS "-Wl,--icf=all")
                elseif(MOLD_LINKER)
                    set(LINKER_FLAG "-fuse-ld=mold")
                endif()

                set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -mcmodel=${DL4J_LARGE_BINARY_CODE_MODEL} -fno-plt -gsplit-dwarf ${LINKER_FLAG}")
                if(SD_ZLUDA)
                    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-jump-tables")
                endif()
                add_compile_options($<$<COMPILE_LANGUAGE:C>:-Wa,-mrelax-relocations=no>)
                add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wa,-mrelax-relocations=no>)
                set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} ${LINKER_FLAG} ${LINKER_PATH_FLAG} ${LINKER_EXTRA_FLAGS}")
                set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${LINKER_FLAG} ${LINKER_PATH_FLAG} ${LINKER_EXTRA_FLAGS}")

                # Cache the values for subsequent configures and explicitly return
                # them to setup_cuda_build(). CACHE writes alone do not replace an
                # inherited normal variable inside a CMake function scope.
                set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" CACHE STRING "C++ compiler flags" FORCE)
                set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS}" CACHE STRING "Shared library linker flags" FORCE)
                set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}" CACHE STRING "Executable linker flags" FORCE)
                set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" PARENT_SCOPE)
                set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS}" PARENT_SCOPE)
                set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}" PARENT_SCOPE)

                if(LINKER_FLAG)
                    set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=${LINKER_FLAG}")
                endif()
            else()
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-fPIC -Xcompiler=-fpermissive")
            endif()

            # Surface implicit floating-point narrowing in CUDA host-compiled TUs the same
            # way CompilerFlags.cmake does for plain C++ host sources (see that file for the
            # full rationale): a warning only, forwarded through nvcc's GCC host compiler.
            include(CheckCXXCompilerFlag)
            check_cxx_compiler_flag("-Wfloat-conversion" SD_CXX_SUPPORTS_WFLOAT_CONVERSION)
            if(SD_CXX_SUPPORTS_WFLOAT_CONVERSION)
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-Wfloat-conversion")
            endif()
        endif()
    endif()

    if("${SD_PTXAS}" STREQUAL "ON")
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --ptxas-options=-v")
    endif()

    if(SD_KEEP_NVCC_OUTPUT)
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --keep")
    endif()

    if(DEFINED CUDA_ARCH_FLAGS)
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} ${CUDA_ARCH_FLAGS}")
    endif()
    # Native device arithmetic is SEPARATE, as host arithmetic is
    # (CompilerOptimizations.cmake's -ffp-contract=off; ADR-0141 NativeFmaPolicy):
    # a multiply feeding an add rounds twice. nvcc's --fmad=true default fuses
    # whichever products the kernel's own source text happens to place beside a
    # sum, so native results depended on how each helper was written rather than
    # on the op's KernelSpec formula, and every compiled lane would have had to
    # guess that per expression. Explicit fma (__fma_rn, std::fma, fused
    # kernels) is unaffected.
    set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --fmad=false")
    # The host half of every .cu is compiled by the host compiler nvcc drives;
    # it gets the same -ffp-contract=off the C/C++ sources do. MSVC does not
    # contract under its default /fp:precise.
    if(NOT WIN32)
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -Xcompiler=-ffp-contract=off")
    endif()
    if(SD_ZLUDA)
        # Keep CUDA runtime registration in one classifier-owned shared CUDART
        # instance on every platform. Static CUDART is especially problematic on
        # Windows because its archive can exceed MSVC's object-count limit.
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --cudart=shared --expt-extended-lambda -Xfatbin -compress-all")
    elseif((WIN32 OR SCCACHE_PROGRAM OR SD_COMPUTE_PROFILE STREQUAL "release") AND CMAKE_CUDA_COMPILER_VERSION AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        # CUDA 12.8/12.9 default -Xfatbin -compress-all to LZ4, which pushes
        # 5-arch release libraries (sm_80/86/90/100/120 + compute_120) past the
        # 2 GiB image/relocation limit on both Windows (LINK fatal error LNK1248,
        # ~3.05 GiB) and Linux x86_64 (R_X86_64_PC32 / R_X86_64_REX_GOTPCRELX).
        # --compress-mode=size enables ZSTD fatbin compression (~2.8x smaller,
        # matching CUDA 13.x defaults) while keeping CUBIN/PTX sccache keys intact.
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --cudart=shared --expt-extended-lambda --compress-mode=size")
    else()
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --cudart=shared --expt-extended-lambda -Xfatbin -compress-all")
    endif()

    if(CMAKE_CUDA_COMPILER_VERSION)
        string(REGEX MATCH "^([0-9]+)" CUDA_VERSION_MAJOR "${CMAKE_CUDA_COMPILER_VERSION}")
        string(REGEX MATCH "^([0-9]+)\\.([0-9]+)" CUDA_VERSION_MATCH "${CMAKE_CUDA_COMPILER_VERSION}")
        string(REGEX REPLACE "^([0-9]+)\\.([0-9]+).*" "\\2" CUDA_VERSION_MINOR "${CMAKE_CUDA_COMPILER_VERSION}")
        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -DCUDA_VERSION_MAJOR=${CUDA_VERSION_MAJOR}")

        # CUDA 11.2+ parallel compilation (not for ZLUDA or functrace)
        if(NOT ZLUDA_MODE AND NOT SD_GCC_FUNCTRACE)
            if(CUDA_VERSION_MAJOR GREATER_EQUAL 11 AND (CUDA_VERSION_MAJOR GREATER 11 OR CUDA_VERSION_MINOR GREATER_EQUAL 2))
                if(DEFINED SD_CUDA_THREADS AND NOT SD_CUDA_THREADS STREQUAL "0")
                    set(NVCC_THREADS ${SD_CUDA_THREADS})
                else()
                    cmake_host_system_information(RESULT NVCC_THREADS QUERY NUMBER_OF_LOGICAL_CORES)
                    cmake_host_system_information(RESULT TOTAL_MEM_MB QUERY TOTAL_PHYSICAL_MEMORY)
                    math(EXPR MEM_BASED_CAP "${TOTAL_MEM_MB} / 4000")
                    if(MEM_BASED_CAP LESS 2)
                        set(MEM_BASED_CAP 2)
                    endif()
                    if(NVCC_THREADS GREATER MEM_BASED_CAP)
                        set(NVCC_THREADS ${MEM_BASED_CAP})
                    endif()
                    if(NVCC_THREADS GREATER 4)
                        set(NVCC_THREADS 4)
                    endif()
                endif()
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --threads ${NVCC_THREADS}")

                if(DEFINED SD_CUDA_SPLIT_COMPILE AND NOT SD_CUDA_SPLIT_COMPILE STREQUAL "0")
                    set(SPLIT_THREADS ${SD_CUDA_SPLIT_COMPILE})
                else()
                    math(EXPR SPLIT_THREADS "${NVCC_THREADS} / 2")
                    if(SPLIT_THREADS LESS 2)
                        set(SPLIT_THREADS 2)
                    endif()
                endif()
                if(SCCACHE_PROGRAM)
                    # sccache's nvcc argument parser does not register --split-compile;
                    # passing a separate numeric token ("--split-compile 1") causes sccache
                    # to treat the number as a second input file and reject every .cu TU with
                    # CannotCache("multiple input files"). Omit when <= 1 (nvcc default) and
                    # use single-token "=" form when > 1.
                    if(SPLIT_THREADS GREATER 1)
                        set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --split-compile=${SPLIT_THREADS}")
                    endif()
                else()
                    set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --split-compile ${SPLIT_THREADS}")
                endif()

                if(SD_CUDA_DEVICE_LTO)
                    set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} -dlto")
                    if(CUDA_VERSION_MAJOR GREATER_EQUAL 12)
                        if(SCCACHE_PROGRAM)
                            if(SPLIT_THREADS GREATER 1)
                                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --split-compile-extended=${SPLIT_THREADS}")
                            endif()
                        else()
                            set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --split-compile-extended ${SPLIT_THREADS}")
                        endif()
                    endif()
                endif()
            endif()
        endif()

        # CUDA 12.8+ time trace
        if(NOT ZLUDA_MODE AND SD_CUDA_TIME_TRACE)
            if(CUDA_VERSION_MAJOR GREATER_EQUAL 13 OR (CUDA_VERSION_MAJOR EQUAL 12 AND CUDA_VERSION_MINOR GREATER_EQUAL 8))
                set(LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS} --fdevice-time-trace")
            endif()
        endif()
    endif()

    # Clean up Windows flags
    if(WIN32)
        string(REGEX REPLACE "-MD[^a-zA-Z]" "" LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
        string(REGEX REPLACE "-MT[^a-zA-Z]" "" LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
        string(REGEX REPLACE "-MF[^a-zA-Z]" "" LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
        string(REGEX REPLACE "-x cu" "" LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
        string(REGEX REPLACE "-fpermissive" "" LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
        string(REGEX REPLACE "-Wno-error" "" LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
        string(REGEX REPLACE "/FS[ ]*" "" LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
        string(REGEX REPLACE "-Xcompiler=-Fd[^,]*,?" "" LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
        string(REGEX REPLACE "-Xcompiler=," "-Xcompiler=" LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
        string(REGEX REPLACE "-Xcompiler=$" "" LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
    endif()

    string(REGEX REPLACE "  +" " " LOCAL_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}")
    string(STRIP "${LOCAL_CUDA_FLAGS}" LOCAL_CUDA_FLAGS)

    set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF PARENT_SCOPE)
    set(CMAKE_CUDA_FLAGS "${LOCAL_CUDA_FLAGS}" CACHE STRING "CUDA compiler flags" FORCE)
endfunction()

# Debug configuration (only called when needed)
function(debug_cuda_configuration)
    message(STATUS "=== CUDA Configuration ===")
    message(STATUS "  Compiler: ${CMAKE_CUDA_COMPILER}")
    message(STATUS "  Version: ${CMAKE_CUDA_COMPILER_VERSION}")
    message(STATUS "  Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    message(STATUS "  Flags: ${CMAKE_CUDA_FLAGS}")
    if(HAVE_CUDNN)
        message(STATUS "  cuDNN: ${CUDNN_VERSION_STRING}")
    endif()
    if(SD_ZLUDA)
        message(STATUS "  ZLUDA: ${SD_ZLUDA_TARGET}")
    endif()
    message(STATUS "==========================")
endfunction()

function(setup_cuda_include_directories)
    setup_cuda_toolkit_paths()

    if(CUDA_INCLUDE_DIRS)
        include_directories(${CUDA_INCLUDE_DIRS})
    endif()

    if(CUDAToolkit_INCLUDE_DIRS)
        set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES ${CUDAToolkit_INCLUDE_DIRS} PARENT_SCOPE)
    endif()
endfunction()

function(setup_cuda_build)
    # TMPDIR: Use build directory instead of /tmp
    set(CUDA_TMPDIR "${CMAKE_BINARY_DIR}/nvcc_tmp")
    file(MAKE_DIRECTORY "${CUDA_TMPDIR}")
    set(ENV{TMPDIR} "${CUDA_TMPDIR}")
    set(ENV{TMP} "${CUDA_TMPDIR}")
    set(ENV{TEMP} "${CUDA_TMPDIR}")

    if(NOT DEFINED _CMAKE_CUDA_WHOLE_FLAG)
        if(WIN32)
            set(_CMAKE_CUDA_WHOLE_FLAG "/WHOLEARCHIVE:" CACHE INTERNAL "CUDA whole archive flag")
        else()
            set(_CMAKE_CUDA_WHOLE_FLAG "-Wl,--whole-archive" CACHE INTERNAL "CUDA whole archive flag")
        endif()
    endif()

    if(SD_GCC_FUNCTRACE)
        add_compile_definitions(SD_GCC_FUNCTRACE=ON)
    endif()

    setup_cuda_include_directories()

    setup_cuda_language()

    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "CUDA compiler not found after enabling CUDA language")
    endif()

    # The architecture profiles query the compiler, so resolve them after it
    # is known.
    configure_cuda_architecture_flags("${COMPUTE}")
    set_property(GLOBAL PROPERTY CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")

    configure_windows_cuda_build()
    build_cuda_compiler_flags("${CUDA_ARCH_FLAGS}")

    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}" PARENT_SCOPE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" PARENT_SCOPE)
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS}" PARENT_SCOPE)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}" PARENT_SCOPE)
    set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES "${CUDA_INCLUDE_DIRS}" PARENT_SCOPE)

    # Print summary
    message(STATUS "CUDA: ${CMAKE_CUDA_COMPILER_VERSION}, ${SD_CUDA_ARCH_SUMMARY}")
    if(SD_ZLUDA)
        message(STATUS "ZLUDA: ${SD_ZLUDA_TARGET}")
    endif()

    add_compile_definitions(SD_CUDA=true)
    set(DEFAULT_ENGINE "samediff::ENGINE_CUDA" PARENT_SCOPE)
endfunction()

function(ensure_cuda_paths_available)
    if(NOT SD_CUDA)
        return()
    endif()

    find_package(CUDAToolkit REQUIRED)
    setup_cuda_toolkit_paths()

    set(CUDA_INCLUDE_DIRS "${CUDA_INCLUDE_DIRS}" PARENT_SCOPE)
    set(CUDA_TOOLKIT_ROOT_DIR "${CUDAToolkit_ROOT}" PARENT_SCOPE)
endfunction()

# Legacy function
function(setup_cudnn)
    setup_modern_cudnn()

    set(HAVE_CUDNN ${HAVE_CUDNN} PARENT_SCOPE)
    if(HAVE_CUDNN)
        set(CUDNN_INCLUDE_DIR ${CUDNN_INCLUDE_DIR} PARENT_SCOPE)
        set(CUDNN ${CUDNN_LIBRARIES} PARENT_SCOPE)
    endif()
endfunction()
