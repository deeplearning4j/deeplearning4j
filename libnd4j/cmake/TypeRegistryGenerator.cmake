function(dump_type_macros_to_disk)
    set(output_file "${CMAKE_BINARY_DIR}/resolved_type_macros.txt")
    message(STATUS "🔍 Extracting macro values: ${output_file}")

    # ========================================================================
    # Generate an extractor-private config.h (required by op_boilerplate.h).
    #
    # Do not write the real ${CMAKE_CURRENT_BINARY_DIR}/include/config.h here:
    # PostBuild.cmake is its sole producer. Touching that widely included header
    # during every configure invalidates nearly every native object even when
    # the final bytes are unchanged.
    # ========================================================================
    set(CONFIG_H_IN "${CMAKE_CURRENT_SOURCE_DIR}/include/config.h.in")
    set(TYPE_REGISTRY_EXTRACTION_INCLUDE_DIR
            "${CMAKE_CURRENT_BINARY_DIR}/type_registry_extraction/include")
    set(CONFIG_H_OUT "${TYPE_REGISTRY_EXTRACTION_INCLUDE_DIR}/config.h")

    file(MAKE_DIRECTORY "${TYPE_REGISTRY_EXTRACTION_INCLUDE_DIR}")

    # Read the template
    file(READ "${CONFIG_H_IN}" CONFIG_H_CONTENT)

    # Build TYPE_DEFINES for config.h
    # The HAS_* family comes from the resolved type availability record (TypeAvailability.cmake), the same
    # list the build config.h (PostBuild.cmake) and the target compile definitions use.
    sd_type_avail_config_defines(TYPE_DEFINES)

    # Perform variable substitutions
    if(HAVE_ONEDNN)
        string(REPLACE "#cmakedefine01 HAVE_ONEDNN" "#define HAVE_ONEDNN 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_ONEDNN" "#define HAVE_ONEDNN 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(HAVE_ARMCOMPUTE)
        string(REPLACE "#cmakedefine01 HAVE_ARMCOMPUTE" "#define HAVE_ARMCOMPUTE 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_ARMCOMPUTE" "#define HAVE_ARMCOMPUTE 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(HAVE_CUDNN)
        string(REPLACE "#cmakedefine01 HAVE_CUDNN" "#define HAVE_CUDNN 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_CUDNN" "#define HAVE_CUDNN 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(HAVE_OPENBLAS)
        string(REPLACE "#cmakedefine01 HAVE_OPENBLAS" "#define HAVE_OPENBLAS 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_OPENBLAS" "#define HAVE_OPENBLAS 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(HAVE_FLATBUFFERS)
        string(REPLACE "#cmakedefine01 HAVE_FLATBUFFERS" "#define HAVE_FLATBUFFERS 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_FLATBUFFERS" "#define HAVE_FLATBUFFERS 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    # HAVE_TRITON_CPU must be replaced BEFORE HAVE_TRITON to avoid substring match
    if(HAVE_TRITON_CPU)
        string(REPLACE "#cmakedefine01 HAVE_TRITON_CPU" "#define HAVE_TRITON_CPU 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_TRITON_CPU" "#define HAVE_TRITON_CPU 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(HAVE_TRITON)
        string(REPLACE "#cmakedefine01 HAVE_TRITON" "#define HAVE_TRITON 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_TRITON" "#define HAVE_TRITON 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(HAVE_MLIR)
        string(REPLACE "#cmakedefine01 HAVE_MLIR" "#define HAVE_MLIR 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_MLIR" "#define HAVE_MLIR 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(HAVE_MLX)
        string(REPLACE "#cmakedefine01 HAVE_MLX" "#define HAVE_MLX 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_MLX" "#define HAVE_MLX 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(HAVE_NNAPI)
        string(REPLACE "#cmakedefine01 HAVE_NNAPI" "#define HAVE_NNAPI 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_NNAPI" "#define HAVE_NNAPI 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(HAVE_CUTLASS)
        string(REPLACE "#cmakedefine01 HAVE_CUTLASS" "#define HAVE_CUTLASS 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_CUTLASS" "#define HAVE_CUTLASS 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(HAVE_OPENVINO)
        string(REPLACE "#cmakedefine01 HAVE_OPENVINO" "#define HAVE_OPENVINO 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_OPENVINO" "#define HAVE_OPENVINO 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(SD_SELECTIVE_TYPES OR SD_TYPE_AVAIL_MODE STREQUAL "SELECTIVE")
        string(REPLACE "#cmakedefine01 SD_SELECTIVE_TYPES" "#define SD_SELECTIVE_TYPES 1" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 SD_SELECTIVE_TYPES" "#define SD_SELECTIVE_TYPES 0" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    # Handle @VAR@ substitutions
    if(DEFINED SD_LIBRARY_NAME)
        string(REPLACE "@SD_LIBRARY_NAME@" "${SD_LIBRARY_NAME}" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REGEX REPLACE "#cmakedefine SD_LIBRARY_NAME[^\n]*\n" "" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(DEFINED ONEDNN_PATH)
        string(REPLACE "@ONEDNN_PATH@" "${ONEDNN_PATH}" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REGEX REPLACE "#cmakedefine ONEDNN_PATH[^\n]*\n" "" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(DEFINED OPENBLAS_PATH)
        # Normalize Windows backslashes so config.h and JavaCPP-generated bindings
        # never receive raw backslash sequences (e.g. \a, \o, \w) as escape characters.
        string(REPLACE "\\" "/" _sd_openblas_path "${OPENBLAS_PATH}")
        string(REPLACE "@OPENBLAS_PATH@" "${_sd_openblas_path}" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
        unset(_sd_openblas_path)
    else()
        # A backend without OpenBLAS (Vulkan) has no path. config.h.in #defines it, so the
        # #cmakedefine pattern never matched and the placeholder reached config.h and the bindings.
        string(REPLACE "@OPENBLAS_PATH@" "" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(DEFINED FLATBUFFERS_PATH)
        string(REPLACE "@FLATBUFFERS_PATH@" "${FLATBUFFERS_PATH}" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REGEX REPLACE "#cmakedefine FLATBUFFERS_PATH[^\n]*\n" "" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    if(DEFINED DEFAULT_ENGINE)
        string(REPLACE "@DEFAULT_ENGINE@" "${DEFAULT_ENGINE}" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    else()
        string(REGEX REPLACE "#cmakedefine DEFAULT_ENGINE[^\n]*\n" "" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")
    endif()

    # Substitute TYPE_DEFINES
    string(REPLACE "@TYPE_DEFINES@" "${TYPE_DEFINES}" CONFIG_H_CONTENT "${CONFIG_H_CONTENT}")

    # This private header may be rewritten on each configure; it is not a
    # dependency of the native build and therefore cannot invalidate objects.
    file(WRITE "${CONFIG_H_OUT}" "${CONFIG_H_CONTENT}")

    # Also generate the matching extraction-private config_base.h (included by op_boilerplate.h).
    set(CONFIG_BASE_H_IN "${CMAKE_CURRENT_SOURCE_DIR}/include/config_base.h.in")
    set(CONFIG_BASE_H_OUT "${TYPE_REGISTRY_EXTRACTION_INCLUDE_DIR}/config_base.h")
    file(READ "${CONFIG_BASE_H_IN}" CONFIG_BASE_H_CONTENT)
    if(HAVE_OPENBLAS)
        string(REPLACE "#cmakedefine01 HAVE_OPENBLAS" "#define HAVE_OPENBLAS 1" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_OPENBLAS" "#define HAVE_OPENBLAS 0" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    endif()
    if(HAVE_FLATBUFFERS)
        string(REPLACE "#cmakedefine01 HAVE_FLATBUFFERS" "#define HAVE_FLATBUFFERS 1" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_FLATBUFFERS" "#define HAVE_FLATBUFFERS 0" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    endif()
    if(HAVE_CUTLASS)
        string(REPLACE "#cmakedefine01 HAVE_CUTLASS" "#define HAVE_CUTLASS 1" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 HAVE_CUTLASS" "#define HAVE_CUTLASS 0" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    endif()
    if(SD_SELECTIVE_TYPES OR SD_TYPE_AVAIL_MODE STREQUAL "SELECTIVE")
        string(REPLACE "#cmakedefine01 SD_SELECTIVE_TYPES" "#define SD_SELECTIVE_TYPES 1" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    else()
        string(REPLACE "#cmakedefine01 SD_SELECTIVE_TYPES" "#define SD_SELECTIVE_TYPES 0" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    endif()
    if(DEFINED SD_LIBRARY_NAME)
        string(REPLACE "@SD_LIBRARY_NAME@" "${SD_LIBRARY_NAME}" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    else()
        string(REGEX REPLACE "#cmakedefine SD_LIBRARY_NAME[^\n]*\n" "" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    endif()
    if(DEFINED OPENBLAS_PATH)
        string(REPLACE "\\" "/" _sd_openblas_path "${OPENBLAS_PATH}")
        string(REPLACE "@OPENBLAS_PATH@" "${_sd_openblas_path}" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
        unset(_sd_openblas_path)
    else()
        string(REPLACE "@OPENBLAS_PATH@" "" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    endif()
    if(DEFINED DEFAULT_ENGINE)
        string(REPLACE "@DEFAULT_ENGINE@" "${DEFAULT_ENGINE}" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    else()
        string(REGEX REPLACE "#cmakedefine DEFAULT_ENGINE[^\n]*\n" "" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    endif()
    string(REPLACE "@TYPE_DEFINES@" "${TYPE_DEFINES}" CONFIG_BASE_H_CONTENT "${CONFIG_BASE_H_CONTENT}")
    file(WRITE "${CONFIG_BASE_H_OUT}" "${CONFIG_BASE_H_CONTENT}")
    message(STATUS "✅ Generated extraction config.h + config_base.h: ${CONFIG_H_OUT}")

    # Create a stub header that blocks CUDA includes
    set(stub_header "${CMAKE_BINARY_DIR}/cuda_stub.h")
    file(WRITE "${stub_header}" "#ifndef CUDA_STUB_H
#define CUDA_STUB_H
#define __CUDA_RUNTIME_H__
#define __CUDA_H__
#define __DRIVER_TYPES_H__
struct cudaStream_t {};
struct cublasHandle_t {};
#endif")

    # Create minimal extraction file
    set(extraction_file "${CMAKE_BINARY_DIR}/extract_types.cpp")
    
    # Determine SD_CUDA value for extraction
    # IMPORTANT: We must UNDEFINE SD_CUDA (not set to 0) for CPU builds because
    # op_boilerplate.h uses #if defined(SD_CUDA) which is true even when SD_CUDA=0
    if(SD_CUDA)
        set(SD_CUDA_DEFINE "#define SD_CUDA 1")
    else()
        set(SD_CUDA_DEFINE "// SD_CUDA not defined (CPU build)")
    endif()
    
    file(WRITE "${extraction_file}" "#include \"${stub_header}\"
${SD_CUDA_DEFINE}
#define HAVE_ONEDNN 0
#define HAVE_ARMCOMPUTE 0
#define HAVE_CUDNN 0
#define COUNT_NARG(...) 1

#include <types/types.h>

===BEGIN_SD_COMMON_TYPES===
SD_COMMON_TYPES
===END_SD_COMMON_TYPES===

===BEGIN_SD_COMMON_TYPES_ALL===
SD_COMMON_TYPES_ALL
===END_SD_COMMON_TYPES_ALL===

===BEGIN_SD_FLOAT_TYPES===
SD_FLOAT_TYPES
===END_SD_FLOAT_TYPES===

===BEGIN_SD_INTEGER_TYPES===
SD_INTEGER_TYPES
===END_SD_INTEGER_TYPES===

===BEGIN_SD_NUMERIC_TYPES===
SD_NUMERIC_TYPES
===END_SD_NUMERIC_TYPES===

===BEGIN_SD_LONG_TYPES===
SD_LONG_TYPES
===END_SD_LONG_TYPES===

===BEGIN_SD_COMMON_TYPES_PART_0===
SD_COMMON_TYPES_PART_0
===END_SD_COMMON_TYPES_PART_0===

===BEGIN_SD_COMMON_TYPES_PART_1===
SD_COMMON_TYPES_PART_1
===END_SD_COMMON_TYPES_PART_1===

===BEGIN_SD_COMMON_TYPES_PART_2===
SD_COMMON_TYPES_PART_2
===END_SD_COMMON_TYPES_PART_2===

===BEGIN_SD_STRING_TYPES===
SD_STRING_TYPES
===END_SD_STRING_TYPES===")

    # Get basic include paths
    set(include_flags
            "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-I${TYPE_REGISTRY_EXTRACTION_INCLUDE_DIR}"
            "-I${CMAKE_CURRENT_BINARY_DIR}/include"
            "-I${CMAKE_CURRENT_BINARY_DIR}"
    )

    # CUDA headers are transitively included when SD_CUDA is defined. The
    # standalone preprocessor invocation does not inherit target include paths,
    # so resolve them from the imported toolkit target first, then retain the
    # normal-variable and toolkit-root fallbacks used by CudaConfiguration.
    if(SD_CUDA)
        set(type_registry_cuda_include_dirs "")
        if(TARGET CUDA::toolkit)
            get_target_property(type_registry_cuda_target_includes
                    CUDA::toolkit INTERFACE_INCLUDE_DIRECTORIES)
            if(type_registry_cuda_target_includes AND
                    NOT type_registry_cuda_target_includes MATCHES "-NOTFOUND$")
                list(APPEND type_registry_cuda_include_dirs
                        ${type_registry_cuda_target_includes})
            endif()
        endif()
        list(APPEND type_registry_cuda_include_dirs
                ${CUDA_INCLUDE_DIRS}
                ${CUDAToolkit_INCLUDE_DIRS}
                ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        foreach(cuda_toolkit_root IN ITEMS
                "${CUDAToolkit_ROOT}"
                "${CUDA_TOOLKIT_ROOT_DIR}"
                "$ENV{CUDA_HOME}"
                "$ENV{CUDA_PATH}")
            if(cuda_toolkit_root)
                list(APPEND type_registry_cuda_include_dirs
                        "${cuda_toolkit_root}/include")
            endif()
        endforeach()

        set(type_registry_cuda_header_found FALSE)
        foreach(cuda_include_dir IN LISTS type_registry_cuda_include_dirs)
            if(EXISTS "${cuda_include_dir}/cuda_runtime.h")
                list(APPEND include_flags "-I${cuda_include_dir}")
                set(type_registry_cuda_header_found TRUE)
            endif()
        endforeach()
        list(REMOVE_DUPLICATES include_flags)
        if(NOT type_registry_cuda_header_found)
            message(FATAL_ERROR
                    "CUDA type macro extraction could not locate cuda_runtime.h")
        endif()
        message(STATUS "CUDA type macro extraction include flags: ${include_flags}")
    endif()

    # Add FlatBuffers if available
    if(EXISTS "${CMAKE_CURRENT_BINARY_DIR}/flatbuffers-src/include")
        list(APPEND include_flags "-I${CMAKE_CURRENT_BINARY_DIR}/flatbuffers-src/include")
    endif()

    # Run preprocessor
    # IMPORTANT: Do NOT pass -DSD_CUDA=0 here because #if defined(SD_CUDA) checks
    # if the macro exists, not its value. For CPU builds, SD_CUDA should not be defined at all.
    if(SD_CUDA)
        set(extractor_cuda_defines "-DSD_CUDA=1")
    else()
        set(extractor_cuda_defines "")
    endif()
    
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        # MSVC's /P writes preprocessed output to a side file, leaving
        # OUTPUT_VARIABLE empty. /EP emits to stdout without line directives,
        # which is the same contract as GCC/Clang's -E -P combination.
        set(type_registry_preprocessor_flags /nologo /EP /w)
    else()
        set(type_registry_preprocessor_flags -E -P -w -std=c++11)
    endif()

    execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} ${type_registry_preprocessor_flags}
            ${include_flags}
            ${extractor_cuda_defines} -DHAVE_ONEDNN=0 -DHAVE_ARMCOMPUTE=0
            "${extraction_file}"
            OUTPUT_VARIABLE preprocessed_output
            ERROR_VARIABLE compiler_errors
            RESULT_VARIABLE compiler_result
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    # Initialize output
    set(output_content "RESOLVED MACRO VALUES\n=====================\n\n")
    string(TIMESTAMP current_time "%Y-%m-%d %H:%M:%S")
    string(APPEND output_content "Generated: ${current_time}\n")
    string(APPEND output_content "Compiler: ${CMAKE_CXX_COMPILER}\n\n")

    set(extraction_succeeded FALSE)
    if(compiler_result EQUAL 0 AND preprocessed_output)
        message(STATUS "✅ Macro extraction succeeded")

        # Extract macros
        set(macro_names "SD_COMMON_TYPES" "SD_COMMON_TYPES_ALL" "SD_FLOAT_TYPES" "SD_INTEGER_TYPES" "SD_NUMERIC_TYPES"
                "SD_LONG_TYPES" "SD_COMMON_TYPES_PART_0" "SD_COMMON_TYPES_PART_1" "SD_COMMON_TYPES_PART_2" "SD_STRING_TYPES")

        set(found_macros 0)
        foreach(macro_name ${macro_names})
            set(begin_marker "===BEGIN_${macro_name}===")
            set(end_marker "===END_${macro_name}===")

            string(FIND "${preprocessed_output}" "${begin_marker}" begin_pos)
            string(FIND "${preprocessed_output}" "${end_marker}" end_pos)

            if(begin_pos GREATER -1 AND end_pos GREATER begin_pos)
                string(LENGTH "${begin_marker}" begin_len)
                math(EXPR content_start "${begin_pos} + ${begin_len}")
                math(EXPR content_length "${end_pos} - ${content_start}")

                if(content_length GREATER 0)
                    string(SUBSTRING "${preprocessed_output}" ${content_start} ${content_length} macro_value)
                    string(STRIP "${macro_value}" macro_value)
                    string(REGEX REPLACE "[\r\n]+" " " macro_value "${macro_value}")
                    string(REGEX REPLACE "  +" " " macro_value "${macro_value}")

                    if(NOT macro_value STREQUAL "" AND NOT macro_value STREQUAL macro_name)
                        string(APPEND output_content "${macro_name}:\n  ${macro_value}\n\n")
                        math(EXPR found_macros "${found_macros} + 1")
                    else()
                        string(APPEND output_content "${macro_name}: (undefined)\n\n")
                    endif()
                endif()
            else()
                string(APPEND output_content "${macro_name}: (not found)\n\n")
            endif()
        endforeach()

        message(STATUS "📊 Found ${found_macros} expanded macros")
        if(found_macros GREATER 0)
            set(extraction_succeeded TRUE)
        else()
            string(APPEND output_content
                    "ERROR: Preprocessor produced no expanded type macros\n")
            message(STATUS "❌ Macro extraction produced no expanded macros")
        endif()
    else()
        string(APPEND output_content "ERROR: Preprocessor failed\nResult: ${compiler_result}\n")
        if(compiler_errors)
            string(APPEND output_content "Errors:\n${compiler_errors}\n")
        endif()
        message(STATUS "❌ Macro extraction failed")
    endif()

    # Write results
    file(WRITE "${output_file}" "${output_content}")
    message(STATUS "✅ Results written to: ${output_file}")

    # Cleanup
    file(REMOVE "${extraction_file}" "${stub_header}")

    if(NOT extraction_succeeded)
        message(FATAL_ERROR
                "Type macro extraction failed; see ${output_file}")
    endif()

endfunction()