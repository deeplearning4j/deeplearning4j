cmake_minimum_required(VERSION 3.18)

# SdxRuntimePackage.cmake packages the shared runtimes StageSharedRuntime.cmake
# staged for the SDX runtime library. The staging manifest records each runtime
# under the name the loader asks for, which the path the link used does not have
# to match (libLLVM.so for libLLVM.so.23.0git, libtbb.so for libtbb.so.12). This
# contract runs the packaging script against a staging directory and checks the
# binding carries the manifest's names.

foreach(_required IN ITEMS LIBND4J_SOURCE_DIR TEST_BINARY_DIR)
    if(NOT DEFINED ${_required} OR "${${_required}}" STREQUAL "")
        message(FATAL_ERROR "${_required} is required")
    endif()
endforeach()

set(_package_script "${LIBND4J_SOURCE_DIR}/cmake/SdxRuntimePackage.cmake")
set(_runtime_header "${LIBND4J_SOURCE_DIR}/include/dsp/runtime/dsp_runtime_c.h")
set(_root "${TEST_BINARY_DIR}/sdx-staged-runtime-package-contract")
file(REMOVE_RECURSE "${_root}")

# Runs the packaging script for one SDK directory. _staged_dir is passed as
# SDX_STAGED_RUNTIME_DIR and _dependency_files as SDX_RUNTIME_DEPENDENCY_FILES.
function(_package_binding _result_var _output_var _sdk_dir _staged_dir _dependency_files)
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            "-DSDX_SDK_DIR=${_sdk_dir}"
            -DSDX_PLATFORM_ID=linux-x86_64
            -DSDX_OS=linux
            -DSDX_ARCH=x86_64
            -DSDX_VARIANT=cpu
            -DSDX_DEFAULT_GPU_TARGET=AUTO
            -DSDX_RUNTIME_ABI=1
            "-DSDX_LIBRARY_FILE=${_sdk_dir}/lib/libsdx_cpu.so"
            "-DSDX_LINKER_FILE=${_sdk_dir}/lib/libsdx_cpu.so"
            "-DSDX_HEADER_FILE=${_runtime_header}"
            "-DSDX_STAGED_RUNTIME_DIR=${_staged_dir}"
            "-DSDX_RUNTIME_DEPENDENCY_FILES=${_dependency_files}"
            -P "${_package_script}"
        RESULT_VARIABLE _package_result
        OUTPUT_VARIABLE _package_stdout
        ERROR_VARIABLE _package_stderr)
    set(${_result_var} "${_package_result}" PARENT_SCOPE)
    set(${_output_var} "${_package_stdout}${_package_stderr}" PARENT_SCOPE)
endfunction()

function(_new_sdk _sdk_dir)
    file(MAKE_DIRECTORY "${_sdk_dir}/lib")
    file(WRITE "${_sdk_dir}/lib/libsdx_cpu.so" "runtime library")
endfunction()

# A file the link named libc++_shared.so and no staging pass handled.
set(_link_dir "${_root}/link")
file(MAKE_DIRECTORY "${_link_dir}")
file(WRITE "${_link_dir}/libc++_shared.so" "link-named dependency")

# 1. A staging directory with two runtimes and one resource.
set(_sdk "${_root}/staged")
_new_sdk("${_sdk}")
file(WRITE "${_sdk}/lib/libLLVM.so.23.0git" "llvm")
file(WRITE "${_sdk}/lib/libtbb.so.12" "tbb")
file(WRITE "${_sdk}/lib/kernels.dat" "resource")
file(WRITE "${_sdk}/lib/javacpp-build-toolchain.properties"
    "platform.compiler=/usr/bin/c++\n")
file(WRITE "${_sdk}/lib/shared-runtime-manifest.txt"
    "# nd4j-shared-runtime-manifest-v1\n"
    "# runtime-count=2\n"
    "# resource-count=1\n"
    "# resource=kernels.dat\n"
    "libLLVM.so.23.0git\n"
    "libtbb.so.12\n")

_package_binding(_result _output "${_sdk}" "${_sdk}/lib"
    "${_link_dir}/libc++_shared.so")
if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Packaging a staged runtime directory failed: ${_output}")
endif()

set(_binding_root "${_sdk}/bindings/linux-x86_64/cpu")
foreach(_expected IN ITEMS
        libsdx_cpu.so libLLVM.so.23.0git libtbb.so.12 kernels.dat libc++_shared.so)
    if(NOT EXISTS "${_binding_root}/lib/${_expected}")
        message(FATAL_ERROR
            "The binding does not carry ${_expected}: ${_output}")
    endif()
endforeach()
# Staging metadata is not a runtime; the toolchain file names a build-host path.
foreach(_unexpected IN ITEMS
        shared-runtime-manifest.txt javacpp-build-toolchain.properties)
    if(EXISTS "${_binding_root}/lib/${_unexpected}")
        message(FATAL_ERROR "The binding carries staging metadata: ${_unexpected}")
    endif()
endforeach()

file(READ "${_binding_root}/binding.json" _binding_json)
set(_expected_dependencies
    [=["runtimeDependencies": ["libc++_shared.so","libLLVM.so.23.0git","libtbb.so.12"],]=])
string(FIND "${_binding_json}" "${_expected_dependencies}" _dependencies_position)
if(_dependencies_position EQUAL -1)
    message(FATAL_ERROR
        "binding.json does not list the staged runtimes by loader name: ${_binding_json}")
endif()
if(NOT EXISTS "${_sdk}/dist/sdx-runtime-linux-x86_64-cpu.zip")
    message(FATAL_ERROR "The binding archive was not produced")
endif()

# 2. Without a staging directory only the named files are packaged.
set(_sdk "${_root}/unstaged")
_new_sdk("${_sdk}")
_package_binding(_result _output "${_sdk}" "" "${_link_dir}/libc++_shared.so")
if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Packaging without a staging directory failed: ${_output}")
endif()
file(GLOB _unstaged_libraries RELATIVE "${_sdk}/bindings/linux-x86_64/cpu/lib"
    "${_sdk}/bindings/linux-x86_64/cpu/lib/*")
list(SORT _unstaged_libraries)
if(NOT _unstaged_libraries STREQUAL "libc++_shared.so;libsdx_cpu.so")
    message(FATAL_ERROR
        "Unexpected files without a staging directory: ${_unstaged_libraries}")
endif()

# 3. A staging directory without a manifest is an incomplete build.
set(_sdk "${_root}/no-manifest")
_new_sdk("${_sdk}")
_package_binding(_result _output "${_sdk}" "${_sdk}/lib" "")
if(_result EQUAL 0)
    message(FATAL_ERROR "A staging directory without a manifest was accepted")
endif()
if(NOT _output MATCHES "staged runtime manifest does not exist")
    message(FATAL_ERROR "Unexpected failure without a manifest: ${_output}")
endif()

# 4. So is a manifest that names a runtime or a resource the directory lacks.
foreach(_missing_case IN ITEMS
        "runtime|libtbb.so.12\n|runtime dependency does not exist"
        "resource|# resource=kernels.dat\n|staged runtime resource does not exist")
    string(REPLACE "|" ";" _missing_case_parts "${_missing_case}")
    list(GET _missing_case_parts 0 _missing_kind)
    list(GET _missing_case_parts 1 _missing_entry)
    list(GET _missing_case_parts 2 _missing_message)
    set(_sdk "${_root}/missing-${_missing_kind}")
    _new_sdk("${_sdk}")
    file(WRITE "${_sdk}/lib/shared-runtime-manifest.txt"
        "# nd4j-shared-runtime-manifest-v1\n${_missing_entry}")
    _package_binding(_result _output "${_sdk}" "${_sdk}/lib" "")
    if(_result EQUAL 0)
        message(FATAL_ERROR
            "A manifest naming a missing ${_missing_kind} was accepted")
    endif()
    if(NOT _output MATCHES "${_missing_message}")
        message(FATAL_ERROR
            "Unexpected failure for a missing ${_missing_kind}: ${_output}")
    endif()
endforeach()

message(STATUS "SDX staged runtime package contract passed")
