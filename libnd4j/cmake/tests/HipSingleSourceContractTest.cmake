cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED LIBND4J_SOURCE_DIR)
    message(FATAL_ERROR "LIBND4J_SOURCE_DIR is required")
endif()

include("${LIBND4J_SOURCE_DIR}/cmake/HipConfiguration.cmake")

# ---------------------------------------------------------------------------
# 1. Single-source HIP header shim + HAL + RDNA 2/3/3.5/4 MMA header presence
# ---------------------------------------------------------------------------
foreach(_required_header IN ITEMS
        "include/gpu/HipRuntimeCompat.h"
        "include/gpu/HipMmaPrimitives.cuh"
        "include/hip_shim/cuda_runtime.h"
        "include/hip_shim/cublas_v2.h"
        "include/hip_shim/cublasLt.h"
        "include/hip_shim/cuda_fp16.h"
        "include/hip_shim/cuda_bf16.h"
        "include/hip_shim/cuda_fp8.h"
        "include/hip_shim/cooperative_groups.h")
    if(NOT EXISTS "${LIBND4J_SOURCE_DIR}/${_required_header}")
        message(FATAL_ERROR "Missing required single-source HIP header: ${_required_header}")
    endif()
endforeach()

file(READ "${LIBND4J_SOURCE_DIR}/include/gpu/HipRuntimeCompat.h" _hip_compat)
foreach(_token IN ITEMS
        "hipStreamQuery(nullptr)"
        "__HIP_MEMORY_SCOPE_AGENT"
        "__builtin_amdgcn_sdot4"
        "__builtin_amdgcn_sudot4"
        "__builtin_amdgcn_s_sleep"
        "atomicAddAgent"
        "atomicMaxAgent"
        "atomicMinAgent"
        "atomicExchAgent"
        "syncLdsOnly"
        "s_waitcnt lgkmcnt(0)"
        "SD_SCALAR_CONST_PTR"
        "address_space(4)"
        "pinLoadBatch4")
    string(FIND "${_hip_compat}" "${_token}" _pos)
    if(_pos EQUAL -1)
        message(FATAL_ERROR "HipRuntimeCompat.h is missing required primitive: ${_token}")
    endif()
endforeach()

file(READ "${LIBND4J_SOURCE_DIR}/include/gpu/HipMmaPrimitives.cuh" _hip_mma)
foreach(_token IN ITEMS
        "__builtin_amdgcn_perm"
        "__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12"
        "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        "__builtin_amdgcn_fdot2"
        "movmatrixM8n8TransB16"
        "int8x16ToBf16x8Magic"
        "mxfp4x8ToBf16x4"
        "dsSwizzleB32")
    string(FIND "${_hip_mma}" "${_token}" _pos)
    if(_pos EQUAL -1)
        message(FATAL_ERROR "HipMmaPrimitives.cuh is missing required RDNA primitive: ${_token}")
    endif()
endforeach()

# ---------------------------------------------------------------------------
# 2. ROCm/ZLUDA graph instantiate null-stream fence + RDNA 2 env defaults
# ---------------------------------------------------------------------------
file(READ "${LIBND4J_SOURCE_DIR}/include/execution/ZludaRuntime.h" _zluda_rt)
foreach(_token IN ITEMS
        "clearGraphInstantiateFenceAfterSuccess"
        "cudaStreamQuery(nullptr)"
        "GPU_MAX_HW_QUEUES"
        "GPU_PINNED_MIN_XFER_SIZE"
        "HSA_ENABLE_SDMA"
        "configureRdna2RuntimeDefaults"
        "AmdGpuTopology"
        "parseAmdGpuArchTopology"
        "getAmdGpuTopology")
    string(FIND "${_zluda_rt}" "${_token}" _pos)
    if(_pos EQUAL -1)
        message(FATAL_ERROR "ZludaRuntime.h is missing ROCm/RDNA2 hardening token: ${_token}")
    endif()
endforeach()

foreach(_graph_tu IN ITEMS
        "include/execution/cuda/CudaGraphHandle.cu"
        "include/execution/cuda/CudaGraphScheduler.cu"
        "include/execution/cuda/LaunchContext.cu"
        "include/legacy/cuda/NativeOps_dsp.cu")
    file(READ "${LIBND4J_SOURCE_DIR}/${_graph_tu}" _tu_text)
    string(FIND "${_tu_text}" "clearGraphInstantiateFenceAfterSuccess" _pos)
    if(_pos EQUAL -1)
        message(FATAL_ERROR "${_graph_tu} must clear ROCm's dirty null-stream fence after graph instantiation")
    endif()
endforeach()

# ---------------------------------------------------------------------------
# 3. HipConfiguration.cmake architecture resolution, Release -O3 guard, and
#    Windows HIP SDK 7.2.3 layout fixture tests
# ---------------------------------------------------------------------------
unset(SD_HIP_ARCHITECTURES)
unset(CMAKE_HIP_ARCHITECTURES)
unset(AMDGPU_TARGETS)
unset(GPU_TARGETS)
sd_resolve_hip_architectures(_default_arches)
if(NOT _default_arches STREQUAL "${SD_HIP_DEFAULT_ARCHITECTURES}")
    message(FATAL_ERROR "Unexpected default HIP arches: '${_default_arches}'")
endif()
set(AMDGPU_TARGETS "gfx1201;gfx1100")
sd_resolve_hip_architectures(_amdgpu_arches)
if(NOT _amdgpu_arches STREQUAL "gfx1201;gfx1100")
    message(FATAL_ERROR "AMDGPU_TARGETS alias not honored: '${_amdgpu_arches}'")
endif()

file(READ "${LIBND4J_SOURCE_DIR}/cmake/HipConfiguration.cmake" _hip_cmake)
foreach(_guard IN ITEMS
        "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Release>>:-O3>"
        "CMAKE_POSITION_INDEPENDENT_CODE ON"
        "--rocm-device-lib-path=")
    string(FIND "${_hip_cmake}" "${_guard}" _pos)
    if(_pos EQUAL -1)
        message(FATAL_ERROR "HipConfiguration.cmake is missing required toolchain guard: ${_guard}")
    endif()
endforeach()

set(_fixture "${CMAKE_CURRENT_BINARY_DIR}/hip-windows-sdk-contract")
file(REMOVE_RECURSE "${_fixture}")
file(MAKE_DIRECTORY
    "${_fixture}/bin"
    "${_fixture}/include/hip"
    "${_fixture}/lib/llvm/amdgcn/bitcode"
    "${_fixture}/lib/llvm/lib/clang/19/lib/windows")
file(WRITE "${_fixture}/include/hip/hip_runtime.h" "// fixture")
file(WRITE "${_fixture}/bin/amdhip64_7.dll" "dll")
file(WRITE "${_fixture}/lib/llvm/lib/clang/19/lib/windows/clang_rt.builtins-x86_64.lib" "lib")

sd_resolve_hip_rocm_root("${_fixture}" "" _resolved_root)
if(NOT _resolved_root STREQUAL "${_fixture}")
    message(FATAL_ERROR "Failed to resolve explicit ROCm root: '${_resolved_root}'")
endif()

sd_resolve_hip_windows_sdk_layout("${_fixture}" _bc _rt _dlls)
if(NOT _bc STREQUAL "${_fixture}/lib/llvm/amdgcn/bitcode")
    message(FATAL_ERROR "Failed to resolve Windows HIP bitcode dir: '${_bc}'")
endif()
if(NOT _rt STREQUAL "${_fixture}/lib/llvm/lib/clang/19/lib/windows/clang_rt.builtins-x86_64.lib")
    message(FATAL_ERROR "Failed to resolve Windows clang_rt builtins: '${_rt}'")
endif()
list(LENGTH _dlls _dll_count)
if(NOT _dll_count EQUAL 1)
    message(FATAL_ERROR "Expected 1 amdhip64*.dll in fixture, got: ${_dlls}")
endif()

file(REMOVE_RECURSE "${_fixture}")

# ---------------------------------------------------------------------------
# 4. MainBuildFlow.cmake and buildnativeoperations.sh end-to-end SD_HIP wiring
# ---------------------------------------------------------------------------
file(READ "${LIBND4J_SOURCE_DIR}/cmake/MainBuildFlow.cmake" _main_flow)
foreach(_token IN ITEMS
        "sd_mark_hip_sources"
        "sd_hip_runtime"
        "if(SD_CUDA AND NOT SD_HIP)")
    string(FIND "${_main_flow}" "${_token}" _pos)
    if(_pos EQUAL -1)
        message(FATAL_ERROR "MainBuildFlow.cmake is missing SD_HIP wiring token: ${_token}")
    endif()
endforeach()

file(READ "${LIBND4J_SOURCE_DIR}/buildnativeoperations.sh" _build_sh)
foreach(_token IN ITEMS "--hip)" "--hip-arches)" "HIP_CMAKE=")
    string(FIND "${_build_sh}" "${_token}" _pos)
    if(_pos EQUAL -1)
        message(FATAL_ERROR "buildnativeoperations.sh is missing SD_HIP CLI token: ${_token}")
    endif()
endforeach()

message(STATUS "Single-source HIP & ROCm hardening contract passed")
