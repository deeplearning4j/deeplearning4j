cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED SDX_SOURCE_DIR)
    message(FATAL_ERROR "SDX_SOURCE_DIR is required")
endif()

# The base classifier sees no optional backends. These values must remain AUTO
# in the cache so a later classifier can resolve them again from its HAVE_* set.
set(HAVE_TRITON OFF)
set(HAVE_ONEDNN OFF)
set(HAVE_MLIR OFF)
set(HAVE_OPENVINO OFF)
include("${SDX_SOURCE_DIR}/cmake/BuildSDX.cmake")

foreach(_feature TRITON ONEDNN MLIR OPENVINO)
    if(NOT SDX_INCLUDE_${_feature} STREQUAL "AUTO")
        message(FATAL_ERROR
            "SDX_INCLUDE_${_feature} should default to AUTO, got '${SDX_INCLUDE_${_feature}}'")
    endif()
    if(SDX_ENABLE_${_feature})
        message(FATAL_ERROR "${_feature} should be disabled when detection is OFF")
    endif()
endforeach()

# Simulate reconfiguring the same cached tree for the OneDNN classifier.
set(HAVE_ONEDNN ON)
sdx_resolve_feature_option(
    SDX_INCLUDE_ONEDNN HAVE_ONEDNN "test OneDNN option" SDX_ENABLE_ONEDNN)
if(NOT SDX_ENABLE_ONEDNN)
    message(FATAL_ERROR "AUTO did not follow HAVE_ONEDNN=ON on reconfigure")
endif()

# The CUDA compile classifier follows the same base configure and must acquire
# the complete Triton link contract instead of retaining the base OFF value.
set(HAVE_TRITON ON)
sdx_resolve_feature_option(
    SDX_INCLUDE_TRITON HAVE_TRITON "test Triton option" SDX_ENABLE_TRITON)
if(NOT SDX_ENABLE_TRITON)
    message(FATAL_ERROR "AUTO did not follow HAVE_TRITON=ON on reconfigure")
endif()

# Explicit user choices still win over dependency detection.
set(SDX_TEST_FEATURE "OFF" CACHE STRING "test override" FORCE)
set(HAVE_TEST_FEATURE ON)
sdx_resolve_feature_option(
    SDX_TEST_FEATURE HAVE_TEST_FEATURE "test feature" SDX_TEST_FEATURE_ENABLED)
if(SDX_TEST_FEATURE_ENABLED)
    message(FATAL_ERROR "explicit OFF was not honored")
endif()

set(SDX_TEST_FEATURE "ON" CACHE STRING "test override" FORCE)
set(HAVE_TEST_FEATURE OFF)
sdx_resolve_feature_option(
    SDX_TEST_FEATURE HAVE_TEST_FEATURE "test feature" SDX_TEST_FEATURE_ENABLED)
if(NOT SDX_TEST_FEATURE_ENABLED)
    message(FATAL_ERROR "explicit ON was not honored")
endif()

# The SDK and every platform binding must receive the exact shared runtime
# closure for either a standalone or monolithic Triton-enabled target.
file(READ "${SDX_SOURCE_DIR}/cmake/MainBuildFlow.cmake" _sdx_main_build_flow)
set(_sdx_packaging_contract_fragments
    [=[get_target_property(_sdx_runtime_dependency_targets]=]
    [=[SDX_RUNTIME_DEPENDENCY_TARGETS]=]
    [=[if(_sdx_sdk_uses_monolithic AND HAVE_TRITON AND]=]
    [=[triton_mlir_shared triton_llvm_shared]=]
    [=[set_property(TARGET ${_sdx_sdk_target} PROPERTY]=]
    [=[list(JOIN _sdx_sdk_shared_runtime_files "|"]=]
    [=[RUNTIME_LIBRARIES_PIPE=${_sdx_sdk_shared_runtime_files_pipe}]=]
    [=[${_sdx_shared_runtime_stage_cmds}]=]
    # Each binding takes the staged closure from the SDK staging directory, by
    # the loader names in its manifest (SdxStagedRuntimePackageContractTest).
    [=[set(_sdx_staged_runtime_dir "${_sdx_sdk_lib_dir}")]=]
    [=[SDX_STAGED_RUNTIME_DIR=${_sdx_staged_runtime_dir}]=]
    [=[SDX_RUNTIME_DEPENDENCY_FILES=${_sdx_runtime_dependency_files_encoded}]=]
    # The SDK library links the OpenVINO oneTBB runtime nd4jcpu links, so the
    # SDK staging pass carries it.
    [=[get_property(_sdx_sdk_openvino_runtimes GLOBAL PROPERTY]=]
    [=[list(APPEND _sdx_sdk_shared_runtime_files
            ${_sdx_sdk_openvino_runtimes})]=])
foreach(_sdx_packaging_contract_fragment IN LISTS
        _sdx_packaging_contract_fragments)
    string(FIND "${_sdx_main_build_flow}"
        "${_sdx_packaging_contract_fragment}" _sdx_fragment_position)
    if(_sdx_fragment_position EQUAL -1)
        message(FATAL_ERROR
            "SDX shared runtime packaging contract is missing: ${_sdx_packaging_contract_fragment}")
    endif()
endforeach()

# The CUDA standalone target consumes nd4jcuda's object library directly.
# A cuDNN classifier therefore has to repeat the normal CUDA target's cuDNN
# link closure rather than relying on a non-transitive sibling target.
file(READ "${SDX_SOURCE_DIR}/cmake/BuildSDX.cmake" _sdx_build_contract)
set(_sdx_cudnn_link_contract_fragments
    [=[if(HAVE_CUDNN AND TARGET CUDNN::cudnn)]=]
    [=[target_link_libraries(${main_target_name} PUBLIC CUDNN::cudnn)]=]
    [=[elseif(HAVE_CUDNN AND CUDNN_LIBRARIES)]=]
    [=[target_link_libraries(${main_target_name} PUBLIC ${CUDNN_LIBRARIES})]=])
foreach(_sdx_cudnn_link_contract_fragment IN LISTS
        _sdx_cudnn_link_contract_fragments)
    string(FIND "${_sdx_build_contract}"
        "${_sdx_cudnn_link_contract_fragment}" _sdx_cudnn_fragment_position)
    if(_sdx_cudnn_fragment_position EQUAL -1)
        message(FATAL_ERROR
            "SDX cuDNN link contract is missing: ${_sdx_cudnn_link_contract_fragment}")
    endif()
endforeach()

# CMake list separators must be removed before runtime paths are placed in a
# custom-command argv entry. Otherwise a two-library LLVM/MLIR closure splits
# the $<JOIN:...> expression itself and StageSharedRuntime receives a literal.
set(_sdx_runtime_argv_contract_fragments
    [=[list(JOIN _sdx_shared_runtimes "|"]=]
    [=[RUNTIME_LIBRARIES_PIPE=${_sdx_shared_runtimes_pipe}]=]
    [=[RUNTIME_SEARCH_ROOTS_PIPE=${_sdx_runtime_roots_pipe}]=]
    [=[PRIMARY_RUNTIME=$<TARGET_FILE:${main_target_name}>]=])
foreach(_sdx_runtime_argv_contract_fragment IN LISTS
        _sdx_runtime_argv_contract_fragments)
    string(FIND "${_sdx_build_contract}"
        "${_sdx_runtime_argv_contract_fragment}" _sdx_runtime_argv_position)
    if(_sdx_runtime_argv_position EQUAL -1)
        message(FATAL_ERROR
            "SDX runtime argv encoding contract is missing: ${_sdx_runtime_argv_contract_fragment}")
    endif()
endforeach()

# nd4jcpu and the CPU SDX target stage into one classifier directory, and each
# staging pass removes the files the previous manifest recorded. The later SDX
# pass must restage the OpenVINO oneTBB runtime nd4jcpu staged, or the
# classifier ships libnd4jcpu.so without libtbb.so.12.
foreach(_sdx_openvino_runtime_contract IN ITEMS
        "_sdx_main_build_flow|set_property(GLOBAL PROPERTY SD_CPU_OPENVINO_SHARED_RUNTIMES"
        "_sdx_build_contract|get_property(_sdx_openvino_runtimes GLOBAL PROPERTY SD_CPU_OPENVINO_SHARED_RUNTIMES)"
        "_sdx_build_contract|list(APPEND _sdx_shared_runtimes \${_sdx_openvino_runtimes})")
    string(REPLACE "|" ";" _sdx_openvino_runtime_contract_parts
        "${_sdx_openvino_runtime_contract}")
    list(GET _sdx_openvino_runtime_contract_parts 0 _sdx_openvino_contract_source)
    list(GET _sdx_openvino_runtime_contract_parts 1 _sdx_openvino_contract_fragment)
    string(FIND "${${_sdx_openvino_contract_source}}"
        "${_sdx_openvino_contract_fragment}" _sdx_openvino_contract_position)
    if(_sdx_openvino_contract_position EQUAL -1)
        message(FATAL_ERROR
            "SDX staging does not restage the OpenVINO oneTBB runtime: ${_sdx_openvino_contract_fragment}")
    endif()
endforeach()

set(_sdx_unencoded_runtime_argv [=[RUNTIME_LIBRARIES_PIPE=$<JOIN:]=])
foreach(_sdx_contract_source IN ITEMS _sdx_build_contract _sdx_main_build_flow)
    string(FIND "${${_sdx_contract_source}}"
        "${_sdx_unencoded_runtime_argv}" _sdx_unencoded_runtime_argv_position)
    if(NOT _sdx_unencoded_runtime_argv_position EQUAL -1)
        message(FATAL_ERROR
            "SDX runtime staging still embeds a raw list in a generator expression")
    endif()
endforeach()

# The zluda-amd runtime policy edits ELF files with patchelf, so the POST_BUILD argv must
# carry the executable setup_zluda() resolved, as configure_cuda_linking() does for
# nd4jcuda. The behavioural proof is SdxZludaPatchelfContractTest.cmake; these fragments
# keep the argv visible next to the other argv contracts above.
foreach(_sdx_patchelf_contract_fragment IN ITEMS
        [=["-DPATCHELF_EXECUTABLE=${_sdx_patchelf_executable}"]=]
        [=[set(_sdx_patchelf_executable "${ZLUDA_PATCHELF}")]=])
    string(FIND "${_sdx_build_contract}"
        "${_sdx_patchelf_contract_fragment}" _sdx_patchelf_fragment_position)
    if(_sdx_patchelf_fragment_position EQUAL -1)
        message(FATAL_ERROR
            "SDX zluda-amd staging does not pass the resolved patchelf: ${_sdx_patchelf_contract_fragment}")
    endif()
endforeach()

message(STATUS "SDX feature auto-selection contract passed")
