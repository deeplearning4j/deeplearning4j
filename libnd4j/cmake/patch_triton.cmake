# patch_triton.cmake — Cross-platform Triton source patching
#
# Usage: cmake -P patch_triton.cmake -DSOURCE_DIR=<triton_source> [-DREMOVE_AMD=ON]
#
# This replaces the bash-only patch_triton_no_amd.sh with a portable CMake script.
# It handles:
#   1. AMD dialect removal (when REMOVE_AMD is set)
#   2. NegFOp/TanhOp op pattern additions (always)

cmake_minimum_required(VERSION 3.18)

# Accept arguments via -D defines (passed before -P) or via -- positional args
if(NOT DEFINED SOURCE_DIR)
    message(FATAL_ERROR "SOURCE_DIR must be defined (-DSOURCE_DIR=<path>)")
endif()

# Helper: read file, apply replacements, write back
macro(patch_file_replace FILE_PATH OLD_TEXT NEW_TEXT)
    if(EXISTS "${FILE_PATH}")
        file(READ "${FILE_PATH}" _content)
        string(REPLACE "${OLD_TEXT}" "${NEW_TEXT}" _content "${_content}")
        file(WRITE "${FILE_PATH}" "${_content}")
    endif()
endmacro()

# Helper: remove lines matching a pattern from a file
macro(patch_file_remove_lines FILE_PATH PATTERN)
    if(EXISTS "${FILE_PATH}")
        file(READ "${FILE_PATH}" _content)
        # Convert to list of lines, filter, convert back
        string(REGEX REPLACE "\n" ";" _lines "${_content}")
        set(_filtered "")
        foreach(_line IN LISTS _lines)
            string(FIND "${_line}" "${PATTERN}" _pos)
            if(_pos EQUAL -1)
                string(APPEND _filtered "${_line}\n")
            endif()
        endforeach()
        file(WRITE "${FILE_PATH}" "${_filtered}")
    endif()
endmacro()

# Cross builds link against target LLVM/MLIR packages, but every TableGen
# executable runs on the build host. MLIRConfig points MLIR_TABLEGEN_EXE back
# at the target install unless we override it after package discovery.
if(LLVM_HOST_TABLEGEN OR MLIR_HOST_TABLEGEN)
    if(NOT EXISTS "${LLVM_HOST_TABLEGEN}" OR NOT EXISTS "${MLIR_HOST_TABLEGEN}")
        message(FATAL_ERROR
            "Cross-building Triton requires executable LLVM/MLIR host tablegen tools: "
            "llvm='${LLVM_HOST_TABLEGEN}' mlir='${MLIR_HOST_TABLEGEN}'")
    endif()
    set(_TRITON_ROOT_CMAKE "${SOURCE_DIR}/CMakeLists.txt")
    file(READ "${_TRITON_ROOT_CMAKE}" _triton_root_content)
    string(FIND "${_triton_root_content}"
        "PATCHED_BY_LIBND4J_GPU_HOST_TABLEGEN" _host_tablegen_marker)
    if(_host_tablegen_marker EQUAL -1)
        set(_mlir_find_anchor "find_package(MLIR REQUIRED CONFIG PATHS \${MLIR_DIR})")
        string(CONCAT _mlir_find_replacement
            "${_mlir_find_anchor}\n"
            "# PATCHED_BY_LIBND4J_GPU_HOST_TABLEGEN: generators are build-host tools.\n"
            "set(LLVM_TABLEGEN_EXE \"${LLVM_HOST_TABLEGEN}\" CACHE FILEPATH \"Host llvm-tblgen\" FORCE)\n"
            "set(MLIR_TABLEGEN_EXE \"${MLIR_HOST_TABLEGEN}\" CACHE FILEPATH \"Host mlir-tblgen\" FORCE)")
        string(FIND "${_triton_root_content}" "${_mlir_find_anchor}" _mlir_find_pos)
        if(_mlir_find_pos EQUAL -1)
            message(FATAL_ERROR
                "patch_triton: could not find MLIR package anchor for host TableGen override")
        endif()
        string(REPLACE "${_mlir_find_anchor}" "${_mlir_find_replacement}"
            _triton_root_content "${_triton_root_content}")
        file(WRITE "${_TRITON_ROOT_CMAKE}" "${_triton_root_content}")
        message(STATUS
            "Patched ${_TRITON_ROOT_CMAKE}: host LLVM/MLIR TableGen executables")
    endif()
endif()

# === Part 1: AMD dialect removal (when REMOVE_AMD is set) ===
if(REMOVE_AMD)
    set(_REG_H "${SOURCE_DIR}/bin/RegisterTritonDialects.h")
    set(_BIN_CMAKE "${SOURCE_DIR}/bin/CMakeLists.txt")

    if(EXISTS "${_REG_H}")
        file(READ "${_REG_H}" _reg_content)
        # Remove lines containing AMD-specific patterns
        set(_amd_patterns
            "amd/include/"
            "TritonAMDGPUToLLVM"
            "TritonAMDGPUTransforms"
            "TritonAMDGPUDialect"
            "ProtonAMDGPUToLLVM"
            "ROCDLDialect"
            "ROCDL::"
            "registerConvertTritonAMDGPUToLLVM"
            "registerConvertBuiltinFuncToLLVM"
            "registerDecomposeUnsupportedAMDConversions"
            "registerOptimizeAMDLDSUsage"
            "registerTritonAMDGPU"
            "registerAllocateAMDGPU"
            "registerAMDTest"
            "registerTestAMDGPU"
            "registerTestTritonAMDGPU"
            "registerTritonAMDFold"
            "registerConvertProtonAMDGPU"
            "AddSchedBarriers"
            "amdgpu::"
        )
        foreach(_pat IN LISTS _amd_patterns)
            # Remove each line containing the pattern
            string(REGEX REPLACE "[^\n]*${_pat}[^\n]*\n?" "" _reg_content "${_reg_content}")
        endforeach()
        file(WRITE "${_REG_H}" "${_reg_content}")
        message(STATUS "Patched ${_REG_H}: removed AMD dialect references")
    endif()

    if(EXISTS "${_BIN_CMAKE}")
        file(READ "${_BIN_CMAKE}" _bin_content)
        # Remove AMD-related library references from bin CMakeLists
        set(_bin_amd_patterns
            "MLIRGPUToROCDLTransforms"
            "TritonAMDGPUTestAnalysis"
            "ProtonAMDGPUToLLVM"
        )
        foreach(_pat IN LISTS _bin_amd_patterns)
            string(REGEX REPLACE "[^\n]*${_pat}[^\n]*\n?" "" _bin_content "${_bin_content}")
        endforeach()
        file(WRITE "${_BIN_CMAKE}" "${_bin_content}")
        message(STATUS "Patched ${_BIN_CMAKE}: removed AMD library references")
    endif()
endif()

# === Part 1b: Remove test libraries from bin/ link targets (always applied) ===
# Even with TRITON_BUILD_TESTING=OFF, Triton's bin/CMakeLists.txt unconditionally
# links TritonTestAnalysis, TritonTestDialect, and TritonTestProton into triton-opt
# and other tools. Since test libs aren't built, this causes LNK1181 on Windows.
set(_BIN_CMAKE_ALWAYS "${SOURCE_DIR}/bin/CMakeLists.txt")
if(EXISTS "${_BIN_CMAKE_ALWAYS}")
    file(READ "${_BIN_CMAKE_ALWAYS}" _bin_content_test)
    set(_test_lib_patterns
        "TritonTestAnalysis"
        "TritonTestDialect"
        "TritonTestProton"
    )
    foreach(_pat IN LISTS _test_lib_patterns)
        string(REGEX REPLACE "[^\n]*${_pat}[^\n]*\n?" "" _bin_content_test "${_bin_content_test}")
    endforeach()
    file(WRITE "${_BIN_CMAKE_ALWAYS}" "${_bin_content_test}")
    message(STATUS "Patched ${_BIN_CMAKE_ALWAYS}: removed test library references (TritonTestAnalysis, TritonTestDialect, TritonTestProton)")
endif()

# Also remove test registrations from RegisterTritonDialects.h
set(_REG_H_ALWAYS "${SOURCE_DIR}/bin/RegisterTritonDialects.h")
if(EXISTS "${_REG_H_ALWAYS}")
    file(READ "${_REG_H_ALWAYS}" _reg_test_content)
    set(_test_reg_patterns
        "registerTestAlias"
        "registerTestAxisInfo"
        "registerTestAllocation"
        "registerTestMembar"
        "registerTestDialect"
        "registerTestProton"
        "registerTestAlignment"
        "registerTestLoopPeeling"
        "registerTestScopeId"
        "TritonTest"
    )
    foreach(_pat IN LISTS _test_reg_patterns)
        string(REGEX REPLACE "[^\n]*${_pat}[^\n]*\n?" "" _reg_test_content "${_reg_test_content}")
    endforeach()
    file(WRITE "${_REG_H_ALWAYS}" "${_reg_test_content}")
    message(STATUS "Patched ${_REG_H_ALWAYS}: removed test registration references")
endif()

# === Part 2: NegFOp and TanhOp patches (always applied) ===

# Patch TritonToTritonGPUPass.cpp — add NegFOp and TanhOp as legal op patterns
set(_TTGPU_PASS "${SOURCE_DIR}/lib/Conversion/TritonToTritonGPU/TritonToTritonGPUPass.cpp")
if(EXISTS "${_TTGPU_PASS}")
    file(READ "${_TTGPU_PASS}" _ttgpu_content)

    # Add NegFOp after ShRSIOp (upstream comments it out or omits it)
    string(REPLACE
        "GenericOpPattern<arith::ShRSIOp>, // NegFOp"
        "GenericOpPattern<arith::ShRSIOp>, GenericOpPattern<arith::NegFOp>,"
        _ttgpu_content "${_ttgpu_content}")

    # Add TanhOp after FmaOp (upstream omits it)
    string(REPLACE
        "GenericOpPattern<math::FmaOp>>"
        "GenericOpPattern<math::FmaOp>, GenericOpPattern<math::TanhOp>>"
        _ttgpu_content "${_ttgpu_content}")

    file(WRITE "${_TTGPU_PASS}" "${_ttgpu_content}")
    message(STATUS "Patched ${_TTGPU_PASS}: added NegFOp and TanhOp patterns")
endif()

# Patch ElementwiseOpToLLVM.cpp — add NegFOp and TanhOp LLVM lowering patterns
set(_ELEM_LLVM "${SOURCE_DIR}/lib/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVM.cpp")
if(EXISTS "${_ELEM_LLVM}")
    file(READ "${_ELEM_LLVM}" _elem_content)

    # Add NegFOp lowering after UIToFPOp
    string(REPLACE
        "POPULATE_UNARY_OP(arith::UIToFPOp, LLVM::UIToFPOp)"
        "POPULATE_UNARY_OP(arith::UIToFPOp, LLVM::UIToFPOp)\n  POPULATE_UNARY_OP(arith::NegFOp, LLVM::FNegOp)"
        _elem_content "${_elem_content}")

    # Add TanhOp lowering after ExpOp
    string(REPLACE
        "POPULATE_UNARY_OP(math::ExpOp, math::ExpOp)"
        "POPULATE_UNARY_OP(math::ExpOp, math::ExpOp)\n  POPULATE_UNARY_OP(math::TanhOp, math::TanhOp)"
        _elem_content "${_elem_content}")

    file(WRITE "${_ELEM_LLVM}" "${_elem_content}")
    message(STATUS "Patched ${_ELEM_LLVM}: added NegFOp and TanhOp LLVM lowering")
endif()

# === Part 3: Fix Proton AMD build when AMD backend not selected (Triton 3.6.0) ===
# The Proton profiling dialect always builds ProtonAMDGPUToLLVM even when only NVIDIA
# codegen backend is selected, causing build failure on missing AMD .h.inc files.
# We need to disable it in both lib/ and include/ CMakeLists.
if(REMOVE_AMD)
    # Disable ProtonAMDGPUToLLVM library build
    set(_PROTON_GPU_CMAKE "${SOURCE_DIR}/third_party/proton/Dialect/lib/ProtonGPUToLLVM/CMakeLists.txt")
    if(EXISTS "${_PROTON_GPU_CMAKE}")
        file(READ "${_PROTON_GPU_CMAKE}" _proton_gpu_content)
        string(REPLACE
            "add_subdirectory(ProtonAMDGPUToLLVM)"
            "# add_subdirectory(ProtonAMDGPUToLLVM)  # Removed: AMD backend not selected"
            _proton_gpu_content "${_proton_gpu_content}")
        file(WRITE "${_PROTON_GPU_CMAKE}" "${_proton_gpu_content}")
        message(STATUS "Patched ${_PROTON_GPU_CMAKE}: disabled ProtonAMDGPUToLLVM lib")
    endif()

    # Disable ProtonAMDGPUToLLVM include/tablegen
    set(_PROTON_INC_CMAKE "${SOURCE_DIR}/third_party/proton/Dialect/include/Conversion/ProtonGPUToLLVM/CMakeLists.txt")
    if(EXISTS "${_PROTON_INC_CMAKE}")
        file(READ "${_PROTON_INC_CMAKE}" _proton_inc_content)
        string(REPLACE
            "add_subdirectory(ProtonAMDGPUToLLVM)"
            "# add_subdirectory(ProtonAMDGPUToLLVM)  # Removed: AMD backend not selected"
            _proton_inc_content "${_proton_inc_content}")
        file(WRITE "${_PROTON_INC_CMAKE}" "${_proton_inc_content}")
        message(STATUS "Patched ${_PROTON_INC_CMAKE}: disabled ProtonAMDGPUToLLVM include")
    endif()
endif()

# === Part 4: Fix missing build dependencies (Triton 3.6.0 upstream bug) ===

# TritonIR/Traits.cpp includes TritonGPU/IR/Attributes.h -> CTAEncodingAttr.h
# which needs CTAEncodingAttr.h.inc from TritonGPUCTAAttrIncGen.
# But TritonIR's CMakeLists.txt doesn't declare this dependency, causing
# parallel builds to fail when TritonIR compiles before the tablegen runs.
# Which TritonGPU tablegen targets exist depends on the source: upstream 3.6.0 has
# TritonGPUCTAAttrIncGen, the Intel XPU fork (v3.6.0) does not. A DEPENDS entry naming
# a missing target fails CMake generate, so the dependencies are appended as
# add_dependencies() calls guarded by if(TARGET), like Parts 5 and 6.
set(_TRITON_IR_CMAKE "${SOURCE_DIR}/lib/Dialect/Triton/IR/CMakeLists.txt")
if(EXISTS "${_TRITON_IR_CMAKE}")
    file(READ "${_TRITON_IR_CMAKE}" _triton_ir_content)
    # Earlier revisions of this script inserted the four targets into TritonIR's DEPENDS list unguarded.
    # Take that insertion back out of a source tree it was applied to.
    set(_triton_ir_legacy_depends
        "  DEPENDS\n  TritonTableGen\n  TritonCanonicalizeIncGen\n  TritonGPUCTAAttrIncGen\n  TritonGPUAttrDefsIncGen\n  TritonGPUTypeInterfacesIncGen\n  TritonGPUOpInterfacesIncGen")
    string(FIND "${_triton_ir_content}" "${_triton_ir_legacy_depends}" _legacy_insertion)
    if(NOT _legacy_insertion EQUAL -1)
        string(REPLACE "${_triton_ir_legacy_depends}"
            "  DEPENDS\n  TritonTableGen\n  TritonCanonicalizeIncGen"
            _triton_ir_content "${_triton_ir_content}")
        file(WRITE "${_TRITON_IR_CMAKE}" "${_triton_ir_content}")
        message(STATUS "Patched ${_TRITON_IR_CMAKE}: removed the unguarded TritonGPU DEPENDS insertion")
    endif()
    string(FIND "${_triton_ir_content}" "nd4j_tritonir_tablegen_deps" _already_patched)
    if(_already_patched EQUAL -1)
        set(_triton_ir_dep_block
            "\n# [nd4j patch] nd4j_tritonir_tablegen_deps: TritonGPU tablegen outputs TritonIR includes\n")
        foreach(_tgt IN ITEMS TritonGPUCTAAttrIncGen TritonGPUAttrDefsIncGen
                              TritonGPUTypeInterfacesIncGen TritonGPUOpInterfacesIncGen)
            string(APPEND _triton_ir_dep_block "if(TARGET ${_tgt})\n  add_dependencies(TritonIR ${_tgt})\nendif()\n")
        endforeach()
        file(APPEND "${_TRITON_IR_CMAKE}" "${_triton_ir_dep_block}")
        message(STATUS "Patched ${_TRITON_IR_CMAKE}: added guarded TritonGPU tablegen dependencies to TritonIR")
    else()
        message(STATUS "${_TRITON_IR_CMAKE}: TritonGPU dependency fix already applied")
    endif()
endif()

# === Part 5: Fix TritonGPUIR missing dependency on TritonNvidiaGPU tablegen ===

# TritonGPUIR/Dialect.cpp includes TritonNvidiaGPU/IR/Dialect.h which needs
# Dialect.h.inc generated by TritonNvidiaGPU tablegen targets. But TritonGPUIR
# doesn't declare this dependency, causing parallel builds to fail.
# Use file(APPEND) with add_dependencies() instead of string(REPLACE) on
# DEPENDS blocks — this is more robust against formatting differences.
set(_TRITON_GPU_IR_CMAKE "${SOURCE_DIR}/lib/Dialect/TritonGPU/IR/CMakeLists.txt")
if(EXISTS "${_TRITON_GPU_IR_CMAKE}")
    file(READ "${_TRITON_GPU_IR_CMAKE}" _triton_gpu_ir_content)
    string(FIND "${_triton_gpu_ir_content}" "TritonNvidiaGPUTableGen" _already_patched)
    if(_already_patched EQUAL -1)
        # Append add_dependencies() call — works regardless of CMakeLists formatting
        file(APPEND "${_TRITON_GPU_IR_CMAKE}" "\n\n# [nd4j patch] Fix missing TritonNvidiaGPU tablegen dependency\nif(TARGET TritonNvidiaGPUTableGen)\n  add_dependencies(TritonGPUIR TritonNvidiaGPUTableGen)\nendif()\nif(TARGET TritonNvidiaGPUAttrDefsIncGen)\n  add_dependencies(TritonGPUIR TritonNvidiaGPUAttrDefsIncGen)\nendif()\nif(TARGET TritonNvidiaGPUOpInterfacesIncGen)\n  add_dependencies(TritonGPUIR TritonNvidiaGPUOpInterfacesIncGen)\nendif()\n")
        message(STATUS "Patched ${_TRITON_GPU_IR_CMAKE}: appended TritonNvidiaGPU tablegen dependencies (add_dependencies)")
    else()
        message(STATUS "${_TRITON_GPU_IR_CMAKE}: TritonNvidiaGPU dependency fix already applied")
    endif()
else()
    message(WARNING "TritonGPU/IR/CMakeLists.txt NOT FOUND at ${_TRITON_GPU_IR_CMAKE}")
endif()

# === Part 6: Fix NVGPUToLLVM and TritonNVIDIAGPUToLLVM missing tablegen dependencies ===
#
# Triton's nvidia backend targets transitively include headers that need various
# tablegen-generated .h.inc files, but don't declare dependencies on the tablegen
# targets. With parallel builds (-j8+), compilation starts before tablegen finishes.
# Fix: add ALL tablegen targets as dependencies to avoid whack-a-mole.

set(_ALL_TABLEGEN_TARGETS
    TritonTableGen TritonTransformsIncGen TritonConversionPassIncGen
    TritonGPUTableGen TritonGPUAttrDefsIncGen TritonGPUCTAAttrIncGen
    TritonGPUOpInterfacesIncGen TritonGPUTypeInterfacesIncGen
    TritonGPUConversionPassIncGen TritonGPUTransformsIncGen
    TritonNvidiaGPUTableGen TritonNvidiaGPUAttrDefsIncGen
    TritonNvidiaGPUOpInterfacesIncGen TritonNvidiaGPUTransformsIncGen
    TritonInstrumentTableGen TritonInstrumentTransformsIncGen
    NVGPUTableGen NVGPUAttrDefsIncGen NVGPUConversionPassIncGen
    NVWSTableGen NVWSAttrDefsIncGen NVWSTransformsIncGen
    NVHopperTransformsIncGen
    GluonTableGen GluonTransformsIncGen LLVMIRIncGen
)

# Helper: append add_dependencies for all tablegen targets to a CMakeLists.txt
macro(patch_add_tablegen_deps CMAKE_FILE TARGET_NAME)
    if(EXISTS "${CMAKE_FILE}")
        file(READ "${CMAKE_FILE}" _patch_content)
        string(FIND "${_patch_content}" "nd4j_tablegen_deps" _already_patched)
        if(_already_patched EQUAL -1)
            set(_dep_block "\n# [nd4j patch] nd4j_tablegen_deps: ensure all tablegen .h.inc files exist before compiling\n")
            foreach(_tgt IN LISTS _ALL_TABLEGEN_TARGETS)
                string(APPEND _dep_block "if(TARGET ${_tgt})\n  add_dependencies(${TARGET_NAME} ${_tgt})\nendif()\n")
            endforeach()
            file(APPEND "${CMAKE_FILE}" "${_dep_block}")
            message(STATUS "Patched ${CMAKE_FILE}: added all tablegen dependencies to ${TARGET_NAME}")
        else()
            message(STATUS "${CMAKE_FILE}: tablegen dependency fix already applied")
        endif()
    endif()
endmacro()

patch_add_tablegen_deps("${SOURCE_DIR}/third_party/nvidia/lib/NVGPUToLLVM/CMakeLists.txt" "NVGPUToLLVM")
patch_add_tablegen_deps("${SOURCE_DIR}/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/CMakeLists.txt" "TritonNVIDIAGPUToLLVM")
patch_add_tablegen_deps("${SOURCE_DIR}/third_party/nvidia/hopper/lib/Transforms/CMakeLists.txt" "NVHopperTransforms")

# === Part 7: Disable test and bin subdirectory builds (Triton 3.6.0) ===
# Even with TRITON_BUILD_TESTING=OFF, the test/ subdir may still be added.
# The bin/ subdir builds triton-opt which links test libraries we don't need.
# We only need the Triton libraries, not the triton-opt binary.
set(_TRITON_ROOT_CMAKE "${SOURCE_DIR}/CMakeLists.txt")
if(EXISTS "${_TRITON_ROOT_CMAKE}")
    file(READ "${_TRITON_ROOT_CMAKE}" _root_content)
    string(FIND "${_root_content}" "add_subdirectory(test)" _has_test)
    if(NOT _has_test EQUAL -1)
        string(REPLACE
            "add_subdirectory(test)"
            "# add_subdirectory(test)  # Removed: TRITON_BUILD_TESTING=OFF"
            _root_content "${_root_content}")
        message(STATUS "Patched ${_TRITON_ROOT_CMAKE}: disabled test subdirectory")
    endif()
    # Also disable bin/ subdirectory (triton-opt links test libraries)
    string(FIND "${_root_content}" "add_subdirectory(bin)" _has_bin)
    if(NOT _has_bin EQUAL -1)
        string(REPLACE
            "add_subdirectory(bin)"
            "# add_subdirectory(bin)  # Removed: we don't need triton-opt"
            _root_content "${_root_content}")
        message(STATUS "Patched ${_TRITON_ROOT_CMAKE}: disabled bin subdirectory (triton-opt)")
    endif()

    file(WRITE "${_TRITON_ROOT_CMAKE}" "${_root_content}")
endif()

# === Part 7b: Intel XPU fork backend without the Python module ===
# The Level Zero consumer builds intel/intel-xpu-backend-for-triton, whose
# third_party/intel/CMakeLists.txt adds the TritonXPU Python plugin
# (triton_xpu.cc, pybind11) and links Python3::Module/pybind11::headers
# unconditionally. Upstream gates its nvidia/amd plugins on
# TRITON_BUILD_PYTHON_MODULE; with the module OFF those imported targets do
# not exist and configure fails. Apply the same gate. Its bin/ builds the
# triton-translate tool only; drop it like the root bin/ above, since
# install_triton.cmake archives every third_party object (a tool main()
# included) into libtriton.a.
set(_INTEL_ROOT_CMAKE "${SOURCE_DIR}/third_party/intel/CMakeLists.txt")
if(EXISTS "${_INTEL_ROOT_CMAKE}")
    file(READ "${_INTEL_ROOT_CMAKE}" _intel_content)
    string(FIND "${_intel_content}" "PATCHED_BY_LIBND4J_INTEL_NO_PYTHON" _intel_marker)
    if(_intel_marker EQUAL -1)
        set(_intel_plugin_anchor "add_triton_plugin(TritonXPU")
        set(_intel_link_anchor
            "target_link_libraries(TritonXPU PRIVATE Python3::Module pybind11::headers)")
        set(_intel_bin_anchor "add_subdirectory(bin)")
        foreach(_anchor IN ITEMS _intel_plugin_anchor _intel_link_anchor _intel_bin_anchor)
            string(FIND "${_intel_content}" "${${_anchor}}" _anchor_pos)
            if(_anchor_pos EQUAL -1)
                message(FATAL_ERROR
                    "patch_triton: ${_INTEL_ROOT_CMAKE} no longer contains '${${_anchor}}'; "
                    "re-derive the Intel backend Python gate for this fork revision")
            endif()
        endforeach()
        string(REPLACE "${_intel_plugin_anchor}"
            "# PATCHED_BY_LIBND4J_INTEL_NO_PYTHON: Python plugin only with the Python module.\nif(TRITON_BUILD_PYTHON_MODULE)\n${_intel_plugin_anchor}"
            _intel_content "${_intel_content}")
        string(REPLACE "${_intel_link_anchor}"
            "${_intel_link_anchor}\nendif()"
            _intel_content "${_intel_content}")
        string(REPLACE "${_intel_bin_anchor}"
            "# add_subdirectory(bin)  # Removed: triton-translate tool is not needed"
            _intel_content "${_intel_content}")
        file(WRITE "${_INTEL_ROOT_CMAKE}" "${_intel_content}")
        message(STATUS
            "Patched ${_INTEL_ROOT_CMAKE}: TritonXPU plugin gated on TRITON_BUILD_PYTHON_MODULE, bin/ disabled")
    endif()
endif()

# === Part 7c: SPIRV-LLVM-Translator under Triton's -Werror on GCC ===
# The Intel backend FetchContent-builds SPIRV-LLVM-Translator inside Triton's
# tree, so it inherits Triton's global "-Werror" (root CMakeLists.txt). GCC 12
# reports a -Wrestrict false positive inside libstdc++'s inlined
# std::string::assign (GCC PR105329) in SPIRVToLLVMDbgTran.cpp, failing the
# build. Keep -Werror for everything else and only stop that one GCC
# diagnostic from being an error, only on the translator's library target.
set(_INTEL_SPIRV_FIND "${SOURCE_DIR}/third_party/intel/cmake/FindSPIRVToLLVMTranslator.cmake")
if(EXISTS "${_INTEL_SPIRV_FIND}")
    file(READ "${_INTEL_SPIRV_FIND}" _intel_spirv_content)
    string(FIND "${_intel_spirv_content}" "nd4j_spirv_translator_gcc_restrict" _intel_spirv_marker)
    if(_intel_spirv_marker EQUAL -1)
        set(_intel_spirv_anchor "FetchContent_MakeAvailable(spirv-llvm-translator)")
        string(FIND "${_intel_spirv_content}" "${_intel_spirv_anchor}" _intel_spirv_pos)
        if(_intel_spirv_pos EQUAL -1)
            message(FATAL_ERROR
                "patch_triton: ${_INTEL_SPIRV_FIND} no longer contains '${_intel_spirv_anchor}'; "
                "re-derive the SPIRV-LLVM-Translator GCC -Wrestrict scope for this fork revision")
        endif()
        string(REPLACE "${_intel_spirv_anchor}"
            "${_intel_spirv_anchor}\n            # [nd4j patch] nd4j_spirv_translator_gcc_restrict: GCC PR105329 false positive under -Werror.\n            if(CMAKE_CXX_COMPILER_ID STREQUAL \"GNU\" AND TARGET LLVMSPIRVLib)\n                target_compile_options(LLVMSPIRVLib PRIVATE -Wno-error=restrict)\n            endif()"
            _intel_spirv_content "${_intel_spirv_content}")
        file(WRITE "${_INTEL_SPIRV_FIND}" "${_intel_spirv_content}")
        message(STATUS
            "Patched ${_INTEL_SPIRV_FIND}: GCC -Wrestrict is not an error for LLVMSPIRVLib")
    endif()
endif()

# === Part 8: Preserve independent LLVM/MLIR ABI state in ELF processes ===
# Triton instantiates LLVM/MLIR C++ template statics in libtriton.a, so it must
# use the same coexistence policy as the downloaded LLVM/MLIR DSOs.
set(SD_EXTERNAL_PROJECT TRITON)
include("${CMAKE_CURRENT_LIST_DIR}/patch_external_llvm_coexistence.cmake")

message(STATUS "Triton patching complete (SOURCE_DIR=${SOURCE_DIR})")
