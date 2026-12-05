# patch_triton_cpu.cmake — Strip Python dependency, populate submodules,
#                          and remove ALL GPU code for CPU-only build.
#
# Called as PATCH_COMMAND from ExternalProject_Add.
# Required variables (passed via -D flags):
#   SOURCE_DIR        — triton-cpu source tree root
#   LLVM_INSTALL_DIR  — Where LLVM/MLIR is installed (for include paths)
#   DOWNLOAD_DIR      — Shared download cache directory

if(NOT SOURCE_DIR OR NOT EXISTS "${SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "patch_triton_cpu: SOURCE_DIR not set or invalid: '${SOURCE_DIR}'")
endif()
if(NOT DOWNLOAD_DIR)
    get_filename_component(DOWNLOAD_DIR "${SOURCE_DIR}/../../downloads" ABSOLUTE)
endif()

message(STATUS "patch_triton_cpu: patching ${SOURCE_DIR}")

# Cross builds must execute host generators, not Android target binaries.
# Apply these idempotent fixes before the legacy patch marker check so an
# already-populated ExternalProject source tree can pick up build-recipe fixes.
set(_TRITON_ROOT_CMAKE "${SOURCE_DIR}/CMakeLists.txt")
file(READ "${_TRITON_ROOT_CMAKE}" _cross_content)
string(FIND "${_cross_content}" "PATCHED_BY_LIBND4J_HOST_TABLEGEN" _host_tablegen_patch_pos)
if(_host_tablegen_patch_pos EQUAL -1)
    set(_mlir_find_anchor "find_package(MLIR REQUIRED CONFIG PATHS \${MLIR_DIR})")
    set(_mlir_find_replacement [=[find_package(MLIR REQUIRED CONFIG PATHS ${MLIR_DIR})
# PATCHED_BY_LIBND4J_HOST_TABLEGEN: generated sources are build-host work.
if(CMAKE_CROSSCOMPILING)
  # ExternalProject forwards LLVM_NATIVE_TOOL_DIR more reliably than custom
  # cache variables. Derive the explicit host generator paths from it before
  # validating them, then fall back to PATH for preinstalled host tools.
  if((NOT LLVM_HOST_TABLEGEN OR NOT EXISTS "${LLVM_HOST_TABLEGEN}") AND LLVM_NATIVE_TOOL_DIR)
    set(LLVM_HOST_TABLEGEN "${LLVM_NATIVE_TOOL_DIR}/llvm-tblgen")
  endif()
  if((NOT MLIR_HOST_TABLEGEN OR NOT EXISTS "${MLIR_HOST_TABLEGEN}") AND LLVM_NATIVE_TOOL_DIR)
    set(MLIR_HOST_TABLEGEN "${LLVM_NATIVE_TOOL_DIR}/mlir-tblgen")
  endif()
  if(NOT EXISTS "${LLVM_HOST_TABLEGEN}")
    find_program(_LIBND4J_LLVM_HOST_TABLEGEN NAMES llvm-tblgen
      HINTS "${LLVM_NATIVE_TOOL_DIR}" NO_DEFAULT_PATH)
    if(_LIBND4J_LLVM_HOST_TABLEGEN)
      set(LLVM_HOST_TABLEGEN "${_LIBND4J_LLVM_HOST_TABLEGEN}")
    endif()
  endif()
  if(NOT EXISTS "${MLIR_HOST_TABLEGEN}")
    find_program(_LIBND4J_MLIR_HOST_TABLEGEN NAMES mlir-tblgen
      HINTS "${LLVM_NATIVE_TOOL_DIR}" NO_DEFAULT_PATH)
    if(_LIBND4J_MLIR_HOST_TABLEGEN)
      set(MLIR_HOST_TABLEGEN "${_LIBND4J_MLIR_HOST_TABLEGEN}")
    endif()
  endif()
  if(NOT EXISTS "${LLVM_HOST_TABLEGEN}" OR NOT EXISTS "${MLIR_HOST_TABLEGEN}")
    message(FATAL_ERROR
      "Cross-building triton-cpu requires LLVM_HOST_TABLEGEN and "
      "MLIR_HOST_TABLEGEN to name executable host tools")
  endif()
  set(LLVM_TABLEGEN_EXE "${LLVM_HOST_TABLEGEN}")
  set(MLIR_TABLEGEN_EXE "${MLIR_HOST_TABLEGEN}")
endif()
]=])
    string(FIND "${_cross_content}" "${_mlir_find_anchor}" _mlir_find_pos)
    if(_mlir_find_pos EQUAL -1)
        message(FATAL_ERROR
            "patch_triton_cpu: could not find MLIR package anchor for host TableGen override")
    endif()
    string(REPLACE "${_mlir_find_anchor}" "${_mlir_find_replacement}"
        _cross_content "${_cross_content}")
endif()

# Android's libc++ has std::filesystem in the standard library and provides no
# separate libstdc++fs compatibility archive. ExternalProject's nested Triton
# configure does not always export the ANDROID variable, so check the platform
# name as well.
string(REPLACE
    "if (NOT WIN32 AND NOT APPLE AND NOT BSD AND NOT ANDROID)"
    "if (NOT WIN32 AND NOT APPLE AND NOT BSD AND NOT (ANDROID OR CMAKE_SYSTEM_NAME STREQUAL \"Android\"))"
    _cross_content "${_cross_content}")
string(REPLACE
    "if (NOT WIN32 AND NOT APPLE AND NOT BSD)"
    "if (NOT WIN32 AND NOT APPLE AND NOT BSD AND NOT (ANDROID OR CMAKE_SYSTEM_NAME STREQUAL \"Android\"))"
    _cross_content "${_cross_content}")
file(WRITE "${_TRITON_ROOT_CMAKE}" "${_cross_content}")

# ══════════════════════════════════════════════════════════════════════════
# 0. Populate SLEEF submodule (vectorized math library, required by cpu backend)
# ══════════════════════════════════════════════════════════════════════════
set(_SLEEF_DEST "${SOURCE_DIR}/third_party/sleef")
if(EXISTS "${_SLEEF_DEST}/CMakeLists.txt")
    message(STATUS "  [skip] SLEEF: already populated")
else()
    set(_SLEEF_VERSION "3.8")
    set(_SLEEF_URL "https://github.com/shibatch/sleef/archive/refs/tags/${_SLEEF_VERSION}.tar.gz")
    set(_SLEEF_TARBALL "${DOWNLOAD_DIR}/sleef-${_SLEEF_VERSION}.tar.gz")
    set(_SLEEF_EXPECTED_HASH "a12ccd50f57083c530e1c76f10d52865defbd19fc9e2c85b483493065709874a")

    if(EXISTS "${_SLEEF_TARBALL}")
        file(SHA256 "${_SLEEF_TARBALL}" _sleef_actual_hash)
        if(NOT "${_sleef_actual_hash}" STREQUAL "${_SLEEF_EXPECTED_HASH}")
            message(STATUS "  [hash mismatch] SLEEF: re-downloading")
            file(REMOVE "${_SLEEF_TARBALL}")
        else()
            message(STATUS "  [cached] SLEEF ${_SLEEF_VERSION} (hash OK)")
        endif()
    endif()

    if(NOT EXISTS "${_SLEEF_TARBALL}")
        message(STATUS "  [download] SLEEF ${_SLEEF_VERSION}")
        file(DOWNLOAD "${_SLEEF_URL}" "${_SLEEF_TARBALL}"
             STATUS _dl_status TIMEOUT 300 SHOW_PROGRESS TLS_VERIFY OFF
             EXPECTED_HASH SHA256=${_SLEEF_EXPECTED_HASH})
        list(GET _dl_status 0 _dl_code)
        if(NOT _dl_code EQUAL 0)
            list(GET _dl_status 1 _dl_msg)
            message(FATAL_ERROR "  SLEEF: download FAILED: ${_dl_msg}")
        endif()
    endif()

    set(_SLEEF_TMP "${SOURCE_DIR}/_sleef_extract")
    file(MAKE_DIRECTORY "${_SLEEF_TMP}")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E tar xzf "${_SLEEF_TARBALL}"
        WORKING_DIRECTORY "${_SLEEF_TMP}"
        RESULT_VARIABLE _rc)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "  SLEEF: extraction FAILED")
    endif()

    file(GLOB _sleef_dirs "${_SLEEF_TMP}/*")
    list(GET _sleef_dirs 0 _sleef_extracted)
    if(EXISTS "${_SLEEF_DEST}")
        file(REMOVE_RECURSE "${_SLEEF_DEST}")
    endif()
    file(RENAME "${_sleef_extracted}" "${_SLEEF_DEST}")
    file(REMOVE_RECURSE "${_SLEEF_TMP}")
    message(STATUS "  [done] SLEEF ${_SLEEF_VERSION} -> third_party/sleef")
endif()

# ══════════════════════════════════════════════════════════════════════════
# 1. Pre-generate the triton-third-party-vars.cmake file
# ══════════════════════════════════════════════════════════════════════════
set(_VARS_FILE "${SOURCE_DIR}/triton-third-party-vars-pregenerated.cmake")

set(_JSON_DIR "${SOURCE_DIR}/third_party/json/include")
if(NOT EXISTS "${_JSON_DIR}")
    set(_JSON_DIR "${SOURCE_DIR}/third_party/nlohmann_json/include")
endif()

set(_VARS_CONTENT "")
string(APPEND _VARS_CONTENT "# Pre-generated by patch_triton_cpu.cmake (no Python needed)\n")
string(APPEND _VARS_CONTENT "if(NOT DEFINED LLVM_INCLUDE_DIRS OR \"\${LLVM_INCLUDE_DIRS}\" STREQUAL \"\")\n")
string(APPEND _VARS_CONTENT "  set(LLVM_INCLUDE_DIRS \"${LLVM_INSTALL_DIR}/include\")\n")
string(APPEND _VARS_CONTENT "endif()\n")
string(APPEND _VARS_CONTENT "if(NOT DEFINED LLVM_LIBRARY_DIR OR \"\${LLVM_LIBRARY_DIR}\" STREQUAL \"\")\n")
string(APPEND _VARS_CONTENT "  set(LLVM_LIBRARY_DIR \"${LLVM_INSTALL_DIR}/lib\")\n")
string(APPEND _VARS_CONTENT "endif()\n")
string(APPEND _VARS_CONTENT "if(NOT DEFINED JSON_INCLUDE_DIR OR \"\${JSON_INCLUDE_DIR}\" STREQUAL \"\")\n")
string(APPEND _VARS_CONTENT "  set(JSON_INCLUDE_DIR \"${_JSON_DIR}\")\n")
string(APPEND _VARS_CONTENT "endif()\n")
file(WRITE "${_VARS_FILE}" "${_VARS_CONTENT}")
message(STATUS "  [done] Pre-generated ${_VARS_FILE}")

# ══════════════════════════════════════════════════════════════════════════
# 2. Patch CMakeLists.txt — strip Python, GPU, tests, examples, proton, bin
# ══════════════════════════════════════════════════════════════════════════
set(_CMAKELISTS "${SOURCE_DIR}/CMakeLists.txt")
file(STRINGS "${_CMAKELISTS}" _lines)

file(READ "${_CMAKELISTS}" _raw_content)
string(FIND "${_raw_content}" "PATCHED_BY_LIBND4J_NO_PYTHON" _patch_pos)
if(NOT _patch_pos EQUAL -1)
    message(STATUS "  [skip] CMakeLists.txt already patched")
    message(STATUS "patch_triton_cpu: done")
    return()
endif()

set(_output "")
set(_in_python_block FALSE)
set(_python_block_done FALSE)
set(_in_add_triton_object FALSE)
foreach(_line IN LISTS _lines)
    # --- Strip Python block ---
    if(NOT _python_block_done)
        if(_line MATCHES "^find_package\\(Python3 REQUIRED COMPONENTS Interpreter\\)")
            set(_in_python_block TRUE)
            string(APPEND _output "# PATCHED_BY_LIBND4J_NO_PYTHON: use pre-generated vars instead of Python\n")
            string(APPEND _output "set(TRITON_THIRD_PARTY_CMAKE_VARS_FILE \"${_VARS_FILE}\")\n")
            string(APPEND _output "include(\"\${TRITON_THIRD_PARTY_CMAKE_VARS_FILE}\")\n")
            continue()
        endif()
        if(_in_python_block)
            if(_line MATCHES "^include\\(.*TRITON_THIRD_PARTY_CMAKE_VARS_FILE")
                set(_in_python_block FALSE)
                set(_python_block_done TRUE)
            endif()
            continue()
        endif()
    endif()

    # --- Disable ccache (we pass our own) ---
    if(_line MATCHES "option\\(TRITON_BUILD_WITH_CCACHE.*ON\\)")
        string(REPLACE "ON)" "OFF)" _line "${_line}")
    endif()

    # --- Strip everything GPU/non-CPU ---
    if(_line MATCHES "^add_subdirectory\\(examples\\)")
        string(APPEND _output "# PATCHED: stripped (GPU targets)\n")
        continue()
    endif()
    if(_line MATCHES "^add_subdirectory\\(test\\)")
        string(APPEND _output "# PATCHED: stripped (needs Python lit)\n")
        continue()
    endif()
    if(_line MATCHES "add_subdirectory\\(third_party/proton")
        string(APPEND _output "# PATCHED: stripped (GPU profiler)\n")
        continue()
    endif()
    if(_line MATCHES "^add_subdirectory\\(bin\\)")
        string(APPEND _output "# PATCHED: stripped (links GPU test targets)\n")
        continue()
    endif()
    if(_line MATCHES "list\\(APPEND TRITON_PLUGIN_NAMES.*proton")
        string(APPEND _output "# PATCHED: stripped proton plugin\n")
        continue()
    endif()
    # --- lib/ is passed through UNMODIFIED ---
    #
    # PATCHED HISTORY: earlier revisions replaced add_subdirectory(lib) with a
    # hand-picked subset (Dialect/Triton, Dialect/TritonCPU, Tools, then later
    # Analysis and Conversion/TritonGPUToLLVM were EXISTS-guarded in one at a
    # time after missing symbols -- ModuleAxisInfoAnalysis::update/initialize,
    # createDataFlowSolver, mlir::LLVM::addStringToModule -- surfaced at link
    # time). That does not scale: lib/Conversion/TritonGPUToLLVM needs its own
    # include/ tablegen target (TritonGPUConversionPassIncGen, generated by
    # include/triton/Conversion/TritonGPUToLLVM/CMakeLists.txt, itself only
    # reached via include/triton/Conversion/CMakeLists.txt's own
    # add_subdirectory chain -- which section 6 used to strip entirely), and
    # TritonGPUToLLVM's own LINK_LIBS pull in TritonNvidiaGPUTransforms (needs
    # the REAL, non-stubbed TritonNvidiaGPU dialect -- section 4 used to stub
    # it out) plus standard MLIR dialect-conversion libraries
    # (MLIRGPUToNVVMTransforms, MLIRGPUToROCDLTransforms, MLIRNVVMToLLVM,
    # MLIRROCDLToLLVMIRTranslation, pulled in transitively via
    # lib/Target/LLVMIR). All of this is pure MLIR/LLVM dialect-and-IR C++:
    # grepping lib/Dialect/TritonNvidiaGPU for cuda.h/cuda_runtime.h/nvcc/
    # cublas/CUDA_PATH finds nothing, so it compiles on a CPU-only host with
    # no GPU driver or CUDA/ROCm SDK. Actual GPU-ISA-specific codegen
    # (NVPTX/AMDGPU backend plugins) lives under third_party/<backend> and is
    # only added via the TRITON_CODEGEN_BACKENDS list (empty for this CPU
    # build), so it is excluded for free without touching lib/ or include/ at
    # all. DECISION: restore upstream's add_subdirectory(lib) in full (do not
    # intercept this line) instead of chasing the LINK_LIBS closure one
    # directory at a time -- the closure turned out to be most of lib/ anyway,
    # exactly the case where the fallback is to restore upstream wholesale.
    # Sections 3, 4, 5, and 6 (which used to strip/stub TritonNvidiaGPU and
    # Conversion/Target tablegen so the narrow subset would compile) have been
    # removed for the same reason: with lib/ restored in full they are no
    # longer needed, and leaving them in would break the full build by
    # deleting the very tablegen (TritonGPUConversionPassIncGen) and dialect
    # (TritonNvidiaGPU) that lib/Conversion/TritonGPUToLLVM now depends on.
    # Fail closed if the required pieces are missing rather than silently
    # degrading to a build with missing symbols.
    if(_line MATCHES "^add_subdirectory\\(lib\\)")
        if(NOT EXISTS "${SOURCE_DIR}/lib/CMakeLists.txt")
            message(FATAL_ERROR "patch_triton_cpu: lib/CMakeLists.txt not found; "
                "cannot build triton-cpu's required lib/Analysis, "
                "lib/Conversion/TritonGPUToLLVM, and lib/Dialect/TritonNvidiaGPU "
                "closure (upstream source layout changed -- update this patch)")
        endif()
        if(NOT EXISTS "${SOURCE_DIR}/include/triton/Conversion/TritonGPUToLLVM/CMakeLists.txt")
            message(FATAL_ERROR "patch_triton_cpu: "
                "include/triton/Conversion/TritonGPUToLLVM/CMakeLists.txt not found; "
                "the TritonGPUConversionPassIncGen tablegen target would be missing "
                "(upstream source layout changed -- update this patch)")
        endif()
        if(NOT EXISTS "${SOURCE_DIR}/lib/Dialect/TritonNvidiaGPU/CMakeLists.txt")
            message(FATAL_ERROR "patch_triton_cpu: "
                "lib/Dialect/TritonNvidiaGPU/CMakeLists.txt not found; "
                "TritonGPUToLLVM's LINK_LIBS depend on TritonNvidiaGPUTransforms "
                "(upstream source layout changed -- update this patch)")
        endif()
        # TritonGPUTransforms (lib/Dialect/TritonGPU/Transforms) is itself
        # needed (TritonGPUToLLVM's LINK_LIBS requires it) but is NOT GPU-
        # vendor-neutral: its two WarpSpecialization sources
        # (AutomaticWarpSpecialization.cpp, PartitionLoops.cpp) #include
        # third_party/nvidia's NVWS (NVIDIA Warp Specialization) dialect
        # headers, and include/triton/Dialect/TritonGPU/Transforms/Passes.td
        # declares the TritonGPUAutomaticWarpSpecialization and
        # TritonGPUPartitionLoops passes with "triton::nvws::NVWSDialect" as
        # a dependentDialect -- tablegen emits that as a real C++ type
        # reference in the generated pass-decls header, so this is not
        # avoidable by dropping the two .cpp sources alone.
        #
        # Hand-picking individual third_party/nvidia subdirectories (e.g. just
        # NVWS, as standalone add_subdirectory calls outside
        # TRITON_CODEGEN_BACKENDS) does not work: NVGPU, NVWS, and
        # TritonInstrumentToLLVM form a dependency chain
        # (TritonNVIDIAGPUToLLVM's LINK_LIBS need TritonInstrumentToLLVM,
        # which needs the NVGPU dialect), so a partial include just trades
        # one missing dialect for another. DECISION: build third_party/nvidia
        # in full instead, via Dependencies.cmake's TRITON_CODEGEN_BACKENDS
        # ("cpu;nvidia" for the CPU_COMPILER consumer), matching how upstream
        # triton-cpu actually builds it. Verified clean: grepped third_party/nvidia's
        # CMakeLists.txt tree (Dialect, TritonNVIDIAGPUToLLVM, NVGPUToLLVM,
        # hopper/) for find_package(CUDA...)/CUDAToolkit/libcuda -- the only
        # libcuda references are in triton_nvidia.cc (the Python plugin,
        # gated behind TRITON_BUILD_PYTHON_MODULE, which stays OFF) and the
        # Python-side backend/driver.py|.c (not part of this CMake build at
        # all). The actual C++ libraries (NVGPUIR, NVWSIR, NVWSTransforms,
        # TritonNVIDIAGPUToLLVM, NVGPUToLLVM) are pure MLIR dialect/lowering
        # C++ with no CUDA toolkit or driver dependency at C++-build time.
        # No lib/ or include/ override is needed here any more: the normal
        # TRITON_CODEGEN_BACKENDS add_subdirectory(third_party/nvidia) call
        # (unconditional at the bottom of this file, same mechanism that
        # already adds third_party/cpu) brings in the whole closure
        # correctly, in upstream's own dependency order.
        string(APPEND _output "${_line}\n")
        continue()
    endif()

    # --- Patch add_triton_object: inject tablegen deps ---
    if(_line MATCHES "^function\\(add_triton_object name\\)")
        string(APPEND _output "${_line}\n")
        set(_in_add_triton_object TRUE)
        continue()
    endif()
    if(_in_add_triton_object)
        string(APPEND _output "${_line}\n")
        if(_line MATCHES "add_library\\(\\$\\{name\\}")
            string(APPEND _output "  # PATCHED: Force tablegen ordering (includes all TritonGPU sub-targets)\n")
            string(APPEND _output "  # NVWS*/NVGPU* added: TritonGPUTransforms' WarpSpecialization sources\n")
            string(APPEND _output "  # and TritonInstrumentToLLVM include the NVWS/NVGPU dialect headers at\n")
            string(APPEND _output "  # compile time, but only LINK_LIBS to the NVWSIR/NVWSTransforms/NVGPUIR\n")
            string(APPEND _output "  # targets (a link-order, not compile-order, guarantee) -- force the\n")
            string(APPEND _output "  # tablegen dependency explicitly so the generated .inc headers exist\n")
            string(APPEND _output "  # before any object library compiles.\n")
            string(APPEND _output "  foreach(_tgt TritonTableGen TritonGPUTableGen TritonGPUCGAAttrIncGen TritonGPUAttrDefsIncGen TritonGPUOpsEnumsIncGen TritonGPUTypeInterfacesIncGen TritonGPUOpInterfacesIncGen TritonCPUTableGen TritonInstrumentTableGen GluonTableGen NVWSTableGen NVWSAttrDefsIncGen NVWSTransformsIncGen NVGPUTableGen NVGPUAttrDefsIncGen)\n")
            string(APPEND _output "    if(TARGET \${_tgt})\n")
            string(APPEND _output "      add_dependencies(\${name} \${_tgt})\n")
            string(APPEND _output "    endif()\n")
            string(APPEND _output "  endforeach()\n")
        endif()
        if(_line MATCHES "^endfunction")
            set(_in_add_triton_object FALSE)
        endif()
        continue()
    endif()

    string(APPEND _output "${_line}\n")
endforeach()

file(WRITE "${_CMAKELISTS}" "${_output}")
message(STATUS "  [patch] Stripped Python + GPU from CMakeLists.txt")

# ══════════════════════════════════════════════════════════════════════════
# 2b. [REMOVED] Formerly excluded lib/Conversion/TritonInstrumentToLLVM
# ══════════════════════════════════════════════════════════════════════════
# InstrumentationToLLVM.cpp #includes
# third_party/nvidia/include/Dialect/NVGPU/IR/Dialect.h. A revision of this
# patch excluded TritonInstrumentToLLVM because, at the time,
# TRITON_CODEGEN_BACKENDS had no nvidia entry so NVGPU's tablegen'd .inc did
# not exist. That turned out to be the wrong direction: Dependencies.cmake
# now sets TRITON_CODEGEN_BACKENDS to "cpu;nvidia" for the CPU_COMPILER
# consumer (see the add_subdirectory(lib) handling above for why: NVWS, and
# now NVGPU, are two NVIDIA-dialect dependencies in a row from
# TritonGPUTransforms/TritonInstrumentToLLVM, and third_party/nvidia's own
# TritonNVIDIAGPUToLLVM additionally LINK_LIBS TritonInstrumentToLLVM
# itself -- building the real upstream nvidia backend closure is simpler
# and more faithful than hand-excluding one NVIDIA-dialect consumer after
# another). With nvidia enabled, NVGPU's tablegen exists normally and
# lib/Conversion/CMakeLists.txt is left completely unmodified.
#
# ══════════════════════════════════════════════════════════════════════════
# 3-6. [REMOVED] Formerly stripped/stubbed TritonNvidiaGPU dialect+transforms
#      tablegen and include/triton/Conversion+Target tablegen to make a
#      narrow lib/ subset compile.
# ══════════════════════════════════════════════════════════════════════════
# lib/ is now passed through to upstream in full (see the add_subdirectory(lib)
# handling above), so include/triton/Dialect/CMakeLists.txt,
# include/triton/Dialect/TritonGPU/CMakeLists.txt,
# include/triton/Dialect/TritonNvidiaGPU/IR/Dialect.h (+ Transforms headers),
# include/triton/Conversion/CMakeLists.txt, and
# include/triton/Target/CMakeLists.txt must also stay at their upstream
# content: lib/Conversion/TritonGPUToLLVM needs TritonGPUConversionPassIncGen
# (generated by include/triton/Conversion/TritonGPUToLLVM, only reached
# through include/triton/Conversion/CMakeLists.txt's own add_subdirectory
# chain) and TritonNvidiaGPUTransforms (needs the real, non-stubbed
# TritonNvidiaGPU dialect and its own tablegen). Stripping or stubbing any of
# these now breaks the configure step rather than simplifying it. The
# Utility.h / PatternTritonGPUOpToLLVM.h NvidiaGPU-include stripping is also
# removed: those headers compile fine against the real (restored)
# TritonNvidiaGPU dialect.

# ══════════════════════════════════════════════════════════════════════════
# 7. Select a half representation that the active C++ frontend supports
# ══════════════════════════════════════════════════════════════════════════
set(_CPU_RUNTIME "${SOURCE_DIR}/third_party/cpu/runtime/cpu_runtime.cpp")
if(EXISTS "${_CPU_RUNTIME}")
    file(READ "${_CPU_RUNTIME}" _rt_content)
    string(FIND "${_rt_content}" "_Float16" _float16_pos)
    if(NOT _float16_pos EQUAL -1)
        string(FIND "${_rt_content}" "PATCHED_FLOAT16" _patched_pos)
        if(_patched_pos EQUAL -1)
            # Triton's FLT16_MAX test is not sufficient for GCC's C++
            # frontend: GCC 11 on x86_64 defines FLT16_MAX but rejects the
            # _Float16 type.  Keep the native representation for Clang and
            # GCC/AArch64, and deliberately select Triton's existing raw-bit
            # conversion path everywhere else.
            string(REPLACE "_Float16" "fp16_t" _rt_content "${_rt_content}")
            string(REPLACE "#ifdef FLT16_MAX" "#ifdef DL4J_NATIVE_FLOAT16" _rt_content "${_rt_content}")
            set(_float16_preamble [=[// PATCHED_FLOAT16: select a representation supported by the C++ frontend.
#if defined(__clang__)
  #define DL4J_NATIVE_FLOAT16 1
  typedef _Float16 fp16_t;
#elif defined(__GNUC__) && defined(__aarch64__)
  #define DL4J_NATIVE_FLOAT16 1
  typedef __fp16 fp16_t;
#else
  #include <cstdint>
  typedef uint16_t fp16_t;  // Triton's portable raw-bit conversion path
#endif
]=])
            string(PREPEND _rt_content "${_float16_preamble}")
            file(WRITE "${_CPU_RUNTIME}" "${_rt_content}")
            message(STATUS "  [patch] Fixed _Float16 -> fp16_t in cpu_runtime.cpp")
        endif()
    endif()
endif()

# ══════════════════════════════════════════════════════════════════════════
# 8. Legalize arith.negf in the TTIR -> TTCIR elementwise conversion
# ══════════════════════════════════════════════════════════════════════════
# ConvertElementwiseOps marks the arith and math dialects dynamically illegal
# on tensor types and rewrites only an explicit op list to vector types. The
# list omits arith.negf (Triton's Python frontend never emits it), while the
# shared KernelSpec Triton lane emits it for float NEG and SUB on every
# Triton target, so any Triton-CPU kernel with a float negation failed with
# "failed to legalize operation 'arith.negf'". Every other arith/math op the
# lane emits is already in the list. OpTypeConversion is the same generic
# unary rewrite the list uses for math.absf.
set(_ELEMENTWISE_OPS "${SOURCE_DIR}/third_party/cpu/lib/TritonToTritonCPU/ConvertElementwiseOps.cpp")
if(EXISTS "${_ELEMENTWISE_OPS}")
    file(READ "${_ELEMENTWISE_OPS}" _eltwise_content)
    string(FIND "${_eltwise_content}" "PATCHED_BY_LIBND4J_NEGF" _negf_patched_pos)
    if(_negf_patched_pos EQUAL -1)
        set(_negf_anchor "    patterns.add<OpTypeConversion<math::AbsFOp>>(typeConverter, context);\n")
        string(FIND "${_eltwise_content}" "${_negf_anchor}" _negf_anchor_pos)
        if(_negf_anchor_pos EQUAL -1)
            message(FATAL_ERROR "patch_triton_cpu: math::AbsFOp pattern anchor not found in ${_ELEMENTWISE_OPS}")
        endif()
        string(REPLACE "${_negf_anchor}"
            "${_negf_anchor}    // PATCHED_BY_LIBND4J_NEGF\n    patterns.add<OpTypeConversion<arith::NegFOp>>(typeConverter, context);\n"
            _eltwise_content "${_eltwise_content}")
        file(WRITE "${_ELEMENTWISE_OPS}" "${_eltwise_content}")
        message(STATUS "  [patch] Added arith.negf to ConvertElementwiseOps.cpp")
    endif()
else()
    message(FATAL_ERROR "patch_triton_cpu: ${_ELEMENTWISE_OPS} not found")
endif()

# ══════════════════════════════════════════════════════════════════════════
# 9. Give the gather/scatter base memref a dimension
# ══════════════════════════════════════════════════════════════════════════
# ConvertMemoryOps lowers a non-provably-contiguous tt.load/tt.store to
# vector.gather/vector.scatter over a RANK-0 memref of the base pointer. MLIR's
# own canonicalizer (FoldContiguousGather/FoldContiguousScatter, VectorOps.cpp)
# rewrites a gather/scatter whose index vector folds to [0, 1, 2, ...] into a
# masked load/store at the base's own offsets -- none for a rank-0 base -- and an
# all-true mask then folds that into vector.load/vector.store, which the
# verifier rejects ("destination memref has lower rank than the result
# vector"). Any kernel whose address math only folds to the identity sequence
# after canonicalization (a coordinate decomposition the axis analysis cannot
# see through) failed to compile. A 1-D memref indexed at 0 addresses the same
# elements (identity layout: static stride 1, offset 0, so the lowering never
# reads the descriptor's size), and the folded load/store is valid. Its extent
# is static (triton_cpu.ptr_to_memref only produces statically shaped
# memrefs): the gathered/scattered vector's length, the same extent
# lowerToContiguousRowMajor gives its own row memref -- exactly the elements
# the folded contiguous load/store reads, and otherwise as nominal as the
# rank-0 base's single element was for the gather's own offsets.
set(_MEMORY_OPS "${SOURCE_DIR}/third_party/cpu/lib/TritonToTritonCPU/ConvertMemoryOps.cpp")
if(EXISTS "${_MEMORY_OPS}")
    file(READ "${_MEMORY_OPS}" _memory_content)
    string(FIND "${_memory_content}" "PATCHED_BY_LIBND4J_GATHER_BASE" _gather_patched_pos)
    if(_gather_patched_pos EQUAL -1)
        set(_gather_anchor [=[    auto gatherBase = triton::cpu::PtrToMemRefOp::create(
        rewriter, loc, MemRefType::get({}, pointeeType), basePtr);
    auto gatherIndices = SmallVector<Value>();
]=])
        set(_gather_patched [=[    // PATCHED_BY_LIBND4J_GATHER_BASE
    auto gatherBase = triton::cpu::PtrToMemRefOp::create(
        rewriter, loc, MemRefType::get({vecTy.getNumElements()}, pointeeType),
        basePtr);
    auto gatherIndices = SmallVector<Value>{
        arith::ConstantIndexOp::create(rewriter, loc, 0)};
]=])
        set(_scatter_anchor [=[      auto scatterBase = triton::cpu::PtrToMemRefOp::create(
          rewriter, loc, MemRefType::get({}, vecTy.getElementType()), basePtr);
      auto scatterIndices = SmallVector<Value>();
]=])
        set(_scatter_patched [=[      auto scatterBase = triton::cpu::PtrToMemRefOp::create(
          rewriter, loc,
          MemRefType::get({shape.back()}, vecTy.getElementType()),
          basePtr);
      auto scatterIndices = SmallVector<Value>{
          arith::ConstantIndexOp::create(rewriter, loc, 0)};
]=])
        foreach(_anchor_var _gather_anchor _scatter_anchor)
            string(FIND "${_memory_content}" "${${_anchor_var}}" _memory_anchor_pos)
            if(_memory_anchor_pos EQUAL -1)
                message(FATAL_ERROR "patch_triton_cpu: ${_anchor_var} not found in ${_MEMORY_OPS}")
            endif()
        endforeach()
        string(REPLACE "${_gather_anchor}" "${_gather_patched}" _memory_content "${_memory_content}")
        string(REPLACE "${_scatter_anchor}" "${_scatter_patched}" _memory_content "${_memory_content}")
        file(WRITE "${_MEMORY_OPS}" "${_memory_content}")
        message(STATUS "  [patch] Gave the gather/scatter base memref a dimension in ConvertMemoryOps.cpp")
    endif()
else()
    message(FATAL_ERROR "patch_triton_cpu: ${_MEMORY_OPS} not found")
endif()

# Triton instantiates LLVM/MLIR C++ template statics in libtriton.a, so it must
# use the same coexistence policy as the downloaded LLVM/MLIR DSOs.
set(SD_EXTERNAL_PROJECT TRITON)
include("${CMAKE_CURRENT_LIST_DIR}/patch_external_llvm_coexistence.cmake")

message(STATUS "patch_triton_cpu: done (all patches applied)")
