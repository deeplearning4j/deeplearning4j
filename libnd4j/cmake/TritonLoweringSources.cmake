# cmake/TritonLoweringSources.cmake  (ADR-0115 Triton amendment)
#
# DATA ONLY: no logic, no conditionals. The hashed set of the "triton" row of
# cmake/LoweringAbiConsumers.cmake (shared neutral SD_LOWERING_* schema): everything in the tree that maps
# a TTIR text to the PTX / HSACO the Triton kernel disk cache stores. Read by
#   - MainBuildFlow.cmake (configure: resolves the hashed set, runs the check),
#   - cmake/CheckLoweringAbiClosure.cmake (-P: the include-closure check),
#   - cmake/GenerateLoweringAbi.cmake      (-P: the digest, via the resolved list).
# Every path is relative to libnd4j/. One entry per line; one owner per line.
#
# What is NOT here, on purpose: the emitters that BUILD the TTIR (TritonGraphBackend_binary.cpp, the
# KernelSpec Triton lanes). The cache key hashes the TTIR text itself, so an emitter change that alters the
# text gets a new key and one that does not cannot change the binary. Hashing them would invalidate every
# kernel on every emitter edit.

# Lowering translation unit and its entry header: tritonLowerToBinary (TritonLowering.cpp) is the whole
# TTIR -> binary path, taking every input it reads in TritonLoweringOptions (ADR-0191). Target detection,
# module loading and launch stay in TritonTargetDispatch.cpp, outside the row.
set(SD_LOWERING_ROOTS
    include/graph/gpu/TritonLowering.cpp
    include/graph/gpu/TritonLowering.h
)

# Directories hashed whole. None: the lowering links no repository code outside its own translation unit (it
# builds its pass pipeline from Triton/MLIR passes in code, registers and parses no textual pipeline, and calls
# no KernelSpec or mlir/passes function), so the hashed set is exactly the include closure below. A directory
# glob here would hash every runtime header in it and invalidate every stored kernel on unrelated edits.
set(SD_LOWERING_GLOB_DIRS_RECURSIVE "")
set(SD_LOWERING_GLOB_DIRS_FLAT "")

set(SD_LOWERING_EXTENSIONS h hpp hXX cpp)

# Explicit files: the toolchain identity inputs (the row's TOOLCHAIN_FILES), the generators and the config
# template, then the roots' whole include closure (nothing is globbed). The configure-time closure check fails
# when a new include reaches a file missing here; add exactly that file.
set(SD_LOWERING_FILES
    cmake/ManagedLlvmPins.cmake
    cmake/patch_external_llvm_coexistence.cmake
    cmake/patch_triton.cmake
    cmake/patch_triton_cpu.cmake
    cmake/SelectiveRenderingCore.cmake
    cmake/TypeAvailability.cmake
    include/config.h.in
    # Read as text by SelectiveRenderingCore.cmake (the selective_rendering.h generator), not compiled.
    include/types/types.h
    include/graph/gpu/TritonLowering.cpp
    include/graph/gpu/TritonLowering.h
    include/graph/gpu/TritonTargetDispatch.h
    include/graph/gpu/TritonHipDispatch.h
    include/graph/DspDiagnosticsCore.h
    include/system/common.h
    include/system/BackendNamespace.h
    include/system/openmp_pragmas.h
    include/system/type_boilerplate.h
    include/system/type_boiler_plate_expansions.h
    include/system/type_instantiate_boilerplate.h
    include/system/sd_export.h
    include/array/DataTypeValidation.h
    include/array/DataType.h
    include/exceptions/backward.hpp
)

# Include search order for <...> and the fallback for "..." (MainBuildFlow.cmake object-library include dirs).
set(SD_LOWERING_INCLUDE_ROOTS
    include
    include/array
    include/execution
    include/exceptions
    include/graph
    include/helpers
    include/loops
    include/memory
    include/ops
    include/types
    include/system
    include/legacy
    include/performance
    include/indexing
    include/generated
)

# Includes that never resolve into the repository (toolchain, vendor and standard headers).
# A name matches if it equals an entry or starts with an entry that ends in '/'.
set(SD_LOWERING_EXTERNAL_PREFIXES
    mlir/
    llvm/
    llvm-c/
    triton/
    TritonNVIDIAGPUToLLVM/
    NVGPUToLLVM/
    TritonAMDGPUToLLVM/
    # The Intel XPU Triton fork's include root and the SYCL device library install_triton.cmake embeds from it
    # (ADR-0193); the fork's tag is in the Triton toolchain identity.
    intel/
    nd4j_triton/
    level_zero/
    amd_comgr/
    hip/
    flatbuffers/
    cuda.h
    cuda_runtime.h
    cuda_runtime_api.h
    cuda_fp16.h
    cuda_bf16.h
    cuda_fp8.h
    curand.h
    cublas_v2.h
    omp.h
)

set(SD_LOWERING_VENDORED_PREFIXES
    flatbuffers/
)

# Files whose literal HAS_<TYPE> tokens name the type-availability macros.
set(SD_LOWERING_TYPE_MACRO_SOURCES
    cmake/PostBuild.cmake
    cmake/TypeAvailability.cmake
    cmake/TypeValidation.cmake
)

# Generated or conditional-only headers that may stay unhashed, "<path>|<reason>". No ';' in a reason.
set(SD_LOWERING_UNHASHED_ALLOWLIST
    "<build>/include/config.h|generated from the hashed include/config.h.in. The check rejects any closure reference to its names other than the gates and value-hashed names"
    "<build>/include/system/selective_rendering.h|generated by the hashed cmake/SelectiveRenderingCore.cmake from the recorded SD_LOWERING_RECORDED_CMAKE_VARIABLES. The check proves the generator reads no other SD_ variable"
)

set(SD_LOWERING_GENERATED_HEADERS
    triton_lowering_abi.h
    config.h
    system/selective_rendering.h
    build_stamp.h
)

# Config names the closure may reference anywhere: on every host that produces a Triton kernel cache it is 1.
set(SD_LOWERING_CONSTANT_GATES
    HAVE_TRITON
)

# Config names whose resolved VALUES the config file records (MainBuildFlow.cmake triton consumer).
# HAVE_TRITON_CPU selects the CPU target branch of TritonTargetDispatch; it is a build-configuration
# value, identical on every host that builds the same backend, so recording it keeps the key portable.
set(SD_LOWERING_VALUE_HASHED_NAMES
    SD_SELECTIVE_TYPES
    DEFAULT_ENGINE
    HAVE_CUTLASS
    HAVE_TRITON_CPU
)

# Generators of headers the closure reaches (selective_rendering.h); same contract as the Vulkan row.
set(SD_LOWERING_GENERATOR_SCRIPTS
    cmake/SelectiveRenderingCore.cmake
)
set(SD_LOWERING_RECORDED_CMAKE_VARIABLES
    SD_TYPES_LIST
    SD_TYPES_LIST_COUNT
    SD_TYPE_PROFILE
    SD_ENABLE_SEMANTIC_FILTERING
    SD_SELECTIVE_TYPES
    SD_GCC_FUNCTRACE
    SD_TYPE_AVAIL_MODE
    SD_TYPE_AVAIL_RENDERED
)
set(SD_LOWERING_GENERATOR_MESSAGE_ONLY_VARIABLES
    "SD_ENABLE_DIAGNOSTICS|SelectiveRenderingCore.cmake srcore_generate_diagnostic_report gates only the selective_rendering_diagnostic_report.txt output"
)

set(SD_LOWERING_EXTERNAL_HAS_NAMES
    "HAS_SYMS|libbfd section flag from bfd.h, read by the backtrace code in exceptions/backward.hpp"
)

# No variable gate: the Triton compile path has one configuration per artifact.
set(SD_LOWERING_VARIABLE_GATE "")
set(SD_LOWERING_VARIABLE_GATE_FORM "")
