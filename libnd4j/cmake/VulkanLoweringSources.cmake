# cmake/VulkanLoweringSources.cmake  (INC-e19c86da9f8a, ADR-0115)
#
# DATA ONLY: no logic, no conditionals. One source of truth for the Vulkan
# MLIR -> SPIR-V lowering-ABI fingerprint: the hashed set of the "vulkan" row of
# cmake/LoweringAbiConsumers.cmake, in the shared neutral SD_LOWERING_* schema, read by
#   - MainBuildFlow.cmake (configure: resolves the hashed set, runs the check),
#   - cmake/CheckLoweringAbiClosure.cmake (-P: the include-closure check),
#   - cmake/GenerateLoweringAbi.cmake      (-P: the digest, via the resolved list).
# Every path is relative to libnd4j/. One entry per line; one owner per line.
#
# The hashed set = SD_LOWERING_FILES
#                ∪ every SD_LOWERING_EXTENSIONS file under SD_LOWERING_GLOB_DIRS_RECURSIVE
#                ∪ every SD_LOWERING_EXTENSIONS file directly in SD_LOWERING_GLOB_DIRS_FLAT.
# The check walks the #include closure of SD_LOWERING_ROOTS and of every hashed source file
# (the hashed set must be include-closed), and fails configure on any repo file reached that is
# neither hashed nor in SD_LOWERING_UNHASHED_ALLOWLIST.

# Lowering translation units and their entry headers (ruling (a), 2026-11-17). The MLIR -> SPIR-V lowering is its
# own translation unit (VulkanSpirvLowering.cpp, ADR-0191 §3): the pipeline cache, the SPIR-V disk cache and the
# shared KernelArtifactStore are not in the closure, so editing them never moves the Vulkan lowering ABI.
set(SD_LOWERING_ROOTS
    include/graph/vulkan/VulkanSpirvLowering.cpp
    include/graph/vulkan/VulkanSpirvLowering.h
    include/graph/vulkan/VulkanF64Math.cpp
    include/graph/vulkan/VulkanSoftFloat64.cpp
    include/graph/vulkan/VulkanOpLowerings.cpp
    include/graph/vulkan/VulkanOpLowerings.h
    include/graph/vulkan/VulkanRowSchedule.h
    include/mlir/passes/BFloat16Storage.h
    include/graph/kernelspec/impl/MlirFloatWiden.cpp
    include/graph/kernelspec/impl/MlirHalfWiden.cpp
    include/graph/kernelspec/impl/SpirvPassPipeline.cpp
)

# Directories hashed whole, recursively: the emitter itself. The carrier is a SlotDescriptor, not emitted
# MLIR, so the SPIR-V a key names is a function of every KernelSpec row, contract and template the pass
# runs, of the shared scalar math, and of the MLIR passes; a new file there is part of the lowering the
# moment it exists. Nothing else is globbed: runtime directories (system, array, exceptions, types, ...)
# contribute exactly the files the include closure below reaches, so editing a runtime TU or a header
# outside that closure never moves the Vulkan lowering ABI.
set(SD_LOWERING_GLOB_DIRS_RECURSIVE
    include/graph/kernelspec
    include/math
    include/mlir/passes
)

set(SD_LOWERING_GLOB_DIRS_FLAT "")

set(SD_LOWERING_EXTENSIONS h hpp hXX cpp)

# Explicit files: the toolchain identity inputs (ruling (d)) and the config template (ruling (b')),
# then the roots and every closure member outside the globbed emitter directories.
set(SD_LOWERING_FILES
    cmake/ManagedLlvmPins.cmake
    cmake/patch_external_llvm_coexistence.cmake
    cmake/SelectiveRenderingCore.cmake
    cmake/TypeAvailability.cmake
    include/config.h.in
    include/config_base.h.in
    # The include-closed rest (CheckLoweringAbiClosure.cmake check 3): every repository file outside the globbed
    # emitter directories that the roots and the hashed sources include, and nothing else. Regenerate with the
    # lowering_files_audit script; the configure check fails when a new include reaches a file missing here.
    include/array/ArrayOptions.h
    include/array/ArrayOptions.hXX
    include/array/ArrayType.h
    include/array/ConstantShapeBuffer.h
    include/array/DataBuffer.h
    include/array/DataType.h
    include/array/DataTypeJoin.h
    include/array/DataTypeUtils.h
    include/array/DataTypeValidation.h
    include/array/ExtraArguments.h
    include/array/InteropDataBuffer.h
    include/array/NDArray.h
    include/array/NDArrayFactory.h
    include/array/NDArrayList.h
    include/array/PointerDeallocator.h
    include/array/PointerWrapper.h
    include/array/ResultSet.h
    include/array/ScalarOperandTypes.h
    include/array/ShapeDescriptor.h
    include/array/ShapeList.h
    include/array/SpaceType.h
    include/array/SparseType.h
    include/cnpy/cnpy.h
    include/exceptions/ErrorContextProbeGuard.h
    include/exceptions/backward.hpp
    include/execution/AffinityManager.h
    include/execution/ContextBuffers.h
    include/execution/Engine.h
    include/execution/EngineNames.h
    include/execution/ErrorReference.h
    include/execution/ExecutionMode.h
    include/execution/KernelStatusRecord.h
    include/execution/LaunchContext.h
    include/execution/OpIdentityKey.h
    include/execution/Threads.h
    include/execution/ThreadsHelper.h
    include/graph/CanonicalBindingLayout.h
    include/graph/Context.h
    include/graph/ContextPrototype.h
    include/graph/DspDiagnostics.h
    include/graph/DspDiagnosticsCore.h
    include/graph/DspSegmentOutputUtils.h
    include/graph/GraphBackend.h
    include/graph/GraphBackendCostModel.h
    include/graph/GraphCompilationPolicy.h
    include/graph/Intervals.h
    include/graph/LegacyOpTypeCodes.h
    include/graph/MlirContextSetup.h
    include/graph/NativeSlotValues.h
    include/graph/RandomGenerator.h
    include/graph/RandomGeneratorDeviceState.h
    include/graph/Stash.h
    include/graph/Variable.h
    include/graph/VariableSpace.h
    include/graph/VariableType.h
    include/graph/generated/array_generated.h
    include/graph/generated/node_generated.h
    include/graph/generated/properties_generated.h
    include/graph/generated/result_generated.h
    include/graph/generated/utils_generated.h
    include/graph/generated/variable_generated.h
    include/graph/reference/ReferenceKernelLane.h
    include/graph/reference/ReferenceLaneHarness.h
    include/graph/reference/ReferenceValue.h
    include/graph/vulkan/VulkanDeviceCaps.h
    include/graph/vulkan/VulkanF64Math.cpp
    include/graph/vulkan/VulkanIndexRangeProver.h
    include/graph/vulkan/VulkanLaneMetadata.h
    include/graph/vulkan/VulkanOpLowerings.cpp
    include/graph/vulkan/VulkanOpLowerings.h
    include/graph/vulkan/VulkanRowSchedule.h
    include/graph/vulkan/VulkanSoftFloat64.cpp
    include/graph/vulkan/VulkanSpirvLowering.cpp
    include/graph/vulkan/VulkanSpirvLowering.h
    include/helpers/AttentionForwardRoute.h
    include/helpers/ConstantShapeHelper.h
    include/helpers/ContentDigest.h
    include/helpers/DirectShapeTrie.h
    include/helpers/IntegerScalar.h
    include/helpers/ManualBatchedGemmAlpha.h
    include/helpers/ReshapeOrder.h
    include/helpers/ShapeBufferCreator.h
    include/helpers/ShapeBufferCreatorHelper.h
    include/helpers/ShapeBufferPlatformHelper.h
    include/helpers/ShapeBuilders.h
    include/helpers/ShapeUtils.h
    include/helpers/generic/StripedLocks.h
    include/helpers/helper_generator.h
    include/helpers/helper_hash.h
    include/helpers/helper_random.h
    include/helpers/logger.h
    include/helpers/shape.h
    include/helpers/unicode.h
    include/indexing/IndicesList.h
    include/indexing/NDIndex.h
    include/loops/ReduceType.h
    include/loops/legacy_ops.h
    include/loops/summarystatsreduce.h
    include/memory/ExternalWorkspace.h
    include/memory/MemoryCounter.h
    include/memory/MemoryType.h
    include/memory/MultiBackendWorkspace.h
    include/memory/Workspace.h
    include/ops/BroadcastBoolOpsTuple.h
    include/ops/BroadcastIntOpsTuple.h
    include/ops/BroadcastOpsTuple.h
    include/ops/InputType.h
    include/ops/declarable/DataTypeAdmission.h
    include/ops/declarable/InputRole.h
    include/ops/declarable/LegalizedOutputAdmission.h
    include/ops/declarable/OpDescriptor.h
    include/ops/declarable/OpTraitArity.h
    include/ops/declarable/OpTraits.h
    include/ops/declarable/helpers/activations.h
    include/ops/declarable/helpers/causal_conv1d.h
    include/ops/declarable/helpers/clip_bound_words.h
    include/ops/declarable/helpers/convolution_output_type.h
    include/ops/declarable/helpers/convolutions.h
    include/ops/declarable/helpers/dropout.h
    include/ops/declarable/helpers/einsum_semantics.h
    include/ops/declarable/helpers/fusedElementwiseChain.h
    include/ops/declarable/helpers/ggml_dequantize.h
    include/ops/declarable/helpers/ggml_qmatmul.h
    include/ops/declarable/helpers/helpers.h
    include/ops/declarable/helpers/image_resize.h
    include/ops/declarable/helpers/image_resize_semantics.h
    include/ops/declarable/helpers/kv_cache_quantize.h
    include/ops/declarable/helpers/matmul.h
    include/ops/declarable/helpers/per_token_quant.h
    include/ops/declarable/helpers/random.h
    include/ops/declarable/helpers/random_samplers.h
    include/ops/declarable/helpers/reproducible_math.h
    include/ops/declarable/helpers/resize_nearest_index.h
    include/ops/declarable/helpers/speculative_decoding.h
    include/ops/declarable/helpers/stridedSliceHelpers.h
    include/ops/declarable/helpers/symmetric_grid_bound.h
    include/ops/declarable/helpers/token_sample.h
    include/ops/declarable/helpers/token_sample_semantics.h
    include/ops/declarable/platform/miopen/miopenBridge.h
    include/ops/op_types.h
    include/system/BackendNamespace.h
    include/system/PointerValidation.h
    include/system/common.h
    include/system/config/DispatchEpoch.h
    include/system/config/RoutingPolicy.h
    include/system/enum_boilerplate.h
    include/system/env_functions.h
    include/system/op_boilerplate.h
    include/system/op_enums.h
    include/system/openmp_pragmas.h
    include/system/sd_export.h
    include/system/type_boiler_plate_expansions.h
    include/system/type_boilerplate.h
    include/system/type_instantiate_boilerplate.h
    include/types/bfloat16.h
    include/types/float16.h
    include/types/float4.h
    include/types/float8.h
    include/types/int16.h
    include/types/int8.h
    include/types/omp_reductions.h
    include/types/round_to_odd.h
    include/types/saturating_cast.h
    include/types/type_promote.h
    include/types/types.h
    include/types/types_impl.h
    include/types/u32.h
    include/types/u64.h
    include/types/uint16.h
    include/types/uint8.h
    include/types/utf8string.h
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
    vulkan/
    flatbuffers/
    cute/
    cutlass/
    arm_compute/
    openvino/
    mlx/
    android/
    oneapi/
    hip/
    sycl/
    cuda.h
    cuda_runtime.h
    cuda_runtime_api.h
    cuda_fp16.h
    cuda_bf16.h
    cuda_fp8.h
    curand.h
    cudnn.h
    cublas_v2.h
    omp.h
    musa_fp16.h
)

# Third-party trees copied INTO include/ at configure (so they resolve in-tree) that are treated as
# external: flatbuffers/ is placed by setup_flatbuffers (Dependencies.cmake:575-578, :735-750, :851-889).
set(SD_LOWERING_VENDORED_PREFIXES
    flatbuffers/
)

# Files whose literal HAS_<TYPE> tokens name the type-availability macros (config.h TYPE_DEFINES,
# per-target compile definitions, selective_rendering.h).
set(SD_LOWERING_TYPE_MACRO_SOURCES
    cmake/PostBuild.cmake
    cmake/TypeAvailability.cmake
    cmake/TypeValidation.cmake
)

# Generated or conditional-only headers that may stay unhashed, "<path>|<reason>". No ';' in a reason.
# Ratchet: an entry that is no longer reached, or that is also hashed, fails the check.
set(SD_LOWERING_UNHASHED_ALLOWLIST
    "<build>/include/config.h|generated from the hashed include/config.h.in. The check rejects any closure reference to its names other than the presence gates"
    "<build>/include/config_base.h|generated from the hashed include/config_base.h.in. Subset of config.h containing only flavor-invariant names already checked by the config contract"
    "<build>/include/system/selective_rendering.h|generated by the hashed cmake/SelectiveRenderingCore.cmake from the recorded SD_LOWERING_RECORDED_CMAKE_VARIABLES. The check proves the generator reads no other SD_ variable"
    "include/helpers/DebugHelper.h|reached only under SD_CUDA, never compiled into a lowering TU"
    "include/memory/cuda/CudaMemoryPool.h|reached only under SD_CUDA, never compiled into a lowering TU"
)

# Generated headers: names resolved into the build tree, not the source tree.
set(SD_LOWERING_GENERATED_HEADERS
    vulkan_lowering_abi.h
    config.h
    config_base.h
    system/selective_rendering.h
    build_stamp.h
)

# Config names (from include/config.h.in) the closure may reference anywhere: on every host that
# produces a Vulkan SPIR-V bundle both are 1, so they select WHETHER code lowers, never HOW.
set(SD_LOWERING_CONSTANT_GATES
    HAVE_VULKAN
    HAVE_MLIR
)

# (b'', pending ruling) Config names the closure may reference because their resolved VALUES are folded
# into the digest through LOWERING_CONFIG_FILE (sd_lowering_configure_consumer records every #cmakedefine01
# name listed here). Every HAS_<type> name read from SD_LOWERING_TYPE_MACRO_SOURCES is value-hashed as well
# (data-derived, no per-name line). Any other config name in the closure fails configure.
# The helper-availability names below are read by the include-closed rest of the hashed set (kernelspec
# lane elements/metadata of other engines, system/config, cblas.h, the Triton CPU headers): they vary per
# build configuration, so their values are recorded rather than assumed.
set(SD_LOWERING_VALUE_HASHED_NAMES
    SD_SELECTIVE_TYPES
    DEFAULT_ENGINE
    HAVE_CUTLASS
    HAVE_ONEDNN
    HAVE_ARMCOMPUTE
    HAVE_CUDNN
    HAVE_OPENBLAS
    HAVE_TRITON
    HAVE_TRITON_CPU
    HAVE_MLX
    HAVE_NNAPI
    HAVE_OPENVINO
)

# Generators of headers the closure reaches (selective_rendering.h). Hashed by content. Every ${SD_*}
# variable a generator reads and does not set itself must be in SD_LOWERING_RECORDED_CMAKE_VARIABLES,
# whose values LOWERING_CONFIG_FILE records, so the generated header is a function of hashed inputs.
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
# Generator reads that only gate message(...) output and cannot change the generated header, "<name>|<reason>".
# Reviewed edits only. Ratchet: an entry no generator reads fails the check.
set(SD_LOWERING_GENERATOR_MESSAGE_ONLY_VARIABLES
    "SD_ENABLE_DIAGNOSTICS|SelectiveRenderingCore.cmake srcore_generate_diagnostic_report gates only the selective_rendering_diagnostic_report.txt output"
)

# HAS_-prefixed names that belong to an external header, not to type availability, "<name>|<reason>".
# Reviewed edits only. Ratchet: an entry no closure file references fails the check.
set(SD_LOWERING_EXTERNAL_HAS_NAMES
    "HAS_SYMS|libbfd section flag from bfd.h, read by the backtrace code in exceptions/backward.hpp:1635"
)

# The one variable gate, admitted only as this exact disjunct (whitespace ignored), never negated.
set(SD_LOWERING_VARIABLE_GATE HAVE_LEVELZERO)
set(SD_LOWERING_VARIABLE_GATE_FORM
    "(defined(HAVE_VULKAN) && HAVE_VULKAN) || (defined(HAVE_LEVELZERO) && HAVE_LEVELZERO)")

# Check 6 (ADR-0192 section 2): directories the closure may not reach and the hashed set may not name. graph/dispatch
# holds the runtime bindings of the rows; the emitter cannot call what it cannot declare.
set(SD_LOWERING_FORBIDDEN_PREFIXES
    include/graph/dispatch/
)

# Check 7 (ADR-0192 section 4): identifiers the emitter directories may not name outside comments and literals,
# "<identifier>|<reason>". A fact emission reads from outside the carrier text is a runtime oracle: declared in
# graph/kernelspec/RuntimeOracles.h, evaluated in graph/dispatch, recorded on the emission oracle tape.
set(SD_LOWERING_FORBIDDEN_TOKENS
    "OpRegistrator|the op registry. Ask the op fact through graph/kernelspec/RuntimeOracles.h"
    "DeclarableOp|an op object. Ask the op fact through graph/kernelspec/RuntimeOracles.h"
    "calculateOutputShape|a native shape function. Ask the result shapes through graph/kernelspec/RuntimeOracles.h"
    "Environment|the process configuration. Ask the setting through graph/kernelspec/RuntimeOracles.h"
    "getenv|an environment variable. Ask it through graph/kernelspec/RuntimeOracles.h"
    "getLaunchDims|a configured launch width. Ask it through graph/kernelspec/RuntimeOracles.h"
    "LaunchDims|the launch-width table (execution/cuda/LaunchDims.h). Ask the width through graph/kernelspec/RuntimeOracles.h"
    "BlasHelper|BLAS delegation. Ask it through graph/kernelspec/RuntimeOracles.h"
)

# Reviewed edits only, "<path>|<identifier>|<reason>". Ratchet: an entry whose file no longer names the identifier fails.
set(SD_LOWERING_FORBIDDEN_TOKEN_EXEMPTIONS
    "include/math/platformmath.h|getenv|PRINT_IF_NECESSARY, compiled only under the SD_PRINT_MATH debug define, prints a stack trace when PRINT_MATH_FUNCTION_NAME names the traced function. Nothing it reads flows into a value or into emitted code"
)
