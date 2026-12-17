# cmake/LevelZeroLoweringSources.cmake  (ADR-0191 phase 2, ADR-0115)
#
# DATA ONLY. The hashed set of the "levelzero" row of cmake/LoweringAbiConsumers.cmake: everything that maps the
# EMITTED Level Zero module text (the output of createLevelZeroOpLoweringPass, which LevelZeroKernelProducer.cpp
# hashes into the levelzero_spirv key) to the SPIR-V words LevelZeroSpirvDiskCache stores
# (levelZeroLowerEmittedToSpirv, LevelZeroSpirvLowering.cpp). The key is taken AFTER emission, so the emitter is
# hashed by the key itself, not by this set; the KernelSpec directory is still globbed because the pass TUs below
# include it (the set must be include-closed, CheckLoweringAbiClosure.cmake check 3).
#
# Every SD_LOWERING_* list this file does not set is the Vulkan row's (the include below): both rows run the one
# shared SPIR-V pass pipeline, so they share its globbed directories, include roots, external and vendored
# prefixes, type-macro sources, allowlist, value-hashed names and generator inputs. The lists set here are the
# ones that differ: the roots (the Level Zero chip compiles only VulkanF64Math.cpp and VulkanSoftFloat64.cpp
# from graph/vulkan, MainBuildFlow.cmake), the closure-exact explicit files, the generated header and the gates.
# Regenerate SD_LOWERING_FILES with the lowering_files_audit script (consumer levelzero).

include("${CMAKE_CURRENT_LIST_DIR}/VulkanLoweringSources.cmake")

# The post-emission lowering: the Level Zero pass sequence and the shared passes it runs.
set(SD_LOWERING_ROOTS
    include/graph/levelzero/LevelZeroSpirvLowering.cpp
    include/graph/levelzero/LevelZeroSpirvLowering.h
    include/graph/vulkan/VulkanF64Math.cpp
    include/graph/vulkan/VulkanSoftFloat64.cpp
    include/graph/vulkan/VulkanOpLowerings.h
    include/mlir/passes/BFloat16Storage.h
    include/graph/kernelspec/impl/MlirFloatWiden.cpp
    include/graph/kernelspec/impl/MlirHalfWiden.cpp
    include/graph/kernelspec/impl/SpirvPassPipeline.cpp
)

# Explicit files: the toolchain identity inputs and the config template, then the roots and every closure
# member outside the globbed directories (lowering_files_audit levelzero --apply).
set(SD_LOWERING_FILES
    cmake/ManagedLlvmPins.cmake
    cmake/patch_external_llvm_coexistence.cmake
    cmake/SelectiveRenderingCore.cmake
    cmake/TypeAvailability.cmake
    include/config.h.in
    include/config_base.h.in
    include/graph/levelzero/LevelZeroSpirvLowering.cpp
    include/graph/levelzero/LevelZeroSpirvLowering.h
    include/graph/vulkan/VulkanF64Math.cpp
    include/graph/vulkan/VulkanSoftFloat64.cpp
    include/graph/vulkan/VulkanOpLowerings.h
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
    include/array/SpaceType.h
    include/array/SparseType.h
    include/cnpy/cnpy.h
    include/exceptions/ErrorContextProbeGuard.h
    include/exceptions/backward.hpp
    include/execution/AffinityManager.h
    include/execution/ContextBuffers.h
    include/execution/Engine.h
    include/execution/ErrorReference.h
    include/execution/ExecutionMode.h
    include/execution/LaunchContext.h
    include/execution/OpIdentityKey.h
    include/execution/Threads.h
    include/execution/ThreadsHelper.h
    include/graph/Context.h
    include/graph/ContextPrototype.h
    include/graph/DspDiagnostics.h
    include/graph/DspDiagnosticsCore.h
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
    include/graph/vulkan/VulkanIndexRangeProver.h
    include/helpers/AttentionForwardRoute.h
    include/helpers/ConstantShapeHelper.h
    include/helpers/ContentDigest.h
    include/helpers/DirectShapeTrie.h
    include/helpers/ManualBatchedGemmAlpha.h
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
    include/ops/declarable/OpDescriptor.h
    include/ops/declarable/OpTraitArity.h
    include/ops/declarable/OpTraits.h
    include/ops/declarable/helpers/activations.h
    include/ops/declarable/helpers/causal_conv1d.h
    include/ops/declarable/helpers/convolutions.h
    include/ops/declarable/helpers/dropout.h
    include/ops/declarable/helpers/einsum_semantics.h
    include/ops/declarable/helpers/fusedElementwiseChain.h
    include/ops/declarable/helpers/ggml_dequantize.h
    include/ops/declarable/helpers/ggml_qmatmul.h
    include/ops/declarable/helpers/helpers.h
    include/ops/declarable/helpers/image_resize.h
    include/ops/declarable/helpers/image_resize_semantics.h
    include/ops/declarable/helpers/matmul.h
    include/ops/declarable/helpers/random.h
    include/ops/declarable/helpers/random_samplers.h
    include/ops/declarable/helpers/reproducible_math.h
    include/ops/declarable/helpers/resize_nearest_index.h
    include/ops/declarable/helpers/speculative_decoding.h
    include/ops/declarable/helpers/stridedSliceHelpers.h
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

set(SD_LOWERING_GENERATED_HEADERS
    levelzero_lowering_abi.h
    config.h
    config_base.h
    system/selective_rendering.h
    build_stamp.h
)

# On every host that produces a Level Zero SPIR-V bundle both are 1 (BuildLevelZero.cmake fails configure
# without HAVE_MLIR), so they select WHETHER code lowers, never HOW.
set(SD_LOWERING_CONSTANT_GATES
    HAVE_LEVELZERO
    HAVE_MLIR
)

# No variable gate. HAVE_VULKAN and HAVE_LEVELZERO are compile definitions, not include/config.h.in names, and the
# chips are exclusive (Options.cmake sd_validate_primary_backend_selection rejects SD_VULKAN with SD_LEVEL_ZERO),
# so on a Level Zero build HAVE_VULKAN is constant 0 and HAVE_LEVELZERO constant 1.
set(SD_LOWERING_VARIABLE_GATE "")
set(SD_LOWERING_VARIABLE_GATE_FORM "")
