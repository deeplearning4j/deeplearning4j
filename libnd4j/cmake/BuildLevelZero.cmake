# cmake/BuildLevelZero.cmake
# Configures the Level Zero chip (nd4jlevelzero), mirroring the structure of
# cmake/BuildVulkan.cmake for the Vulkan chip.
#
# Unlike Vulkan, Level Zero is not a hermetic standalone device backend: it has
# no array/levelzero, execution/levelzero, memory/levelzero, legacy/levelzero,
# or loops/levelzero tree (no device-owned NativeOps ABI, DataBuffer, Workspace,
# or LaunchContext). Only the device/replay primitives under
# libnd4j/include/graph/levelzero/ exist (device profile, lane admission, replay
# handle, kernel producer, op lowerings). The Level Zero chip therefore reuses the CPU chip's
# host/eager source tree exactly the way the Hexagon/TPU/NNAPI chips already do
# (MainBuildFlow.cmake's shared `else()` EXEC/ARRAY/MEMORY/HELPERS/LEGACY/LOOPS
# assembly), plus the GPU-emitter Triton pipeline it shares with CUDA
# (graph/gpu/Triton*.cpp — TritonTargetDispatch.cpp already has a
# `defined(SD_LEVEL_ZERO)` module-load path), plus these five primitives. This
# file only verifies the chip-specific pieces; configure_cpu_linking()
# (MainBuildFlow.cmake) performs the actual LEVELZERO_LIBRARIES link once
# HAVE_LEVELZERO is set by setup_levelzero() (Dependencies.cmake).
#
# There is no per-backend op list, catalog row, or op emitter here — op
# coverage stays centralized in KernelSpec on every chip, including this one.

function(setup_levelzero_build)
    message(STATUS "=== LEVEL ZERO BUILD CONFIGURATION ===")

    if(NOT SD_LEVEL_ZERO)
        message(STATUS "Level Zero build not enabled (SD_LEVEL_ZERO=OFF)")
        return()
    endif()

    set(OBJECT_LIB_NAME "${SD_LIBRARY_NAME}_object")
    set(MAIN_LIB_NAME   "${SD_LIBRARY_NAME}")

    if(NOT TARGET ${OBJECT_LIB_NAME})
        message(FATAL_ERROR "Expected target '${OBJECT_LIB_NAME}' not found. "
                            "MainBuildFlow.cmake must be included before BuildLevelZero.cmake.")
    endif()

    # Verify the Level Zero device/replay primitives are part of the object
    # target (MainBuildFlow.cmake's GRAPH_SOURCES keeps graph/levelzero/*.cpp
    # only for this chip).
    get_target_property(_levelzero_obj_sources ${OBJECT_LIB_NAME} SOURCES)
    # VulkanSoftFloat64.cpp / VulkanF64Math.cpp are the SPIR-V pipeline's shared f64 legalization (the exact soft
    # binary64 pass over graph/kernelspec/SoftFloat64.h and the f64 math expansion) that LevelZeroKernelProducer.cpp
    # runs for a tier without hardware binary64 (ADR-0184, FP64_SOFT_EXACT); MainBuildFlow.cmake keeps them in this
    # chip's object library when it drops the rest of graph/vulkan.
    # LevelZeroLaneAdmission.cpp measures and registers the devices the replay lane runs on, and the
    # capability matrix (GraphReplayFactory.cpp) reads its verdict, so the chip cannot link without it.
    set(_levelzero_required_sources
        LevelZeroDeviceProfile.cpp
        LevelZeroLaneAdmission.cpp
        LevelZeroReplayHandle.cpp
        LevelZeroKernelProducer.cpp
        LevelZeroOpLowerings.cpp
        VulkanSoftFloat64.cpp
        VulkanF64Math.cpp)
    foreach(_levelzero_required_source IN LISTS _levelzero_required_sources)
        string(FIND "${_levelzero_obj_sources}" "${_levelzero_required_source}" _levelzero_src_idx)
        if(_levelzero_src_idx EQUAL -1)
            message(FATAL_ERROR
                "Required Level Zero device-primitive source '${_levelzero_required_source}' is "
                "missing from target '${OBJECT_LIB_NAME}'. The SD_LEVEL_ZERO source boundary in "
                "MainBuildFlow.cmake is incomplete.")
        endif()
    endforeach()

    if(NOT HAVE_LEVELZERO)
        message(FATAL_ERROR
            "SD_LEVEL_ZERO chip build requires HAVE_LEVELZERO; setup_levelzero() "
            "(Dependencies.cmake) did not resolve the ze_loader dependency.")
    endif()

    # The chip's KernelSpec producer (LevelZeroOpLowerings.cpp /
    # LevelZeroKernelProducer.cpp: SpirvSimtLane<KERNEL> -> SPIR-V ->
    # zeModuleCreate) is compiled only under HAVE_MLIR. Without it the chip
    # would ship a device profile and replay handle with no producer behind
    # them, so fail closed here, as BuildTPU.cmake does for StableHLO.
    if(NOT HAVE_MLIR)
        message(FATAL_ERROR
            "SD_LEVEL_ZERO chip build requires HAVE_MLIR (HELPERS_mlir=ON, Maven -Dlibnd4j.mlir=ON): "
            "the Level Zero KernelSpec producer lowers through MLIR's SPIR-V dialect.")
    endif()

    # ADR-0191 phase 2: LevelZeroSpirvDiskCache records the "levelzero" lowering-ABI digest in every .meta and
    # requires it on load. The hashed set is the levelzero row of cmake/LoweringAbiConsumers.cmake
    # (cmake/LevelZeroLoweringSources.cmake), wired by the one shared engine the Vulkan and Triton rows use; its
    # configure-time closure check fails configure when the set misses a file the lowering includes.
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/LoweringAbiSourceSet.cmake")
    sd_lowering_configure_consumer(levelzero "${OBJECT_LIB_NAME}" "${MAIN_LIB_NAME}" "")

    # DEFAULT_ENGINE / SD_LEVEL_ZERO are already set at directory scope by
    # CMakeLists.txt; repeat them as PUBLIC target definitions on the object
    # library too, matching the Vulkan chip convention, since
    # ${MAIN_LIB_NAME}'s own PUBLIC definitions never reach sources already
    # compiled into ${OBJECT_LIB_NAME}.
    target_compile_definitions(${OBJECT_LIB_NAME} PUBLIC
        SD_LEVEL_ZERO=1
        DEFAULT_ENGINE=samediff::ENGINE_ZLUDA_INTEL
    )
    target_compile_definitions(${MAIN_LIB_NAME} PUBLIC
        SD_LEVEL_ZERO=1
    )

    message(STATUS "Level Zero build configured:")
    message(STATUS "   Library name: ${MAIN_LIB_NAME}")
    message(STATUS "   Host/eager tree: reused from the CPU chip (legacy/cpu, array/cpu, execution/cpu, ...)")
    message(STATUS "   Device/replay primitives: graph/levelzero/* (Level Zero chip only)")
    message(STATUS "   Loader linkage: performed by configure_cpu_linking() via LEVELZERO_LIBRARIES")
    message(STATUS "=== LEVEL ZERO BUILD CONFIGURATION COMPLETE ===")
endfunction()
