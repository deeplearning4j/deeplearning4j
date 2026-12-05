# cmake/LevelZeroConfiguration.cmake
# Configuration checks for the Level Zero chip build (SD_LEVEL_ZERO,
# libnd4jlevelzero), mirroring cmake/VulkanConfiguration.cmake for the Vulkan
# chip's structure. Unlike Vulkan, Level Zero reuses the CPU chip's host/eager
# source tree (see BuildLevelZero.cmake) plus the GPU-emitter Triton pipeline
# it shares with CUDA; this file only verifies the ze_loader dependency and
# the Level Zero-specific device/replay primitives.
#
# Dependency discovery and bootstrap live in Dependencies.cmake's
# setup_levelzero(): it bootstraps level_zero/ze_api.h (auto-downloading the
# pinned oneAPI Level Zero release when absent, dep-cache aware) and builds the
# ze_loader library via ExternalProject_Add, then sets HAVE_LEVELZERO /
# LEVELZERO_LIBRARIES. MainBuildFlow.cmake calls setup_levelzero() only for
# SD_LEVEL_ZERO. By the time this file is included, the chip's dependency
# discovery has completed. CPU, CUDA, and Vulkan builds never probe,
# bootstrap, compile, or link Level Zero here.

function(verify_levelzero_chip_requirements)
    message(STATUS "=== LEVEL ZERO CHIP REQUIREMENTS ===")

    if(NOT LIBND4J_ENABLE_LEVELZERO)
        message(FATAL_ERROR
            "SD_LEVEL_ZERO chip build requested but LIBND4J_ENABLE_LEVELZERO=OFF. "
            "Remove -DLIBND4J_ENABLE_LEVELZERO=OFF — the Level Zero chip build "
            "requires the Level Zero compute backend.")
    endif()

    if(NOT HAVE_LEVELZERO)
        message(FATAL_ERROR
            "SD_LEVEL_ZERO chip build requested but Level Zero was not found.\n"
            "The Level Zero headers bootstrap automatically, so this almost "
            "always means the ze_loader build failed. See the Dependencies.cmake "
            "setup_levelzero() log above for the download/build error.")
    endif()

    if(NOT DEFINED LEVELZERO_LIBRARIES OR NOT LEVELZERO_LIBRARIES)
        message(FATAL_ERROR
            "HAVE_LEVELZERO is set but LEVELZERO_LIBRARIES is empty — stale CMake "
            "cache? Delete the configured build directory ('${CMAKE_BINARY_DIR}') "
            "and reconfigure.")
    endif()

    message(STATUS "  Level Zero loader:  resolved via setup_levelzero() (HAVE_LEVELZERO=${HAVE_LEVELZERO})")
    message(STATUS "  Replay:              graph/levelzero/LevelZeroReplayHandle (KERNEL-flavor SPIR-V via MLIR)")
    message(STATUS "  Host/eager tree:     reused from the CPU chip, not reimplemented")
    message(STATUS "=== LEVEL ZERO CHIP REQUIREMENTS OK ===")
endfunction()

function(debug_levelzero_configuration)
    message(STATUS "=== Level Zero Configuration ===")
    message(STATUS "  HAVE_LEVELZERO:       ${HAVE_LEVELZERO}")
    message(STATUS "  LEVELZERO_LIBRARIES:  ${LEVELZERO_LIBRARIES}")
    message(STATUS "================================")
endfunction()
