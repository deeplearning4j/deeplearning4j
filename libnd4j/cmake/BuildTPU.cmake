# Configures the existing libnd4jtpu targets.
#
# MainBuildFlow owns source collection and already includes graph/tpu/*.cpp once.
# Eager operations run on PJRT through TpuEagerExecutor:
#   - custom ops through DeclarableOp::execute()'s SD_TPU branch, by descriptor hash;
#   - legacy ops through the legacy exec* JNI entries, which the TPU source set
#     takes from legacy/tpu/NativeOps_execution.cpp in place of the host one, by
#     their (family, opNum) tuple.
# Both use the same StableHLO lowering of the shared KernelSpec/KernelExpr lane as
# DSP segments (TpuGraphBackend/PjrtClientManager). There is no second PJRT
# client/cache and no backend-local operation catalog. The host NativeOpExecutioner
# stays the math engine behind NDArray internals.

function(setup_tpu_build)
    if(NOT SD_TPU)
        return()
    endif()

    if(NOT HAVE_PJRT OR NOT PJRT_INCLUDE_DIR)
        message(FATAL_ERROR
            "TPU target creation requires setup_pjrt_paths() before MainBuildFlow")
    endif()

    set(_OBJECT_TARGET "${SD_LIBRARY_NAME}_object")
    set(_SHARED_TARGET "${SD_LIBRARY_NAME}")
    if(NOT TARGET ${_OBJECT_TARGET} OR NOT TARGET ${_SHARED_TARGET})
        message(FATAL_ERROR
            "Expected TPU targets '${_OBJECT_TARGET}' and '${_SHARED_TARGET}'")
    endif()

    target_compile_definitions(${_OBJECT_TARGET} PUBLIC
        SD_TPU=1
        HAVE_PJRT=1
        __TPUBLAS__=true
        DEFAULT_ENGINE=samediff::ENGINE_TPU)
    target_compile_definitions(${_SHARED_TARGET} PUBLIC
        SD_TPU=1
        HAVE_PJRT=1
        DEFAULT_ENGINE=samediff::ENGINE_TPU)

    target_include_directories(${_OBJECT_TARGET} PUBLIC ${PJRT_INCLUDE_DIR})
    target_link_libraries(${_SHARED_TARGET} PUBLIC ${CMAKE_DL_LIBS})

    # The same project-managed MLIR/LLVM package configure_cpu_linking() (and
    # Vulkan's MLIR::SPIRV wiring in MainBuildFlow.cmake) already link, gated
    # on the same global HAVE_MLIR/MLIR/MLIR_INCLUDE_DIRS setup_triton()
    # resolves once for the whole configure. StableHloGraphLowering.cpp parses
    # and verifies its own generated module text through a real
    # mlir::MLIRContext (func/builtin dialects) rather than taking PJRT's
    # eventual accept/reject as the only check, so SD_TPU needs the same
    # bootstrap every other MLIR consumer gets -- never a TPU-local copy of
    # the package-selection logic.
    if(HAVE_MLIR AND DEFINED MLIR)
        target_include_directories(${_OBJECT_TARGET} BEFORE PUBLIC ${MLIR_INCLUDE_DIRS})
        target_link_libraries(${_OBJECT_TARGET} PUBLIC ${MLIR})
        target_compile_definitions(${_OBJECT_TARGET} PUBLIC HAVE_MLIR=1)
        target_link_libraries(${_SHARED_TARGET} PUBLIC ${MLIR})
        target_compile_definitions(${_SHARED_TARGET} PUBLIC HAVE_MLIR=1)
        message(STATUS "🔗 TPU: linking the selected MLIR package for local StableHLO verification")
    else()
        message(FATAL_ERROR
            "SD_TPU requires HAVE_MLIR (HELPERS_mlir=ON): StableHloGraphLowering.cpp's "
            "mlir::verify() verifier has no way to parse/verify the generated StableHLO "
            "module without it, and this build must not silently skip verification")
    endif()

    message(STATUS "TPU target configured: ${_SHARED_TARGET}")
    message(STATUS "  PJRT header: ${PJRT_INCLUDE_DIR}/pjrt_c_api.h")
    message(STATUS "  PJRT plugin: runtime-loaded")
    message(STATUS "  TPU graph runtime: TpuGraphBackend + PjrtClientManager")
endfunction()
