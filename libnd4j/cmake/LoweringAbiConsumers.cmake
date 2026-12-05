# cmake/LoweringAbiConsumers.cmake  (ADR-0115, INC-e19c86da9f8a)
#
# DATA ONLY. The one table of lowering-ABI consumers: every compiled-kernel cache whose key hashes
# PRE-lowering text (Vulkan: MLIR module text; Triton: TTIR text; Level Zero: emitted module text) and therefore
# needs a content hash of
# everything that maps that text to the stored binary. One engine (cmake/LoweringAbiSourceSet.cmake,
# cmake/CheckLoweringAbiClosure.cmake, cmake/GenerateLoweringAbi.cmake) serves every row; nothing in the
# engine names a consumer.
#
# The hash is PORTABLE by construction: it is computed from checked-in text and resolved build-time values,
# never from a machine-local file, path, build stamp or device. A kernel compiled on one PC is valid on any
# other PC with the same target arch built from the same lowering inputs.
#
# Row fields (SD_LOWERING_ABI_<consumer>_<FIELD>, read through sd_lowering_abi_field):
#   LABEL            human name used in configure messages ("<LABEL> lowering ABI closure check ...")
#   DATA_FILE        the consumer's hashed-set data file (neutral SD_LOWERING_* schema), relative to libnd4j/
#   FILE_STEM        build-tree names: <stem>_sources.txt, <stem>_config.txt, include/<stem>_abi.h
#   MACRO            generated macros <MACRO>_ABI (the identity) and <MACRO>_TOOLCHAIN (informational)
#   DIGEST_PREAMBLE  lines hashed before the config and the sources; a new value is a new identity
#   TOOLCHAIN_FILES  checked-in toolchain inputs that must be hashed (the closure check fails otherwise)
#   TOOLCHAIN_EXTRA  appended to the informational toolchain string after llvm=<pin>;patches=<sha256>

set(SD_LOWERING_ABI_CONSUMERS vulkan triton levelzero)

# ── vulkan: MLIR module text -> SPIR-V (VulkanSpirvDiskCache, ADR-0115 Tier 1) ───────────────────────
# The preamble is byte-identical to the pre-table generator's, so the Vulkan identity did not change when
# the engine became shared.
set(SD_LOWERING_ABI_vulkan_LABEL "Vulkan")
set(SD_LOWERING_ABI_vulkan_DATA_FILE "cmake/VulkanLoweringSources.cmake")
set(SD_LOWERING_ABI_vulkan_FILE_STEM "vulkan_lowering")
set(SD_LOWERING_ABI_vulkan_MACRO "LIBND4J_VULKAN_LOWERING")
set(SD_LOWERING_ABI_vulkan_DIGEST_PREAMBLE
    "vulkan-lowering-abi-v2"
    "loweringGates=HAVE_VULKAN:1,HAVE_MLIR:1"
    "scfZeroTripPatch=ON")
set(SD_LOWERING_ABI_vulkan_TOOLCHAIN_FILES
    cmake/ManagedLlvmPins.cmake
    cmake/patch_external_llvm_coexistence.cmake)
set(SD_LOWERING_ABI_vulkan_TOOLCHAIN_EXTRA ";scfZeroTripPatch=ON")

# ── triton: TTIR text -> PTX / HSACO (TritonGraphBackend disk cache) ─────────────────────────────────
# The Triton compiler identity (version or commit, recipe revisions, managed-LLVM patch flags) and the
# build-time CUDA toolkit version reach the digest as resolved values through the config file
# (MainBuildFlow.cmake, from setup_triton's SD_TRITON_TOOLCHAIN_IDENTITY global property).
set(SD_LOWERING_ABI_triton_LABEL "Triton")
set(SD_LOWERING_ABI_triton_DATA_FILE "cmake/TritonLoweringSources.cmake")
set(SD_LOWERING_ABI_triton_FILE_STEM "triton_lowering")
set(SD_LOWERING_ABI_triton_MACRO "LIBND4J_TRITON_LOWERING")
set(SD_LOWERING_ABI_triton_DIGEST_PREAMBLE
    "triton-lowering-abi-v1"
    "loweringGates=HAVE_TRITON:1")
set(SD_LOWERING_ABI_triton_TOOLCHAIN_FILES
    cmake/ManagedLlvmPins.cmake
    cmake/patch_external_llvm_coexistence.cmake
    cmake/patch_triton.cmake
    cmake/patch_triton_cpu.cmake)
set(SD_LOWERING_ABI_triton_TOOLCHAIN_EXTRA "")

# ── levelzero: emitted Level Zero module text -> SPIR-V words (LevelZeroSpirvDiskCache, ADR-0191 phase 2) ──────
# The key is taken after createLevelZeroOpLoweringPass, so this row hashes only what maps that emitted text to
# SPIR-V: the Level Zero pass sequence and the shared SPIR-V passes, on the same managed LLVM/MLIR as the Vulkan row.
set(SD_LOWERING_ABI_levelzero_LABEL "Level Zero")
set(SD_LOWERING_ABI_levelzero_DATA_FILE "cmake/LevelZeroLoweringSources.cmake")
set(SD_LOWERING_ABI_levelzero_FILE_STEM "levelzero_lowering")
set(SD_LOWERING_ABI_levelzero_MACRO "LIBND4J_LEVELZERO_LOWERING")
set(SD_LOWERING_ABI_levelzero_DIGEST_PREAMBLE
    "levelzero-lowering-abi-v1"
    "loweringGates=HAVE_LEVELZERO:1,HAVE_MLIR:1"
    "scfZeroTripPatch=ON")
set(SD_LOWERING_ABI_levelzero_TOOLCHAIN_FILES
    cmake/ManagedLlvmPins.cmake
    cmake/patch_external_llvm_coexistence.cmake)
set(SD_LOWERING_ABI_levelzero_TOOLCHAIN_EXTRA ";scfZeroTripPatch=ON")
