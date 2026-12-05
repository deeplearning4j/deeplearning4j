# cmake/ManagedLlvmPins.cmake  (INC-e19c86da9f8a, ruling (d), 2026-11-17)
#
# DATA ONLY. The single definition site of the managed LLVM/MLIR commit pins. Dependencies.cmake
# (setup_triton) takes TRITON_LLVM_COMMIT from here, and every lowering-ABI fingerprint (the vulkan and
# triton rows of cmake/LoweringAbiConsumers.cmake) hashes this file by content, so an MLIR-free runtime
# reproduces the digest from checked-in text alone. CheckLoweringAbiClosure.cmake fails configure if
# either pin is empty or not a 40-hex commit, or if any other cmake file spells a pin.

# GPU Triton v3.6.0, the Vulkan SPIR-V lowering, the TPU MLIR consumer and every other non-CPU consumer.
set(SD_MANAGED_LLVM_COMMIT_GPU "f6ded0be897e2878612dd903f7e8bb85448269e5")

# triton-cpu pins its own LLVM commit (CPU_COMPILER consumer).
set(SD_MANAGED_LLVM_COMMIT_CPU "20902f0b721ba6cf2fb134362d27144bd8584d53")
