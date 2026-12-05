# ADR 0193: Intel Triton lane on the Level Zero chip

## Status

Accepted (2026-11-24). Amends ADR-0160 (Level Zero SPIR-V kernel-flavor producer) and ADR-0191 (one artifact layer).

## Context

ADR-0160 builds the Level Zero chip as `-DSD_CPU=ON -DSD_LEVEL_ZERO=ON` and says it reuses "the CUDA chip's
GPU_EMITTER Triton consumer kind". Reading the tree showed that nothing on the chip uses that Triton build:

1. Upstream Triton 3.6.0 has no Intel backend (`third_party/intel`), so the chip could not even configure (the first
   levelzero native build failed at `add_subdirectory(third_party/intel)`).
2. `tritonLowerToBinary` (`TritonLowering.cpp`) has no Intel TTGIR -> LLVM -> SPIR-V lowering: the INTEL case logs
   "not yet integrated". Its Phase 6 asks LLVM for a `spir64` TargetMachine, which the managed LLVM does not build.
3. The Triton graph backend is unreachable on the chip. `compileSegment`, `executeSegment` and the launch path live in
   `TritonGraphBackend_compile.cu`, `_execute.cu` and `_kernel.cu`. Those are compiled only by the CUDA chip, and the
   "Triton GPU" catalog entry (`NativeDynamicShapePlan_segments.cpp`) is `#if defined(SD_CUDA)`. On the chip
   `dspGetTritonBackend()` returns nullptr.
4. The chip has no device-memory model for arrays. It runs the CPU tree, whose `DataBuffer::setSpecial`,
   `allocateSpecial` and `syncToSpecial` are no-ops, so `special()` is nullptr for every array.
   `LevelZeroReplayHandle::recordSlotProgram` nevertheless binds `special()` as kernel operand addresses, unguarded,
   and the lane copies no external input to the device and no output back. Its tests run only admission and compile
   against canonical profiles: there is no Intel device on the development host.
5. Three components each open their own Level Zero driver/context/device/queue: `LevelZeroReplayHandle::initDevice`
   (one per handle), `TritonTargetDispatch::loadModule` (a context per load, never destroyed) and the detection probe.
   TritonTargetDispatch also always takes the first device, never the requested ordinal.
6. The Triton kernel cache record treats every binary as NUL-terminated text: `binaryFromEntry` appends a NUL only when
   the last byte is not 0 and then drops one byte. SPIR-V ends with an `OpFunctionEnd` word whose last byte is 0x00,
   so a cached SPIR-V module (and any AMD HSACO ending in 0x00) loads one byte short. The record also has no
   threads-per-warp, which an Intel launch needs to size its work-group.

## Decision

Build a real Intel Triton lane on the Level Zero chip, with one Level Zero device runtime shared by every lane on it.

### 1. Compiler package

- The Intel-codegen GPU_EMITTER consumer builds `intel/intel-xpu-backend-for-triton` at tag v3.6.0. Its
  `cmake/llvm-hash.txt` is `SD_MANAGED_LLVM_COMMIT_GPU`, so the managed LLVM is shared and no pin is added
  (`CheckLoweringAbiClosure` check 2 is unchanged). `TRITON_VERSION` is `xpu-3.6.0`, which keeps the source dir,
  dependency-cache key, smart-ccache shape key and toolchain identity apart from upstream 3.6.0.
- `patch_triton.cmake` Part 7b gates the fork's `TritonXPU` Python plugin on `TRITON_BUILD_PYTHON_MODULE` (upstream
  gates nvidia/amd the same way) and drops `third_party/intel/bin`.
- The fork's Intel backend FetchContent-clones SPIRV-LLVM-Translator at the commit pinned in its
  `spirv-llvm-translator.conf`. `install_triton.cmake` installs the resulting `libLLVMSPIRVLib.a` next to
  `libtriton.a`, and the Triton interface links it when the Intel backend is built. Installed Intel headers include
  each other as `intel/include/...` and `third_party/intel/include/...`; both roots are mirrored onto the install
  include directory, as the NVIDIA and AMD roots already are.

### 2. Lowering (`tritonLowerToBinary`, target INTEL)

The pass order is the fork's `third_party/intel/backend/compiler.py` (make_ttir / make_ttgir / make_llir / make_spv):

- Device facts first: `TritonAnnotateModule` with the measured device's minimum sub-group size and the requested
  threads-per-warp, then the module's own `ttg.threads-per-warp` is read back and used for the TTGIR conversion
  (target `"xpu"`). Facts Level Zero core does not report (2D block IO, DPAS, bf16 conversion instructions, 16-bit
  atomics) are annotated false; nothing is synthesized from a device name. Claiming them later needs a measured
  source (the `ze_intel_gpu.h` experimental properties).
- TTGIR: the Intel coalesce / remove-layout-conversions / accelerate-matmul / materialize-block-pointer /
  optimize-dot-operands / pipeline / reduce-data-duplication passes in the fork's order, plus
  `arith-emulate-unsupported-floats` for bf16.
- LLVM dialect: scf-to-cf, index-to-llvm, Intel allocate-shared-memory, global-scratch allocation,
  `convert-triton-intel-gpu-to-llvm`, `convert-tritongen-to-llvm`, rewrite-stack-ptr, arith-to-llvm.
- LLVM IR: TritonGEN's LLVM IR translation is registered with the module's context; the module gets the
  `spir64-unknown-unknown` triple and the fork's data layout. Contraction follows the lane's registered FMA policy, as
  on every target.
- SPIR-V: `triton::translateLLVMIRToSPIRV`. Phase 6 no longer asks LLVM for an Intel TargetMachine.
- The binary record carries `threadsPerWarp`; the launch work-group is `numWarps * threadsPerWarp`.
- Every device fact the lowering reads is a keyed `TritonLoweringOptions` field, mixed into the kernel cache key.
- Library math (`tt.extern_elementwise`) stays rejected on Intel at admission (`TritonTargetTraits::externMathPrefix`
  is empty there), exactly as today; those ops remain native ordered ranges.

### 3. One Level Zero device runtime (`graph/levelzero/LevelZeroDeviceRuntime`)

- One process-wide driver, context, device list and in-order command queue per device ordinal, created once.
  `LevelZeroReplayHandle`, `LevelZeroKernelProducer` and `TritonTargetDispatch` use it; none creates its own context.
  TritonTargetDispatch resolves the requested ordinal instead of device 0.
- Device mirrors for CPU-tree arrays: the runtime owns a device allocation per host buffer it is asked to expose,
  keyed by the host `DataBuffer`, sized to the buffer, reused across replays and released with the buffer's lane.
  Coherence is bracketed at the lane boundary only (the prepare/register model): before a recorded program's
  kernels the lane appends the H2D copies of the operands it reads, after them the D2H copies of the operands it
  writes, in the same command list, so a replay is one submission. No helper syncs on its own.
- A null device address is never bound: recording fails with a named reason (markFailed + throw), never a kernel
  argument of 0.
- Zero-copy (shared-system USM where `ze_device_memory_access_properties_t` reports it, or host-pointer import) is a
  later, capability-gated fast path over the same mirror interface.

### 4. The Triton backend on the chip

- **Registration.** The Triton graph backend is registered on `SD_LEVEL_ZERO` as it is on `SD_CUDA`: the catalog
  entry "Triton GPU" (`NativeDynamicShapePlan_segments.cpp`). `dspGetTritonBackend()` / `dspTritonClearFailedCache()`
  are real functions on the chip (`graph/levelzero/TritonGraphBackend_levelzero.cpp`), not the host stubs.
- **Compile.** Both chips compile `TritonGraphBackend_compile.cu` as C++. The chip-specific parts sit behind the
  planner seam (`GpuTritonPlanningTarget`): device resolution, operand storage pointers and runtime-state admission.
  On Level Zero:
  - the ordinal is validated against the runtime's device list;
  - storage is the host buffer;
  - RUNTIME_STATE resolves its descriptor through `kernelspec::randomBindingWords`, as CUDA does.

  The NVIDIA-only steps (artifact evidence, `cudaSetDevice`, the consolidated argument table) stay `#if SD_CUDA`. On
  Level Zero the segment's workspace is allocated on its device once compiled:
  - stage scratch;
  - each indirect kernel's argument table, as device memory plus a USM host staging copy;
  - Triton's global scratch, sized for the stage grid.

  The workspace is freed with the cache entry.
- **Execute: one implementation per chip.** CUDA keeps `TritonGraphBackend_execute.cu` / `_kernel.cu`. Level Zero has
  `TritonGraphBackend_levelzero.cpp`. Device-free pieces are shared, so the chips cannot drift:
  - the alias plan (`TritonAliasPlanning.h`);
  - the post-gap output revalidation (`TritonGapOutputs.h`, taking a chip-specific drain);
  - the cache-failure and accounting members (`TritonGraphBackend.cpp`).
- **Synchronous windows.** The chip runs the CPU tree: arrays are host memory, native gaps run on the host and
  nothing is captured. A segment executes as windows, each a maximal run of compiled sub-kernels with no native gap
  between them, and each window is one command list on the backend's per-device queue:
  - every array operand is mirrored once (`LevelZeroBufferMirrors`) and uploaded;
  - the launches follow in plan order with a barrier between each (argument-table copy, alias seeds, kernel, alias
    copybacks);
  - every written range is downloaded at the end;
  - the list is executed and synchronized before the next native gap runs, so a gap always reads the window's
    results.

  Native gaps run through the plan's `NativeSlotExecutor`, which the chip installs as the ordered-range executor. The
  post-gap revalidation needs no drain because the gap already ran on the host.
- **Runtime state.** RUNTIME_STATE words are staged on the host (`kernelspec::RuntimeStateStaging`) once per
  dispatch and execution, so every stage of a dispatch reads the same words and the generator advances once, as on
  CUDA. The words upload with the window, and the staging is committed only after that window completes, so a later
  native gap or window sees the advanced generator.
- **Data-dependent extents (ADR-0144).** Grow / launch / shrink. The count reader copies the published total from
  stage scratch with one synchronous readback.
- **Launch.** On Intel, launch binds arguments with `zeKernelSetArgumentValue` and sets the group size from the
  binary's `numWarps * threadsPerWarp`. The local-memory argument is appended when the kernel uses shared memory.
- **CUDA is unchanged.** The CUDA chip's behavior does not change.

### 5. Kernel cache record

- The record stores the binary's exact byte length (`binaryBytes`). A load uses it and never infers the length from a
  trailing NUL; a NUL is still appended past the end for the PTX text consumer. An entry without `binaryBytes` is a
  miss for non-text targets.
- The record stores `threadsPerWarp`. An Intel entry without it is a miss.

## Verification

The development host has no Intel GPU. Each unit is verified by the levelzero native build (and by CUDA, Vulkan and
CPU builds for the shared files), plus the existing host-only LZ tests (KernelLaneCoverageTest,
DeviceTypeLegalizationTest). Execution parity tests for the Intel lane are written in `platform-tests`; they run on an
Intel device and are gated on the device being present, never on a weakened assertion.

## Consequences

- The levelzero build compiles Triton (the fork plus SPIRV-LLVM-Translator) and now has a consumer for it.
- ADR-0160's claim that the chip reuses the GPU_EMITTER Triton consumer is now true at runtime.
- The existing LZ replay lane stops binding null operand addresses and produces host-visible results.
