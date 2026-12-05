/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_TRITON_TARGET_DISPATCH_H
#define LIBND4J_TRITON_TARGET_DISPATCH_H

#include <config.h>

#if HAVE_TRITON

#include <system/common.h>

#include <cstddef>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * GPU target type detected at runtime.
 */
enum class TritonGpuTarget {
  NVIDIA,   // CUDA / PTX
  AMD,      // ROCm / AMDGCN
  INTEL,    // Level Zero / SPIR-V
  UNKNOWN,
  // Host CPU, lowered through triton-cpu (HAVE_TRITON_CPU) instead of a GPU
  // ISA: no cuModule/hipModule/zeModule binary, no driver launch -- the CPU
  // target's compile/JIT/launch path is TritonCpuTarget, not
  // TritonTargetDispatch::compile/loadModule/launchKernel below. Appended
  // after UNKNOWN so every existing NVIDIA/AMD/INTEL/UNKNOWN integer value
  // is unchanged for any call site that depends on it.
  CPU
};

/**
 * What the Intel lowering reads from the device (ADR-0193 section 2): the inputs of the Intel XPU Triton fork's
 * annotate_module and validate_options (third_party/intel/backend/compiler.py), measured through Level Zero
 * (TritonTargetDispatch::intelDeviceFacts) and never inferred from a device name. Every field changes the emitted
 * SPIR-V, so all of them are keyed (cacheKey, mixed through TritonTargetTraits::loweringDeviceKey).
 */
struct TritonIntelDeviceFacts {
  // ze_device_compute_properties_t::subGroupSizes, as the driver lists them.
  std::vector<int> subgroupSizes;
  // ze_device_compute_properties_t::maxNumSubGroups: the most subgroups one work-group holds, the numWarps ceiling.
  int maxSubgroupsPerGroup = 0;
  // The subgroup size the module is annotated with: 32 when the device offers it (the fork's warp_size default),
  // otherwise the widest it offers. annotate_module may still settle on another offered size.
  int threadsPerWarp = 0;
  // cl_intel_subgroup_2d_block_io, cl_intel_subgroup_matrix_multiply_accumulate, cl_intel_bfloat16_conversions and
  // 16-bit atomics: OpenCL extension facts Level Zero core does not report. Each only selects a faster lowering
  // (2D block loads, DPAS dots, native bf16 conversions, 16-bit atomics); false keeps the generic one.
  bool subgroup2DBlockIO = false;
  bool subgroupMatrixMultiplyAccumulate = false;
  bool bfloat16Conversions = false;
  bool atomics16Bit = false;

  // The facts of a device that reports `sizes` and `maxSubgroups` (zeDeviceGetComputeProperties). Pure.
  static TritonIntelDeviceFacts fromReported(const std::vector<int>& sizes, int maxSubgroups) {
    TritonIntelDeviceFacts facts;
    for (int size : sizes) {
      if (size > 0) facts.subgroupSizes.push_back(size);
    }
    facts.maxSubgroupsPerGroup = maxSubgroups > 0 ? maxSubgroups : 0;
    for (int size : facts.subgroupSizes) {
      if (size == 32) {
        facts.threadsPerWarp = 32;
        break;
      }
      if (size > facts.threadsPerWarp) facts.threadsPerWarp = size;
    }
    return facts;
  }

  bool measured() const { return !subgroupSizes.empty() && maxSubgroupsPerGroup > 0 && threadsPerWarp > 0; }

  bool offersSubgroupSize(int size) const {
    for (int offered : subgroupSizes) {
      if (offered == size) return true;
    }
    return false;
  }

  int minSubgroupSize() const {
    int smallest = 0;
    for (int size : subgroupSizes) {
      if (smallest == 0 || size < smallest) smallest = size;
    }
    return smallest;
  }

  // Every field, in one canonical string.
  std::string cacheKey() const {
    std::string key = "sg=";
    for (size_t i = 0; i < subgroupSizes.size(); ++i) {
      if (i > 0) key += ',';
      key += std::to_string(subgroupSizes[i]);
    }
    key += ";maxsg=" + std::to_string(maxSubgroupsPerGroup) + ";tpw=" + std::to_string(threadsPerWarp);
    key += ";2dblock=";
    key += subgroup2DBlockIO ? '1' : '0';
    key += ";dpas=";
    key += subgroupMatrixMultiplyAccumulate ? '1' : '0';
    key += ";bf16cvt=";
    key += bfloat16Conversions ? '1' : '0';
    key += ";atomics16=";
    key += atomics16Bit ? '1' : '0';
    return key;
  }
};

/**
 * Compiled GPU binary produced by the Triton compiler pipeline.
 */
struct TritonCompiledBinary {
  void* data;           // Raw binary (PTX text, AMDGCN ELF, SPIR-V)
  size_t size;
  TritonGpuTarget target;
  std::string targetArch;   // e.g. "sm_89", "gfx1100", "spir64"
  int numWarps;
  int sharedMemBytes;
  int globalScratchBytes;      // Global scratch memory required (Triton 3.6.0+)
  int globalScratchAlignment;  // Alignment for global scratch allocation
  // The subgroup (warp) width the kernel was lowered for, the module's ttg.threads-per-warp: a launch's work-group is
  // numWarps * threadsPerWarp lanes wide. 32 on NVIDIA and AMD RDNA, 64 on AMD CDNA/GCN, and on Intel the size
  // annotate_module settled among those the device offers.
  int threadsPerWarp = 32;
};

/**
 * Multi-target GPU dispatch layer for the Triton compiler backend.
 *
 * Responsibilities:
 * 1. Detect which GPU target is available (NVIDIA/AMD/Intel)
 * 2. Compile MLIR modules through the Triton pipeline (TTIR -> TTGIR -> target ISA)
 * 3. Load compiled binaries into GPU driver modules
 * 4. Launch kernels via the appropriate driver API
 * 5. Unload modules on cache invalidation
 *
 * Uses CUDA Driver API (cuModule*) for NVIDIA, HIP (hipModule*) for AMD,
 * and Level Zero (zeModule*) for Intel.
 */
class TritonTargetDispatch {
 public:
  /**
   * Check if any supported GPU target is available and the Triton
   * compiler libraries are loaded.
   */
  static bool isReady();

  /**
   * Detect the current GPU target by querying the driver.
   * Caches the result after first call.
   */
  static TritonGpuTarget detectTarget();

  /**
   * Get the compute architecture string for the current device.
   * Examples: "sm_89" (NVIDIA), "gfx1100" (AMD), "pvc" (Intel)
   */
  static std::string getTargetArch();

  /**
   * Whether `target` can execute TritonReproducibleArithmetic.h's rnAdd/
   * rnSub/rnMul/rnFma as a genuinely separately-rounded (non-contracting)
   * primitive, bit-for-bit against native's own round-to-nearest arithmetic
   * (math/MaterializedArithmetic.h's sd_add_materialized). This is the ONE
   * capability every "materializedSum"/noContraction KernelExpr sum
   * (FmaSumContraction.h; TritonKernelExprLane.cpp's admitSum/admitProduct),
   * RECURRENT_SCAN's P5 no-FMA rule, the optimizer updater's two-independent-
   * product sums (OptimizerUpdaterContract.h's addMaterialized/
   * subMaterialized), and SERIAL_K matmul accumulation
   * (supportsSerialKAccumulation below) all need -- the central stages reach
   * it through the lane's ADD/SUB/MUL table entries, never re-derived per
   * call site.
   *
   * NVIDIA: libdevice's __nv_{f,d}add_rn / __nv_{f,d}mul_rn / __nv_fmaf_rn /
   * __nv_fma_rn, called as an opaque triton::ExternElementwiseOp. ptxas
   * performs its own mul+add -> fma fusion on the emitted PTX text,
   * independent of any LLVM-level fast-math setting, so only an opaque
   * external call -- never a plain arith.addf/mulf pair -- defeats it; this
   * is the only target with that call wired today.
   *
   * AMD: ROCm-Device-Libs (ocml) ships the identical primitive --
   * ocml/src/addF.cl|addD.cl's __ocml_add_rte_f32/f64 (`return x + y`),
   * mulF.cl|mulD.cl's __ocml_mul_rte_f32/f64 (`return x * y`), and
   * fmaF.cl|fmaD.cl's __ocml_fma_rte_f32/f64 (BUILTIN_FMA), all genuinely
   * round-to-nearest-even and -- being opaque calls into a linked library,
   * exactly like libdevice -- immune to the AMDGPU backend's own FMA-
   * formation pass. But TritonTargetDispatch::compile()'s Phase 5b links
   * libdevice.10.bc for NVIDIA only; there is no matching ocml.bc link step
   * for AMD, so calling those symbols today would leave them unresolved at
   * HSACO link time -- an admission == build violation, not a fix for one.
   * AMD stays unsupported until that bitcode-linking phase is added.
   *
   * Intel: the SPIR-V path links the SYCL device library (its __imf_* math,
   * ADR-0193), but no separately-rounded add/mul/fma call from it is wired,
   * and there is no documented guarantee that its downstream ISA compiler
   * never contracts a plain fmul+fadd pair the way ptxas does for NVIDIA PTX.
   * Intel stays unsupported.
   *
   * The day either gap closes, this flips -- and every caller above with
   * it -- without any of them changing.
   *
   * CPU: the same guarantee holds through a different mechanism. The CPU
   * target's JIT target machine (MLIREngine.cpp's
   * createStrictFusionJitTargetMachine, which TritonCpuTarget's JIT shares
   * via the exported createStrictFusionEngine) pins AllowFPOpFusion::Strict,
   * so the LLVM backend never contracts a plain fmul+fadd/fmul pair into an
   * FMA regardless of the module's own fast-math flags -- the same
   * contraction ptxas performs on NVIDIA PTX that only an opaque libdevice
   * call defeats. A plain arith.addf/arith.mulf/math.fma therefore already
   * is the separately-rounded primitive on CPU; TritonReproducibleArithmetic
   * emits those directly for TritonGpuTarget::CPU instead of libdevice's
   * ExternElementwiseOp.
   */
  static bool supportsSeparatelyRoundedArithmetic(TritonGpuTarget target) {
    return target == TritonGpuTarget::NVIDIA || target == TritonGpuTarget::CPU;
  }

  /**
   * Whether this target can reproduce native's strictly-ordered SERIAL_FMA
   * K-accumulation (matmulSerialElement, matmul.h) bit-for-bit: a SERIAL_FMA
   * CONTRACT is EXPANDed by the dispatcher from this lane's MUL / ADD
   * translations, whose per-K-position round goes through rnAdd/rnFma
   * (TritonReproducibleArithmetic.h), so this is exactly
   * supportsSeparatelyRoundedArithmetic, not an independent "is this NVIDIA"
   * check that could drift from it. This states a target capability
   * (MatmulLaneCapabilities::SERIAL_K's admission condition).
   */
  static bool supportsSerialKAccumulation() { return supportsSeparatelyRoundedArithmetic(detectTarget()); }

  /**
   * Whether compile() lets the backend contract a kernel's fmul/fadd/fsub into
   * fused multiply-adds. The Triton lane's registered native FMA policy
   * (TritonKernelExprLane.cpp's tritonKernelLane() traits, a re-registration's
   * override included) is the one statement of how this artifact rounds;
   * Environment::tritonEnableFpFusion() permits contraction only where that
   * policy contracts. Under NativeFmaPolicy::SEPARATE -- every artifact's
   * native arithmetic (ADR-0141 2026-11-14) -- no instruction is marked
   * contractable and the TargetMachine is Strict. compile() applies exactly
   * this decision and TritonGraphBackend::computeDiskCacheHash keys on it.
   */
  static bool contractsKernelFloatArithmetic();

  /**
   * Compile an MLIR module (Triton IR) to a GPU binary.
   *
   * Runs the full Triton compilation pipeline:
   *   TTIR -> TTGIR -> LLVM IR -> target ISA (PTX/AMDGCN/SPIR-V)
   *
   * @param mlirModule     Opaque handle to a Triton MLIR module (tt::ModuleOp)
   * @param numWarps       Number of warps per block
   * @param numStages      Number of pipeline stages
   * @param deviceOrdinal  The device the binary loads on: the Intel lowering reads its measured facts
   *                       (intelDeviceFacts). NVIDIA and AMD read the current device's architecture.
   * @return Compiled binary, or {nullptr, 0} on failure
   */
  static TritonCompiledBinary compile(void* mlirModule, int numWarps, int numStages, int deviceOrdinal);

  /**
   * The Intel lowering's inputs for Level Zero GPU `deviceOrdinal`, measured through the chip's one device runtime
   * (LevelZeroDeviceRuntime). Empty when `*facts` is set; otherwise why there are none (no such device, a failed
   * property query, a device reporting no subgroup sizes, or a build without the Level Zero chip, ZLUDA included).
   */
  static std::string intelDeviceFacts(int deviceOrdinal, TritonIntelDeviceFacts* facts);

  /**
   * Load a compiled binary into a GPU driver module.
   *
   * @param binary         The compiled GPU binary
   * @param deviceOrdinal  The device the module is loaded for. Intel modules are created in the Level Zero chip's
   *                       device runtime context for this device; NVIDIA/AMD load on the calling thread's device.
   * @return Opaque handle to the loaded module, or nullptr on failure.
   *         For NVIDIA this is CUmodule, for AMD hipModule_t, for Intel ze_module_handle_t.
   */
  static void* loadModule(const TritonCompiledBinary& binary, int deviceOrdinal);

  /**
   * Get a kernel function handle from a loaded module.
   *
   * @param gpuModule   Module handle from loadModule()
   * @param kernelName  Name of the kernel function
   * @return Opaque kernel function handle, or nullptr on failure.
   */
  static void* getKernelFunction(void* gpuModule, const std::string& kernelName);

  /**
   * Launch a kernel on the GPU.
   *
   * @param kernelFunc      Kernel function handle from getKernelFunction()
   * @param gridX/Y/Z       Grid dimensions
   * @param blockX/Y/Z      Block dimensions
   * @param sharedMemBytes  Shared memory per block
   * @param stream          GPU stream (cudaStream_t/hipStream_t/ze_command_list_handle_t)
   * @param args            Array of kernel argument pointers
   * @param numArgs         Number of arguments
   * @param argSizes        Byte size of each argument. Required for Intel (zeKernelSetArgumentValue sets each
   *                        argument by value with its own size); NVIDIA/AMD read sizes from the kernel and take
   *                        nullptr.
   * @return true on success
   */
  static bool launchKernel(void* kernelFunc,
                           unsigned int gridX, unsigned int gridY, unsigned int gridZ,
                           unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                           unsigned int sharedMemBytes,
                           void* stream,
                           void** args, int numArgs,
                           const size_t* argSizes);

  /**
   * Launch a compiled kernel using cooperative launch (cudaLaunchCooperativeKernel).
   * All blocks must be co-resident on the GPU simultaneously, enabling grid-wide
   * synchronization barriers between kernel sections.
   *
   * Same parameters as launchKernel, but uses cudaLaunchCooperativeKernel instead
   * of cuLaunchKernel. Only supported on NVIDIA GPUs (CUDA 11.0+).
   * Returns false on AMD/Intel targets: a standard launch would drop the grid barriers the kernel relies on.
   */
  static bool launchCooperativeKernel(void* kernelFunc,
                                      unsigned int gridX, unsigned int gridY, unsigned int gridZ,
                                      unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                                      unsigned int sharedMemBytes,
                                      void* stream,
                                      void** args, int numArgs);

  /**
   * Unload a previously loaded GPU module and free its resources.
   *
   * @param gpuModule  Module handle from loadModule()
   */
  static void unloadModule(void* gpuModule);

 private:
  static TritonGpuTarget cachedTarget_;
  static std::string cachedArch_;
  static bool targetDetected_;
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
#endif  // LIBND4J_TRITON_TARGET_DISPATCH_H
