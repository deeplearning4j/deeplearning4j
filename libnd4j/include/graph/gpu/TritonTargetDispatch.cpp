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

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonTargetDispatch.h>
#include <graph/gpu/TritonLowering.h>
#include <graph/DspDiagnostics.h>
#include <graph/TritonDiskCacheLayout.h>
#include <helpers/DebugHelper.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <system/common.h>

#include <cstring>
#include <csignal>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <setjmp.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// ─── Platform GPU headers ───────────────────────────────────────────────────
//
//  Under ZLUDA builds, SD_CUDA is defined even though the real GPU
// may be AMD (HIP) or Intel (Level Zero). ZLUDA intercepts CUDA API calls
// and translates them, but it expects PTX for cuModuleLoadDataEx.
//
// Triton produces NATIVE binaries for each target:
//   NVIDIA → PTX text   (compatible with cuModuleLoadDataEx)
//   AMD    → AMDGCN ELF (requires hipModuleLoadData, NOT cuModuleLoadDataEx)
//   Intel  → SPIR-V     (requires zeModuleCreate, NOT cuModuleLoadDataEx)
//
// Therefore:
//   - NVIDIA target: always use CUDA Driver API
//   - AMD target:    always use HIP directly (bypass ZLUDA for Triton kernels)
//   - Intel target:  always use Level Zero directly (bypass ZLUDA for Triton kernels)
//
// The switch is on binary.target / detectTarget() result, not on build flags.
// Build flags only gate which headers and APIs are available.

#include <graph/gpu/DspCudaDispatch.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <graph/gpu/TritonCudaDriverDispatch.h>

// HIP host calls live in a separate TU: HIP runtime_api also declares vector
// types and cannot share this CUDA-facing TU. The bridge retains AMD admission.
#include <graph/gpu/TritonHipDispatch.h>

// Level Zero headers: available in native Intel builds and ZLUDA+Intel builds.
#if defined(ZLUDA_TARGET_INTEL) || defined(SD_LEVEL_ZERO)
#define TRITON_HAS_LEVEL_ZERO 1
#include <level_zero/ze_api.h>
#endif

// The Level Zero chip's one device runtime (ADR-0193 section 3): the Intel lowering's device facts are measured
// through it. ZLUDA builds have Level Zero headers but no such runtime, so an Intel target there fails closed.
#if defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
#define TRITON_HAS_LEVEL_ZERO_RUNTIME 1
#include <graph/levelzero/LevelZeroDeviceRuntime.h>
#endif



namespace sd {
namespace graph {

namespace {

// The directory for Triton FAILURE diagnostics (module-load and launch failure dumps):
// sd::graph::tritonDiagnosticDir() -- the configured dump dir, else ~/.kompile/cache/triton/triton_dump, never the
// OS temp dir -- created on demand by the lowering's tritonEnsureDiagnosticDir, the one place it is materialized.
std::string getTritonDiagDir() { return tritonEnsureDiagnosticDir(sd::graph::tritonDiagnosticDir()); }

#if TRITON_HAS_LEVEL_ZERO_RUNTIME
// Level Zero kernels belong to their module: zeModuleDestroy requires every kernel created from the module to be
// destroyed first. getKernelFunction creates each named kernel once per module and unloadModule destroys them.
std::mutex& intelKernelsMutex() {
  static std::mutex* mutex = new std::mutex();
  return *mutex;
}

std::unordered_map<ze_module_handle_t, std::unordered_map<std::string, ze_kernel_handle_t>>& intelKernelsByModule() {
  static auto* kernels =
      new std::unordered_map<ze_module_handle_t, std::unordered_map<std::string, ze_kernel_handle_t>>();
  return *kernels;
}

// A Level Zero kernel's group size and argument values are state on the kernel object until the launch is appended,
// so setting them and appending the launch is one critical section.
std::mutex& intelLaunchMutex() {
  static std::mutex* mutex = new std::mutex();
  return *mutex;
}
#endif

}  // namespace

// Static member initialization
TritonGpuTarget TritonTargetDispatch::cachedTarget_ = TritonGpuTarget::UNKNOWN;
std::string TritonTargetDispatch::cachedArch_;
bool TritonTargetDispatch::targetDetected_ = false;

// ─── Target detection ───────────────────────────────────────────────────────

// TritonTargetDispatch::contractsKernelFloatArithmetic() is defined in
// TritonReproducibleArithmetic.cpp: it reads only the Triton lane's registered
// FMA policy and the fp-fusion toggle, and TritonGraphBackend_cache.cpp (built
// for the CPU Triton artifact too, MainBuildFlow.cmake's
// _triton_cpu_neutral_names) calls it, while this file is GPU-only.

bool TritonTargetDispatch::isReady() {
  auto target = detectTarget();
  return target != TritonGpuTarget::UNKNOWN;
}

TritonGpuTarget TritonTargetDispatch::detectTarget() {
  static std::mutex detectTargetMutex;
  std::lock_guard<std::mutex> lock(detectTargetMutex);
  if (targetDetected_) return cachedTarget_;

  // Clear sticky CUDA errors before probing. If this function's FIRST caller
  // runs while a stale CUDA error is pending (e.g. an init-time OOM on another
  // GPU), cudaGetDeviceCount would fail and we would cache UNKNOWN for the
  // whole process — permanently disabling Triton even after CUDA is healthy.
  // A successful detection caches normally; a failed one stays retryable.
  // The Level Zero chip has no CUDA runtime and so no sticky CUDA error to clear.
#ifdef SD_CUDA
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "TritonTargetDispatch.cpp: detectTarget pre-probe hygiene clear");
#endif

  targetDetected_ = true;

  // Detection priority:
  //   1. HIP (most accurate for AMD — gives gcnArchName)
  //   2. Level Zero (most accurate for Intel — gives device properties)
  //   3. CUDA (for native NVIDIA, or ZLUDA fallback)
  //
  // Under ZLUDA+AMD: both SD_CUDA and HAVE_MIOPEN are defined.
  // HIP gives us the real gcnArchName (e.g., "gfx1100"), while CUDA
  // would require guessing the arch from the device name string.
  // So we try HIP first.

#if TRITON_HAS_HIP
  // Try HIP detection first — preferred for AMD because gcnArchName is exact
  {
    std::string hipArchName;
    std::string deviceName;
    if (triton_hip::detectDevice(hipArchName, deviceName)) {
      // gcnArchName is the canonical arch string (e.g., "gfx1100", "gfx90a")
      std::string archName = tritonCanonicalAmdArch(hipArchName);
      if (!archName.empty() && archName.find("gfx") != std::string::npos) {
        cachedArch_ = archName;
        cachedTarget_ = TritonGpuTarget::AMD;
        DSP_DIAG(BACKEND, "TritonTargetDispatch: detected AMD GPU '%s' via HIP, arch=%s",
                  deviceName.c_str(), cachedArch_.c_str());
        return cachedTarget_;
      }
    }
  }
#endif

#if TRITON_HAS_LEVEL_ZERO
  // Try Level Zero detection — preferred for Intel
  {
    ze_result_t res = zeInit(0);
    if (res == ZE_RESULT_SUCCESS) {
      uint32_t driverCount = 0;
      zeDriverGet(&driverCount, nullptr);
      if (driverCount > 0) {
        std::vector<ze_driver_handle_t> drivers(driverCount);
        zeDriverGet(&driverCount, drivers.data());

        uint32_t deviceCount = 0;
        zeDeviceGet(drivers[0], &deviceCount, nullptr);
        if (deviceCount > 0) {
          std::vector<ze_device_handle_t> devices(deviceCount);
          zeDeviceGet(drivers[0], &deviceCount, devices.data());

          ze_device_properties_t deviceProps = {};
          deviceProps.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
          zeDeviceGetProperties(devices[0], &deviceProps);

          if (deviceProps.type == ZE_DEVICE_TYPE_GPU) {
            // The Intel lowering targets SPIR-V ("spir64", the fork's target_arch). What separates one Intel
            // device's binary from another's is the measured facts the lowering reads (intelDeviceFacts, keyed
            // through TritonTargetTraits::loweringDeviceKey), never the device's name.
            cachedArch_ = "spir64";
            cachedTarget_ = TritonGpuTarget::INTEL;
            DSP_DIAG(BACKEND, "TritonTargetDispatch: detected Intel GPU '%s' via Level Zero, arch=%s",
                      deviceProps.name, cachedArch_.c_str());
            return cachedTarget_;
          }
        }
      }
    }
  }
#endif

  if (dspIsCudaBuild()) {
  // CUDA detection — for native NVIDIA GPUs (or ZLUDA fallback)
  {
    int deviceCount = tritonGetDeviceCount();
    if (deviceCount > 0) {
      char devName[256] = {0};
      int smMajor = 0, smMinor = 0;
      tritonGetDeviceProperties(0, devName, sizeof(devName), &smMajor, &smMinor);

      std::string deviceName(devName);

      // If we get here under ZLUDA, the HIP/Level Zero detection above
      // didn't match (unusual). Check the device name as a fallback.
#ifdef HAVE_ZLUDA
      // AMD GPU behind ZLUDA but HIP detection didn't work
      if (deviceName.find("AMD") != std::string::npos ||
          deviceName.find("Radeon") != std::string::npos ||
          deviceName.find("gfx") != std::string::npos) {
        // Best-effort arch from compute capability (imprecise)
        cachedArch_ = "gfx" + std::to_string(smMajor * 100 + smMinor * 10);
        cachedTarget_ = TritonGpuTarget::AMD;
        DSP_DIAG(BACKEND, "TritonTargetDispatch: detected AMD GPU '%s' via CUDA (ZLUDA fallback), arch=%s",
                  devName, cachedArch_.c_str());
        return cachedTarget_;
      }

      // Intel GPU behind ZLUDA but Level Zero detection didn't work
      if (deviceName.find("Intel") != std::string::npos ||
          deviceName.find("Arc") != std::string::npos) {
        cachedArch_ = "xehp";
        if (deviceName.find("Arc") != std::string::npos) cachedArch_ = "xehpg";
        if (deviceName.find("Max") != std::string::npos) cachedArch_ = "pvc";
        cachedTarget_ = TritonGpuTarget::INTEL;
        DSP_DIAG(BACKEND, "TritonTargetDispatch: detected Intel GPU '%s' via CUDA (ZLUDA fallback), arch=%s",
                  devName, cachedArch_.c_str());
        return cachedTarget_;
      }
#endif

      // Native NVIDIA GPU
      cachedArch_ = "sm_" + std::to_string(smMajor * 10 + smMinor);
      cachedTarget_ = TritonGpuTarget::NVIDIA;
      DSP_DIAG(BACKEND, "TritonTargetDispatch: detected NVIDIA GPU '%s', arch=%s",
                devName, cachedArch_.c_str());
      return cachedTarget_;
    }
  }
  }  // end dspIsCudaBuild() block

  // No target found this attempt. Clear the latch set before probing so a
  // later call (once CUDA is initialized/healthy) retries instead of
  // inheriting a permanent UNKNOWN cached from a transient early failure.
  // Every successful probe above returns with the latch still set.
  DSP_DIAG(BACKEND, "TritonTargetDispatch: no supported GPU target detected (will retry)");
  cachedTarget_ = TritonGpuTarget::UNKNOWN;
  targetDetected_ = false;
  return cachedTarget_;
}

std::string TritonTargetDispatch::getTargetArch() {
  detectTarget();
  // Return the arch for the CURRENT device, not just device 0.
  // Multi-GPU systems may have different SM versions (e.g., sm_89 + sm_75).
  // cachedArch_ is always set from device 0; using it for device 1 causes
  // PTX JIT failures ("SM version specified by .target is higher than default").
  if (cachedTarget_ == TritonGpuTarget::NVIDIA && dspIsCudaBuild()) {
    int currentDevice = tritonGetCurrentDevice();
    if (currentDevice < 0) currentDevice = 0;
    int smMajor = 0, smMinor = 0;
    tritonGetDeviceProperties(currentDevice, nullptr, 0, &smMajor, &smMinor);
    if (smMajor > 0) {
      return "sm_" + std::to_string(smMajor * 10 + smMinor);
    }
  }
  return cachedArch_;
}

// ─── Compilation ────────────────────────────────────────────────────────────

// The lowering itself is tritonLowerToBinary (TritonLowering.cpp, the root of the "triton" lowering ABI). This
// resolves what it reads from the device and the runtime configuration; the keyed fields are the values
// TritonGraphBackend::computeDiskCacheHash mixes. Multiple compile() calls can run in parallel from the worker
// thread pool in TritonGraphBackend_compile.cu; the lowering serializes LLVM code generation itself.
TritonCompiledBinary TritonTargetDispatch::compile(void* mlirModule, int numWarps, int numStages, int deviceOrdinal) {
  auto& env = sd::Environment::getInstance();
  TritonLoweringOptions options;
  options.target = detectTarget();
  if (options.target != TritonGpuTarget::UNKNOWN) {
    options.deviceArch = getTargetArch();
    options.detectedArch = cachedArch_;
  }
  if (options.target == TritonGpuTarget::INTEL) {
    const std::string unmeasured = intelDeviceFacts(deviceOrdinal, &options.intelFacts);
    if (!unmeasured.empty()) {
      DSP_DIAG(COMPILE, "TritonTargetDispatch::compile: no Intel device facts for device %d: %s", deviceOrdinal,
               unmeasured.c_str());
      TritonCompiledBinary failed = {nullptr, 0, TritonGpuTarget::INTEL, options.deviceArch, numWarps, 0, 0, 128};
      return failed;
    }
  }
  options.archOverride = env.tritonOverrideArch();
  options.numWarps = numWarps;
  options.numStages = numStages;
  options.numCTAs = env.tritonNumCTAs();
  options.maxNreg = env.tritonMaxNreg();
  options.contractFloatArithmetic = contractsKernelFloatArithmetic();
  options.verbose = env.tritonVerbose();
  options.dumpDir = env.tritonDumpDir();
  options.diagnosticDir = sd::graph::tritonDiagnosticDir();
  options.cudaToolkitPath = env.cudaToolkitPath();
  options.clearStickyDeviceError = &dspClearLastCudaError;
  return tritonLowerToBinary(mlirModule, options);
}

std::string TritonTargetDispatch::intelDeviceFacts(int deviceOrdinal, TritonIntelDeviceFacts* facts) {
#if defined(SD_LEVEL_ZERO) && defined(HAVE_LEVELZERO)
  const LevelZeroDeviceHandles* handles = nullptr;
  const std::string unlisted = LevelZeroDeviceRuntime::getInstance().device(deviceOrdinal, &handles);
  if (!unlisted.empty()) return unlisted;
  const ze_device_compute_properties_t& compute = handles->computeProps;
  std::vector<int> sizes;
  uint32_t minSubgroupSize = 0;
  for (uint32_t i = 0; i < compute.numSubGroupSizes && i < ZE_SUBGROUPSIZE_COUNT; ++i) {
    sizes.push_back(static_cast<int>(compute.subGroupSizes[i]));
    if (compute.subGroupSizes[i] != 0 && (minSubgroupSize == 0 || compute.subGroupSizes[i] < minSubgroupSize)) {
      minSubgroupSize = compute.subGroupSizes[i];
    }
  }
  // ze_device_compute_properties_t has no subgroups-per-work-group count. The Level Zero adapter of the SYCL
  // runtime -- whose max_num_sub_groups the Intel Triton backend reads -- derives it as the largest work-group
  // over the smallest subgroup size; the same derivation here. No reported size leaves it 0, which
  // fromReported reports as unmeasured.
  const int maxSubgroupsPerGroup =
      minSubgroupSize == 0 ? 0 : static_cast<int>(compute.maxTotalGroupSize / minSubgroupSize);
  TritonIntelDeviceFacts measured = TritonIntelDeviceFacts::fromReported(sizes, maxSubgroupsPerGroup);
  if (!measured.measured()) {
    return "levelzero device " + std::to_string(deviceOrdinal) + " reports " +
           std::to_string(measured.subgroupSizes.size()) + " subgroup sizes and " +
           std::to_string(measured.maxSubgroupsPerGroup) + " subgroups per work-group";
  }
  *facts = measured;
  return "";
#else
  (void)facts;
  return "device " + std::to_string(deviceOrdinal) +
         ": Intel device facts are measured through the Level Zero chip's device runtime (SD_LEVEL_ZERO); this "
         "build has none";
#endif
}


// ─── Module loading ─────────────────────────────────────────────────────────
//
// CRITICAL DESIGN: Each target loads its native binary through the correct API.
// Under ZLUDA+AMD, we use hipModuleLoadData (NOT cuModuleLoadDataEx) because:
//   - Triton compiles to AMDGCN ELF for AMD targets
//   - ZLUDA's cuModuleLoadDataEx expects PTX, not AMDGCN
//   - HIP is always available in ZLUDA+AMD builds (ROCm is installed)

void* TritonTargetDispatch::loadModule(const TritonCompiledBinary& binary, int deviceOrdinal) {
  if (!binary.data || binary.size == 0) return nullptr;

  // Serialize module loading. cuModuleLoadDataEx performs PTX JIT compilation
  // using internal CUDA driver allocators that are not thread-safe under
  // concurrent calls. This is the ONLY serialization point in the Triton
  // compilation pipeline — all MLIR/LLVM compilation runs in parallel with
  // per-thread isolated contexts.
  static std::mutex loadModuleMtx;
  std::lock_guard<std::mutex> lock(loadModuleMtx);

  switch (binary.target) {

    case TritonGpuTarget::NVIDIA: {
      // The one CUDA driver module runtime: it binds the device's primary
      // context on a thread that has none (compile workers), loads with the
      // JIT logs, and names the PTX lines the log reports.
      std::string failure;
      const bool generateLineInfo = !sd::Environment::getInstance().tritonDisableLineInfo();
      void* module = GpuKernelLauncher::loadPtxModule(static_cast<const char*>(binary.data), binary.size,
                                                      &failure, generateLineInfo);
      if (module == nullptr) {
        DSP_DIAG(COMPILE, "TritonTargetDispatch::loadModule: %s", failure.c_str());
        {
          std::string diagDir = getTritonDiagDir();
          FILE* df = fopen((diagDir + "triton_launch_diag.txt").c_str(), "a");
          if (df) {
            fprintf(df, "cuModuleLoadDataEx_FAIL: %s binarySize=%zu\n", failure.c_str(), binary.size);
            fflush(df);
            fclose(df);
          }
          // Dump full PTX for debugging
          FILE* ptxDump = fopen((diagDir + "triton_ptx_dump.ptx").c_str(), "w");
          if (ptxDump) {
            fwrite(binary.data, 1, binary.size, ptxDump);
            fclose(ptxDump);
          }
        }
        return nullptr;
      }
      return module;
    }

    case TritonGpuTarget::AMD: {
#if TRITON_HAS_HIP
      // AMD: HIP for AMDGCN/HSACO loading. Active in ZLUDA+AMD builds
      // (SD_CUDA, ZLUDA_TARGET_AMD, HAVE_MIOPEN), which bypass ZLUDA's CUDA
      // interception and load the HSACO through HIP directly.
      const char* error = nullptr;
      void* module = triton_hip::loadModule(binary.data, error);
      if (!module) {
        DSP_DIAG(COMPILE, "TritonTargetDispatch::loadModule: hipModuleLoadData failed: %s",
                 error != nullptr ? error : "unknown");
        return nullptr;
      }
      return module;
#else
      DSP_DIAG(COMPILE, "TritonTargetDispatch::loadModule: AMD target requires HIP (HAVE_MIOPEN/ZLUDA_TARGET_AMD)");
      return nullptr;
#endif
    }

    case TritonGpuTarget::INTEL: {
#if TRITON_HAS_LEVEL_ZERO_RUNTIME
      // Intel: the SPIR-V module is created in the Level Zero chip's one context for the module's device, the
      // context every Level Zero buffer and command list of that device lives in (ADR-0193 section 3).
      const LevelZeroDeviceHandles* handles = nullptr;
      const std::string unlisted = LevelZeroDeviceRuntime::getInstance().device(deviceOrdinal, &handles);
      if (!unlisted.empty()) {
        DSP_DIAG(COMPILE, "TritonTargetDispatch::loadModule: no Level Zero device %d: %s", deviceOrdinal,
                 unlisted.c_str());
        return nullptr;
      }

      ze_module_desc_t moduleDesc = {};
      moduleDesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
      moduleDesc.format = ZE_MODULE_FORMAT_IL_SPIRV;
      moduleDesc.inputSize = binary.size;
      moduleDesc.pInputModule = static_cast<const uint8_t*>(binary.data);
      moduleDesc.pBuildFlags = "";

      ze_module_handle_t module = nullptr;
      ze_module_build_log_handle_t buildLog = nullptr;
      const ze_result_t res = zeModuleCreate(handles->context, handles->device, &moduleDesc, &module, &buildLog);
      std::string log;
      if (buildLog != nullptr) {
        size_t logSize = 0;
        if (zeModuleBuildLogGetString(buildLog, &logSize, nullptr) == ZE_RESULT_SUCCESS && logSize > 1) {
          log.assign(logSize, '\0');
          if (zeModuleBuildLogGetString(buildLog, &logSize, &log[0]) == ZE_RESULT_SUCCESS) {
            log.resize(std::strlen(log.c_str()));
          } else {
            log.clear();
          }
        }
        zeModuleBuildLogDestroy(buildLog);
      }
      if (res != ZE_RESULT_SUCCESS || module == nullptr) {
        DSP_DIAG(COMPILE, "TritonTargetDispatch::loadModule: zeModuleCreate failed on device %d (code=0x%x): %s",
                 deviceOrdinal, static_cast<unsigned>(res), log.empty() ? "(no build log)" : log.c_str());
        const std::string diagDir = getTritonDiagDir();
        FILE* spvDump = fopen((diagDir + "triton_spirv_dump.spv").c_str(), "wb");
        if (spvDump) {
          fwrite(binary.data, 1, binary.size, spvDump);
          fclose(spvDump);
        }
        return nullptr;
      }
      if (!log.empty()) {
        DSP_DIAG(COMPILE, "TritonTargetDispatch::loadModule: device %d build log: %s", deviceOrdinal, log.c_str());
      }
      return static_cast<void*>(module);
#else
      (void)deviceOrdinal;
      DSP_DIAG(COMPILE, "TritonTargetDispatch::loadModule: Intel modules load through the Level Zero chip's device "
               "runtime (SD_LEVEL_ZERO with Level Zero); this build has none");
      return nullptr;
#endif
    }

    default:
      DSP_DIAG(COMPILE, "TritonTargetDispatch::loadModule: unsupported target %d",
                static_cast<int>(binary.target));
      return nullptr;
  }
}

// ─── Kernel function lookup ─────────────────────────────────────────────────

void* TritonTargetDispatch::getKernelFunction(void* gpuModule, const std::string& kernelName) {
  if (!gpuModule) return nullptr;

  auto target = detectTarget();
  switch (target) {

    case TritonGpuTarget::NVIDIA:
      return GpuKernelLauncher::getKernelFunc(gpuModule, kernelName.c_str());

    case TritonGpuTarget::AMD: {
#if TRITON_HAS_HIP
      const char* error = nullptr;
      void* func = triton_hip::getKernelFunction(gpuModule, kernelName.c_str(), error);
      if (!func) {
        DSP_DIAG(EXECUTE, "TritonTargetDispatch::getKernelFunction: hipModuleGetFunction failed: %s",
                  error);
        return nullptr;
      }
      return func;
#else
      return nullptr;
#endif
    }

    case TritonGpuTarget::INTEL: {
#if TRITON_HAS_LEVEL_ZERO_RUNTIME
      auto module = static_cast<ze_module_handle_t>(gpuModule);
      std::lock_guard<std::mutex> lock(intelKernelsMutex());
      auto& kernels = intelKernelsByModule()[module];
      auto existing = kernels.find(kernelName);
      if (existing != kernels.end()) return static_cast<void*>(existing->second);

      ze_kernel_desc_t kernelDesc = {};
      kernelDesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
      kernelDesc.pKernelName = kernelName.c_str();

      ze_kernel_handle_t kernel = nullptr;
      const ze_result_t res = zeKernelCreate(module, &kernelDesc, &kernel);
      if (res != ZE_RESULT_SUCCESS || kernel == nullptr) {
        DSP_DIAG(EXECUTE, "TritonTargetDispatch::getKernelFunction: zeKernelCreate failed for '%s' (code=0x%x)",
                 kernelName.c_str(), static_cast<unsigned>(res));
        if (kernels.empty()) intelKernelsByModule().erase(module);
        return nullptr;
      }
      kernels.emplace(kernelName, kernel);
      return static_cast<void*>(kernel);
#else
      return nullptr;
#endif
    }

    default:
      return nullptr;
  }
}

// ─── Kernel launch ──────────────────────────────────────────────────────────

bool TritonTargetDispatch::launchKernel(void* kernelFunc,
                                        unsigned int gridX, unsigned int gridY, unsigned int gridZ,
                                        unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                                        unsigned int sharedMemBytes,
                                        void* stream,
                                        void** args, int numArgs,
                                        const size_t* argSizes) {
  if (!kernelFunc) return false;

  auto target = detectTarget();
  switch (target) {

    case TritonGpuTarget::NVIDIA: {
      const int res = GpuKernelLauncher::launch(kernelFunc, gridX, gridY, gridZ, blockX, blockY, blockZ,
                                                sharedMemBytes, stream, args, false);
      if (res != TRITON_CUDA_SUCCESS) {
        const char* errStr = GpuKernelLauncher::driverErrorString(res);
        DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchKernel: cuLaunchKernel failed: %s (code=%d) "
                 "grid=(%u,%u,%u) block=(%u,%u,%u) sharedMem=%u",
                 errStr, res, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes);
        {
          std::string launchDiagPath = getTritonDiagDir() + "triton_launch_diag.txt";
          FILE* df = fopen(launchDiagPath.c_str(), "a");
          if (df) {
            fprintf(df, "STD_LAUNCH_FAIL: %s (code=%d) grid=(%u,%u,%u) block=(%u,%u,%u) sharedMem=%u\n",
                    errStr, res,
                    gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes);
            fflush(df); fclose(df);
          }
        }
        return false;
      }
      return true;
    }

    case TritonGpuTarget::AMD: {
#if TRITON_HAS_HIP
      // Launch via HIP directly. Under ZLUDA+AMD this bypasses ZLUDA's
      // CUDA interception and uses the real HIP runtime.
      const char* error = nullptr;
      if (!triton_hip::launchKernel(kernelFunc,
                                    gridX, gridY, gridZ,
                                    blockX, blockY, blockZ,
                                    sharedMemBytes, stream, args, error)) {
        sd_printf("TritonTargetDispatch::launchKernel: hipModuleLaunchKernel failed: %s\n",
                  error);
        return false;
      }
      return true;
#else
      return false;
#endif
    }

    case TritonGpuTarget::INTEL: {
#if TRITON_HAS_LEVEL_ZERO_RUNTIME
      // The Intel launch ABI (the fork's driver.c): the user arguments (global/profile scratch included, the
      // caller appends them), each set by value with its own size, then, when the kernel uses shared local memory,
      // one trailing local-memory argument of that size and no value. The group size is the work-items per group.
      if (stream == nullptr || (numArgs > 0 && (args == nullptr || argSizes == nullptr))) {
        DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchKernel: Intel launch needs a command list and every "
                 "argument's size (commandList=%p args=%p argSizes=%p numArgs=%d)", stream,
                 static_cast<void*>(args), static_cast<const void*>(argSizes), numArgs);
        return false;
      }
      auto kernel = static_cast<ze_kernel_handle_t>(kernelFunc);
      auto cmdList = static_cast<ze_command_list_handle_t>(stream);
      std::lock_guard<std::mutex> lock(intelLaunchMutex());
      ze_result_t res = zeKernelSetGroupSize(kernel, blockX, blockY, blockZ);
      if (res != ZE_RESULT_SUCCESS) {
        DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchKernel: zeKernelSetGroupSize(%u,%u,%u) failed (code=0x%x)",
                 blockX, blockY, blockZ, static_cast<unsigned>(res));
        return false;
      }
      for (int i = 0; i < numArgs; i++) {
        res = zeKernelSetArgumentValue(kernel, static_cast<uint32_t>(i), argSizes[i], args[i]);
        if (res != ZE_RESULT_SUCCESS) {
          DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchKernel: zeKernelSetArgumentValue(%d, %zu bytes) failed "
                   "(code=0x%x)", i, argSizes[i], static_cast<unsigned>(res));
          return false;
        }
      }
      if (sharedMemBytes > 0) {
        res = zeKernelSetArgumentValue(kernel, static_cast<uint32_t>(numArgs), sharedMemBytes, nullptr);
        if (res != ZE_RESULT_SUCCESS) {
          DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchKernel: local-memory argument %d (%u bytes) failed "
                   "(code=0x%x)", numArgs, sharedMemBytes, static_cast<unsigned>(res));
          return false;
        }
      }
      ze_group_count_t groupCount = {gridX, gridY, gridZ};
      res = zeCommandListAppendLaunchKernel(cmdList, kernel, &groupCount, nullptr, 0, nullptr);
      if (res != ZE_RESULT_SUCCESS) {
        DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchKernel: zeCommandListAppendLaunchKernel failed (code=0x%x) "
                 "grid=(%u,%u,%u) group=(%u,%u,%u) localMem=%u", static_cast<unsigned>(res), gridX, gridY, gridZ,
                 blockX, blockY, blockZ, sharedMemBytes);
        return false;
      }
      return true;
#else
      DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchKernel: Intel kernels launch through the Level Zero chip's "
               "device runtime (SD_LEVEL_ZERO with Level Zero); this build has none");
      return false;
#endif
    }

    default:
      DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchKernel: unsupported target %d",
                static_cast<int>(target));
      return false;
  }
}

// ─── Cooperative kernel launch ───────────────────────────────────────────────

bool TritonTargetDispatch::launchCooperativeKernel(void* kernelFunc,
                                                    unsigned int gridX, unsigned int gridY, unsigned int gridZ,
                                                    unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                                                    unsigned int sharedMemBytes,
                                                    void* stream,
                                                    void** args, int numArgs) {
  if (!kernelFunc) return false;

  auto target = detectTarget();
  switch (target) {

    case TritonGpuTarget::NVIDIA: {
      const int res = GpuKernelLauncher::launch(kernelFunc, gridX, gridY, gridZ, blockX, blockY, blockZ,
                                                sharedMemBytes, stream, args, true);
      if (res != TRITON_CUDA_SUCCESS) {
        const char* errStr = GpuKernelLauncher::driverErrorString(res);
        DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchCooperativeKernel: cuLaunchCooperativeKernel failed: %s "
                 "(code=%d) grid=(%u,%u,%u) block=(%u,%u,%u) sharedMem=%u",
                 errStr, res, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes);
        {
          std::string coopDiagPath = getTritonDiagDir() + "triton_launch_diag.txt";
          FILE* df = fopen(coopDiagPath.c_str(), "a");
          if (df) {
            fprintf(df, "COOP_LAUNCH_FAIL: %s (code=%d) grid=(%u,%u,%u) block=(%u,%u,%u) sharedMem=%u\n",
                    errStr, res,
                    gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes);
            fflush(df); fclose(df);
          }
        }
        return false;
      }
      return true;
    }

    case TritonGpuTarget::AMD:
    case TritonGpuTarget::INTEL:
      // A cooperative kernel relies on grid-wide barriers; a standard launch would drop them and race, so the
      // launch fails here rather than running without them.
      (void)sharedMemBytes;
      (void)stream;
      (void)args;
      (void)numArgs;
      DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchCooperativeKernel: cooperative launch is not implemented for "
               "target %d", static_cast<int>(target));
      return false;

    default:
      DSP_DIAG(EXECUTE, "TritonTargetDispatch::launchCooperativeKernel: unsupported target %d",
                static_cast<int>(target));
      return false;
  }
}

// ─── Module unload ──────────────────────────────────────────────────────────

void TritonTargetDispatch::unloadModule(void* gpuModule) {
  if (!gpuModule) return;

  auto target = detectTarget();
  switch (target) {

    case TritonGpuTarget::NVIDIA: {
      GpuKernelLauncher::unloadModule(gpuModule);
      break;
    }

    case TritonGpuTarget::AMD: {
#if TRITON_HAS_HIP
      triton_hip::unloadModule(gpuModule);
#endif
      break;
    }

    case TritonGpuTarget::INTEL: {
#if TRITON_HAS_LEVEL_ZERO_RUNTIME
      auto module = static_cast<ze_module_handle_t>(gpuModule);
      {
        std::lock_guard<std::mutex> lock(intelKernelsMutex());
        auto owned = intelKernelsByModule().find(module);
        if (owned != intelKernelsByModule().end()) {
          for (auto& named : owned->second) zeKernelDestroy(named.second);
          intelKernelsByModule().erase(owned);
        }
      }
      zeModuleDestroy(module);
#endif
      break;
    }

    default:
      break;
  }
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
