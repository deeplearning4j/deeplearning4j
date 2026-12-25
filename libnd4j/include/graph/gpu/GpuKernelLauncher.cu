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


#include <graph/DspDiagnostics.h>
#include <graph/gpu/CapturedModuleRegistry.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <system/common.h>
#include <helpers/DebugHelper.h>
#include <helpers/logger.h>
#include <system/Environment.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cctype>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace sd {
namespace graph {
namespace GpuKernelLauncher {

namespace {
bool ptxNameChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '%' || c == '$'; }

// The register operands of one PTX instruction line: every name after the
// opcode, skipping immediates and bracketed address arithmetic's numbers.
std::vector<std::string> ptxOperandNames(const std::string& text) {
  std::vector<std::string> names;
  size_t i = 0;
  while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
  while (i < text.size() && !std::isspace(static_cast<unsigned char>(text[i]))) ++i;  // the opcode
  while (i < text.size()) {
    if (!ptxNameChar(text[i])) {
      ++i;
      continue;
    }
    size_t end = i;
    while (end < text.size() && ptxNameChar(text[end])) ++end;
    if (!std::isdigit(static_cast<unsigned char>(text[i]))) names.push_back(text.substr(i, end - i));
    i = end;
  }
  return names;
}

// The instruction that last wrote `name` before line `before` (its first
// operand after the opcode), as "line N: <text>"; empty when none does.
std::string ptxDefinition(const std::vector<std::string>& lines, size_t before, const std::string& name) {
  for (size_t n = before; n-- > 0;) {
    const std::vector<std::string> operands = ptxOperandNames(lines[n]);
    if (!operands.empty() && operands.front() == name && lines[n].find(name) != std::string::npos &&
        lines[n].find(".reg") == std::string::npos)
      return "line " + std::to_string(n + 1) + ": " + lines[n];
  }
  return "";
}

// The PTX source lines a ptxas error log names ("ptx input, line N"), so a
// rejected module's audit carries the offending instructions themselves, and,
// for each register those instructions read, the instruction that defined it:
// a type mismatch ptxas reports at the consumer is caused at the producer.
std::string ptxErrorLines(const char* ptxText, size_t ptxSize, const char* jitLog) {
  std::vector<std::string> lines;
  size_t begin = 0;
  for (size_t i = 0; i <= ptxSize; ++i)
    if (i == ptxSize || ptxText[i] == '\n') {
      lines.emplace_back(ptxText + begin, i - begin);
      begin = i + 1;
    }
  std::string excerpt;
  int reported = 0;
  for (const char* at = std::strstr(jitLog, "line "); at != nullptr && reported < 4;
       at = std::strstr(at + 5, "line ")) {
    const long wanted = std::strtol(at + 5, nullptr, 10);
    if (wanted <= 0 || static_cast<size_t>(wanted) > lines.size()) continue;
    const std::string& text = lines[static_cast<size_t>(wanted) - 1];
    excerpt += "; PTX line " + std::to_string(wanted) + ": " + text;
    const std::vector<std::string> operands = ptxOperandNames(text);
    for (size_t k = 1; k < operands.size(); ++k) {
      const std::string definition = ptxDefinition(lines, static_cast<size_t>(wanted) - 1, operands[k]);
      if (!definition.empty()) excerpt += "; def " + operands[k] + " (" + definition + ")";
    }
    ++reported;
  }
  return excerpt;
}
}  // namespace

void* loadPtxModule(const char* image, size_t imageSize, std::string* failure, bool generateLineInfo) {
  if (!image || imageSize == 0) {
    if (failure != nullptr) *failure = "empty module image";
    return nullptr;
  }

  // cuModuleLoadDataEx loads into the calling thread's current driver context.
  // After cudaSetDevice() the runtime holds a retain on the device's primary
  // context, but a thread that never entered the runtime (an async compile
  // worker) has an empty driver context stack. Only then retain and push the
  // primary context for the load, and pop and release it after.
  int currentDev = -1;
  const cudaError_t getDeviceErr = cudaGetDevice(&currentDev);
  if (getDeviceErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaErrorNoexcept(getDeviceErr, "GpuKernelLauncher.cu: loadPtxModule cudaGetDevice");
    if (failure != nullptr) {
      *failure = std::string("cudaGetDevice failed before cuModuleLoadDataEx: ") + cudaGetErrorString(getDeviceErr);
    }
    DSP_DIAG(COMPILE, "GpuKernelLauncher::loadPtxModule: cudaGetDevice failed: %s", cudaGetErrorString(getDeviceErr));
    return nullptr;
  }

  CUdevice cuDev = 0;
  bool didPush = false;
  if (cuDeviceGet(&cuDev, currentDev) == CUDA_SUCCESS) {
    CUcontext existingCtx = nullptr;
    cuCtxGetCurrent(&existingCtx);
    if (!existingCtx) {
      CUcontext primaryCtx = nullptr;
      if (cuDevicePrimaryCtxRetain(&primaryCtx, cuDev) == CUDA_SUCCESS && primaryCtx) {
        if (cuCtxPushCurrent(primaryCtx) == CUDA_SUCCESS) {
          didPush = true;
        } else {
          cuDevicePrimaryCtxRelease(cuDev);
        }
      }
    }
  }

  CUmodule module = nullptr;
  char jitErr[8192];
  char jitInfo[8192];
  std::memset(jitErr, 0, sizeof(jitErr));
  std::memset(jitInfo, 0, sizeof(jitInfo));

  CUjit_option options[] = {
      CU_JIT_ERROR_LOG_BUFFER,
      CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
      CU_JIT_INFO_LOG_BUFFER,
      CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
      CU_JIT_GENERATE_LINE_INFO
  };
  void* optionValues[] = {
      jitErr,
      reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(jitErr))),
      jitInfo,
      reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(jitInfo))),
      reinterpret_cast<void*>(static_cast<uintptr_t>(generateLineInfo ? 1 : 0))
  };

  CUresult res = cuModuleLoadDataEx(
      &module, image, static_cast<unsigned int>(sizeof(options) / sizeof(options[0])),
      options, optionValues);

  // Pop the pushed context regardless of load outcome.
  if (didPush) {
    CUcontext popped = nullptr;
    cuCtxPopCurrent(&popped);
    cuDevicePrimaryCtxRelease(cuDev);
  }

  if (res != CUDA_SUCCESS) {
    const char* errStr = driverErrorString(static_cast<int>(res));
    const std::string reason = std::string("cuModuleLoadDataEx failed: ") + errStr +
                               "; JIT error log: " + (jitErr[0] ? jitErr : "<empty>") +
                               ptxErrorLines(image, imageSize, jitErr);
    if (failure != nullptr) *failure = reason;
    DSP_DIAG(COMPILE, "GpuKernelLauncher::loadPtxModule: %s; JIT info log: %s; image size: %zu bytes",
             reason.c_str(), jitInfo[0] ? jitInfo : "<empty>", imageSize);
    return nullptr;
  }
  return static_cast<void*>(module);
}

int cudaDriverVersion() {
  int version = 0;
  if (cuDriverGetVersion(&version) != CUDA_SUCCESS) return 0;
  return version;
}

bool compilePtxToCubin(const char* ptx, size_t ptxSize, std::vector<char>& cubin, std::string* failure,
                       bool generateLineInfo) {
  cubin.clear();
  if (!ptx || ptxSize == 0) {
    if (failure != nullptr) *failure = "empty PTX image";
    return false;
  }

  int currentDev = -1;
  const cudaError_t getDeviceErr = cudaGetDevice(&currentDev);
  if (getDeviceErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaErrorNoexcept(getDeviceErr, "GpuKernelLauncher.cu: compilePtxToCubin cudaGetDevice");
    if (failure != nullptr) {
      *failure = std::string("cudaGetDevice failed before cuLinkCreate: ") + cudaGetErrorString(getDeviceErr);
    }
    return false;
  }

  CUdevice cuDev = 0;
  bool didPush = false;
  if (cuDeviceGet(&cuDev, currentDev) == CUDA_SUCCESS) {
    CUcontext existingCtx = nullptr;
    cuCtxGetCurrent(&existingCtx);
    if (!existingCtx) {
      CUcontext primaryCtx = nullptr;
      if (cuDevicePrimaryCtxRetain(&primaryCtx, cuDev) == CUDA_SUCCESS && primaryCtx) {
        if (cuCtxPushCurrent(primaryCtx) == CUDA_SUCCESS) {
          didPush = true;
        } else {
          cuDevicePrimaryCtxRelease(cuDev);
        }
      }
    }
  }
  struct CtxPopGuard {
    bool active;
    CUdevice dev;
    ~CtxPopGuard() {
      if (active) {
        CUcontext popped = nullptr;
        cuCtxPopCurrent(&popped);
        cuDevicePrimaryCtxRelease(dev);
      }
    }
  } ctxGuard{didPush, cuDev};

  char jitErr[8192];
  char jitInfo[8192];
  std::memset(jitErr, 0, sizeof(jitErr));
  std::memset(jitInfo, 0, sizeof(jitInfo));

  CUjit_option options[] = {
      CU_JIT_ERROR_LOG_BUFFER,
      CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
      CU_JIT_INFO_LOG_BUFFER,
      CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
      CU_JIT_GENERATE_LINE_INFO
  };
  void* optionValues[] = {
      jitErr,
      reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(jitErr))),
      jitInfo,
      reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(jitInfo))),
      reinterpret_cast<void*>(static_cast<uintptr_t>(generateLineInfo ? 1 : 0))
  };

  CUlinkState linkState = nullptr;
  CUresult res = cuLinkCreate(static_cast<unsigned int>(sizeof(options) / sizeof(options[0])),
                              options, optionValues, &linkState);
  if (res != CUDA_SUCCESS || linkState == nullptr) {
    if (failure != nullptr) {
      *failure = std::string("cuLinkCreate failed: ") + driverErrorString(static_cast<int>(res)) +
                 "; JIT error log: " + (jitErr[0] ? jitErr : "<empty>");
    }
    return false;
  }
  struct LinkDestroyGuard {
    CUlinkState state;
    ~LinkDestroyGuard() {
      if (state != nullptr) cuLinkDestroy(state);
    }
  } linkGuard{linkState};

  // Copy into a NUL-terminated buffer without reading past ptx + ptxSize.
  std::string ptxBuf(ptx, ptxSize);
  res = cuLinkAddData(linkState, CU_JIT_INPUT_PTX, const_cast<char*>(ptxBuf.c_str()), ptxBuf.size() + 1,
                      "ptx_module.ptx", 0, nullptr, nullptr);
  if (res != CUDA_SUCCESS) {
    if (failure != nullptr) {
      *failure = std::string("cuLinkAddData(PTX) failed: ") + driverErrorString(static_cast<int>(res)) +
                 "; JIT error log: " + (jitErr[0] ? jitErr : "<empty>") +
                 ptxErrorLines(ptx, ptxSize, jitErr);
    }
    return false;
  }

  void* cubinOut = nullptr;
  size_t cubinSize = 0;
  res = cuLinkComplete(linkState, &cubinOut, &cubinSize);
  if (res != CUDA_SUCCESS || cubinOut == nullptr || cubinSize == 0) {
    if (failure != nullptr) {
      *failure = std::string("cuLinkComplete failed: ") + driverErrorString(static_cast<int>(res)) +
                 "; JIT error log: " + (jitErr[0] ? jitErr : "<empty>");
    }
    return false;
  }

  const auto* bytes = static_cast<const char*>(cubinOut);
  cubin.assign(bytes, bytes + cubinSize);
  return true;
}

void* getKernelFunc(void* module, const char* kernelName, std::string* failure) {
  if (!module || !kernelName) {
    if (failure != nullptr) *failure = "null module or kernel name";
    return nullptr;
  }

  CUfunction func = nullptr;
  CUresult res = cuModuleGetFunction(&func, static_cast<CUmodule>(module), kernelName);
  if (res != CUDA_SUCCESS) {
    const std::string reason = std::string("cuModuleGetFunction('") + kernelName + "') failed: " +
                               driverErrorString(static_cast<int>(res));
    if (failure != nullptr) *failure = reason;
    DSP_DIAG(COMPILE, "GpuKernelLauncher::getKernelFunc: %s", reason.c_str());
    return nullptr;
  }
  // Configure SMEM carveout for kernels with large static shared memory (>24 KB/CTA,
  // e.g. double-buffered cp.async 16x8 prefill PTX matmuls using ~25.3 KB/CTA). On
  // Ampere/Ada, the default 48 KB carveout caps >24 KB CTAs to 1/SM (4 warps/SM); opting
  // into MaxShared (100 KB) unlocks 3 CTAs/SM (12 warps/SM) while leaving <=24 KB decode
  // kernels on the default 80 KB L1-rich carveout (where 18-22 KB CTAs already run 2/SM).
  int staticSmemBytes = 0;
  if (cuFuncGetAttribute(&staticSmemBytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func) == CUDA_SUCCESS &&
      staticSmemBytes > 24576) {
    (void)cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                             CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
  }
  return static_cast<void*>(func);
}

const char* driverErrorString(int result) {
  const char* errStr = nullptr;
  cuGetErrorString(static_cast<CUresult>(result), &errStr);
  return errStr != nullptr ? errStr : "unknown";
}

int launch(void* func,
           unsigned int gridX, unsigned int gridY, unsigned int gridZ,
           unsigned int blockX, unsigned int blockY, unsigned int blockZ,
           unsigned int sharedMem, void* stream, void** args, bool cooperative) {
  if (!func) return static_cast<int>(CUDA_ERROR_INVALID_HANDLE);
  const CUresult res = cooperative
      ? cuLaunchCooperativeKernel(static_cast<CUfunction>(func), gridX, gridY, gridZ, blockX, blockY, blockZ,
                                  sharedMem, static_cast<CUstream>(stream), args)
      : cuLaunchKernel(static_cast<CUfunction>(func), gridX, gridY, gridZ, blockX, blockY, blockZ,
                       sharedMem, static_cast<CUstream>(stream), args, nullptr);
  return static_cast<int>(res);
}

bool launchKernel(void* func,
                  unsigned int gridX, unsigned int gridY, unsigned int gridZ,
                  unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                  unsigned int sharedMem, void* stream,
                  void** args, int numArgs) {
  if (!func) return false;

  // Static shared memory is capped at 48 KiB per block unless the function first
  // opts in via CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES; without this,
  // cuLaunchKernel below fails with CUDA_ERROR_INVALID_VALUE for any NVRTC/PTX
  // kernel that declares more than 48 KiB of dynamic shared memory.
  // kernelspec::requestCudaDynamicSharedMemory (DeviceProfile.h/.cpp) is the ONE
  // shared choke point both CUDA-targeting GPU JIT lanes use for this -- the
  // Triton lane's configureCudaKernelSharedMemory (TritonGraphBackend_internal.h)
  // calls the same function, so the opt-in rule and the device's ceiling query are
  // never duplicated.
  if (sharedMem > 49152u) {
    int currentDevice = 0;
    cudaError_t getDeviceErr = cudaGetDevice(&currentDevice);
    std::string reason;
    bool ok = getDeviceErr == cudaSuccess;
    if (!ok) {
      // launchKernel is the NVRTC/PTX JIT lane's kernel-launch entry point and is
      // reachable while a CUDA graph is being captured; record rather than throw so an
      // in-flight capture is never aborted. ok=false below is the existing handling.
      DebugHelper::clearExpectedCudaErrorNoexcept(getDeviceErr,
          "GpuKernelLauncher.cu: launchKernel cudaGetDevice");
      reason = std::string("cudaGetDevice failed: ") + cudaGetErrorString(getDeviceErr);
    } else {
      ok = sd::kernelspec::requestCudaDynamicSharedMemory(func, static_cast<sd::LongType>(sharedMem),
                                                          currentDevice, &reason);
    }
    if (!ok) {
      DSP_DIAG(EXECUTE, "GpuKernelLauncher::launchKernel: dynamic shared memory request failed: %s",
               reason.c_str());
      return false;
    }
  }

  const int res = launch(func, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMem, stream, args, false);
  if (res != CUDA_SUCCESS) {
    DSP_DIAG(EXECUTE, "GpuKernelLauncher::launchKernel: cuLaunchKernel failed: %s (code=%d)",
             driverErrorString(res), res);
    return false;
  }
  return true;
}

void unloadModule(void* module) {
  if (!module) return;
  DSP_DIAG(EXECUTE, "GpuKernelLauncher: cuModuleUnload module=%p", module);
  cuModuleUnload(static_cast<CUmodule>(module));
}

bool releaseCapturedModule(void* module) {
  if (module == nullptr || !modreg::releaseFromHandle(module)) return false;
  unloadModule(module);
  return true;
}

}  // namespace GpuKernelLauncher
}  // namespace graph
}  // namespace sd

