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

#ifndef LIBND4J_GPU_KERNEL_LAUNCHER_H
#define LIBND4J_GPU_KERNEL_LAUNCHER_H

#include <system/common.h>

#include <cstddef>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * The one CUDA driver module runtime (ADR-0191 phase 3): load, function
 * lookup, launch and unload of every CUDA module the graph engines produce.
 * Triton's NVIDIA path (TritonTargetDispatch), NVRTC, PTX and the capture
 * teardown paths all call these; nothing else calls cuModuleLoadDataEx,
 * cuModuleGetFunction, cuLaunchKernel, cuLaunchCooperativeKernel or
 * cuModuleUnload.
 *
 * The ABI is void* / int so host-compiled translation units need no cuda.h.
 * Builds without SD_CUDA (Level Zero compiles TritonTargetDispatch.cpp) get
 * inline stubs that fail every load and launch.
 */
namespace GpuKernelLauncher {

#ifdef SD_CUDA

  /**
   * Load a PTX or CUBIN image into a CUmodule via cuModuleLoadDataEx, on the
   * current device's primary context (retained and pushed only when the
   * calling thread has no current driver context, then popped and released).
   * @param image             PTX text (null-terminated) or CUBIN bytes
   * @param imageSize         Bytes in image (excluding a PTX terminator)
   * @param failure           When non-null and the load fails, receives the
   *                          driver error, the JIT error log and the PTX
   *                          lines that log names
   * @param generateLineInfo  CU_JIT_GENERATE_LINE_INFO
   * @return Opaque CUmodule handle, or nullptr on failure
   */
  void* loadPtxModule(const char* image, size_t imageSize, std::string* failure = nullptr,
                      bool generateLineInfo = false);

  /** Query cuDriverGetVersion() (0 on failure). */
  int cudaDriverVersion();

  /**
   * Compile PTX text to a target-native CUBIN via the CUDA driver linker
   * (cuLinkCreate + cuLinkAddData(CU_JIT_INPUT_PTX) + cuLinkComplete) so
   * PtxGraphBackend can reuse compiled SASS across repeated layers and
   * processes via in-memory and JitArtifactDiskCache tiers.
   */
  bool compilePtxToCubin(const char* ptx, size_t ptxSize, std::vector<char>& cubin,
                         std::string* failure = nullptr, bool generateLineInfo = false);

  /**
   * Get a kernel function handle from a loaded module.
   * @param failure  When non-null and the lookup fails, receives the driver error
   * @return Opaque CUfunction handle, or nullptr on failure
   */
  void* getKernelFunc(void* module, const char* kernelName, std::string* failure = nullptr);

  /**
   * cuLaunchKernel, or cuLaunchCooperativeKernel when `cooperative`.
   * No dynamic-shared-memory opt-in: the caller has configured the function.
   * @return the driver result (0 = CUDA_SUCCESS)
   */
  int launch(void* func,
             unsigned int gridX, unsigned int gridY, unsigned int gridZ,
             unsigned int blockX, unsigned int blockY, unsigned int blockZ,
             unsigned int sharedMem, void* stream, void** args, bool cooperative);

  /** cuGetErrorString for a driver result; never null. */
  const char* driverErrorString(int result);

  /**
   * Launch with the >48 KiB dynamic-shared-memory opt-in
   * (kernelspec::requestCudaDynamicSharedMemory) applied first. NVRTC/PTX
   * entry point; Triton opts in once at load and calls launch().
   * @return true on success
   */
  bool launchKernel(void* func,
                    unsigned int gridX, unsigned int gridY, unsigned int gridZ,
                    unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                    unsigned int sharedMem, void* stream,
                    void** args, int numArgs);

  /** cuModuleUnload. Null is a no-op. */
  void unloadModule(void* module);

  /**
   * A replay handle or a discarded capture drops its retain on a captured
   * module (modreg::releaseFromHandle). Unloads the module when that was the
   * last holder and its owning cache already released it.
   * @return true when the module was unloaded
   */
  bool releaseCapturedModule(void* module);

#else

  inline void* loadPtxModule(const char*, size_t, std::string* failure = nullptr, bool = false) {
    if (failure != nullptr) *failure = "CUDA module loading requires a CUDA build";
    return nullptr;
  }
  inline int cudaDriverVersion() { return 0; }
  inline bool compilePtxToCubin(const char*, size_t, std::vector<char>& cubin, std::string* failure = nullptr,
                                bool = false) {
    cubin.clear();
    if (failure != nullptr) *failure = "CUDA PTX linking requires a CUDA build";
    return false;
  }
  inline void* getKernelFunc(void*, const char*, std::string* failure = nullptr) {
    if (failure != nullptr) *failure = "CUDA module loading requires a CUDA build";
    return nullptr;
  }
  inline int launch(void*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                    unsigned int, void*, void**, bool) {
    return -1;
  }
  inline const char* driverErrorString(int) { return "n/a (no CUDA)"; }
  inline bool launchKernel(void*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                           unsigned int, unsigned int, void*, void**, int) {
    return false;
  }
  inline void unloadModule(void*) {}
  inline bool releaseCapturedModule(void*) { return false; }

#endif  // SD_CUDA

}  // namespace GpuKernelLauncher

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GPU_KERNEL_LAUNCHER_H
