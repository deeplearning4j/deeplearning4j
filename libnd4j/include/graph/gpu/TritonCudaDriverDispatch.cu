/* ******************************************************************************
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

//
// CUDA implementations for TritonCudaDriverDispatch.h.
// All CUDA Driver API and Runtime API calls used by Triton .cpp files live here.
// This file is compiled by NVCC only on CUDA builds (SD_CUDA defined).
//

#include <graph/DspDiagnostics.h>
#include <graph/gpu/TritonCudaDriverDispatch.h>

#ifdef SD_CUDA

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstring>

namespace sd {
namespace graph {

// ─── Runtime API: device queries ───────────────────────────────────────────

int tritonGetCurrentDevice() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
  return dev;
}

int tritonGetDeviceCount() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
  return count;
}

const char* tritonCudaRtErrorString(int errorCode) {
  return cudaGetErrorString(static_cast<cudaError_t>(errorCode));
}

int tritonClearRtLastError() {
  return static_cast<int>(cudaGetLastError());
}

int tritonCudaDeviceGetAttribute(int* value, int attrib, int device) {
  return static_cast<int>(
      cudaDeviceGetAttribute(value, static_cast<cudaDeviceAttr>(attrib), device));
}

int tritonGetDeviceProperties(int device, char* name, int nameLen, int* smMajor, int* smMinor) {
  cudaDeviceProp props;
  cudaError_t err = cudaGetDeviceProperties(&props, device);
  if (err != cudaSuccess) return static_cast<int>(err);
  if (name && nameLen > 0) {
    strncpy(name, props.name, static_cast<size_t>(nameLen - 1));
    name[nameLen - 1] = '\0';
  }
  if (smMajor) *smMajor = props.major;
  if (smMinor) *smMinor = props.minor;
  return 0;
}

// Module load, function lookup, launch, unload and the driver-context ensure
// live in GpuKernelLauncher.cu, the one CUDA driver module runtime.

int tritonGetDriverErrorString(int code, const char** errStr) {
  return static_cast<int>(cuGetErrorString(static_cast<CUresult>(code), errStr));
}

// ─── Driver API: kernel attributes ─────────────────────────────────────────

int tritonFuncSetAttribute(void* func, int attrib, int value) {
  return static_cast<int>(
      cuFuncSetAttribute(static_cast<CUfunction>(func),
                         static_cast<CUfunction_attribute>(attrib),
                         value));
}

// ─── Driver API: occupancy ──────────────────────────────────────────────────

int tritonDriverDeviceGetAttribute(int* value, int attrib, int deviceOrdinal) {
  CUdevice dev = 0;
  CUresult devRes = cuDeviceGet(&dev, deviceOrdinal);
  if (devRes != CUDA_SUCCESS) return static_cast<int>(devRes);
  return static_cast<int>(
      cuDeviceGetAttribute(value, static_cast<CUdevice_attribute>(attrib), dev));
}

int tritonOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks,
                                                     void* func,
                                                     int blockSize,
                                                     size_t dynSharedMemPerBlock) {
  return static_cast<int>(
      cuOccupancyMaxActiveBlocksPerMultiprocessor(
          numBlocks,
          static_cast<CUfunction>(func),
          blockSize,
          dynSharedMemPerBlock));
}

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
