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

#pragma once

#include <cuda_runtime_api.h>
#include <system/common.h>

namespace sd {

// Portable cudaStreamGetDevice: CUDA 12.8+ exposes cudaStreamGetDevice natively.
// On CUDA < 12.8 (e.g. CUDA 12.6), query the stream's owning device via the CUDA
// driver entry points exposed by libcudart (no direct libcuda link dependency):
//   1. Prefer cuStreamGetDevice when the host driver is >= R570 (CUDA 12.8+).
//   2. Fall back to cuStreamGetCtx + cuCtxPushCurrent + cuCtxGetDevice + cuCtxPopCurrent
//      (available since CUDA 9.2), restoring the caller's context before returning.
SD_INLINE cudaError_t cudaStreamGetDeviceCompat(cudaStream_t stream, int* device) {
  if (device == nullptr) return cudaErrorInvalidValue;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  return cudaStreamGetDevice(stream, device);
#else
  if (stream == nullptr || stream == cudaStreamPerThread || stream == cudaStreamLegacy) {
    return cudaGetDevice(device);
  }
  using CuResult = int;
  constexpr CuResult kCudaSuccess = 0;
  constexpr CuResult kCudaErrorStreamCaptureUnsupported = 900;
  constexpr CuResult kCudaErrorStreamCaptureInvalidated = 901;
  using CuStreamGetDeviceFn = CuResult(CUDARTAPI*)(cudaStream_t, int*);
  using CuStreamGetCtxFn = CuResult(CUDARTAPI*)(cudaStream_t, void**);
  using CuCtxPushCurrentFn = CuResult(CUDARTAPI*)(void*);
  using CuCtxPopCurrentFn = CuResult(CUDARTAPI*)(void**);
  using CuCtxGetDeviceFn = CuResult(CUDARTAPI*)(int*);

  struct DriverFns {
    CuStreamGetDeviceFn streamGetDevice = nullptr;
    CuStreamGetCtxFn streamGetCtx = nullptr;
    CuCtxPushCurrentFn ctxPush = nullptr;
    CuCtxPopCurrentFn ctxPop = nullptr;
    CuCtxGetDeviceFn ctxGetDevice = nullptr;

    DriverFns() {
      void* fn = nullptr;
      if (cudaGetDriverEntryPoint("cuStreamGetDevice", &fn, cudaEnableDefault, nullptr) == cudaSuccess &&
          fn != nullptr) {
        streamGetDevice = reinterpret_cast<CuStreamGetDeviceFn>(fn);
      } else {
        cudaGetLastError();
      }
      fn = nullptr;
      if (cudaGetDriverEntryPoint("cuStreamGetCtx", &fn, cudaEnableDefault, nullptr) == cudaSuccess &&
          fn != nullptr) {
        streamGetCtx = reinterpret_cast<CuStreamGetCtxFn>(fn);
      } else {
        cudaGetLastError();
      }
      fn = nullptr;
      if (cudaGetDriverEntryPoint("cuCtxPushCurrent", &fn, cudaEnableDefault, nullptr) == cudaSuccess &&
          fn != nullptr) {
        ctxPush = reinterpret_cast<CuCtxPushCurrentFn>(fn);
      } else {
        cudaGetLastError();
      }
      fn = nullptr;
      if (cudaGetDriverEntryPoint("cuCtxPopCurrent", &fn, cudaEnableDefault, nullptr) == cudaSuccess &&
          fn != nullptr) {
        ctxPop = reinterpret_cast<CuCtxPopCurrentFn>(fn);
      } else {
        cudaGetLastError();
      }
      fn = nullptr;
      if (cudaGetDriverEntryPoint("cuCtxGetDevice", &fn, cudaEnableDefault, nullptr) == cudaSuccess &&
          fn != nullptr) {
        ctxGetDevice = reinterpret_cast<CuCtxGetDeviceFn>(fn);
      } else {
        cudaGetLastError();
      }
    }
  };

  static const DriverFns fns;
  if (fns.streamGetDevice != nullptr) {
    int dev = -1;
    const CuResult res = fns.streamGetDevice(stream, &dev);
    if (res == kCudaSuccess) {
      *device = dev;
      return cudaSuccess;
    }
    if (res == kCudaErrorStreamCaptureUnsupported) return cudaErrorStreamCaptureUnsupported;
    if (res == kCudaErrorStreamCaptureInvalidated) return cudaErrorStreamCaptureInvalidated;
    return cudaErrorInvalidResourceHandle;
  }
  if (fns.streamGetCtx == nullptr || fns.ctxPush == nullptr || fns.ctxPop == nullptr || fns.ctxGetDevice == nullptr) {
    return cudaErrorNotSupported;
  }
  void* ctx = nullptr;
  const CuResult ctxRes = fns.streamGetCtx(stream, &ctx);
  if (ctxRes != kCudaSuccess) {
    if (ctxRes == kCudaErrorStreamCaptureUnsupported) return cudaErrorStreamCaptureUnsupported;
    if (ctxRes == kCudaErrorStreamCaptureInvalidated) return cudaErrorStreamCaptureInvalidated;
    return cudaErrorInvalidResourceHandle;
  }
  if (ctx == nullptr) return cudaGetDevice(device);
  if (fns.ctxPush(ctx) != kCudaSuccess) return cudaErrorUnknown;
  int dev = -1;
  const CuResult devRes = fns.ctxGetDevice(&dev);
  void* popped = nullptr;
  fns.ctxPop(&popped);
  if (devRes != kCudaSuccess) return cudaErrorUnknown;
  *device = dev;
  return cudaSuccess;
#endif
}

}  // namespace sd
