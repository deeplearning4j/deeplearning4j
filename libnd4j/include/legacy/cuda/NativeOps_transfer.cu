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

/**
 * CUDA primitives behind the DataTransferManager test hooks (legacy/NativeOpsTransferHooks.h): raw
 * cudaMemcpyAsync and cudaMalloc, stream capture on cudaStreamPerThread, and the CUDA runtime's error, pointer
 * and device queries.
 */

#include <cuda_runtime.h>
#include <legacy/NativeOpsTransferHooks.h>
#include <system/common.h>

#include <exception>
#include <functional>
#include <string>

namespace {

void throwIfFailed(const char* hook, const std::string& step, cudaError_t error) {
  if (error == cudaSuccess) return;
  cudaGetLastError();
  const std::string message = std::string(hook) + ": " + step + " failed: " + cudaGetErrorString(error);
  THROW_EXCEPTION(message.c_str());
}

// Runs `call` with `device` current (the current device when negative), then restores the previous device.
cudaError_t onDevice(int device, const std::function<cudaError_t()>& call) {
  int previous = 0;
  cudaError_t error = cudaGetDevice(&previous);
  if (error != cudaSuccess) return error;
  const bool switchDevice = device >= 0 && device != previous;
  if (switchDevice) {
    error = cudaSetDevice(device);
    if (error != cudaSuccess) return error;
  }
  error = call();
  if (switchDevice) {
    const cudaError_t restored = cudaSetDevice(previous);
    if (error == cudaSuccess) error = restored;
  }
  return error;
}

}  // namespace

namespace sd {
namespace transferhooks {

// A copy on a new non-blocking stream, so it is ordered after nothing the manager issued.
// The hook contract is a COMPLETED copy (the caller inspects/uses dst on return) and the private
// stream is destroyed here, so the wait is scoped to that private stream only — never the device
// or the manager's streams. Deliberately raw (not CudaMemoryPool): the hook simulates an
// out-of-band writer the DataTransferManager knows nothing about.
void rawCopy(int device, void* dst, const void* src, size_t bytes) {
  const cudaError_t error = onDevice(device, [&]() {
    cudaStream_t stream = nullptr;
    cudaError_t status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
    if (stream != nullptr) {
      const cudaError_t destroyed = cudaStreamDestroy(stream);
      if (status == cudaSuccess) status = destroyed;
    }
    return status;
  });
  throwIfFailed("dtmTransfer",
                "the raw copy of " + std::to_string(bytes) + " bytes on device " + std::to_string(device), error);
}

void runInStreamCapture(const char* hook, const std::function<void()>& body) {
  throwIfFailed(hook, "cudaStreamBeginCapture",
                cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
  std::exception_ptr bodyFailure;
  std::string bodyMessage;
  try {
    body();
  } catch (const std::exception& e) {
    bodyFailure = std::current_exception();
    bodyMessage = e.what();
  } catch (...) {
    bodyFailure = std::current_exception();
    bodyMessage = "an exception that is not a std::exception";
  }
  cudaGraph_t graph = nullptr;
  const cudaError_t ended = cudaStreamEndCapture(cudaStreamPerThread, &graph);
  if (graph != nullptr) cudaGraphDestroy(graph);
  if (ended != cudaSuccess) {
    cudaGetLastError();
    std::string message = std::string(hook) + ": cudaStreamEndCapture failed: " + cudaGetErrorString(ended);
    if (bodyFailure) message += "; the hook body threw: " + bodyMessage;
    THROW_EXCEPTION(message.c_str());
  }
  if (bodyFailure) std::rethrow_exception(bodyFailure);
}

int takeRuntimeError() { return static_cast<int>(cudaGetLastError()); }

void pointerAttributes(const void* pointer, int* type, int* device) {
  cudaPointerAttributes attributes{};
  throwIfFailed("dtmControl", "cudaPointerGetAttributes", cudaPointerGetAttributes(&attributes, pointer));
  *type = static_cast<int>(attributes.type);
  *device = attributes.device;
}

// Explicit whole-device barrier requested BY NAME by the dtmControl caller (header contract:
// "waits for all work queued on `device`"); the only device-wide sync kept in legacy/cuda.
void synchronizeDevice(int device) {
  throwIfFailed("dtmControl", "cudaDeviceSynchronize on device " + std::to_string(device),
                onDevice(device, []() { return cudaDeviceSynchronize(); }));
}

int currentRuntimeDevice() {
  int current = -1;
  throwIfFailed("dtmControl", "cudaGetDevice", cudaGetDevice(&current));
  return current;
}

// Deliberately runtime-direct (header contract): these hooks hand tests memory the pool does not
// own, to exercise the transfer manager on foreign allocations.
void* rawAllocate(int device, size_t bytes) {
  void* pointer = nullptr;
  throwIfFailed("dtmAllocate", "cudaMalloc of " + std::to_string(bytes) + " bytes on device " + std::to_string(device),
                onDevice(device, [&]() { return cudaMalloc(&pointer, bytes); }));
  return pointer;
}

void rawRelease(int device, void* pointer) {
  throwIfFailed("dtmRelease", "cudaFree on device " + std::to_string(device),
                onDevice(device, [&]() { return cudaFree(pointer); }));
}

}  // namespace transferhooks
}  // namespace sd
