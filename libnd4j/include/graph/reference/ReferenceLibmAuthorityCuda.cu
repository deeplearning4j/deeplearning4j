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

// CUDA-only translation unit (auto-admitted by the unconditional
// graph/*.cu glob inside MainBuildFlow.cmake's if(SD_CUDA) branch -- the
// same mechanism graph/gpu/Triton*.cu already use, ADR-0141 W1's own
// precedent for this file family). Also covers ZLUDA: ZLUDA stays SD_CUDA
// (backend-coverage.md), so this kernel runs unmodified under ZLUDA's
// CUDA/PTX ABI.

#include <graph/reference/ReferenceLibmAuthority.h>

#if defined(SD_CUDA)

#include <execution/cuda/LaunchDims.h>
#include <system/op_boilerplate.h>

#include <cuda_runtime.h>

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

namespace {

// Temporarily relax the calling thread's CUDA stream capture mode so
// constant-folding calls (foldOnReferenceLane -> describeRowGraph ->
// slotCompilationIArgs / segmentEmissionIdentity) that execute while another
// stream on this thread is capturing a CUDA graph never record nodes into the
// capturing stream, never bake transient host pointers into a captured graph,
// and never fail with cudaErrorStreamCaptureUnsupported.
struct ScopedRelaxedCaptureMode {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeGlobal;
  bool exchanged = false;

  ScopedRelaxedCaptureMode() {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
      prev = mode;
      exchanged = true;
    }
  }

  ~ScopedRelaxedCaptureMode() {
    if (exchanged) {
      cudaStreamCaptureMode restore = prev;
      cudaThreadExchangeStreamCaptureMode(&restore);
    }
  }
};

struct ReferenceLibmDeviceScratch {
  cudaStream_t stream = nullptr;
  void* devA = nullptr;
  size_t capA = 0;
  void* devB = nullptr;
  size_t capB = 0;
  void* devOut = nullptr;
  size_t capOut = 0;
};

void ensureDeviceBuffer(void*& ptr, size_t& cap, size_t bytes, const char* what) {
  if (bytes <= cap && ptr != nullptr) return;
  if (ptr != nullptr) {
    cudaFree(ptr);
    ptr = nullptr;
    cap = 0;
  }
  const cudaError_t err = cudaMalloc(&ptr, bytes);
  if (err != cudaSuccess) {
    THROW_EXCEPTION((std::string(what) + ": cudaMalloc failed: " + cudaGetErrorString(err)).c_str());
  }
  cap = bytes;
}

ReferenceLibmDeviceScratch& acquireDeviceScratch(int device) {
  // Intentionally heap-leaked so process shutdown never calls CUDA runtime
  // teardown APIs after the CUDA driver has already unloaded.
  static auto* byDevice = new std::unordered_map<int, ReferenceLibmDeviceScratch>();
  auto& scratch = (*byDevice)[device];
  if (scratch.stream == nullptr) {
    const cudaError_t err = cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
      THROW_EXCEPTION(
          (std::string("referenceLibmAuthority: cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(err))
              .c_str());
    }
  }
  return scratch;
}

std::mutex& referenceLibmCudaMutex() {
  static auto* mtx = new std::mutex();
  return *mtx;
}

}  // namespace

// Grid-stride kernels calling the SAME refLibmAuthorityUnaryAt/BinaryAt
// templates (ReferenceLibmAuthority.h) the CPU host loop calls -- one
// switch, shared via SD_HOST_DEVICE, not a second copy kept in sync by
// hand.
template <typename T>
SD_KERNEL void referenceLibmAuthorityUnaryKernel(ExprOp op, const T* in, T* out, LongType n) {
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    out[i] = refLibmAuthorityUnaryAt<T>(op, in[i]);
  }
}

template <typename T>
SD_KERNEL void referenceLibmAuthorityBinaryKernel(ExprOp op, const T* a, const T* b, T* out, LongType n) {
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    out[i] = refLibmAuthorityBinaryAt<T>(op, a[i], b[i]);
  }
}

// Evaluates reference libm leaves on a private, non-blocking, per-device CUDA
// stream under cudaStreamCaptureModeRelaxed. RowGraph constant folding
// (foldOnReferenceLane) can reach this authority both from parallel Triton
// compile worker threads and while the calling thread is capturing a CUDA graph
// on its default stream; isolating stream + device scratch prevents any node or
// transient host buffer address from ever being recorded into a captured graph.
void launchReferenceLibmUnaryCuda(ExprOp op, DataType computeType, const double* in, double* out, size_t n) {
  if (n == 0) return;
  std::lock_guard<std::mutex> lock(referenceLibmCudaMutex());
  ScopedRelaxedCaptureMode relaxedCapture;

  int device = 0;
  const cudaError_t devErr = cudaGetDevice(&device);
  if (devErr != cudaSuccess) {
    THROW_EXCEPTION(
        (std::string("referenceLibmAuthorityUnary: cudaGetDevice failed: ") + cudaGetErrorString(devErr)).c_str());
  }
  auto& scratch = acquireDeviceScratch(device);
  const dim3 launchDims = getLaunchDims("reference_libm_authority");

  if (computeType == DataType::DOUBLE) {
    const size_t bytes = n * sizeof(double);
    ensureDeviceBuffer(scratch.devA, scratch.capA, bytes, "referenceLibmAuthorityUnary(devIn)");
    ensureDeviceBuffer(scratch.devOut, scratch.capOut, bytes, "referenceLibmAuthorityUnary(devOut)");
    auto* devIn = reinterpret_cast<double*>(scratch.devA);
    auto* devOut = reinterpret_cast<double*>(scratch.devOut);
    cudaError_t err = cudaMemcpyAsync(devIn, in, bytes, cudaMemcpyHostToDevice, scratch.stream);
    if (err != cudaSuccess) {
      THROW_EXCEPTION(
          (std::string("referenceLibmAuthorityUnary: H2D copy failed: ") + cudaGetErrorString(err)).c_str());
    }
    referenceLibmAuthorityUnaryKernel<double><<<launchDims.x, launchDims.y, launchDims.z, scratch.stream>>>(
        op, devIn, devOut, static_cast<LongType>(n));
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      THROW_EXCEPTION(
          (std::string("referenceLibmAuthorityUnaryKernel failed: ") + cudaGetErrorString(err)).c_str());
    }
    err = cudaMemcpyAsync(out, devOut, bytes, cudaMemcpyDeviceToHost, scratch.stream);
    if (err != cudaSuccess) {
      THROW_EXCEPTION(
          (std::string("referenceLibmAuthorityUnary: D2H copy failed: ") + cudaGetErrorString(err)).c_str());
    }
    err = cudaStreamSynchronize(scratch.stream);
    if (err != cudaSuccess) {
      THROW_EXCEPTION(
          (std::string("referenceLibmAuthorityUnary: stream sync failed: ") + cudaGetErrorString(err)).c_str());
    }
    return;
  }

  std::vector<float> hostIn(n);
  for (size_t i = 0; i < n; ++i) hostIn[i] = static_cast<float>(in[i]);
  const size_t bytes = n * sizeof(float);
  ensureDeviceBuffer(scratch.devA, scratch.capA, bytes, "referenceLibmAuthorityUnary(devIn)");
  ensureDeviceBuffer(scratch.devOut, scratch.capOut, bytes, "referenceLibmAuthorityUnary(devOut)");
  auto* devIn = reinterpret_cast<float*>(scratch.devA);
  auto* devOut = reinterpret_cast<float*>(scratch.devOut);
  cudaError_t err = cudaMemcpyAsync(devIn, hostIn.data(), bytes, cudaMemcpyHostToDevice, scratch.stream);
  if (err != cudaSuccess) {
    THROW_EXCEPTION((std::string("referenceLibmAuthorityUnary: H2D copy failed: ") + cudaGetErrorString(err)).c_str());
  }
  referenceLibmAuthorityUnaryKernel<float><<<launchDims.x, launchDims.y, launchDims.z, scratch.stream>>>(
      op, devIn, devOut, static_cast<LongType>(n));
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    THROW_EXCEPTION((std::string("referenceLibmAuthorityUnaryKernel failed: ") + cudaGetErrorString(err)).c_str());
  }
  std::vector<float> hostOut(n);
  err = cudaMemcpyAsync(hostOut.data(), devOut, bytes, cudaMemcpyDeviceToHost, scratch.stream);
  if (err != cudaSuccess) {
    THROW_EXCEPTION((std::string("referenceLibmAuthorityUnary: D2H copy failed: ") + cudaGetErrorString(err)).c_str());
  }
  err = cudaStreamSynchronize(scratch.stream);
  if (err != cudaSuccess) {
    THROW_EXCEPTION(
        (std::string("referenceLibmAuthorityUnary: stream sync failed: ") + cudaGetErrorString(err)).c_str());
  }
  for (size_t i = 0; i < n; ++i) out[i] = static_cast<double>(hostOut[i]);
}

void launchReferenceLibmBinaryCuda(ExprOp op, DataType computeType, const double* a, const double* b, double* out,
                                   size_t n) {
  if (n == 0) return;
  std::lock_guard<std::mutex> lock(referenceLibmCudaMutex());
  ScopedRelaxedCaptureMode relaxedCapture;

  int device = 0;
  const cudaError_t devErr = cudaGetDevice(&device);
  if (devErr != cudaSuccess) {
    THROW_EXCEPTION(
        (std::string("referenceLibmAuthorityBinary: cudaGetDevice failed: ") + cudaGetErrorString(devErr)).c_str());
  }
  auto& scratch = acquireDeviceScratch(device);
  const dim3 launchDims = getLaunchDims("reference_libm_authority");

  if (computeType == DataType::DOUBLE) {
    const size_t bytes = n * sizeof(double);
    ensureDeviceBuffer(scratch.devA, scratch.capA, bytes, "referenceLibmAuthorityBinary(devA)");
    ensureDeviceBuffer(scratch.devB, scratch.capB, bytes, "referenceLibmAuthorityBinary(devB)");
    ensureDeviceBuffer(scratch.devOut, scratch.capOut, bytes, "referenceLibmAuthorityBinary(devOut)");
    auto* devA = reinterpret_cast<double*>(scratch.devA);
    auto* devB = reinterpret_cast<double*>(scratch.devB);
    auto* devOut = reinterpret_cast<double*>(scratch.devOut);
    cudaError_t err = cudaMemcpyAsync(devA, a, bytes, cudaMemcpyHostToDevice, scratch.stream);
    if (err != cudaSuccess) {
      THROW_EXCEPTION(
          (std::string("referenceLibmAuthorityBinary: H2D(a) failed: ") + cudaGetErrorString(err)).c_str());
    }
    err = cudaMemcpyAsync(devB, b, bytes, cudaMemcpyHostToDevice, scratch.stream);
    if (err != cudaSuccess) {
      THROW_EXCEPTION(
          (std::string("referenceLibmAuthorityBinary: H2D(b) failed: ") + cudaGetErrorString(err)).c_str());
    }
    referenceLibmAuthorityBinaryKernel<double><<<launchDims.x, launchDims.y, launchDims.z, scratch.stream>>>(
        op, devA, devB, devOut, static_cast<LongType>(n));
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      THROW_EXCEPTION(
          (std::string("referenceLibmAuthorityBinaryKernel failed: ") + cudaGetErrorString(err)).c_str());
    }
    err = cudaMemcpyAsync(out, devOut, bytes, cudaMemcpyDeviceToHost, scratch.stream);
    if (err != cudaSuccess) {
      THROW_EXCEPTION(
          (std::string("referenceLibmAuthorityBinary: D2H copy failed: ") + cudaGetErrorString(err)).c_str());
    }
    err = cudaStreamSynchronize(scratch.stream);
    if (err != cudaSuccess) {
      THROW_EXCEPTION(
          (std::string("referenceLibmAuthorityBinary: stream sync failed: ") + cudaGetErrorString(err)).c_str());
    }
    return;
  }

  std::vector<float> hostA(n), hostB(n);
  for (size_t i = 0; i < n; ++i) {
    hostA[i] = static_cast<float>(a[i]);
    hostB[i] = static_cast<float>(b[i]);
  }
  const size_t bytes = n * sizeof(float);
  ensureDeviceBuffer(scratch.devA, scratch.capA, bytes, "referenceLibmAuthorityBinary(devA)");
  ensureDeviceBuffer(scratch.devB, scratch.capB, bytes, "referenceLibmAuthorityBinary(devB)");
  ensureDeviceBuffer(scratch.devOut, scratch.capOut, bytes, "referenceLibmAuthorityBinary(devOut)");
  auto* devA = reinterpret_cast<float*>(scratch.devA);
  auto* devB = reinterpret_cast<float*>(scratch.devB);
  auto* devOut = reinterpret_cast<float*>(scratch.devOut);
  cudaError_t err = cudaMemcpyAsync(devA, hostA.data(), bytes, cudaMemcpyHostToDevice, scratch.stream);
  if (err != cudaSuccess) {
    THROW_EXCEPTION((std::string("referenceLibmAuthorityBinary: H2D(a) failed: ") + cudaGetErrorString(err)).c_str());
  }
  err = cudaMemcpyAsync(devB, hostB.data(), bytes, cudaMemcpyHostToDevice, scratch.stream);
  if (err != cudaSuccess) {
    THROW_EXCEPTION((std::string("referenceLibmAuthorityBinary: H2D(b) failed: ") + cudaGetErrorString(err)).c_str());
  }
  referenceLibmAuthorityBinaryKernel<float><<<launchDims.x, launchDims.y, launchDims.z, scratch.stream>>>(
      op, devA, devB, devOut, static_cast<LongType>(n));
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    THROW_EXCEPTION((std::string("referenceLibmAuthorityBinaryKernel failed: ") + cudaGetErrorString(err)).c_str());
  }
  std::vector<float> hostOut(n);
  err = cudaMemcpyAsync(hostOut.data(), devOut, bytes, cudaMemcpyDeviceToHost, scratch.stream);
  if (err != cudaSuccess) {
    THROW_EXCEPTION(
        (std::string("referenceLibmAuthorityBinary: D2H copy failed: ") + cudaGetErrorString(err)).c_str());
  }
  err = cudaStreamSynchronize(scratch.stream);
  if (err != cudaSuccess) {
    THROW_EXCEPTION(
        (std::string("referenceLibmAuthorityBinary: stream sync failed: ") + cudaGetErrorString(err)).c_str());
  }
  for (size_t i = 0; i < n; ++i) out[i] = static_cast<double>(hostOut[i]);
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // SD_CUDA
