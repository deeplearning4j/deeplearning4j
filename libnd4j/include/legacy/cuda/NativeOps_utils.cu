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
 * Utility functions split from NativeOps.cu to reduce object file size
 * and prevent linker relocation overflow errors in large binaries.
 */

#include <cuda.h>
#include <mutex>
#include <stdexcept>
#include <system/env_functions.h>
#include <system/buffer.h>
#include <legacy/NativeOpExecutioner.h>
#include <legacy/NativeOps.h>
#include <helpers/shape.h>
#include <helpers/DebugHelper.h>
#include <helpers/StringUtils.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ConstantHelper.h>
#include <execution/LaunchContext.h>
#include <execution/AffinityManager.h>
#include <execution/ZludaRuntime.h>
#include <execution/cuda/LaunchDims.h>
#include <loops/special_kernels.h>
#include <system/type_boilerplate.h>
#include <system/op_boilerplate.h>

// External declarations from NativeOps.cu
extern cudaDeviceProp *deviceProperties;
extern bool allowedP2P;
extern bool supportedP2P;

// Forward declarations
void checkP2P();
void enableP2P(bool enable);

////////////////////////////////////////////////////////////////////////
void initializeDevicesAndFunctions() {
  try {
    // NativeOpsHolder, MultiBackendNativeOpsHolder, and backend-local discovery
    // may all enter through this public initialization point. Initialize the
    // process-wide CUDA metadata exactly once so every backend observes the same
    // fully populated table without leaking replacement allocations.
    // The lock is held across the initialization and `initialized` is set only after it succeeds: a failure (reported
    // below) leaves it unset, and the next call through this entry point initializes again. std::call_once's retry
    // after a throw is not relied on (libstdc++ before GCC 14, PR 66146).
    static std::mutex initializationMutex;
    static bool initialized = false;
    std::lock_guard<std::mutex> initializationLock(initializationMutex);
    if (!initialized) {
      sd::zluda::initializeZludaRuntime();
      int devCnt = 0;
      auto deviceCountResult = cudaGetDeviceCount(&devCnt);
      if (deviceCountResult != cudaSuccess) {
        auto message = std::string("initializeDevicesAndFunctions: cudaGetDeviceCount failed: ") +
                       cudaGetErrorString(deviceCountResult);
        sd::DebugHelper::clearExpectedCudaError(deviceCountResult, "initializeDevicesAndFunctions: cudaGetDeviceCount failed");
        throw std::runtime_error(message);
      }

      auto properties = new cudaDeviceProp[devCnt];
      for (int i = 0; i < devCnt; i++) {
        auto propertiesResult = cudaGetDeviceProperties(&properties[i], i);
        if (propertiesResult != cudaSuccess) {
          auto message = std::string("initializeDevicesAndFunctions: cudaGetDeviceProperties(") +
                         std::to_string(i) + ") failed: " + cudaGetErrorString(propertiesResult);
          sd::DebugHelper::clearExpectedCudaError(propertiesResult, "initializeDevicesAndFunctions: cudaGetDeviceProperties failed");
          delete[] properties;
          throw std::runtime_error(message);
        }

        // Keep this phase metadata-only. Forcing context creation or whole-device
        // synchronization here can fail before Java has selected usable devices. Hygiene
        // sweep (propertiesResult already succeeded above): this is the one-time static
        // call_once initializer, before any peer-access/benign-code-producing call could
        // have run on this thread, so nothing benign is left uncleared here.
        sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "initializeDevicesAndFunctions: post-properties hygiene clear");
      }

      deviceProperties = properties;
      initialized = true;

      // Cross-device setup is applied later from AtomicAllocator after Java has
      // detected the usable device list. Startup stays metadata-only here.
    }
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void pullRows(sd::Pointer *extraPointers, OpaqueNDArray x, OpaqueNDArray z, sd::LongType n, OpaqueNDArray indexes, sd::LongType dimension) {
  try {
    // Same operand contract as the Vulkan pullRows (legacy/vulkan/NativeOps_indexing.cpp):
    // n INT64 pull ids, each clamped on device into [0, numberOfTads - 1].
    if (x == nullptr || z == nullptr || indexes == nullptr) {
      THROW_EXCEPTION("pullRows requires non-null arrays");
    }
    if (n < 0 || indexes->lengthOf() < n) {
      THROW_EXCEPTION("pullRows index count is outside the index tensor length");
    }
    if (n == 0) return;
    if (indexes->dataType() != sd::DataType::INT64) {
      THROW_EXCEPTION("pullRows indexes must use INT64 storage");
    }

    // The kernel reads the pull ids from the device buffer, so `indexes` is a
    // read operand too: make its device copy current (copies only when the host
    // side is newer; no unconditional sync).
    x->prepareSpecialUse({z}, {x, indexes});

    cudaStream_t *stream = reinterpret_cast<cudaStream_t *>(extraPointers[1]);
    dim3 launchDims = getLaunchDims("pullRows");
    auto xType = x->dataType();

    auto tadPackX = sd::ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), &dimension, 1);
    auto tadPackZ = sd::ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(), &dimension, 1);
    sd::LongType* zTadShapeInfoBuffer = const_cast<sd::LongType*>(tadPackZ->specialShapeInfo());
    sd::LongType* zTadOffsetsBuffer = const_cast<sd::LongType*>(tadPackZ->specialOffsets());

    BUILD_SINGLE_SELECTOR(xType, sd::pullRowsKernelGeneric,
                          (launchDims, stream, x->specialBuffer(), z->specialBuffer(), n,
                              indexes->specialBufferasT<sd::LongType>(), indexes->specialShapeInfo(),
                              tadPackX->numberOfTads(),
                              const_cast<sd::LongType *>(tadPackX->specialShapeInfo()),
                              const_cast<sd::LongType *>(tadPackX->specialOffsets()), zTadShapeInfoBuffer, zTadOffsetsBuffer),
                          SD_COMMON_TYPES);

    DEBUG_KERNEL(stream, -1);

    x->registerSpecialUse({z}, {x, indexes});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
SD_KERNEL void tryPointerKernel(void *p, int len) {
  auto buf = reinterpret_cast<int8_t *>(p);
  auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ int b;
  if (tid < len) atomicAdd(&b, buf[tid]);

  __syncthreads();
}

// Pointer-accessibility probe. The answer IS the probe kernel's completion status, so the wait
// below is a genuine host readback (class c), scoped to the probe's private stream — never the
// device and never a caller stream. A probe cannot be recorded into a CUDA graph (its result is
// only known on the host after the kernel ran), so it is rejected explicitly during capture.
void tryPointer(sd::Pointer extra, sd::Pointer p, int len) {
  try {
    cudaStream_t captureCandidate = sd::DebugHelper::currentCaptureStream();
    if (captureCandidate != nullptr && sd::DebugHelper::streamIsBeingCaptured(&captureCandidate)) {
      THROW_EXCEPTION("tryPointer: a pointer probe cannot run during CUDA graph capture");
    }
    cudaStream_t stream = nullptr;
    // Non-blocking: the probe must not implicitly order against (or wait on) the legacy stream.
    cudaError_t streamCreateErr = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (streamCreateErr != cudaSuccess) {
      sd::DebugHelper::clearExpectedCudaError(streamCreateErr, "tryPointer: cudaStreamCreateWithFlags failed");
      THROW_EXCEPTION("tryPointer: probe stream creation failed");
    }

    tryPointerKernel<<<256, 512, len + 64, stream>>>(p, len);
    try {
      sd::DebugHelper::checkGlobalErrorCode("try pointer failed(...) failed");
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }

    auto e = cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);

    if (e != 0) {
      THROW_EXCEPTION("CUDA error");
    }
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}
