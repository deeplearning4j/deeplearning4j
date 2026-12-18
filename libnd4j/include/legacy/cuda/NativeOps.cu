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

#include <cuda.h>

#include <execution/AffinityManager.h>

#include <helpers/BlasHelper.h>
#include <helpers/CudaLaunchHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/StringUtils.h>
#include <helpers/threshold.h>
#include <system/Environment.h>
#include <legacy/NativeOpExecutioner.h>
#include <legacy/NativeOps.h>
#include <loops/reduce_bool.h>
#include <loops/reduce_long.h>
#include <loops/scalar.h>
#include <loops/transform_any.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/OpExecutionLogger.h>
#include <graph/OpContextLifecycleTracker.h>
#include <graph/DspDiagnostics.h>
#include <ops/specials_cuda.h>
#include <system/buffer.h>
#include <helpers/ConstantHelper.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>


#include <curand.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaCopyRoute.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <memory/MemoryUtils.h>
#include <memory/MultiBackendWorkspace.h>
#include <array/DataBuffer.h>  // tl_dspExecutionStream (memsetSync stream-ordering)

#include <execution/cuda/LaunchDims.h>
#include <loops/special_kernels.h>

#include "../../array/ShapeList.h"
#include "../../helpers/shape.h"
#include "../../ops/declarable/DeclarableOp.h"
#include "../../system/common.h"
#include "../NativeOpExecutioner.h"
#include "../NativeOps.h"
#include <system/type_boilerplate.h>
#include <loops/special_kernels.h>
#include <system/selective_rendering.h>
#include <execution/LaunchContext.h>
#include <unordered_map>
#include <unordered_set>

cudaDeviceProp *deviceProperties;
cudaFuncAttributes *funcAttributes = new cudaFuncAttributes[64];
int blockLimit = 128;
int maxThreads = 512;
bool allowedP2P = false;
bool supportedP2P = false;

namespace {
constexpr sd::LongType kLargeHostAllocationDiagThreshold = 64LL * 1024LL * 1024LL;
std::mutex largeHostAllocationsMutex;
std::unordered_map<void*, sd::LongType> largeHostAllocations;
// Base addresses of the live pinned blocks mallocHost handed out. freeHost defers the cudaFreeHost behind
// events, so the driver's own check of the pointer would only run at reap time, where no caller can see it:
// freeHost rejects an interior or already-freed pointer here, synchronously, as cudaFreeHost itself would.
std::mutex pinnedHostBasesMutex;
std::unordered_set<void*> pinnedHostBases;

std::mutex configuredCudaDevicesMutex;
std::vector<int> configuredCudaDevices;

std::vector<int> p2pDeviceList() {
  std::lock_guard<std::mutex> lock(configuredCudaDevicesMutex);
  if (!configuredCudaDevices.empty()) return configuredCudaDevices;

  int devCnt = 0;
  cudaError_t err = cudaGetDeviceCount(&devCnt);
  if (err != cudaSuccess) {
    sd_debug("p2pDeviceList: cudaGetDeviceCount failed: %s\n", cudaGetErrorString(err));
    sd::DebugHelper::clearExpectedCudaError(err, "p2pDeviceList: cudaGetDeviceCount failed");
    return {};
  }

  std::vector<int> devices;
  devices.reserve(devCnt);
  for (int i = 0; i < devCnt; i++) devices.push_back(i);
  return devices;
}
}

// TadPack lifetime registry - keeps shared_ptr<TadPack> alive for TadPacks returned to Java
// Without this, when ConstantTadHelper::tadForDimensions() returns shared_ptr<TadPack>,
// but tadOnlyShapeInfo() returns raw TadPack*, the local shared_ptr goes out of scope
// NOTE: TadPack registry is now in NativeOpsHelpers_DataBuffers.cpp (shared between CPU and CUDA)



//note we only include this if we're running gcc linux
//and should not be enabled in default builds.
#if defined(SD_GCC_FUNCTRACE)
#include <cxxabi.h>  // needed  __cxa_demangle
#include <dlfcn.h>   // needed for dladdr

#include "exceptions/backward.hpp"
#include "execution/cuda/LaunchDims.h"


//note this is outside extern C. This is fine.


#endif





int minThreads = 32;




// this method just does type conversion in fancy way
int getDeviceId(sd::Pointer ptrToDeviceId) { return (int)(sd::LongType)ptrToDeviceId; }

// execCustomOp2 moved to NativeOps_customOp.cu for SD_GCC_FUNCTRACE builds


sd::Pointer lcScalarPointer(OpaqueLaunchContext lc) { return lc->getScalarPointer(); }

sd::Pointer lcReductionPointer(OpaqueLaunchContext lc) { return lc->getReductionPointer(); }

sd::Pointer lcAllocationPointer(OpaqueLaunchContext lc) { return lc->getAllocationPointer(); }

sd::Pointer lcExecutionStream(OpaqueLaunchContext lc) { return lc->getCudaStream(); }

sd::Pointer lcCopyStream(OpaqueLaunchContext lc) { return lc->getCudaSpecialStream(); }

sd::Pointer lcBlasHandle(OpaqueLaunchContext lc) { return lc->getCublasHandle(); }

sd::Pointer lcSolverHandle(OpaqueLaunchContext lc) { return lc->getCusolverHandle(); }


/*
 * Basic CUDA constants here: number of blocks per MP
 */
int getDeviceBlockThreshold(int deviceId) {
  int ccMinor = deviceProperties[deviceId].minor;
  int ccMajor = deviceProperties[deviceId].major;

  int blockThreshold = 8;

  if (ccMajor >= 5)
    blockThreshold = 32;
  else if (ccMajor == 3)
    blockThreshold = 16;
  else if (ccMajor < 3)
    blockThreshold = 8;

  return blockThreshold;
}

/*
 * This message returns shared memory threshold value. default overflow ratio is 0.3
 */
int getDeviceSharedThreshold(int deviceId) {
  int ccMinor = deviceProperties[deviceId].minor;
  int ccMajor = deviceProperties[deviceId].major;

  // please note threshold isn't multiple of 32, and that's NOT a mistake

  int shmemThreshold;
  if (ccMajor == 6 && ccMinor == 0)
    shmemThreshold = 65536;
  else if (ccMajor == 6 && ccMinor == 1)
    shmemThreshold = 49152;
  else if (ccMajor == 5 && ccMinor == 2)
    shmemThreshold = 98304;
  else if (ccMajor == 5)
    shmemThreshold = 65536;
  else if (ccMajor == 3 && ccMinor == 7)
    shmemThreshold = 114688;
  else
    shmemThreshold = 49152;

  return shmemThreshold / 0.3;
}

sd::buffer::Buffer<sd::LongType> *createScalarBuffer(cudaStream_t stream) {
  auto scalarShapeInfo = shape::createScalarShapeInfo();
  auto buff = sd::buffer::createBuffer(scalarShapeInfo, shape::shapeInfoLength(2), stream);
  copyDataToGpu(&buff, stream);
  return buff;
}


template <typename T>
SD_KERNEL SD_INLINE void _printBuffers(void* buffer, sd::LongType bufferLength) {
  T * inputBuffer = reinterpret_cast<T *>(buffer);
  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  for (sd::LongType t = tid; t < bufferLength; t += step) {
    if(t == 0) {
      printf("DEVICE buffer: ");
    }
    printf(" %f ",(double) inputBuffer[t]);
    if(t == bufferLength - 1) {
      printf("\n");
    }
  }



}


template <typename T>
void _printHostBuffer(OpaqueDataBuffer *buffer, sd::LongType offset) {
  auto xType = buffer->dataBuffer()->getDataType();
  sd::LongType len = buffer->dataBuffer()->getNumElements();
  auto buff = buffer->dataBuffer()->template primaryAsT<T>();
  sd_printf("Data type %s: ", sd::DataTypeUtils::asString(xType).c_str());
  sd_printf("Host buffer: ",0);
  for(int i = offset; i < len; i++) {
    sd_printf("%f ",(double) buff[i]);
  }

  sd_printf("\n",0);
}

void printDeviceBuffer(OpaqueDataBuffer *buffer, sd::LongType offset) {
  if(buffer->special() != nullptr) {
    sd_printf("Device pointer address: %d\n", buffer->special());
  } else {
    sd_printf("Device pointer address: none\n",0);
  }

  if(buffer->primary() != nullptr) {
    sd_printf("Host pointer address: %d\n", buffer->primary());
  } else  {
    sd_printf("Host pointer address: none\n",0);
  }

  auto xType = buffer->dataBuffer()->getDataType();
  BUILD_SINGLE_SELECTOR(xType, _printHostBuffer,(buffer,offset),SD_COMMON_TYPES);


}

template <typename T>
void _printDeviceBuffer(OpaqueDataBuffer *buffer) {
  auto xType = buffer->dataBuffer()->getDataType();
  sd::LongType len = buffer->dataBuffer()->getNumElements();
  auto stream = sd::LaunchContext::defaultContext()->getCudaStream();
  if (stream == nullptr) return;
  // Debug print API: never record the print kernel into a CUDA graph being captured.
  if (sd::DebugHelper::streamIsBeingCaptured(stream)) {
    sd_printf("printDeviceBuffer: skipped during CUDA graph capture\n", 0);
    return;
  }
  // Launch on the exec stream (not the legacy default stream) so it is ordered after the
  // buffer's producers, then wait on that stream only so the device printf output is flushed
  // before the caller's following host prints (class c: host-observable output).
  _printBuffers<T><<<256, 512, 1024, *stream>>>(buffer->special(),len);
  sd::DebugHelper::syncForHostRead(stream, "printDeviceBuffer");
  sd::DebugHelper::checkGlobalErrorCode("print device buffer(...) failed");


}

void printDeviceBuffer(OpaqueDataBuffer *buffer) {
  auto xType = buffer->dataBuffer()->getDataType();
  sd_printf("Data type %s: ", sd::DataTypeUtils::asString(xType).c_str());

  if(buffer->special() != nullptr) {
    sd_printf("Device pointer address: %d\n", reinterpret_cast<sd::LongType>(buffer->special()));
  } else {
    sd_printf("Device pointer address: none\n",0);
  }
  BUILD_SINGLE_SELECTOR(xType, _printDeviceBuffer,(buffer),SD_COMMON_TYPES);


  if(buffer->primary() != nullptr) {
    sd_printf("Host pointer address: %d\n",  reinterpret_cast<sd::LongType>(buffer->primary()));
  } else  {
    sd_printf("Host pointer address: none\n",0);
  }


}

// Explicit template instantiations for _printDeviceBuffer
BUILD_SINGLE_TEMPLATE(void _printDeviceBuffer, (OpaqueDataBuffer *buffer), SD_COMMON_TYPES);

// Explicit template instantiations for _printHostBuffer
BUILD_SINGLE_TEMPLATE(void _printHostBuffer, (OpaqueDataBuffer *buffer, sd::LongType offset), SD_COMMON_TYPES);



// execPairwiseTransform, execPairwiseTransformBool, execSummaryStatsScalar
// moved to NativeOps_pairwise.cu for SD_GCC_FUNCTRACE builds
// execBroadcastBool, execBroadcast moved to NativeOps_broadcast.cu for SD_GCC_FUNCTRACE builds

// execReduceFloat, execReduceSame, execReduceSame2, execReduceLong, execReduceLong2,
// execReduceBool, execReduceBool2, execReduceFloat2, execIndexReduce, execIndexReduceScalar,
// execTransformSame, execTransformBool, execTransformAny, execTransformStrict, execTransformFloat
// moved to NativeOps_reduce.cu and NativeOps_transform.cu for SD_GCC_FUNCTRACE builds

void checkP2P() {
  auto devices = p2pDeviceList();

  bool tempSupport = true;

  if (devices.size() > 1) {
    for (auto dX : devices) {
      for (auto dY : devices) {
        if (dX == dY) continue;

        int canAccess = 0;
        auto peerResult = cudaDeviceCanAccessPeer(&canAccess, dX, dY);
        if (peerResult != cudaSuccess) {
          sd::DebugHelper::clearExpectedCudaError(peerResult, "checkP2P: cudaDeviceCanAccessPeer failed");
          tempSupport = false;
          continue;
        }

        if (!canAccess) {
          tempSupport = false;
          break;
        }
      }
    }

    supportedP2P = tempSupport;
  } else {
    // if we have only 1 device - we say that we support P2P, since all data will be on 1 device
    supportedP2P = true;
  }
}

void enableP2P(bool enable) {
  if (enable == allowedP2P) return;

  auto devices = p2pDeviceList();
  checkP2P();

  int curDevice = -1;
  cudaError_t getDeviceErr = cudaGetDevice(&curDevice);
  bool restoreDevice = getDeviceErr == cudaSuccess;
  if (!restoreDevice) sd::DebugHelper::clearExpectedCudaError(getDeviceErr, "enableP2P: cudaGetDevice failed");

  if (devices.size() > 1 && supportedP2P) {
    for (auto dX : devices) {
      for (auto dY : devices) {
        if (dX == dY) continue;

        int canAccess = 0;
        auto peerResult = cudaDeviceCanAccessPeer(&canAccess, dX, dY);
        if (peerResult != cudaSuccess) {
          sd_printf("enableP2P: WARNING - cudaDeviceCanAccessPeer(%d, %d) failed: %s\n",
                    dX, dY, cudaGetErrorString(peerResult));
          sd::DebugHelper::clearExpectedCudaError(peerResult, "enableP2P: cudaDeviceCanAccessPeer failed");
          continue;
        }

        if (canAccess) {
          auto setDeviceResult = cudaSetDevice(dX);
          if (setDeviceResult != cudaSuccess) {
            sd_printf("enableP2P: WARNING - cudaSetDevice(%d) failed: %s\n",
                      dX, cudaGetErrorString(setDeviceResult));
            sd::DebugHelper::clearExpectedCudaError(setDeviceResult, "enableP2P: cudaSetDevice failed");
            continue;
          }

          if (enable) {
            auto peerEnableResult = cudaDeviceEnablePeerAccess(dY, 0);
            if (peerEnableResult != cudaSuccess && peerEnableResult != cudaErrorPeerAccessAlreadyEnabled) {
              sd_printf("enableP2P: WARNING - cudaDeviceEnablePeerAccess(%d -> %d) failed: %s\n",
                        dX, dY, cudaGetErrorString(peerEnableResult));
            }
            sd::DebugHelper::clearExpectedCudaError(peerEnableResult, "enableP2P: cudaDeviceEnablePeerAccess failed");
          } else {
            auto peerDisableResult = cudaDeviceDisablePeerAccess(dY);
            if (peerDisableResult != cudaSuccess && peerDisableResult != cudaErrorPeerAccessNotEnabled) {
              sd_printf("enableP2P: WARNING - cudaDeviceDisablePeerAccess(%d -> %d) failed: %s\n",
                        dX, dY, cudaGetErrorString(peerDisableResult));
            }
            sd::DebugHelper::clearExpectedCudaError(peerDisableResult, "enableP2P: cudaDeviceDisablePeerAccess failed");
          }
        } else {
          if (sd::Environment::getInstance().isVerbose()) printf("Peer access [%i] -> [%i] isn't possible\n", dX, dY);
        }
      }
    }
  }

  allowedP2P = enable;

  if (restoreDevice) {
    auto restoreResult = cudaSetDevice(curDevice);
    if (restoreResult != cudaSuccess) {
      sd_debug("enableP2P: failed to restore device %d: %s\n", curDevice, cudaGetErrorString(restoreResult));
      sd::DebugHelper::clearExpectedCudaError(restoreResult, "enableP2P: cudaSetDevice restore failed");
    }
  }
}

bool isP2PAvailable() {
  return supportedP2P && allowedP2P;
}

// initializeDevicesAndFunctions moved to NativeOps_utils.cu for SD_GCC_FUNCTRACE builds

/**
 * Initialize the shape cache early to prevent race conditions during static initialization.
 * This ensures ConstantShapeHelper and its internal DirectShapeTrie are fully initialized
 * before any multi-threaded access occurs.
 *
 * Safe to call multiple times - subsequent calls are no-ops.
 */
void initializeShapeCache() {
  sd::ConstantShapeHelper::getInstance();
}

/**
 * Initialize the TAD (Tensor-Along-Dimension) cache early to prevent race conditions.
 * This ensures ConstantTadHelper and its internal DirectTadTrie are fully initialized
 * before any multi-threaded access occurs.
 *
 * Safe to call multiple times - subsequent calls are no-ops.
 */
void initializeTadCache() {
  sd::ConstantTadHelper::getInstance();
}

void initializeFunctions(sd::Pointer *functions) { sd::BlasHelper::getInstance().initializeDeviceFunctions(functions);
}


/**
 * This method acquires memory chunk of requested size on host side
 *
 * @param pointer pointer that'll be used for allocation
 * @param memorySize memory size, in bytes
 * @param flags optional parameter
 */
sd::Pointer mallocHost(sd::LongType memorySize, int flags) {
  sd::Pointer pointer = nullptr;
  // cudaHostAllocMapped |cudaHostAllocPortable
  auto res = cudaHostAlloc(reinterpret_cast<void **>(&pointer), memorySize + 8, cudaHostAllocDefault);
  if (res != 0) {
    // Callers treat null as the failure signal; cudaHostAlloc does not promise to clear its out-parameter.
    // the failure is reported through errorReference, not the runtime's last error
    sd::DebugHelper::clearExpectedCudaError(res, "mallocHost: cudaHostAlloc failed");
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(res);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
        "cudaHostAlloc failed for " + std::to_string(memorySize + 8) + " bytes: " + cudaGetErrorString(res));
    return nullptr;
  }
  {
    std::lock_guard<std::mutex> lock(pinnedHostBasesMutex);
    pinnedHostBases.insert(reinterpret_cast<void *>(pointer));
  }
  if (DSP_DIAG_ENABLED(MEMORY) && memorySize >= kLargeHostAllocationDiagThreshold) {
    {
      std::lock_guard<std::mutex> lock(largeHostAllocationsMutex);
      largeHostAllocations[pointer] = memorySize;
    }
    DSP_DIAG(MEMORY,
             "CUDA_HOST_ALLOC: ptr=%p requestedBytes=%lld actualBytes=%lld flags=%d",
             pointer, static_cast<long long>(memorySize),
             static_cast<long long>(memorySize + 8), flags);
  }

  return reinterpret_cast<int8_t *>(pointer);
}

/**
 * This method acquires memory chunk of requested size on specified device
 *
 * @param pointer pointer that'll be used for allocation
 * @param memorySize memory size, in bytes
 * @param ptrToDeviceId pointer to deviceId. For cuda that's just and int, for OpenCL that's pointer to device_id, etc
 * @param flags optional parameter
 */
sd::Pointer mallocDevice(sd::LongType memorySize, int deviceId, int flags) {
  // Use CUDA memory pool for efficient allocation reuse
  auto& pool = sd::memory::CudaMemoryPool::getInstance();

  // Get current stream for async allocation (if available)
  cudaStream_t stream = nullptr;
  auto context = sd::LaunchContext::defaultContext();
  if (context != nullptr && context->getCudaStream() != nullptr) {
    stream = *context->getCudaStream();
  }

  void* pointer = pool.allocate(memorySize + 8, deviceId, stream);

  if (pointer == nullptr) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(cudaErrorMemoryAllocation);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaMallocAsync/cudaMalloc failed");
  }

  return reinterpret_cast<int8_t *>(pointer);
}

/**
 * This method releases previously allocated host memory space
 *
 * @param pointer pointer that'll be freed
 */
int freeHost(sd::Pointer pointer) {
  if (pointer == nullptr) {
    return 1L;
  }
  {
    std::lock_guard<std::mutex> lock(pinnedHostBasesMutex);
    if (pinnedHostBases.erase(reinterpret_cast<void *>(pointer)) == 0) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(cudaErrorInvalidValue);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
          std::string("cudaFreeHost failed: ") + cudaGetErrorString(cudaErrorInvalidValue) +
          " (not the base of a live pinned allocation from mallocHost)");
      return 0L;
    }
  }

  sd::LongType largeAllocationBytes = 0;
  if (DSP_DIAG_ENABLED(MEMORY)) {
    std::lock_guard<std::mutex> lock(largeHostAllocationsMutex);
    auto allocation = largeHostAllocations.find(pointer);
    if (allocation != largeHostAllocations.end()) {
      largeAllocationBytes = allocation->second;
      largeHostAllocations.erase(allocation);
    }
  }

  // cudaFreeHost is synchronous and stream-oblivious: the pinned block may still be an async copy
  // source/destination on some stream. The pool defers the cudaFreeHost behind events on every
  // in-use device's legacy stream and reaps it once they completed — the host never waits for the
  // device here, and the memory is not unmapped under in-flight work.
  auto res = sd::memory::CudaMemoryPool::getInstance().deferPinnedHostFree(reinterpret_cast<void *>(pointer));
  if (largeAllocationBytes > 0) {
    DSP_DIAG(MEMORY, "CUDA_HOST_FREE: ptr=%p requestedBytes=%lld result=%d (event-deferred)",
             pointer, static_cast<long long>(largeAllocationBytes), static_cast<int>(res));
  }
  if (res != cudaSuccess) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(res);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
        std::string("cudaFreeHost failed: ") + cudaGetErrorString(res));
    return 0L;
  }

  return 1L;
}

/**
 * This method releases previously allocated memory space on device
 *
 * @param pointer pointer that'll be freed
 * @param deviceId device where the pointer was allocated
 */
int freeDevice(sd::Pointer pointer, int deviceId) {
  if (pointer == nullptr) {
    return 1L;  // Nothing to free
  }

  // Use CUDA memory pool for efficient memory reuse
  auto& pool = sd::memory::CudaMemoryPool::getInstance();

  // Get current stream for async free (if available)
  cudaStream_t stream = nullptr;
  auto context = sd::LaunchContext::defaultContext();
  if (context != nullptr && context->getCudaStream() != nullptr) {
    stream = *context->getCudaStream();
  }

  // Get current device to restore later
  int currentDevice = 0;
  cudaGetDevice(&currentDevice);

  // Set to the correct device if different
  if (deviceId != currentDevice) {
    cudaError_t setDevErr = cudaSetDevice(deviceId);
    if (setDevErr != cudaSuccess) {
      sd_debug("freeDevice: Failed to set device %d, using current device%s\n", deviceId, "");
      sd::DebugHelper::clearExpectedCudaError(setDevErr, "freeDevice: cudaSetDevice failed");
    }
  }

  // Use pool's async free (returns memory to pool without blocking)
  pool.free(reinterpret_cast<void*>(pointer), deviceId, stream);

  // Restore original device if we switched
  if (deviceId != currentDevice) {
    cudaSetDevice(currentDevice);
  }

  return 1L;
}

/**
 * Check if CUDA memory pools are enabled and supported
 */
bool isMemoryPoolEnabled() {
  return sd::memory::CudaMemoryPool::getInstance().isEnabled();
}

/**
 * Enable or disable CUDA memory pools
 */
void setMemoryPoolEnabled(bool enabled) {
  sd::memory::CudaMemoryPool::getInstance().setEnabled(enabled);
}

/**
 * Get memory pool statistics for a device
 * Returns used bytes in first element, reserved bytes in second
 */
void getMemoryPoolStats(int deviceId, sd::LongType* usedBytes, sd::LongType* reservedBytes) {
  size_t used = 0, reserved = 0;
  sd::memory::CudaMemoryPool::getInstance().getStats(deviceId, used, reserved);
  if (usedBytes) *usedBytes = static_cast<sd::LongType>(used);
  if (reservedBytes) *reservedBytes = static_cast<sd::LongType>(reserved);
}

/**
 * Trim unused memory from the pool
 */
void trimMemoryPool(int deviceId) {
  sd::memory::CudaMemoryPool::getInstance().trimPool(deviceId);
}

void trimMemoryPoolOnStream(int deviceId, void *stream) {
  // stream is a cudaStream_t* (pointer to stream handle) from the Java bridge,
  // NOT the stream handle itself. Must dereference to get the actual cudaStream_t.
  cudaStream_t actualStream = (stream != nullptr) ? *reinterpret_cast<cudaStream_t*>(stream) : nullptr;
  sd::memory::CudaMemoryPool::getInstance().trimPoolOnStream(deviceId, actualStream);
}

/**
 * Get current pinned host memory usage from failover allocations
 */
sd::LongType getPinnedHostBytesUsed() {
  return static_cast<sd::LongType>(sd::memory::CudaMemoryPool::getInstance().getPinnedHostBytesUsed());
}

/**
 * Get pinned host memory limit for failover allocations
 */
sd::LongType getPinnedHostBytesLimit() {
  return static_cast<sd::LongType>(sd::memory::CudaMemoryPool::getInstance().getPinnedHostBytesLimit());
}

/**
 * Set pinned host memory limit for failover allocations.
 * Set to 0 for unlimited (default).
 */
void setPinnedHostBytesLimit(sd::LongType maxBytes) {
  sd::memory::CudaMemoryPool::getInstance().setPinnedHostBytesLimit(static_cast<size_t>(maxBytes));
}

void setMemoryPoolSoftLimitPercent(int percent) {
  sd::memory::CudaMemoryPool::getInstance().setSoftLimitPercent(percent);
}

int getMemoryPoolSoftLimitPercent() {
  return sd::memory::CudaMemoryPool::getInstance().getSoftLimitPercent();
}

void addExcludedFailoverDevice(int deviceId) {
  sd::memory::CudaMemoryPool::getInstance().addExcludedFailoverDevice(deviceId);
}

void removeExcludedFailoverDevice(int deviceId) {
  sd::memory::CudaMemoryPool::getInstance().removeExcludedFailoverDevice(deviceId);
}

void clearExcludedFailoverDevices() {
  sd::memory::CudaMemoryPool::getInstance().clearExcludedFailoverDevices();
}

bool isDeviceExcludedFromFailover(int deviceId) {
  return sd::memory::CudaMemoryPool::getInstance().isDeviceExcludedFromFailover(deviceId);
}

sd::Pointer createContext() { return 0L; }

sd::Pointer createStream() {
  auto stream = new cudaStream_t();
  auto dZ = cudaStreamCreate(stream);
  if (dZ != 0) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaStreamCreate failed");
  }

  return stream;
}

sd::Pointer createEvent() {
  sd::Pointer nativeEvent = (sd::Pointer)malloc(sizeof(cudaEvent_t));

  CHECK_ALLOC(nativeEvent, "Failed to allocate new CUDA event buffer", sizeof(cudaEvent_t));

  auto dZ = cudaEventCreateWithFlags(reinterpret_cast<cudaEvent_t *>(&nativeEvent), cudaEventDisableTiming);
  if (dZ != 0) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaEventCreateWithFlags failed");
  }

  return nativeEvent;
}

int registerEvent(sd::Pointer event, sd::Pointer stream) {
  auto pEvent = reinterpret_cast<cudaEvent_t *>(&event);
  auto pStream = reinterpret_cast<cudaStream_t *>(stream);

  auto dZ = cudaEventRecord(*pEvent, *pStream);
  if (dZ != 0) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaEventRecord failed");
  }

  return 1;
}

int setDevice(int deviceId) {
  sd::AffinityManager::setCurrentDevice(deviceId);
  return 1;
}
void setAvailableDevices(int *devices, int size) {
  std::vector<int> devs;
  for (int i = 0; i < size; i++) devs.push_back(devices[i]);
  {
    std::lock_guard<std::mutex> lock(configuredCudaDevicesMutex);
    configuredCudaDevices = devs;
  }
  sd::AffinityManager::setAvailableDevices(devs);
}


sd::LongType getDeviceFreeMemoryDefault() {
  size_t memFree = 0;
  size_t memTotal = 0;

  // Clear any sticky CUDA errors before querying to prevent false 0 returns. Hygiene
  // sweep, not a specific checked call: any benign peer-access code is already cleared
  // at its own source (enableP2P/checkP2P), so nothing but a genuine fault reaches here.
  sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "getDeviceFreeMemoryDefault: entry hygiene clear");
  cudaMemGetInfo(&memFree, &memTotal);

  return (sd::LongType)memFree;
}

sd::LongType getDeviceFreeMemory(int device) {
  int orig = -1;

  // Clear any previous CUDA errors that might be lingering. Hygiene sweep (no single
  // checked call precedes it): benign peer-access codes are cleared at their own source
  // (enableP2P/checkP2P), so nothing but a genuine fault from a full-GPU OOM on another
  // device reaches here.
  sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "getDeviceFreeMemory: entry hygiene clear");

  cudaError_t err = cudaGetDevice(&orig);
  if (err != cudaSuccess) {
    sd_debug("getDeviceFreeMemory: cudaGetDevice failed: %s\n", cudaGetErrorString(err));
    sd::DebugHelper::clearExpectedCudaError(err, "getDeviceFreeMemory: cudaGetDevice failed");
    return 0;
  }

  // Always explicitly set the target device, even when device==orig.
  // This forces the CUDA driver to re-associate the thread with the device
  // and clears residual cross-device context state from failed init on other GPUs.
  if (device >= 0) {
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {
      sd_debug("getDeviceFreeMemory: cudaSetDevice(%d) failed: %s\n", device, cudaGetErrorString(err));
      sd::DebugHelper::clearExpectedCudaError(err, "getDeviceFreeMemory: cudaSetDevice failed");
      if (orig >= 0 && orig != device) cudaSetDevice(orig);
      return 0;
    }
  }

  size_t memFree = 0;
  size_t memTotal = 0;

  // Clear again immediately before the query.
  sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "getDeviceFreeMemory: pre-query hygiene clear");
  err = cudaMemGetInfo(&memFree, &memTotal);
  if (err != cudaSuccess) {
    sd_debug("getDeviceFreeMemory: cudaMemGetInfo failed for device %d: %s (error %d)\n",
             device, cudaGetErrorString(err), (int)err);
    sd::DebugHelper::clearExpectedCudaError(err, "getDeviceFreeMemory: cudaMemGetInfo failed");
    if (orig >= 0 && orig != device) {
      cudaSetDevice(orig);
    }
    return 0;
  }

  // On Linux unified-memory / APU devices (DGX Spark GB10, Jetson, Grace-Hopper),
  // cudaMemGetInfo reports raw MemFree (excluding reclaimable Linux page cache), not
  // MemAvailable. Lift memFree to at least system MemAvailable (clamped to memTotal)
  // so page cache from model reads is not mistaken for exhausted VRAM.
  const int queriedDevice = device >= 0 ? device : orig;
  if (memTotal > 0 && queriedDevice >= 0 &&
      sd::memory::CudaMemoryPool::getInstance().isUnifiedMemoryDevice(queriedDevice)) {
    const size_t sysFree = sd::memory::MemoryUtils::getSystemFreeMemoryBytes();
    if (sysFree > memFree) {
      memFree = sysFree < memTotal ? sysFree : memTotal;
    }
  }

  if (orig >= 0 && orig != device) {
    err = cudaSetDevice(orig);
    if (err != cudaSuccess) {
      sd_debug("getDeviceFreeMemory: Failed to restore device to %d: %s\n", orig, cudaGetErrorString(err));
      sd::DebugHelper::clearExpectedCudaError(err, "getDeviceFreeMemory: cudaSetDevice restore failed");
    }
  }

  return (sd::LongType)memFree;
}

sd::LongType getDeviceTotalMemory(int device) {
  int orig = -1;

  // Clear any previous CUDA errors that might be lingering. Hygiene sweep (no single
  // checked call precedes it): benign peer-access codes are cleared at their own source
  // (enableP2P/checkP2P). A failed CUDA op on a full GPU (e.g. OOM during context init on
  // another device) can leave a sticky error that causes subsequent cudaMemGetInfo to
  // return 0 for an otherwise healthy GPU.
  sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "getDeviceTotalMemory: entry hygiene clear");

  cudaError_t err = cudaGetDevice(&orig);
  if (err != cudaSuccess) {
    sd_debug("getDeviceTotalMemory: cudaGetDevice failed: %s\n", cudaGetErrorString(err));
    sd::DebugHelper::clearExpectedCudaError(err, "getDeviceTotalMemory: cudaGetDevice failed");
    // Fall back to device properties (populated by initializeDevicesAndFunctions without a context).
    if (deviceProperties != nullptr && device >= 0) {
      size_t propTotal = deviceProperties[device].totalGlobalMem;
      if (propTotal > 0) {
        sd_debug("getDeviceTotalMemory: using deviceProperties fallback for device %d: %zu bytes\n", device, propTotal);
        return (sd::LongType)propTotal;
      }
    }
    return 0;
  }

  // Always explicitly set the target device, even when device==orig.
  // This forces the CUDA driver to associate the current thread with the target
  // device and clears any residual "wrong-device" context state that can silently
  // cause cudaMemGetInfo to return 0 after an OOM failure on another GPU.
  if (device >= 0) {
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {
      sd_debug("getDeviceTotalMemory: cudaSetDevice(%d) failed: %s\n", device, cudaGetErrorString(err));
      sd::DebugHelper::clearExpectedCudaError(err, "getDeviceTotalMemory: cudaSetDevice failed");
      // Fall back to device properties when cudaSetDevice itself fails.
      if (deviceProperties != nullptr) {
        size_t propTotal = deviceProperties[device].totalGlobalMem;
        if (propTotal > 0) {
          sd_debug("getDeviceTotalMemory: using deviceProperties fallback after cudaSetDevice failure for device %d\n", device);
          if (orig >= 0) cudaSetDevice(orig);
          return (sd::LongType)propTotal;
        }
      }
      if (orig >= 0 && orig != device) cudaSetDevice(orig);
      return 0;
    }
  }

  size_t memFree = 0;
  size_t memTotal = 0;

  // Clear again immediately before the query — a full neighbour GPU can leave a
  // sticky cudaErrorMemoryAllocation in the CUDA error stack that poisons this call.
  sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "getDeviceTotalMemory: pre-query hygiene clear");
  err = cudaMemGetInfo(&memFree, &memTotal);
  if (err != cudaSuccess) {
    sd_debug("getDeviceTotalMemory: cudaMemGetInfo failed for device %d: %s (error %d)\n",
             device, cudaGetErrorString(err), (int)err);
    sd::DebugHelper::clearExpectedCudaError(err, "getDeviceTotalMemory: cudaMemGetInfo failed");
    // Fall back to device properties total (no context required).
    if (deviceProperties != nullptr && device >= 0) {
      size_t propTotal = deviceProperties[device].totalGlobalMem;
      sd_debug("getDeviceTotalMemory: using deviceProperties fallback total=%zu for device %d\n", propTotal, device);
      if (orig >= 0 && orig != device) cudaSetDevice(orig);
      return (sd::LongType)propTotal;  // may be 0 if properties were never populated
    }
    if (orig >= 0 && orig != device) {
      cudaSetDevice(orig);
    }
    return 0;
  }

  if (orig >= 0 && orig != device) {
    err = cudaSetDevice(orig);
    if (err != cudaSuccess) {
      sd_debug("getDeviceTotalMemory: Failed to restore device to %d: %s\n", orig, cudaGetErrorString(err));
      sd::DebugHelper::clearExpectedCudaError(err, "getDeviceTotalMemory: cudaSetDevice restore failed");
    }
  }

  return (sd::LongType)memTotal;
}

namespace {
// Raw copies route by physical placement like DataBuffer copies (memory::routeCudaCopy): issue on
// the side that is device memory, through the peer API when both sides are device memory on two
// devices. kind only says which sides may be device memory; a host or host-resident side (managed
// or pinned failover storage) is addressable from any context.
struct RawCopy {
  sd::memory::CudaCopyRoute route;
  int srcDevice;
};

RawCopy routeRawCopy(void *dst, const void *src, cudaMemcpyKind kind, int currentDevice) {
  cudaPointerAttributes dstAttrs{}, srcAttrs{};
  if (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice) {
    cudaError_t dstAttrErr = cudaPointerGetAttributes(&dstAttrs, dst);
    if (dstAttrErr != cudaSuccess) {
      // clear the query error; an unknown pointer is not device memory
      sd::DebugHelper::clearExpectedCudaError(dstAttrErr, "routeRawCopy: cudaPointerGetAttributes(dst) failed");
      dstAttrs = cudaPointerAttributes{};
    }
  }
  if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice) {
    cudaError_t srcAttrErr = cudaPointerGetAttributes(&srcAttrs, src);
    if (srcAttrErr != cudaSuccess) {
      sd::DebugHelper::clearExpectedCudaError(srcAttrErr, "routeRawCopy: cudaPointerGetAttributes(src) failed");
      srcAttrs = cudaPointerAttributes{};
    }
  }
  return {sd::memory::routeCudaCopy(dstAttrs, &srcAttrs, currentDevice), srcAttrs.device};
}

cudaError_t issueRawCopy(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, const RawCopy &copy,
                         cudaStream_t stream) {
  if (copy.route.peer)
    return sd::memory::CudaMemoryPool::memcpyPeerAsync(dst, copy.route.device, src, copy.srcDevice, bytes, stream);
  return sd::memory::CudaMemoryPool::memcpyAsync(dst, src, bytes, kind, stream);
}

// Cross-device handoff WITHOUT host waits. `issue(stream)` runs on `routeDevice`'s per-thread
// stream, ordered on the GPU after everything already queued on `callerStream` (a stream of
// `callerDevice`; cudaStreamPerThread there means the caller device's per-thread stream), and
// `callerStream` is made to wait for it, so the caller's later work and its own stream-scoped
// readback barrier (streamSynchronize / syncToPrimary) cover the routed operation. Events are
// created on the device of the stream they are recorded on; cudaStreamWaitEvent is legal across
// devices. `callerStream` must not be capturing (callers reject that case first: an event
// recorded outside a capture cannot be waited on inside it). Returns with `callerDevice` current.
template <typename Issue>
cudaError_t issueOnDeviceOrdered(int callerDevice, cudaStream_t callerStream, int routeDevice, Issue &&issue) {
  cudaEvent_t callerReady = nullptr;
  cudaEvent_t routeDone = nullptr;
  cudaError_t err = cudaEventCreateWithFlags(&callerReady, cudaEventDisableTiming);  // on callerDevice
  if (err == cudaSuccess) err = cudaEventRecord(callerReady, callerStream);
  if (err == cudaSuccess) err = cudaSetDevice(routeDevice);
  if (err == cudaSuccess) err = cudaStreamWaitEvent(cudaStreamPerThread, callerReady, 0);
  if (err == cudaSuccess) err = issue(cudaStreamPerThread);
  if (err == cudaSuccess) err = cudaEventCreateWithFlags(&routeDone, cudaEventDisableTiming);  // on routeDevice
  if (err == cudaSuccess) err = cudaEventRecord(routeDone, cudaStreamPerThread);
  if (callerDevice >= 0) {
    const cudaError_t restored = cudaSetDevice(callerDevice);
    if (err == cudaSuccess) err = restored;
  }
  if (err == cudaSuccess) err = cudaStreamWaitEvent(callerStream, routeDone, 0);
  // Destroying a recorded event is safe: its resources are released once the GPU completes it.
  if (callerReady != nullptr) cudaEventDestroy(callerReady);
  if (routeDone != nullptr) cudaEventDestroy(routeDone);
  return err;
}
}  // namespace

int memcpySync(sd::Pointer dst, sd::Pointer src, sd::LongType size, int flags, sd::Pointer reserved) {
  cudaMemcpyKind kind;

  switch (flags) {
    case 0: {
      kind = cudaMemcpyHostToHost;
    } break;
    case 1: {
      kind = cudaMemcpyHostToDevice;
    } break;
    case 2: {
      kind = cudaMemcpyDeviceToHost;
    } break;
    case 3: {
      kind = cudaMemcpyDeviceToDevice;
    } break;
    default: {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("UNDEFNED MEMCPY");
      return 0;
    }
  }

  // Issue on the device both sides are addressable from (routeRawCopy), then restore the caller's device.
  int currentDevice = -1;
  cudaGetDevice(&currentDevice);
  const RawCopy copy = routeRawCopy(dst, src, kind, currentDevice);
  const bool switchedDevice = copy.route.device >= 0 && copy.route.device != currentDevice;
  if (switchedDevice) cudaSetDevice(copy.route.device);

  // Use cudaMemcpyAsync on cudaStreamPerThread instead of synchronous cudaMemcpy
  // on the legacy stream (stream 0). Synchronous cudaMemcpy on stream 0 causes
  // error 906 when another thread on the same device is mid-CUDA-graph-capture,
  // because stream 0 implicitly depends on the capturing stream.
  //
  // memcpySync is the caller-requested SYNCHRONOUS copy entry point (Java reads/reuses dst/src on
  // return): the wait below is the genuine completion barrier (class c), scoped to the one stream
  // the copy was issued on. It is not DebugHelper::syncForHostRead on purpose: that helper skips
  // the wait whenever this THREAD is inside a capture region, which would return before the copy
  // landed. Instead capture is handled explicitly — if the per-thread stream itself is capturing,
  // the copy would only be recorded (never executed now), so the call is rejected; otherwise the
  // per-thread stream is not part of any capture and waiting on it is legal.
  cudaStream_t perThread = cudaStreamPerThread;
  cudaError_t dZ = sd::DebugHelper::streamIsBeingCaptured(&perThread) ? cudaErrorStreamCaptureUnsupported : cudaSuccess;
  if (dZ == cudaSuccess) dZ = issueRawCopy(dst, src, static_cast<size_t>(size), kind, copy, perThread);
  if (dZ == cudaSuccess) dZ = cudaStreamSynchronize(perThread);

  if (switchedDevice && currentDevice >= 0) cudaSetDevice(currentDevice);

  if (dZ != 0) {
    printf("Failed on [%p] -> [%p], size: [%lld], direction: [%i], dZ: [%i]\n", src, dst,
           static_cast<long long>(size), flags, static_cast<int>(dZ));
    fflush(stdout);
    fflush(stderr);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaMemcpy failed");
    return 0;
  }

  return 1;
}

int memcpyAsync(sd::Pointer dst, sd::Pointer src, sd::LongType size, int flags, sd::Pointer reserved) {
  auto pStream = reinterpret_cast<cudaStream_t *>(reserved);

  cudaMemcpyKind kind;

  switch (flags) {
    case 0: {
      kind = cudaMemcpyHostToHost;
    } break;
    case 1: {
      kind = cudaMemcpyHostToDevice;
    } break;
    case 2: {
      kind = cudaMemcpyDeviceToHost;
    } break;
    case 3: {
      kind = cudaMemcpyDeviceToDevice;
    } break;
    default: {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("UNDEFINED MEMCPY");
      return 0;
    }
  }

  // Issue on the device both sides are addressable from (routeRawCopy). The caller's stream belongs to
  // the current device, so a copy routed elsewhere runs on the route device's per-thread stream (avoids
  // error 906), event-ordered after the caller's queued work and before the caller's later work. A null
  // stream argument is the per-thread stream, as in memcpySync.
  int currentDevice = -1;
  cudaGetDevice(&currentDevice);
  const RawCopy copy = routeRawCopy(dst, src, kind, currentDevice);
  const bool routedAway = copy.route.device >= 0 && copy.route.device != currentDevice;

  cudaError_t dZ;
  const char *failure = "cudaMemcpyAsync failed";
  if (sd::DebugHelper::streamIsBeingCaptured(pStream)) {
    // A capturing stream records the copy for every replay, so it is neither synchronized nor bypassed
    // by an eager copy: the route device issues it onto the capture stream. The peer API invalidates a
    // capture, a raw copy owns no staging that outlives the graph, and a per-thread handle names another
    // stream once the device switches, so those copies are refused before anything is recorded.
    const bool pseudoStream = *pStream == nullptr || *pStream == cudaStreamPerThread || *pStream == cudaStreamLegacy;
    if (copy.route.peer || (routedAway && pseudoStream)) {
      dZ = cudaErrorStreamCaptureUnsupported;
      failure = "memcpyAsync: a copy between device memory on two devices, or routed off a per-thread stream, "
                "cannot be recorded under stream capture";
    } else {
      dZ = routedAway ? cudaSetDevice(copy.route.device) : cudaSuccess;
      if (dZ == cudaSuccess) dZ = issueRawCopy(dst, src, static_cast<size_t>(size), kind, copy, *pStream);
      if (routedAway && currentDevice >= 0) cudaSetDevice(currentDevice);
    }
  } else if (routedAway) {
    // Stream-ordered on the GPU, no host waits: the routed copy waits for the caller stream's queued
    // work through an event, and the caller stream waits for the copy through another, so this stays
    // an asynchronous copy on the caller's stream (its streamSynchronize covers it).
    const cudaStream_t callerStream = pStream != nullptr ? *pStream : cudaStreamPerThread;
    dZ = issueOnDeviceOrdered(currentDevice, callerStream, copy.route.device, [&](cudaStream_t routeStream) {
      return issueRawCopy(dst, src, static_cast<size_t>(size), kind, copy, routeStream);
    });
  } else {
    // Same device: use async copy with caller's stream
    dZ = issueRawCopy(dst, src, static_cast<size_t>(size), kind, copy,
                      pStream != nullptr ? *pStream : cudaStreamPerThread);
  }

  if (dZ != 0) {
    printf("Failed on [%p] -> [%p], size: [%lld], direction: [%i], dZ: [%i]\n", src, dst,
           static_cast<long long>(size), flags, static_cast<int>(dZ));

    fflush(stdout);
    fflush(stderr);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(failure);
    return 0;
  }

  return 1;
}

int memsetSync(sd::Pointer dst, int value, sd::LongType size, int flags, sd::Pointer reserved) {
  // Resolve the caller-side exec stream on the CALLER's device, before any device switch
  // (defaultContext() is per current device).
  // Global-scope JNI function — qualify the thread-state explicitly (the
  // tl_dspExecutionStream macro expands unqualified inside namespace sd).
  cudaStream_t execStream = cudaStreamPerThread;
  if (sd::dataBufferThreadState().dspExecutionStream != nullptr) {
    execStream = reinterpret_cast<cudaStream_t>(sd::dataBufferThreadState().dspExecutionStream);
  } else {
    auto* ctxStream = sd::LaunchContext::defaultContext()->getCudaStream();
    if (ctxStream != nullptr) execStream = *ctxStream;
  }

  // Cross-device safety: the memset runs on the device that owns the pointer
  int currentDevice = -1;
  cudaGetDevice(&currentDevice);
  int ownerDevice = -1;
  cudaPointerAttributes ptrAttrs;
  auto attrRes = cudaPointerGetAttributes(&ptrAttrs, reinterpret_cast<void *>(dst));
  if (attrRes == cudaSuccess && ptrAttrs.type == cudaMemoryTypeDevice) {
    ownerDevice = ptrAttrs.device;
  } else {
    sd::DebugHelper::clearExpectedCudaError(attrRes, "memsetSync: cudaPointerGetAttributes failed");
  }
  const bool switchedDevice = ownerDevice >= 0 && ownerDevice != currentDevice;

  // Use cudaMemsetAsync instead of synchronous cudaMemset — synchronous cudaMemset
  // on the legacy stream causes error 906 when another thread is mid-CUDA-graph-capture.
  //
  // Stream choice: the memset MUST be ordered with the allocation lifecycle. Pool
  // allocations resolve to the DSP execution stream or this thread's LaunchContext
  // exec stream (CudaMemoryPool::resolveNullStream); cudaMemsetAsync on
  // cudaStreamPerThread is ordered against NEITHER. Under memory pressure the pool
  // rehands just-freed blocks (with a driver-internal reuse dependency on the
  // ALLOCATING stream only) and trimPool unmaps released reserves — an unordered
  // memset then writes into memory whose free/alloc ops haven't executed yet on
  // their stream: error 700 "illegal memory access" or silent clobber of the
  // previous owner's in-flight reader (bge [32x512] warmup OOM cascade;
  // compute-sanitizer --track-stream-ordered-races flags exactly this pair).
  // Same-stream memset inherits the alloc's ordering end-to-end.
  //
  // The switched path runs on the owning device's per-thread stream. Only
  // cudaMemoryTypeDevice pointers get there (managed failover memory reports
  // cudaMemoryTypeManaged and is never switched), so this IS pool memory that may be
  // a reused block. CudaMemoryPool::memsetAsync makes whichever stream is used wait
  // until the allocation is ready on the stream that allocated it, which also orders
  // a memset issued from another thread or with another device current.
  //
  // No host sync on either path (WS-N): device consumers are stream-ordered after the
  // memset, and host reads go through syncToPrimary's own machinery. The switched path
  // is bridged to the exec stream on the GPU (event wait both ways, issueOnDeviceOrdered)
  // so downstream exec-stream work is ordered against it as well. An exec stream that is
  // capturing cannot wait on an event recorded outside the capture, and an eager memset on
  // another device would never be replayed, so that case is rejected explicitly.
  cudaError_t dZ;
  if (!switchedDevice) {
    dZ = sd::memory::CudaMemoryPool::memsetAsync(reinterpret_cast<void *>(dst), value,
                                                 static_cast<size_t>(size), execStream);
  } else if (sd::DebugHelper::streamIsBeingCaptured(&execStream)) {
    dZ = cudaErrorStreamCaptureUnsupported;
  } else {
    dZ = issueOnDeviceOrdered(currentDevice, execStream, ownerDevice, [&](cudaStream_t routeStream) {
      return sd::memory::CudaMemoryPool::memsetAsync(reinterpret_cast<void *>(dst), value,
                                                     static_cast<size_t>(size), routeStream);
    });
  }

  if (dZ != cudaSuccess) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaMemset failed");
    return 0;
  }

  return 1;
}

int memsetAsync(sd::Pointer dst, int value, sd::LongType size, int flags, sd::Pointer reserved) {
  auto pStream = reinterpret_cast<cudaStream_t *>(reserved);

  // Cross-device safety: detect the device of the pointer
  int targetDevice = -1;
  int currentDevice = -1;
  cudaGetDevice(&currentDevice);
  cudaPointerAttributes ptrAttrs;
  auto attrRes = cudaPointerGetAttributes(&ptrAttrs, reinterpret_cast<void *>(dst));
  if (attrRes == cudaSuccess && ptrAttrs.type == cudaMemoryTypeDevice) {
    targetDevice = ptrAttrs.device;
  } else {
    sd::DebugHelper::clearExpectedCudaError(attrRes, "memsetAsync: cudaPointerGetAttributes failed");
  }

  cudaError_t dZ;
  if (targetDevice >= 0 && targetDevice != currentDevice) {
    // Cross-device: the owning device's per-thread stream (avoids error 906), bridged to the caller's
    // stream on the GPU in both directions (issueOnDeviceOrdered) instead of a host wait, so the memset
    // stays asynchronous and ordered on the caller's stream. A capturing caller stream cannot wait on an
    // event recorded outside its capture, and the eager memset would never replay: rejected explicitly.
    const cudaStream_t callerStream = pStream != nullptr ? *pStream : cudaStreamPerThread;
    if (sd::DebugHelper::streamIsBeingCaptured(pStream)) {
      dZ = cudaErrorStreamCaptureUnsupported;
    } else {
      dZ = issueOnDeviceOrdered(currentDevice, callerStream, targetDevice, [&](cudaStream_t routeStream) {
        return sd::memory::CudaMemoryPool::memsetAsync(reinterpret_cast<void *>(dst), value,
                                                       static_cast<size_t>(size), routeStream);
      });
    }
  } else {
    // A stream of another device fails with cudaErrorInvalidValue and leaves the memory unchanged.
    // A null stream argument is the per-thread stream, as in memcpyAsync.
    dZ = sd::memory::CudaMemoryPool::memsetAsync(reinterpret_cast<void *>(dst), value, static_cast<size_t>(size),
                                                 pStream != nullptr ? *pStream : cudaStreamPerThread);
  }

  if (dZ != cudaSuccess) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaMemsetAsync failed");
    return 0;
  }

  return 1;
}

int destroyEvent(sd::Pointer event) {
  auto pEvent = reinterpret_cast<cudaEvent_t *>(&event);
  auto dZ = cudaEventDestroy(*pEvent);
  if (dZ != 0) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaEventDestroy failed");
  }

  return 1;
}

// Public, caller-requested barrier (Java calls it ON PURPOSE before reading results produced on
// `stream`): kept, scoped to exactly that stream. It is a REQUIRED wait, so it is never skipped silently: a null
// stream handle, or a stream that is being captured (waiting on it is illegal and would invalidate the capture;
// the recorded work has not executed), is reported through the error reference (setErrorCode/setErrorMessage on
// the default LaunchContext, the convention of every failure in this file) and the call returns 0. A caller
// observes it through lastErrorCode()/lastErrorMessage() (cudaStream_t.synchronize, NativeOpsBufferOwner.commit)
// or the 0 result (CudaContext.syncOldStream/syncSpecialStream). The stream's own capture status is the authority
// here (streamIsBeingCaptured): the thread-level capture flags must not decide a requested wait on a different,
// non-capturing stream, which proceeds unchanged. The cudaStreamSynchronize failure branch below keeps its
// historical 1L result (error reference only); changing it is outside INC-30effbd0a500.
int streamSynchronize(sd::Pointer stream) {
  auto pStream = reinterpret_cast<cudaStream_t *>(stream);
  if (pStream == nullptr) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(cudaErrorInvalidValue);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
        "streamSynchronize: null stream handle, the requested wait cannot happen");
    return 0;
  }
  if (sd::DebugHelper::streamIsBeingCaptured(pStream)) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(cudaErrorStreamCaptureUnsupported);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
        "streamSynchronize: the stream is being captured, the requested wait cannot happen");
    return 0;
  }

  auto dZ = cudaStreamSynchronize(*pStream);
  if (dZ != 0) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaStreamSynchronize failed");
  }

  return 1L;
}

// Public, caller-requested barrier on one event the caller recorded (registerEvent): event-scoped,
// never device-wide; kept.
int eventSynchronize(sd::Pointer event) {
  auto pEvent = reinterpret_cast<cudaEvent_t *>(&event);

  auto dZ = cudaEventSynchronize(*pEvent);
  if (dZ != 0) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaEventSynchronize failed");
  }

  return 1L;
}

int getAvailableDevices() {
  int devCnt = 0;
  cudaGetDeviceCount(&devCnt);
  return devCnt;
}

bool isPeerAccessSupported(int srcDevice, int dstDevice) {
  if (srcDevice == dstDevice) return true;
  return sd::memory::CudaMemoryPool::getInstance().isPeerAccessEnabled(srcDevice, dstDevice);
}

void enableDebugMode(bool reallyEnable) { sd::Environment::getInstance().setDebug(reallyEnable); }

void setGridLimit(int gridSize) {
  if (gridSize > 8192) gridSize = 8192;
  if (gridSize < 1) gridSize = 1;
  blockLimit = gridSize;
}

int ompGetMaxThreads() { return maxThreads; }

int ompGetNumThreads() { return maxThreads; }

void setOmpNumThreads(int threads) {
  if (threads > 1024) threads = 1024;
  if (threads < 32) threads = 32;
  maxThreads = threads;
}

/**
 * Sets the number of threads used by OpenBLAS for BLAS operations.
 * On CUDA backend, this is a no-op since we use cuBLAS, not OpenBLAS.
 */
void setOpenBlasThreads(int threads) {
  // No-op on CUDA - we use cuBLAS, not OpenBLAS
  // But still track the setting in Environment for consistency
  sd::Environment::getInstance().setOpenBlasThreads(threads);
}

/**
 * Gets the number of threads OpenBLAS is configured to use.
 * On CUDA backend, returns 0 since we use cuBLAS.
 */
int getOpenBlasThreads() {
  return sd::Environment::getInstance().getOpenBlasThreads();
}

/**
 * Check if BLAS call serialization is enabled.
 * On CUDA backend, this is typically not needed since cuBLAS handles threading internally.
 */
bool isSerializeBlasCalls() {
  return sd::Environment::getInstance().isSerializeBlasCalls();
}

/**
 * Enable or disable BLAS call serialization.
 * On CUDA backend, this is typically not needed since cuBLAS handles threading internally.
 */
void setSerializeBlasCalls(bool serialize) {
  sd::Environment::getInstance().setSerializeBlasCalls(serialize);
}

void enableVerboseMode(bool reallyEnable) { sd::Environment::getInstance().setVerbose(reallyEnable); }

int getDeviceMajor(int device) { return deviceProperties[device].major; }

int getDeviceMinor(int device) { return deviceProperties[device].minor; }

const char *getDeviceName(int device) { return deviceProperties[device].name; }

// No Vulkan SPIR-V disk cache on this backend; every backend must implement
// this NativeOps.h accessor (see legacy/vulkan/NativeOps.cpp's real one).
const char *vulkanSpirvDiskCacheAbi() { return ""; }



void saveNpy(std::string fname, const OpaqueDataBuffer *data, const unsigned int *shape, const unsigned int ndims,
             std::string mode) {
  auto dtype = data->getDataBuffer()->getDataType();
  BUILD_SINGLE_SELECTOR(dtype,cnpy::npy_save,(fname,data->getDataBuffer()->primary(),shape,ndims,mode),SD_COMMON_TYPES);
}


// NOTE: tadOnlyShapeInfo is implemented in NativeOpsHelpers_DataBuffers.cpp
// which is shared between CPU and CUDA builds. The implementation there correctly
// takes OpaqueDataBuffer* and extracts the LongType* via hXShapeInfo->primary().


int memcpyConstantAsync(sd::LongType dst, sd::Pointer src, sd::LongType size, int flags, sd::Pointer reserved) {
  cudaStream_t *pStream = reinterpret_cast<cudaStream_t *>(reserved);

  cudaMemcpyKind kind;

  DEBUG_KERNEL(pStream, -1);

  switch (flags) {
    case 0: {
      kind = cudaMemcpyHostToHost;
    } break;
    case 1: {
      kind = cudaMemcpyHostToDevice;
    } break;
    case 2: {
      kind = cudaMemcpyDeviceToHost;
    }
    case 3: {
      kind = cudaMemcpyDeviceToDevice;
    } break;
  }
  auto dZ = cudaMemcpyToSymbolAsync(getConstantSpace(), const_cast<const void *>(src), size, dst, kind, *pStream);
  if (dZ != 0) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(dZ);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("cudaMemcpyToSymbolAsync failed");
  }

  return 1;
}

sd::Pointer getConstantSpace() {
return sd::ConstantHelper::getInstance().getConstantSpace();
}

// pullRows moved to NativeOps_utils.cu for SD_GCC_FUNCTRACE builds




bool isExperimentalEnabled() { return sd::Environment::getInstance().isExperimentalBuild(); }

// shuffle moved to NativeOps_shuffle.cu for SD_GCC_FUNCTRACE builds

void setOmpMinThreads(int threads) {
  minThreads = sd::math::sd_max<int>(32, threads);
  minThreads = sd::math::sd_min<int>(maxThreads, minThreads);
}

int getDevice() { return sd::AffinityManager::currentDeviceId(); }

// execSummaryStats, execSummaryStatsTad moved to NativeOps_summaryStats.cu for SD_GCC_FUNCTRACE builds

// execReduce3, execReduce3Tad, execReduce3Scalar moved to NativeOps_reduce3.cu for SD_GCC_FUNCTRACE builds

// execScalar, execScalarBool, execScalarTad, execScalarBoolTad moved to NativeOps_scalar.cu for SD_GCC_FUNCTRACE builds

// execRandom, execRandom2, execRandom3, initRandom, destroyRandom, refreshBuffer, reSeedBuffer
// moved to NativeOps_random.cu for SD_GCC_FUNCTRACE builds

/**
 * Return the length of a shape buffer
 * based on the pointer
 * @param buffer  the buffer pointer to check
 * @return
 */
int lengthForShapeBufferPointer(sd::Pointer buffer) {
  auto shapeBuffer = reinterpret_cast<sd::LongType *>(buffer);
  return shape::shapeInfoLength(shape::rank(shapeBuffer));
}

/**
 * The pointer to get the address for
 *
 * @param address the address to get the pointer
 * @return the pointer for the given address
 */

sd::Pointer pointerForAddress(sd::LongType address) { return reinterpret_cast<sd::Pointer>(address); }



void prescanArrayRecursive(sd::Pointer *extras, int *dZ, int *dX, int numElements, int level) {
  auto stream = reinterpret_cast<cudaStream_t *>(extras[1]);
  auto g_scanBlockSums = reinterpret_cast<int **>(extras[2]);

  int blockSize = 512;  // max size of the thread blocks
  int numBlocks = sd::math::sd_max<int>(1, static_cast<int>(ceil(static_cast<float>(numElements) / (2.f * blockSize))));
  int numThreads;

  if (numBlocks > 1)
    numThreads = blockSize;
  else if (sd::isPowerOfTwo(numElements))
    numThreads = numElements / 2;
  else
    numThreads = sd::floorPow2(numElements);

  int numEltsPerBlock = numThreads * 2;

  // if this is a non-power-of-2 array, the last block will be non-full
  // compute the smallest power of 2 able to compute its scan.
  int numEltsLastBlock = numElements - (numBlocks - 1) * numEltsPerBlock;
  int numThreadsLastBlock = sd::math::sd_max<int>(1, numEltsLastBlock / 2);
  int np2LastBlock = 0;
  int sharedMemLastBlock = 0;

  if (numEltsLastBlock != numEltsPerBlock) {
    np2LastBlock = 1;

    if (!sd::isPowerOfTwo(numEltsLastBlock)) numThreadsLastBlock = sd::floorPow2(numEltsLastBlock);

    unsigned int extraSpace = (2 * numThreadsLastBlock) / NUM_BANKS;
    sharedMemLastBlock = sizeof(int) * (2 * numThreadsLastBlock + extraSpace);
  }

  // padding space is used to avoid shared memory bank conflicts
  int extraSpace = numEltsPerBlock / NUM_BANKS;
  int sharedMemSize = sizeof(int) * (numEltsPerBlock + extraSpace);

  // setup execution parameters
  // if NP2, we process the last block separately
  dim3 grid(sd::math::sd_max<int>(1, numBlocks - np2LastBlock), 1, 1);
  dim3 threads(numThreads, 1, 1);
  dim3 gridOnes(1, 1, 1);
  dim3 threadsOnes(numThreadsLastBlock, 1, 1);

  if (sharedMemSize < 2048) sharedMemSize = 2048;

  if (sharedMemLastBlock < 2048) sharedMemLastBlock = 2048;

  // execute the scan
  if (numBlocks > 1) {
    sd::prescanLauncher<true, false>(grid, threads, sharedMemSize, stream, dZ, dX, g_scanBlockSums[level],
                                     numThreads * 2, 0, 0);
    if (np2LastBlock) {
      sd::prescanLauncher<true, true>(gridOnes, threadsOnes, sharedMemLastBlock, stream, dZ, dX, g_scanBlockSums[level],
                                      numEltsLastBlock, numBlocks - 1, numElements - numEltsLastBlock);
    }

    // After scanning all the sub-blocks, we are mostly done.  But now we
    // need to take all of the last values of the sub-blocks and scan those.
    // This will give us a new value that must be sdded to each block to
    // get the final results.
    // recursive (CPU) call
    prescanArrayRecursive(extras, g_scanBlockSums[level], g_scanBlockSums[level], numBlocks, level + 1);

    sd::uniformAdd<<<grid, threads, 1024, *stream>>>(dZ, g_scanBlockSums[level], numElements - numEltsLastBlock, 0, 0);
    sd::DebugHelper::checkGlobalErrorCode("uniform addfailed(...) failed");

    if (np2LastBlock) {
      sd::uniformAdd<<<1, numThreadsLastBlock, 1024, *stream>>>(dZ, g_scanBlockSums[level], numEltsLastBlock, numBlocks - 1,
          numElements - numEltsLastBlock);
      sd::DebugHelper::checkGlobalErrorCode("concat general case failed(...) failed");

    }
  } else if (sd::isPowerOfTwo(numElements)) {
    sd::prescanLauncher<false, false>(grid, threads, sharedMemSize, stream, dZ, dX, 0, numThreads * 2, 0, 0);

  } else {
    sd::prescanLauncher<false, true>(grid, threads, sharedMemSize, stream, dZ, dX, 0, numElements, 0, 0);
  }

  sd::DebugHelper::checkErrorCode(stream, "prescanArray(...) failed");
}

// execReduce3All moved to NativeOps_reduce3.cu for SD_GCC_FUNCTRACE builds

// sort, sortByKey, sortByValue, sortTadByKey, sortTadByValue, sortTad
// moved to NativeOps_sort.cu for SD_GCC_FUNCTRACE builds

// tryPointerKernel, tryPointer moved to NativeOps_utils.cu for SD_GCC_FUNCTRACE builds



bool isBlasVersionMatches(int major, int minor, int build) {
  auto result = major == sd::Environment::getInstance()._blasMajorVersion &&
                minor == sd::Environment::getInstance()._blasMinorVersion &&
                build == sd::Environment::getInstance()._blasPatchVersion;

  if (!result) {
    sd_printf("CUDA/cuBLAS version mismatch. Expected: %i.%i.%i but got %i.%i.%i instead\n",
              sd::Environment::getInstance()._blasMajorVersion, sd::Environment::getInstance()._blasMinorVersion,
              sd::Environment::getInstance()._blasPatchVersion, major, minor, build);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(152);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("CUDA/cuBLAS version mismatch");
  }

  return result;
}


void setGraphContextCudaContext(Context *ptr, void *stream, void *reductionPointer,
                                void *allocationPointer) {
  ptr->setCudaContext(stream, reductionPointer, allocationPointer);
}




int binaryLevel() { return 0; }

int optimalLevel() { return 0; }

bool isMinimalRequirementsMet() { return true; }

bool isOptimalRequirementsMet() { return true; }








void setShapeBuffer(sd::LongType *inputShapeData,sd::DataType dt,sd::LongType *bufferToSet,char order,int elementWiseStride,bool isEmpty,bool isView) {
  if (inputShapeData == nullptr) THROW_EXCEPTION("setShapeBuffer: inputShapeData is null");

  if (bufferToSet == nullptr) THROW_EXCEPTION("setShapeBuffer: bufferToSet is null");
  sd::LongType rank = inputShapeData[0];
  if (rank > SD_MAX_RANK || rank < 0) THROW_EXCEPTION("Invalid rank for shape buffer.");
  std::vector<sd::LongType> shape;
  std::vector<sd::LongType> strides;
  // shape, stride, data type
  for (sd::LongType i = 1; i < rank * 2 + 1; i++) {
    if (i <= rank) {
      shape.push_back(inputShapeData[i]);
    } else if (shape.size() == rank) {
      strides.push_back(inputShapeData[i]);
    }
  }

  auto len = shape::shapeInfoLength(rank);
  for (int i = 0; i < len; i++) {
    bufferToSet[i] = inputShapeData[i];
  }

  sd::ArrayOptions::setDataType(bufferToSet, dt);
  if (isView) {
    sd::ArrayOptions::toggleIsView(bufferToSet);
  }
  if (!sd::ArrayOptions::isEmpty(inputShapeData) && isEmpty) {
    sd::ArrayOptions::toggleIsEmpty(bufferToSet);
  }

  if (rank == 0) {
    // detect when the shape buffer values are unset.
    auto len = shape::shapeInfoLength(rank);
    // min number of values in a shape info buffer
    bool allZero = true;
    for (int i = 0; i < len; i++) {
      if (bufferToSet[i] != 0) {
        allZero = false;
        break;
      }
    }

    if (allZero) {
      THROW_EXCEPTION("Found shape buffer with all zero values. Values likely unset.");
    }
  }
}

////////////////////////////////////////////////////////////////////////
// CUDA-specific clearLastError implementation
// Clears both the ErrorReference and the CUDA runtime error state.
// IMPORTANT: This must NOT trigger ContextBuffers initialization (which
// creates CUDA streams via cudaStreamCreate). When GPU memory is tight,
// cudaStreamCreate fails with error 2 (cudaErrorMemoryAllocation),
// turning a recoverable clear-error call into a fatal exception.
void clearLastError() {
  // Clear any pending CUDA errors first (lightweight, no context needed)
  cudaGetLastError();

  // Clear the ErrorReference if contexts are already initialized.
  // contexts() returns the static vector; if it's empty, no LaunchContext
  // has been created yet and we skip to avoid triggering initialization.
  try {
    auto ctx = sd::LaunchContext::defaultContext();
    if (ctx != nullptr) {
      ctx->errorReference()->setErrorCode(0);
      ctx->errorReference()->setErrorMessage("");
    }
  } catch (...) {
    // If defaultContext() fails (e.g., cudaStreamCreate error 2 during
    // ContextBuffers initialization under memory pressure), just clear
    // the CUDA error it produced and continue. The ErrorReference clearing
    // is best-effort — the critical part (cudaGetLastError above) already ran.
    cudaGetLastError();
  }
}

// ========================
// Workspace Management API Implementation (CUDA)
// ========================

OpaqueWorkspace createNativeWorkspace(sd::LongType initialSize) {
    // Host-only workspace: primarySize=0 (no GPU memory), secondarySize=initialSize (pinned host).
    // The ALLOCATE macro in C++ ops defaults to HOST allocation (secondarySize), so this provides
    // bump allocation for shape calculations and op temporaries without allocating GPU memory.
    // This avoids the CudaMemoryPool conflict that previously required disabling the workspace
    // (CudaMemoryPool's cudaMallocAsync conflicted with Java-side CUDA workspace allocations).
    // Without workspace, C++ op temporaries use aligned_alloc/free on the glibc heap, and buffer
    // overruns corrupt adjacent malloc metadata, causing cumulative heap corruption that manifests
    // as SIGABRT during JVM shutdown after ~256 decode steps.
    return new sd::memory::Workspace(0, initialSize);
}

void destroyNativeWorkspace(OpaqueWorkspace workspace) {
    if (workspace != nullptr) {
        delete workspace;
    }
}

void workspaceScopeIn(OpaqueWorkspace workspace) {
    if (workspace != nullptr) {
        workspace->scopeIn();
    }
}

void workspaceScopeOut(OpaqueWorkspace workspace) {
    if (workspace != nullptr) {
        workspace->scopeOut();
    }
}

void attachWorkspaceToContext(OpaqueContext* ctx, OpaqueWorkspace workspace) {
    if (ctx != nullptr) {
        ctx->attachWorkspace(workspace);
    }
}

void detachWorkspaceFromContext(OpaqueContext* ctx) {
    if (ctx != nullptr) {
        ctx->forgetWorkspace();
    }
}

sd::LongType getWorkspaceCurrentOffset(OpaqueWorkspace workspace) {
    if (workspace == nullptr) return 0;
    return workspace->getCurrentOffset();
}

sd::LongType getWorkspaceAllocatedSize(OpaqueWorkspace workspace) {
    if (workspace == nullptr) return 0;
    return workspace->getAllocatedSize();
}

// Multi-Backend Workspace API (CUDA)
using namespace sd::memory;

OpaqueMultiBackendWorkspace createNativeMultiBackendWorkspace(
    sd::LongType initialSize, int primaryDeviceType, int primaryDeviceIndex) {
    return createMultiBackendWorkspace(initialSize, primaryDeviceType, primaryDeviceIndex);
}

OpaqueMultiBackendWorkspace createNativeMultiBackendWorkspaceWithConfig(
    sd::LongType initialSize, sd::LongType maxSize, bool crossDeviceMirroring,
    bool asyncTransfers, int primaryDeviceType, int primaryDeviceIndex, const char* id) {
    return createMultiBackendWorkspaceWithConfig(initialSize, maxSize, crossDeviceMirroring,
        asyncTransfers, primaryDeviceType, primaryDeviceIndex, id);
}

void destroyNativeMultiBackendWorkspace(OpaqueMultiBackendWorkspace handle) {
    destroyMultiBackendWorkspace(handle);
}

void* nativeMbwAllocateBytes(OpaqueMultiBackendWorkspace handle, sd::LongType numBytes) {
    return mbwAllocateBytes(handle, numBytes);
}

void nativeMbwScopeIn(OpaqueMultiBackendWorkspace handle) {
    mbwScopeIn(handle);
}

void nativeMbwScopeOut(OpaqueMultiBackendWorkspace handle) {
    mbwScopeOut(handle);
}

void nativeMbwTransferTo(OpaqueMultiBackendWorkspace handle,
    int srcDeviceType, int srcDeviceIndex, int dstDeviceType, int dstDeviceIndex) {
    mbwTransferTo(handle, srcDeviceType, srcDeviceIndex, dstDeviceType, dstDeviceIndex);
}

int nativeMbwGetCoherenceState(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex) {
    return mbwGetCoherenceState(handle, deviceType, deviceIndex);
}

void nativeMbwSetCoherenceState(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex, int state) {
    mbwSetCoherenceState(handle, deviceType, deviceIndex, state);
}

void nativeMbwSetCrossDeviceMirroring(OpaqueMultiBackendWorkspace handle, bool enabled) {
    mbwSetCrossDeviceMirroring(handle, enabled);
}

sd::LongType nativeMbwGetTotalAllocatedSize(OpaqueMultiBackendWorkspace handle) {
    return mbwGetTotalAllocatedSize(handle);
}

void* nativeMbwAllocateBytesOnDevice(OpaqueMultiBackendWorkspace handle,
    sd::LongType numBytes, int deviceType, int deviceIndex) {
    return mbwAllocateBytesOnDevice(handle, numBytes, deviceType, deviceIndex);
}

void nativeMbwSyncDevice(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    mbwSyncDevice(handle, deviceType, deviceIndex);
}

void nativeMbwSyncAllDevices(OpaqueMultiBackendWorkspace handle) {
    mbwSyncAllDevices(handle);
}

sd::LongType nativeMbwGetAllocatedSizeOnDevice(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex) {
    return mbwGetAllocatedSizeOnDevice(handle, deviceType, deviceIndex);
}

sd::LongType nativeMbwGetCurrentOffset(OpaqueMultiBackendWorkspace handle) {
    return mbwGetCurrentOffset(handle);
}

sd::LongType nativeMbwGetCurrentOffsetOnDevice(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex) {
    return mbwGetCurrentOffsetOnDevice(handle, deviceType, deviceIndex);
}

void nativeMbwReleaseOnDevice(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    mbwReleaseOnDevice(handle, deviceType, deviceIndex);
}

int nativeMbwGetActiveDeviceCount(OpaqueMultiBackendWorkspace handle) {
    return mbwGetActiveDeviceCount(handle);
}

bool nativeMbwHasDeviceAllocation(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    return mbwHasDeviceAllocation(handle, deviceType, deviceIndex);
}

void nativeMbwEnsureValidOn(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    mbwEnsureValidOn(handle, deviceType, deviceIndex);
}

void nativeMbwEnsureWorkspaceOnDevice(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex,
                                      sd::LongType minSize) {
    mbwEnsureWorkspaceOnDevice(handle, deviceType, deviceIndex, minSize);
}

void nativeMbwMarkModified(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    mbwMarkModified(handle, deviceType, deviceIndex);
}

void nativeMbwInvalidateDevice(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    mbwInvalidateDevice(handle, deviceType, deviceIndex);
}

void nativeMbwInvalidateAllExcept(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    mbwInvalidateAllExcept(handle, deviceType, deviceIndex);
}

void nativeMbwSetFailNextTransfer(OpaqueMultiBackendWorkspace handle, bool fail) {
    mbwSetFailNextTransfer(handle, fail);
}

// Constant Cache Statistics API (CUDA)
SD_LIB_EXPORT sd::LongType getConstantCacheBytes(int deviceId) {
    return sd::ConstantHelper::getInstance().getCachedAmount(deviceId);
}

SD_LIB_EXPORT sd::LongType getTadCacheEntries() {
    return sd::ConstantTadHelper::getInstance().getCachedEntries();
}

SD_LIB_EXPORT sd::LongType getTadCacheBytes() {
    return sd::ConstantTadHelper::getInstance().getCachedBytes();
}

SD_LIB_EXPORT void clearConstantCache() {
    // ConstantHelper doesn't have a purge method - constants are cached for lifetime
    // This is a no-op for now
}

SD_LIB_EXPORT void clearTadCache() {
    sd::ConstantTadHelper::getInstance().clearCache();
}
