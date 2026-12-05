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

//
//  @author raver119@gmail.com
//
#include <array/DataBuffer.h>
#include <array/DataTypeUtils.h>
#include <array/PrimaryPointerDeallocator.h>
#include <atomic>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstring>
#include <execution/AffinityManager.h>
#include <string>
#include <execution/LaunchContext.h>
#include <helpers/ConstantHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/logger.h>
#include <helpers/shape.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <mutex>
#include <ops/specials.h>
#include <ops/impl/specials_double.hpp>
#include <system/selective_rendering.h>
#define CONSTANT_LIMIT 49152

__constant__ char deviceConstantMemory[CONSTANT_LIMIT];

SD_BACKEND_ABI_NAMESPACE_BEGIN

namespace {
SD_INLINE cudaStream_t captureSafeStreamOrDefault() {
  // Thin no-arg adapter over the authority — see DebugHelper::captureSafeStream. The three-tier
  // priority lives ONCE there; never re-derive the tl_* checks here.
  auto* streamPtr = LaunchContext::defaultContext()->getCudaStream();
  cudaStream_t lcStream = (streamPtr != nullptr) ? *streamPtr : nullptr;
  return DebugHelper::captureSafeStream(lcStream);
}
}  // namespace

void * ConstantHelper::getConstantSpace() {
  // Always use memory pool for constant space
  // The __constant__ memory approach via cudaGetSymbolAddress was causing issues
  // with CUDA module registration timing, leading to error 400 on kernel launches.
  // Using regular device memory is functionally equivalent and more reliable.
  int deviceId = 0;
  cudaGetDevice(&deviceId);
  void* ptr = memory::CudaMemoryPool::getInstance().allocate(CONSTANT_LIMIT, deviceId, nullptr);
  if (ptr == nullptr) {
    // CudaMemoryPool::allocate returns a pointer, not a cudaError_t, so there is no
    // specific expected error to cite here; drain whatever is pending before throwing below.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "ConstantHelper.cu: getConstantSpace allocate failed");
    std::string msg = "Failed to allocate constant space; Error code: [" + std::to_string((int)cudaErrorMemoryAllocation) + "]";
    THROW_EXCEPTION(msg.c_str());
  }
  return ptr;
}

int ConstantHelper::getCurrentDevice() { return AffinityManager::currentDeviceId(); }

int ConstantHelper::getNumberOfDevices() { return AffinityManager::numberOfDevices(); }

ConstantHelper::ConstantHelper() {
  // Force CUDA runtime initialization by making a simple API call
  // This ensures the CUDA context and module registration happen before we use any CUDA features
  cudaFree(0);

  // Clear any stale CUDA errors from previous operations
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "ConstantHelper.cu: ConstantHelper ctor entry hygiene clear");

  auto initialDevice = getCurrentDevice();

  auto numDevices = getNumberOfDevices();
  _devicePointers.resize(numDevices);
  _deviceOffsets.resize(numDevices);
  _cache.resize(numDevices);
  _counters.resize(numDevices);

  // filling all pointers
  try {
    for (int e = 0; e < numDevices; e++) {
      auto res = cudaSetDevice(e);
      if (res != 0) {
        // Constructor runs at process init (getInstance), well before any capture.
        DebugHelper::clearExpectedCudaError(res, "ConstantHelper.cu: ConstantHelper ctor cudaSetDevice failed");
        std::string msg = "cudaSetDevice failed; Error code: [" + std::to_string(res) + "]";
        THROW_EXCEPTION(msg.c_str());
      }
      auto constant = getConstantSpace();

      SD_MAP_IMPL<ConstantDescriptor, ConstantHolder *> devCache;

      _devicePointers[e] = constant;
      _deviceOffsets[e] = 0;
      _cache[e] = devCache;
      _counters[e] = 0L;
    }

    //
    auto res = cudaSetDevice(initialDevice);
    if (res != 0) {
      DebugHelper::clearExpectedCudaError(res, "ConstantHelper.cu: ConstantHelper ctor final cudaSetDevice failed");
      std::string msg = "Final cudaSetDevice failed; Error code: [" + std::to_string(res) + "]";
      THROW_EXCEPTION(msg.c_str());
    }
  } catch (...) {
    // getInstance publishes no instance, so its next call constructs again. The constant space this attempt already
    // allocated is freed (CudaMemoryPool::free never throws) and the caller's device is restored, so a retry leaks
    // nothing. The exception in flight is the one reported; the restore's own status is only cleared.
    for (int e = 0; e < numDevices; e++) {
      if (_devicePointers[e] != nullptr) memory::CudaMemoryPool::getInstance().free(_devicePointers[e], e, nullptr);
      _devicePointers[e] = nullptr;
    }
    const cudaError_t restored = cudaSetDevice(initialDevice);
    DebugHelper::clearExpectedCudaErrorNoexcept(restored, "ConstantHelper.cu: ConstantHelper ctor failure-path cudaSetDevice");
    throw;
  }

  // Clear any errors that may have accumulated
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "ConstantHelper.cu: ConstantHelper ctor exit hygiene clear");
}

ConstantHelper::~ConstantHelper() {
  for (const auto &v : _cache) {
    for (const auto &c : v) {
      delete c.second;
    }
  }
}

ConstantHelper &ConstantHelper::getInstance() {
  // Published only after the constructor returns: a constructor that throws leaves it null and the next call
  // constructs again (std::call_once's retry after a throw is not relied on, libstdc++ PR 66146). On the per-op path
  // this is one acquire load and the null check, no lock; both statics are constant-initialized. The lock is held
  // across the construction, so no two are built.
  static std::atomic<ConstantHelper*> instance{nullptr};
  ConstantHelper* current = instance.load(std::memory_order_acquire);
  if (current != nullptr) return *current;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  current = instance.load(std::memory_order_relaxed);
  if (current == nullptr) {
    current = new ConstantHelper();
    instance.store(current, std::memory_order_release);
  }
  return *current;
}

void *ConstantHelper::replicatePointer(void *src, size_t numBytes, memory::Workspace *workspace) {
  std::lock_guard<std::mutex> lock(_mutex);

  auto deviceId = getCurrentDevice();
  Pointer constantPtr = nullptr;
  LongType constantOffset = 0L;
  if (_devicePointers[deviceId] == 0) {
    auto constant = getConstantSpace();

    // filling default ptr, which will be 0 probably
    _devicePointers[deviceId] = constant;
    _deviceOffsets[deviceId] = 0;
    constantPtr = constant;
  } else {
    constantPtr = _devicePointers[deviceId];
    constantOffset = _deviceOffsets[deviceId];
  }

  int8_t *ptr = nullptr;
  bool usedPinnedHost = false;
  // One capture decision for the whole call: R || G. G is ground truth on the stream the H2D is
  // enqueued on; R (inCaptureRegion) keeps the capture branch for the whole DSP region, including the
  // pre-begin span and live gaps. The allocation below is NOT stream-gated: CudaMemoryPool::allocate
  // bump-allocates from the capture workspace whenever the region flag is set, so the copy branch must
  // agree with it. Taking the non-capture branch in those spans (G alone) would also add a
  // cudaStreamSynchronize (the publication barrier below) to a span where one capture may follow, and
  // that has not been proven safe (INC-30effbd0a500; DH-ASSEMBLY 11.5a). Same union as
  // DataTransferManager::copyingRefused.
  cudaStream_t constantWorkStream = captureSafeStreamOrDefault();
  const bool capturing = DebugHelper::inCaptureRegion() || DebugHelper::streamIsBeingCaptured(&constantWorkStream);
  if (workspace == nullptr) {
    // Constant shape buffers MUST be on the correct device or GPU-accessible from all devices.
    // If allocateFailover places a shape buffer on a different device, non-P2P GPUs can't
    // access it → CUDA error 700 (illegal memory access). Fix: trim + retry, then fall back
    // to pinned host memory which is accessible from ALL GPUs.
    int actualDevice = deviceId;
    size_t allocSize = numBytes + SD_ALLOC_PADDING;
    // During CUDA graph capture, allocations MUST use the captured stream.
    // Using nullptr (legacy default stream) causes implicit sync with the captured
    // stream, invalidating the capture (error 901).
    // Order cudaMallocAsync with the non-capture H2D copy below. Allocation on
    // the legacy stream is not ordered before a copy on cudaStreamPerThread.
    cudaStream_t allocStream = cudaStreamPerThread;
    if (capturing) {
      allocStream = captureSafeStreamOrDefault();
    }
    ptr = reinterpret_cast<int8_t*>(
        memory::CudaMemoryPool::getInstance().allocate(allocSize, deviceId, allocStream, &actualDevice));
    if (ptr == nullptr && capturing) {
      // During CUDA graph capture, CudaMemoryPool::allocate() uses the capture
      // workspace (bump allocator). If it returned nullptr, the workspace is
      // exhausted. The fallback paths (trimPool, cudaMallocHost, pool.free) are
      // all synchronous or use nullptr stream, which would poison the capture
      // stream (error 901). Abort immediately — the caller's capture segment
      // will fall back to slot-by-slot execution.
      THROW_EXCEPTION("[DEVICE] replicatePointer: capture workspace exhausted during CUDA graph capture. "
                      "Increase via -Dnd4j.dsp.captureWorkspaceMb=512 or ND4J_DSP_CAPTURE_WORKSPACE_MB=512");
    }
    if (ptr == nullptr) {
      // Shape buffers are tiny (~200 bytes). Failure likely means a stale CUDA
      // error is blocking allocations, not true OOM. Clear errors, trim pool, retry.
      // Reached only when NOT capturing (the capturing+null case above already threw).
      // A benign stale error is explicitly anticipated here, so record rather than throw.
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
          "ConstantHelper.cu: replicatePointer pool alloc nullptr retry");
      memory::CudaMemoryPool::getInstance().trimPool(deviceId);
      ptr = reinterpret_cast<int8_t*>(
          memory::CudaMemoryPool::getInstance().allocate(allocSize, deviceId, allocStream, &actualDevice));
    }
    if (ptr == nullptr) {
      // Pool retry failed — fall back to pinned host memory which is
      // GPU-accessible from ALL devices. Shape buffers are read-only constants
      // so pinned host is safe and avoids OOM for trivial allocations.
      // Same non-capturing reachability and benign-stale-error reasoning as above.
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
          "ConstantHelper.cu: replicatePointer pool retry nullptr, falling back to pinned host");
      auto hostRes = cudaMallocHost(reinterpret_cast<void**>(&ptr), allocSize);
      if (hostRes != cudaSuccess || ptr == nullptr) {
        DebugHelper::clearExpectedCudaError(hostRes,
            "ConstantHelper.cu: replicatePointer pool+pinned host allocation failed");
        THROW_EXCEPTION("[DEVICE] replicatePointer allocation failed (pool + pinned host both failed)");
      }
      // Register in hostAllocations_ so CudaMemoryPool::free() can route to cudaFreeHost
      memory::CudaMemoryPool::getInstance().registerHostAllocation(ptr, allocSize);
      usedPinnedHost = true;
      sd_debug("replicatePointer: pool alloc failed for device %d, using pinned host (%zu bytes)\n",
               deviceId, allocSize);
    }
    if (actualDevice != deviceId) {
      // Wrong device: free and fall back to pinned host memory immediately.
      // Shape/constant buffers are tiny (~200 bytes). Using pinned host memory
      // (cudaMallocHost) is safe because it's GPU-accessible from ALL devices,
      // including non-P2P GPUs. This avoids expensive cudaDeviceSynchronize()
      // calls that would block all GPU compute for a tiny allocation.
      memory::CudaMemoryPool::getInstance().free(ptr, actualDevice, nullptr);
      ptr = nullptr;

      auto hostRes = cudaMallocHost(reinterpret_cast<void**>(&ptr), allocSize);
      if (hostRes != cudaSuccess || ptr == nullptr) {
        DebugHelper::clearExpectedCudaError(hostRes,
            "ConstantHelper.cu: replicatePointer wrong-device pinned host fallback allocation failed");
        THROW_EXCEPTION("[DEVICE] replicatePointer: pinned host fallback allocation failed");
      }
      // Register in hostAllocations_ so CudaMemoryPool::free() can route to cudaFreeHost
      memory::CudaMemoryPool::getInstance().registerHostAllocation(ptr, allocSize);
      usedPinnedHost = true;
      sd_debug("replicatePointer: device %d OOM, using pinned host for constant (%zu bytes)\n",
               deviceId, numBytes);
    }
  } else {
    size_t allocSize = numBytes + SD_ALLOC_PADDING;
    ptr = reinterpret_cast<int8_t*>(workspace->allocateBytes(memory::MemoryType::DEVICE, allocSize));
    if (ptr == nullptr) {
      THROW_EXCEPTION("[DEVICE] replicatePointer workspace allocation failed");
    }
  }

  if (usedPinnedHost) {
    // Host-to-host copy for pinned memory (no CUDA context needed)
    memcpy(ptr, src, numBytes);
  } else {
    if (capturing) {
      // During CUDA graph capture, synchronous cudaMemcpy on the legacy default stream
      // implicitly syncs with ALL named streams (including the captured stream), causing
      // capture invalidation (error 901). Use cudaMemcpyAsync on the CAPTURED stream
      // so it becomes a recorded graph node.
      //
      //  The H2D memcpy node bakes the source address into the graph. If `src`
      // points to stack/temporary memory, graph replay will read garbage (the stack frame
      // is gone). Copy src into the capture host workspace (persistent pinned memory) first,
      // matching the pattern in DataBuffer::syncToSpecial().
      cudaStream_t capturedStream = captureSafeStreamOrDefault();

      // Check if the capture has been invalidated before attempting memcpy.
      // A prior op (e.g., data-dependent Where) may have invalidated the capture
      // via host sync. Detect this early and skip — the capture loop will handle it.
      cudaStreamCaptureStatus capStat;
      auto capChk = cudaStreamGetCaptureInfo(capturedStream, &capStat, nullptr);
      if (capChk != cudaSuccess || capStat == cudaStreamCaptureStatusInvalidated) {
        // Capture already invalidated, or the query itself failed (tolerated
        // the same way) — skip memcpy, let capture loop detect and abort. A
        // query failure must be drained here before any unrelated CUDA call
        // inherits it.
        if (capChk != cudaSuccess) {
          DebugHelper::clearExpectedCudaError(capChk, "ConstantHelper: cudaStreamGetCaptureInfo failed");
        }
        return reinterpret_cast<int8_t*>(ptr) + constantOffset;
      }

      // The recorded node must read from memory that lives as long as the graph: the pinned
      // capture host workspace, which the replay handle adopts. `src` is caller-owned and may be
      // gone (or rewritten) by replay time, so a capture without staging room is refused rather
      // than recorded with `src` baked in. Allocating a fresh pinned block here is not an option:
      // cudaHostAlloc is not capture-safe on the capturing thread. When the stream is not actually
      // capturing (DSP replay gap ops run with the capture flags set), the copy executes now and a
      // pageable `src` is staged by the driver before cudaMemcpyAsync returns, so `src` is fine.
      const size_t aligned = (numBytes + 255) & ~size_t(255);
      const bool fits = tl_captureHostWorkspace != nullptr &&
                        tl_captureHostWorkspaceOffset <= tl_captureHostWorkspaceSize &&
                        aligned <= tl_captureHostWorkspaceSize - tl_captureHostWorkspaceOffset;
      const bool recorded = capStat == cudaStreamCaptureStatusActive;
      void* h2dSource = src;
      if (fits) {
        h2dSource = static_cast<char*>(tl_captureHostWorkspace) + tl_captureHostWorkspaceOffset;
        tl_captureHostWorkspaceOffset += aligned;
        std::memcpy(h2dSource, src, numBytes);
      } else if (recorded) {
        std::string errorMessage =
            "ConstantHelper::replicatePointer: capture host workspace " +
            std::string(tl_captureHostWorkspace == nullptr ? "is not available" : "is exhausted") +
            " while staging a " + std::to_string(numBytes) + "-byte constant upload (used " +
            std::to_string(tl_captureHostWorkspaceOffset) + " of " + std::to_string(tl_captureHostWorkspaceSize) +
            " bytes); refusing to record a copy whose host source is a caller-owned address";
        THROW_EXCEPTION(errorMessage.c_str());
      }
      // Pool copy: records the allocation-readiness dependency (an external wait under capture).
      auto res = memory::CudaMemoryPool::memcpyAsync(ptr, h2dSource, numBytes, cudaMemcpyHostToDevice,
                                                     capturedStream);
      if (res != 0) {
        std::string errorMessage = "cudaMemcpyAsync (graph capture) failed with error code " + std::to_string(res);
        THROW_EXCEPTION(errorMessage.c_str());
      }
    } else {
      // Non-capture path. Destination is either real device VRAM on deviceId, or host-
      // resident memory (managed pages on host — allocateFailover hands non-P2P secondary
      // devices cudaMallocManaged with actualDevice=deviceId but PreferredLocation=CPU).
      // Try an ASYNC H2D first; the driver rejects it with cudaErrorInvalidValue when the
      // dst is host-resident (both endpoints host, pageable src) — then fall back to a plain
      // HOST copy (UVA migrates the pages to the device on first access). This keeps the
      // real-device path async and NEVER uses a synchronous cudaMemcpy / cudaDeviceSynchronize.
      // ASYNC H2D on the current device's per-thread stream. The destination MUST be real
      // device VRAM on deviceId — the allocation above is responsible for that. If it is
      // host-resident managed memory (allocateFailover fallback), this returns
      // cudaErrorInvalidValue; that is a real allocation bug to fix at the source, NOT to
      // paper over with a synchronous copy. Never a synchronous cudaMemcpy / cudaDeviceSynchronize here.
      cudaSetDevice(deviceId);
      auto res = memory::CudaMemoryPool::memcpyAsync(ptr, src, numBytes, cudaMemcpyHostToDevice, cudaStreamPerThread);
      if (res != cudaSuccess) {
        // Non-capture path only (the "Non-capture path" branch above).
        DebugHelper::clearExpectedCudaError(res,
            "ConstantHelper.cu: replicatePointer non-capture cudaMemcpyAsync failed");
        std::string errorMessage = "cudaMemcpyAsync (constant helper) failed with error code "
            + std::to_string(res) + " — secondary-device constant is not on device VRAM (allocation bug)";
        THROW_EXCEPTION(errorMessage.c_str());
      }
      // Publication barrier, scoped to this thread's per-thread stream (which carries only this
      // allocation and this upload — no compute is drained). The returned pointer goes into
      // process-wide caches (constant shape buffers, TAD packs) and is consumed by kernels on ANY
      // thread's stream from then on, with no consumer-side hook to wait on a per-entry event;
      // completing the upload before the pointer is published is the only ordering every future
      // consumer inherits. Paid once per cache miss, never in steady state. Capture never gets
      // here (the branch above records the copy into the graph instead).
      auto syncRes = cudaStreamSynchronize(cudaStreamPerThread);
      if (syncRes != cudaSuccess) {
        std::string errorMessage = "Constant helper copy synchronization failed: "
            + std::string(cudaGetErrorString(syncRes));
        THROW_EXCEPTION(errorMessage.c_str());
      }
    }
  }

  constantPtr = ptr;
  return reinterpret_cast<int8_t *>(constantPtr) + constantOffset;
}

ConstantDataBuffer *ConstantHelper::constantBuffer(const ConstantDescriptor &descriptor, DataType dataType) {
  const auto deviceId = getCurrentDevice();

  ConstantHolder *holder = nullptr;
  {
    std::lock_guard<std::mutex> cacheLock(_mutexHolder);
    auto &deviceCache = _cache[deviceId];
    auto found = deviceCache.find(descriptor);
    if (found == deviceCache.end()) {
      found = deviceCache.emplace(descriptor, new ConstantHolder()).first;
    }
    holder = found->second;
  }

  ConstantDataBuffer *result;

  // access to this holder instance is synchronous
  std::lock_guard<std::mutex> lock(*holder->mutex());

  if (holder->hasBuffer(dataType)) {
    result = holder->getConstantDataBuffer(dataType);
  } else {
    auto numBytes = descriptor.length() * DataTypeUtils::sizeOf(dataType);
    auto cbuff = std::make_shared<PointerWrapper>(new int8_t[numBytes], std::make_shared<PointerDeallocator>());
    _counters[deviceId] += numBytes;

    // create buffer with this dtype
    if (descriptor.isFloat()) {
      BUILD_DOUBLE_SELECTOR(
          sd::DataType::DOUBLE, dataType, SpecialTypeConverter::convertGeneric,
          (nullptr, const_cast<double *>(descriptor.floatValues().data()), descriptor.length(), cbuff->pointer()),
          (DOUBLE, double), SD_COMMON_TYPES);
    } else if (descriptor.isInteger()) {
      BUILD_DOUBLE_SELECTOR(sd::DataType::INT64, dataType, SpecialTypeConverter::convertGeneric,
                            (nullptr, const_cast<LongType *>(descriptor.integerValues().data()),
                                descriptor.length(), cbuff->pointer()),
                            (INT64, LongType), SD_COMMON_TYPES);
    }

    auto dbuff = std::make_shared<PointerWrapper>(
        replicatePointer(cbuff->pointer(), descriptor.length() * DataTypeUtils::sizeOf(dataType)));

    ConstantDataBuffer *dataBuffer = new ConstantDataBuffer(cbuff, dbuff, descriptor.length(), dataType);

    holder->addBuffer(*dataBuffer, dataType);
    result = holder->getConstantDataBuffer(dataType);
  }

  return result;
}

LongType ConstantHelper::getCachedAmount(int deviceId) {
  int numDevices = getNumberOfDevices();
  if (deviceId >= numDevices || deviceId < 0)
    return 0L;
  else
    return _counters[deviceId];
}

SD_BACKEND_ABI_NAMESPACE_END

namespace sd {
BUILD_DOUBLE_TEMPLATE(void SpecialTypeConverter::convertGeneric,
                      (sd::Pointer*, void*, sd::LongType, void*),
                      SD_FLOAT_TYPES, SD_COMMON_TYPES);

BUILD_DOUBLE_TEMPLATE(void SpecialTypeConverter::convertGeneric,
                      (sd::Pointer*, void*, sd::LongType, void*),
                      SD_LONG_TYPES, SD_COMMON_TYPES);

}  // namespace sd
