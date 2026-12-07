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
// CUDA workspaces implementation
//
// @author raver119@gmail.com
//
#include <cuda.h>
#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <helpers/logger.h>
#include <string>
#include <math/templatemath.h>
#include <memory/cuda/BackingLeases.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <graph/DspDiagnostics.h>
#include <stdio.h>
#include <stdlib.h>
#include <system/op_boilerplate.h>
#include <system/Environment.h>

#include <execution/LaunchContext.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "../Workspace.h"

namespace sd {
namespace memory {

namespace {
constexpr LongType kLargeWorkspaceHostAllocationDiagThreshold = 64LL * 1024LL * 1024LL;
std::mutex largeWorkspaceHostAllocationsMutex;
std::unordered_map<void*, LongType> largeWorkspaceHostAllocations;

void trackLargeWorkspaceHostAllocation(void* workspace, void* pointer, LongType requestedBytes,
                                       LongType actualBytes, const char* kind) {
  if (!DSP_DIAG_ENABLED(MEMORY) || requestedBytes < kLargeWorkspaceHostAllocationDiagThreshold) return;
  {
    std::lock_guard<std::mutex> lock(largeWorkspaceHostAllocationsMutex);
    largeWorkspaceHostAllocations[pointer] = requestedBytes;
  }
  DSP_DIAG(MEMORY,
           "CUDA_WORKSPACE_HOST_ALLOC: workspace=%p ptr=%p requestedBytes=%lld actualBytes=%lld kind=%s",
           workspace, pointer, static_cast<long long>(requestedBytes),
           static_cast<long long>(actualBytes), kind);
}

void recordLargeWorkspaceHostFree(void* workspace, void* pointer, const char* kind, cudaError_t result) {
  if (!DSP_DIAG_ENABLED(MEMORY)) return;
  LongType requestedBytes = 0;
  {
    std::lock_guard<std::mutex> lock(largeWorkspaceHostAllocationsMutex);
    auto allocation = largeWorkspaceHostAllocations.find(pointer);
    if (allocation != largeWorkspaceHostAllocations.end()) {
      requestedBytes = allocation->second;
      largeWorkspaceHostAllocations.erase(allocation);
    }
  }
  if (requestedBytes > 0) {
    DSP_DIAG(MEMORY,
             "CUDA_WORKSPACE_HOST_FREE: workspace=%p ptr=%p requestedBytes=%lld kind=%s result=%d",
             workspace, pointer, static_cast<long long>(requestedBytes), kind,
             static_cast<int>(result));
  }
}

// Device and pinned host storage is registered with the generation ledger
// (memory/cuda/BackingLeases.h): reused bytes are handed out only after every
// access of an earlier generation is ordered on the GPU, and storage that a
// captured graph addresses is never reused. All of it is released through the
// ledger, never freed directly.

void throwCudaFailure(const char* what, cudaError_t status) {
  sd::DebugHelper::clearExpectedCudaError(status, what);
  std::string msg = std::string(what) + ": " + cudaGetErrorString(status);
  THROW_EXCEPTION(msg.c_str());
}

// Fresh device storage is zero-filled on `stream`. The fill ends generation 0,
// so a stream that first touches the storage through a bump allocation or a
// pool copy waits for it on the GPU; no host barrier is needed.
char* allocateDeviceBacking(LongType bytes, int deviceId, cudaStream_t stream) {
  auto* ptr = reinterpret_cast<char*>(CudaMemoryPool::getInstance().allocate(bytes, deviceId, stream));
  if (ptr == nullptr) {
    std::string msg = "Can't allocate [DEVICE] memory; Error code: [" + std::to_string((int)cudaErrorMemoryAllocation) + "]";
    THROW_EXCEPTION(msg.c_str());
  }
  leases::registerBacking(ptr, static_cast<size_t>(bytes), deviceId, leases::BackingKind::DEVICE);
  auto status = CudaMemoryPool::memsetAsync(ptr, 0, static_cast<size_t>(bytes), stream);
  if (status != cudaSuccess) {
    // Clear before releaseBacking() so its own CUDA calls aren't misattributed to this failure.
    sd::DebugHelper::clearExpectedCudaError(status, "Can't zero-fill [DEVICE] workspace memory");
    leases::releaseBacking(ptr, stream);
    throwCudaFailure("Can't zero-fill [DEVICE] workspace memory", status);
  }
  leases::endGeneration(ptr, stream);
  return ptr;
}

char* allocatePinnedBacking(void* owner, LongType usableBytes, LongType paddingBytes, const char* kind) {
  char* ptr = nullptr;
  auto res = cudaHostAlloc(reinterpret_cast<void **>(&ptr), usableBytes + paddingBytes, cudaHostAllocDefault);
  if (res != 0) {
    std::string msg = "Can't allocate [HOST] memory; Error code: [" + std::to_string(res) + "]";
    THROW_EXCEPTION(msg.c_str());
  }
  trackLargeWorkspaceHostAllocation(owner, ptr, usableBytes, usableBytes + paddingBytes, kind);
  int device = -1;
  cudaGetDevice(&device);
  leases::registerBacking(ptr, static_cast<size_t>(usableBytes + paddingBytes), device,
                          leases::BackingKind::PINNED_HOST);
  return ptr;
}

void releaseHostStorage(void* owner, void* ptr, bool plainMalloc, const char* kind) {
  if (plainMalloc) {
    free(ptr);
    return;
  }
  // Freed once every GPU access recorded against it has completed.
  leases::releaseBacking(ptr, nullptr);
  recordLargeWorkspaceHostFree(owner, ptr, kind, cudaSuccess);
}
}  // namespace

// Helper: get the current CUDA compute stream (never nullptr unless no context).
static cudaStream_t currentStream() {
  auto ctx = LaunchContext::defaultContext();
  if (ctx != nullptr && ctx->getCudaStream() != nullptr)
    return *ctx->getCudaStream();
  return nullptr;
}
Workspace::Workspace(ExternalWorkspace *external) {
  if (external->sizeHost() > 0) {
    _ptrHost = (char *)external->pointerHost();
    _ptrDevice = (char *)external->pointerDevice();

    _initialSize = external->sizeDevice();
    _currentSize = external->sizeDevice();
    _initialSizeSecondary = external->sizeHost();
    _currentSizeSecondary = external->sizeHost();
    _offset = 0L;
    _offsetSecondary = 0L;
    this->_cycleAllocations = 0;
    this->_cycleAllocationsSecondary = 0;
    this->_spillsSize = 0;
    this->_spillsSizeSecondary = 0;

    // External storage is never registered or released here: _allocatedHost and
    // _allocatedDevice stay false until init() replaces it with owned storage.
    _externalized = true;
  }
}

Workspace::Workspace(LongType primarySize, LongType secondarySize, bool secondaryUsePlainMalloc) {
  _secondaryUsePlainMalloc = secondaryUsePlainMalloc;
  if (secondarySize > 0) {
    // Over-allocate by CANARY_SIZE so enableCanary() can write a sentinel region
    // after the usable host buffer.  The canary is only checked in debug mode.
    if (_secondaryUsePlainMalloc) {
      // CPU-device workspace: use plain malloc, no CUDA context required.
      _ptrHost = reinterpret_cast<char*>(malloc(secondarySize + CANARY_SIZE));
      if (_ptrHost == nullptr) {
        std::string msg = "Can't allocate [HOST] memory via malloc; size: [" + std::to_string(secondarySize) + "]";
        THROW_EXCEPTION(msg.c_str());
      }
    } else {
      _ptrHost = allocatePinnedBacking(this, secondarySize, CANARY_SIZE, "base-constructor");
    }

    // Host memory is CPU-accessible, use memset directly
    std::memset(this->_ptrHost, 0, secondarySize);
    // Pre-fill canary region and enable by default (only checked in debug+verbose)
    std::memset(this->_ptrHost + secondarySize, CANARY_BYTE, CANARY_SIZE);
    _canaryEnabled = true;
    this->_allocatedHost = true;
  } else
    this->_allocatedHost = false;

  if (primarySize > 0) {
    int deviceId = 0;
    cudaGetDevice(&deviceId);
    this->_deviceId = deviceId;  // Store device ID for proper deallocation
    try {
      _ptrDevice = allocateDeviceBacking(primarySize, deviceId, currentStream());
    } catch (...) {
      // The destructor does not run for a throwing constructor.
      if (this->_allocatedHost)
        releaseHostStorage(this, this->_ptrHost, _secondaryUsePlainMalloc, "base-constructor");
      throw;
    }
    this->_allocatedDevice = true;
  } else {
    this->_allocatedDevice = false;
    this->_deviceId = -1;
  }

  this->_initialSize = primarySize;
  this->_initialSizeSecondary = secondarySize;
  this->_currentSize = primarySize;
  this->_currentSizeSecondary = secondarySize;
  this->_offset = 0;
  this->_offsetSecondary = 0;
  this->_cycleAllocations = 0;
  this->_cycleAllocationsSecondary = 0;
  this->_spillsSize = 0;
  this->_spillsSizeSecondary = 0;
}

void Workspace::init(LongType primaryBytes, LongType secondaryBytes) {
  // Reallocation does not copy: a region that holds allocations keeps its
  // storage. Later allocations spill and the next outermost scopeIn sizes it.
  if (this->_currentSize < primaryBytes && _offset.load() == 0) {
    int deviceId = 0;
    cudaGetDevice(&deviceId);
    cudaStream_t stream = currentStream();
    if (this->_allocatedDevice) {
      // Returned to the pool once every access of its generations is ordered.
      leases::releaseBacking(this->_ptrDevice, stream);
      this->_ptrDevice = nullptr;
      this->_allocatedDevice = false;
      this->_currentSize = 0;
    }

    _ptrDevice = allocateDeviceBacking(primaryBytes, deviceId, stream);

    // Store device ID for proper deallocation later
    this->_deviceId = deviceId;
    this->_currentSize = primaryBytes;
    this->_allocatedDevice = true;
  }

  if (this->_currentSizeSecondary < secondaryBytes && _offsetSecondary.load() == 0) {
    if (this->_allocatedHost) {
      releaseHostStorage(this, this->_ptrHost, _secondaryUsePlainMalloc, "base-resize");
      this->_ptrHost = nullptr;
      this->_allocatedHost = false;
      this->_currentSizeSecondary = 0;
      _canaryEnabled = false;
    }

    if (_secondaryUsePlainMalloc) {
      _ptrHost = reinterpret_cast<char*>(malloc(secondaryBytes + CANARY_SIZE));
      if (_ptrHost == nullptr) {
        std::string msg = "Can't allocate [HOST] memory via malloc; size: [" + std::to_string(secondaryBytes) + "]";
        THROW_EXCEPTION(msg.c_str());
      }
    } else {
      _ptrHost = allocatePinnedBacking(this, secondaryBytes, CANARY_SIZE, "base-resize");
    }

    // Host memory is CPU-accessible, use memset directly
    std::memset(this->_ptrHost, 0, secondaryBytes);
    // Re-fill canary after the new buffer
    std::memset(this->_ptrHost + secondaryBytes, CANARY_BYTE, CANARY_SIZE);
    this->_currentSizeSecondary = secondaryBytes;
    this->_allocatedHost = true;
    _canaryEnabled = true;
  }
}

void Workspace::expandBy(LongType numBytes, LongType secondaryBytes) {
  this->init(_currentSize + numBytes, _currentSizeSecondary + secondaryBytes);
}

void Workspace::expandTo(LongType numBytes, LongType secondaryBytes) { this->init(numBytes, secondaryBytes); }

void Workspace::freeSpills() {
  std::vector<void*> deviceSpills;
  std::vector<void*> hostSpills;
  {
    std::lock_guard<std::mutex> spillsLock(_mutexSpills);
    deviceSpills.swap(_spills);
    hostSpills.swap(_spillsSecondary);
  }
  _spillsSize = 0;
  _spillsSizeSecondary = 0;

  // Only fetch the stream if there are actual spills to free.
  // currentStream() triggers ContextBuffers::initialize() which creates CUDA streams.
  // When called from scopeIn() on a fresh workspace (no spills), this unnecessary
  // initialization can fail with cudaErrorMemoryAllocation if GPU memory is tight
  // (e.g., after a large DSP execution that hasn't fully released pool memory).
  if (!deviceSpills.empty()) {
    int savedDevice = -1;
    bool switchedDevice = false;
    if (this->_deviceId >= 0 && cudaGetDevice(&savedDevice) == cudaSuccess && savedDevice != this->_deviceId) {
      if (cudaSetDevice(this->_deviceId) == cudaSuccess) {
        switchedDevice = true;
      }
    }
    cudaStream_t stream = currentStream();
    for (auto v : deviceSpills) {
      // A spill can outlive its scope in a borrowed buffer that another stream still reads:
      // it returns to the pool on a stream ordered after every recorded access.
      leases::releaseBacking(v, stream);
    }
    if (switchedDevice && savedDevice >= 0) {
      cudaSetDevice(savedDevice);
    }
  }

  if (!hostSpills.empty()) {
    for (auto v : hostSpills) releaseHostStorage(this, v, _secondaryUsePlainMalloc, "spill");
  }
}

Workspace::~Workspace() {
  // Only owned storage is released: _allocatedHost/_allocatedDevice are false for the
  // storage of an external workspace and true for storage init() allocated to replace it.
  if (this->_allocatedHost) releaseHostStorage(this, this->_ptrHost, _secondaryUsePlainMalloc, "base-destructor");

  if (this->_allocatedDevice) {
    int savedDevice = -1;
    bool switchedDevice = false;
    if (this->_deviceId >= 0 && cudaGetDevice(&savedDevice) == cudaSuccess && savedDevice != this->_deviceId) {
      if (cudaSetDevice(this->_deviceId) == cudaSuccess) {
        switchedDevice = true;
      }
    }
    leases::releaseBacking(this->_ptrDevice, currentStream());
    if (switchedDevice && savedDevice >= 0) {
      cudaSetDevice(savedDevice);
    }
  }

  freeSpills();
}

LongType Workspace::getUsedSize() { return getCurrentOffset(); }

LongType Workspace::getCurrentSize() { return _currentSize; }

LongType Workspace::getCurrentOffset() { return _offset.load(); }

void *Workspace::allocateBytes(LongType numBytes) { return allocateBytes(HOST, numBytes); }

LongType Workspace::getAllocatedSize() { return getCurrentSize() + getSpilledSize(); }

void Workspace::scopeIn() {
  freeSpills();
  init(_cycleAllocations.load(), _cycleAllocationsSecondary.load());
  _cycleAllocations = 0;
  _cycleAllocationsSecondary = 0;
}

void Workspace::scopeOut() {
  // In debug mode, check canary before resetting offsets.
  // If canary is corrupted, the last op wrote past the workspace boundary.
  if (_canaryEnabled && sd::Environment::getInstance().isDebugAndVerbose()) {
    LongType corruptedAt = checkCanary();
    if (corruptedAt >= 0) {
      sd_printf("WORKSPACE CANARY CORRUPTED at offset %lld (workspace size %lld, host ptr %p). "
                "Last op wrote past workspace boundary!\n",
                corruptedAt, _currentSizeSecondary, _ptrHost);
      // Re-fill canary so we can detect the NEXT corruption too
      std::memset(_ptrHost + _currentSizeSecondary, CANARY_BYTE, CANARY_SIZE);
    }
  }

  // The next scope reuses these bytes. Ending the generation turns this scope's accesses
  // into fences that later users wait for on the GPU. Storage that a captured graph still
  // addresses keeps its contents for the graph's replays: the leases take it over and the
  // workspace continues on fresh storage.
  if (this->_allocatedDevice && this->_ptrDevice != nullptr) {
    cudaStream_t stream = currentStream();
    if (leases::endGeneration(this->_ptrDevice, stream)) {
      if (DebugHelper::streamIsBeingCaptured(&stream))
        THROW_EXCEPTION("Workspace::scopeOut: DEVICE storage addressed by a captured graph cannot be replaced "
                        "while this thread is capturing");
      int deviceId = this->_deviceId;
      if (deviceId < 0) cudaGetDevice(&deviceId);
      char* replacement = allocateDeviceBacking(_currentSize, deviceId, stream);
      DSP_DIAG(MEMORY, "WORKSPACE_STORAGE_SWAP: workspace=%p kind=device old=%p new=%p bytes=%lld",
               (void*)this, (void*)this->_ptrDevice, (void*)replacement, static_cast<long long>(_currentSize));
      leases::releaseBacking(this->_ptrDevice, stream);
      this->_ptrDevice = replacement;
      this->_deviceId = deviceId;
    }
  }

  // The host writes reused pinned bytes directly, so they are reused only once every GPU
  // access has completed; otherwise the workspace continues on fresh pinned storage and
  // the old storage is freed when its accesses complete. No host wait.
  if (this->_allocatedHost && !_secondaryUsePlainMalloc && this->_ptrHost != nullptr) {
    const bool leased = leases::endGeneration(this->_ptrHost, nullptr);
    if (leased || !leases::hostReusable(this->_ptrHost)) {
      char* replacement = allocatePinnedBacking(this, _currentSizeSecondary, CANARY_SIZE, "base-swap");
      std::memset(replacement + _currentSizeSecondary, CANARY_BYTE, CANARY_SIZE);
      DSP_DIAG(MEMORY, "WORKSPACE_STORAGE_SWAP: workspace=%p kind=pinned-host old=%p new=%p bytes=%lld leased=%d",
               (void*)this, (void*)this->_ptrHost, (void*)replacement,
               static_cast<long long>(_currentSizeSecondary), leased ? 1 : 0);
      releaseHostStorage(this, this->_ptrHost, false, "base-swap");
      this->_ptrHost = replacement;
      _canaryEnabled = true;
    }
  }

  _offset = 0;
  _offsetSecondary = 0;
}

void Workspace::enableCanary() {
  if (_allocatedHost && _ptrHost != nullptr) {
    std::memset(_ptrHost + _currentSizeSecondary, CANARY_BYTE, CANARY_SIZE);
    _canaryEnabled = true;
  }
}

LongType Workspace::checkCanary() const {
  if (!_canaryEnabled || !_allocatedHost || _ptrHost == nullptr) return -1;
  const unsigned char* canary = reinterpret_cast<const unsigned char*>(
      _ptrHost + _currentSizeSecondary);
  for (LongType i = 0; i < CANARY_SIZE; i++) {
    if (canary[i] != CANARY_BYTE) return i;
  }
  return -1;
}

LongType Workspace::getSpilledSize() { return _spillsSize.load(); }

void *Workspace::allocateBytes(MemoryType type, LongType numBytes) {
  switch (type) {
    case HOST: {
      if (numBytes < 1) {
        std::string alloc_msg = "Number of [HOST] bytes for allocation should be positive; Requested bytes: [" + std::to_string(numBytes) + "]";
        THROW_EXCEPTION(alloc_msg.c_str());
      }

      // numBytes += 32;
      void *result = nullptr;
      this->_cycleAllocationsSecondary += numBytes;
      this->_mutexAllocation.lock();

      if (_offsetSecondary.load() + numBytes > _currentSizeSecondary) {
        sd_debug("Allocating %lld [HOST] bytes in spills\n", numBytes);
        this->_mutexAllocation.unlock();

        // Add padding to spill allocations — C++ ops can overrun temporary buffers
        // by a few bytes, corrupting adjacent heap metadata → SIGABRT on free().
        // Within the workspace buffer, overruns are harmless (bump allocator).
        // Spills go to separate allocations; use plain malloc for CPU-only workspaces
        // (no CUDA context needed) or cudaHostAlloc for pinned GPU-accessible spills.
        void* p;
        if (_secondaryUsePlainMalloc) {
          p = malloc(numBytes + SD_ALLOC_PADDING);
          if (p == nullptr) {
            std::string msg = "Can't allocate [HOST] memory via malloc; size: [" + std::to_string(numBytes) + "]";
            THROW_EXCEPTION(msg.c_str());
          }
        } else {
          p = allocatePinnedBacking(this, numBytes, SD_ALLOC_PADDING, "spill");
        }

        _mutexSpills.lock();
        _spillsSecondary.push_back(p);
        _mutexSpills.unlock();

        _spillsSizeSecondary += numBytes;

        return p;
      }

      result = (void *)(_ptrHost + _offsetSecondary.load());
      _offsetSecondary += numBytes;
      // memset(result, 0, (int) numBytes);

      sd_debug("Allocating %lld bytes from [HOST] workspace; Current PTR: %p; Current offset: %lld\n", numBytes, result,
               _offset.load());

      this->_mutexAllocation.unlock();

      return result;
    } break;
    case DEVICE: {
      if (numBytes < 1) {
        std::string alloc_msg = "Number of [DEVICE] bytes for allocation should be positive; Requested bytes: [" + std::to_string(numBytes) + "]";
        THROW_EXCEPTION(alloc_msg.c_str());
      }

      // numBytes += 32;
      void *result = nullptr;
      this->_cycleAllocations += numBytes;
      this->_mutexAllocation.lock();

      if (_offset.load() + numBytes > _currentSize) {
        sd_debug("Allocating %lld [DEVICE] bytes in spills\n", numBytes);
        this->_mutexAllocation.unlock();

        int deviceId = 0;
        cudaGetDevice(&deviceId);
        Pointer p = CudaMemoryPool::getInstance().allocate(numBytes, deviceId, currentStream());
        if (p == nullptr) {
          // GPU OOM: fall back to pinned host memory (accessible from GPU via unified addressing)
          sd_debug("DEVICE OOM - falling back to pinned host workspace for %lld bytes\n", numBytes);
          // Re-route to HOST allocation path to keep accounting consistent
          return allocateBytes(HOST, numBytes);
        }
        leases::registerBacking(p, static_cast<size_t>(numBytes), deviceId, leases::BackingKind::DEVICE);

        _mutexSpills.lock();
        _spills.push_back(p);
        _mutexSpills.unlock();

        _spillsSize += numBytes;

        return p;
      }

      result = (void *)(_ptrDevice + _offset.load());
      _offset += numBytes;
      // memset(result, 0, (int) numBytes);

      sd_debug("Allocating %lld bytes from [DEVICE] workspace; Current PTR: %p; Current offset: %lld\n", numBytes,
               result, _offset.load());

      this->_mutexAllocation.unlock();

      // Reused bytes may still be read or written by an earlier generation's work on another
      // stream: the allocating stream waits for it on the GPU.
      auto status = leases::orderBeforeAccess(result, static_cast<size_t>(numBytes), currentStream());
      if (status != cudaSuccess) throwCudaFailure("Can't order reuse of [DEVICE] workspace memory", status);

      return result;
    } break;
    default:
      THROW_EXCEPTION("Unknown MemoryType was passed in");
  }
}

Workspace *Workspace::clone() {
  // for clone we take whatever is higher: current allocated size, or allocated size of current loop
  return new Workspace(sd::math::sd_max<LongType>(this->getCurrentSize(), this->_cycleAllocations.load()));
}

LongType Workspace::getAllocatedSecondarySize() { return getCurrentSecondarySize() + getSpilledSecondarySize(); }

LongType Workspace::getCurrentSecondarySize() { return _currentSizeSecondary; }

LongType Workspace::getCurrentSecondaryOffset() { return _offsetSecondary.load(); }

LongType Workspace::getSpilledSecondarySize() { return _spillsSizeSecondary; }

LongType Workspace::getUsedSecondarySize() { return getCurrentSecondaryOffset(); }

}  // namespace memory
}  // namespace sd
