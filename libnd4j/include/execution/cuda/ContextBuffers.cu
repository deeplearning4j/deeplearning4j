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
// @author raver119@gmail.com
//
#include <cuda.h>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <execution/ContextBuffers.h>
#include <string>
#include <helpers/logger.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <helpers/cuda/ThreadCudaHandleRetirement.h>

namespace sd {

// Helper: get the current CUDA device from the runtime (not thread affinity).
// This respects whatever device DeviceMemoryManager.switchDevice() set.
static int currentCudaDevice() {
  int dev = 0;
  cudaGetDevice(&dev);
  return dev;
}

ContextBuffers::ContextBuffers() {
  _deviceId = currentCudaDevice();
}

ContextBuffers::ContextBuffers(const ContextBuffers& other) {
  release();

  this->_initialized = other._initialized;
  // Do NOT copy _allocated - only one object should own the resources.
  // The original object keeps ownership, this copy is just a view.
  this->_allocated = false;
  this->_deviceId = other._deviceId;

  this->_specialStream = other._specialStream;
  this->_execStream = other._execStream;
  this->_allocationPointer = other._allocationPointer;
  this->_reductionPointer = other._reductionPointer;
  this->_scalarPointer = other._scalarPointer;
}

ContextBuffers& ContextBuffers::operator=(const ContextBuffers& other) {
  release();

  this->_initialized = other._initialized;
  // Do NOT copy _allocated - only one object should own the resources.
  // The original object keeps ownership, this copy is just a view.
  this->_allocated = false;
  this->_deviceId = other._deviceId;

  this->_specialStream = other._specialStream;
  this->_execStream = other._execStream;
  this->_allocationPointer = other._allocationPointer;
  this->_reductionPointer = other._reductionPointer;
  this->_scalarPointer = other._scalarPointer;

  return *this;
}

ContextBuffers& ContextBuffers::operator=(ContextBuffers&& other) {
  release();

  this->_initialized = other._initialized;
  this->_allocated = other._allocated;
  this->_deviceId = other._deviceId;

  this->_specialStream = other._specialStream;
  this->_execStream = other._execStream;
  this->_allocationPointer = other._allocationPointer;
  this->_reductionPointer = other._reductionPointer;
  this->_scalarPointer = other._scalarPointer;

  // Transfer ownership - the moved-from object no longer owns resources
  other._allocated = false;
  other._initialized = false;
  other._specialStream = nullptr;
  other._execStream = nullptr;
  other._allocationPointer = nullptr;
  other._reductionPointer = nullptr;
  other._scalarPointer = nullptr;

  return *this;
}

void ContextBuffers::release() {
  if (_allocated) {
    // THREAD-EXIT SAFETY — read helpers/cuda/ThreadCudaHandleRetirement.h before touching this.
    //
    // This destructor can run during the exiting thread's own TLS teardown (glibc's
    // __call_tls_dtors), which completes BEFORE glibc invokes libcuda's own, separately
    // registered pthread-key destructor (__nptl_deallocate_tsd). A thread_local destructor that
    // calls back into the CUDA driver here (cudaGetDevice/cudaSetDevice/cudaFreeHost/pool free)
    // can return successfully itself while leaving libcuda's per-thread state in a condition that
    // causes libcuda's OWN later-run destructor to deadlock (sem_wait on a second libcuda worker
    // thread stuck spinning in sched_yield, wedging a process-wide libcuda lock every other
    // CUDA-touching thread then piles up behind — a host-side driver deadlock, not a stuck
    // kernel). This is not hypothetical: it is the exact, gdb-confirmed failure this file's own
    // historical comment used to warn about, and it reproduced again live via
    // CudaDataBufferCopyTest#asyncCopyFromViewSurvivesSourceOwnerClose's short-lived
    // "cuda-copy-source-owner-close" closer thread (closer thread calls setDevice(1) +
    // deleteDataBuffer, which lazily initializes this slot's ContextBuffers for device 1 via
    // execStream()/reductionBuffer()/etc., so _allocated is true here on that thread's exit).
    //
    // So: this function must never itself call a CUDA API. It only retires handles — a plain
    // mutex + vector push, zero CUDA calls, safe during TLS teardown — via
    // sd::memory::retireDevicePoolPointer/retireRawPinnedHostPointer. A later, always-live thread
    // performs the actual CudaMemoryPool::free()/cudaFreeHost() via drainRetiredThreadCudaHandles()
    // (called from DataBuffer's tryOrderOn, NativeDynamicShapePlan's cross-device order/relay
    // acquisition, PointersManager's PinnedUploadRing::stage — never from here).
    cudaStream_t releaseStream = nullptr;
    if (_execStream != nullptr) {
      releaseStream = *reinterpret_cast<cudaStream_t*>(_execStream);
    }
    if (_allocationPointer != nullptr) {
      memory::retireDevicePoolPointer(_allocationPointer, _deviceId, releaseStream);
    }
    if (_scalarPointer != nullptr) {
      // _scalarPointer is raw cudaHostAlloc'd (see initialize()), NOT pool-tracked via
      // CudaMemoryPool::allocatePinnedHost — must go through retireRawPinnedHostPointer (raw
      // cudaFreeHost on drain), never retirePinnedHostPointer (which routes through
      // CudaMemoryPool::free() and only recognizes pointers in the pool's own hostAllocations_).
      memory::retireRawPinnedHostPointer(_scalarPointer, _deviceId);
    }
    if (_reductionPointer != nullptr) {
      memory::retireDevicePoolPointer(_reductionPointer, _deviceId, releaseStream);
    }

    if (_execStream != nullptr) {
      auto _cudaStream = reinterpret_cast<cudaStream_t*>(_execStream);
      if (*_cudaStream != nullptr) {
        // removeDirtyStream() is a plain mutex-guarded set erase -- zero CUDA calls -- so it is
        // safe to call directly even during TLS teardown.
        memory::CudaMemoryPool::getInstance().removeDirtyStream(_deviceId, *_cudaStream);
        // Do NOT sync, destroy, or retire-for-destroy the stream here. Pending async operations
        // on these streams may reference memory that is about to be freed or has already been
        // freed (e.g., DSP graph replay, cudaFreeAsync). Synchronizing would execute those
        // operations and trigger illegal memory access (error 700). Destroying corrupts CUDA
        // context causing "invalid resource handle" (error 900) on subsequent operations.
        // Stream handles are deliberately leaked; resources reclaimed at process exit.
      }
      delete _cudaStream;
    }

    if (_specialStream != nullptr) {
      auto _cudaSpecialStream = reinterpret_cast<cudaStream_t*>(_specialStream);
      if (*_cudaSpecialStream != nullptr) {
        memory::CudaMemoryPool::getInstance().removeDirtyStream(_deviceId, *_cudaSpecialStream);
      }
      delete _cudaSpecialStream;
    }

    _allocated = false;
    _deviceId = -1;
    this->_specialStream = nullptr;
    this->_execStream = nullptr;
    this->_allocationPointer = nullptr;
    this->_reductionPointer = nullptr;
    this->_scalarPointer = nullptr;
  }

  _initialized = false;
}

ContextBuffers::~ContextBuffers() { release(); }

ContextBuffers::ContextBuffers(void* rPointer, void* sPointer, void* aPointer, bool isOwner) {
  _reductionPointer = rPointer;
  _scalarPointer = sPointer;
  _allocationPointer = aPointer;
  _allocated = isOwner;
}

void ContextBuffers::initialize() {
  // Use the current CUDA device (set by DeviceMemoryManager.switchDevice on the Java side).
  // Do NOT use AffinityManager — device selection is handled by DeviceMemoryManager.
  _deviceId = currentCudaDevice();
  cudaSetDevice(_deviceId);

  // Clear any previous CUDA errors before attempting allocations.
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "ContextBuffers::initialize: pending CUDA error at entry");

  // Trim pool to reclaim freed-but-reserved memory on this device.
  memory::CudaMemoryPool::getInstance().trimPool(_deviceId);
  // initialize() is lazily invoked from 5 ordinary (non-noexcept) accessor methods below
  // (reductionBuffer():354, scalarBuffer():362, allocationBuffer():370, execStream():388,
  // specialStream():396) on first use of this thread's ContextBuffers — NOT from the
  // thread_local object's own construction/destruction (ContextBuffers::ContextBuffers()
  // above does not call it) and not from any destructor. It is therefore safe to throw from
  // on a genuine failure (e.g. the stream-creation THROW_EXCEPTION calls further below);
  // only the OOM allocation path immediately below deliberately degrades instead of throwing,
  // because its fallback (null reduction/scalar/allocation buffers) lets ops on this device
  // fail individually with a clear null check rather than making the device permanently
  // unusable for every op that happens to be the first to touch it.
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "ContextBuffers::initialize: pending CUDA error after trimPool");

  // Context-local workspaces must remain on this device and retain stream
  // ordering. allocateLocalAsync never performs cross-device/host failover and,
  // for ZLUDA, calls hipMallocAsync directly on the underlying HIP stream.
  _reductionPointer = memory::CudaMemoryPool::getInstance().allocateLocalAsync(
      1024 * 1024 * 8, _deviceId, nullptr);
  auto res = (_reductionPointer != nullptr) ? cudaSuccess : cudaErrorMemoryAllocation;
  if (res != cudaSuccess) {
    _reductionPointer = nullptr;
    // OOM on this device — log warning but do NOT throw. initialize() itself is safe to
    // throw from (see the comment above this function's cudaGetLastError() clear after
    // trimPool: it is an ordinary lazy accessor call, not TLS init or a destructor), but a
    // single-device OOM here should degrade that one device rather than abort every op on
    // it: a thrown exception on first touch would make the device permanently unusable
    // instead of letting ops that need reduction buffers check for null and fail gracefully.
    sd_printf("WARNING: ContextBuffers: _reductionPointer allocation failed on device %d "
              "(error %d: %s). Ops requiring reduction/allocation buffers will fail on this device.\n",
              _deviceId, (int)res, cudaGetErrorString(res));
    cudaGetLastError();  // clear error
    _scalarPointer = nullptr;
    _allocationPointer = nullptr;
    // CRITICAL: always create streams even when buffer allocation fails.
    // getCudaStream() → execStream() → _execStream. If _execStream stays null here,
    // LaunchContext::getCudaStream() returns null, and DataBuffer::syncToPrimary
    // null-derefs *streamPtr → SIGSEGV si_addr=0x0.
    // Streams do NOT participate in pool memory or CUDA graph capture — cudaStreamCreate
    // is always safe regardless of pool/capture state.
    _execStream = new cudaStream_t();
    _specialStream = new cudaStream_t();
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "ContextBuffers::initialize: pending CUDA error before fallback stream creation (reductionPointer OOM)");
    cudaStreamCreate(reinterpret_cast<cudaStream_t*>(_execStream));
    cudaStreamCreate(reinterpret_cast<cudaStream_t*>(_specialStream));
    // Set _allocated=true so release()/dtor runs the stream-cleanup block and deletes
    // the cudaStream_t objects. The buffer pointers are all null so free/cudaFreeHost
    // on them are no-ops (both check != nullptr before freeing).
    _allocated = true;
    _initialized = true;
    return;
  }

  res = cudaHostAlloc(reinterpret_cast<void**>(&_scalarPointer), 16, cudaHostAllocDefault);
  if (res != cudaSuccess) {
    // Freed behind the legacy stream that allocated it: a null stream would be resolved through
    // this thread's launch context, whose buffers are the ones being initialized here.
    memory::CudaMemoryPool::getInstance().free(_reductionPointer, _deviceId, cudaStreamLegacy);
    _reductionPointer = nullptr;
    _scalarPointer = nullptr;
    _allocationPointer = nullptr;
    sd_printf("WARNING: ContextBuffers: _scalarPointer allocation failed on device %d "
              "(error %d: %s)\n", _deviceId, (int)res, cudaGetErrorString(res));
    cudaGetLastError();
    // CRITICAL: same as the _reductionPointer path above — create streams so that
    // getCudaStream() never returns null and syncToPrimary does not null-deref.
    // Set _allocated=true so release()/dtor cleans up the stream objects.
    _execStream = new cudaStream_t();
    _specialStream = new cudaStream_t();
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "ContextBuffers::initialize: pending CUDA error before fallback stream creation (scalarPointer OOM)");
    cudaStreamCreate(reinterpret_cast<cudaStream_t*>(_execStream));
    cudaStreamCreate(reinterpret_cast<cudaStream_t*>(_specialStream));
    _allocated = true;
    _initialized = true;
    return;
  }

  _allocationPointer = memory::CudaMemoryPool::getInstance().allocateLocalAsync(
      1024 * 1024 * 8, _deviceId, nullptr);
  res = (_allocationPointer != nullptr) ? cudaSuccess : cudaErrorMemoryAllocation;
  // The pool hands out memory that arrays and other threads' buffers used before. Every
  // multi-block full reduction takes its last-block ticket from tc[16384] of the reduction
  // buffer and resets it only when the reduction completes, so a stale non-zero word there
  // means no block finalizes and the result is never written. Zero both buffers on their
  // allocation stream, ahead of any kernel.
  if (res == cudaSuccess) {
    res = memory::CudaMemoryPool::memsetAsync(_reductionPointer, 0, 1024 * 1024 * 8, nullptr);
  }
  if (res == cudaSuccess) {
    res = memory::CudaMemoryPool::memsetAsync(_allocationPointer, 0, 1024 * 1024 * 8, nullptr);
  }
  if (res != cudaSuccess) {
    // Freed behind the legacy stream that allocated and zeroed them, for the same reason as above.
    memory::CudaMemoryPool::getInstance().free(_reductionPointer, _deviceId, cudaStreamLegacy);
    _reductionPointer = nullptr;
    memory::CudaMemoryPool::getInstance().free(_allocationPointer, _deviceId, cudaStreamLegacy);
    cudaFreeHost(_scalarPointer);
    _scalarPointer = nullptr;
    _allocationPointer = nullptr;
    sd_printf("WARNING: ContextBuffers: allocating or zeroing the reduction/allocation buffers failed on "
              "device %d (error %d: %s)\n", _deviceId, (int)res, cudaGetErrorString(res));
    cudaGetLastError();
    // CRITICAL: same as the other early-return paths — create streams so that
    // getCudaStream() never returns null and syncToPrimary does not null-deref.
    // Set _allocated=true so release()/dtor cleans up the stream objects.
    _execStream = new cudaStream_t();
    _specialStream = new cudaStream_t();
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "ContextBuffers::initialize: pending CUDA error before fallback stream creation (allocationPointer OOM)");
    cudaStreamCreate(reinterpret_cast<cudaStream_t*>(_execStream));
    cudaStreamCreate(reinterpret_cast<cudaStream_t*>(_specialStream));
    _allocated = true;
    _initialized = true;
    return;
  }
  // No host synchronization is required: subsequently created blocking streams observe
  // legacy-default-stream ordering of the allocations and their zero fill, and DSP
  // allocations use its exact stream.

  _execStream = new cudaStream_t();
  _specialStream = new cudaStream_t();
  if (nullptr == _execStream || nullptr == _specialStream)
    THROW_EXCEPTION("Failed to allocate memory for new CUDA stream");

  // Report (do not blindly discard) any stray pending error before stream creation: this is
  // not clearing a specific checked call's own expected error (every CUDA call above this
  // point already checked and reported its own `res`) -- it is a defensive baseline read.
  // It cannot mask a real fault: cudaStreamCreate's own return code below is checked
  // independently of the sticky last-error register. Recorded (not just sd_debug-gated)
  // so an unrelated stray fault from earlier in the thread is still visible by default.
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "ContextBuffers::initialize: pending CUDA error before stream creation");

  res = cudaStreamCreate(reinterpret_cast<cudaStream_t*>(_execStream));
  if (res != cudaSuccess) {
    std::string msg = "Failed to create default CUDA stream with launch context; Error code: [" + std::to_string(res) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  res = cudaStreamCreate(reinterpret_cast<cudaStream_t*>(_specialStream));
  if (res != cudaSuccess) {
    std::string msg = "Failed to create special CUDA stream with launch context; Error code: [" + std::to_string(res) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  _allocated = true;
  _initialized = true;
}

void* ContextBuffers::reductionBuffer() {
  // No flip-flop: ContextBuffers stays on its device. Per-device routing is
  // handled by LaunchContext's per-device ContextBuffers map.
  if (!_initialized) {
    initialize();
  }

  return _reductionPointer;
}

void* ContextBuffers::scalarBuffer() {
  if (!_initialized) {
    initialize();
  }

  return _scalarPointer;
}

void* ContextBuffers::allocationBuffer() {
  if (!_initialized) {
    initialize();
  }

  return _allocationPointer;
}

void ContextBuffers::setReductionBuffer(void* pointer) { _reductionPointer = pointer; }

void ContextBuffers::setScalarBuffer(void* pointer) { _scalarPointer = pointer; }

void ContextBuffers::setAllocationBuffer(void* pointer) { _allocationPointer = pointer; }

void ContextBuffers::triggerOwnership(bool isOwner) { _allocated = isOwner; }

int ContextBuffers::deviceId() { return _deviceId; }

void* ContextBuffers::execStream() {
  if (!_initialized) {
    initialize();
  }

  return _execStream;
}

void* ContextBuffers::specialStream() {
  if (!_initialized) {
    initialize();
  }

  return _specialStream;
}

bool ContextBuffers::isInitialized() { return _initialized; }

ErrorReference* ContextBuffers::errorReference() { return &_errorReference; }
}  // namespace sd
