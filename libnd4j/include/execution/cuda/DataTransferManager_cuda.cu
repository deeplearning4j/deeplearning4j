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
// @author Adam Gibson
//

#ifdef SD_CUDA

#include <array/DataBuffer.h>
#include <execution/AffinityManager.h>
#include <execution/DataTransferManager.h>
#include <execution/DeviceManager.h>
#include <execution/LaunchContext.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaCopyRoute.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/common.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace sd {
namespace modelparallel {

namespace {

std::string cudaErrorText(cudaError_t status) {
    return std::string(cudaGetErrorString(status)) + " (" + std::to_string(static_cast<int>(status)) + ")";
}

std::string cudaFailure(const std::string& what, cudaError_t status) {
    return what + " failed: " + cudaErrorText(status);
}

// The streams this thread issues work on for the current device: its launch and copy streams, once
// its launch context is set up on this device, and its per-thread default stream. A null handle is
// the legacy stream, which would also wait for other threads' streams, so it is never listed.
std::vector<cudaStream_t> threadStreams() {
    std::vector<cudaStream_t> streams;
    if (LaunchContext::isInitialized()) {
        auto* context = LaunchContext::defaultContext();
        for (cudaStream_t* stream : {context->getCudaStream(), context->getCudaSpecialStream()}) {
            if (stream != nullptr && *stream != nullptr &&
                std::find(streams.begin(), streams.end(), *stream) == streams.end()) {
                streams.push_back(*stream);
            }
        }
    }
    streams.push_back(cudaStreamPerThread);
    return streams;
}

// Waits for every stream threadStreams() lists. A device-wide synchronization is never used: it is
// illegal while any stream on the device is capturing, so it would break another thread's capture.
void syncThreadStreams() {
    for (cudaStream_t stream : threadStreams()) {
        if (DebugHelper::streamIsBeingCaptured(&stream)) {
            throw std::runtime_error("a stream of this thread is capturing a CUDA graph");
        }
        const cudaError_t status = cudaStreamSynchronize(stream);
        if (status != cudaSuccess) {
            DebugHelper::clearExpectedCudaError(status, "syncThreadStreams: cudaStreamSynchronize failed");
            throw std::runtime_error(cudaFailure("synchronizing the thread's streams", status));
        }
    }
}

// Marks the work this thread has issued so far on its streams (threadStreams()), on any number of
// devices, so a copy stream can be ordered after it ON THE GPU instead of the host draining those
// streams first. An event may be waited on from a stream of another device. Destroying an event
// whose wait is already enqueued is legal: CUDA releases it once the event has completed.
class ThreadStreamMarks {
public:
    ThreadStreamMarks() = default;
    ThreadStreamMarks(const ThreadStreamMarks&) = delete;
    ThreadStreamMarks& operator=(const ThreadStreamMarks&) = delete;
    ~ThreadStreamMarks() {
        for (cudaEvent_t event : _events) {
            cudaError_t destroyErr = cudaEventDestroy(event);
            if (destroyErr != cudaSuccess) {
                DebugHelper::clearExpectedCudaErrorNoexcept(destroyErr, "ThreadStreamMarks::~ThreadStreamMarks: cudaEventDestroy failed");
            }
        }
    }

    // Records a mark on each of this thread's streams of the current device.
    void record() {
        for (cudaStream_t stream : threadStreams()) {
            if (DebugHelper::streamIsBeingCaptured(&stream)) {
                throw std::runtime_error("a stream of this thread is capturing a CUDA graph");
            }
            cudaEvent_t event = nullptr;
            cudaError_t status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
            if (status == cudaSuccess) {
                _events.push_back(event);
                status = cudaEventRecord(event, stream);
            }
            if (status != cudaSuccess) {
                DebugHelper::clearExpectedCudaError(status, "ThreadStreamMarks::mark: failed");
                throw std::runtime_error(cudaFailure("marking the thread's streams", status));
            }
        }
    }

    // Makes `stream` (a stream of the current device) wait on the GPU for every recorded mark.
    void orderBefore(cudaStream_t stream) const {
        for (cudaEvent_t event : _events) {
            const cudaError_t status = cudaStreamWaitEvent(stream, event, 0);
            if (status != cudaSuccess) {
                DebugHelper::clearExpectedCudaError(status, "ThreadStreamMarks::orderBefore: cudaStreamWaitEvent failed");
                throw std::runtime_error(cudaFailure("ordering the copy after the thread's streams", status));
            }
        }
    }

private:
    std::vector<cudaEvent_t> _events;
};

// Whether eager copies are illegal on this thread right now: inside a CUDA graph capture, where a
// copy would be recorded into the graph or invalidate it, or a DSP replay, where it would race the
// replay. The launch stream is queried only when it exists; creating it here would set up a launch
// context as a side effect.
bool copyingRefused() {
    if (tl_dspReplayActive) return true;
    cudaStream_t perThread = cudaStreamPerThread;
    // R || G: the thread is inside the DSP capture region (inCaptureRegion), or the per-thread stream is itself
    // being captured. This is the prior inGraphCapture union minus its composite-routing term. Fail-closed: the
    // region flag also spans setup spans (warmup, the window before beginCapture) where no stream is capturing yet,
    // and an eager copy is refused there too (INC-30effbd0a500).
    if (DebugHelper::inCaptureRegion() || DebugHelper::streamIsBeingCaptured(&perThread)) return true;
    return LaunchContext::isInitialized() &&
           DebugHelper::streamIsBeingCaptured(LaunchContext::defaultContext()->getCudaStream());
}

cudaPointerAttributes pointerAttributes(const void* ptr, const char* side) {
    cudaPointerAttributes attrs{};
    const cudaError_t status = cudaPointerGetAttributes(&attrs, ptr);
    if (status != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(status, "pointerAttributes: cudaPointerGetAttributes failed");
        throw std::runtime_error(cudaFailure(std::string("querying the ") + side + " pointer", status));
    }
    return attrs;
}

// Device and managed memory may be in use by device work; pinned and plain host memory are copied
// on the host.
bool onDevice(const cudaPointerAttributes& attrs) {
    return attrs.type == cudaMemoryTypeDevice || attrs.type == cudaMemoryTypeManaged;
}

// The device whose streams may still be using this memory; -1 for plain host memory.
int involvedDevice(const cudaPointerAttributes& attrs) {
    return attrs.type == cudaMemoryTypeUnregistered ? -1 : attrs.device;
}

std::string describe(const cudaPointerAttributes& attrs) {
    switch (attrs.type) {
        case cudaMemoryTypeDevice:
            return "device " + std::to_string(attrs.device) + " memory";
        case cudaMemoryTypeManaged:
            return "managed memory of device " + std::to_string(attrs.device);
        case cudaMemoryTypeHost:
            return "pinned host memory";
        default:
            return "host memory";
    }
}

}  // namespace

RingBuffer::~RingBuffer() {
    // A destructor must not throw: free each buffer on its device, then restore the caller's device
    // and clear any error so it does not surface in an unrelated later call.
    int previous = -1;
    const bool havePrevious = cudaGetDevice(&previous) == cudaSuccess;
    for (int i = 0; i < _numParticipants; ++i) {
        if (_buffers[i] == nullptr) continue;
        if (_deviceIds[i] >= 0) {
            // Device memory of this subsystem comes from CudaMemoryPool (allocateDeviceMemory); its
            // free is stream-ordered, where a raw cudaFree would wait for the whole device.
            if (cudaSetDevice(_deviceIds[i]) == cudaSuccess) {
                try {
                    memory::CudaMemoryPool::getInstance().free(_buffers[i], _deviceIds[i]);
                } catch (...) {
                }
            }
        } else {
            free(_buffers[i]);
        }
        _buffers[i] = nullptr;
    }
    if (havePrevious) cudaSetDevice(previous);
    // Hygiene sweep ("a destructor must not throw", see comment above): clear any benign
    // residual so it does not surface in an unrelated later call. Destructor-reachable -> noexcept.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "RingBuffer::~RingBuffer: exit hygiene clear");
}

void RingBuffer::synchronize() {
    DataTransferManager::getInstance().barrier(_deviceIds);
}

bool DataTransferManager::initialize(const ModelParallelConfig& config) {
    std::lock_guard<std::mutex> lock(_queueMutex);

    if (_initialized.load()) {
        return true;
    }

    _config = config;
    _shutdownRequested.store(false);

    // Initialize P2P connections if enabled
    if (config.enableP2P) {
        initializeP2PConnections();
    }

    // Pre-allocate pinned staging buffers. If pinned memory runs out there are fewer of them, and
    // getStagingBuffer allocates on demand.
    {
        std::lock_guard<std::mutex> stagingLock(_stagingMutex);
        for (int i = 0; i < _maxConcurrentTransfers; ++i) {
            void* buffer = nullptr;
            cudaError_t allocErr = cudaMallocHost(&buffer, _stagingBufferSize);
            if (allocErr != cudaSuccess || buffer == nullptr) {
                // If pinned memory runs out there are fewer staging buffers, and getStagingBuffer
                // allocates on demand -- stopping the preallocation loop here is the handling.
                DebugHelper::clearExpectedCudaError(allocErr, "DataTransferManager::initialize: cudaMallocHost staging failed");
                break;
            }
            _stagingBuffers.push_back({buffer, _stagingBufferSize});
            _stagingInUse.push_back(false);
        }
    }

    _initialized.store(true);
    return true;
}

void DataTransferManager::shutdown() {
    _shutdownRequested.store(true);

    // Nothing to wait for: every transfer has finished when its call returns, and pending async
    // NDArray copies belong to the threads that issued them (waitAll).
    {
        std::lock_guard<std::mutex> lock(_stagingMutex);
        for (auto& [buffer, size] : _stagingBuffers) {
            if (buffer != nullptr) {
                cudaError_t freeErr = cudaFreeHost(buffer);
                if (freeErr != cudaSuccess) {
                    // shutdown() is called unprotected from ~DataTransferManager() -> noexcept.
                    DebugHelper::clearExpectedCudaErrorNoexcept(freeErr, "DataTransferManager::shutdown: cudaFreeHost failed");
                }
            }
        }
        _stagingBuffers.clear();
        _stagingInUse.clear();
    }

    std::lock_guard<std::mutex> lock(_queueMutex);
    _activeTransfers.clear();
    _initialized.store(false);
}

void DataTransferManager::initializeP2PConnections() {
    auto& dm = DeviceManager::getInstance();
    if (!dm.isInitialized()) {
        dm.initialize();
    }
    int gpuCount = dm.getCudaGpuCount();

    for (int i = 0; i < gpuCount; ++i) {
        for (int j = i + 1; j < gpuCount; ++j) {
            if (dm.supportsP2P(i, j)) {
                if (dm.enableP2P(i, j)) {
                    std::lock_guard<std::mutex> lock(_p2pMutex);
                    _p2pEnabled[{i, j}] = true;
                    _p2pEnabled[{j, i}] = true;
                }
            }
        }
    }
}

TransferResult DataTransferManager::doSyncTransfer(TransferRequest& request) {
    beginTransfer(request);
    if (request.bytes == 0) return finishTransfer(request, TransferStatus::COMPLETED);
    if (request.srcPtr == nullptr || request.dstPtr == nullptr) {
        return finishTransfer(request, TransferStatus::FAILED,
                              "DataTransferManager: the source or destination pointer is null");
    }
    if (copyingRefused()) {
        return finishTransfer(request, TransferStatus::FAILED,
                              "DataTransferManager: transfers are refused during a CUDA graph capture or DSP replay");
    }

    std::string error;
    std::string sides;
    try {
        const cudaPointerAttributes srcAttrs = pointerAttributes(request.srcPtr, "source");
        const cudaPointerAttributes dstAttrs = pointerAttributes(request.dstPtr, "destination");
        sides = " from " + describe(srcAttrs) + " to " + describe(dstAttrs);

        // The copy runs on its own stream, so it must come after this thread's work that may still
        // write the source or use the destination, on every device involved.
        const int current = AffinityManager::currentDeviceId();
        std::vector<int> devices{current};
        for (int device : {involvedDevice(srcAttrs), involvedDevice(dstAttrs)}) {
            if (device >= 0 && std::find(devices.begin(), devices.end(), device) == devices.end()) {
                devices.push_back(device);
            }
        }

        if (!onDevice(srcAttrs) && !onDevice(dstAttrs)) {
            // Host-side copy (pinned or plain host memory): the HOST reads and writes the bytes, so it
            // has to wait for device work that may still use them (host readback barrier).
            for (int device : devices) {
                const std::string syncError = runOnDevice(device, syncThreadStreams);
                if (!syncError.empty()) throw std::runtime_error("on device " + std::to_string(device) + ": " + syncError);
            }
            std::memmove(request.dstPtr, request.srcPtr, request.bytes);
        } else {
            // Device-side copy: ordered after that work on the GPU (event waits), not by host drains.
            ThreadStreamMarks marks;
            for (int device : devices) {
                const std::string markError = runOnDevice(device, [&] { marks.record(); });
                if (!markError.empty()) throw std::runtime_error("on device " + std::to_string(device) + ": " + markError);
            }
            // Issue on the device both sides are addressable from (memory::routeCudaCopy); device
            // memory on two devices takes the peer API, which works without peer access.
            const memory::CudaCopyRoute route = memory::routeCudaCopy(dstAttrs, &srcAttrs, current);
            const std::string copyError = runOnDevice(route.device, [&] {
                marks.orderBefore(cudaStreamPerThread);
                cudaError_t status =
                    route.peer ? memory::CudaMemoryPool::memcpyPeerAsync(request.dstPtr, dstAttrs.device, request.srcPtr,
                                                                         srcAttrs.device, request.bytes, cudaStreamPerThread)
                               : memory::CudaMemoryPool::memcpyAsync(request.dstPtr, request.srcPtr, request.bytes,
                                                                     cudaMemcpyDefault, cudaStreamPerThread);
                // A transfer has finished when its call returns (the synchronous transfer contract
                // callers rely on to reuse or free either side): stream-scoped wait on the copy
                // stream only. Capture and DSP replay were refused above.
                if (status == cudaSuccess) status = cudaStreamSynchronize(cudaStreamPerThread);
                if (status != cudaSuccess) {
                    DebugHelper::clearExpectedCudaError(status, "DataTransferManager: doSyncTransfer failed");
                    throw std::runtime_error(cudaErrorText(status));
                }
            });
            if (!copyError.empty()) throw std::runtime_error(copyError);
        }
    } catch (const std::exception& e) {
        safeSetErrorContext(1, e.what());
        error = e.what();
    }

    if (!error.empty()) {
        return finishTransfer(request, TransferStatus::FAILED,
                              "DataTransferManager: copying " + std::to_string(request.bytes) + " bytes" + sides +
                                  " failed: " + error);
    }
    return finishTransfer(request, TransferStatus::COMPLETED);
}

TransferResult DataTransferManager::p2pTransfer(
    void* srcPtr,
    void* dstPtr,
    size_t bytes,
    int srcDevice,
    int dstDevice,
    bool async
) {
    TransferRequest request;
    request.transferId = _nextTransferId.fetch_add(1);
    request.srcPtr = srcPtr;
    request.dstPtr = dstPtr;
    request.bytes = bytes;
    request.srcDevice = srcDevice;
    request.dstDevice = dstDevice;
    request.direction = TransferDirection::DEVICE_TO_DEVICE;
    request.async = async;

    if (srcDevice < 0 || dstDevice < 0) {
        beginTransfer(request);
        return finishTransfer(request, TransferStatus::FAILED,
                              "DataTransferManager: p2pTransfer needs two devices, got " + std::to_string(srcDevice) +
                                  " and " + std::to_string(dstDevice));
    }
    return doSyncTransfer(request);
}

void DataTransferManager::synchronizeDevice(int deviceId) {
    if (deviceId < 0) return;
    if (copyingRefused()) {
        const std::string message = "DataTransferManager: device " + std::to_string(deviceId) +
                                    " cannot be synchronized during a CUDA graph capture or DSP replay";
        THROW_EXCEPTION(message.c_str());
    }
    const std::string error = runOnDevice(deviceId, syncThreadStreams);
    if (!error.empty()) {
        const std::string message =
            "DataTransferManager: synchronizing device " + std::to_string(deviceId) + " failed: " + error;
        THROW_EXCEPTION(message.c_str());
    }
}

void DataTransferManager::copyArrayStorage(DataBuffer& dst, DataBuffer& src, size_t bytes, LongType dstOffset,
                                           LongType srcOffset, int deviceId, bool async) {
    if (copyingRefused()) {
        throw std::runtime_error("transfers are refused during a CUDA graph capture or DSP replay");
    }

    // copyBufferFrom orders the copy after writes that published a write event, but this thread's
    // launches publish none. The copy joins this device's launch stream, which orders a source on this
    // device; a device-side source on another device is ordered ON THE GPU: this thread's streams of
    // the source device are marked and this device's streams wait for the marks (no host drain).
    // `marks` lives until after copyBufferFrom so its events outlive the enqueued waits' setup.
    ThreadStreamMarks marks;
    const bool readsSpecial = src.special() != nullptr && (src.primary() == nullptr || !src.isPrimaryActual());
    if (readsSpecial && src.deviceId() >= 0 && src.deviceId() != deviceId) {
        const std::string markError = runOnDevice(src.deviceId(), [&] { marks.record(); });
        if (!markError.empty()) {
            throw std::runtime_error("marking the source's device " + std::to_string(src.deviceId()) +
                                     " failed: " + markError);
        }
        std::vector<int> copyDevices{AffinityManager::currentDeviceId()};
        if (deviceId >= 0 && deviceId != copyDevices.front()) copyDevices.push_back(deviceId);
        for (int device : copyDevices) {
            const std::string orderError = runOnDevice(device, [&] {
                for (cudaStream_t stream : threadStreams()) marks.orderBefore(stream);
            });
            if (!orderError.empty()) {
                throw std::runtime_error("ordering device " + std::to_string(device) + " after the source's device " +
                                         std::to_string(src.deviceId()) + " failed: " + orderError);
            }
        }
    }

    if (dst.special() == nullptr) {
        // A partial copy keeps the rest of dst. When dst only has a host buffer, mark it newer than
        // the fresh device buffer so copyBufferFrom carries the untouched bytes over.
        const bool hostOnly = dst.primary() != nullptr;
        dst.allocateSpecial();
        const bool partial = dstOffset != 0 || bytes < dst.getLenInBytes();
        if (partial && hostOnly) dst.writePrimary();
    }
    dst.copyBufferFrom(src, bytes, dstOffset, srcOffset);

    if (!async) syncThreadStreams();
}

void* DataTransferManager::allocatePinnedMemory(size_t bytes) {
    void* ptr = nullptr;
    cudaError_t allocErr = cudaMallocHost(&ptr, bytes);
    if (allocErr != cudaSuccess) {
        // Callers treat null as the failure signal (the function's own return-code contract).
        DebugHelper::clearExpectedCudaError(allocErr, "DataTransferManager::allocatePinnedMemory: cudaMallocHost failed");
        return nullptr;
    }
    return ptr;
}

void DataTransferManager::freePinnedMemory(void* ptr) {
    if (ptr == nullptr) return;
    const cudaError_t status = cudaFreeHost(ptr);
    if (status != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(status, "DataTransferManager::freePinnedMemory: cudaFreeHost failed");
        const std::string message = "DataTransferManager: " + cudaFailure("freeing pinned host memory", status);
        THROW_EXCEPTION(message.c_str());
    }
}

void* DataTransferManager::allocateDeviceMemory(int deviceId, size_t bytes) {
    void* ptr = nullptr;
    const std::string error =
        runOnDevice(deviceId, [&] { ptr = memory::CudaMemoryPool::getInstance().allocate(bytes, deviceId); });
    if (!error.empty()) {
        const std::string message = "DataTransferManager: allocating " + std::to_string(bytes) + " bytes on device " +
                                    std::to_string(deviceId) + " failed: " + error;
        THROW_EXCEPTION(message.c_str());
    }
    return ptr;
}

void DataTransferManager::freeDeviceMemory(int deviceId, void* ptr) {
    if (ptr == nullptr) return;
    const std::string error = runOnDevice(deviceId, [&] { memory::CudaMemoryPool::getInstance().free(ptr, deviceId); });
    if (!error.empty()) {
        const std::string message =
            "DataTransferManager: freeing memory on device " + std::to_string(deviceId) + " failed: " + error;
        THROW_EXCEPTION(message.c_str());
    }
}

float DataTransferManager::benchmarkBandwidth(int srcDevice, int dstDevice, size_t bytes) {
    if (bytes == 0) return 0.0f;

    auto allocate = [this, bytes](int device) {
        return device >= 0 ? allocateDeviceMemory(device, bytes) : allocatePinnedMemory(bytes);
    };
    auto release = [this](int device, void* ptr) {
        if (ptr == nullptr) return;
        if (device >= 0) {
            freeDeviceMemory(device, ptr);
        } else {
            freePinnedMemory(ptr);
        }
    };

    void* srcPtr = nullptr;
    void* dstPtr = nullptr;
    try {
        srcPtr = allocate(srcDevice);
        dstPtr = allocate(dstDevice);
    } catch (...) {
        release(srcDevice, srcPtr);
        throw;
    }
    if (srcPtr == nullptr || dstPtr == nullptr) {
        release(srcDevice, srcPtr);
        release(dstDevice, dstPtr);
        return 0.0f;
    }

    // Nothing is measured unless the warm-up and every timed transfer succeed.
    const int numIterations = 10;
    bool succeeded = transfer(srcPtr, dstPtr, bytes, srcDevice, dstDevice, false).success;
    const auto startTime = std::chrono::steady_clock::now();
    for (int i = 0; succeeded && i < numIterations; ++i) {
        succeeded = transfer(srcPtr, dstPtr, bytes, srcDevice, dstDevice, false).success;
    }
    const double totalMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startTime).count();

    release(srcDevice, srcPtr);
    release(dstDevice, dstPtr);

    if (!succeeded || totalMs <= 0.0) return 0.0f;
    const float bandwidth =
        static_cast<float>((static_cast<double>(bytes) * numIterations / 1e9) / (totalMs / 1000.0));

    // Cache the result
    {
        std::lock_guard<std::mutex> lock(_p2pMutex);
        _p2pBandwidth[{srcDevice, dstDevice}] = bandwidth;
    }

    return bandwidth;
}

}  // namespace modelparallel
}  // namespace sd

#endif  // SD_CUDA
