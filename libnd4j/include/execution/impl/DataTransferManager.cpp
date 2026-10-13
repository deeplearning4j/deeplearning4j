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

#include <execution/AffinityManager.h>
#include <execution/DataTransferManager.h>
#include <execution/DeviceManager.h>
#include <helpers/ShapeUtils.h>
#include <system/common.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>

namespace sd {
namespace modelparallel {

namespace {

double monotonicMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

TransferDirection directionFor(int srcDevice, int dstDevice) {
    if (srcDevice < 0) return dstDevice < 0 ? TransferDirection::HOST_TO_HOST : TransferDirection::HOST_TO_DEVICE;
    return dstDevice < 0 ? TransferDirection::DEVICE_TO_HOST : TransferDirection::DEVICE_TO_DEVICE;
}

// Whether the array's elements fill one block in the given order. A unit dimension's stride never
// matters, so a vector or a single row is dense in both orders.
bool isDense(NDArray* array, char order) {
    const int rank = array->rankOf();
    LongType expectedStride = 1;
    for (int i = 0; i < rank; ++i) {
        const int dim = order == 'c' ? rank - 1 - i : i;
        const LongType size = array->sizeAt(dim);
        if (size == 1) continue;
        if (array->strideAt(dim) != expectedStride) return false;
        expectedStride *= size;
    }
    return true;
}

// The host copy holds the current contents: it was written last, or it is the only copy.
bool hostCopyCurrent(DataBuffer* buffer) {
    return buffer->isPrimaryActual() || (buffer->special() == nullptr && buffer->primary() != nullptr);
}

// Empty when src can be copied into dst as one block of bytes, otherwise the reason it cannot.
std::string validateArrays(const NDArray* constSrc, NDArray* dst) {
    if (constSrc == nullptr || dst == nullptr) return "source and destination arrays must not be null";
    auto* src = const_cast<NDArray*>(constSrc);
    if (src->dataType() != dst->dataType())
        return "data types differ: source " + DataTypeUtils::asString(src->dataType()) + ", destination " +
               DataTypeUtils::asString(dst->dataType());
    if (src->isS()) return "string arrays are not supported";
    if (!src->isSameShape(dst))
        return "shapes differ: source " + ShapeUtils::shapeAsString(src) + ", destination " +
               ShapeUtils::shapeAsString(dst);
    if (src->lengthOf() == 0) return std::string();
    if (!((isDense(src, 'c') && isDense(dst, 'c')) || (isDense(src, 'f') && isDense(dst, 'f'))))
        return "both arrays must be dense with the same element order";
    if (src->dataBuffer() == nullptr || dst->dataBuffer() == nullptr) return "an array has no data buffer";
    if (src->dataBuffer()->primary() == nullptr && src->dataBuffer()->special() == nullptr)
        return "the source array has no storage";
    return std::string();
}

// Devices this thread has issued async NDArray copies to since its last waitAll.
thread_local std::vector<int> pendingAsyncDevices;

}  // namespace

// RingBuffer implementation
RingBuffer::RingBuffer(size_t capacity, int numParticipants)
    : _capacityPerParticipant(capacity)
    , _numParticipants(numParticipants)
    , _allocated(false) {

    _buffers.resize(numParticipants, nullptr);
    _deviceIds.resize(numParticipants, -1);
}

// RingBuffer destructor and synchronize: platform-specific implementations in
//   execution/cpu/DataTransferManager.cpp       (CPU build)
//   execution/cuda/DataTransferManager_cuda.cu  (CUDA build)
//   execution/vulkan/DataTransferManager.cpp    (Vulkan build)

void* RingBuffer::getBuffer(int rank) {
    if (rank < 0 || rank >= _numParticipants) {
        return nullptr;
    }
    return _buffers[rank];
}

// DataTransferManager implementation
DataTransferManager& DataTransferManager::getInstance() {
    static DataTransferManager* instance = nullptr;
    static std::once_flag initFlag;
    std::call_once(initFlag, []() {
        instance = new DataTransferManager();
    });
    return *instance;
}

DataTransferManager::DataTransferManager() {
}

DataTransferManager::~DataTransferManager() {
    shutdown();
}

// Platform-specific methods (initialize, shutdown, doSyncTransfer, p2pTransfer, synchronizeDevice,
// copyArrayStorage, the memory helpers and benchmarkBandwidth):
//   execution/cpu/DataTransferManager.cpp       (CPU build)
//   execution/cuda/DataTransferManager_cuda.cu  (CUDA build)
//   execution/vulkan/DataTransferManager.cpp    (Vulkan build)

std::string DataTransferManager::runOnDevice(int deviceId, const std::function<void()>& fn) {
    std::string error;
    int previous = -1;
    try {
        previous = AffinityManager::currentDeviceId();
        if (previous != deviceId) AffinityManager::setCurrentDevice(deviceId);
        fn();
    } catch (const std::exception& e) {
        safeSetErrorContext(1, e.what());
        error = e.what();
    } catch (...) {
        safeSetErrorContext(1, "DataTransferManager::runOnDevice: device operation failed with an unknown exception");
        error = "unknown exception";
    }
    if (previous >= 0 && previous != deviceId) {
        std::string restoreError;
        try {
            AffinityManager::setCurrentDevice(previous);
        } catch (const std::exception& e) {
            safeSetErrorContext(1, e.what());
            restoreError = e.what();
        } catch (...) {
            safeSetErrorContext(1, "DataTransferManager::runOnDevice: restoring the previous device failed with an unknown exception");
            restoreError = "unknown exception";
        }
        if (!restoreError.empty()) {
            if (!error.empty()) error += "; ";
            error += "restoring device " + std::to_string(previous) + " failed: " + restoreError;
        }
    }
    return error;
}

void DataTransferManager::beginTransfer(TransferRequest& request) {
    request.status = TransferStatus::IN_PROGRESS;
    request.errorMessage.clear();
    request.startTime = request.endTime = monotonicMs();
    request.bandwidth = 0.0;
}

TransferResult DataTransferManager::finishTransfer(TransferRequest& request, TransferStatus status,
                                                   const std::string& errorMessage, bool measured) {
    request.endTime = measured ? monotonicMs() : request.startTime;
    request.status = status;
    request.errorMessage = errorMessage;
    const double durationMs = request.endTime - request.startTime;
    request.bandwidth = _trackBandwidth && status == TransferStatus::COMPLETED && durationMs > 0.0
                            ? (request.bytes / 1e9) / (durationMs / 1000.0)
                            : 0.0;
    updateStats(request, status);

    TransferResult result;
    result.success = status == TransferStatus::COMPLETED;
    result.transferId = request.transferId;
    result.durationMs = durationMs;
    result.bandwidthGBps = request.bandwidth;
    result.errorMessage = request.errorMessage;
    return result;
}

TransferResult DataTransferManager::transfer(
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
    request.direction = directionFor(srcDevice, dstDevice);
    request.async = async;

    return doSyncTransfer(request);
}

TransferResult DataTransferManager::copyArrayToDevice(
    const NDArray* src,
    NDArray* dst,
    int srcDevice,
    int dstDevice,
    bool async
) {
    TransferRequest request;
    request.transferId = _nextTransferId.fetch_add(1);
    request.srcDevice = srcDevice;
    request.dstDevice = dstDevice;
    request.direction = directionFor(srcDevice, dstDevice);
    request.async = async;
    beginTransfer(request);

    std::string error = validateArrays(src, dst);
    if (error.empty() && dstDevice < 0) error = "the destination must be a device; use copyToHost for host copies";
    if (!error.empty()) return finishTransfer(request, TransferStatus::FAILED, "DataTransferManager: " + error);

    auto* source = const_cast<NDArray*>(src);
    request.bytes = static_cast<size_t>(source->lengthOf()) * source->sizeOfT();
    if (request.bytes == 0) return finishTransfer(request, TransferStatus::COMPLETED);

    DataBuffer* srcBuffer = source->dataBuffer();
    DataBuffer* dstBuffer = dst->dataBuffer();
    if (dstBuffer->deviceId() != dstDevice) {
        error = "the destination array belongs to device " + std::to_string(dstBuffer->deviceId()) +
                ", not device " + std::to_string(dstDevice);
    } else if (srcDevice >= 0 && srcBuffer->deviceId() != srcDevice) {
        error = "the source array belongs to device " + std::to_string(srcBuffer->deviceId()) + ", not device " +
                std::to_string(srcDevice);
    }
    if (!error.empty()) return finishTransfer(request, TransferStatus::FAILED, "DataTransferManager: " + error);

    // The statistics follow where the current contents actually come from.
    request.srcDevice = hostCopyCurrent(srcBuffer) ? -1 : srcBuffer->deviceId();
    request.direction = directionFor(request.srcDevice, dstDevice);

    error = runOnDevice(dstDevice, [&] {
        copyArrayStorage(*dstBuffer, *srcBuffer, request.bytes, dst->offset(), source->offset(), dstDevice, async);
    });
    if (!error.empty()) {
        return finishTransfer(request, TransferStatus::FAILED,
                              "DataTransferManager: copying " + std::to_string(request.bytes) + " bytes to device " +
                                  std::to_string(dstDevice) + " failed: " + error);
    }
    if (async && std::find(pendingAsyncDevices.begin(), pendingAsyncDevices.end(), dstDevice) ==
                     pendingAsyncDevices.end()) {
        pendingAsyncDevices.push_back(dstDevice);
    }
    return finishTransfer(request, TransferStatus::COMPLETED, std::string(), !async);
}

TransferResult DataTransferManager::copyToDevice(
    const NDArray* src,
    NDArray* dst,
    int targetDevice,
    bool async
) {
    return copyArrayToDevice(src, dst, -1, targetDevice, async);
}

TransferResult DataTransferManager::copyFromHost(
    const NDArray* src,
    NDArray* dst,
    int targetDevice,
    bool async
) {
    return copyArrayToDevice(src, dst, -1, targetDevice, async);
}

TransferResult DataTransferManager::p2pCopy(
    const NDArray* src,
    NDArray* dst,
    int srcDevice,
    int dstDevice,
    bool async
) {
    return copyArrayToDevice(src, dst, srcDevice, dstDevice, async);
}

TransferResult DataTransferManager::copyToHost(
    const NDArray* src,
    NDArray* dst,
    bool async
) {
    TransferRequest request;
    request.transferId = _nextTransferId.fetch_add(1);
    request.dstDevice = -1;
    request.direction = TransferDirection::DEVICE_TO_HOST;
    request.async = async;
    beginTransfer(request);

    const std::string invalid = validateArrays(src, dst);
    if (!invalid.empty()) return finishTransfer(request, TransferStatus::FAILED, "DataTransferManager: " + invalid);

    auto* source = const_cast<NDArray*>(src);
    request.bytes = static_cast<size_t>(source->lengthOf()) * source->sizeOfT();
    if (request.bytes == 0) return finishTransfer(request, TransferStatus::COMPLETED);

    DataBuffer* srcBuffer = source->dataBuffer();
    DataBuffer* dstBuffer = dst->dataBuffer();
    request.srcDevice = hostCopyCurrent(srcBuffer) ? -1 : srcBuffer->deviceId();
    request.direction = directionFor(request.srcDevice, -1);

    std::string error;
    try {
        if (!hostCopyCurrent(srcBuffer)) {
            source->syncToHost();
            if (!hostCopyCurrent(srcBuffer))
                error = "the source's host sync was skipped (a CUDA graph capture or DSP replay is in progress)";
        }
        // Writing part of dst's host buffer marks all of it current, so bring the rest of it up to date first.
        const bool partial = dst->offset() != 0 || request.bytes < dstBuffer->getLenInBytes();
        if (error.empty() && partial && !hostCopyCurrent(dstBuffer)) {
            dst->syncToHost();
            if (!hostCopyCurrent(dstBuffer))
                error = "the destination's host sync was skipped (a CUDA graph capture or DSP replay is in progress)";
        }
        if (error.empty()) {
            if (dstBuffer->primary() == nullptr) dstBuffer->allocatePrimary();
            const size_t elementSize = source->sizeOfT();
            std::memmove(static_cast<int8_t*>(dstBuffer->primary()) + dst->offset() * elementSize,
                         static_cast<const int8_t*>(srcBuffer->primary()) + source->offset() * elementSize,
                         request.bytes);
            dst->tickWriteHost();
        }
    } catch (const std::exception& e) {
        safeSetErrorContext(1, e.what());
        error = e.what();
    }
    if (!error.empty()) {
        return finishTransfer(request, TransferStatus::FAILED,
                              "DataTransferManager: copying " + std::to_string(request.bytes) +
                                  " bytes to the host failed: " + error);
    }
    return finishTransfer(request, TransferStatus::COMPLETED);
}

bool DataTransferManager::isP2PAvailable(int device1, int device2) const {
    std::lock_guard<std::mutex> lock(_p2pMutex);
    auto it = _p2pEnabled.find({device1, device2});
    return it != _p2pEnabled.end() && it->second;
}

bool DataTransferManager::enableP2P(int device1, int device2) {
    if (!DeviceManager::getInstance().enableP2P(device1, device2)) return false;

    std::lock_guard<std::mutex> lock(_p2pMutex);
    _p2pEnabled[{device1, device2}] = true;
    _p2pEnabled[{device2, device1}] = true;
    return true;
}

void DataTransferManager::disableP2P(int device1, int device2) {
    DeviceManager::getInstance().disableP2P(device1, device2);

    std::lock_guard<std::mutex> lock(_p2pMutex);
    _p2pEnabled[{device1, device2}] = false;
    _p2pEnabled[{device2, device1}] = false;
}

float DataTransferManager::getP2PBandwidth(int device1, int device2) const {
    std::lock_guard<std::mutex> lock(_p2pMutex);
    auto it = _p2pBandwidth.find({device1, device2});
    if (it != _p2pBandwidth.end()) {
        return it->second;
    }
    return 0.0f;
}

void DataTransferManager::waitAll() {
    const int current = AffinityManager::currentDeviceId();
    std::vector<int> devices;
    devices.swap(pendingAsyncDevices);
    if (std::find(devices.begin(), devices.end(), current) == devices.end()) devices.push_back(current);
    for (size_t i = 0; i < devices.size(); ++i) {
        try {
            synchronizeDevice(devices[i]);
        } catch (...) {
            // The devices not waited for stay pending, so a later waitAll still covers them.
            for (size_t j = i; j < devices.size(); ++j) {
                if (std::find(pendingAsyncDevices.begin(), pendingAsyncDevices.end(), devices[j]) ==
                    pendingAsyncDevices.end()) {
                    pendingAsyncDevices.push_back(devices[j]);
                }
            }
            throw;
        }
    }
}

void DataTransferManager::synchronizeAll() {
    waitAll();
}

void DataTransferManager::barrier(const std::vector<int>& devices) {
    for (int device : devices) synchronizeDevice(device);
}

void* DataTransferManager::getStagingBuffer(size_t minBytes, int deviceId) {
    std::lock_guard<std::mutex> lock(_stagingMutex);

    for (size_t i = 0; i < _stagingBuffers.size(); ++i) {
        if (!_stagingInUse[i] && _stagingBuffers[i].second >= minBytes) {
            _stagingInUse[i] = true;
            return _stagingBuffers[i].first;
        }
    }

    // No available buffer, allocate a new one
    void* buffer = allocatePinnedMemory(minBytes);
    if (buffer) {
        _stagingBuffers.push_back({buffer, minBytes});
        _stagingInUse.push_back(true);
    }
    return buffer;
}

void DataTransferManager::releaseStagingBuffer(void* ptr) {
    std::lock_guard<std::mutex> lock(_stagingMutex);

    for (size_t i = 0; i < _stagingBuffers.size(); ++i) {
        if (_stagingBuffers[i].first == ptr) {
            _stagingInUse[i] = false;
            return;
        }
    }
}

TransferStats DataTransferManager::getStats() const {
    std::lock_guard<std::mutex> lock(_statsMutex);
    return _stats;
}

void DataTransferManager::resetStats() {
    std::lock_guard<std::mutex> lock(_statsMutex);
    _stats = TransferStats();
}

void DataTransferManager::updateStats(const TransferRequest& request, TransferStatus status) {
    std::lock_guard<std::mutex> lock(_statsMutex);

    _stats.totalTransfers++;

    if (status == TransferStatus::COMPLETED) {
        _stats.successfulTransfers++;
        _stats.totalBytesTransferred += request.bytes;

        double duration = request.endTime - request.startTime;
        if (_trackBandwidth && duration > 0) {
            _stats.totalTimeMs += duration;
            double bandwidth = (request.bytes / 1e9) / (duration / 1000.0);
            if (bandwidth > _stats.peakBandwidthGBps) {
                _stats.peakBandwidthGBps = bandwidth;
            }
        }

        _stats.transfersByDirection[request.direction]++;
        _stats.bytesByDirection[request.direction] += request.bytes;
    } else {
        _stats.failedTransfers++;
    }

    if (_stats.totalTimeMs > 0) {
        _stats.averageBandwidthGBps = (_stats.totalBytesTransferred / 1e9) /
                                       (_stats.totalTimeMs / 1000.0);
    }
}

double DataTransferManager::estimateTransferTime(size_t bytes, int srcDevice, int dstDevice) const {
    // Rough estimates based on typical bandwidths
    double bandwidthGBps = 10.0;  // Default: ~10 GB/s

    if (srcDevice < 0 && dstDevice >= 0) {
        bandwidthGBps = 12.0;  // PCIe 3.0 x16: ~12 GB/s
    } else if (srcDevice >= 0 && dstDevice < 0) {
        bandwidthGBps = 12.0;
    } else if (srcDevice >= 0 && dstDevice >= 0) {
        if (isP2PAvailable(srcDevice, dstDevice)) {
            bandwidthGBps = 25.0;  // NVLink: ~25-50 GB/s
        } else {
            bandwidthGBps = 6.0;  // Staging through host
        }
    }

    return (bytes / 1e9) / bandwidthGBps * 1000.0;  // Return milliseconds
}

void DataTransferManager::setMaxConcurrentTransfers(int count) {
    _maxConcurrentTransfers = count;
}

void DataTransferManager::setStagingBufferSize(size_t bytes) {
    _stagingBufferSize = bytes;
}

void DataTransferManager::setBandwidthTracking(bool enabled) {
    _trackBandwidth = enabled;
}

// AsyncTransfer implementation
AsyncTransfer::AsyncTransfer(
    void* srcPtr,
    void* dstPtr,
    size_t bytes,
    int srcDevice,
    int dstDevice
) {
    TransferRequest request;
    request.srcPtr = srcPtr;
    request.dstPtr = dstPtr;
    request.bytes = bytes;
    request.srcDevice = srcDevice;
    request.dstDevice = dstDevice;
    request.async = true;

    _transferId = DataTransferManager::getInstance().submitAsync(request);
}

AsyncTransfer::~AsyncTransfer() {
    if (!_completed) {
        wait();
    }
}

TransferResult AsyncTransfer::wait(int timeoutMs) {
    auto result = DataTransferManager::getInstance().waitFor(_transferId, timeoutMs);
    _completed = true;
    return result;
}

bool AsyncTransfer::isComplete() const {
    return _completed || DataTransferManager::getInstance().isComplete(_transferId);
}

uint64_t DataTransferManager::submitAsync(TransferRequest& request) {
    request.transferId = _nextTransferId.fetch_add(1);
    request.async = true;
    request.direction = directionFor(request.srcDevice, request.dstDevice);

    // The transfer runs to completion here; its finished request is kept until waitFor collects it.
    doSyncTransfer(request);
    {
        std::lock_guard<std::mutex> lock(_queueMutex);
        _activeTransfers[request.transferId] = request;
    }
    if (request.callback) {
        request.callback(request.transferId, request.status);
    }

    return request.transferId;
}

TransferResult DataTransferManager::waitFor(uint64_t transferId, int timeoutMs) {
    std::lock_guard<std::mutex> lock(_queueMutex);

    TransferResult result;
    result.transferId = transferId;
    auto it = _activeTransfers.find(transferId);
    if (it == _activeTransfers.end()) {
        result.errorMessage = "DataTransferManager::waitFor: transfer " + std::to_string(transferId) +
                              " is unknown or was already collected";
        return result;
    }

    const TransferRequest& request = it->second;
    result.success = request.status == TransferStatus::COMPLETED;
    result.durationMs = request.endTime - request.startTime;
    result.bandwidthGBps = request.bandwidth;
    result.errorMessage = request.errorMessage;
    _activeTransfers.erase(it);
    return result;
}

bool DataTransferManager::isComplete(uint64_t transferId) const {
    std::lock_guard<std::mutex> lock(_queueMutex);
    auto it = _activeTransfers.find(transferId);
    return it == _activeTransfers.end() ||
           (it->second.status != TransferStatus::PENDING && it->second.status != TransferStatus::IN_PROGRESS);
}

bool DataTransferManager::cancel(uint64_t transferId) {
    std::lock_guard<std::mutex> lock(_queueMutex);

    auto it = _activeTransfers.find(transferId);
    if (it != _activeTransfers.end() && it->second.status == TransferStatus::PENDING) {
        it->second.status = TransferStatus::CANCELLED;
        _activeTransfers.erase(it);
        return true;
    }
    return false;
}

int DataTransferManager::getPendingCount() const {
    std::lock_guard<std::mutex> lock(_queueMutex);
    int count = 0;
    for (const auto& [id, request] : _activeTransfers) {
        if (request.status == TransferStatus::PENDING ||
            request.status == TransferStatus::IN_PROGRESS) {
            count++;
        }
    }
    return count;
}

}  // namespace modelparallel
}  // namespace sd
