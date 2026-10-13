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

// CPU-specific implementations for DataTransferManager.
// CUDA implementations are in execution/cuda/DataTransferManager_cuda.cu.

#include <array/DataBuffer.h>
#include <execution/DataTransferManager.h>
#include <execution/DeviceManager.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace sd {
namespace modelparallel {

// RingBuffer CPU implementation
RingBuffer::~RingBuffer() {
    for (int i = 0; i < _numParticipants; ++i) {
        if (_buffers[i] != nullptr) {
            free(_buffers[i]);
        }
    }
}

void RingBuffer::synchronize() {
    // No-op on CPU
}

// DataTransferManager CPU implementation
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

    // Allocate staging buffers
    {
        std::lock_guard<std::mutex> stagingLock(_stagingMutex);
        for (int i = 0; i < _maxConcurrentTransfers; ++i) {
            void* buffer = malloc(_stagingBufferSize);
            if (buffer) {
                _stagingBuffers.push_back({buffer, _stagingBufferSize});
                _stagingInUse.push_back(false);
            }
        }
    }

    _initialized.store(true);
    return true;
}

void DataTransferManager::shutdown() {
    _shutdownRequested.store(true);

    // Nothing to wait for: every CPU transfer has finished when its call returns.
    {
        std::lock_guard<std::mutex> lock(_stagingMutex);
        for (auto& [buffer, size] : _stagingBuffers) {
            if (buffer) {
                free(buffer);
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
    // No-op on CPU
}

TransferResult DataTransferManager::doSyncTransfer(TransferRequest& request) {
    beginTransfer(request);
    if (request.bytes == 0) return finishTransfer(request, TransferStatus::COMPLETED);
    if (request.srcPtr == nullptr || request.dstPtr == nullptr) {
        return finishTransfer(request, TransferStatus::FAILED,
                              "DataTransferManager: the source or destination pointer is null");
    }

    // All memory is host memory here; the two ranges may overlap.
    std::memmove(request.dstPtr, request.srcPtr, request.bytes);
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
    beginTransfer(request);
    return finishTransfer(request, TransferStatus::FAILED, "DataTransferManager: P2P transfers need a GPU backend");
}

void DataTransferManager::synchronizeDevice(int deviceId) {
    // No-op on CPU: every transfer has finished when its call returns.
}

void DataTransferManager::copyArrayStorage(DataBuffer& dst, DataBuffer& src, size_t bytes, LongType dstOffset,
                                           LongType srcOffset, int deviceId, bool async) {
    // CPU arrays live in their host buffers.
    if (src.primary() == nullptr) throw std::runtime_error("the source has no host buffer");
    if (dst.primary() == nullptr) dst.allocatePrimary();
    dst.copyBufferFrom(src, bytes, dstOffset, srcOffset);
}

void* DataTransferManager::allocatePinnedMemory(size_t bytes) {
    void* ptr = nullptr;
    ptr = malloc(bytes);
    return ptr;
}

void DataTransferManager::freePinnedMemory(void* ptr) {
    if (ptr) {
        free(ptr);
    }
}

void* DataTransferManager::allocateDeviceMemory(int deviceId, size_t bytes) {
    void* ptr = nullptr;
    // No-op on CPU
    return ptr;
}

void DataTransferManager::freeDeviceMemory(int deviceId, void* ptr) {
    // No-op on CPU
}

float DataTransferManager::benchmarkBandwidth(int srcDevice, int dstDevice, size_t bytes) {
    return 0.0f;
}

}  // namespace modelparallel
}  // namespace sd
