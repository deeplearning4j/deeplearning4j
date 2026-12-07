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
// CUDA implementations of DeviceManager member functions.
// Extracted from execution/impl/DeviceManager.cpp
//

#ifdef SD_CUDA

#include <execution/DataTransferManager.h>
#include <execution/DeviceManager.h>
#include <execution/LaunchContext.h>
#include <helpers/DebugHelper.h>
#include <cuda_runtime.h>

#include <mutex>
#include <vector>

namespace sd {
namespace modelparallel {

void DeviceManager::discoverCudaDevices() {
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    if (err != cudaSuccess || deviceCount == 0) {
        return;
    }

    // Save current device to restore after enumeration
    int savedDevice = -1;
    cudaGetDevice(&savedDevice);

    for (int i = 0; i < deviceCount; ++i) {
        cudaDeviceProp props;
        err = cudaGetDeviceProperties(&props, i);
        if (err != cudaSuccess) {
            continue;
        }

        DeviceInfo gpuInfo;
        gpuInfo.type = DeviceType::CUDA_GPU;
        gpuInfo.deviceIndex = i;
        gpuInfo.globalIndex = static_cast<int>(_devices.size());
        gpuInfo.name = props.name;

        gpuInfo.totalMemory = props.totalGlobalMem;

        // Get free memory
        size_t freeMem, totalMem;
        cudaSetDevice(i);
        cudaMemGetInfo(&freeMem, &totalMem);
        gpuInfo.freeMemory = freeMem;
        gpuInfo.availableMemory = freeMem;

        gpuInfo.computeCapabilityMajor = props.major;
        gpuInfo.computeCapabilityMinor = props.minor;
        gpuInfo.numSMs = props.multiProcessorCount;
        // CUDA 13 removed clockRate from cudaDeviceProp. The device attribute
        // remains the runtime's cross-version source for the peak kHz value.
        int clockRateKHz = 0;
        cudaError_t clockErr = cudaDeviceGetAttribute(&clockRateKHz, cudaDevAttrClockRate, i);
        gpuInfo.clockSpeedGHz = clockErr == cudaSuccess ? clockRateKHz / 1e6f : 0.0f;
        if (clockErr != cudaSuccess) sd::DebugHelper::clearExpectedCudaError(clockErr, "DeviceManager: cudaDeviceGetAttribute(clockRate) failed");

        // Check unified memory support (Pascal and later)
        gpuInfo.supportsUnifiedMemory = (props.major >= 6);
        gpuInfo.supportsAsyncCopy = true;
        gpuInfo.available = true;
        gpuInfo.engine = samediff::ENGINE_CUDA;

        _devices.push_back(gpuInfo);
        _devicesByType[DeviceType::CUDA_GPU].push_back(gpuInfo.globalIndex);
    }

    // Restore the device that was active before enumeration
    if (savedDevice >= 0) {
        cudaSetDevice(savedDevice);
    }
}

void DeviceManager::initializeP2PConnections() {
    auto& cudaDevices = _devicesByType[DeviceType::CUDA_GPU];

    for (size_t i = 0; i < cudaDevices.size(); ++i) {
        for (size_t j = i + 1; j < cudaDevices.size(); ++j) {
            int dev1 = _devices[cudaDevices[i]].deviceIndex;
            int dev2 = _devices[cudaDevices[j]].deviceIndex;

            probeP2PCapabilities(dev1, dev2);
        }
    }
}

void DeviceManager::probeP2PCapabilities(int device1, int device2) {
    int canAccessPeer12 = 0, canAccessPeer21 = 0;

    cudaDeviceCanAccessPeer(&canAccessPeer12, device1, device2);
    cudaDeviceCanAccessPeer(&canAccessPeer21, device2, device1);

    if (canAccessPeer12 || canAccessPeer21) {
        P2PConnection conn;
        conn.sourceDevice = device1;
        conn.targetDevice = device2;
        conn.directAccess = (canAccessPeer12 && canAccessPeer21);
        conn.bidirectional = (canAccessPeer12 && canAccessPeer21);

        // Check NVLink (if supported)
        // This is a simplified check - actual NVLink detection is more complex
        conn.nvlinkConnected = false;

        _p2pConnections.push_back(conn);

        // Update device info
        int globalIdx1 = getGlobalIndex(samediff::ENGINE_CUDA, device1);
        int globalIdx2 = getGlobalIndex(samediff::ENGINE_CUDA, device2);

        if (globalIdx1 >= 0) {
            _devices[globalIdx1].supportsP2P = true;
            _devices[globalIdx1].p2pConnectedDevices.push_back(globalIdx2);
        }
        if (globalIdx2 >= 0) {
            _devices[globalIdx2].supportsP2P = true;
            _devices[globalIdx2].p2pConnectedDevices.push_back(globalIdx1);
        }
    }
}

// Enables peer access in both directions. The calling thread keeps its current device, and the errors the
// runtime reports on the way (peer access unsupported or already enabled) are cleared, so a later
// cudaGetLastError check does not report them against unrelated work.
bool DeviceManager::enableP2P(int device1, int device2) {
    int previous = 0;
    cudaError_t getDevErr = cudaGetDevice(&previous);
    if (getDevErr != cudaSuccess) {
        sd::DebugHelper::clearExpectedCudaError(getDevErr, "DeviceManager::enableP2P: cudaGetDevice failed");
        return false;
    }

    bool enabled = true;
    const int directions[2][2] = {{device1, device2}, {device2, device1}};
    for (const auto& direction : directions) {
        cudaError_t err = cudaSetDevice(direction[0]);
        if (err == cudaSuccess) err = cudaDeviceEnablePeerAccess(direction[1], 0);
        if (err != cudaSuccess) {
            sd::DebugHelper::clearExpectedCudaError(err, "DeviceManager::enableP2P: cudaDeviceEnablePeerAccess failed");
            if (err != cudaErrorPeerAccessAlreadyEnabled) {
                enabled = false;
                break;
            }
        }
    }

    cudaError_t restoreErr = cudaSetDevice(previous);
    if (restoreErr != cudaSuccess) {
        sd::DebugHelper::clearExpectedCudaError(restoreErr, "DeviceManager::enableP2P: cudaSetDevice restore failed");
        return false;
    }
    return enabled;
}

// Disables peer access in both directions; access that was never enabled is not an error. The calling
// thread keeps its current device.
void DeviceManager::disableP2P(int device1, int device2) {
    int previous = 0;
    cudaError_t getDevErr = cudaGetDevice(&previous);
    const bool restore = getDevErr == cudaSuccess;
    if (!restore) sd::DebugHelper::clearExpectedCudaError(getDevErr, "DeviceManager::disableP2P: cudaGetDevice failed");

    const int directions[2][2] = {{device1, device2}, {device2, device1}};
    for (const auto& direction : directions) {
        cudaError_t err = cudaSetDevice(direction[0]);
        if (err == cudaSuccess) err = cudaDeviceDisablePeerAccess(direction[1]);
        if (err != cudaSuccess) sd::DebugHelper::clearExpectedCudaError(err, "DeviceManager::disableP2P: cudaDeviceDisablePeerAccess failed");
    }

    if (restore) {
        cudaError_t restoreErr = cudaSetDevice(previous);
        if (restoreErr != cudaSuccess) sd::DebugHelper::clearExpectedCudaError(restoreErr, "DeviceManager::disableP2P: cudaSetDevice restore failed");
    }
}

void DeviceManager::updateMemoryStats(int globalIndex) {
    if (auto* device = findDevice(globalIndex)) {
        if (device->type == DeviceType::CUDA_GPU) {
            int savedDevice = -1;
            const cudaError_t getDevErr = cudaGetDevice(&savedDevice);
            const bool needRestore = (getDevErr == cudaSuccess && savedDevice != device->deviceIndex);
            if (getDevErr != cudaSuccess) {
                sd::DebugHelper::clearExpectedCudaError(getDevErr, "DeviceManager::updateMemoryStats: cudaGetDevice failed");
            }

            cudaError_t setErr = needRestore ? cudaSetDevice(device->deviceIndex) : cudaSuccess;
            if (setErr == cudaSuccess) {
                size_t freeMem = 0, totalMem = 0;
                cudaError_t infoErr = cudaMemGetInfo(&freeMem, &totalMem);
                if (infoErr == cudaSuccess) {
                    device->freeMemory = freeMem;
                    device->totalMemory = totalMem;

                    auto it = _reservedMemory.find(globalIndex);
                    size_t reserved = (it != _reservedMemory.end()) ? it->second : 0;
                    device->availableMemory = (freeMem > reserved) ? (freeMem - reserved) : 0;
                } else {
                    sd::DebugHelper::clearExpectedCudaError(infoErr, "DeviceManager::updateMemoryStats: cudaMemGetInfo failed");
                }
            } else {
                sd::DebugHelper::clearExpectedCudaError(setErr, "DeviceManager::updateMemoryStats: cudaSetDevice failed");
            }

            if (needRestore) {
                cudaError_t restoreErr = cudaSetDevice(savedDevice);
                if (restoreErr != cudaSuccess) {
                    sd::DebugHelper::clearExpectedCudaError(restoreErr, "DeviceManager::updateMemoryStats: cudaSetDevice restore failed");
                }
            }
        }
    }
}

void DeviceManager::setCurrentDeviceCuda(const DeviceInfo& device) {
    if (device.type == DeviceType::CUDA_GPU) {
        cudaSetDevice(device.deviceIndex);
    }
}

// Explicit caller-requested barriers: wait for this thread's streams on each CUDA device
// (DataTransferManager::synchronizeDevice — stream-scoped, never device-wide, and refused during a
// CUDA graph capture or DSP replay). The previous form waited on the CURRENT device's launch stream
// only, for every device, and ignored failures.
void DeviceManager::synchronizeAll() {
    std::vector<int> cudaDevices;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        for (const auto& device : _devices) {
            if (device.type == DeviceType::CUDA_GPU) cudaDevices.push_back(device.deviceIndex);
        }
    }
    for (int deviceIndex : cudaDevices) DataTransferManager::getInstance().synchronizeDevice(deviceIndex);
}

void DeviceManager::synchronize(int globalIndex) {
    int deviceIndex = -1;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        if (const auto* device = findDevice(globalIndex)) {
            if (device->type == DeviceType::CUDA_GPU) deviceIndex = device->deviceIndex;
        }
    }
    if (deviceIndex >= 0) DataTransferManager::getInstance().synchronizeDevice(deviceIndex);
}

}  // namespace modelparallel
}  // namespace sd

#endif  // SD_CUDA
