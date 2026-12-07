/* ******************************************************************************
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
// Split from CudaGraphScheduler.cu to reduce object file size for SD_GCC_FUNCTRACE builds
// Contains: MultiDeviceGraph class implementation
//

#include <execution/cuda/CudaGraphScheduler.h>

#ifdef SD_CUDA

#include <execution/AffinityManager.h>
#include <helpers/DebugHelper.h>
#include <helpers/logger.h>


#include <chrono>
#include <algorithm>
#include <sstream>

namespace sd {
namespace cuda {

// ============================================================================
// MultiDeviceGraph Implementation
// ============================================================================

MultiDeviceGraph::MultiDeviceGraph() {}

MultiDeviceGraph::MultiDeviceGraph(const std::vector<int>& deviceIds) : _deviceIds(deviceIds) {
    for (int deviceId : _deviceIds) {
        _graphs[deviceId] = std::make_unique<CudaGraphHandle>(deviceId);
    }
}

MultiDeviceGraph::~MultiDeviceGraph() = default;

void MultiDeviceGraph::addDevice(int deviceId) {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_graphs.find(deviceId) == _graphs.end()) {
        _deviceIds.push_back(deviceId);
        _graphs[deviceId] = std::make_unique<CudaGraphHandle>(deviceId);
    }
}

void MultiDeviceGraph::removeDevice(int deviceId) {
    std::lock_guard<std::mutex> lock(_mutex);

    _graphs.erase(deviceId);
    _deviceIds.erase(
        std::remove(_deviceIds.begin(), _deviceIds.end(), deviceId),
        _deviceIds.end()
    );
}

bool MultiDeviceGraph::beginCaptureOnDevice(int deviceId, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(_mutex);

    auto it = _graphs.find(deviceId);
    if (it == _graphs.end()) {
        // Added inline: addDevice locks _mutex, which this thread already holds.
        _deviceIds.push_back(deviceId);
        it = _graphs.emplace(deviceId, std::make_unique<CudaGraphHandle>(deviceId)).first;
    }

    return it->second->beginCapture(stream);
}

bool MultiDeviceGraph::endCaptureOnDevice(int deviceId, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(_mutex);

    auto it = _graphs.find(deviceId);
    if (it == _graphs.end()) return false;

    return it->second->endCapture(stream);
}

bool MultiDeviceGraph::beginCaptureAll(const std::vector<cudaStream_t>& streams) {
    std::vector<int> deviceIds;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        deviceIds = _deviceIds;
    }
    if (streams.size() != deviceIds.size()) return false;

    for (size_t i = 0; i < deviceIds.size(); i++) {
        if (!beginCaptureOnDevice(deviceIds[i], streams[i])) {
            // Abort every capture already started on its owning device and reset its handle so
            // no stream stays stuck in capture mode and no handle remains stuck in CAPTURING.
            for (size_t j = 0; j < i; j++) {
                endCaptureOnDevice(deviceIds[j], streams[j]);
                std::lock_guard<std::mutex> lock(_mutex);
                auto it = _graphs.find(deviceIds[j]);
                if (it != _graphs.end()) {
                    it->second = std::make_unique<CudaGraphHandle>(deviceIds[j]);
                }
            }
            return false;
        }
    }
    return true;
}

bool MultiDeviceGraph::endCaptureAll(const std::vector<cudaStream_t>& streams) {
    std::vector<int> deviceIds;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        deviceIds = _deviceIds;
    }
    if (streams.size() != deviceIds.size()) return false;

    bool success = true;
    for (size_t i = 0; i < deviceIds.size(); i++) {
        if (!endCaptureOnDevice(deviceIds[i], streams[i])) {
            success = false;
        }
    }
    return success;
}

void MultiDeviceGraph::addDependency(int srcDevice, int dstDevice) {
    std::lock_guard<std::mutex> lock(_mutex);
    _dependencies.push_back({srcDevice, dstDevice});
}

void MultiDeviceGraph::addP2PTransfer(int srcDevice, int dstDevice, void* srcPtr, void* dstPtr, size_t bytes) {
    addDependency(srcDevice, dstDevice);
    // The actual P2P transfer would be captured as part of the graph
}

bool MultiDeviceGraph::instantiateAll() {
    std::lock_guard<std::mutex> lock(_mutex);

    for (auto it = _graphs.begin(); it != _graphs.end(); ++it) {
        if (!it->second->instantiate()) {
            return false;
        }
    }
    return true;
}

// Launches every device's graph asynchronously on its stream. Cross-device dependencies
// (addDependency / addP2PTransfer, (src, dst) pairs) are ordered ON THE GPU: the consumer's stream
// waits on an event recorded after the producer's graph. Nothing waits on the host; callers that need
// the results on the host synchronize their own streams (launchSequential is the blocking variant).
bool MultiDeviceGraph::launchAll(const std::vector<cudaStream_t>& streams) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (streams.size() != _deviceIds.size()) return false;

    const size_t n = _deviceIds.size();
    auto indexOf = [&](int deviceId) -> int {
        for (size_t i = 0; i < n; i++) {
            if (_deviceIds[i] == deviceId) return static_cast<int>(i);
        }
        return -1;
    };

    // Producers of each device, then a launch order in which every producer precedes its consumers
    // (an event must be recorded before a wait on it is enqueued). A cycle cannot be ordered.
    std::vector<std::vector<int>> producers(n);
    std::vector<std::vector<int>> consumers(n);
    for (const auto& dependency : _dependencies) {
        const int src = indexOf(dependency.first);
        const int dst = indexOf(dependency.second);
        if (src < 0 || dst < 0 || src == dst) continue;
        if (std::find(producers[dst].begin(), producers[dst].end(), src) != producers[dst].end()) continue;
        producers[dst].push_back(src);
        consumers[src].push_back(dst);
    }
    std::vector<int> order;
    std::vector<size_t> pending(n);
    for (size_t i = 0; i < n; i++) {
        pending[i] = producers[i].size();
        if (pending[i] == 0) order.push_back(static_cast<int>(i));
    }
    for (size_t k = 0; k < order.size(); k++) {
        for (int consumer : consumers[order[k]]) {
            if (--pending[consumer] == 0) order.push_back(consumer);
        }
    }
    if (order.size() != n) {
        sd_print("MultiDeviceGraph::launchAll - the device dependencies form a cycle\n");
        return false;
    }

    int previousDevice = -1;
    const bool restoreDevice = cudaGetDevice(&previousDevice) == cudaSuccess;
    std::vector<cudaEvent_t> done(n, nullptr);
    bool ok = true;
    for (int i : order) {
        if (cudaSetDevice(_deviceIds[i]) != cudaSuccess) {
            ok = false;
            break;
        }
        for (int producer : producers[i]) {
            if (cudaStreamWaitEvent(streams[i], done[producer], 0) != cudaSuccess) {
                ok = false;
                break;
            }
        }
        if (!ok) break;

        auto it = _graphs.find(_deviceIds[i]);
        if (it != _graphs.end() && !it->second->launchAsync(streams[i])) {
            ok = false;
            break;
        }
        if (!consumers[i].empty()) {
            // launchAsync restores the device it found, which is _deviceIds[i] here.
            if (cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventRecord(done[i], streams[i]) != cudaSuccess) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        sd_printf("MultiDeviceGraph::launchAll failed: %s\n", cudaGetErrorString(cudaGetLastError()));
    }

    // Destroying an event whose waits are already enqueued is legal; CUDA releases it once complete.
    for (cudaEvent_t event : done) {
        if (event != nullptr) cudaEventDestroy(event);
    }
    if (restoreDevice) cudaSetDevice(previousDevice);
    // Hygiene sweep before returning to the caller (no single checked call precedes it: the
    // ok==false path already consumed+reported its error above, and the device restore just
    // above is unchecked). Any benign peer-access code is cleared at its own source.
    sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "MultiDeviceGraph::launchAll: exit hygiene clear");
    return ok;
}

bool MultiDeviceGraph::launchSequential(const std::vector<cudaStream_t>& streams) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (streams.size() != _deviceIds.size()) return false;

    for (size_t i = 0; i < _deviceIds.size(); i++) {
        auto it = _graphs.find(_deviceIds[i]);
        if (it != _graphs.end()) {
            if (!it->second->launch(streams[i])) {
                return false;
            }
        }
    }

    return true;
}

GraphState MultiDeviceGraph::getStateForDevice(int deviceId) const {
    std::lock_guard<std::mutex> lock(_mutex);

    auto it = _graphs.find(deviceId);
    if (it == _graphs.end()) return GraphState::EMPTY;
    return it->second->getState();
}

bool MultiDeviceGraph::allReady() const {
    std::lock_guard<std::mutex> lock(_mutex);

    for (auto it = _graphs.begin(); it != _graphs.end(); ++it) {
        if (it->second->getState() != GraphState::INSTANTIATED &&
            it->second->getState() != GraphState::COMPLETED) {
            return false;
        }
    }
    return true;
}

GraphStatistics MultiDeviceGraph::getAggregateStatistics() const {
    std::lock_guard<std::mutex> lock(_mutex);

    GraphStatistics aggregate;
    for (auto it = _graphs.begin(); it != _graphs.end(); ++it) {
        auto stats = it->second->getStatistics();
        aggregate.numKernels += stats.numKernels;
        aggregate.numMemcpyH2D += stats.numMemcpyH2D;
        aggregate.numMemcpyD2H += stats.numMemcpyD2H;
        aggregate.numMemcpyD2D += stats.numMemcpyD2D;
        aggregate.numMemsets += stats.numMemsets;
        aggregate.numEvents += stats.numEvents;
        aggregate.numHostCallbacks += stats.numHostCallbacks;
        aggregate.numChildGraphs += stats.numChildGraphs;
        aggregate.totalMemoryOps += stats.totalMemoryOps;
    }
    return aggregate;
}

}  // namespace cuda
}  // namespace sd

#endif  // SD_CUDA
