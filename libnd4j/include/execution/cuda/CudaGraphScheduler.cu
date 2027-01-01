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
// @author Adam Gibson
//
// CUDA Graph Scheduler Implementation
//

#include <execution/cuda/CudaGraphScheduler.h>

#ifdef SD_CUDA

#include <execution/AffinityManager.h>
#include <execution/ZludaRuntime.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <graph/CaptureStateGuard.h>
#include <helpers/logger.h>


#include <algorithm>
#include <chrono>
#include <mutex>
#include <sstream>

namespace sd {
namespace cuda {

// Thread-local current device (function-local to avoid MSVC C2492 with dllexport)
int& CudaGraphScheduler::currentDeviceRef() {
    static thread_local int _currentDevice = 0;
    return _currentDevice;
}

// CudaGraphHandle implementation moved to CudaGraphHandle.cu for SD_GCC_FUNCTRACE builds
// MultiDeviceGraph implementation moved to MultiDeviceGraph.cu for SD_GCC_FUNCTRACE builds

// ============================================================================
// CudaGraphScheduler Implementation
// ============================================================================

CudaGraphScheduler& CudaGraphScheduler::getInstance() {
    static CudaGraphScheduler* instance = nullptr;
    static std::once_flag initFlag;
    std::call_once(initFlag, []() {
        instance = new CudaGraphScheduler();
    });
    return *instance;
}

CudaGraphScheduler::CudaGraphScheduler() {
    initializeDeviceCapabilities();
}

CudaGraphScheduler::~CudaGraphScheduler() {
    clearCache();
    abortAllCaptures();
}

void CudaGraphScheduler::initializeDeviceCapabilities() {
    int numDevices = 0;
    cudaGetDeviceCount(&numDevices);

    for (int i = 0; i < numDevices; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);

        // CUDA graphs require compute capability 3.0+
        // Graph capture requires CUDA 10.0+
        bool supportsGraphs = (prop.major >= 3);

        // Check for specific graph features (CUDA 11.0+)
        // cudaDevAttrConcurrentManagedAccess can affect graph behavior
        int concurrentManagedAccess = 0;
        cudaDeviceGetAttribute(&concurrentManagedAccess, cudaDevAttrConcurrentManagedAccess, i);

        _deviceGraphSupport[i] = supportsGraphs;

        if (_config.verbose) {
            sd_printf("Device %d (%s): Graph support = %s\n",
                     i, prop.name, supportsGraphs ? "yes" : "no");
        }
    }
}

void CudaGraphScheduler::configure(const CudaGraphConfig& config) {
    std::lock_guard<std::mutex> lock(_mutex);
    _config = config;

    if (_config.verbose) {
        sd_print("CudaGraphScheduler configured:\n");
        sd_printf("  Capture mode: %d", static_cast<int>(_config.captureMode));
        sd_printf("  Execution mode: %d\n", static_cast<int>(_config.executionMode));
        sd_printf("  Graph caching: %s (size: %zu)\n",
                 _config.enableGraphCaching ? "enabled" : "disabled",
                 _config.graphCacheSize);
        sd_printf("  Multi-device: %s\n", _config.enableMultiDevice ? "enabled" : "disabled");
    }
}

bool CudaGraphScheduler::beginCapture(LaunchContext* context) {
    cudaStream_t stream = getStreamForContext(context);
    int deviceId = getDeviceForContext(context);
    return beginCapture(stream, deviceId);
}

bool CudaGraphScheduler::beginCapture(cudaStream_t stream, int deviceId) {
    std::lock_guard<std::mutex> lock(_captureMutex);

    if (_config.captureMode == GraphCaptureMode::DISABLED) {
        return false;
    }

    if (deviceId < 0) {
        deviceId = AffinityManager::currentDeviceId();
    }

    if (!deviceSupportsGraphs(deviceId)) {
        sd_printf("Device %d does not support CUDA graphs\n", deviceId);
        return false;
    }

    // Check if already capturing on this stream
    auto it = _captureStates.find(stream);
    if (it != _captureStates.end() && it->second.isCapturing) {
        sd_printf("Already capturing on stream %p\n", stream);
        return false;
    }

    // Determine capture mode
    cudaStreamCaptureMode mode;
    switch (_config.captureMode) {
        case GraphCaptureMode::GLOBAL:
            mode = cudaStreamCaptureModeGlobal;
            break;
        case GraphCaptureMode::THREAD_LOCAL:
            mode = cudaStreamCaptureModeThreadLocal;
            break;
        case GraphCaptureMode::RELAXED:
            mode = cudaStreamCaptureModeRelaxed;
            break;
        default:
            mode = cudaStreamCaptureModeGlobal;
            break;
    }

    // Set device and begin capture
    int prevDevice;
    cudaGetDevice(&prevDevice);
    if (deviceId != prevDevice) {
        cudaSetDevice(deviceId);
    }

    // The ONE capture begin (claims the stream in the memory pool first; released by endCapture / abortCapture / abortAllCaptures).
    cudaError_t err = sd::graph::CaptureStateGuard::beginStreamCapture(deviceId, stream, mode);

    if (deviceId != prevDevice) {
        cudaSetDevice(prevDevice);
    }

    if (err != cudaSuccess) {
        sd_printf("Failed to begin capture: %s\n", cudaGetErrorString(err));
        return false;
    }

    // Random ops recorded from here on read and advance their generator's device-resident state.
    sd::graph::randomStateCaptureBegin(stream);

    // Record capture state
    CaptureState state;
    state.isCapturing = true;
    state.deviceId = deviceId;
    state.stream = stream;
    state.startTime = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();

    _captureStates[stream] = state;

    if (_config.verbose) {
        sd_printf("Started graph capture on stream %p (device %d)\n", stream, deviceId);
    }

    return true;
}

std::shared_ptr<CudaGraphHandle> CudaGraphScheduler::endCapture(LaunchContext* context) {
    cudaStream_t stream = getStreamForContext(context);
    return endCapture(stream);
}

std::shared_ptr<CudaGraphHandle> CudaGraphScheduler::endCapture(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(_captureMutex);

    auto it = _captureStates.find(stream);
    if (it == _captureStates.end() || !it->second.isCapturing) {
        sd_printf("Not capturing on stream %p\n", stream);
        return nullptr;
    }

    CaptureState& state = it->second;

    // Create graph handle
    auto graph = std::make_shared<CudaGraphHandle>(state.deviceId);

    // Set device and end capture
    int prevDevice;
    cudaGetDevice(&prevDevice);
    if (state.deviceId != prevDevice) {
        cudaSetDevice(state.deviceId);
    }

    cudaGraph_t cudaGraph = nullptr;
    cudaError_t err = cudaStreamEndCapture(stream, &cudaGraph);
    sd::graph::CaptureStateGuard::releaseStreamCapture(state.deviceId, stream);

    if (state.deviceId != prevDevice) {
        cudaSetDevice(prevDevice);
    }

    // Generator device states this capture recorded belong to the returned handle (forgotten
    // when it is destroyed); a failed capture produced no graph that reads them.
    sd::graph::randomStateCaptureEnd(stream, err == cudaSuccess && cudaGraph != nullptr
                                                 ? static_cast<const void*>(graph.get()) : nullptr);

    // Clean up capture state
    state.isCapturing = false;
    _captureStates.erase(it);

    if (err != cudaSuccess || cudaGraph == nullptr) {
        sd_printf("Failed to end capture: %s\n", cudaGetErrorString(err));
        if (cudaGraph != nullptr) cudaGraphDestroy(cudaGraph);
        return nullptr;
    }

    // Instantiate the graph; the handle adopts both below and destroys them (and releases
    // the generator device states keyed to it) when it is destroyed.
    if (state.deviceId != prevDevice) {
        cudaSetDevice(state.deviceId);
    }

    cudaGraphExec_t graphExec = nullptr;
    cudaGraphNode_t errorNode;
    char logBuffer[1024] = {0};

    err = cudaGraphInstantiate(&graphExec, cudaGraph, &errorNode, logBuffer, sizeof(logBuffer));
    sd::zluda::clearGraphInstantiateFenceAfterSuccess(err);

    if (state.deviceId != prevDevice) {
        cudaSetDevice(prevDevice);
    }

    if (err != cudaSuccess) {
        sd_printf("Failed to instantiate graph: %s\n", cudaGetErrorString(err));
        if (strlen(logBuffer) > 0) {
            sd_printf("Log: %s\n", logBuffer);
        }
        cudaGraphDestroy(cudaGraph);
        return nullptr;
    }

    _totalGraphsCreated++;

    if (_config.verbose) {
        double captureTime = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now().time_since_epoch()
        ).count() - state.startTime;
        sd_printf("Captured and instantiated graph on device %d (%.2f ms)\n",
                 state.deviceId, captureTime);
    }

    graph->adoptCaptured(cudaGraph, graphExec);
    return graph;
}

bool CudaGraphScheduler::isCapturing(cudaStream_t stream) const {
    std::lock_guard<std::mutex> lock(_captureMutex);

    auto it = _captureStates.find(stream);
    return it != _captureStates.end() && it->second.isCapturing;
}

bool CudaGraphScheduler::isCapturingOnDevice(int deviceId) const {
    std::lock_guard<std::mutex> lock(_captureMutex);

    for (auto it = _captureStates.begin(); it != _captureStates.end(); ++it) {
        if (it->second.isCapturing && it->second.deviceId == deviceId) {
            return true;
        }
    }
    return false;
}

bool CudaGraphScheduler::isCapturingAny() const {
    std::lock_guard<std::mutex> lock(_captureMutex);

    for (auto it = _captureStates.begin(); it != _captureStates.end(); ++it) {
        if (it->second.isCapturing) {
            return true;
        }
    }
    return false;
}

void CudaGraphScheduler::abortCapture(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(_captureMutex);

    auto it = _captureStates.find(stream);
    if (it != _captureStates.end() && it->second.isCapturing) {
        // End capture and discard the graph
        cudaGraph_t graph = nullptr;
        cudaStreamEndCapture(stream, &graph);
        sd::graph::CaptureStateGuard::releaseStreamCaptureIfEnded(it->second.deviceId, stream);
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        sd::graph::randomStateCaptureAbort(stream);
        _captureStates.erase(it);

        if (_config.verbose) {
            sd_printf("Aborted capture on stream %p\n", stream);
        }
    }
}

void CudaGraphScheduler::abortAllCaptures() {
    std::lock_guard<std::mutex> lock(_captureMutex);

    for (auto it = _captureStates.begin(); it != _captureStates.end(); ++it) {
        if (it->second.isCapturing) {
            cudaGraph_t graph = nullptr;
            cudaStreamEndCapture(it->first, &graph);
            sd::graph::CaptureStateGuard::releaseStreamCaptureIfEnded(it->second.deviceId, it->first);
            if (graph != nullptr) {
                cudaGraphDestroy(graph);
            }
            // Per stream: the registry is keyed by capture, so this is correct from any thread.
            sd::graph::randomStateCaptureAbort(it->first);
        }
    }
    _captureStates.clear();
}

GraphExecutionResult CudaGraphScheduler::execute(
    std::shared_ptr<CudaGraphHandle> graph,
    LaunchContext* context
) {
    GraphExecutionResult result;

    if (!graph || !graph->isValid()) {
        result.success = false;
        result.errorMessage = "Invalid graph handle";
        return result;
    }

    auto startTime = std::chrono::high_resolution_clock::now();

    cudaStream_t stream = getStreamForContext(context);

    // Launch the graph
    bool success = graph->launch(stream);

    auto endTime = std::chrono::high_resolution_clock::now();

    result.success = success;
    result.executeTimeMs = std::chrono::duration<double, std::milli>(endTime - startTime).count();
    result.totalTimeMs = result.executeTimeMs;
    result.stats = graph->getStatistics();
    result.executionCount = 1;

    if (success) {
        result.finalState = GraphState::COMPLETED;
        _totalExecutions++;
        _totalExecutionTimeMs += result.executeTimeMs;
    } else {
        result.finalState = GraphState::ERROR;
        result.errorMessage = "Graph execution failed";
    }

    return result;
}

std::future<GraphExecutionResult> CudaGraphScheduler::executeAsync(
    std::shared_ptr<CudaGraphHandle> graph,
    LaunchContext* context
) {
    return std::async(std::launch::async, [this, graph, context]() {
        return execute(graph, context);
    });
}

std::shared_ptr<CudaGraphHandle> CudaGraphScheduler::getOrCapture(
    const std::string& key,
    std::function<void()> captureFunc,
    LaunchContext* context
) {
    // Check cache first
    auto cached = getCachedGraph(key);
    if (cached) {
        _cacheHits++;
        return cached;
    }

    _cacheMisses++;

    // Capture new graph
    if (!beginCapture(context)) {
        return nullptr;
    }

    captureFunc();

    auto graph = endCapture(context);

    if (graph && _config.enableGraphCaching) {
        cacheGraph(key, graph);
    }

    return graph;
}

void CudaGraphScheduler::cacheGraph(const std::string& key, std::shared_ptr<CudaGraphHandle> graph) {
    std::lock_guard<std::mutex> lock(_cacheMutex);

    // Evict if cache is full
    if (_graphCache.size() >= _config.graphCacheSize) {
        cleanupExpiredCacheEntries();
    }

    auto entry = std::make_unique<GraphCacheEntry>();
    entry->key = key;
    entry->graph = graph;  // Share the pointer
    entry->creationTime = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();
    entry->lastAccessTime = entry->creationTime;

    _graphCache[key] = std::move(entry);
    _cacheAccessOrder.push_front(key);
}

std::shared_ptr<CudaGraphHandle> CudaGraphScheduler::getCachedGraph(const std::string& key) {
    std::lock_guard<std::mutex> lock(_cacheMutex);

    auto it = _graphCache.find(key);
    if (it == _graphCache.end()) {
        return nullptr;
    }

    // Update access time and order
    it->second->lastAccessTime = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();
    it->second->hitCount++;

    // Move to front of access order
    _cacheAccessOrder.remove(key);
    _cacheAccessOrder.push_front(key);

    return it->second->graph;
}

void CudaGraphScheduler::removeCachedGraph(const std::string& key) {
    std::lock_guard<std::mutex> lock(_cacheMutex);

    _graphCache.erase(key);
    _cacheAccessOrder.remove(key);
}

void CudaGraphScheduler::clearCache() {
    std::lock_guard<std::mutex> lock(_cacheMutex);

    _graphCache.clear();
    _cacheAccessOrder.clear();
}

size_t CudaGraphScheduler::getCacheSize() const {
    std::lock_guard<std::mutex> lock(_cacheMutex);
    return _graphCache.size();
}

void CudaGraphScheduler::cleanupExpiredCacheEntries() {
    // LRU eviction - remove oldest entries until under limit
    while (_graphCache.size() >= _config.graphCacheSize && !_cacheAccessOrder.empty()) {
        std::string oldest = _cacheAccessOrder.back();
        _cacheAccessOrder.pop_back();
        _graphCache.erase(oldest);
    }
}

int CudaGraphScheduler::createPipeline(
    int numStages,
    std::function<void(int stage)> captureFunc,
    LaunchContext* context
) {
    std::lock_guard<std::mutex> lock(_mutex);

    int pipelineId = _nextPipelineId++;

    Pipeline pipeline;
    pipeline.stages.resize(numStages);
    pipeline.events.resize(numStages);

    for (int i = 0; i < numStages; i++) {
        if (!beginCapture(context)) {
            return -1;
        }

        captureFunc(i);

        pipeline.stages[i] = endCapture(context);

        cudaEventCreate(&pipeline.events[i]);
    }

    pipeline.isActive = true;
    _pipelines[pipelineId] = std::move(pipeline);

    return pipelineId;
}

bool CudaGraphScheduler::executePipelineStage(int pipelineId, int stage) {
    std::lock_guard<std::mutex> lock(_mutex);

    auto it = _pipelines.find(pipelineId);
    if (it == _pipelines.end()) return false;

    Pipeline& pipeline = it->second;
    if (stage < 0 || stage >= static_cast<int>(pipeline.stages.size())) {
        return false;
    }

    auto result = execute(pipeline.stages[stage]);
    return result.success;
}

void CudaGraphScheduler::syncPipeline(int pipelineId) {
    std::lock_guard<std::mutex> lock(_mutex);

    auto it = _pipelines.find(pipelineId);
    if (it == _pipelines.end()) return;

    for (auto& event : it->second.events) {
        cudaStreamWaitEvent(nullptr, event, 0);
    }
}

void CudaGraphScheduler::destroyPipeline(int pipelineId) {
    std::lock_guard<std::mutex> lock(_mutex);

    auto it = _pipelines.find(pipelineId);
    if (it == _pipelines.end()) return;

    for (auto& event : it->second.events) {
        cudaEventDestroy(event);
    }

    _pipelines.erase(it);
}

void CudaGraphScheduler::setCurrentDevice(int deviceId) {
    currentDeviceRef() = deviceId;
}

int CudaGraphScheduler::getCurrentDevice() const {
    return currentDeviceRef();
}

bool CudaGraphScheduler::deviceSupportsGraphs(int deviceId) const {
    auto it = _deviceGraphSupport.find(deviceId);
    return it != _deviceGraphSupport.end() && it->second;
}

std::vector<int> CudaGraphScheduler::getGraphCapableDevices() const {
    std::vector<int> devices;
    for (auto it = _deviceGraphSupport.begin(); it != _deviceGraphSupport.end(); ++it) {
        if (it->second) {
            devices.push_back(it->first);
        }
    }
    return devices;
}

double CudaGraphScheduler::getAverageExecutionTimeMs() const {
    size_t executions = _totalExecutions.load();
    if (executions == 0) return 0.0;
    return _totalExecutionTimeMs / static_cast<double>(executions);
}

void CudaGraphScheduler::printStats() const {
    sd_print("=== CUDA Graph Scheduler Statistics ===\n");
    sd_printf("Total graphs created: %zu", _totalGraphsCreated.load());
    sd_printf("Total executions: %zu", _totalExecutions.load());
    sd_printf("Average execution time: %.2f ms", getAverageExecutionTimeMs());
    sd_printf("Cache hits: %zu", _cacheHits.load());
    sd_printf("Cache misses: %zu", _cacheMisses.load());
    sd_printf("Cache size: %zu / %zu", getCacheSize(), _config.graphCacheSize);
    sd_printf("Active pipelines: %zu", _pipelines.size());
    sd_print("Graph-capable devices: ");
    for (int d : getGraphCapableDevices()) {
        sd_printf("%d ", d);
    }
    sd_print("\n");
}

void CudaGraphScheduler::resetStats() {
    _totalGraphsCreated = 0;
    _totalExecutions = 0;
    _totalExecutionTimeMs = 0.0;
    _cacheHits = 0;
    _cacheMisses = 0;
}

cudaStream_t CudaGraphScheduler::getStreamForContext(LaunchContext* context) {
    if (context == nullptr) {
        context = LaunchContext::defaultContext();
    }
    return *context->getCudaStream();
}

int CudaGraphScheduler::getDeviceForContext(LaunchContext* context) {
    if (context == nullptr) {
        return AffinityManager::currentDeviceId();
    }
    return context->getDeviceID();
}

void CudaGraphScheduler::recordOpBegin(const std::string& opName, graph::Context* context) {
    // Record operation start for potential graph capture
    if (_config.verbose) {
        sd_printf("Op begin: %s\n", opName.c_str());
    }
}

void CudaGraphScheduler::recordOpEnd(const std::string& opName, graph::Context* context) {
    // Record operation end
    if (_config.verbose) {
        sd_printf("Op end: %s\n", opName.c_str());
    }
}

bool CudaGraphScheduler::shouldCaptureOp(const std::string& opName) const {
    return _config.captureMode != GraphCaptureMode::DISABLED;
}

// ============================================================================
// CudaGraphCaptureScope Implementation
// ============================================================================

CudaGraphCaptureScope::CudaGraphCaptureScope(LaunchContext* context)
    : _context(context),
      _deviceId(context ? context->getDeviceID() : AffinityManager::currentDeviceId()) {

    if (context) {
        _stream = *context->getCudaStream();
    } else {
        _stream = *LaunchContext::defaultContext()->getCudaStream();
    }

    _captureStarted = CudaGraphScheduler::getInstance().beginCapture(_stream, _deviceId);
}

CudaGraphCaptureScope::CudaGraphCaptureScope(cudaStream_t stream, int deviceId)
    : _context(nullptr), _stream(stream), _deviceId(deviceId) {

    _captureStarted = CudaGraphScheduler::getInstance().beginCapture(_stream, _deviceId);
}

CudaGraphCaptureScope::~CudaGraphCaptureScope() {
    if (_captureStarted && !_aborted && !_graph) {
        _graph = CudaGraphScheduler::getInstance().endCapture(_stream);
    }
}

std::shared_ptr<CudaGraphHandle> CudaGraphCaptureScope::getGraph() {
    if (!_graph && _captureStarted && !_aborted) {
        _graph = CudaGraphScheduler::getInstance().endCapture(_stream);
    }
    return _graph;
}

void CudaGraphCaptureScope::abort() {
    if (_captureStarted && !_aborted) {
        CudaGraphScheduler::getInstance().abortCapture(_stream);
        _aborted = true;
    }
}

}  // namespace cuda
}  // namespace sd

#endif  // SD_CUDA
