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
// Contains: CudaGraphHandle class implementation
//

#include <execution/cuda/CudaGraphScheduler.h>
#include <cuda.h>

#ifdef SD_CUDA

#include <cuda.h>
#include <execution/AffinityManager.h>
#include <execution/ZludaRuntime.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <graph/CaptureStateGuard.h>
#include <helpers/DebugHelper.h>
#include <helpers/logger.h>

#include <system/env_functions.h>

namespace sd {
namespace graph {
thread_local cudaStream_t tl_dspVerifiedNonCapturingStream = nullptr;
thread_local bool tl_dspVerifiedNonCapturingScopeActive = false;
}  // namespace graph
}  // namespace sd
#include <graph/DspDiagnostics.h>

#include <chrono>
#include <algorithm>
#include <sstream>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <exception>
#include <utility>
#if !defined(_MSC_VER)
#if !defined(_MSC_VER)
#include <cxxabi.h>  // For __cxa_demangle (kernel name demangling)
#endif
#endif

namespace sd {
namespace cuda {

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
template <typename Function>
static Function resolveDriverNameQuery(const char* symbol, int version) {
    void* address = nullptr;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    if (cuGetProcAddress(symbol, &address, version, CU_GET_PROC_ADDRESS_DEFAULT, &status) != CUDA_SUCCESS ||
        status != CU_GET_PROC_ADDRESS_SUCCESS) return nullptr;
    return reinterpret_cast<Function>(address);
}
#endif

static cudaError_t getGraphEdgesCompat(cudaGraph_t graph, cudaGraphNode_t* from,
                                       cudaGraphNode_t* to, size_t* numEdges) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    // CUDA 13 added edge metadata before numEdges. This caller only needs the
    // dependency endpoints, so request no metadata and preserve the old contract.
    return cudaGraphGetEdges(graph, from, to, nullptr, numEdges);
#else
    return cudaGraphGetEdges(graph, from, to, numEdges);
#endif
}

// ============================================================================
// CudaGraphHandle Implementation
// ============================================================================

CudaGraphHandle::CudaGraphHandle() : _deviceId(AffinityManager::currentDeviceId()) {}

CudaGraphHandle::CudaGraphHandle(int deviceId) : _deviceId(deviceId) {}

CudaGraphHandle::~CudaGraphHandle() {
    cleanup();
}

CudaGraphHandle::CudaGraphHandle(CudaGraphHandle&& other) noexcept
    : _graph(other._graph),
      _graphExec(other._graphExec),
      _state(other._state),
      _deviceId(other._deviceId),
      _stats(other._stats),
      _launchCompletion(other._launchCompletion),
      _launchPending(other._launchPending),
      _claimedStream(other._claimedStream),
      _captureClaimed(other._captureClaimed),
      _capturedHostPtrs(std::move(other._capturedHostPtrs)) {
    other._claimedStream = nullptr;
    other._captureClaimed = false;
    other._launchCompletion = nullptr;
    other._launchPending = false;
    other._capturedHostPtrs.clear();
    other._graph = nullptr;
    other._graphExec = nullptr;
    other._state = GraphState::EMPTY;
    // Generator device states the moved graph reads now belong to this handle.
    sd::graph::randomStateMoveGraph(&other, this);
}

CudaGraphHandle& CudaGraphHandle::operator=(CudaGraphHandle&& other) noexcept {
    if (this != &other) {
        cleanup();
        _graph = other._graph;
        _graphExec = other._graphExec;
        _state = other._state;
        _deviceId = other._deviceId;
        _stats = other._stats;
        _launchCompletion = other._launchCompletion;
        _launchPending = other._launchPending;
        _claimedStream = other._claimedStream;
        _captureClaimed = other._captureClaimed;
        other._claimedStream = nullptr;
        other._captureClaimed = false;
        _capturedHostPtrs = std::move(other._capturedHostPtrs);
        other._launchCompletion = nullptr;
        other._launchPending = false;
        other._capturedHostPtrs.clear();
        other._graph = nullptr;
        other._graphExec = nullptr;
        other._state = GraphState::EMPTY;
        sd::graph::randomStateMoveGraph(&other, this);
    }
    return *this;
}

namespace {

void requireGraphLifetime(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

// Lifetime boundaries may run on a different device/thread than capture.
struct GraphLifetimeDevice {
    int previous = -1;
    explicit GraphLifetimeDevice(int device) {
        requireGraphLifetime(cudaGetDevice(&previous), "CUDA graph lifetime device query");
        if (previous != device)
            requireGraphLifetime(cudaSetDevice(device), "CUDA graph lifetime device selection");
    }
    ~GraphLifetimeDevice() { if (previous >= 0) cudaSetDevice(previous); }
};

}  // namespace

void CudaGraphHandle::awaitLaunches() {
    if (!_launchPending) return;
    // Never inferred from graph destruction, the preparation stream, a random
    // generator's optional event, or a caller-supplied completion event.
    requireGraphLifetime(cudaEventSynchronize(_launchCompletion), "CUDA graph retirement completion");
    _launchPending = false;
}

cudaError_t CudaGraphHandle::launchTracked(cudaStream_t stream) {
    // A nested launch is captured work, not an executing submission. Its outer
    // graph owns completion; all current native-plan delivery launches are real.
    // TLS also covers between-group preparation: only actual stream capture
    // means this launch records nodes instead of executing them.
    const bool capturing =
        (sd::graph::tl_dspVerifiedNonCapturingStream != nullptr &&
         stream == sd::graph::tl_dspVerifiedNonCapturingStream &&
         !DebugHelper::inCaptureRegion())
            ? false
            : DebugHelper::streamIsBeingCaptured(&stream);
    if (!capturing && _launchCompletion == nullptr) {
        // Allocate on the graph's device even if this first submission comes
        // from a caller whose current device differs from its launch stream.
        // Subsequent fast replays reuse the event without a device query.
        GraphLifetimeDevice device(_deviceId);
        requireGraphLifetime(cudaEventCreateWithFlags(&_launchCompletion, cudaEventDisableTiming),
                             "CUDA graph completion allocation");
    }
    const bool recordDeviceTiming = !capturing && DSP_DIAG_ENABLED(TIMING);
    if (recordDeviceTiming) {
        if (_timingStartEvent == nullptr || _timingEndEvent == nullptr) {
            GraphLifetimeDevice device(_deviceId);
            if (_timingStartEvent == nullptr) cudaEventCreate(&_timingStartEvent);
            if (_timingEndEvent == nullptr) cudaEventCreate(&_timingEndEvent);
        } else if (_timingSamplePending && cudaEventQuery(_timingEndEvent) == cudaSuccess) {
            float elapsedMs = 0.0f;
            if (cudaEventElapsedTime(&elapsedMs, _timingStartEvent, _timingEndEvent) == cudaSuccess) {
                _lastReplayDeviceMs = static_cast<double>(elapsedMs);
                _cumulativeReplayDeviceMs += _lastReplayDeviceMs;
                ++_timedReplayCount;
                DSP_DIAG_DEV(TIMING, _deviceId,
                             "GRAPH_REPLAY_DEVICE_TIMING graphExec=%p lastMs=%.3f avgMs=%.3f count=%llu",
                             (void*)_graphExec, _lastReplayDeviceMs,
                             _cumulativeReplayDeviceMs / static_cast<double>(_timedReplayCount),
                             (unsigned long long)_timedReplayCount);
            }
            _timingSamplePending = false;
        }
        if (_timingStartEvent != nullptr && !_timingSamplePending) {
            cudaEventRecord(_timingStartEvent, stream);
        }
    }
    cudaError_t status = cudaGraphLaunch(_graphExec, stream);
    if (status != cudaSuccess || capturing) return status;
    if (recordDeviceTiming && _timingEndEvent != nullptr && !_timingSamplePending) {
        if (cudaEventRecord(_timingEndEvent, stream) == cudaSuccess) {
            _timingSamplePending = true;
        }
    }
    _launchPending = true;
    const cudaError_t recorded = cudaEventRecord(_launchCompletion, stream);
    if (recorded != cudaSuccess) {
        // The launch succeeded, so failure to publish its completion cannot be
        // treated as a failed/unsubmitted launch or retried. Drain this precise
        // stream on the exceptional path before propagating the recording error.
        const cudaError_t drained = cudaStreamSynchronize(stream);
        if (drained != cudaSuccess) {
            DSP_DIAG_DEV(EXECUTE, _deviceId, "CUDA graph completion publication/drain failed: %s / %s",
                         cudaGetErrorString(recorded), cudaGetErrorString(drained));
            // No valid completion token exists. Do not unwind into resource
            // teardown and mistake an older event generation for this launch.
            std::terminate();
        }
        _launchPending = false;
        requireGraphLifetime(recorded, "CUDA graph completion publication");
    }
    return status;
}

cudaError_t CudaGraphHandle::launchForReplay(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_graphExec == nullptr ||
        (_state != GraphState::INSTANTIATED && _state != GraphState::COMPLETED))
        return cudaErrorInvalidResourceHandle;
    sd::graph::randomStateFlushForLaunch(this, stream);
    const cudaError_t status = launchTracked(stream);
    if (status == cudaSuccess) sd::graph::randomStateLaunched(this, stream);
    return status;
}

void CudaGraphHandle::retire() { cleanup(); }

void CudaGraphHandle::cleanup() {
    std::lock_guard<std::mutex> lock(_mutex);
    // A capture that was ended outside this handle (the abort path terminates the in-flight capture on the stream) leaves its claim
    // here: release it once the stream is provably not capturing. A stream still capturing keeps the claim (reported, never dropped).
    if (_captureClaimed &&
        sd::graph::CaptureStateGuard::releaseStreamCaptureIfEnded(_deviceId, _claimedStream)) {
        _captureClaimed = false;
        _claimedStream = nullptr;
    }
    if (_graph == nullptr && _graphExec == nullptr && _launchCompletion == nullptr &&
        _capturedHostPtrs.empty()) {
        sd::graph::randomStateForgetGraph(this);
        _state = GraphState::EMPTY;
        return;
    }
    GraphLifetimeDevice device(_deviceId);
    awaitLaunches();

    if (_graphExec != nullptr) {
        // Destroy-site log: a replay that SIGSEGVs inside cudaGraphLaunch means the
        // exec was destroyed between launches — this line names the killer by
        // pointer match against the replay log.
        DSP_DIAG_DEV(EXECUTE, _deviceId,
                     "CudaGraphHandle::cleanup DESTROY graphExec=%p this=%p state=%d",
                     (void*)_graphExec, (void*)this, (int)_state);
        requireGraphLifetime(cudaGraphExecDestroy(_graphExec), "CUDA graph executable destruction");
        _graphExec = nullptr;
    }

    if (_graph != nullptr) {
        requireGraphLifetime(cudaGraphDestroy(_graph), "CUDA graph destruction");
        _graph = nullptr;
    }

    if (_launchCompletion != nullptr) {
        requireGraphLifetime(cudaEventDestroy(_launchCompletion), "CUDA graph completion destruction");
        _launchCompletion = nullptr;
    }

    if (_timingStartEvent != nullptr) {
        cudaEventDestroy(_timingStartEvent);
        _timingStartEvent = nullptr;
    }
    if (_timingEndEvent != nullptr) {
        cudaEventDestroy(_timingEndEvent);
        _timingEndEvent = nullptr;
    }
    _timingSamplePending = false;

    // Free pinned host buffers that were used for H2D copies during capture.
    // These persist for graph lifetime so replay can read from them.
    for (auto* ptr : _capturedHostPtrs) {
        if (ptr != nullptr) cudaFreeHost(ptr);
    }
    _capturedHostPtrs.clear();

    // No graph of this handle reads a generator device state any more.
    sd::graph::randomStateForgetGraph(this);

    _state = GraphState::EMPTY;
}

bool CudaGraphHandle::beginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) {
    sd::graph::tl_dspVerifiedNonCapturingStream = nullptr;
    std::lock_guard<std::mutex> lock(_mutex);

    if (_state == GraphState::CAPTURING) {
        sd_print("CudaGraphHandle::beginCapture - Already capturing\n");
        return false;
    }

    // Set device
    int prevDevice;
    cudaGetDevice(&prevDevice);
    if (_deviceId != prevDevice) {
        cudaSetDevice(_deviceId);
    }

    // A new capture starts a new attempt: earlier failures must not be
    // reported as this attempt's cause.
    _lastCaptureError = 0;
    _lastInstantiateError = 0;

    // A claim left by an earlier capture of this handle whose end never ran here (externally terminated): release it now, when the
    // stream is provably not capturing, so the new claim is not a nested one.
    if (_captureClaimed && sd::graph::CaptureStateGuard::releaseStreamCaptureIfEnded(_deviceId, _claimedStream)) {
        _captureClaimed = false;
        _claimedStream = nullptr;
    }

    // The ONE capture begin (claims the stream in the pool first).
    cudaError_t err = sd::graph::CaptureStateGuard::beginStreamCapture(_deviceId, stream, mode);

    // Restore device
    if (_deviceId != prevDevice) {
        cudaSetDevice(prevDevice);
    }

    if (err != cudaSuccess) {
        sd_printf("CudaGraphHandle::beginCapture failed: %s\n", cudaGetErrorString(err));
        _lastCaptureError = static_cast<int>(err);
        _state = GraphState::ERROR;
        return false;
    }

    _claimedStream = stream;
    _captureClaimed = true;
    _state = GraphState::CAPTURING;
    // Random ops recorded from here on read and advance their generator's device-resident state.
    sd::graph::randomStateCaptureBegin(stream);
    _captureStartTimeMs = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();
    return true;
}

bool CudaGraphHandle::endCapture(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_state != GraphState::CAPTURING) {
        if (_state == GraphState::CAPTURED || _state == GraphState::INSTANTIATED ||
            _state == GraphState::EMPTY) {
            // Benign: endCapture called on a handle that already completed capture
            // (composite replay cleanup, abort paths). Not an error — return false.
            return false;
        }
        // ERROR or EXECUTING state — a real lifecycle bug. Throw with stack trace.
        std::string errMsg = "CudaGraphHandle::endCapture — NOT currently capturing (state=" +
            std::to_string(static_cast<int>(_state)) +
            "). Likely cause: capture workspace OOM aborted capture mid-stream. "
            "Increase capture workspace: -Dnd4j.dsp.captureWorkspaceMb=512";
        THROW_EXCEPTION(errMsg.c_str());
    }

    // Set device
    int prevDevice;
    cudaGetDevice(&prevDevice);
    if (_deviceId != prevDevice) {
        cudaSetDevice(_deviceId);
    }

    cudaError_t err = cudaStreamEndCapture(stream, &_graph);

    // The capture ended (successfully or not): the stream leaves the pool's capture claim.
    if (_captureClaimed) {
        sd::graph::CaptureStateGuard::releaseStreamCapture(_deviceId, _claimedStream);
        _captureClaimed = false;
        _claimedStream = nullptr;
    }

    // Restore device
    if (_deviceId != prevDevice) {
        cudaSetDevice(prevDevice);
    }

    // Tie the generator device states this capture recorded to this handle: its launches
    // flush host reseeds into them first. A failed capture produced no graph that reads them.
    sd::graph::randomStateCaptureEnd(stream, err == cudaSuccess && _graph != nullptr ? this : nullptr);

    if (err != cudaSuccess) {
        sd_printf("CudaGraphHandle::endCapture failed: %s\n", cudaGetErrorString(err));
        // Clear sticky CUDA error state so subsequent operations aren't affected
        sd::DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::endCapture failed");
        _lastCaptureError = static_cast<int>(err);
        _state = GraphState::ERROR;
        return false;
    }

    if (_graph == nullptr) {
        sd_print("CudaGraphHandle::endCapture - Capture failed (null graph)\n");
        // cudaStreamEndCapture reported success but produced no graph: the
        // captured sequence is unusable, which is what "invalidated" means.
        _lastCaptureError = static_cast<int>(cudaErrorStreamCaptureInvalidated);
        _state = GraphState::ERROR;
        return false;
    }

    _captureEndTimeMs = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();
    _state = GraphState::CAPTURED;
    updateStatistics();
    return true;
}

bool CudaGraphHandle::instantiate() {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_state != GraphState::CAPTURED) {
        sd_print("CudaGraphHandle::instantiate - Graph not captured\n");
        return false;
    }

    double startTime = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();

    // Set device
    int prevDevice;
    cudaGetDevice(&prevDevice);
    if (_deviceId != prevDevice) {
        cudaSetDevice(_deviceId);
    }

    // Use non-deprecated cudaGraphInstantiateWithFlags (CUDA 12.0+).
    // AutoFreeOnLaunch ensures cudaMallocAsync nodes captured in the graph release
    // their memory between launches. Without this, each cudaGraphLaunch accumulates
    // ~256 MB of unreleased internal allocations, causing OOM after ~100 steps.
    // Default ON — can be disabled via ND4J_TRITON_GRAPH_AUTOFREE=false env var.
    unsigned long long instantiateFlags = cudaGraphInstantiateFlagAutoFreeOnLaunch;
    cudaError_t err = cudaGraphInstantiateWithFlags(&_graphExec, _graph, instantiateFlags);
    sd::zluda::clearGraphInstantiateFenceAfterSuccess(err);

    // Store the error code for the caller to inspect (OOM detection)
    _lastInstantiateError = static_cast<int>(err);
    _lastInstantiateInPlaceUpdate = false;

    // Restore device
    if (_deviceId != prevDevice) {
        cudaSetDevice(prevDevice);
    }

    if (err != cudaSuccess) {
        sd_printf("CudaGraphHandle::instantiate failed: %s (err=%d)\n",
                  cudaGetErrorString(err), (int)err);
        // Try to get more info from graph validation
        size_t numNodes = 0;
        cudaGraphGetNodes(_graph, nullptr, &numNodes);
        sd_printf("  Graph has %zu nodes, deviceId=%d\n", numNodes, _deviceId);
        // Clear sticky CUDA error state
        sd::DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::instantiate failed");
        // Destroy the captured graph immediately — it consumes GPU memory even
        // without a successful instantiation. Keeping it alive leaks GPU memory
        // proportional to the number of nodes and their associated resources.
        if (_graph != nullptr) {
            cudaGraphDestroy(_graph);
            _graph = nullptr;
        }
        _state = GraphState::ERROR;
        return false;
    }

    double endTime = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();
    _instantiateTimeMs = endTime - startTime;

    // Launch cost follows the node mix, not just the count: summarize it.
    if (DSP_DIAG_ENABLED(GRAPH_REPLAY)) {
        size_t numNodes = 0;
        cudaGraphGetNodes(_graph, nullptr, &numNodes);
        std::vector<cudaGraphNode_t> nodes(numNodes);
        if (numNodes > 0) cudaGraphGetNodes(_graph, nodes.data(), &numNodes);
        size_t counts[32] = {};
        std::vector<CUfunction> functions;
        std::vector<CUmodule> modules;
        for (auto node : nodes) {
            cudaGraphNodeType type;
            if (cudaGraphNodeGetType(node, &type) != cudaSuccess) continue;
            counts[static_cast<int>(type) & 31]++;
            if (type != cudaGraphNodeTypeKernel) continue;
            CUDA_KERNEL_NODE_PARAMS params;
            memset(&params, 0, sizeof(params));
            if (cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &params) != CUDA_SUCCESS
                    || params.func == nullptr) {
                continue;
            }
            functions.push_back(params.func);
            CUmodule module = nullptr;
            if (cuFuncGetModule(&module, params.func) == CUDA_SUCCESS) modules.push_back(module);
        }
        // Hygiene sweep (DSP_DIAG-only diagnostics dump; no single checked call precedes it --
        // cudaGraphGetNodes above is unchecked and per-node cudaGraphNodeGetType failures are
        // individually skipped via continue, not reported).
        sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "CudaGraphHandle::instantiate: node-scan hygiene clear");
        std::sort(functions.begin(), functions.end());
        std::sort(modules.begin(), modules.end());
        DSP_DIAG_DEV(GRAPH_REPLAY, _deviceId,
                     "GRAPH_NODES total=%zu kernel=%zu memcpy=%zu memset=%zu host=%zu child=%zu empty=%zu "
                     "eventRecord=%zu eventWait=%zu memAlloc=%zu memFree=%zu distinctFunctions=%zu "
                     "distinctModules=%zu instantiateMs=%.1f",
                     numNodes, counts[cudaGraphNodeTypeKernel], counts[cudaGraphNodeTypeMemcpy],
                     counts[cudaGraphNodeTypeMemset], counts[cudaGraphNodeTypeHost],
                     counts[cudaGraphNodeTypeGraph], counts[cudaGraphNodeTypeEmpty],
                     counts[cudaGraphNodeTypeEventRecord], counts[cudaGraphNodeTypeWaitEvent],
                     counts[cudaGraphNodeTypeMemAlloc], counts[cudaGraphNodeTypeMemFree],
                     static_cast<size_t>(std::unique(functions.begin(), functions.end()) - functions.begin()),
                     static_cast<size_t>(std::unique(modules.begin(), modules.end()) - modules.begin()),
                     _instantiateTimeMs);
    }

    _state = GraphState::INSTANTIATED;
    return true;
}

void CudaGraphHandle::adoptCaptured(cudaGraph_t graph, cudaGraphExec_t graphExec) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_state != GraphState::EMPTY || _graph != nullptr || _graphExec != nullptr) {
        THROW_EXCEPTION("CudaGraphHandle::adoptCaptured: the handle already owns a graph");
    }
    if (graph == nullptr || graphExec == nullptr) {
        THROW_EXCEPTION("CudaGraphHandle::adoptCaptured: graph and graph exec are required");
    }
    _graph = graph;
    _graphExec = graphExec;
    _state = GraphState::INSTANTIATED;
    updateStatistics();
}

bool CudaGraphHandle::reInstantiate() {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_graph == nullptr) {
        sd_print("CudaGraphHandle::reInstantiate - No graph to instantiate from\n");
        return false;
    }

    // A new exec has a separate CUDA serialization domain. Retire the old
    // domain before reusing the bounded completion event for the new one.
    GraphLifetimeDevice lifetimeDevice(_deviceId);
    awaitLaunches();
    // Destroy old exec
    if (_graphExec != nullptr) {
        DSP_DIAG_DEV(EXECUTE, _deviceId,
                     "CudaGraphHandle::reInstantiate DESTROY old graphExec=%p this=%p",
                     (void*)_graphExec, (void*)this);
        requireGraphLifetime(cudaGraphExecDestroy(_graphExec), "CUDA graph executable destruction");
        _graphExec = nullptr;
    }

    // Set device
    int prevDevice;
    cudaGetDevice(&prevDevice);
    if (_deviceId != prevDevice) {
        cudaSetDevice(_deviceId);
    }

    // Re-create exec from the same captured graph
    unsigned long long instantiateFlags = sd::env_tritonGraphAutoFree()
        ? cudaGraphInstantiateFlagAutoFreeOnLaunch : 0;
    cudaError_t err = cudaGraphInstantiateWithFlags(&_graphExec, _graph, instantiateFlags);
    sd::zluda::clearGraphInstantiateFenceAfterSuccess(err);

    if (_deviceId != prevDevice) {
        cudaSetDevice(prevDevice);
    }

    if (err != cudaSuccess) {
        sd_printf("CudaGraphHandle::reInstantiate failed: %s (err=%d)\n",
                  cudaGetErrorString(err), (int)err);
        // Clear sticky CUDA error state
        sd::DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::reInstantiate failed");
        // Destroy the captured graph — no point keeping it if instantiation failed,
        // and it holds GPU memory.
        if (_graph != nullptr) {
            cudaGraphDestroy(_graph);
            _graph = nullptr;
        }
        _state = GraphState::ERROR;
        return false;
    }

    _state = GraphState::INSTANTIATED;
    return true;
}

bool CudaGraphHandle::updateFromGraph() {
    std::unique_lock<std::mutex> lock(_mutex);

    if (_graphExec == nullptr || _graph == nullptr) {
        return false;
    }

    GraphLifetimeDevice lifetimeDevice(_deviceId);
    awaitLaunches();

    cudaGraphExecUpdateResult updateResult = cudaGraphExecUpdateError;
    cudaGraphNode_t errorNode = nullptr;

    cudaError_t err = cudaGraphExecUpdate(_graphExec, _graph, &errorNode, &updateResult);

    if (err != cudaSuccess || updateResult != cudaGraphExecUpdateSuccess) {
        sd_print("CudaGraphHandle::updateFromGraph failed, need to re-instantiate\n");
        // cudaGraphExecUpdate failure is tolerated here (fall through to a full
        // re-instantiate), so the error it left pending must be drained at this
        // site before any unrelated CUDA call inherits it.
        DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::updateFromGraph: cudaGraphExecUpdate failed");
        _lastInstantiateInPlaceUpdate = false;
        lock.unlock();
        return reInstantiate();
    }

    _lastInstantiateError = static_cast<int>(cudaSuccess);
    _lastInstantiateInPlaceUpdate = true;
    return true;
}

bool CudaGraphHandle::instantiateOrUpdateFrom(CudaGraphHandle* priorHandle) {
    if (priorHandle == nullptr || priorHandle == this) {
        return instantiate();
    }

    cudaGraphExec_t priorExec = nullptr;
    {
        std::lock_guard<std::mutex> priorLock(priorHandle->_mutex);
        if (priorHandle->_deviceId == _deviceId && priorHandle->_graphExec != nullptr) {
            GraphLifetimeDevice lifetimeDevice(_deviceId);
            priorHandle->awaitLaunches();
            priorExec = priorHandle->_graphExec;
            priorHandle->_graphExec = nullptr;
            if (priorHandle->_state == GraphState::INSTANTIATED ||
                priorHandle->_state == GraphState::COMPLETED) {
                priorHandle->_state = (priorHandle->_graph != nullptr)
                    ? GraphState::CAPTURED
                    : GraphState::EMPTY;
            }
        }
    }

    if (priorExec == nullptr) {
        return instantiate();
    }

    bool updatedInPlace = false;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        if (_graph == nullptr || _state != GraphState::CAPTURED) {
            GraphLifetimeDevice lifetimeDevice(_deviceId);
            cudaError_t destroyErr = cudaGraphExecDestroy(priorExec);
            if (destroyErr != cudaSuccess) {
                DebugHelper::clearExpectedCudaError(
                    destroyErr, "CudaGraphHandle::instantiateOrUpdateFrom: destroy unused priorExec");
            }
            priorExec = nullptr;
        } else {
            double startTime = std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now().time_since_epoch()).count();
            GraphLifetimeDevice lifetimeDevice(_deviceId);
            cudaGraphExecUpdateResult updateResult = cudaGraphExecUpdateError;
            cudaGraphNode_t errorNode = nullptr;
            cudaError_t err = cudaGraphExecUpdate(priorExec, _graph, &errorNode, &updateResult);
            if (err == cudaSuccess && updateResult == cudaGraphExecUpdateSuccess) {
                _graphExec = priorExec;
                priorExec = nullptr;
                _state = GraphState::INSTANTIATED;
                _lastInstantiateError = static_cast<int>(cudaSuccess);
                _lastInstantiateInPlaceUpdate = true;
                double endTime = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now().time_since_epoch()).count();
                _instantiateTimeMs = endTime - startTime;
                DSP_DIAG_DEV(GRAPH_REPLAY, _deviceId,
                             "GRAPH_EXEC_UPDATE_HIT graphExec=%p updateMs=%.2f",
                             (void*)_graphExec, _instantiateTimeMs);
                updatedInPlace = true;
            } else {
                DSP_DIAG_DEV(GRAPH_REPLAY, _deviceId,
                             "GRAPH_EXEC_UPDATE_MISS err=%d (%s) updateResult=%d -> falling back to instantiate()",
                             (int)err, cudaGetErrorString(err), (int)updateResult);
                DebugHelper::clearExpectedCudaError(
                    err, "CudaGraphHandle::instantiateOrUpdateFrom: cudaGraphExecUpdate mismatch");
                cudaError_t destroyErr = cudaGraphExecDestroy(priorExec);
                if (destroyErr != cudaSuccess) {
                    DebugHelper::clearExpectedCudaError(
                        destroyErr, "CudaGraphHandle::instantiateOrUpdateFrom: destroy mismatched priorExec");
                }
                priorExec = nullptr;
                _lastInstantiateInPlaceUpdate = false;
            }
        }
    }

    if (updatedInPlace) {
        return true;
    }
    return instantiate();
}

bool CudaGraphHandle::upload(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_graphExec == nullptr || _state != GraphState::INSTANTIATED) {
        return false;
    }
    if (DebugHelper::streamIsBeingCaptured(&stream)) {
        return false;
    }
    GraphLifetimeDevice lifetimeDevice(_deviceId);
    cudaError_t err = cudaGraphUpload(_graphExec, stream);
    if (err == cudaSuccess) {
        DSP_DIAG_DEV(GRAPH_REPLAY, _deviceId,
                     "GRAPH_UPLOAD_OK graphExec=%p stream=%p",
                     (void*)_graphExec, (void*)stream);
        return true;
    }
    if (err == cudaErrorNotSupported) {
        // Upload is a latency hint; ZLUDA and older runtimes may not implement it.
        DebugHelper::clearExpectedCudaError(
            err, "CudaGraphHandle::upload: cudaGraphUpload unsupported on runtime");
        return true;
    }
    DSP_DIAG_DEV(GRAPH_REPLAY, _deviceId,
                 "GRAPH_UPLOAD_FAILED graphExec=%p err=%d (%s)",
                 (void*)_graphExec, (int)err, cudaGetErrorString(err));
    DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::upload failed");
    return false;
}

bool CudaGraphHandle::updateKernelNodeParams(cudaGraphNode_t node, const cudaKernelNodeParams& params) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_graphExec == nullptr || node == nullptr || _state != GraphState::INSTANTIATED) {
        return false;
    }
    GraphLifetimeDevice lifetimeDevice(_deviceId);
    awaitLaunches();
    cudaError_t err = cudaGraphExecKernelNodeSetParams(_graphExec, node, &params);
    if (err != cudaSuccess) {
        DSP_DIAG_DEV(GRAPH_REPLAY, _deviceId,
                     "GRAPH_NODE_SET_PARAMS_FAILED graphExec=%p node=%p err=%d (%s)",
                     (void*)_graphExec, (void*)node, (int)err, cudaGetErrorString(err));
        DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::updateKernelNodeParams failed");
        return false;
    }
    return true;
}

bool CudaGraphHandle::launch(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_state != GraphState::INSTANTIATED) {
        sd_print("CudaGraphHandle::launch - Graph not instantiated\n");
        return false;
    }

    GraphLifetimeDevice lifetimeDevice(_deviceId);
    // launch() is the BLOCKING variant (it returns once the graph has run, which
    // CudaGraphScheduler::execute reports as COMPLETED). Its stream wait is illegal during a CUDA
    // graph capture, so it is refused there; launchAsync is the capture-compatible launch.
    if (DebugHelper::streamIsBeingCaptured(&stream)) {
        sd_print("CudaGraphHandle::launch - a blocking launch cannot run during CUDA graph capture; use launchAsync\n");
        return false;
    }

    _state = GraphState::EXECUTING;

    // Host reseeds of generators this graph reads reach it through an ordered device write.
    try {
        sd::graph::randomStateFlushForLaunch(this, stream);
    } catch (...) {
        _state = GraphState::ERROR;
        throw;
    }

    cudaError_t err = launchTracked(stream);

    if (err != cudaSuccess) {
        sd_printf("CudaGraphHandle::launch failed: %s\n", cudaGetErrorString(err));
        _state = GraphState::ERROR;
        return false;
    }
    // The generator device states this graph read/advanced are in use until this launch completes.
    sd::graph::randomStateLaunched(this, stream);

    // Blocking-launch contract: wait for the launch stream only (never the device).
    err = cudaStreamSynchronize(stream);

    if (err != cudaSuccess) {
        sd_printf("CudaGraphHandle::launch sync failed: %s\n", cudaGetErrorString(err));
        _state = GraphState::ERROR;
        return false;
    }

    _state = GraphState::COMPLETED;
    return true;
}

bool CudaGraphHandle::launchAsync(cudaStream_t stream, cudaEvent_t completionEvent) {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_state != GraphState::INSTANTIATED && _state != GraphState::COMPLETED) {
        sd_print("CudaGraphHandle::launchAsync - Graph not ready\n");
        return false;
    }

    _state = GraphState::EXECUTING;

    // Ensure correct device before launch — graph was captured on _deviceId
    int prevDevice;
    cudaGetDevice(&prevDevice);
    if (_deviceId != prevDevice) {
        cudaSetDevice(_deviceId);
    }

    // Record start time for execution timeline
    double startTime = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();

    // Clear any sticky error before launch (e.g., from updateStatistics graph queries). Hygiene
    // sweep (no single checked call precedes it): any benign code is cleared at its own source.
    sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "CudaGraphHandle::launch: pre-launch hygiene clear");

    // ── TRIPWIRE: validate graph exec handle before launch ──
    if (_graphExec == nullptr) {
        sd_printf("TRIPWIRE: cudaGraphLaunch — _graphExec is NULL! device=%d state=%d\n",
                  _deviceId, (int)_state);
        _state = GraphState::ERROR;
        return false;
    }
    if (stream == nullptr) {
        sd_printf("TRIPWIRE: cudaGraphLaunch — stream is NULL! device=%d\n", _deviceId);
    }
    // ── END TRIPWIRE ───────────────────────────────────────────────────

    // Host reseeds of generators this graph reads reach it through an ordered device write
    // (on the capture device, made current above).
    try {
        sd::graph::randomStateFlushForLaunch(this, stream);
    } catch (...) {
        if (_deviceId != prevDevice) cudaSetDevice(prevDevice);
        _state = GraphState::ERROR;
        throw;
    }

    cudaError_t err = launchTracked(stream);
    // The generator device states this graph read/advanced are in use until this launch completes.
    if (err == cudaSuccess) {
        try {
            sd::graph::randomStateLaunched(this, stream);
        } catch (...) {
            if (_deviceId != prevDevice) cudaSetDevice(prevDevice);
            _state = GraphState::ERROR;
            throw;
        }
    }

    double endTime = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();

    if (err != cudaSuccess) {
        sd_printf("CudaGraphHandle::launchAsync failed: %s (err=%d)\n",
                  cudaGetErrorString(err), (int)err);
        sd_printf("  Graph stats: %d kernels, %d memcpys, %d memsets, %d memAllocs, %d memFrees, "
                  "%d hostCallbacks, %d events, %d empty, %d childGraphs\n",
                  _stats.numKernels, _stats.numMemcpyH2D, _stats.numMemsets,
                  _stats.numMemAllocs, _stats.numMemFrees,
                  _stats.numHostCallbacks, _stats.numEvents, _stats.numEmpty, _stats.numChildGraphs);
        if (_stats.numMemAllocs > 0 || _stats.numMemFrees > 0) {
            sd_printf("  WARNING: Graph contains %d MemAlloc + %d MemFree nodes from cudaMallocAsync/cudaFreeAsync. "
                      "These may cause replay failures if virtual addresses are unstable.\n",
                      _stats.numMemAllocs, _stats.numMemFrees);
        }
        if (_stats.numHostCallbacks > 0) {
            sd_printf("  WARNING: Graph contains %d host callback nodes. "
                      "Host callbacks may cause replay failures.\n", _stats.numHostCallbacks);
        }
        // Try exporting DOT file for debugging
        if (_graph != nullptr) {
            std::string dotPath = "/tmp/cuda_graph_failed_launch.dot";
            auto dotErr = cudaGraphDebugDotPrint(_graph, dotPath.c_str(),
                                                  cudaGraphDebugDotFlagsVerbose);
            if (dotErr == cudaSuccess) {
                sd_printf("  Exported failed graph DOT to %s\n", dotPath.c_str());
            }
            // clear any error from dot print; a failed debug dump doesn't need its own report,
            // the launch failure that triggered this dump is already reported above.
            sd::DebugHelper::clearExpectedCudaError(dotErr, "CudaGraphHandle::launch: cudaGraphDebugDotPrint failed");
        }
        _state = GraphState::ERROR;
        // Record failed execution in timeline
        if (!_executionTimeline.empty()) {
            auto& lastEntry = _executionTimeline.back();
            lastEntry.durationMs = endTime - startTime;
            lastEntry.success = false;
            lastEntry.errorMessage = cudaGetErrorString(err);
        }
        // Restore device
        if (_deviceId != prevDevice) {
            cudaSetDevice(prevDevice);
        }
        return false;
    }

    if (completionEvent != nullptr) {
        cudaEventRecord(completionEvent, stream);
    }

    // Update last execution timeline entry with duration
    if (!_executionTimeline.empty()) {
        auto& lastEntry = _executionTimeline.back();
        lastEntry.durationMs = endTime - startTime;
        lastEntry.success = true;
    }

    // Restore device
    if (_deviceId != prevDevice) {
        cudaSetDevice(prevDevice);
    }

    _state = GraphState::INSTANTIATED;  // Ready for next launch
    return true;
}

size_t CudaGraphHandle::getNumNodes() const {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_graph == nullptr) return 0;

    size_t numNodes;
    cudaError_t err = cudaGraphGetNodes(_graph, nullptr, &numNodes);

    if (err != cudaSuccess) return 0;
    return numNodes;
}

size_t CudaGraphHandle::getNumEdges() const {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_graph == nullptr) return 0;

    size_t numEdges;
    cudaError_t err = getGraphEdgesCompat(_graph, nullptr, nullptr, &numEdges);

    if (err != cudaSuccess) return 0;
    return numEdges;
}

void CudaGraphHandle::updateStatistics() {
    if (_graph == nullptr) return;

    size_t numNodes = 0;
    auto err = cudaGraphGetNodes(_graph, nullptr, &numNodes);
    if (err != cudaSuccess) {
        sd::DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::updateStatistics: cudaGraphGetNodes(count) failed");
        return;
    }

    if (numNodes == 0) return;

    std::vector<cudaGraphNode_t> nodes(numNodes);
    err = cudaGraphGetNodes(_graph, nodes.data(), &numNodes);
    if (err != cudaSuccess) {
        sd::DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::updateStatistics: cudaGraphGetNodes(fill) failed");
        return;
    }

    _stats = GraphStatistics();

    for (const auto& node : nodes) {
        cudaGraphNodeType nodeType;
        cudaGraphNodeGetType(node, &nodeType);

        switch (nodeType) {
            case cudaGraphNodeTypeKernel:
                _stats.numKernels++;
                break;
            case cudaGraphNodeTypeMemcpy:
                // Could differentiate H2D, D2H, D2D but simplified here
                _stats.numMemcpyH2D++;
                _stats.totalMemoryOps++;
                break;
            case cudaGraphNodeTypeMemset:
                _stats.numMemsets++;
                _stats.totalMemoryOps++;
                break;
            case cudaGraphNodeTypeHost:
                _stats.numHostCallbacks++;
                break;
            case cudaGraphNodeTypeGraph:
                _stats.numChildGraphs++;
                break;
            case cudaGraphNodeTypeEventRecord:
            case cudaGraphNodeTypeWaitEvent:
                _stats.numEvents++;
                break;
            case cudaGraphNodeTypeEmpty:
                _stats.numEmpty++;
                break;
            // CUDA 11.4+ memory allocation nodes from cudaMallocAsync/cudaFreeAsync during capture
            case cudaGraphNodeTypeMemAlloc:
                _stats.numMemAllocs++;
                _stats.totalMemoryOps++;
                break;
            case cudaGraphNodeTypeMemFree:
                _stats.numMemFrees++;
                _stats.totalMemoryOps++;
                break;
            default:
                break;
        }
    }
}

GraphStatistics CudaGraphHandle::getStatistics() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return _stats;
}

void CudaGraphHandle::printDebugInfo() const {
    std::lock_guard<std::mutex> lock(_mutex);

    sd_print("=== CUDA Graph Debug Info ===\n");
    sd_printf("Device ID: %d\n", _deviceId);
    sd_printf("State: %d\n", static_cast<int>(_state));
    sd_printf("Graph: %p\n", _graph);
    sd_printf("GraphExec: %p\n", _graphExec);
    sd_printf("Num Nodes: %zu\n", getNumNodes());
    sd_printf("Num Edges: %zu\n", getNumEdges());
    sd_printf("Kernels: %d\n", _stats.numKernels);
    sd_printf("Memory Ops: %zu\n", _stats.totalMemoryOps);
}

bool CudaGraphHandle::exportToDot(const std::string& filename) const {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_graph == nullptr) return false;

    cudaError_t err = cudaGraphDebugDotPrint(_graph, filename.c_str(), 0);
    return err == cudaSuccess;
}

// ============================================================================
// Detailed graph node introspection
// ============================================================================

static std::string nodeTypeName(cudaGraphNodeType type) {
    switch (type) {
        case cudaGraphNodeTypeKernel:       return "Kernel";
        case cudaGraphNodeTypeMemcpy:       return "Memcpy";
        case cudaGraphNodeTypeMemset:       return "Memset";
        case cudaGraphNodeTypeHost:         return "HostCallback";
        case cudaGraphNodeTypeGraph:        return "ChildGraph";
        case cudaGraphNodeTypeEmpty:        return "Empty";
        case cudaGraphNodeTypeEventRecord:  return "EventRecord";
        case cudaGraphNodeTypeWaitEvent:    return "WaitEvent";
        default:                            return "Unknown(" + std::to_string(static_cast<int>(type)) + ")";
    }
}

static std::string memcpyKindName(cudaMemcpyKind kind) {
    switch (kind) {
        case cudaMemcpyHostToDevice:   return "H2D";
        case cudaMemcpyDeviceToHost:   return "D2H";
        case cudaMemcpyDeviceToDevice: return "D2D";
        case cudaMemcpyHostToHost:     return "H2H";
        case cudaMemcpyDefault:        return "Default";
        default:                       return "Unknown";
    }
}

static std::string demangleKernelName(const char* mangled) {
    if (mangled == nullptr || mangled[0] == '\0') return "<unknown>";

#if !defined(_MSC_VER)
    int status = 0;
    char* demangled = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
    if (status == 0 && demangled != nullptr) {
        std::string result(demangled);
        free(demangled);
        // Truncate long template parameters for readability
        auto pos = result.find('<');
        if (pos != std::string::npos && result.size() > 120) {
            result = result.substr(0, pos) + "<...>";
        }
        return result;
    }
#endif
    // Demangling not available or failed — return raw name
    return std::string(mangled);
}

std::vector<CudaGraphNodeInfo> CudaGraphHandle::getDetailedNodeInfo() const {
    std::lock_guard<std::mutex> lock(_mutex);
    std::vector<CudaGraphNodeInfo> result;

    if (_graph == nullptr) return result;

    size_t numNodes = 0;
    cudaError_t err = cudaGraphGetNodes(_graph, nullptr, &numNodes);
    if (err != cudaSuccess || numNodes == 0) return result;

    std::vector<cudaGraphNode_t> nodes(numNodes);
    err = cudaGraphGetNodes(_graph, nodes.data(), &numNodes);
    if (err != cudaSuccess) return result;

    result.reserve(numNodes);

    for (size_t i = 0; i < numNodes; i++) {
        CudaGraphNodeInfo info;
        info.nodeIndex = i;
        info.nodeHandle = nodes[i];  // driver-API introspection fallback

        cudaGraphNodeType nodeType;
        err = cudaGraphNodeGetType(nodes[i], &nodeType);
        if (err != cudaSuccess) continue;

        info.type = nodeType;
        info.typeName = nodeTypeName(nodeType);

        switch (nodeType) {
            case cudaGraphNodeTypeKernel: {
                // A captured node exposes a driver function even when its launch
                // originated in the runtime. Query that representation directly:
                // runtime-first probing of CUmodule kernels generates error 98.
                CUDA_KERNEL_NODE_PARAMS params{};
                const auto queryStatus = cuGraphKernelNodeGetParams(
                        reinterpret_cast<CUgraphNode>(nodes[i]), &params);
                if (queryStatus != CUDA_SUCCESS) {
                    const char* detail = nullptr;
                    cuGetErrorString(queryStatus, &detail);
                    DSP_DIAG(EXECUTE, "NODE_AUDIT_QUERY_FAIL: node[%zu] cuGraphKernelNodeGetParams "
                             "failed: %s (%d)", info.nodeIndex,
                             detail != nullptr ? detail : "unknown", static_cast<int>(queryStatus));
                    break;
                }
                info.kernelFuncPtr = reinterpret_cast<void*>(params.func);
                info.gridX = params.gridDimX;
                info.gridY = params.gridDimY;
                info.gridZ = params.gridDimZ;
                info.blockX = params.blockDimX;
                info.blockY = params.blockDimY;
                info.blockZ = params.blockDimZ;
                info.sharedMemBytes = params.sharedMemBytes;

                const char* name = nullptr;
                CUresult nameStatus = CUDA_ERROR_NOT_FOUND;
                // Optional name queries must not add newer driver-symbol load
                // requirements to older compatible drivers or CUDA bridges.
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
                static const auto functionName = resolveDriverNameQuery<decltype(&cuFuncGetName)>(
                        "cuFuncGetName", 12040);
                if (params.func != nullptr && functionName != nullptr) {
                    nameStatus = functionName(&name, params.func);
                }
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
                if (params.func == nullptr && params.kern != nullptr) {
                    info.kernelFuncPtr = reinterpret_cast<void*>(params.kern);
                    static const auto kernelName = resolveDriverNameQuery<decltype(&cuKernelGetName)>(
                            "cuKernelGetName", 12000);
                    if (kernelName != nullptr) nameStatus = kernelName(&name, params.kern);
                }
#endif
                if (nameStatus == CUDA_SUCCESS && name != nullptr) {
                    info.kernelName = demangleKernelName(name);
                } else {
                    std::ostringstream oss;
                    oss << "driver-function@" << info.kernelFuncPtr;
                    info.kernelName = oss.str();
                    DSP_DIAG(EXECUTE, "NODE_AUDIT_NAME_UNAVAILABLE: node[%zu] driverStatus=%d",
                             info.nodeIndex, static_cast<int>(nameStatus));
                }
                break;
            }

            case cudaGraphNodeTypeMemcpy: {
                // Use cudaGraphMemcpyNodeGetParams (CUDA 10+)
                cudaMemcpy3DParms mcpyParams;
                memset(&mcpyParams, 0, sizeof(mcpyParams));
                err = cudaGraphMemcpyNodeGetParams(nodes[i], &mcpyParams);
                if (err == cudaSuccess) {
                    info.memcpyBytes = mcpyParams.extent.width *
                                       std::max(mcpyParams.extent.height, (size_t)1) *
                                       std::max(mcpyParams.extent.depth, (size_t)1);
                    info.memcpyKind = memcpyKindName(mcpyParams.kind);
                    // NODE_AUDIT: record dst/src addresses so each H2D arg-table
                    // node can be matched to its owning CompiledKernel's device
                    // table — exposing any duplicate (kernel + H2D) pair that
                    // stream capture recorded for the same sub-kernel.
                    info.memcpyDstPtr = mcpyParams.dstPtr.ptr;
                    info.memcpySrcPtr = mcpyParams.srcPtr.ptr;
                }
                break;
            }

            case cudaGraphNodeTypeMemset: {
                cudaMemsetParams msParams;
                memset(&msParams, 0, sizeof(msParams));
                err = cudaGraphMemsetNodeGetParams(nodes[i], &msParams);
                if (err == cudaSuccess) {
                    info.memsetBytes = msParams.width * std::max(msParams.height, (size_t)1) *
                                       msParams.elementSize;
                    info.memsetValue = msParams.value;
                }
                break;
            }

            default:
                break;
        }

        result.push_back(std::move(info));
    }

    return result;
}

void CudaGraphHandle::printGraphContents() const {
    auto nodes = getDetailedNodeInfo();

    sd_print("╔══════════════════════════════════════════════════════════════════╗\n");
    sd_print("║              CUDA GRAPH CONTENTS                               ║\n");
    sd_print("╠══════════════════════════════════════════════════════════════════╣\n");
    sd_printf("║ Device: %d  State: %d  Nodes: %zu  Edges: %zu\n",
              _deviceId, static_cast<int>(_state), nodes.size(), getNumEdges());
    sd_print("╠══════════════════════════════════════════════════════════════════╣\n");

    // Summary counts by type
    int kernelCount = 0, memcpyH2D = 0, memcpyD2H = 0, memcpyD2D = 0, memcpyOther = 0;
    int memsetCount = 0, hostCount = 0, childCount = 0, eventCount = 0, emptyCount = 0;

    for (const auto& n : nodes) {
        switch (n.type) {
            case cudaGraphNodeTypeKernel:      kernelCount++; break;
            case cudaGraphNodeTypeMemcpy:
                if (n.memcpyKind == "H2D") memcpyH2D++;
                else if (n.memcpyKind == "D2H") memcpyD2H++;
                else if (n.memcpyKind == "D2D") memcpyD2D++;
                else memcpyOther++;
                break;
            case cudaGraphNodeTypeMemset:      memsetCount++; break;
            case cudaGraphNodeTypeHost:        hostCount++; break;
            case cudaGraphNodeTypeGraph:       childCount++; break;
            case cudaGraphNodeTypeEmpty:       emptyCount++; break;
            case cudaGraphNodeTypeEventRecord:
            case cudaGraphNodeTypeWaitEvent:   eventCount++; break;
            default: break;
        }
    }

    sd_printf("║ Summary: %d Kernels, %d Memcpy(H2D), %d Memcpy(D2H), %d Memcpy(D2D)\n",
              kernelCount, memcpyH2D, memcpyD2H, memcpyD2D);
    sd_printf("║          %d Memsets, %d HostCallbacks, %d Events, %d Empty\n",
              memsetCount, hostCount, eventCount, emptyCount);
    sd_print("╠══════════════════════════════════════════════════════════════════╣\n");
    sd_print("║ Node Details:\n");

    for (const auto& n : nodes) {
        switch (n.type) {
            case cudaGraphNodeTypeKernel:
                sd_printf("║  [%3zu] Kernel: %s\n", n.nodeIndex, n.kernelName.c_str());
                break;
            case cudaGraphNodeTypeMemcpy:
                sd_printf("║  [%3zu] Memcpy %s: %zu bytes\n",
                          n.nodeIndex, n.memcpyKind.c_str(), n.memcpyBytes);
                break;
            case cudaGraphNodeTypeMemset:
                sd_printf("║  [%3zu] Memset: %zu bytes, value=%d\n",
                          n.nodeIndex, n.memsetBytes, n.memsetValue);
                break;
            default:
                sd_printf("║  [%3zu] %s\n", n.nodeIndex, n.typeName.c_str());
                break;
        }
    }

    sd_print("╚══════════════════════════════════════════════════════════════════╝\n");
}

size_t CudaGraphHandle::getNumNodesDuringCapture(cudaStream_t captureStream) const {
    if (captureStream == nullptr) return 0;

    // During capture, we can query the in-progress graph from the stream
    cudaStreamCaptureStatus status;
    cudaGraph_t capGraph = nullptr;

    // cudaStreamGetCaptureInfo_v2 is available since CUDA 11.3
    // It returns the graph being captured without ending the capture.
    unsigned long long captureId = 0;
    cudaError_t err = cudaStreamGetCaptureInfo_v2(captureStream, &status, &captureId,
                                                   &capGraph, nullptr, nullptr);
    if (err != cudaSuccess || status != cudaStreamCaptureStatusActive || capGraph == nullptr) {
        cudaGetLastError();  // Clear any error
        return 0;
    }

    size_t numNodes = 0;
    err = cudaGraphGetNodes(capGraph, nullptr, &numNodes);
    if (err != cudaSuccess) {
        sd::DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::getNumNodesDuringCapture: cudaGraphGetNodes failed");
        return 0;
    }

    return numNodes;
}

bool CudaGraphHandle::finalizeAuditNodeTypesDuringCapture(cudaStream_t captureStream) {
    if (captureStream == nullptr || _captureAudit.empty()) return true;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t capGraph = nullptr;
    unsigned long long captureId = 0;
    cudaError_t err = cudaStreamGetCaptureInfo_v2(captureStream, &status, &captureId,
                                                  &capGraph, nullptr, nullptr);
    if (err != cudaSuccess || status != cudaStreamCaptureStatusActive || capGraph == nullptr) {
        if (err != cudaSuccess) {
            sd::DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::finalizeAuditNodeTypesDuringCapture: captureInfo failed");
        }
        return false;
    }

    size_t totalNodes = 0;
    err = cudaGraphGetNodes(capGraph, nullptr, &totalNodes);
    if (err != cudaSuccess) {
        sd::DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::finalizeAuditNodeTypesDuringCapture: cudaGraphGetNodes(count) failed");
        return false;
    }
    if (totalNodes == 0) return true;

    std::vector<cudaGraphNode_t> allNodes(totalNodes);
    err = cudaGraphGetNodes(capGraph, allNodes.data(), &totalNodes);
    if (err != cudaSuccess) {
        sd::DebugHelper::clearExpectedCudaError(err, "CudaGraphHandle::finalizeAuditNodeTypesDuringCapture: cudaGraphGetNodes(nodes) failed");
        return false;
    }

    for (auto& entry : _captureAudit) {
        if (entry.nodesContributed == 0) continue;
        if (entry.nodesAfter > totalNodes) continue;
        entry.kernels = 0;
        entry.memcpys = 0;
        entry.memsets = 0;
        entry.memAllocs = 0;
        entry.memFrees = 0;
        for (size_t ni = entry.nodesBefore; ni < entry.nodesAfter && ni < totalNodes; ++ni) {
            cudaGraphNodeType nodeType;
            if (cudaGraphNodeGetType(allNodes[ni], &nodeType) != cudaSuccess) continue;
            switch (nodeType) {
                case cudaGraphNodeTypeKernel:  entry.kernels++;   break;
                case cudaGraphNodeTypeMemcpy:  entry.memcpys++;   break;
                case cudaGraphNodeTypeMemset:  entry.memsets++;   break;
                case cudaGraphNodeTypeMemAlloc: entry.memAllocs++; break;
                case cudaGraphNodeTypeMemFree:  entry.memFrees++;  break;
                default: break;
            }
        }
    }
    return true;
}

// ============================================================================
// Chrome Trace Export (PyTorch-style visualization)
// ============================================================================

static double getTimestampMs() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();
}

static std::string escapeJson(const std::string& s) {
    std::string result;
    result.reserve(s.size() * 1.1);
    for (char c : s) {
        switch (c) {
            case '"':  result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\b': result += "\\b"; break;
            case '\f': result += "\\f"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    result += buf;
                } else {
                    result += c;
                }
        }
    }
    return result;
}

std::string CudaGraphHandle::getChromeTraceJson() const {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_graph == nullptr) return "{}";

    std::ostringstream json;
    json << std::fixed << std::setprecision(3);

    auto nodes = getDetailedNodeInfo();
    if (nodes.empty()) return "{\"traceEvents\":[]}";

    // Get dependency edges for flow events
    size_t numEdges = 0;
    getGraphEdgesCompat(_graph, nullptr, nullptr, &numEdges);
    std::vector<cudaGraphNode_t> fromNodes(numEdges), toNodes(numEdges);
    if (numEdges > 0) {
        getGraphEdgesCompat(_graph, fromNodes.data(), toNodes.data(), &numEdges);
    }

    // Build node index map for flow events
    std::unordered_map<cudaGraphNode_t, size_t> nodeToIndex;
    size_t numNodes = 0;
    cudaGraphGetNodes(_graph, nullptr, &numNodes);
    if (numNodes > 0) {
        std::vector<cudaGraphNode_t> graphNodes(numNodes);
        cudaGraphGetNodes(_graph, graphNodes.data(), &numNodes);
        for (size_t i = 0; i < numNodes; i++) {
            nodeToIndex[graphNodes[i]] = i;
        }
    }

    json << "{\n";
    json << "  \"traceEvents\": [\n";

    // Process start event (metadata)
    double baseTime = _captureStartTimeMs > 0 ? _captureStartTimeMs : getTimestampMs();
    json << "    {\"name\": \"process_name\", \"ph\": \"M\", \"pid\": " << _deviceId
         << ", \"tid\": 0, \"ts\": 0, \"args\": {\"name\": \"CUDA Graph (Device " << _deviceId << ")\"}},\n";

    // Thread metadata
    json << "    {\"name\": \"thread_name\", \"ph\": \"M\", \"pid\": " << _deviceId
         << ", \"tid\": 1, \"ts\": 0, \"args\": {\"name\": \"CUDA Graph Execution\"}},\n";

    // Graph capture event
    json << "    {\"name\": \"Graph Capture\", \"ph\": \"X\", \"pid\": " << _deviceId
         << ", \"tid\": 0, \"ts\": 0, \"dur\": "
         << (_captureEndTimeMs - _captureStartTimeMs)
         << ", \"args\": {\"nodes\": " << nodes.size() << "}},\n";

    // Graph instantiation event
    if (_instantiateTimeMs > 0) {
        json << "    {\"name\": \"Graph Instantiate\", \"ph\": \"X\", \"pid\": " << _deviceId
             << ", \"tid\": 0, \"ts\": " << (_captureEndTimeMs - _captureStartTimeMs)
             << ", \"dur\": " << _instantiateTimeMs << "},\n";
    }

    // Add node events
    double nodeTime = 0.0;
    double nodeDuration = 10.0;  // Estimated duration per node in microseconds

    for (size_t i = 0; i < nodes.size(); i++) {
        const auto& n = nodes[i];

        std::string eventName;
        std::string category = "gpu";

        switch (n.type) {
            case cudaGraphNodeTypeKernel:
                eventName = n.kernelName.empty() ? "Kernel" : n.kernelName;
                category = "kernel";
                nodeDuration = 50.0;  // Kernels typically longer
                break;
            case cudaGraphNodeTypeMemcpy:
                eventName = "Memcpy " + n.memcpyKind;
                category = "memcpy";
                nodeDuration = 5.0 + (n.memcpyBytes / 1000000.0);  // Scale with size
                break;
            case cudaGraphNodeTypeMemset:
                eventName = "Memset";
                category = "memset";
                nodeDuration = 2.0 + (n.memsetBytes / 10000000.0);
                break;
            case cudaGraphNodeTypeHost:
                eventName = "HostCallback";
                category = "host";
                nodeDuration = 20.0;
                break;
            case cudaGraphNodeTypeGraph:
                eventName = "ChildGraph";
                category = "graph";
                nodeDuration = 100.0;
                break;
            default:
                eventName = n.typeName;
                break;
        }

        json << "    {\"name\": \"" << escapeJson(eventName) << "\", \"ph\": \"X\", \"pid\": " << _deviceId
             << ", \"tid\": 1, \"ts\": " << nodeTime << ", \"dur\": " << nodeDuration
             << ", \"cat\": \"" << category << "\", \"args\": {\"node_index\": " << i;

        // Add extra args based on type
        if (n.type == cudaGraphNodeTypeMemcpy) {
            json << ", \"bytes\": " << n.memcpyBytes << ", \"kind\": \"" << n.memcpyKind << "\"";
        } else if (n.type == cudaGraphNodeTypeMemset) {
            json << ", \"bytes\": " << n.memsetBytes << ", \"value\": " << n.memsetValue;
        }

        json << "}}";
        if (i < nodes.size() - 1 || numEdges > 0 || !_executionTimeline.empty()) {
            json << ",";
        }
        json << "\n";

        nodeTime += nodeDuration + 1.0;  // Small gap between events
    }

    // Add flow events for dependencies
    size_t flowId = 0;
    for (size_t e = 0; e < numEdges; e++) {
        auto fromIt = nodeToIndex.find(fromNodes[e]);
        auto toIt = nodeToIndex.find(toNodes[e]);
        if (fromIt != nodeToIndex.end() && toIt != nodeToIndex.end()) {
            json << "    {\"ph\": \"s\", \"name\": \"dependency\", \"pid\": " << _deviceId
                 << ", \"tid\": 1, \"id\": " << flowId << ", \"ts\": "
                 << (fromIt->second * nodeDuration) << "},\n";
            json << "    {\"ph\": \"f\", \"name\": \"dependency\", \"pid\": " << _deviceId
                 << ", \"tid\": 1, \"id\": " << flowId << ", \"ts\": "
                 << (toIt->second * nodeDuration) << ", \"bp\": \"e\"}";
            if (e < numEdges - 1 || !_executionTimeline.empty()) {
                json << ",";
            }
            json << "\n";
            flowId++;
        }
    }

    // Add execution timeline (replay history)
    double replayBaseTime = nodeTime + 100.0;
    size_t replayIdx = 0;
    for (const auto& entry : _executionTimeline) {
        json << "    {\"name\": \"Graph Replay #" << (replayIdx + 1) << "\", \"ph\": \"X\", \"pid\": " << _deviceId
             << ", \"tid\": 2, \"ts\": " << replayBaseTime << ", \"dur\": " << entry.durationMs * 1000.0
             << ", \"cat\": \"replay\", \"args\": {\"success\": " << (entry.success ? "true" : "false")
             << ", \"kernels\": " << entry.numKernels << ", \"memops\": " << entry.numMemops;
        if (!entry.errorMessage.empty()) {
            json << ", \"error\": \"" << escapeJson(entry.errorMessage) << "\"";
        }
        json << "}}";
        if (replayIdx < _executionTimeline.size() - 1) {
            json << ",";
        }
        json << "\n";
        replayBaseTime += entry.durationMs * 1000.0 + 50.0;
        replayIdx++;
    }

    json << "  ],\n";

    // Add metadata
    json << "  \"displayName\": \"CUDA Graph Visualization\",\n";
    json << "  \"metadata\": {\n";
    json << "    \"device\": " << _deviceId << ",\n";
    json << "    \"numNodes\": " << nodes.size() << ",\n";
    json << "    \"numEdges\": " << numEdges << ",\n";
    json << "    \"numReplays\": " << _executionTimeline.size() << ",\n";
    json << "    \"kernels\": " << _stats.numKernels << ",\n";
    json << "    \"memcpyOps\": " << _stats.numMemcpyH2D + _stats.numMemcpyD2H + _stats.numMemcpyD2D << ",\n";
    json << "    \"memsetOps\": " << _stats.numMemsets << "\n";
    json << "  }\n";
    json << "}\n";

    return json.str();
}

bool CudaGraphHandle::exportToChromeTrace(const std::string& filename) const {
    std::unordered_map<std::string, std::string> emptyMetadata;
    return exportToChromeTrace(filename, emptyMetadata);
}

bool CudaGraphHandle::exportToChromeTrace(
    const std::string& filename,
    const std::unordered_map<std::string, std::string>& metadata) const {

    std::string json = getChromeTraceJson();
    if (json == "{}") {
        sd_printf("CudaGraphHandle::exportToChromeTrace - No graph data to export\n");
        return false;
    }

    // Inject custom metadata if provided
    if (!metadata.empty()) {
        std::ostringstream metaJson;
        metaJson << ",\n    \"custom\": {\n";
        bool first = true;
        for (const auto& [key, value] : metadata) {
            if (!first) metaJson << ",\n";
            metaJson << "      \"" << escapeJson(key) << "\": \"" << escapeJson(value) << "\"";
            first = false;
        }
        metaJson << "\n    }\n";

        // Insert before closing brace of metadata section
        size_t metaPos = json.rfind("  }\n}");
        if (metaPos != std::string::npos) {
            json = json.substr(0, metaPos) + metaJson.str() + "}\n";
        }
    }

    std::ofstream file(filename);
    if (!file.is_open()) {
        sd_printf("CudaGraphHandle::exportToChromeTrace - Failed to open file: %s\n", filename.c_str());
        return false;
    }

    file << json;
    file.close();

    sd_printf("CudaGraphHandle: Exported Chrome trace to %s (%zu bytes)\n",
              filename.c_str(), json.size());
    return true;
}

bool CudaGraphHandle::exportToHtml(const std::string& filename) const {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_graph == nullptr) return false;

    auto nodes = getDetailedNodeInfo();

    std::ofstream file(filename);
    if (!file.is_open()) {
        sd_printf("CudaGraphHandle::exportToHtml - Failed to open file: %s\n", filename.c_str());
        return false;
    }

    file << R"(<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>CUDA Graph Visualization</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #1a1a2e; color: #eee; padding: 20px; }
        .header { text-align: center; margin-bottom: 30px; }
        .header h1 { color: #00d4ff; margin-bottom: 10px; }
        .stats { display: flex; justify-content: center; gap: 30px; margin: 20px 0; flex-wrap: wrap; }
        .stat-card { background: #16213e; padding: 20px 30px; border-radius: 10px; text-align: center; min-width: 120px; }
        .stat-value { font-size: 2em; color: #00d4ff; font-weight: bold; }
        .stat-label { color: #888; font-size: 0.9em; margin-top: 5px; }
        .graph-container { background: #16213e; border-radius: 15px; padding: 20px; margin: 20px 0; overflow-x: auto; }
        .node-grid { display: flex; flex-direction: column; gap: 8px; }
        .node-row { display: flex; align-items: center; gap: 15px; padding: 10px; background: #0f0f23; border-radius: 8px; border-left: 4px solid; }
        .node-row.kernel { border-color: #00ff88; }
        .node-row.memcpy { border-color: #ffaa00; }
        .node-row.memset { border-color: #ff6b6b; }
        .node-row.host { border-color: #a855f7; }
        .node-row.graph { border-color: #3b82f6; }
        .node-row.empty { border-color: #666; }
        .node-index { font-family: monospace; color: #666; min-width: 50px; }
        .node-type { font-weight: bold; min-width: 100px; }
        .node-name { flex: 1; font-family: monospace; font-size: 0.9em; }
        .node-bytes { color: #888; font-size: 0.85em; }
        .timeline { margin-top: 30px; }
        .timeline-bar { height: 30px; background: linear-gradient(90deg, #00d4ff 0%, #00ff88 100%); border-radius: 5px; position: relative; margin: 5px 0; }
        .timeline-section { position: absolute; height: 100%; opacity: 0.8; }
        .legend { display: flex; justify-content: center; gap: 20px; margin: 20px 0; flex-wrap: wrap; }
        .legend-item { display: flex; align-items: center; gap: 8px; }
        .legend-color { width: 20px; height: 20px; border-radius: 4px; }
        .footer { text-align: center; margin-top: 30px; color: #666; font-size: 0.85em; }
    </style>
</head>
<body>
    <div class="header">
        <h1>CUDA Graph Visualization</h1>
        <p>Interactive visualization of captured CUDA graph</p>
    </div>

    <div class="stats">
        <div class="stat-card">
            <div class="stat-value">)" << _deviceId << R"(</div>
            <div class="stat-label">Device ID</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">)" << nodes.size() << R"(</div>
            <div class="stat-label">Nodes</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">)" << _stats.numKernels << R"(</div>
            <div class="stat-label">Kernels</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">)" << (_stats.numMemcpyH2D + _stats.numMemcpyD2H + _stats.numMemcpyD2D) << R"(</div>
            <div class="stat-label">Memcopies</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">)" << _executionTimeline.size() << R"(</div>
            <div class="stat-label">Replays</div>
        </div>
    </div>

    <div class="legend">
        <div class="legend-item"><div class="legend-color" style="background: #00ff88;"></div> Kernel</div>
        <div class="legend-item"><div class="legend-color" style="background: #ffaa00;"></div> Memcpy</div>
        <div class="legend-item"><div class="legend-color" style="background: #ff6b6b;"></div> Memset</div>
        <div class="legend-item"><div class="legend-color" style="background: #a855f7;"></div> Host Callback</div>
        <div class="legend-item"><div class="legend-color" style="background: #3b82f6;"></div> Child Graph</div>
    </div>

    <div class="graph-container">
        <h2>Graph Nodes</h2>
        <div class="node-grid">
)";

    for (const auto& n : nodes) {
        std::string cssClass = "node-row ";
        switch (n.type) {
            case cudaGraphNodeTypeKernel: cssClass += "kernel"; break;
            case cudaGraphNodeTypeMemcpy: cssClass += "memcpy"; break;
            case cudaGraphNodeTypeMemset: cssClass += "memset"; break;
            case cudaGraphNodeTypeHost: cssClass += "host"; break;
            case cudaGraphNodeTypeGraph: cssClass += "graph"; break;
            default: cssClass += "empty"; break;
        }

        file << "            <div class=\"" << cssClass << "\">\n";
        file << "                <span class=\"node-index\">[" << n.nodeIndex << "]</span>\n";
        file << "                <span class=\"node-type\">" << escapeJson(n.typeName) << "</span>\n";
        file << "                <span class=\"node-name\">";
        if (n.type == cudaGraphNodeTypeKernel) {
            file << escapeJson(n.kernelName);
        } else if (n.type == cudaGraphNodeTypeMemcpy) {
            file << n.memcpyKind << " transfer";
        }
        file << "</span>\n";
        if (n.type == cudaGraphNodeTypeMemcpy && n.memcpyBytes > 0) {
            file << "                <span class=\"node-bytes\">" << n.memcpyBytes << " bytes</span>\n";
        } else if (n.type == cudaGraphNodeTypeMemset && n.memsetBytes > 0) {
            file << "                <span class=\"node-bytes\">" << n.memsetBytes << " bytes (value=" << n.memsetValue << ")</span>\n";
        }
        file << "            </div>\n";
    }

    file << R"(        </div>
    </div>

    <div class="graph-container">
        <h2>Execution Timeline</h2>
        <div class="timeline">
)";

    if (!_executionTimeline.empty()) {
        double maxDuration = 0;
        for (const auto& e : _executionTimeline) {
            maxDuration = std::max(maxDuration, e.durationMs);
        }
        double totalWidth = 0;
        for (const auto& entry : _executionTimeline) {
            double width = (entry.durationMs / maxDuration) * 100.0;
            std::string bgColor = entry.success ? "#00ff88" : "#ff6b6b";
            file << "            <div class=\"timeline-bar\" style=\"width: " << width << "%; background: " << bgColor << ";\" title=\"Duration: " << entry.durationMs << " ms\"></div>\n";
            totalWidth += width;
        }
    } else {
        file << "            <p style=\"color: #888;\">No replay executions recorded yet.</p>\n";
    }

    file << R"(        </div>
    </div>

    <div class="footer">
        <p>Generated by ND4J CUDA Graph Visualization</p>
        <p>Open chrome://tracing and load the .json trace file for detailed timeline analysis</p>
    </div>
</body>
</html>
)";

    file.close();
    sd_printf("CudaGraphHandle: Exported HTML visualization to %s\n", filename.c_str());
    return true;
}

bool CudaGraphHandle::debugDump(const std::string& debugPath) const {
    bool success = true;

    // 1. Export DOT file for graphviz
    if (!exportToDot(debugPath + ".dot")) {
        sd_printf("CudaGraphHandle::debugDump - Failed to export DOT file\n");
        success = false;
    }

    // 2. Export Chrome trace JSON
    if (!exportToChromeTrace(debugPath + ".json")) {
        sd_printf("CudaGraphHandle::debugDump - Failed to export Chrome trace\n");
        success = false;
    }

    // 3. Export HTML visualization
    if (!exportToHtml(debugPath + ".html")) {
        sd_printf("CudaGraphHandle::debugDump - Failed to export HTML\n");
        success = false;
    }

    // 4. Export node details as JSON
    {
        std::ofstream file(debugPath + "_nodes.json");
        if (file.is_open()) {
            auto nodes = getDetailedNodeInfo();
            file << "{\n  \"nodes\": [\n";
            for (size_t i = 0; i < nodes.size(); i++) {
                const auto& n = nodes[i];
                file << "    {\"index\": " << n.nodeIndex
                     << ", \"type\": \"" << escapeJson(n.typeName) << "\""
                     << ", \"typeEnum\": " << static_cast<int>(n.type);
                if (n.type == cudaGraphNodeTypeKernel) {
                    file << ", \"kernel\": \"" << escapeJson(n.kernelName) << "\"";
                } else if (n.type == cudaGraphNodeTypeMemcpy) {
                    file << ", \"memcpyKind\": \"" << escapeJson(n.memcpyKind) << "\""
                         << ", \"bytes\": " << n.memcpyBytes;
                } else if (n.type == cudaGraphNodeTypeMemset) {
                    file << ", \"bytes\": " << n.memsetBytes
                         << ", \"value\": " << n.memsetValue;
                }
                file << "}";
                if (i < nodes.size() - 1) file << ",";
                file << "\n";
            }
            file << "  ],\n";
            file << "  \"statistics\": {\n";
            file << "    \"numKernels\": " << _stats.numKernels << ",\n";
            file << "    \"numMemcpyH2D\": " << _stats.numMemcpyH2D << ",\n";
            file << "    \"numMemcpyD2H\": " << _stats.numMemcpyD2H << ",\n";
            file << "    \"numMemcpyD2D\": " << _stats.numMemcpyD2D << ",\n";
            file << "    \"numMemsets\": " << _stats.numMemsets << ",\n";
            file << "    \"numHostCallbacks\": " << _stats.numHostCallbacks << ",\n";
            file << "    \"numChildGraphs\": " << _stats.numChildGraphs << ",\n";
            file << "    \"totalMemoryOps\": " << _stats.totalMemoryOps << "\n";
            file << "  }\n}\n";
            file.close();
        }
    }

    sd_printf("CudaGraphHandle::debugDump - Exported debug files to %s.{dot,json,html}\n",
              debugPath.c_str());
    return success;
}

void CudaGraphHandle::recordReplayStart(cudaStream_t stream) {
    // Record timestamp for execution timeline
    // The actual duration will be recorded at launch completion
    ExecutionTimelineEntry entry;
    entry.timestampMs = getTimestampMs();
    entry.numKernels = _stats.numKernels;
    entry.numMemops = _stats.totalMemoryOps;
    entry.success = true;

    // Store for later update (in launchAsync)
    _executionTimeline.push_back(entry);

    // Keep only last 1000 entries to avoid memory growth
    if (_executionTimeline.size() > 1000) {
        _executionTimeline.erase(_executionTimeline.begin());
    }
}

}  // namespace cuda
}  // namespace sd

#endif  // SD_CUDA
