#ifdef SD_CUDA
#include <cuda_runtime.h>

#include <execution/LaunchContext.h>
#include <graph/profiling/OpTimingTracker.h>
#include <helpers/DebugHelper.h>

namespace sd {
namespace graph {

namespace {
// The stream the timed ops run on: every LaunchContext on this thread launches onto it. Recording
// on the legacy default stream (the old behavior) neither timed that stream's work nor was legal
// next to a capturing stream.
cudaStream_t timedStream() {
  auto* streamPtr = LaunchContext::defaultContext()->getCudaStream();
  return streamPtr != nullptr ? *streamPtr : cudaStreamPerThread;
}
}  // namespace

// CUDA Event Timer implementation
CudaEventTimer::CudaEventTimer() {
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  _startEvent = start;
  _stopEvent = stop;
}

CudaEventTimer::~CudaEventTimer() {
  cudaEventDestroy(reinterpret_cast<cudaEvent_t>(_startEvent));
  cudaEventDestroy(reinterpret_cast<cudaEvent_t>(_stopEvent));
}

void CudaEventTimer::start() {
  cudaStream_t stream = timedStream();
  // Under capture the record would become a graph node and the elapsed time would be meaningless:
  // the interval is not timed (elapsedMillis reports -1).
  if (DebugHelper::inGraphCapture(&stream)) {
    _started = false;
    return;
  }
  _started = cudaEventRecord(reinterpret_cast<cudaEvent_t>(_startEvent), stream) == cudaSuccess;
  if (!_started) cudaGetLastError();
}

// No host wait here: the stop event is only recorded. The wait happens in elapsedMillis(), the
// one place the host actually reads the GPU timing.
void CudaEventTimer::stop() {
  if (!_started) return;
  cudaStream_t stream = timedStream();
  if (DebugHelper::inGraphCapture(&stream) ||
      cudaEventRecord(reinterpret_cast<cudaEvent_t>(_stopEvent), stream) != cudaSuccess) {
    cudaGetLastError();
    _started = false;
  }
}

float CudaEventTimer::elapsedMillis() {
  if (!_started) return -1.0f;
  // Class (c) host readback, scoped to the stop event only (never a stream or the device). Not
  // reachable for a captured interval (_started is false then); a capturing caller must not block.
  cudaStream_t stream = timedStream();
  if (DebugHelper::inGraphCapture(&stream)) return -1.0f;
  float ms = 0.0f;
  if (cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(_stopEvent)) != cudaSuccess ||
      cudaEventElapsedTime(&ms, reinterpret_cast<cudaEvent_t>(_startEvent),
                           reinterpret_cast<cudaEvent_t>(_stopEvent)) != cudaSuccess) {
    cudaGetLastError();
    return -1.0f;
  }
  return ms;
}

}  // namespace graph
}  // namespace sd
#endif
