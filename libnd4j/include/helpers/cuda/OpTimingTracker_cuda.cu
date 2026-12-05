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
  // Under capture the record would become a graph node and the elapsed time would be meaningless,
  // so the interval is simply left untimed (state reverts to kIdle). This no-arg form has no
  // concurrent callers anywhere in the codebase today, so a plain store (no CAS) is sufficient here; it still
  // shares _state with the explicit-stream variants below so the two families can never disagree
  // about whether an interval is in flight on this instance.
  if (DebugHelper::streamIsBeingCaptured(&stream)) {
    _state.store(kIdle, std::memory_order_relaxed);
    return;
  }
  const bool ok = cudaEventRecord(reinterpret_cast<cudaEvent_t>(_startEvent), stream) == cudaSuccess;
  if (!ok) cudaGetLastError();
  _state.store(ok ? kRunning : kIdle, std::memory_order_relaxed);
}

// No host wait here: the stop event is only recorded, never synchronized against from this
// no-arg form. This form has no reader at all today (the banned-sync elapsedMillis() that used
// to poll it via cudaEventSynchronize was removed as dead code -- no repo-wide callers); only the
// explicit-stream family's non-blocking tryElapsedMillis() below ever reads GPU timing.
void CudaEventTimer::stop() {
  if (_state.load(std::memory_order_relaxed) != kRunning) return;
  cudaStream_t stream = timedStream();
  if (DebugHelper::streamIsBeingCaptured(&stream) ||
      cudaEventRecord(reinterpret_cast<cudaEvent_t>(_stopEvent), stream) != cudaSuccess) {
    // Explicitly capture-reachable (the streamIsBeingCaptured check above is why this branch
    // exists at all); record rather than throw.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "OpTimingTracker_cuda.cu: CudaEventTimer::stop() record/capture bail");
    _state.store(kIdle, std::memory_order_relaxed);
    return;
  }
  _state.store(kStopPending, std::memory_order_relaxed);
}

// Explicit-stream start/stop: same record-only contract as the no-arg form above, except the
// caller's own stream is timed instead of LaunchContext::defaultContext()'s. Used by callers
// (e.g. DSP JIT segment execution) that do not run on the default context's stream, including
// concurrently from several threads sharing one CudaEventTimer instance (DspConcurrentPlanSharingTest
// replays the same compiled segment, and therefore the same cache key/timer, from multiple threads
// on different streams at once).
//
// Lock-free contention guard: the kIdle -> kRunning claim below is a single compare_exchange on
// _state, so exactly one concurrent caller ever wins it; every other caller gets false back
// immediately (no spin, no block) and must not call stop() (see jitExecuteSegment's `timerArmed`
// for the pattern this enforces on the caller side). Because the claim itself is atomic, it is
// structurally impossible for thread A's start() to be followed by thread B's stop() on the same
// instance -- there is no window where two callers can both believe they hold the slot. Rejected
// callers are simply not sampled for that launch; nothing blocks and no interval is ever
// misattributed. This also means no caller-side lock is required around start()/stop() for
// correctness -- any lock guarding a lookup that produces the CudaEventTimer* (e.g. an
// unordered_map keyed by segment) only needs to protect that lookup, and can be a plain try-lock
// that skips sampling on contention rather than one that blocks the replay path.
bool CudaEventTimer::start(void* streamPtr) {
  int expected = kIdle;
  if (!_state.compare_exchange_strong(expected, kRunning, std::memory_order_acq_rel)) return false;
  cudaStream_t stream = static_cast<cudaStream_t>(streamPtr);
  if (DebugHelper::streamIsBeingCaptured(&stream) ||
      cudaEventRecord(reinterpret_cast<cudaEvent_t>(_startEvent), stream) != cudaSuccess) {
    // Explicitly capture-reachable (the streamIsBeingCaptured check above is why this branch
    // exists at all); record rather than throw.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "OpTimingTracker_cuda.cu: CudaEventTimer::start() record/capture bail");
    _state.store(kIdle, std::memory_order_release);
    return false;
  }
  return true;
}

void CudaEventTimer::stop(void* streamPtr) {
  // Only reachable from the one caller whose start() won the kIdle -> kRunning claim above (see
  // the `timerArmed` contract in the doc comment on start()), so _state is always kRunning here --
  // no CAS is needed for this half of the transition, only for publishing the result.
  if (_state.load(std::memory_order_acquire) != kRunning) return;
  cudaStream_t stream = static_cast<cudaStream_t>(streamPtr);
  if (DebugHelper::streamIsBeingCaptured(&stream) ||
      cudaEventRecord(reinterpret_cast<cudaEvent_t>(_stopEvent), stream) != cudaSuccess) {
    // Explicitly capture-reachable (the streamIsBeingCaptured check above is why this branch
    // exists at all); record rather than throw.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "OpTimingTracker_cuda.cu: CudaEventTimer::stop(streamPtr) record/capture bail");
    // No stop was actually recorded, so tryElapsedMillis() will never run to clear the busy
    // state for this attempt. Clear it here instead, or this instance would wedge permanently
    // "in flight" and silently stop sampling this key forever.
    _state.store(kIdle, std::memory_order_release);
    return;
  }
  _state.store(kStopPending, std::memory_order_release);
}

// Non-blocking drain: polls the stop event with cudaEventQuery only. A not-yet-complete interval
// (cudaErrorNotReady) leaves _state at kStopPending so the next poll tries again and start() keeps
// correctly rejecting new callers; any other outcome (success or a genuine error) claims the
// kStopPending -> kIdle harvest via compare_exchange, so the interval is never reported twice even
// if this is invoked concurrently (e.g. a drain loop opportunistically run by whichever thread
// next executes a segment) and the instance becomes available again for a new start().
bool CudaEventTimer::tryElapsedMillis(float& outMs) {
  if (_state.load(std::memory_order_acquire) != kStopPending) return false;
  const cudaError_t queryErr = cudaEventQuery(reinterpret_cast<cudaEvent_t>(_stopEvent));
  if (queryErr == cudaErrorNotReady) return false;
  int expected = kStopPending;
  if (!_state.compare_exchange_strong(expected, kIdle, std::memory_order_acq_rel)) {
    // Another concurrent caller already claimed this harvest; do not double-report.
    return false;
  }
  if (queryErr != cudaSuccess) {
    // tryElapsedMillis polls from the host side and may run while another stream is
    // mid-capture; record rather than throw.
    DebugHelper::clearExpectedCudaErrorNoexcept(queryErr,
        "OpTimingTracker_cuda.cu: tryElapsedMillis cudaEventQuery failed");
    return false;
  }
  float ms = 0.0f;
  const cudaError_t elapsedErr = cudaEventElapsedTime(&ms, reinterpret_cast<cudaEvent_t>(_startEvent),
                           reinterpret_cast<cudaEvent_t>(_stopEvent));
  if (elapsedErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaErrorNoexcept(elapsedErr,
        "OpTimingTracker_cuda.cu: tryElapsedMillis cudaEventElapsedTime failed");
    return false;
  }
  outMs = ms;
  return true;
}

}  // namespace graph
}  // namespace sd
#endif
