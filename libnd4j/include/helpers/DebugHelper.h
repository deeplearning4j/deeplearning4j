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
// Created by raver119 on 20/04/18.
//

#ifndef LIBND4J_DEBUGHELPER_H
#define LIBND4J_DEBUGHELPER_H

#include <system/op_boilerplate.h>

#include <string>

// SD_CUDA (CudaConfiguration.cmake) covers the host-compiled .cpp TUs of a CUDA build, which use
// these CUDA error/capture helpers too; __CUDACC__ alone is nvcc-only.
#if defined(__CUDACC__) || defined(SD_CUDA)
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#endif
#include <helpers/DebugInfo.h>
#include <array/DataBuffer.h>
#include <system/Environment.h>
namespace sd {
class NDArray;
class SD_LIB_EXPORT DebugHelper {
 public:
  // cuda-specific debug functions
#if defined(__CUDACC__) || defined(SD_CUDA)
  // Ground-truth CUDA-graph capture detection from the stream itself. During capture a host
  // cudaStreamSynchronize is illegal (error 900 "operation not permitted when stream is
  // capturing") and unnecessary — kernels are recorded into the graph, not executed, and any
  // error surfaces at replay. tl_graphExecutionActive is a fast thread-local hint, but it is
  // FRAGILE: every capture path must remember to set it, and composite merged-capture does
  // not cover every captured slot — so the flag-only guard let a captured op (reshape,
  // equals, ...) reach cudaStreamSynchronize and abort the whole capture. Querying the stream
  // is always correct regardless of which capture path we are in, so it is the real guard;
  // the flag is kept only as a cheap short-circuit.
  // THE capture query. `*capturing` is true when the stream is capturing, and also when the query
  // reports cudaErrorStreamCaptureImplicit / cudaErrorStreamCaptureUnsupported: a capture is
  // active in a mode that forbids touching this stream, so callers must treat it as capturing.
  // Returns cudaSuccess in those cases. Any other failure is drained (recorded, never thrown,
  // so a capture is never aborted), `*capturing` is false, and the error is returned so
  // fail-closed callers can throw on it.
  static SD_INLINE cudaError_t queryStreamCapture(cudaStream_t stream, bool* capturing) {
    cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(stream, &capStatus);
    if (err == cudaSuccess) {
      *capturing = capStatus != cudaStreamCaptureStatusNone;
      return cudaSuccess;
    }
    clearExpectedCudaErrorNoexcept(err, "DebugHelper::queryStreamCapture: cudaStreamIsCapturing");
    if (err == cudaErrorStreamCaptureImplicit || err == cudaErrorStreamCaptureUnsupported) {
      *capturing = true;
      return cudaSuccess;
    }
    *capturing = false;
    return err;
  }

  // GROUND TRUTH (one of the two capture predicates; INC-30effbd0a500). True when THIS stream is being
  // captured right now, or when an active capture forbids touching it (queryStreamCapture maps
  // cudaErrorStreamCaptureImplicit / Unsupported to capturing). Querying is always safe: e.g.
  // cudaStreamIsCapturing(cudaStreamLegacy) during a blocking stream's global-mode capture returns
  // cudaErrorStreamCaptureImplicit WITHOUT affecting that capture, and queryStreamCapture consumes that error
  // (clearExpectedCudaErrorNoexcept), so legacy/null handles are queried, not short-circuited: "capturing"
  // there correctly means a sync on them now would invalidate the capture. Ask it before any host sync, stream query,
  // D2H, launch-error check or host-readback THROW on the stream the work is actually on. The thread-local
  // capture flags are NOT ground truth: live gaps run with them set on a stream that is not capturing.
  static SD_INLINE bool streamIsBeingCaptured(cudaStream_t* stream) {
    if (stream == nullptr) return false;
    bool capturing = false;
    queryStreamCapture(*stream, &capturing);
    return capturing;
  }

  // REGION (the other capture predicate; INC-30effbd0a500). True inside a capture-owned region
  // (tl_graphExecutionActive), whether or not any stream is capturing at this instant: before beginCapture,
  // between merged groups, and after endCapture until the region's guard closes. Ask it ONLY for
  // capture-workspace ownership and for deferring frees/leases whose addresses a graph may bake. Never ask it
  // whether a sync, query or D2H is legal; that is streamIsBeingCaptured.
  static SD_INLINE bool inCaptureRegion() { return tl_graphExecutionActive; }

  // Single source of truth for the active CUDA-graph capture stream. Reads ALL capture
  // thread-locals in ONE place so no consumer re-derives the condition:
  //   - tl_graphExecutionActive + tl_graphCaptureStream : per-merged-group (inner) capture
  //   - tl_compositeCaptureStream : the whole composite-capture region (outer scope, set once)
  //   - streamIsBeingCaptured(candidate) : CUDA ground-truth backstop if a flag was missed
  // Returns the stream to route async work onto during capture, or nullptr when not
  // capturing. Consumers route transfers onto it and skip host syncs when it is non-null,
  // instead of each re-deriving the three conditions inline.
  static SD_INLINE cudaStream_t currentCaptureStream(cudaStream_t candidate = nullptr) {
    if (tl_graphExecutionActive && tl_graphCaptureStream != nullptr)
      return reinterpret_cast<cudaStream_t>(tl_graphCaptureStream);
    if (tl_compositeCaptureStream != nullptr)
      return reinterpret_cast<cudaStream_t>(tl_compositeCaptureStream);
    if (candidate != nullptr && streamIsBeingCaptured(&candidate)) return candidate;
    return nullptr;
  }

  // There is NO combined "are we capturing" predicate. A caller states which question it asks:
  //   - streamIsBeingCaptured(stream): may I sync / query / D2H / check launch errors on THIS stream?
  //   - inCaptureRegion(): does the capture workspace own this allocation, or must this free/lease be deferred?
  //   - currentCaptureStream() / captureSafeStream(): which stream does async work route onto (routing hint only;
  //     tl_compositeCaptureStream is read only here).
  // Never re-derive the tl_* conditions inline (drift = days of debugging).

  // Stream authority for async transfers: the stream work must run on so it is recorded into
  // the active CUDA graph — the capture stream while capturing, else the provided `fallback`
  // (the op's own LaunchContext stream). Single replacement for the per-file
  // captureSafeStreamOrDefault() copies that used to live in DataBuffer.cu / ConstantHelper.cu
  // / PointersManager.cu, each independently re-deriving this same three-tier priority.
  static SD_INLINE cudaStream_t captureSafeStream(cudaStream_t fallback) {
    cudaStream_t cap = currentCaptureStream(fallback);
    return cap != nullptr ? cap : fallback;
  }

  // Post-launch error check. NON-BLOCKING: it reports launch failures (cudaGetLastError) and
  // any execution error the stream has already hit (cudaStreamQuery), but never waits for the
  // stream. It is not a lifetime or readback barrier:
  //  - temporaries are freed stream-ordered (PointersManager, CudaMemoryPool);
  //  - host tables are uploaded through event-tracked pinned staging (replicatePointer);
  //  - DataBuffer frees are ordered after every stream that used the buffer;
  //  - a host read of device results needs syncForHostRead() / PointersManager::synchronize() (both
  //    stream-scoped; each THROWs when the stream is being captured, never skips silently) or
  //    DataBuffer::syncToPrimary. NDArray::synchronize() is not a CUDA readback barrier: it has no CUDA caller
  //    (its NDArray.hXX call sites are all under #if !defined(SD_CUDA)); it THROWs when captured.
  // With Environment debug mode on it additionally waits for the stream, so an asynchronous
  // execution error is attributed to the launch that caused it (debugging aid only).
  // Skipped while the stream is being captured (streamIsBeingCaptured is the authority: ground truth on the
  // stream the work ran on): recorded work has not executed, and a query on a capturing stream is illegal.
  static SD_INLINE void checkErrorCode(cudaStream_t* stream, int opType = 0) {
    if (stream == nullptr || streamIsBeingCaptured(stream)) return;
    reportStreamError(stream, "Kernel OpNum [" + std::to_string(opType) + "]");
  }

  // Shared core of the checkErrorCode overloads (see above).
  static void reportStreamError(cudaStream_t* stream, const std::string& what) {
    // A launch can fail before any work reaches the stream (e.g. no kernel image, bad config).
    cudaError_t launchError = cudaGetLastError();
    if (launchError != cudaSuccess) {
      std::string msg = what + " CUDA launch error [" + std::to_string(launchError) + "] = " +
                        cudaGetErrorString(launchError);
      THROW_EXCEPTION(msg.c_str());
    }
    const bool waitForCompletion = Environment::getInstance().isDebug();
    cudaError_t res = waitForCompletion ? cudaStreamSynchronize(*stream) : cudaStreamQuery(*stream);
    if (res == cudaSuccess) return;
    if (res == cudaErrorNotReady) {
      // Still running is not an error; never leave it behind as the thread's last error.
      if (cudaPeekAtLastError() == cudaErrorNotReady) cudaGetLastError();
      return;
    }
    std::string msg = what + (waitForCompletion ? " cudaStreamSynchronize" : " cudaStreamQuery") +
                      " error [" + std::to_string(res) + "] = " + std::string(cudaGetErrorString(res));
    cudaError_t sticky = cudaGetLastError();
    if (sticky != cudaSuccess && sticky != res) {
      msg += "; also sticky error [" + std::to_string(sticky) + "] = " + std::string(cudaGetErrorString(sticky));
    }
    THROW_EXCEPTION(msg.c_str());
  }



  static SD_INLINE void checkGlobalErrorCode(const char* failMessage = nullptr) {
    // During CUDA graph capture, kernels are recorded but not executed.
    // cudaGetLastError() may return stale errors from Triton compilation or other
    // non-stream CUDA API calls, causing false failures and heap corruption.
    // Skip during capture: cudaGetLastError may return stale errors from recorded-but-not-
    // executed kernels. No stream is passed here, so ask ground truth on the stream capture would record into
    // (currentCaptureStream: the merged-group capture stream, else the composite stream). A live gap routes
    // onto a stream that is NOT capturing, so its launch errors are checked (INC-30effbd0a500).
    cudaStream_t captureCandidate = currentCaptureStream();
    if (captureCandidate != nullptr && streamIsBeingCaptured(&captureCandidate)) return;

    cudaError_t res2 = cudaGetLastError();
    if (res2 != 0) {
      if (failMessage == nullptr) {
        std::string op = "CUDA call ended with error code [" + std::to_string(res2) +
                         "] = " + std::string(cudaGetErrorString(res2));
        THROW_EXCEPTION(op.c_str());
      } else {
        std::string op = std::string(failMessage) + std::string("Error code [") + std::to_string(res2) +
                         "] = " + std::string(cudaGetErrorString(res2));
        THROW_EXCEPTION(op.c_str());
      }
    }
  }

  // Non-blocking post-launch error check; see checkErrorCode(cudaStream_t*, int).
  static SD_INLINE void checkErrorCode(cudaStream_t* stream, const char* failMessage = nullptr) {
    if (stream == nullptr || streamIsBeingCaptured(stream)) return;
    reportStreamError(stream, failMessage ? std::string(failMessage) : std::string("CUDA call"));
  }

  // Host readback barrier: waits for `stream` only (never the device) before the host reads
  // memory produced on it. The wait is REQUIRED, so it never skips silently: a null stream, or a stream that is
  // being captured (ground truth: streamIsBeingCaptured; the recorded work has not run and the sync is illegal
  // there), THROWs. A caller that can legitimately run under capture rejects it before launching, or reads no
  // device data (a printf flush uses flushDevicePrintf). The single stream-scoped sync for kept readback sites.
  static SD_INLINE void syncForHostRead(cudaStream_t* stream, const char* what) {
    if (stream == nullptr || streamIsBeingCaptured(stream)) {
      std::string msg = std::string(what != nullptr ? what : "host readback") + (stream == nullptr
          ? ": no stream to synchronize before the host read"
          : ": host read requested while the stream is being captured");
      THROW_EXCEPTION(msg.c_str());
    }
    cudaError_t res = cudaStreamSynchronize(*stream);
    if (res != cudaSuccess) {
      std::string msg = std::string(what != nullptr ? what : "host readback") +
                        ": cudaStreamSynchronize error [" + std::to_string(res) + "] = " +
                        cudaGetErrorString(res);
      THROW_EXCEPTION(msg.c_str());
    }
  }

  // Device printf flush: the host receives device printf output only when the stream is waited on, so a debug
  // print kernel needs that wait before its op returns. It reads no memory, so it is not a readback barrier. Call it
  // only from print and debug-print ops, never from a DSP hot path. It wraps the existing stream-scoped wait of
  // syncForHostRead (never the device) and adds no wait of its own. Skipped while `stream` is being captured: the print
  // kernel runs when the captured graph replays, and a wait on a capturing stream is illegal.
  static SD_INLINE void flushDevicePrintf(cudaStream_t* stream, const char* what) {
    if (stream == nullptr) THROW_EXCEPTION("DebugHelper::flushDevicePrintf: no stream to flush");
    if (streamIsBeingCaptured(stream)) return;
    syncForHostRead(stream, what);
  }

  // Clears the sticky CUDA error left by a call the caller already made and
  // already checked/handled (the common "error is EXPECTED and non-sticky, so
  // clear it before the next unrelated CUDA call inherits it" idiom). `expected`
  // is the error the caller just observed from that call (cudaSuccess is always
  // accepted as a no-op). If the pending error is something ELSE, an unrelated
  // fault rode in on the same thread between the checked call and this clear —
  // that is not expected, so it is reported and thrown instead of silently
  // discarded. Never call this to blindly clear "whatever is pending"; only
  // call it immediately after a specific checked call, with that call's own
  // error as `expected`.
  static SD_INLINE void clearExpectedCudaError(cudaError_t expected, const char* site) {
    cudaError_t pending = cudaGetLastError();
    if (pending == cudaSuccess || pending == expected) return;
    std::string msg = std::string(site) + ": expected pending CUDA error [" +
                      std::to_string(static_cast<int>(expected)) + "] = " +
                      cudaGetErrorString(expected) + " but found [" +
                      std::to_string(static_cast<int>(pending)) + "] = " +
                      cudaGetErrorString(pending);
    THROW_EXCEPTION(msg.c_str());
  }

  // Non-throwing sibling of clearExpectedCudaError, for destructor and other noexcept-
  // reachable paths where throwing is undefined behavior (std::terminate). Same expected-vs-
  // pending contract: if the pending error is `expected` (or none), clear it silently (kind
  // (i), already handled by the caller). Otherwise clear it AND record it into the thread's
  // error context via safeSetErrorContext (system/common.h) — the same non-throwing recording
  // path THROW_EXCEPTION itself uses (exceptions/impl/throw_exception.cpp) — so the next JNI
  // boundary surfaces the fault to Java instead of discarding it. Never throws: every
  // operation that could is wrapped so this function itself stays noexcept-safe.
  static SD_INLINE void clearExpectedCudaErrorNoexcept(cudaError_t expected, const char* site) noexcept {
    try {
      cudaError_t pending = cudaGetLastError();
      if (pending == cudaSuccess || pending == expected) return;
      std::string msg = std::string(site) + ": unexpected pending CUDA error [" +
                        std::to_string(static_cast<int>(pending)) + "] = " +
                        cudaGetErrorString(pending) + " (expected [" +
                        std::to_string(static_cast<int>(expected)) + "] = " +
                        cudaGetErrorString(expected) + ")";
      safeSetErrorContext(static_cast<int>(pending), msg.c_str());
    } catch (...) {
      // Never let a recording failure escape a noexcept/destructor-reachable path.
    }
  }
#endif
  static DebugInfo debugStatistics(NDArray * input);
  static void retrieveDebugStatistics(DebugInfo* statistics, NDArray* input);
};
}  // namespace sd

#endif  // LIBND4J_DEBUGHELPER_H
