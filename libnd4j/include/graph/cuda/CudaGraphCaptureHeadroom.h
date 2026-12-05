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

#ifndef LIBND4J_CUDA_GRAPH_CAPTURE_HEADROOM_H
#define LIBND4J_CUDA_GRAPH_CAPTURE_HEADROOM_H

#include <system/common.h>

#ifdef SD_CUDA

#include <graph/DspDiagnostics.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/NativeDynamicShapePlan.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/Environment.h>

#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>

namespace sd {
namespace graph {

// ── CUDA graph capture-headroom admission ──────────────────────────────────
//
// One admission contract for every CUDA graph capture path (Triton monolithic,
// Triton composite/merged instantiation, and native DEVICE_REPLAY monolithic
// capture): a capture may only begin while the device keeps
// Environment::dspGraphMetadataSafetyMb of free memory for capture-only state
// (graph metadata, kernel-argument tables, dependency tables), on top of any
// capture-only bytes the calling path declares. A refusal never fails
// inference: the caller defers the capture through
// deferCudaGraphCaptureForHeadroom (bounded OOM retry bookkeeping, reported by
// getPlanCaptureStats as oomRetrying) and delivers the current invocation by
// the segment's ordinary native execution.

struct CudaGraphCaptureHeadroom {
  bool admitted = false;
  bool reclaimedPool = false;
  int deviceId = -1;
  size_t gpuFree = 0;
  size_t gpuTotal = 0;
  size_t safetyBytes = 0;
  size_t requiredBytes = 0;
  cudaError_t infoError = cudaSuccess;
};

// The graph-metadata safety margin, read live from the native environment so a
// runtime override applies to the very next admission decision.
static inline size_t cudaGraphCaptureSafetyBytes() {
  const int safetyMb = Environment::getInstance().dspGraphMetadataSafetyMb();
  return safetyMb > 0 ? static_cast<size_t>(safetyMb) * 1024ULL * 1024ULL : size_t{0};
}

// Evaluates the admission contract on the current device. additionalCaptureBytes
// are capture-only bytes the calling path must also keep free. When
// reclaimPoolOnShortfall is set and the first measurement falls short, unused
// pool pages are returned to the driver once and the device is measured again;
// callers that already trimmed immediately before the gate pass false.
// Must be called outside stream capture.
static inline CudaGraphCaptureHeadroom admitCudaGraphCaptureHeadroom(
    const char* site, int segStartSlot, int segEndSlot,
    size_t additionalCaptureBytes, bool reclaimPoolOnShortfall) {
  CudaGraphCaptureHeadroom gate;
  gate.safetyBytes = cudaGraphCaptureSafetyBytes();
  gate.requiredBytes = additionalCaptureBytes <= SIZE_MAX - gate.safetyBytes
      ? gate.safetyBytes + additionalCaptureBytes
      : SIZE_MAX;

  cudaError_t devErr = cudaGetDevice(&gate.deviceId);
  if (devErr != cudaSuccess) {
    // Must be called outside stream capture (see doc comment above); the throwing form
    // is safe here. gate.deviceId=-1 is the existing fallback handling.
    DebugHelper::clearExpectedCudaError(devErr,
        "CudaGraphCaptureHeadroom.h: admitCudaGraphCaptureHeadroom cudaGetDevice");
    gate.deviceId = -1;
  }
  auto measure = [&gate]() {
    gate.infoError = cudaMemGetInfo(&gate.gpuFree, &gate.gpuTotal);
    if (gate.infoError != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(gate.infoError,
          "CudaGraphCaptureHeadroom.h: admitCudaGraphCaptureHeadroom cudaMemGetInfo");
      gate.gpuFree = 0;
      gate.gpuTotal = 0;
    }
  };
  measure();
  const size_t freeBeforeReclaim = gate.gpuFree;
  if (gate.gpuFree < gate.requiredBytes && reclaimPoolOnShortfall && gate.deviceId >= 0) {
    memory::CudaMemoryPool::getInstance().trimPool(gate.deviceId);
    gate.reclaimedPool = true;
    measure();
  }
  gate.admitted = gate.infoError == cudaSuccess && gate.gpuFree >= gate.requiredBytes;

  DSP_DIAG(MEMORY,
           "CAPTURE_HEADROOM_GATE site=%s seg[%d-%d] device=%d admitted=%d free=%zuMB "
           "(beforeReclaim=%zuMB reclaimed=%d) required=%zuMB safety=%zuMB "
           "captureOnly=%zuMB total=%zuMB infoError=%d",
           site, segStartSlot, segEndSlot, gate.deviceId, gate.admitted ? 1 : 0,
           gate.gpuFree / (1024 * 1024), freeBeforeReclaim / (1024 * 1024),
           gate.reclaimedPool ? 1 : 0, gate.requiredBytes / (1024 * 1024),
           gate.safetyBytes / (1024 * 1024), additionalCaptureBytes / (1024 * 1024),
           gate.gpuTotal / (1024 * 1024), static_cast<int>(gate.infoError));
  return gate;
}

// Records a refused admission as a bounded capture deferral. The segment must be
// in BUILDING:CAPTURING and capture must not have begun. While retries remain the
// capture is retried after GraphSegment::retryInterval() executions.
//
// Once the retry budget is exhausted, this does NOT defer forever: a segment
// that keeps running slot-by-slot/natively for the rest of the plan's life
// because capture permanently refuses to engage is a banned silent fallback.
// Instead the segment is marked FAILED through the existing terminal
// mechanism (SegmentLifecycle::markFailed — getPlanCaptureStats then counts
// it under permFailed, not oomRetrying, so stats stay truthful) and this
// returns false.
//
// Returns true if a retry was scheduled (within budget): the caller may
// proceed with its deferred-but-correct delivery of this invocation exactly
// as before. Returns false if the budget is exhausted: the segment is now
// FAILED, and the caller MUST finish any invocation-local cleanup it still
// owns and then throw (DSP_THROW_SEG, naming the segment range, capture
// site, free/required bytes via the detail string, and the retry count) —
// it must not fall through to its normal "deferred but correct" return path.
static inline bool deferCudaGraphCaptureForHeadroom(GraphSegment& seg, const char* site,
                                                    const char* detail) {
  const bool retriesRemain = seg.exec.captureOomRetries < GraphSegment::maxOomRetries();
  if (!retriesRemain) {
    DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
                 "%s EXHAUSTED: %s for seg[%d-%d] retry=%d/%d — capture retry budget "
                 "exhausted, failing closed compiledBy=%s",
                 site, detail != nullptr ? detail : "", seg.def.startSlot, seg.def.endSlot,
                 seg.exec.captureOomRetries, GraphSegment::maxOomRetries(),
                 seg.exec.compiledByBackend.c_str());
    SegmentLifecycle::markFailed(seg.exec, "cuda_graph_capture_headroom_retries_exhausted",
                                 seg.def.startSlot, seg.def.endSlot);
    return false;
  }
  const int retryAfter = seg.exec.executionCount + GraphSegment::retryInterval();
  SegmentLifecycle::markOomDeferred(seg.exec, retryAfter);
  DSP_DIAG_SEG(MEMORY, seg.def.startSlot,
               "%s DEFERRED: %s for seg[%d-%d] retry=%d/%d retryAfter=%d "
               "compiledBy=%s — preserving compiled plan",
               site, detail != nullptr ? detail : "", seg.def.startSlot, seg.def.endSlot,
               seg.exec.captureOomRetries, GraphSegment::maxOomRetries(), retryAfter,
               seg.exec.compiledByBackend.c_str());
  return true;
}

static inline std::string describeCudaGraphCaptureHeadroom(const CudaGraphCaptureHeadroom& gate) {
  return "free=" + std::to_string(gate.gpuFree / (1024 * 1024)) + "MB < required=" +
         std::to_string(gate.requiredBytes / (1024 * 1024)) + "MB (safety=" +
         std::to_string(gate.safetyBytes / (1024 * 1024)) + "MB)";
}

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA

#endif  // LIBND4J_CUDA_GRAPH_CAPTURE_HEADROOM_H
