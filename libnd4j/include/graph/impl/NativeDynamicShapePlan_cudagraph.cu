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

/**
 * NativeDynamicShapePlan — CUDA Graph Capture/Replay
 *
 * Contains executeSegmentWithGraph() (CUDA graph warmup/capture/replay
 * state machine), computeSegmentInputAddrKey() (GPU address hashing for
 * graph invalidation), and executeSegmentWithJit() (NVRTC JIT compilation).
 *
 * This file is compiled as .cu (CUDA source). All code is CUDA-only.
 */

#ifdef SD_CUDA

#include <config.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/PlanExecutionContext.h>
#include <graph/NativePlanCompiler.h>
#include <graph/ModeContract.h>
#include <graph/CaptureStateGuard.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspHashUtils.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspThreadState.h>
#include <graph/DspStreamGuard.h>
#include <graph/DspVerifyUtils.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/DspSegmentHelpers.h>
#include <graph/DspSegmentOutputUtils.h>
#include <graph/kernelspec/LayoutContract.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/OpDescriptor.h>
#include <graph/cuda/CudaGraphReplayHandle.h>
#include <graph/cuda/CudaGraphCaptureHeadroom.h>
#include <graph/CaptureSightingPolicy.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <memory/cuda/CaptureFreeWindow.h>
#include <memory/MemoryCounter.h>
#include <memory/MemoryCounter.h>
#include <helpers/AttentionWorkspace.h>
#if HAVE_TRITON
#include <graph/gpu/TritonGraphBackend.h>
#endif

#include <system/Environment.h>
#include <system/common.h>
#include <system/env_functions.h>
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace sd {

extern thread_local cudaStream_t tl_dspWaiterStream;
extern thread_local int tl_dspWaiterDevice;
extern thread_local cudaStream_t tl_dspWaiterPreOrderedLcStream;
extern thread_local bool tl_dspWaiterLegacyOrdered;

namespace graph {

// Declared at namespace scope so MSVC/nvcc on Windows binds them to `sd::graph`
// rather than the global namespace.
extern uint64_t dspGetPlacementEpoch();
extern bool dspIsBlockingCudaStream(cudaStream_t stream);
extern thread_local int tl_preReplayCurrentDevice;
extern thread_local const NativeDynamicShapePlan* tl_lastStagingAllManagedVerifiedPlan;
extern thread_local int tl_lastStagingAllManagedVerifiedExecCount;
extern thread_local cudaStream_t tl_dspVerifiedNonCapturingStream;
extern thread_local bool tl_dspVerifiedNonCapturingScopeActive;

namespace dsp_host_arena {
cudaError_t acquirePlanCaptureHostSlice(const NativeDynamicShapePlan* plan,
                                        size_t slabBytes,
                                        void*& outBase,
                                        size_t& outSize);
void commitPlanCaptureHostSlice(const NativeDynamicShapePlan* plan,
                                void* sliceBase,
                                size_t usedBytes);
}  // namespace dsp_host_arena

static Status cudaGraphFailure(const char* format, ...) {
  char message[512];
  va_list args;
  va_start(args, format);
  std::vsnprintf(message, sizeof(message), format, args);
  va_end(args);
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
  errorReference->setErrorMessage(message);
  return Status::KERNEL_FAILURE;
}

static void recordCudaGraphStatusDetailIfMissing(Status status,
                                                  const std::string& detail) {
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  const char* existing = errorReference->errorMessage();
  if (existing == nullptr || existing[0] == '\0') {
    errorReference->setErrorMessage(detail);
  }
  errorReference->setErrorCode(static_cast<int>(status));
}

// Per-GPU capture/execution coordination (defined in _cuda.cu, namespace sd::graph)
extern std::atomic<bool> g_captureActive[16];
extern std::mutex g_captureMtx[16];
extern std::condition_variable g_captureCV[16];
extern std::atomic<int> g_execCount[16];

struct ScopedDspGapStream {
  cudaStream_t prev;
  explicit ScopedDspGapStream(cudaStream_t stream) : prev(::tl_dspGapStream) {
    ::tl_dspGapStream = stream;
  }
  ~ScopedDspGapStream() {
    ::tl_dspGapStream = prev;
  }
};

// Ring-only (no CUDA call, no sync): the thread-local DSP state the outer replay owns, sampled around the nested
// reference plan performReplayVerify clones (INC-79a345ba443c). Read back through DspDiagnostics.getJsonReport().
static void emitReplayVerifyTls(const char* phase) {
  DSP_DIAG(VERIFY,
           "REPLAY_VERIFY_TLS phase=%s graphActive=%d replayActive=%d exec=%p gap=%p cublasWs=%p/%zu "
           "captureStream=%p island=[%d,%d]",
           phase, static_cast<int>(tl_graphExecutionActive), static_cast<int>(tl_dspReplayActive),
           static_cast<void*>(tl_dspExecutionStream), reinterpret_cast<void*>(::tl_dspGapStream),
           static_cast<void*>(tl_cublasWorkspacePtr), static_cast<size_t>(tl_cublasWorkspaceSize),
           static_cast<void*>(tl_graphCaptureStream), tl_islandSlotMin, tl_islandSlotMax);
}

// Cross-stream sync is now handled by performPreReplaySync() using
// PlanExecutionContext::crossStreamEvent. The TLS event that was here
// was a divergent copy that bypassed the PlanExecutionContext dedup flags.

// Default capture host workspace size (32MB, configurable via ND4J_DSP_CAPTURE_HOST_WORKSPACE_MB)
static size_t CAPTURE_HOST_WORKSPACE_SIZE = []() -> size_t {
  size_t mb = static_cast<size_t>(sd::env_dspCaptureHostWorkspaceMb());
  return mb * 1024ULL * 1024ULL;
}();

// ─── Sync-free buffer fingerprint ring — kernel + API ────────────────────────
//
// Runs entirely on the capture/replay stream; no host sync.
// One uint64 per (step, trackIdx): XOR of index-salted SplitMix64 words.
// The index salt makes the aggregate sensitive to element order while retaining
// deterministic parallel reduction. Two-pass: all threads XOR into a per-warp
// partial (shared mem), then atomicXOR into the ring slot.
//
SD_DEVICE SD_INLINE uint64_t mixFingerprintWord(uint64_t value, uint64_t index) {
  uint64_t z = value ^ (0x9e3779b97f4a7c15ULL * (index + 1ULL));
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

SD_KERNEL void bufXorFingerprintKernel(const uint8_t* __restrict__ src,
                                      size_t numBytes,
                                      uint64_t* __restrict__ dst) {
  __shared__ uint64_t smem[32];  // one per warp (max 1024 threads / 32)
  int tid  = threadIdx.x;
  int nWarp = (blockDim.x + 31) >> 5;
  if (tid < nWarp) smem[tid] = 0;
  __syncthreads();

  const size_t numWords = numBytes / 8 + (numBytes % 8 != 0);
  uint64_t acc = 0;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < numWords;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t offset = i * 8;
    uint64_t word = 0;
    if (numBytes - offset >= 8 &&
        (reinterpret_cast<uintptr_t>(src + offset) & 7) == 0) {
      word = *reinterpret_cast<const uint64_t*>(src + offset);
    } else {
      // Scalar FLOAT/HALF/BOOL and offset views need bounded byte loads.
      // Zero-pad the final word, never read allocation padding or another tensor.
      for (size_t b = 0; b < 8 && b < numBytes - offset; ++b) {
        word |= static_cast<uint64_t>(src[offset + b]) << (8 * b);
      }
    }
    acc ^= mixFingerprintWord(word, static_cast<uint64_t>(i));
  }
  // warp reduce
  for (int mask = 16; mask > 0; mask >>= 1)
    acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
  // one thread per warp writes to smem
  if ((tid & 31) == 0)
    smem[tid >> 5] ^= acc;
  __syncthreads();
  // single thread reduces smem → dst via atomicXOR
  if (tid == 0) {
    uint64_t total = 0;
    for (int w = 0; w < nWarp; w++) total ^= smem[w];
    atomicXor(reinterpret_cast<unsigned long long*>(dst), (unsigned long long)total);
  }
}

// ── NativeDynamicShapePlan fingerprint ring implementation ──────────────────

void NativeDynamicShapePlan::initFingerprintRing() {
  if (d_fpRing_ != nullptr) return;
  size_t ringBytes = sizeof(uint64_t) * BUF_FP_MAX_STEPS * BUF_FP_MAX_TRACKED;
  cudaError_t e = cudaMalloc(&d_fpRing_, ringBytes);
  if (e != cudaSuccess) { d_fpRing_ = nullptr; fpRingEnabled_ = false; return; }
  cudaMemset(d_fpRing_, 0, ringBytes);
  h_fpRing_ = new uint64_t[BUF_FP_MAX_STEPS * BUF_FP_MAX_TRACKED]();
}

void NativeDynamicShapePlan::maybeInitFingerprintRing() {
  if (fpRingEnabled_) return;
  const char* env = std::getenv("BUF_FP_RING");
  if (env == nullptr || env[0] != '1') return;
  fpRingEnabled_ = true;
  initFingerprintRing();
}

void NativeDynamicShapePlan::recordBufFingerprintPublic(cudaStream_t stream, int step,
                                                        int trackIdx,
                                                        const void* devPtr, size_t numBytes) {
  if (!fpRingEnabled_ || d_fpRing_ == nullptr || devPtr == nullptr) return;
  if (trackIdx < 0 || trackIdx >= BUF_FP_MAX_TRACKED) return;
  if (numBytes == 0) return;
  // A cache-owned plan can be drained when its donor closes and then reused by a
  // borrower. Any new record starts another reportable generation.
  fpRingDrained_ = false;
  // Skip fingerprinting during CUDA graph capture — the kernel+memset would be
  // baked into the graph and would corrupt the ring on every replay. Warmup values
  // are intentionally retained so a later replay can be compared to its fresh run.
  // The query is on the recording stream only. An outer composite region's live gap records on a
  // stream nothing is capturing, and its fingerprints must still run.
  if (DebugHelper::streamIsBeingCaptured(&stream)) return;
  int clampedStep = (step >= BUF_FP_MAX_STEPS ? BUF_FP_MAX_STEPS - 1 : step);
  // Zero the ring slot first (atomicXOR accumulates; we need a fresh start per step)
  uint64_t* ringSlot = d_fpRing_ + clampedStep * BUF_FP_MAX_TRACKED + trackIdx;
  cudaMemsetAsync(ringSlot, 0, sizeof(uint64_t), stream);
  const size_t numWords = numBytes / 8 + (numBytes % 8 != 0);
  int threads  = 256;
  int blocks   = static_cast<int>(std::min(static_cast<size_t>(256),
                                         (numWords + threads - 1) / threads));
  bufXorFingerprintKernel<<<blocks, threads, 0, stream>>>(
      static_cast<const uint8_t*>(devPtr), numBytes, ringSlot);
}

// ── Platform dispatch: CUDA implementations ──────────────────────────────────

void NativeDynamicShapePlan::drainFingerprintRingPublic() {
  if (!fpRingEnabled_ || d_fpRing_ == nullptr || fpRingDrained_) return;
  // Callers drain only after generation's existing completion boundary. Do not add
  // a diagnostic stream/device synchronization here; the one post-loop D2H merely
  // copies the already-completed device ring for reporting.
  size_t ringBytes = sizeof(uint64_t) * BUF_FP_MAX_STEPS * BUF_FP_MAX_TRACKED;
  cudaMemcpy(h_fpRing_, d_fpRing_, ringBytes, cudaMemcpyDeviceToHost);
  fpRingDrained_ = true;

  // Report the ring inline (chunked to fit DSP_DIAG_MSG_LEN). One group of
  // lines per step that has any data; only labeled tracks are printed. This
  // lets a failing exec's per-slot fingerprints be diffed against a passing
  // exec's directly from the test log (labels: e<i>=external, s<i>=slot).
  if (DSP_DIAG_ENABLED(MEMORY)) {
    for (int s = 0; s < BUF_FP_MAX_STEPS; s++) {
      bool hasData = false;
      for (int t = 0; t < BUF_FP_MAX_TRACKED; t++) {
        if (fpLabels_[t].tag[0] != '\0' && h_fpRing_[s * BUF_FP_MAX_TRACKED + t] != 0) {
          hasData = true;
          break;
        }
      }
      if (!hasData) continue;
      char line[DSP_DIAG_MSG_LEN];
      int used = 0, inLine = 0, part = 0;
      for (int t = 0; t < BUF_FP_MAX_TRACKED; t++) {
        if (fpLabels_[t].tag[0] == '\0') continue;
        uint64_t fp = h_fpRing_[s * BUF_FP_MAX_TRACKED + t];
        if (fp == 0) continue;
        if (inLine == 0) used = 0;
        used += snprintf(line + used, sizeof(line) - used, "%s%s=%016llx",
                         inLine > 0 ? " " : "", fpLabels_[t].tag,
                         (unsigned long long)fp);
        inLine++;
        if (inLine == 12 || used > (int)sizeof(line) - 48) {
          DSP_DIAG(MEMORY, "BUF_FP plan=%p step=%d part=%d: %s", this, s, part, line);
          part++;
          inLine = 0;
        }
      }
      if (inLine > 0) {
        DSP_DIAG(MEMORY, "BUF_FP plan=%p step=%d part=%d: %s", this, s, part, line);
      }
    }
  }
}

const char* NativeDynamicShapePlan::getFingerprintJson() {
  if (!fpRingEnabled_ || !fpRingDrained_ || h_fpRing_ == nullptr) return "null";
  // Collect all active track indices: external-entry e<*> [0, BUF_FP_MAX_STAGING)
  // + gemm [BUF_FP_MAX_STAGING..BUF_FP_MAX_STAGING+fpRingGemmCount_*2-1]
  // + staging-after-D2D stg<*> [BUF_FP_STAGING_BASE..BUF_FP_STAGING_BASE+fpRingStagingCount_-1].
  // fpRingStagingCount_ counts ONLY the disjoint stg<*> tracks since the
  // track-partition fix; e<*> entry tracks are enumerated from their labels.
  std::vector<int> activeTrackIdxs;
  for (int t = 0; t < BUF_FP_MAX_STAGING; t++) {
    if (fpLabels_[t].tag[0] != '\0') activeTrackIdxs.push_back(t);
  }
  for (int t = BUF_FP_MAX_STAGING;
       t < BUF_FP_MAX_STAGING + fpRingGemmCount_ && t < BUF_FP_TRACE_TRACK; t++)
    activeTrackIdxs.push_back(t);
  for (int t = BUF_FP_STAGING_BASE;
       t < BUF_FP_STAGING_BASE + fpRingStagingCount_ && t < BUF_FP_TRACE_TRACK; t++)
    activeTrackIdxs.push_back(t);
  if (fpLabels_[BUF_FP_TRACE_TRACK].tag[0] != '\0') {
    activeTrackIdxs.push_back(BUF_FP_TRACE_TRACK);
  }

  fpJsonBuffer_.clear();
  fpJsonBuffer_ += "{\"labels\":[";
  bool firstLabel = true;
  for (int t : activeTrackIdxs) {
    const auto& lb = fpLabels_[t];
    if (lb.tag[0] == '\0') continue;
    char tmp[128];
    snprintf(tmp, sizeof(tmp),
             "{\"trackIdx\":%d,\"tag\":\"%s\",\"extIdx\":%d,\"groupIdx\":%d,\"whichAB\":%d}",
             t, lb.tag, lb.extIdx, lb.groupIdx, lb.whichAB);
    if (!firstLabel) fpJsonBuffer_ += ',';
    firstLabel = false;
    fpJsonBuffer_ += tmp;
  }
  fpJsonBuffer_ += "],\"steps\":[";
  bool firstStep = true;
  for (int s = 0; s < BUF_FP_MAX_STEPS; s++) {
    bool hasData = false;
    for (int t : activeTrackIdxs) {
      if (h_fpRing_[s * BUF_FP_MAX_TRACKED + t] != 0) { hasData = true; break; }
    }
    if (!hasData) continue;
    if (!firstStep) fpJsonBuffer_ += ',';
    firstStep = false;
    char stmp[32];
    snprintf(stmp, sizeof(stmp), "{\"step\":%d,\"fps\":{", s);
    fpJsonBuffer_ += stmp;
    bool firstFp = true;
    for (int t : activeTrackIdxs) {
      const auto& lb = fpLabels_[t];
      if (lb.tag[0] == '\0') continue;
      char ftmp[96];
      snprintf(ftmp, sizeof(ftmp), "\"%s\":\"0x%016llx\"",
               lb.tag, (unsigned long long)h_fpRing_[s * BUF_FP_MAX_TRACKED + t]);
      if (!firstFp) fpJsonBuffer_ += ',';
      firstFp = false;
      fpJsonBuffer_ += ftmp;
    }
    fpJsonBuffer_ += "}}";
  }
  fpJsonBuffer_ += "]}";
  return fpJsonBuffer_.c_str();
}

// Slot output address fingerprinting: dspObservedSlotAddrHash (DspVerifyUtils.h).

// A declared view is not necessarily an alias: non-contiguous reshape can materialize.
// Inspect only allocation/shape metadata; never migrate a buffer to manufacture this proof.
static bool capturedDeviceAliasIsValid(NDArray* output, NDArray* input) {
  if (output == nullptr || input == nullptr || output->isEmpty() ||
      output->dataType() != input->dataType()) return false;
  DataBuffer* buffer = output->dataBuffer();
  if (buffer == nullptr || buffer != input->dataBuffer() || !buffer->isValid() ||
      buffer->isClosed() || buffer->special() == nullptr) return false;

  const LongType capacity = buffer->getNumElements();
  LongType low = output->offset(), high = low;
  if (low < 0 || low >= capacity) return false;
  for (int d = 0; d < output->rankOf(); ++d) {
    const LongType extent = output->sizeAt(d) - 1;
    const LongType stride = output->strideAt(d);
    if (extent < 0) return false;
    if (stride > 0) {
      if (extent > (capacity - 1 - high) / stride) return false;
      high += extent * stride;
    } else if (stride < 0) {
      if (stride == std::numeric_limits<LongType>::min() || extent > low / (-stride)) return false;
      low += extent * stride;
    }
  }
  return true;
}

// ResolveInput supplies the same maintained bindings used by view execution. Evidence is
// per output (not per step index) and is copied into the handle before any replay can run.
template <typename ResolveInput>
static std::vector<::sd::cuda::CaptureOutputCoverage> classifyZeroNodeOutputs(
    const NativeSlot& slot, NDArray** outputSlots, int totalOutputSlots,
    ResolveInput resolveInput, const NativeSlot* slots, int numSlots,
    const std::vector<::sd::cuda::CaptureAuditEntry>& priorAudit,
    const int* requestedOutputs, int numRequestedOutputs) {
  using Coverage = ::sd::cuda::CaptureOutputCoverage;
  if (slot.wiring.numOutputs <= 0) return {};
  std::vector<Coverage> result(static_cast<size_t>(slot.wiring.numOutputs), Coverage::UNVERIFIED);
  for (int o = 0; o < slot.wiring.numOutputs; ++o) {
    const int outIdx = slot.wiring.outputSlotIndices[o];
    NDArray* out = outputSlots != nullptr && outIdx >= 0 && outIdx < totalOutputSlots
        ? outputSlots[outIdx] : nullptr;
    if (out == nullptr) continue;
    if (out->isEmpty()) {
      result[o] = Coverage::EMPTY;
      continue;
    }
    DataBuffer* buffer = out->dataBuffer();
    if (buffer == nullptr || !buffer->isValid() || buffer->isClosed()) {
      // An elided parallel-matmul branch member intentionally leaves its intermediate
      // output unmaterialized because the head wrote directly into the absorbed trailing
      // concat output slot (TVM PR #21408). Credit it when the head captured nodes.
      if (slot.flags.parallelMatmul.isMember && !slot.flags.parallelMatmul.isAbsorbedConcat) {
        const int headIdx = slot.flags.parallelMatmul.headSlot;
        if (headIdx >= 0 && headIdx < numSlots && slots[headIdx].flags.parallelMatmul.isHead &&
            slots[headIdx].flags.parallelMatmul.elideBranchOutputs) {
          for (const auto& entry : priorAudit) {
            if (entry.slotIndex == headIdx && entry.nodesContributed > 0 &&
                entry.hasDeviceWriteSet && !entry.deviceWrittenOutputSlots.empty()) {
              result[o] = Coverage::ELIDED_FUSED_INTERMEDIATE;
              break;
            }
          }
        }
      }
      continue;
    }

    if (slot.frozenConstantSlot()) {
      result[o] = Coverage::FROZEN_CONSTANT;
    } else if (slot.isValueIndependentShapeOutput() ||
               (slot.hasOpTrait(sd::ops::OP_TRAIT_CONSTANT_GENERATION) &&
                slot.hasOpTrait(sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) &&
                !slot.requiresLiveHostExecution())) {
      // These values are guarded by the plan's shape/value key, not replay-time tensor work.
      result[o] = Coverage::STABLE_METADATA;
    } else if (slot.isViewCapableOp() || slot.isIdentityOp()) {
      for (int i = 0; i < slot.wiring.numInputs; ++i) {
        if (capturedDeviceAliasIsValid(out, resolveInput(slot.wiring.inputSourceIndices[i]))) {
          result[o] = Coverage::MAINTAINED_ALIAS;
          break;
        }
      }
    } else if (slot.fusedChain.isFusedChainTail) {
      // Fused execution writes the final member, not the head's private intermediate.
      for (const auto& entry : priorAudit) {
        if (entry.nodesContributed == 0 || entry.slotIndex < 0 || entry.slotIndex >= numSlots) continue;
        for (int written : entry.deviceWrittenOutputSlots) {
          if (written == outIdx && capturedDeviceAliasIsValid(out, outputSlots[written])) {
            result[o] = Coverage::FUSED_PRODUCER;
            break;
          }
        }
        if (result[o] != Coverage::UNVERIFIED) break;

        const NativeSlot& head = slots[entry.slotIndex];
        const int count = head.fusedChain.fusedChainLength;
        if (!entry.hasDeviceWriteSet || entry.deviceWrittenOutputSlots.empty() ||
            !head.fusedChain.isFusedChainHead || count <= 0 || count > MAX_FUSED_CHAIN) continue;
        bool privateMember = false;
        for (int c = 0; c < count - 1; ++c) {
          int member = head.fusedChain.fusedChainSlots[c];
          if (member < 0 || member >= numSlots) continue;
          for (int p = 0; p < slots[member].wiring.numOutputs; ++p) {
            if (slots[member].wiring.outputSlotIndices[p] == outIdx) privateMember = true;
          }
        }
        if (!privateMember) continue;
        bool observed = false;
        for (int r = 0; r < numRequestedOutputs; ++r) {
          if (requestedOutputs == nullptr || requestedOutputs[r] == outIdx) observed = true;
        }
        for (int s = 0; s < numSlots && !observed; ++s) {
          bool inChain = false;
          for (int c = 0; c < count; ++c) {
            if (head.fusedChain.fusedChainSlots[c] == s) inChain = true;
          }
          if (inChain) continue;
          for (int i = 0; i < slots[s].wiring.numInputs; ++i) {
            if (slots[s].wiring.inputSourceIndices[i] == outIdx) observed = true;
          }
        }
        if (!observed) result[o] = Coverage::ELIDED_FUSED_INTERMEDIATE;
        if (result[o] != Coverage::UNVERIFIED) break;
      }
    } else if (slot.flags.ltEpilogueType > 0 && slot.flags.ltEpilogueMember > 0 && slot.isInPlaceFused()) {
      // Epilogue-elided chain member (EPILOGUE_ELIDED_SKIP): the upstream producer's
      // captured vendor kernel (e.g. cuBLASLt) already applied this member in place
      // and this slot aliased the producer's output buffer. Verify that a prior
      // captured producer in the same epilogue chain wrote the aliased buffer.
      for (const auto& entry : priorAudit) {
        if (entry.nodesContributed == 0 || entry.slotIndex < 0 || entry.slotIndex >= numSlots) continue;
        const NativeSlot& producer = slots[entry.slotIndex];
        if (producer.flags.ltEpilogueType != slot.flags.ltEpilogueType ||
            producer.flags.ltEpilogueMember != 0)
          continue;
        for (int written : entry.deviceWrittenOutputSlots) {
          if (written >= 0 && written < totalOutputSlots &&
              capturedDeviceAliasIsValid(out, outputSlots[written])) {
            result[o] = Coverage::FUSED_PRODUCER;
            break;
          }
        }
        if (result[o] != Coverage::UNVERIFIED) break;
      }
    } else if (slot.flags.parallelMatmul.isMember) {
      // Parallel horizontal MatMul member (or absorbed trailing concat): the head slot
      // executed the combined GEMM and wrote all non-elided branch outputs and any
      // absorbed trailing concat output during its captured step.
      const int headIdx = slot.flags.parallelMatmul.headSlot;
      if (headIdx >= 0 && headIdx < numSlots && slots[headIdx].flags.parallelMatmul.isHead) {
        const NativeSlot& head = slots[headIdx];
        for (const auto& entry : priorAudit) {
          if (entry.slotIndex != headIdx || entry.nodesContributed == 0) continue;
          for (int written : entry.deviceWrittenOutputSlots) {
            if (written == outIdx && capturedDeviceAliasIsValid(out, outputSlots[written])) {
              result[o] = Coverage::FUSED_PRODUCER;
              break;
            }
          }
          if (result[o] == Coverage::UNVERIFIED &&
              head.flags.parallelMatmul.elideBranchOutputs &&
              !slot.flags.parallelMatmul.isAbsorbedConcat &&
              entry.hasDeviceWriteSet && !entry.deviceWrittenOutputSlots.empty()) {
            result[o] = Coverage::ELIDED_FUSED_INTERMEDIATE;
          }
          if (result[o] != Coverage::UNVERIFIED) break;
        }
      }
    }
  }
  return result;
}

::sd::cuda::CaptureAuditEntry NativeDynamicShapePlan::buildSlotCaptureAudit(
    int stepIndex, size_t nodesBefore, size_t nodesAfter,
    NDArray** externalArrays, int numExt,
    const std::vector<::sd::cuda::CaptureAuditEntry>& priorAudit) const {
  ::sd::cuda::CaptureAuditEntry entry;
  entry.slotIndex = stepIndex;
  entry.nodesBefore = nodesBefore;
  entry.nodesAfter = nodesAfter;
  entry.nodesContributed = nodesAfter > nodesBefore ? nodesAfter - nodesBefore : 0;
  if (stepIndex < 0 || stepIndex >= numSlots_) return entry;
  const NativeSlot& slot = slots_[stepIndex];
  entry.opName = slot.ident.opName;
  if (entry.nodesContributed > 0) {
    entry.kernels = 1;  // same conservative presence convention as recordSlotAudit
    entry.hasDeviceWriteSet = true;
    if (slot.flags.parallelMatmul.isHead) {
      const auto& pm = slot.flags.parallelMatmul;
      auto recordSlotOutputs = [&](int sIdx) {
        if (sIdx < 0 || sIdx >= numSlots_) return;
        const NativeSlot& ws = slots_[sIdx];
        for (int o = 0; o < ws.wiring.numOutputs; ++o) {
          int output = ws.wiring.outputSlotIndices[o];
          if (output >= 0 && output < totalOutputSlots_ && outputSlots_[output] != nullptr &&
              !outputSlots_[output]->isEmpty()) {
            entry.deviceWrittenOutputSlots.push_back(output);
          }
        }
      };
      if (!pm.elideBranchOutputs) {
        for (int m = 0; m < pm.numMembers && m < MAX_PARALLEL_MATMUL; ++m) {
          recordSlotOutputs(pm.memberSlots[m]);
        }
      }
      if (pm.trailingConcatSlot >= 0) {
        recordSlotOutputs(pm.trailingConcatSlot);
      }
    } else {
      const NativeSlot* writer = &slot;
      const int count = slot.fusedChain.fusedChainLength;
      if (slot.fusedChain.isFusedChainHead && count > 0 && count <= MAX_FUSED_CHAIN) {
        int finalStep = slot.fusedChain.fusedChainSlots[count - 1];
        if (finalStep >= 0 && finalStep < numSlots_) writer = &slots_[finalStep];
      }
      for (int o = 0; o < writer->wiring.numOutputs; ++o) {
        int output = writer->wiring.outputSlotIndices[o];
        if (output >= 0 && output < totalOutputSlots_ && outputSlots_[output] != nullptr &&
            !outputSlots_[output]->isEmpty()) entry.deviceWrittenOutputSlots.push_back(output);
      }
    }
  } else {
    entry.outputCoverage = classifyZeroNodeOutputs(
        slot, outputSlots_, totalOutputSlots_,
        [&](int source) { return resolveViewInput(source, externalArrays, numExt); },
        slots_, numSlots_, priorAudit, requestedOutputSlotIndices_, numRequestedOutputs_);
  }
  return entry;
}

static bool slotSkipsPostReplayFixup(const NativeSlot& slot) {
  // View-capable ops (reshape/expand_dims/squeeze/strided_slice) produce
  // ALIASES: their output shares the source DataBuffer, and device-actuality
  // lives on that shared buffer, which the audit-driven tick of the PRODUCING
  // slot already maintains. Re-executing them per replay is pure overhead —
  // measured ~26 wrapped executeSlot calls/token (sync guards, prepare/
  // register) ≈ 2.3s per 250-token decode (38.5 vs ~53 tok/s), with the ops
  // themselves costing ~3ms total.
  return slot.frozenConstantSlot() || slot.fusedChain.isFusedChainTail ||
         slot.isViewCapableOp() || slot.flags.parallelMatmul.isMember ||
         (slot.flags.ltEpilogueType > 0 && slot.flags.ltEpilogueMember > 0 && slot.isInPlaceFused());
}

static const char* postReplayFixupSkipReason(const NativeSlot& slot) {
  if (slot.frozenConstantSlot()) return "frozen constant output is stable";
  if (slot.fusedChain.isFusedChainTail) return "fused-chain tail output is produced by the chain head";
  if (slot.flags.parallelMatmul.isMember)
    return "parallel-matmul member output is produced by the group head";
  if (slot.flags.ltEpilogueType > 0 && slot.flags.ltEpilogueMember > 0 && slot.isInPlaceFused())
    return "epilogue-elided member output is produced by the fused upstream producer";
  if (slot.isViewCapableOp()) return "view/alias output — actuality follows the source buffer";
  return "output is stable by construction";
}

// ─── Segment input address key computation ──────────────────────────────────

thread_local bool tl_addrKeyVerifyManagedOnly = false;

LongType NativeDynamicShapePlan::computeSegmentInputAddrKey(
    GraphSegment& seg, NDArray** externalInputs, int numExt) {
  uint64_t key = dsp::FNV1A64_OFFSET_BASIS;
  auto mix = [&key](LongType val) {
    dsp::fnv1aMixValue(key, static_cast<uint64_t>(val));
  };

  // Cache the exact ordered sequence of non-internal input sources for this segment
  // (external inputs encoded as -(extIdx+1), cross-segment outputs as >= 0).
  // Wiring is immutable for a given (plan, slots_, numSlots_, totalOutputSlots_, startSlot, endSlot),
  // so caching eliminates the per-step O(numSlots) bitvector clear+rebuild and 2500-input scan
  // while producing a bit-identical FNV1A64 hash.
  struct UniqueInputAddrSnap {
    int srcIdx;
    NDArray* arr;
    DataBuffer* validDb;
    void* special;
    const LongType* shapeInfo;
    LongType offset;
    uint8_t isVar;
    uint8_t isManaged;
  };
  struct AddrKeySourceCacheEntry {
    const NativeDynamicShapePlan* plan = nullptr;
    const NativeSlot* slotsPtr = nullptr;
    int numSlots = 0;
    int totalOutputSlots = 0;
    int startSlot = 0;
    int endSlot = 0;
    uint64_t placementEpoch = 0;
    std::vector<int> sources;
    std::vector<int> uniqueSources;
    bool snapValid = false;
    bool snapCanClassify = false;
    int snapNumExt = 0;
    int snapVarSize = 0;
    uint64_t snapKey = 0;
    std::vector<UniqueInputAddrSnap> snapEntries;
    std::vector<size_t> managedSnapIndices;
  };
  struct AddrKeyCacheLookupKey {
    const NativeDynamicShapePlan* plan;
    int startSlot;
    int endSlot;
    bool operator==(const AddrKeyCacheLookupKey& o) const {
      return plan == o.plan && startSlot == o.startSlot && endSlot == o.endSlot;
    }
  };
  struct AddrKeyCacheLookupHash {
    size_t operator()(const AddrKeyCacheLookupKey& k) const {
      size_t h = reinterpret_cast<uintptr_t>(k.plan);
      h ^= (static_cast<size_t>(k.startSlot) * 2654435761ULL) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
      h ^= (static_cast<size_t>(k.endSlot) * 2246822519ULL) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
      return h;
    }
  };
  static thread_local std::unordered_map<AddrKeyCacheLookupKey, AddrKeySourceCacheEntry, AddrKeyCacheLookupHash>
      tl_addrKeyCache;
  const uint64_t addrPlacementEpoch = dspGetPlacementEpoch();
  const AddrKeyCacheLookupKey lookupKey{this, seg.def.startSlot, seg.def.endSlot};
  AddrKeySourceCacheEntry* cached = nullptr;
  auto cacheIt = tl_addrKeyCache.find(lookupKey);
  if (cacheIt != tl_addrKeyCache.end()) {
    auto& e = cacheIt->second;
    if (e.slotsPtr == slots_ && e.numSlots == numSlots_ &&
        e.totalOutputSlots == totalOutputSlots_ && e.placementEpoch == addrPlacementEpoch) {
      cached = &e;
    }
  }
  if (cached == nullptr) {
    static thread_local std::vector<bool> isSegOutput;
    if (static_cast<int>(isSegOutput.size()) < totalOutputSlots_) {
      isSegOutput.resize(totalOutputSlots_, false);
    }
    std::fill(isSegOutput.begin(), isSegOutput.end(), false);
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      NativeSlot& slot = slots_[s];
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        int oi = slot.wiring.outputSlotIndices[i];
        if (oi >= 0 && oi < totalOutputSlots_) isSegOutput[oi] = true;
      }
    }
    AddrKeySourceCacheEntry entry;
    entry.plan = this;
    entry.slotsPtr = slots_;
    entry.numSlots = numSlots_;
    entry.totalOutputSlots = totalOutputSlots_;
    entry.startSlot = seg.def.startSlot;
    entry.endSlot = seg.def.endSlot;
    entry.placementEpoch = addrPlacementEpoch;
    std::unordered_set<int> seenSrc;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      NativeSlot& slot = slots_[s];
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx < 0 || (srcIdx < totalOutputSlots_ && !isSegOutput[srcIdx])) {
          entry.sources.push_back(srcIdx);
          if (seenSrc.insert(srcIdx).second) {
            entry.uniqueSources.push_back(srcIdx);
          }
        }
      }
    }
    if (tl_addrKeyCache.size() >= 512) tl_addrKeyCache.clear();
    cached = &(tl_addrKeyCache[lookupKey] = std::move(entry));
  }

  const bool canClassifyExternals = !externalInputIsVariable_.empty();
  const int varSize = static_cast<int>(externalInputIsVariable_.size());
  if (cached->snapValid && cached->snapCanClassify == canClassifyExternals &&
      cached->snapNumExt == numExt && cached->snapVarSize == varSize) {
    auto snapEntryMatches = [&](const UniqueInputAddrSnap& e) -> bool {
      NDArray* arr = nullptr;
      uint8_t curVar = 0;
      uint8_t curManaged = 0;
      if (e.srcIdx < 0) {
        if (canClassifyExternals) {
          int extIdx = -(e.srcIdx + 1);
          if (extIdx >= 0 && extIdx < numExt && extIdx < varSize) {
            arr = externalInputs[extIdx];
            if (arr != nullptr && externalInputIsVariable_[extIdx]) {
              curVar = 1;
              curManaged = isDeviceManagedExternalInput(extIdx, arr) ? 1 : 0;
            }
          }
        }
      } else if (e.srcIdx < totalOutputSlots_) {
        arr = outputSlots_[e.srcIdx];
      }
      if (arr != e.arr || curVar != e.isVar || curManaged != e.isManaged) {
        return false;
      }
      if (arr != nullptr && (!curVar || curManaged)) {
        DataBuffer* db = arr->dataBuffer();
        if (e.validDb == nullptr) {
          if (db != nullptr && db->isValid()) {
            return false;
          }
        } else {
          if (db != e.validDb || !db->isValid() || db->special() != e.special ||
              arr->shapeInfo() != e.shapeInfo || arr->offset() != e.offset) {
            return false;
          }
        }
      }
      return true;
    };
    if (tl_addrKeyVerifyManagedOnly && !cached->managedSnapIndices.empty()) {
      if (seg.def.startSlot == 0 && seg.def.endSlot == numSlots_ - 1 &&
          tl_lastStagingAllManagedVerifiedPlan == this &&
          tl_lastStagingAllManagedVerifiedExecCount == executeCount_) {
        return cached->snapKey;
      }
      bool managedMatch = true;
      for (size_t idx : cached->managedSnapIndices) {
        if (!snapEntryMatches(cached->snapEntries[idx])) {
          managedMatch = false;
          break;
        }
      }
      if (managedMatch) {
        return cached->snapKey;
      }
    } else {
      bool exactMatch = true;
      for (const auto& e : cached->snapEntries) {
        if (!snapEntryMatches(e)) {
          exactMatch = false;
          break;
        }
      }
      if (exactMatch) {
        return cached->snapKey;
      }
    }
  }

  for (int srcIdx : cached->sources) {
    if (srcIdx < 0) {
      if (!canClassifyExternals) continue;
      int extIdx = -(srcIdx + 1);
      if (extIdx < 0 || extIdx >= numExt || extIdx >= varSize) continue;
      NDArray* extArr = externalInputs[extIdx];
      if (extArr == nullptr) continue;
      if (externalInputIsVariable_[extIdx]) {
        if (isDeviceManagedExternalInput(extIdx, extArr)) {
          mix(reinterpret_cast<LongType>(dsp::existingSpecialBuffer(extArr)));
        }
        continue;
      }
      mix(reinterpret_cast<LongType>(dsp::existingSpecialBuffer(extArr)));
    } else if (srcIdx < totalOutputSlots_) {
      if (outputSlots_[srcIdx] != nullptr) {
        mix(reinterpret_cast<LongType>(dsp::existingSpecialBuffer(outputSlots_[srcIdx])));
      }
    }
  }

  cached->snapEntries.clear();
  cached->managedSnapIndices.clear();
  cached->snapEntries.reserve(cached->uniqueSources.size());
  for (int srcIdx : cached->uniqueSources) {
    UniqueInputAddrSnap s{};
    s.srcIdx = srcIdx;
    NDArray* arr = nullptr;
    if (srcIdx < 0) {
      if (canClassifyExternals) {
        int extIdx = -(srcIdx + 1);
        if (extIdx >= 0 && extIdx < numExt && extIdx < varSize) {
          arr = externalInputs[extIdx];
          if (arr != nullptr && externalInputIsVariable_[extIdx]) {
            s.isVar = 1;
            s.isManaged = isDeviceManagedExternalInput(extIdx, arr) ? 1 : 0;
          }
        }
      }
    } else if (srcIdx < totalOutputSlots_) {
      arr = outputSlots_[srcIdx];
    }
    s.arr = arr;
    if (arr != nullptr && (!s.isVar || s.isManaged)) {
      DataBuffer* db = arr->dataBuffer();
      if (db != nullptr && db->isValid()) {
        s.validDb = db;
        s.special = db->special();
        s.shapeInfo = arr->shapeInfo();
        s.offset = arr->offset();
      }
    }
    if (s.isManaged) {
      cached->managedSnapIndices.push_back(cached->snapEntries.size());
    }
    cached->snapEntries.push_back(s);
  }
  cached->snapCanClassify = canClassifyExternals;
  cached->snapNumExt = numExt;
  cached->snapVarSize = varSize;
  cached->snapKey = key;
  cached->snapValid = true;

  return key;
}

// ─── Create (ConstantOfShape) op value key ──────────────────────────────────
// Hashes the input DATA values of all 'create' ops in a segment, PLUS the data
// values of all VARIABLE external inputs (those marked isVariable).
//
// Create ops have value-dependent output shapes: their single input is a shape
// tensor whose *values* determine the output dimensions.  If these values change
// between capture and replay, the baked-in CUDA memset produces wrong-sized output.
//
// Variable external inputs (e.g., ConstantOfShape outputs computed by Java SameDiff)
// may also contain data that changes between steps.  Gap ops within the captured
// graph read from these external addresses — if the data changes but the graph
// isn't re-captured, replay produces stale results.  Hashing their data values
// detects these changes and forces re-capture.
//
// Returns 0 only if the segment has no create ops AND no variable external inputs.

namespace {
uint64_t resolveCreateValueKeyTraits(const NativeSlot& slot) {
  return slot.opTraits();
}

bool slotUsesValueTrackedConstantGeneration(const NativeSlot& slot) {
  const uint64_t traits = resolveCreateValueKeyTraits(slot);
  return (traits & sd::ops::OP_TRAIT_CONSTANT_GENERATION) != 0 &&
         (traits & sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) != 0;
}

bool compositeScheduleRunsSlotLive(const GraphSegment& seg, int slotIdx) {
  const auto& sched = seg.exec.compositeReplaySchedule;
  if (sched.units.empty()) return false;

  for (const auto& unit : sched.units) {
    if (slotIdx < unit.startSlot || slotIdx > unit.endSlot) continue;
    return unit.kind == REPLAY_UNIT_GAP && unit.mergedGroupId < 0;
  }
  return false;
}

bool shouldTrackCreateValueKey(const GraphSegment& seg, int slotIdx, const NativeSlot& slot) {
  if (!slotUsesValueTrackedConstantGeneration(slot)) return false;

  // Native-only monolithic capture executes these ops live before graph replay.
  // Their values are not baked into the graph and therefore are not a replay key.
  if (seg.exec.createOpsExcludedFromGraph) return false;

  // Composite schedules can leave gap units live. A live gap create op is executed
  // before downstream graph units every replay, so value changes are handled by
  // normal execution rather than by invalidating captured CUDA graphs.
  if (compositeScheduleRunsSlotLive(seg, slotIdx)) return false;

  return true;
}

// Only a value the op reads on the host is baked into the capture; the kernels
// read every other input from its (stable, staged) device buffer on each replay,
// so hashing it would invalidate the capture whenever the data changes.
bool createValueKeyCoversInput(const NativeSlot& slot, int input) {
  if (slot.ident.op == nullptr) return true;
  return slot.ident.op->getOpDescriptor()->readsInputValueOnHost(input, slot.wiring.numInputs, slot.args.numIArgs,
                                                                 slot.args.bArgs, slot.args.numBArgs);
}
}  // namespace

LongType NativeDynamicShapePlan::computeCreateOpValueKey(
    GraphSegment& seg, NDArray** externalInputs, int numExt) {
  uint64_t key = 0;
  auto mix = [&key](LongType val) {
    if (key == 0) key = dsp::FNV1A64_OFFSET_BASIS;
    dsp::fnv1aMixValue(key, static_cast<uint64_t>(val));
  };

  // Part 1: Hash create op inputs (original logic)
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
    NativeSlot& slot = slots_[s];
    if (!shouldTrackCreateValueKey(seg, s, slot)) continue;

    // Track the inputs of any value-tracked constant-generation op.
    // This keeps replay invalidation trait-driven instead of relying on op names.
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (!createValueKeyCoversInput(slot, i)) continue;
      int srcIdx = slot.wiring.inputSourceIndices[i];
      // Resolve through resolveViewInput(), the single per-input storage
      // selector every other consumer uses, instead of indexing externalInputs
      // directly. The capture-time caller passes effectiveExternalsForCapture
      // (composite capture substitutes the plan's stable staging array there),
      // while the replay-time stability check in executeSegmentWithGpuGraph
      // passes the raw, per-step Java-side externalArrays (fresh wrapper every
      // step by design). The device-only fallback below hashes the input's
      // buffer ADDRESS, not its content, so with two different arrays picked
      // at capture vs lookup, a composite segment's create-op value key never
      // matched post-capture even though the value never changed
      // (composite_create_value_key_mismatch). resolveViewInput() substitutes
      // the plan's own effectiveExternals_/stagingMaintainedThisExec_ state
      // whenever staging applies, regardless of which externals array the
      // caller passed in, so capture and lookup now hash the same buffer.
      NDArray* inputArr = resolveViewInput(srcIdx, externalInputs, numExt);
      if (inputArr == nullptr || inputArr->lengthOf() == 0) continue;

      // Hash host-visible values when available. Async-only DSP execution must
      // not block on D2H reads here, so device-only values fall back to metadata.
      int n = (int)inputArr->lengthOf();
      if (n > 16) n = 16;  // Cap for safety
      int elemSize = DataTypeUtils::sizeOf(inputArr->dataType());
      std::vector<uint8_t> buf(n * elemSize);
      if (inputArr->buffer() && inputArr->dataBuffer() && inputArr->dataBuffer()->isPrimaryActual()) {
        std::memcpy(buf.data(), inputArr->buffer(), n * elemSize);
      } else {
        mix(reinterpret_cast<LongType>(inputArr->specialBuffer()));
        mix(static_cast<LongType>(inputArr->lengthOf()));
        mix(static_cast<LongType>(static_cast<int>(inputArr->dataType())));
        continue;
      }
      // Hash each element as LongType. Every element width contributes its bytes:
      // 1- and 2-byte dtypes (BOOL, INT8/UINT8, INT16, HALF, BFLOAT16) used to hash
      // as 0, so their value changes never invalidated a capture that baked them.
      for (int j = 0; j < n; j++) {
        LongType val = 0;
        if (elemSize == 8) {
          std::memcpy(&val, buf.data() + j * 8, 8);
        } else if (elemSize == 4) {
          int32_t v32; std::memcpy(&v32, buf.data() + j * 4, 4);
          val = (LongType)v32;
        } else if (elemSize == 2) {
          uint16_t v16; std::memcpy(&v16, buf.data() + j * 2, 2);
          val = (LongType)v16;
        } else if (elemSize == 1) {
          val = (LongType)buf[j];
        } else {
          // Any other width: fold every byte of the element, 8 bytes at a time.
          for (int b = 0; b < elemSize; b += 8) {
            LongType chunk = 0;
            std::memcpy(&chunk, buf.data() + j * elemSize + b, std::min(8, elemSize - b));
            mix(chunk);
          }
          continue;
        }
        mix(val);
      }
    }
  }


  return key;
}

// ─── External address snapshot/compare ─────────────────────────────────────

void NativeDynamicShapePlan::snapshotExternalAddrs(
    GraphSegment& seg, NDArray** externalInputs, int numExt) {
  if (seg.exec.replayHandle) {
    seg.exec.replayHandle->snapshotExternalAddresses(externalInputs, numExt);
  }
}

bool NativeDynamicShapePlan::externalAddrsMatch(
    const GraphSegment& seg, NDArray** externalInputs, int numExt) const {
  if (!seg.exec.replayHandle) return false;
  return seg.exec.replayHandle->externalAddressesMatch(externalInputs, numExt);
}


Status NativeDynamicShapePlan::executeSegmentWithGraph(
    GraphSegment& seg, NDArray** externalArrays, int numExt, void* stream) {

  int segIdx = 0;
  if (!segments_.empty() && &seg >= segments_.data() &&
      &seg < segments_.data() + segments_.size()) {
    segIdx = static_cast<int>(&seg - segments_.data());
  } else {
    for (size_t i = 0; i < segments_.size(); ++i) {
      if (&segments_[i] == &seg) { segIdx = static_cast<int>(i); break; }
    }
  }

  // ── Segment shape key: detect whether recompilation/recapture is needed ──
  // computeSegmentShapeKey owns the frozen-cache policy. Dynamic cross-segment
  // boundaries bypass that cache and hash their current concrete dimensions.
  const LongType segShapeKey =
      computeSegmentShapeKey(seg, externalArrays, numExt);

  {
    bool hasGraph = (seg.exec.replayHandle != nullptr);
    bool shapeMatch = hasGraph && (seg.exec.cachedShapeKey == segShapeKey);
    DSP_DIAG_SEG(EXECUTE, segIdx, "seg[%d-%d] execCount=%d hasGraph=%d shapeMatch=%d compilationFailed=%d",
                 seg.def.startSlot, seg.def.endSlot, executeCount_,
                 static_cast<int>(hasGraph), static_cast<int>(shapeMatch),
                 static_cast<int>(seg.exec.compilationFailed));
  }

  // Hoisted to a member-visible scope so CAPACITY_SHIFT_CAPTURE below can
  // reuse the same segment shape-state reset used by warmup and failure paths.
  auto invalidateSegmentShapeState = [&](GraphSegment& segRef) {
    for (int stepIdx = segRef.def.startSlot; stepIdx <= segRef.def.endSlot; stepIdx++) {
      auto& slot = slots_[stepIdx];
      slot.slotPhase.reset();  // PRIMARY
      slot.shapeCache.cachedShapeKey = 0;
      slot.shapeCache.cachedOutputShapes.clear();
    }
  };

  // Every call site either throws (DSP_THROW_SEG/DSP_THROW) immediately after
  // this, or routes the segment through markCaptureErrorRetry/
  // platformCleanupSegmentForRebuild (the plan's existing capture-abort/retry
  // path) - the failure itself is always already reported through one of
  // those. beginCapture/replay return bool/Status, not a single cudaError_t,
  // so there is no one "expected" code to check here; this only upgrades the
  // discard from silent to logged.
  auto clearGraphStreamError = [&](cudaStream_t cudaStrm) {
    (void)cudaStrm;
    if (const cudaError_t pendingErr = cudaGetLastError(); pendingErr != cudaSuccess) {
      DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                   "clearGraphStreamError: clearing pending CUDA error after a reported graph "
                   "capture/replay failure: %s", cudaGetErrorString(pendingErr));
    }
  };

  // ── REPLAY: cached graph with matching shapes ──
  if (seg.exec.replayHandle && seg.exec.cachedShapeKey == segShapeKey &&
      seg.exec.replayHandle->isReady()) {

    cudaStream_t cudaStr = (stream != nullptr)
        ? *static_cast<cudaStream_t*>(stream) : nullptr;
    bool replayInputsStable = true;
    // When capturedInputAddrKey != 0, replayMonolithicGraph validates both
    // capturedSlotAddrHash and capturedInputAddrKey (with steady-state windowing
    // and managed-external verification) after performPreReplaySync and returns
    // Status::MAYBE on drift. Only run the legacy externalAddrsMatch fallback
    // here when no capturedInputAddrKey was recorded.
    if (seg.exec.capturedInputAddrKey == 0 &&
        !seg.exec.replayHandle->getCapturedExternalAddresses().empty()) {
      replayInputsStable = externalAddrsMatch(seg, externalArrays, numExt);
      DSP_DIAG(GRAPH_REPLAY,
               "REPLAY_READINESS: seg[%d-%d] execCount=%d extAddrMatch: stable=%s",
               seg.def.startSlot, seg.def.endSlot, executeCount_,
               replayInputsStable ? "YES" : "NO — will invalidate");
    }

    if (replayInputsStable) {
      // Unified pre-replay sync: cross-stream + H2D + staging D2D.
      // Set GRAPH_REPLAY target for proper sync behavior.
      {
        auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_);
        if (execCtx != nullptr) {
          execCtx->execTarget = ExecTarget::GRAPH_REPLAY;
        }
      }
      // A plan without external inputs stages nothing: its input array may be null.
      DspStagingSyncResult syncResult = performPreReplaySync(
          externalArrays, numExt, stream, "cudagraph_replay");
      if (!syncResult.ok() || (numExt > 0 && syncResult.effectiveExternals == nullptr)) {
        DSP_DIAG(EXECUTE,
                 "CUDA graph replay input staging failed status=%d cudaError=%d — aborting",
                 static_cast<int>(syncResult.status), syncResult.cudaError);
        return cudaGraphFailure(
            "CUDA graph replay input staging failed: syncStatus=%d, "
            "cudaError=%d (%s), seg[%d-%d]",
            static_cast<int>(syncResult.status), syncResult.cudaError,
            cudaGetErrorString(static_cast<cudaError_t>(syncResult.cudaError)),
            seg.def.startSlot, seg.def.endSlot);
      }
      NDArray** effectiveExternals = syncResult.effectiveExternals;

      auto replayStatus = replayMonolithicGraph(seg, effectiveExternals, numExt,
                                                stream, "cudagraph_replay");
      if (replayStatus == Status::MAYBE) {
        return rebuildSegmentAfterPreLaunchReplayDrift(
            seg, externalArrays, numExt, stream,
            "monolithic_slot_addr_drift");
      }
      if (replayStatus == Status::BAD_PARAMS) {
        return replayStatus;
      }
      if (replayStatus != Status::OK) {
        clearGraphStreamError(cudaStr);
        DSP_THROW_SEG(EXECUTE, seg.def.startSlot,
                      "CUDA graph replay failed for seg[%d-%d]",
                      seg.def.startSlot, seg.def.endSlot);
      }
      return Status::OK;
    } else {
      return rebuildSegmentAfterPreLaunchReplayDrift(
          seg, externalArrays, numExt, stream,
          "cuda_graph_input_addr_drift");
    }
  }

  // ── WARM-UP ──
  // Capture contract: require captureMinWarmups (2) slot-by-slot executions before
  // CUDA graph capture is allowed. This ensures:
  //   1. All output NDArrays are allocated and shape-cached
  //   2. All intermediate device buffers have valid content
  //   3. cuBLAS algorithm selection is stable (same algo warmup→capture→replay)
  //   4. No pre-capture hacks needed (hasValueDependentShapeOps save/restore eliminated)
  //
  // This matches the TRITON path which uses Environment::tritonCaptureMinExec() = 2.
  // Using the same threshold for ALL capture modes eliminates mode-specific special cases.
  static constexpr int CAPTURE_MIN_WARMUPS = 2;

  bool shapeChanged = (seg.exec.cachedShapeKey != segShapeKey);

  if (seg.exec.executionCount < CAPTURE_MIN_WARMUPS || (shapeChanged && !seg.exec.compilationFailed)) {
    if (shapeChanged && seg.exec.replayHandle) {
      SegmentLifecycle::invalidateSegmentCaptures(this, seg, "cuda_graph_shape_change");
      platformResetGapCaches();
      platformResetBatchD2D();
    }
    std::unique_ptr<ShapeChangeWarmupGuard> warmupGuard;
    if (shapeChanged) {
      warmupGuard.reset(new ShapeChangeWarmupGuard(*this, seg.def.startSlot, seg.def.endSlot));
    }
    // After markVariable, plan-level executeCount_ stays high but segment
    // executionCount resets to 0. needsSync() checks executeCount_ (plan-level)
    // and returns false — but warmup after invalidation needs sync to pick up
    // fresh host-written external inputs (Java .assign() writes host then syncs
    // on default stream; without prepareSpecialUse, device data stays stale).
    // Force sync during segment-level warmup when plan is already past initial warmup.
    std::unique_ptr<SyncOverride> warmupSyncGuard;
    bool isPostMarkWarmup = (executeCount_ >= 2 && seg.exec.executionCount < CAPTURE_MIN_WARMUPS);
    if (isPostMarkWarmup) {
      warmupSyncGuard.reset(new SyncOverride(*this, "postMarkVariable_warmup"));
      // Diagnostic: log slot phase states during post-markVariable warmup.
      // This is the path where stale SEALED slots caused the step 0=step 1 bug.
      if (DSP_DIAG_ENABLED(EXECUTE)) {
        int sealedCount = 0, buildingCount = 0;
        for (int si = seg.def.startSlot; si <= seg.def.endSlot && si < numSlots_; si++) {
          if (slots_[si].slotPhase.isSealed()) sealedCount++;
          else buildingCount++;
        }
        DSP_DIAG(EXECUTE, "POST_MARK_WARMUP: seg[%d-%d] segExecCount=%d planExecCount=%d "
                 "slotPhase(sealed=%d building=%d) syncOverride=YES shapeChanged=%d",
                 seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
                 executeCount_, sealedCount, buildingCount, shapeChanged ? 1 : 0);
      }
    }
    Status warmupResult = Status::KERNEL_FAILURE;
    {
      struct WarmupAllocationTrackingGuard {
        bool previous;
        WarmupAllocationTrackingGuard() : previous(tl_dspWarmupAllocationTracking) {
          tl_dspWarmupAllocationBytes = 0;
          tl_dspWarmupAllocationCount = 0;
          tl_dspWarmupScratchBytes = 0;
          tl_dspWarmupAllocationTracking = true;
        }
        ~WarmupAllocationTrackingGuard() {
          tl_dspWarmupAllocationTracking = previous;
        }
      } warmupAllocationTracking;
      warmupResult = executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
    }
    if (warmupResult == Status::OK) {
      const size_t warmupAllocationBytes = tl_dspWarmupAllocationBytes > 0
          ? static_cast<size_t>(tl_dspWarmupAllocationBytes) : 0;
      const int warmupAllocationCount =
          tl_dspWarmupAllocationCount > 0 ? tl_dspWarmupAllocationCount : 0;
      // Declared device scratch (PointersManager requests) keeps the largest
      // sample, like the gross traffic below: capture replays the same requests.
      if (!seg.exec.warmupWorkspaceAllocationObserved ||
          tl_dspWarmupScratchBytes > seg.exec.warmupScratchBytes) {
        seg.exec.warmupScratchBytes = tl_dspWarmupScratchBytes;
      }
      if (!seg.exec.warmupWorkspaceAllocationObserved ||
          warmupAllocationBytes > seg.exec.warmupWorkspaceAllocationBytes ||
          (warmupAllocationBytes == seg.exec.warmupWorkspaceAllocationBytes &&
           warmupAllocationCount > seg.exec.warmupWorkspaceAllocationCount)) {
        seg.exec.warmupWorkspaceAllocationBytes = warmupAllocationBytes;
        seg.exec.warmupWorkspaceAllocationCount = warmupAllocationCount;
      }
      seg.exec.warmupWorkspaceAllocationObserved = true;
      DSP_DIAG_SEG(MEMORY, segIdx,
                   "warmup capture-workspace sample seg[%d-%d]: grossPoolRequests=%zu bytes count=%d "
                   "declaredScratch=%zu bytes",
                   seg.def.startSlot, seg.def.endSlot,
                   seg.exec.warmupWorkspaceAllocationBytes,
                   seg.exec.warmupWorkspaceAllocationCount,
                   seg.exec.warmupScratchBytes);

      // This key represents a successfully materialized warmup shape. It cannot
      // become replay-visible until capture installs a ready replay handle.
      seg.exec.cachedShapeKey = segShapeKey;
      dspSegIncrementExecCount(seg, "cuda-graph-warmup");

      // Staging buffer sync during warmup: handled by performPreReplaySync
      // in dispatchSegment (cross-stream + H2D + D2D staging, all tracked
      // via PreReplaySyncPhase). No inline sync needed here.
    }
    return warmupResult;
  }

  // Adaptive sighting-threshold churn gate: when this plan family has
  // previously experienced low-replay evictions (need > 1), require the shape
  // key to be sighted `need` times before paying CUDA graph capture cost.
  // Normal non-churning workloads stay at need == 1 and proceed immediately.
  {
    auto& sightingPolicy = CaptureSightingPolicy::instance();
    const uint64_t famKey = sightingPolicy.familyKeyForPlan(
        this, CaptureSightingPolicy::familyKey(
                  static_cast<uint64_t>(numSlots_), static_cast<int>(graphExecutionMode_)));
    if (sightingPolicy.needForFamily(famKey) > 1u &&
        !sightingPolicy.admitCapture(famKey, static_cast<uint64_t>(segShapeKey))) {
      DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                   "CAPTURE_SIGHTING_DEFERRED seg[%d-%d] shapeKey=%lld need=%u (churn backoff)",
                   seg.def.startSlot, seg.def.endSlot, (long long)segShapeKey,
                   (unsigned)sightingPolicy.needForFamily(famKey));
      SyncOverride deferredSightingSync(*this, "capture_sighting_deferred_sbs");
      auto deferredStatus = executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
      if (deferredStatus == Status::OK) {
        dspSegIncrementExecCount(seg, "cuda-graph-sighting-deferred");
      }
      return deferredStatus;
    }
  }

  // Lifecycle: warmup complete → advance segPhase to CAPTURING.
  // CUDA_GRAPHS mode skips the compile step (no JIT), so we go directly
  // from WARMUP → CAPTURING via skipCompileToCapturing(). The post-capture
  // markWarmupDone→markCompiled→markCaptured sequence (below, ~line 1166)
  // handles the legacy lifecycleState field transitions via SegmentLifecycle functions.
  // The segment is captured native-only (no compiler lane in CUDA_GRAPHS): one mechanism,
  // one name -- the label the native-only capture in executeSegmentWithGpuGraph and
  // CudaGraphReplayHandle::backendName() already publish.
  if (seg.exec.segPhase.needsWarmup()) {
    SegmentLifecycle::skipToCapturing(seg.exec, "CUDA",
                                     seg.def.startSlot, seg.def.endSlot);
  }

  // ── CAPTURE ──
  // PRE-CAPTURE LIFECYCLE ASSERTION: segment must be in BUILDING:CAPTURING sub-phase.
  // If it's not, something skipped a lifecycle step — fail loudly instead of silently
  // capturing with incorrect state.
  if (seg.exec.segPhase.isSealed()) {
    DSP_THROW_SEG(EXECUTE, seg.def.startSlot,
                  "LIFECYCLE VIOLATION: attempting CUDA graph capture on SEALED segment "
                  "seg[%d-%d]. Sealed segments must only REPLAY, not re-capture. "
                  "Call invalidateSegmentCaptures() before re-capture.",
                  seg.def.startSlot, seg.def.endSlot);
  }
  if (seg.exec.segPhase.isFailed()) {
    DSP_THROW_SEG(EXECUTE, seg.def.startSlot,
                  "LIFECYCLE VIOLATION: attempting CUDA graph capture on FAILED segment "
                  "seg[%d-%d]. Failed segments must slot-by-slot only.",
                  seg.def.startSlot, seg.def.endSlot);
  }

  // Phase enforcement: CUDA graph capture during REPLAYING means a phase management bug.
  // The plan should have been demoted before re-capture is needed.
  if (planLifecycle_.isReplaying()) {
    DSP_DIAG(COMPILE,
             "ERROR: CUDA graph capture triggered during REPLAYING phase for seg[%d-%d] "
             "(executionCount=%d, phase=%s). Capture must only happen during "
             "warmup/compile/capture phases. Demoting plan phase.",
             seg.def.startSlot, seg.def.endSlot, seg.exec.executionCount,
             planLifecycle_.displayName());
    REQUIRE_TRUE(false, 0,
                 "DSP phase contract violation: CUDA graph capture during REPLAYING phase "
                 "for seg[%d-%d]. Fix the phase management bug.",
                 seg.def.startSlot, seg.def.endSlot);
    demotePlanPhase(PlanPhase::SHAPES_FROZEN,
                    "CUDA graph capture triggered during REPLAYING phase");
  }
  // Phase enforcement: log if graph capture starts before pointers are stable.
  // This is informational — capture may still succeed on first try, but unstable
  // pointers mean the captured graph may need re-capture on the next execution.
  if (!planLifecycle_.isReplaying()) {
    DSP_DIAG(SEGMENT, "PHASE_INFO: graph capture starting for seg[%d-%d] at planPhase=%s "
              "(before SEALED). External/input addresses may still drift.",
              seg.def.startSlot, seg.def.endSlot, planLifecycle_.displayName());
  }

  if (seg.exec.replayHandle && seg.exec.cachedShapeKey != segShapeKey) {
    platformCleanupSegmentForRebuild(seg);
  }

  if (seg.exec.captureOomRetries > 0 &&
      seg.exec.executionCount < seg.exec.captureRetryAfterExec) {
    if (seg.exec.captureRehomePending) {
      return cudaGraphFailure(
          "CUDA capture rehome cannot be deferred after target staging for seg[%d-%d]",
          seg.def.startSlot, seg.def.endSlot);
    }
    // Keep the segment deferred until its bounded retry interval. This is a
    // successful no-op for the current execution: the previous warmup output
    // remains published, and the next invocation retries capture. There is no
    // slot-by-slot fallback and no permanent failure before retry exhaustion.
    dspSegIncrementExecCount(seg, "cuda-graph-capture-oom-wait");
    DSP_DIAG_SEG(MEMORY, segIdx,
                 "CUDA graph capture OOM deferred for seg[%d-%d] "
                 "(retry %d/%d, retryAfterExec=%d, currentExecCount=%d)",
                 seg.def.startSlot, seg.def.endSlot,
                 seg.exec.captureOomRetries, GraphSegment::maxOomRetries(),
                 seg.exec.captureRetryAfterExec, seg.exec.executionCount);
    return Status::OK;
  }

  // NOTE: The hasValueDependentShapeOps pre-capture warmup hack was REMOVED.
  // It existed to work around capturing after only 1 warmup step — it ran the model
  // a second time, saved/restored outputSlots_, decremented executionCount. This
  // created subtle state corruption: device memory contained the extra warmup's
  // results while pointers were restored to pre-warmup state.
  //
  // With CAPTURE_MIN_WARMUPS=2 (above), the segment naturally executes slot-by-slot
  // twice before capture, achieving the same goal without save/restore tricks.
  // The 2nd warmup naturally populates all output buffers with valid content that
  // the capture step can then correctly overwrite.

  cudaStream_t cudaStr = (stream != nullptr)
      ? *static_cast<cudaStream_t*>(stream) : nullptr;

  // Capture may replace output publications while it is being recorded. Keep
  // the normal capture rollback snapshot; device rehome itself is requested
  // here but performed by phaseReplay after the source dispatch unwinds.
  std::vector<NDArray*> preCapOutputSlots(
      outputSlots_, outputSlots_ + totalOutputSlots_);

  auto& scheduler = ::sd::cuda::CudaGraphScheduler::getInstance();

  int currentDevice = 0;
  cudaError_t currentDeviceErr = cudaGetDevice(&currentDevice);
  if (currentDeviceErr != cudaSuccess) {
    DSP_THROW_CUDA(COMPILE, currentDeviceErr,
                   "cudaGetDevice failed during graph capture setup for seg[%d-%d]",
                   seg.def.startSlot, seg.def.endSlot);
  }
  if (!scheduler.deviceSupportsGraphs(currentDevice)) {
    DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                  "device %d does not support CUDA graphs for seg[%d-%d]",
                  currentDevice, seg.def.startSlot, seg.def.endSlot);
  }

  // ── CAPTURE-HEADROOM ADMISSION (shared with every CUDA graph capture path) ──
  // Capture has not begun: no replay handle, cuBLAS capture workspace, or slot
  // phase has been touched for this attempt. A rehome transaction has already
  // staged this segment on its target device and cannot be deferred. On a
  // multi-GPU source device, record a headroom shortfall here so the
  // capture-rehome preflight below can admit a candidate GPU first; if no
  // candidate takes the segment, defer here with the same bounded retry
  // bookkeeping as the Triton paths.
  bool headroomRefused = false;
  std::string headroomRefusedDetail;
  {
    const CudaGraphCaptureHeadroom headroom = admitCudaGraphCaptureHeadroom(
        "cuda_graph_monolithic", seg.def.startSlot, seg.def.endSlot, 0, true);
    if (!headroom.admitted) {
      headroomRefusedDetail = describeCudaGraphCaptureHeadroom(headroom);
      if (seg.exec.captureRehomePending) {
        return cudaGraphFailure(
            "CUDA capture rehome target lacks capture headroom for seg[%d-%d]: %s",
            seg.def.startSlot, seg.def.endSlot, headroomRefusedDetail.c_str());
      }
      if (AffinityManager::numberOfDevices() <= 1 || seg.exec.replayHandle != nullptr) {
        if (!deferCudaGraphCaptureForHeadroom(seg, "CUDA GRAPH HEADROOM GATE",
                                              headroomRefusedDetail.c_str())) {
          DSP_THROW_SEG(MEMORY, seg.def.startSlot,
                        "CUDA GRAPH HEADROOM GATE: capture retry budget exhausted for "
                        "seg[%d-%d] (%s, retries=%d/%d)",
                        seg.def.startSlot, seg.def.endSlot, headroomRefusedDetail.c_str(),
                        seg.exec.captureOomRetries, GraphSegment::maxOomRetries());
        }
        SyncOverride deferredCaptureSync(*this, "capture_headroom_deferred_sbs");
        return executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
      }
      headroomRefused = true;
    }
  }

  // ── PRE-CAPTURE MEMORY CHECK ──
  size_t CONFIGURED_CAPTURE_WORKSPACE = static_cast<size_t>(sd::env_dspCaptureWorkspaceMb()) * 1024ULL * 1024ULL;
  const size_t CAPTURE_WORKSPACE_HEADROOM_BYTES = 256ULL * 1024 * 1024;
  const bool hasWarmupAllocationSample =
      segments_.size() > 1 && seg.exec.warmupWorkspaceAllocationObserved;
  // Declared device scratch (PointersManager::allocateDevMem requests observed in
  // warmup, 256-aligned): capture serves each request from the bump workspace and
  // throws when it does not fit (PointersManager.cu), so it is reserved on top of
  // the sizing policy for every plan shape -- single-segment plans included, and
  // never cut by the free-memory scale-down. The measured segmented target below
  // already contains these bytes in its gross sample, so it subtracts them first.
  const size_t reservedCaptureScratch =
      seg.exec.warmupWorkspaceAllocationObserved ? seg.exec.warmupScratchBytes : 0;
  auto addReservedCaptureScratch = [reservedCaptureScratch](size_t bytes) {
    return bytes <= ((size_t)-1) - reservedCaptureScratch ? bytes + reservedCaptureScratch
                                                          : (size_t)-1;
  };
  auto withoutReservedCaptureScratch = [reservedCaptureScratch](size_t bytes) {
    return bytes > reservedCaptureScratch ? bytes - reservedCaptureScratch : size_t{0};
  };
  size_t estimatedCaptureBytes = 0;
  for (int stepIdx = seg.def.startSlot; stepIdx <= seg.def.endSlot; stepIdx++) {
    NativeSlot& slot = slots_[stepIdx];
    for (int i = 0; i < slot.wiring.numOutputs; i++) {
      int slotIdx = slot.wiring.outputSlotIndices[i];
      if (slotIdx >= 0 && slotIdx < totalOutputSlots_ && outputSlots_[slotIdx] != nullptr) {
        estimatedCaptureBytes += outputSlots_[slotIdx]->lengthOf() *
                                 outputSlots_[slotIdx]->sizeOfT();
      }
    }
  }

  bool isOomRetry = (seg.exec.captureOomRetries > 0);
  if (!isOomRetry || seg.exec.captureRehomePending) {
    size_t gpuFree = 0, gpuTotal = 0;
    const cudaError_t initialInfoError = cudaMemGetInfo(&gpuFree, &gpuTotal);
    if (initialInfoError != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(initialInfoError, "cudaGraphCapture: cudaMemGetInfo failed");
      gpuFree = 0;
      gpuTotal = 0;
    }

    // Keep the historical estimate check when no warmup sample exists. For a
    // measured segmented capture, admission must cover the actual planned bump
    // workspace plus the allocator's execution headroom, not a fraction of output
    // tensor bytes that are already resident.
    bool measuredWorkspaceBudget = false;
    size_t requiredFree = estimatedCaptureBytes / 5;
    if (hasWarmupAllocationSample && CONFIGURED_CAPTURE_WORKSPACE > 0) {
      size_t adaptiveCeiling = CONFIGURED_CAPTURE_WORKSPACE;
      if (CONFIGURED_CAPTURE_WORKSPACE <= ((size_t)-1) / 4) {
        adaptiveCeiling = CONFIGURED_CAPTURE_WORKSPACE * 4;
      }
      // When warmup directly measured this segment's allocation traffic (e.g. a large
      // transformer backward pass), clamping below the observed bytes guarantees
      // CAPTURE_WORKSPACE_EXHAUSTED during capture. Allow measured samples up to half
      // of free GPU memory beyond headroom.
      if (gpuFree > CAPTURE_WORKSPACE_HEADROOM_BYTES) {
        const size_t freeHalfCeiling = (gpuFree - CAPTURE_WORKSPACE_HEADROOM_BYTES) / 2;
        if (freeHalfCeiling > adaptiveCeiling) {
          adaptiveCeiling = freeHalfCeiling;
        }
      }
      size_t measuredWorkspace = seg.exec.warmupWorkspaceAllocationBytes;
      const size_t allocationCount = static_cast<size_t>(
          std::max(0, seg.exec.warmupWorkspaceAllocationCount));
      const size_t maxSize = (size_t)-1;
      const size_t alignmentBytes = allocationCount <= maxSize / 256
          ? allocationCount * 256 : maxSize;
      measuredWorkspace = measuredWorkspace <= maxSize - alignmentBytes
          ? measuredWorkspace + alignmentBytes : maxSize;
      measuredWorkspace = withoutReservedCaptureScratch(measuredWorkspace);
      const size_t minimumSegmentWorkspace =
          std::min(static_cast<size_t>(32) * 1024 * 1024, adaptiveCeiling);
      measuredWorkspace = std::max(minimumSegmentWorkspace,
                                   std::min(measuredWorkspace, adaptiveCeiling));
      measuredWorkspace = addReservedCaptureScratch(measuredWorkspace);
      requiredFree = measuredWorkspace <= maxSize - CAPTURE_WORKSPACE_HEADROOM_BYTES
          ? measuredWorkspace + CAPTURE_WORKSPACE_HEADROOM_BYTES : maxSize;
      measuredWorkspaceBudget = true;
    } else {
      requiredFree = addReservedCaptureScratch(requiredFree);
    }
    auto& capturePool = memory::CudaMemoryPool::getInstance();
    const size_t configuredCublasWorkspace = !tl_cublasLtDisabled
        ? static_cast<size_t>(sd::env_dspCublasWorkspaceMb()) * 1024ULL * 1024ULL
        : 0;
    auto cublasWorkspaceNeed = [&](int device) {
      if (configuredCublasWorkspace == 0) return size_t{0};
      const auto found = cublasWorkspaces_.find(device);
      return found == cublasWorkspaces_.end() || found->second.first == nullptr ||
                     found->second.second < configuredCublasWorkspace
          ? configuredCublasWorkspace : size_t{0};
    };
    const size_t sourceCublasNeed = cublasWorkspaceNeed(currentDevice);
    size_t captureAdmissionBytes = sourceCublasNeed <= SIZE_MAX - requiredFree
        ? requiredFree + sourceCublasNeed : SIZE_MAX;
    size_t gpuFreeBeforeTrim = gpuFree;
    size_t poolUsedBeforeTrim = 0, poolReservedBeforeTrim = 0;
    size_t poolUsedAfterTrim = 0, poolReservedAfterTrim = 0;
    try {
      capturePool.getStats(currentDevice, poolUsedBeforeTrim, poolReservedBeforeTrim);
    } catch (...) {
      safeSetErrorContext(1, "CUDA graph capture: failed to query source pool statistics before trim");
      poolUsedBeforeTrim = 0;
      poolReservedBeforeTrim = 0;
    }
    poolUsedAfterTrim = poolUsedBeforeTrim;
    poolReservedAfterTrim = poolReservedBeforeTrim;
    if (captureAdmissionBytes > gpuFree) {
      capturePool.trimPool(currentDevice);
      const cudaError_t trimmedInfoError = cudaMemGetInfo(&gpuFree, &gpuTotal);
      if (trimmedInfoError != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(trimmedInfoError, "cudaGraphCapture: cudaMemGetInfo (post-trim) failed");
        gpuFree = 0;
      }
      try {
        capturePool.getStats(currentDevice, poolUsedAfterTrim, poolReservedAfterTrim);
      } catch (...) {
        safeSetErrorContext(1, "CUDA graph capture: failed to query source pool statistics after trim");
        poolUsedAfterTrim = 0;
        poolReservedAfterTrim = 0;
      }
      DSP_DIAG_SEG(MEMORY, segIdx,
                   "pre-capture source-pool trim seg[%d-%d] device=%d: free=%zu->%zuMB, "
                   "poolUsed=%zu->%zuMB, poolReserved=%zu->%zuMB",
                   seg.def.startSlot, seg.def.endSlot, currentDevice,
                   gpuFreeBeforeTrim / (1024 * 1024), gpuFree / (1024 * 1024),
                   poolUsedBeforeTrim / (1024 * 1024), poolUsedAfterTrim / (1024 * 1024),
                   poolReservedBeforeTrim / (1024 * 1024), poolReservedAfterTrim / (1024 * 1024));
    }
    if ((captureAdmissionBytes > gpuFree || headroomRefused) && seg.exec.replayHandle == nullptr &&
        !seg.exec.captureRehomePending) {
      std::unordered_set<int> segmentOutputSlots;
      std::unordered_set<DataBuffer*> segmentOutputBuffers;
      std::unordered_set<int> boundarySources;
      std::unordered_set<int> externalSources;
      bool unsupportedOutputContract = false;
      int unsupportedOutputSlot = -1;
      // Keep the fail-closed preflight diagnostic actionable without changing
      // its admission policy. Bits: untracked=0x001, target-device=0x002,
      // aliases-input=0x004, in-place=0x008, fused=0x010, output-view=0x020,
      // ownership-alias=0x040, external-input-alias=0x080, unstable-storage=0x100,
      // cross-segment-buffer=0x200.
      int unsupportedOutputReasonFlags = 0;
      int unsupportedOutputProducerStep = -1;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
        const NativeSlot& slot = slots_[s];
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          const int outputSlot = slot.wiring.outputSlotIndices[o];
          if (outputSlot < 0 || outputSlot >= totalOutputSlots_) {
            // Untracked outputs are owned by a separate plan-wide cache and are
            // not included in this segment's staged-output transaction.
            unsupportedOutputContract = true;
            unsupportedOutputSlot = outputSlot;
            unsupportedOutputReasonFlags = 0x001;
            unsupportedOutputProducerStep = s;
            continue;
          }
          segmentOutputSlots.insert(outputSlot);
          NDArray* output = outputSlots_[outputSlot];
          if (output != nullptr && output->dataBuffer() != nullptr)
            segmentOutputBuffers.insert(output->dataBuffer());
        }
      }

      // A zero-copy view can move with its segment only when it directly aliases
      // a distinct SLOT_OWNED output produced by this same segment. The parent
      // will be staged once; the view wrapper is rebuilt over that target owner.
      // External views, view chains, and views over another segment remain
      // explicitly unsupported.
      auto internalOwnedViewParent = [&](int outputSlot, NDArray* output) {
        if (output == nullptr || !output->isView() || slotOwnership_ == nullptr ||
            outputSlot < 0 || outputSlot >= totalOutputSlots_ ||
            slotOwnership_[outputSlot].ownership != BufferOwnership::VIEW_OF_SLOT)
          return -1;
        const int parentSlot = slotOwnership_[outputSlot].parentSlotIdx;
        if (parentSlot < 0 || parentSlot >= totalOutputSlots_ ||
            segmentOutputSlots.count(parentSlot) == 0 ||
            slotOwnership_[parentSlot].ownership != BufferOwnership::SLOT_OWNED)
          return -1;
        NDArray* parent = outputSlots_[parentSlot];
        // The migration cache copies a dense logical owner from offset zero. Do
        // not claim alias preservation for offset owners/views whose base-storage
        // extent is not represented by that copy contract.
        if (parent == nullptr || parent->isView() || parent->offset() != 0 ||
            output->offset() != 0 || parent->dataBuffer() == nullptr ||
            parent->dataBuffer() != output->dataBuffer() ||
            !shape::strideDescendingCAscendingF(parent->shapeInfo()))
          return -1;
        return parentSlot;
      };
      std::unordered_map<int, int> rehomedViewParentSlots;
      std::unordered_map<int, int> rehomedInPlaceParentSlots;
      // In-place fusion publishes the exact owner wrapper in a second output
      // slot. It can be rehomed only when that owner is a distinct SLOT_OWNED
      // output produced earlier in this same segment. External-source,
      // cross-segment, and non-identical aliases remain fail-closed.
      auto internalOwnedInPlaceParent = [&](const NativeSlot& slot,
                                             int outputSlot,
                                             NDArray* output) {
        if (!slot.isInPlaceFused() || output == nullptr || slotOwnership_ == nullptr ||
            outputSlot < 0 || outputSlot >= totalOutputSlots_ ||
            slotOwnership_[outputSlot].ownership != BufferOwnership::VIEW_OF_SLOT)
          return -1;
        const int parentSlot = slot.inPlaceSourceSlot();
        if (parentSlot < 0 || parentSlot >= totalOutputSlots_ ||
            segmentOutputSlots.count(parentSlot) == 0 ||
            slotOwnership_[outputSlot].parentSlotIdx != parentSlot ||
            slotOwnership_[parentSlot].ownership != BufferOwnership::SLOT_OWNED)
          return -1;
        const int parentProducer =
            dsp::findProducingStepForOutputSlot(slots_, numSlots_, parentSlot);
        NDArray* parent = outputSlots_[parentSlot];
        if (parentProducer < seg.def.startSlot || parentProducer > seg.def.endSlot ||
            parent == nullptr || parent->isView() || parent != output ||
            parent->dataBuffer() == nullptr || output->dataBuffer() != parent->dataBuffer())
          return -1;
        return parentSlot;
      };
      for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
        const NativeSlot& slot = slots_[s];
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          const int outputSlot = slot.wiring.outputSlotIndices[o];
          if (outputSlot < 0 || outputSlot >= totalOutputSlots_) continue;
          NDArray* output = outputSlots_[outputSlot];
          DataBuffer* outputBuffer = output != nullptr ? output->dataBuffer() : nullptr;
          int outputReasonFlags = 0;
          if (slots_[s].targetDeviceId >= 0 &&
              slots_[s].targetDeviceId != currentDevice) {
            outputReasonFlags |= 0x002;
          }
          const bool fusedAlias = slot.fusedChain.fusedChainLength > 1 ||
              slot.fusedChain.isFusedChainHead || slot.fusedChain.isFusedChainTail;
          bool supportedInternalFusedChain = false;
          if (fusedAlias) {
            int headStep = -1;
            if (slot.fusedChain.isFusedChainHead && slot.fusedChain.fusedChainLength > 1) {
              headStep = s;
            } else if (slot.fusedChain.isFusedChainTail) {
              for (int h = seg.def.startSlot; h < s && headStep < 0; h++) {
                if (slots_[h].fusedChain.isFusedChainHead && slots_[h].fusedChain.fusedChainLength > 1) {
                  for (int k = 0; k < slots_[h].fusedChain.fusedChainLength; k++) {
                    if (slots_[h].fusedChain.fusedChainSlots[k] == s) {
                      headStep = h;
                      break;
                    }
                  }
                }
              }
            }
            if (headStep >= seg.def.startSlot && headStep <= seg.def.endSlot) {
              const auto& chain = slots_[headStep].fusedChain;
              supportedInternalFusedChain = chain.isFusedChainHead && chain.fusedChainLength > 1;
              for (int k = 0; k < chain.fusedChainLength && supportedInternalFusedChain; k++) {
                const int memberStep = chain.fusedChainSlots[k];
                if (memberStep < seg.def.startSlot || memberStep > seg.def.endSlot) {
                  supportedInternalFusedChain = false;
                }
              }
            }
          }
          const bool ownershipAlias = slotOwnership_ != nullptr &&
              (slotOwnership_[outputSlot].ownership == BufferOwnership::VIEW_OF_SLOT ||
               slotOwnership_[outputSlot].ownership == BufferOwnership::VIEW_OF_WEIGHT);
          const int viewParentSlot = internalOwnedViewParent(outputSlot, output);
          const bool supportedInternalView = viewParentSlot >= 0;
          if (supportedInternalView)
            rehomedViewParentSlots[outputSlot] = viewParentSlot;
          const int inPlaceParentSlot =
              internalOwnedInPlaceParent(slot, outputSlot, output);
          const bool supportedInternalInPlace = inPlaceParentSlot >= 0;
          if (supportedInternalInPlace)
            rehomedInPlaceParentSlots[outputSlot] = inPlaceParentSlot;
          bool aliasesExternalInput = false;
          if (outputBuffer != nullptr && externalArrays != nullptr) {
            for (int e = 0; e < numExt; e++) {
              NDArray* external = externalArrays[e];
              if (external != nullptr && external->dataBuffer() == outputBuffer) {
                aliasesExternalInput = true;
                break;
              }
            }
          }
          const bool hasStableWarmupStorage = output != nullptr && !output->isEmpty() &&
              outputBuffer != nullptr &&
              (outputBuffer->special() != nullptr ||
               (outputBuffer->primary() != nullptr && outputBuffer->isPrimaryActual()));
          if (slot.aliasesInput() && !supportedInternalView && !supportedInternalInPlace)
            outputReasonFlags |= 0x004;
          if (slot.isInPlaceFused() && !supportedInternalInPlace)
            outputReasonFlags |= 0x008;
          if (fusedAlias && !supportedInternalFusedChain) outputReasonFlags |= 0x010;
          if (output != nullptr && output->isView() && !supportedInternalView)
            outputReasonFlags |= 0x020;
          if (ownershipAlias && !supportedInternalView && !supportedInternalInPlace)
            outputReasonFlags |= 0x040;
          if (aliasesExternalInput) outputReasonFlags |= 0x080;
          if (!hasStableWarmupStorage) outputReasonFlags |= 0x100;
          if (outputReasonFlags != 0) {
            unsupportedOutputContract = true;
            unsupportedOutputSlot = outputSlot;
            unsupportedOutputReasonFlags = outputReasonFlags;
            unsupportedOutputProducerStep = s;
          }
        }
      }
      // A plan-colored DataBuffer may also back a slot in another segment. A
      // prior capture can have baked that address, so rehome must reject such
      // shared storage rather than moving only one publication.
      for (int slotIndex = 0; slotIndex < totalOutputSlots_ &&
                              !unsupportedOutputContract; slotIndex++) {
        if (segmentOutputSlots.count(slotIndex) > 0) continue;
        NDArray* other = outputSlots_[slotIndex];
        if (other != nullptr && other->dataBuffer() != nullptr &&
            segmentOutputBuffers.count(other->dataBuffer()) > 0) {
          unsupportedOutputContract = true;
          unsupportedOutputSlot = slotIndex;
          unsupportedOutputReasonFlags = 0x200;
          unsupportedOutputProducerStep = -1;
        }
      }
      if (unsupportedOutputContract) {
        const char* producerOp = unsupportedOutputProducerStep >= 0 &&
                                 unsupportedOutputProducerStep < numSlots_
            ? slots_[unsupportedOutputProducerStep].ident.opName.c_str()
            : "cross-segment-or-untracked";
        DSP_DIAG_SEG(MEMORY, segIdx,
                     "CAPTURE_DEVICE_REHOME_REJECT: seg[%d-%d] output slot=%d "
                     "reasonFlags=0x%x producerStep=%d op=%s; "
                     "contract cannot be preserved by staging "
                     "(untracked=0x001 target-device=0x002 aliases-input=0x004 "
                     "in-place=0x008 fused=0x010 output-view=0x020 "
                     "ownership-alias=0x040 external-input-alias=0x080 "
                     "unstable-storage=0x100 cross-segment-buffer=0x200)",
                     seg.def.startSlot, seg.def.endSlot, unsupportedOutputSlot,
                     unsupportedOutputReasonFlags, unsupportedOutputProducerStep,
                     producerOp);
      }
      for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
        const NativeSlot& slot = slots_[s];
        for (int i = 0; i < slot.wiring.numInputs; i++) {
          const int source = slot.wiring.inputSourceIndices[i];
          if (source < 0) externalSources.insert(source);
          else if (source < totalOutputSlots_ &&
                   segmentOutputSlots.count(source) == 0)
            boundarySources.insert(source);
        }
      }

      auto locateArray = [](NDArray* array, int& device, bool& managed) {
        device = -1;
        managed = false;
        if (array == nullptr || array->dataBuffer() == nullptr) return;
        void* pointer = array->dataBuffer()->special();
        if (pointer == nullptr) return;
        cudaPointerAttributes attributes;
        const cudaError_t error = cudaPointerGetAttributes(&attributes, pointer);
        if (error != cudaSuccess) {
          DebugHelper::clearExpectedCudaError(error, "locateArray: cudaPointerGetAttributes failed");
          return;
        }
        if (attributes.type == cudaMemoryTypeManaged) {
          managed = true;
        } else if (attributes.type == cudaMemoryTypeDevice) {
          device = attributes.device;
        }
      };
      auto logicalBytes = [](NDArray* array, size_t& bytes) {
        bytes = 0;
        if (array == nullptr || array->isEmpty()) return true;
        const LongType length = array->lengthOf();
        const size_t elementBytes = array->sizeOfT();
        if (length < 0 || elementBytes == 0 ||
            static_cast<unsigned long long>(length) >
                static_cast<unsigned long long>(SIZE_MAX / elementBytes))
          return false;
        bytes = static_cast<size_t>(length) * elementBytes;
        return true;
      };
      auto hasReusableMigrationCopy = [&](int candidate, int sourceIndex,
                                           NDArray* source, size_t bytes) {
        if (source == nullptr) return false;
        const uint64_t key = (static_cast<uint64_t>(candidate) << 32) |
                             static_cast<uint32_t>(sourceIndex);
        auto found = migrationBuffers_.find(key);
        if (found == migrationBuffers_.end()) return false;
        NDArray* copy = found->second;
        return copy != nullptr && copy->dataBuffer() != nullptr &&
               copy->dataBuffer()->isValid() && !copy->dataBuffer()->isClosed() &&
               copy->dataBuffer()->deviceId() == candidate &&
               copy->dataType() == source->dataType() && copy->offset() == 0 &&
               copy->dataBuffer()->getLenInBytes() >= bytes &&
               shape::strideDescendingCAscendingF(copy->shapeInfo()) &&
               shape::equalsSoft(copy->shapeInfo(), source->shapeInfo());
      };

      int deviceCount = 0;
      const cudaError_t countError = cudaGetDeviceCount(&deviceCount);
      if (countError != cudaSuccess) DebugHelper::clearExpectedCudaError(countError, "cudaGetDeviceCount failed");
      int bestCandidate = -1;
      size_t bestRemainingBytes = 0;
      size_t bestCandidateStageBytes = 0;
      size_t bestCandidateFreeBytes = 0;
      size_t bestCandidateCublasNeed = 0;

      for (int candidate = 0;
           countError == cudaSuccess && !unsupportedOutputContract && candidate < deviceCount;
           candidate++) {
        if (candidate == currentDevice) continue;
        if (!scheduler.deviceSupportsGraphs(candidate)) continue;

        size_t stageBytes = 0;
        std::unordered_map<int, size_t> sourceViewPeaks;
        bool eligible = true;
        auto addStageBytes = [&](size_t bytes) {
          if (bytes > SIZE_MAX - stageBytes) eligible = false;
          else stageBytes += bytes;
        };
        auto estimateCopy = [&](int sourceIndex, NDArray* array,
                                bool externalSource, int externalIndex) {
          if (!eligible || array == nullptr || array->isEmpty()) return;
          int sourceDevice = -1;
          bool managed = false;
          locateArray(array, sourceDevice, managed);
          size_t bytes = 0;
          if (!logicalBytes(array, bytes)) {
            eligible = false;
            return;
          }

          const bool managedExternal = externalSource &&
              isDeviceManagedExternalInput(externalIndex, array);
          const bool writableExternalState = externalSource && !managedExternal &&
              externalIndex >= 0 &&
              externalIndex < static_cast<int>(externalInputIsVariable_.size()) &&
              externalIndex < static_cast<int>(externalInputIsPlaceholder_.size()) &&
              externalInputIsVariable_[externalIndex] &&
              !externalInputIsPlaceholder_[externalIndex];
          if (writableExternalState) {
            DataBuffer* sourceBuffer = array->dataBuffer();
            const size_t storageBytes = sourceBuffer != nullptr
                ? sourceBuffer->getLenInBytes() : 0;
            NDArray* staging = nullptr;
            if (candidate == 0) {
              staging = placeholderStagingBuffers_ != nullptr
                  ? placeholderStagingBuffers_[externalIndex] : nullptr;
            } else {
              auto stagingIt = deviceStagingBuffers_.find(candidate);
              if (stagingIt != deviceStagingBuffers_.end() &&
                  externalIndex < static_cast<int>(stagingIt->second.size()))
                staging = stagingIt->second[externalIndex];
            }
            if (sourceBuffer == nullptr || storageBytes < bytes ||
                (sourceDevice >= 0 && sourceBuffer->deviceId() != sourceDevice)) {
              eligible = false;
              return;
            }
            if (staging != nullptr) {
              DataBuffer* stagingBuffer = staging->dataBuffer();
              // Layout, not the legacy element-wise-stride word: an op's output and
              // a fresh array with the same layout share the plan and its staging.
              const LongType* stagingShape = staging->shapeInfo();
              const LongType* inputShape = array->shapeInfo();
              const bool sameLayout =
                  shape::haveSameShapeAndStrides(stagingShape, inputShape) &&
                  ArrayOptions::dataType(stagingShape) == ArrayOptions::dataType(inputShape) &&
                  shape::order(stagingShape) == shape::order(inputShape) &&
                  shape::isEmptyConst(stagingShape) == shape::isEmptyConst(inputShape);
              if (stagingBuffer == nullptr || !stagingBuffer->isValid() ||
                  stagingBuffer->isClosed() || stagingBuffer->deviceId() != candidate ||
                  stagingBuffer->getLenInBytes() != storageBytes ||
                  staging->offset() != array->offset() || !sameLayout) {
                eligible = false;
              }
            } else if (sourceBuffer->deviceId() == candidate) {
              if ((!managed && sourceDevice < 0) ||
                  (sourceDevice >= 0 && sourceDevice != candidate))
                eligible = false;
            } else if (sourceBuffer->deviceId() < 0) {
              eligible = false;
            } else {
              addStageBytes(storageBytes);
            }
            return;
          }
          if (managedExternal && isExternalInputWrittenInPlace(externalIndex)) {
            // In-place written device-managed state must remain caller-owned; it
            // may be consumed by the target graph only when unified memory or a
            // supported peer mapping makes the existing pointer addressable.
            // Read-only device-managed weights/variables (both device-resident
            // non-peer and host-current) fall through to the staging-copy estimate
            // below so migrateSlotInputsToTargetDevice can replicate them onto
            // candidate without peer access or mutating the caller's buffer.
            if (managed || sourceDevice == candidate) return;
            if (sourceDevice < 0) {
              eligible = false;
              return;
            }
            int canAccess = 0;
            const cudaError_t peerError =
                cudaDeviceCanAccessPeer(&canAccess, candidate, sourceDevice);
            if (peerError != cudaSuccess) DebugHelper::clearExpectedCudaError(peerError, "cudaDeviceCanAccessPeer failed");
            if (peerError != cudaSuccess || !canAccess) eligible = false;
            return;
          }
          const bool segmentOutput = !externalSource &&
              segmentOutputSlots.count(sourceIndex) > 0;
          if (managed && segmentOutput) {
            // A managed warmup output cannot be rebound to the target graph's
            // device-local publication by the current staging helper.
            eligible = false;
            return;
          }
          if (!managed && sourceDevice == candidate) return;
          if (!managed &&
              hasReusableMigrationCopy(candidate, sourceIndex, array, bytes)) return;
          if (managed && array->isView()) {
            // The source placement for a managed view is not represented by a
            // device-pointer attribute, so its materialization capacity cannot
            // be checked conservatively.
            eligible = false;
            return;
          }
          addStageBytes(bytes);
          if (array->isView()) {
            if (sourceDevice < 0) {
              eligible = false;
              return;
            }
            if (sourceDevice != candidate) {
              auto& viewBytesTotal = sourceViewPeaks[sourceDevice];
              if (bytes > SIZE_MAX - viewBytesTotal) {
                eligible = false;
                return;
              }
              viewBytesTotal += bytes;
            }
          }
        };

        // Include every segment output, including terminal outputs, because the
        // captured graph needs a stable target-device address for each one.
        for (const int outputSlot : segmentOutputSlots) {
          // Direct views and exact-wrapper in-place aliases share their owner's
          // candidate allocation. Charge and stage the SLOT_OWNED parent once.
          if (rehomedViewParentSlots.count(outputSlot) > 0 ||
              rehomedInPlaceParentSlots.count(outputSlot) > 0) continue;
          estimateCopy(outputSlot, outputSlots_[outputSlot], false, -1);
        }
        for (const int sourceSlot : boundarySources) {
          estimateCopy(sourceSlot, outputSlots_[sourceSlot], false, -1);
        }
        for (const int source : externalSources) {
          const int externalIndex = -(source + 1);
          if (externalIndex < 0 || externalIndex >= numExt ||
              externalArrays == nullptr) {
            eligible = false;
            continue;
          }
          NDArray* array = externalArrays[externalIndex];
          estimateCopy(source, array, true, externalIndex);

          // performPreReplaySync also needs a stable per-device replica for a
          // variable placeholder. Reserve its bytes separately from the
          // segment-boundary migration copy above.
          if (eligible && array != nullptr && !array->isEmpty() &&
              externalIndex < static_cast<int>(externalInputIsVariable_.size()) &&
              externalIndex < static_cast<int>(externalInputIsPlaceholder_.size()) &&
              externalInputIsVariable_[externalIndex] &&
              externalInputIsPlaceholder_[externalIndex]) {
            NDArray* staging = nullptr;
            if (candidate == 0 && placeholderStagingBuffers_ != nullptr) {
              staging = placeholderStagingBuffers_[externalIndex];
            } else if (candidate != 0) {
              auto stagingIt = deviceStagingBuffers_.find(candidate);
              if (stagingIt != deviceStagingBuffers_.end() &&
                  externalIndex < static_cast<int>(stagingIt->second.size()))
                staging = stagingIt->second[externalIndex];
            }
            size_t bytes = 0;
            if (!logicalBytes(array, bytes)) {
              eligible = false;
            } else if (staging == nullptr || staging->dataBuffer() == nullptr ||
                       !staging->dataBuffer()->isValid() ||
                       staging->dataBuffer()->deviceId() != candidate ||
                       staging->dataBuffer()->getLenInBytes() < bytes) {
              addStageBytes(bytes);
            }
          }
        }
        if (!eligible ||
            stageBytes > static_cast<size_t>(std::numeric_limits<LongType>::max()) ||
            !memory::MemoryCounter::getInstance().validateDevice(
                candidate, static_cast<LongType>(stageBytes))) {
          DSP_DIAG_SEG(MEMORY, segIdx,
                       "CAPTURE_DEVICE_REHOME_REJECT: seg[%d-%d] candidateRuntimeDevice=%d "
                       "stageBytes=%zu logicalLimitOrInputSupport=%s",
                       seg.def.startSlot, seg.def.endSlot, candidate, stageBytes,
                       eligible ? "limit" : "unsupported-input-or-overflow");
          continue;
        }

        bool sourceViewCapacityOk = true;
        for (const auto& [sourceDevice, viewBytes] : sourceViewPeaks) {
          size_t viewFree = 0, viewTotal = 0;
          size_t viewPoolUsed = 0, viewPoolReserved = 0;
          const int savedDevice = currentDevice;
          const cudaError_t bindError = cudaSetDevice(sourceDevice);
          const cudaError_t viewInfoError = bindError == cudaSuccess
              ? cudaMemGetInfo(&viewFree, &viewTotal) : bindError;
          try {
            capturePool.getStats(sourceDevice, viewPoolUsed, viewPoolReserved);
          } catch (...) {
            safeSetErrorContext(1, "CUDA graph capture: failed to query view source pool statistics");
            viewPoolUsed = 0;
            viewPoolReserved = 0;
          }
          const size_t viewReusable = viewPoolReserved > viewPoolUsed
              ? viewPoolReserved - viewPoolUsed : 0;
          size_t viewAvailable = viewFree;
          if (viewReusable <= SIZE_MAX - viewAvailable) viewAvailable += viewReusable;
          const bool logicalViewCapacity =
              viewBytes <= static_cast<size_t>(std::numeric_limits<LongType>::max()) &&
              memory::MemoryCounter::getInstance().validateDevice(
                  sourceDevice, static_cast<LongType>(viewBytes));
          const cudaError_t restoreError = cudaSetDevice(savedDevice);
          if (viewInfoError != cudaSuccess || restoreError != cudaSuccess ||
              !logicalViewCapacity || viewAvailable < viewBytes) {
            if (restoreError != cudaSuccess) {
              DebugHelper::clearExpectedCudaError(restoreError, "cudaSetDevice (view restore) failed");
            }
            sourceViewCapacityOk = false;
            break;
          }
        }
        if (!sourceViewCapacityOk) {
          DSP_DIAG_SEG(MEMORY, segIdx,
                       "CAPTURE_DEVICE_REHOME_REJECT: seg[%d-%d] candidateRuntimeDevice=%d "
                       "source-side view materialization does not fit",
                       seg.def.startSlot, seg.def.endSlot, candidate);
          continue;
        }

        const size_t candidateCublasNeed = cublasWorkspaceNeed(candidate);
        // The redispatched capture on the target passes the shared capture-headroom
        // gate without a deferral option, so the target must keep that margin too.
        const size_t candidateHeadroomNeed = cudaGraphCaptureSafetyBytes();
        if (stageBytes > SIZE_MAX - requiredFree ||
            stageBytes + requiredFree > SIZE_MAX - candidateCublasNeed ||
            stageBytes + requiredFree + candidateCublasNeed >
                SIZE_MAX - candidateHeadroomNeed) {
          continue;
        }
        const size_t candidateNeed =
            stageBytes + requiredFree + candidateCublasNeed + candidateHeadroomNeed;
        size_t candidateFree = 0, candidateTotal = 0;
        size_t candidatePoolUsed = 0, candidatePoolReserved = 0;
        const int savedDevice = currentDevice;
        const cudaError_t bindError = cudaSetDevice(candidate);
        const cudaError_t candidateInfoError = bindError == cudaSuccess
            ? cudaMemGetInfo(&candidateFree, &candidateTotal) : bindError;
        try {
          capturePool.getStats(candidate, candidatePoolUsed,
                               candidatePoolReserved);
        } catch (...) {
          safeSetErrorContext(1, "CUDA graph capture: failed to query candidate pool statistics");
          candidatePoolUsed = 0;
          candidatePoolReserved = 0;
        }
        const cudaError_t restoreError = cudaSetDevice(savedDevice);
        const size_t candidateReusable = candidatePoolReserved > candidatePoolUsed
            ? candidatePoolReserved - candidatePoolUsed : 0;
        size_t candidateAvailable = candidateFree;
        if (candidateReusable <= SIZE_MAX - candidateAvailable)
          candidateAvailable += candidateReusable;
        if (candidateInfoError != cudaSuccess || restoreError != cudaSuccess ||
            candidateAvailable < candidateNeed) {
          if (restoreError != cudaSuccess) {
            DebugHelper::clearExpectedCudaError(restoreError, "cudaSetDevice (candidate restore) failed");
          }
          DSP_DIAG_SEG(MEMORY, segIdx,
                       "CAPTURE_DEVICE_REHOME_REJECT: seg[%d-%d] candidateRuntimeDevice=%d "
                       "stage=%zu requiredFree=%zu cublas=%zu available=%zu",
                       seg.def.startSlot, seg.def.endSlot, candidate, stageBytes,
                       requiredFree, candidateCublasNeed, candidateAvailable);
          continue;
        }
        const size_t remaining = candidateAvailable - candidateNeed;
        if (bestCandidate < 0 || remaining > bestRemainingBytes) {
          bestCandidate = candidate;
          bestRemainingBytes = remaining;
          bestCandidateStageBytes = stageBytes;
          bestCandidateFreeBytes = candidateFree;
          bestCandidateCublasNeed = candidateCublasNeed;
        }
      }

      if (bestCandidate >= 0) {
        // Do not change devices or stream state from inside dispatch: the
        // caller owns that segment's stream/TLS scope. phaseReplay consumes
        // this request only after the source-device dispatch and staging cleanup
        // have unwound, then rebinds and redispatches at the outer boundary.
        seg.exec.captureRehomeSourceDevice = currentDevice;
        seg.exec.captureRehomeTargetDevice = bestCandidate;
        DSP_DIAG_SEG(MEMORY, segIdx,
                     "CAPTURE_DEVICE_REHOME_REQUEST: seg[%d-%d] sourceRuntimeDevice=%d "
                     "candidateRuntimeDevice=%d stage=%zu candidateFree=%zu "
                     "remainingAfterAdmission=%zu requiredFree=%zu cublas=%zu",
                     seg.def.startSlot, seg.def.endSlot, currentDevice, bestCandidate,
                     bestCandidateStageBytes, bestCandidateFreeBytes,
                     bestRemainingBytes, requiredFree, bestCandidateCublasNeed);
        return Status::MAYBE;
      }
    }
    if (headroomRefused) {
      if (!deferCudaGraphCaptureForHeadroom(seg, "CUDA GRAPH HEADROOM GATE",
                                            headroomRefusedDetail.c_str())) {
        DSP_THROW_SEG(MEMORY, seg.def.startSlot,
                      "CUDA GRAPH HEADROOM GATE: capture retry budget exhausted for "
                      "seg[%d-%d] (%s, retries=%d/%d)",
                      seg.def.startSlot, seg.def.endSlot, headroomRefusedDetail.c_str(),
                      seg.exec.captureOomRetries, GraphSegment::maxOomRetries());
      }
      SyncOverride deferredCaptureSync(*this, "capture_headroom_deferred_sbs");
      return executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
    }
    if (captureAdmissionBytes > gpuFree) {
      const size_t currentPlanOwnedBytes = estimatedOwnedBytes();
      const size_t currentPlanOwnedArrayCount = planOwnedArrays_.size();
      const size_t currentPlanSegmentCount = segments_.size();
      // Never turn capture-capacity rejection into slot-by-slot execution: that
      // would use a different execution contract and can touch stale cross-device
      // warmup pointers. The only retry here is the transactional, fully staged
      // candidate path above; if it cannot pass final admission, fail closed.
      const size_t poolReusableAfterTrim = poolReservedAfterTrim > poolUsedAfterTrim
          ? poolReservedAfterTrim - poolUsedAfterTrim
          : 0;
      const size_t admittedCublasBytes = captureAdmissionBytes >= requiredFree
          ? captureAdmissionBytes - requiredFree : SIZE_MAX;
      DSP_DIAG_SEG(MEMORY, segIdx,
                    "insufficient GPU memory for graph capture seg[%d-%d] (%d ops): "
                    "requiredFree=%zuMB workspaceHeadroom=%zuMB cublas=%zuMB basis=%s "
                    "workingSet=%zuMB > free %zuMB "
                    "(preTrimFree=%zuMB, poolUsed=%zuMB, poolReserved=%zuMB, poolReusable=%zuMB, total %zuMB) "
                    "currentPlan=%p planOwned=%zuMB ownedArrays=%zu segments=%zu "
                    "— returning KERNEL_FAILURE (memory-budget segmentation should prevent this)",
                    seg.def.startSlot, seg.def.endSlot, seg.def.endSlot - seg.def.startSlot + 1,
                    captureAdmissionBytes / (1024 * 1024),
                    requiredFree / (1024 * 1024), admittedCublasBytes / (1024 * 1024),
                    measuredWorkspaceBudget ? "warmupWorkspace+headroom" : "20% output estimate",
                    estimatedCaptureBytes / (1024 * 1024),
                    gpuFree / (1024 * 1024),
                    gpuFreeBeforeTrim / (1024 * 1024),
                    poolUsedAfterTrim / (1024 * 1024),
                    poolReservedAfterTrim / (1024 * 1024),
                    poolReusableAfterTrim / (1024 * 1024),
                    gpuTotal / (1024 * 1024),
                    static_cast<void*>(this), currentPlanOwnedBytes / (1024 * 1024),
                    currentPlanOwnedArrayCount, currentPlanSegmentCount);
      return cudaGraphFailure(
          "CUDA graph capture memory check failed for seg[%d-%d]: "
          "requiredFree=%zuMB workspaceHeadroom=%zuMB cublas=%zuMB basis=%s, "
          "gpuFree=%zuMB (preTrimFree=%zuMB, poolUsed=%zuMB, "
          "poolReserved=%zuMB, poolReusable=%zuMB), workingSet=%zuMB, gpuTotal=%zuMB, "
          "plan=%p planOwned=%zuMB ownedArrays=%zu segments=%zu",
          seg.def.startSlot, seg.def.endSlot, captureAdmissionBytes / (1024 * 1024),
          requiredFree / (1024 * 1024), admittedCublasBytes / (1024 * 1024),
          measuredWorkspaceBudget ? "warmupWorkspace+headroom" : "20% output estimate",
          gpuFree / (1024 * 1024), gpuFreeBeforeTrim / (1024 * 1024),
          poolUsedAfterTrim / (1024 * 1024), poolReservedAfterTrim / (1024 * 1024),
          poolReusableAfterTrim / (1024 * 1024),
          estimatedCaptureBytes / (1024 * 1024),
          gpuTotal / (1024 * 1024), static_cast<void*>(this),
          currentPlanOwnedBytes / (1024 * 1024), currentPlanOwnedArrayCount,
          currentPlanSegmentCount);
    }
  }

  // This recorder captures native slots, not the JIT artifact the segment
  // may have owned before a capture-only invalidation.
  // Preserve any prior CUDA replay handle's executable graph across recapture
  // so instantiateOrUpdateFrom() can patch it in place via cudaGraphExecUpdate
  // when topology matches (release its large workspace first to avoid doubling
  // peak GPU memory during capture).
  std::unique_ptr<GraphReplayHandle> priorReplayHandleForUpdate;
  if (seg.exec.replayHandle != nullptr) {
    auto* priorCudaReplay = dynamic_cast<CudaGraphReplayHandle*>(seg.exec.replayHandle.get());
    if (priorCudaReplay != nullptr && priorCudaReplay->getDeviceId() == currentDevice &&
        priorCudaReplay->getNativeHandle() != nullptr &&
        priorCudaReplay->getNativeHandle()->getGraphExec() != nullptr) {
      priorCudaReplay->releaseWorkspace(nullptr, seg.def.startSlot);
      priorReplayHandleForUpdate = std::move(seg.exec.replayHandle);
    }
  }
  seg.emittedReplayArtifactOwner = nullptr;
  seg.exec.replayHandle = GraphReplayFactory::create(ReplayBackend::CUDA, currentDevice);
  auto* cudaReplay = static_cast<CudaGraphReplayHandle*>(seg.exec.replayHandle.get());
  auto* handle = cudaReplay->getNativeHandle();

  // No specific checked call precedes this (segment capture setup is just
  // starting); report whatever is pending instead of discarding it silently,
  // then clear so this new capture attempt starts clean.
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "cuda_graph_capture: pending CUDA error before starting a new capture attempt");

  // In deterministic mode (tl_cublasLtDisabled), setCublasWorkspaceForCapture
  // will clear the workspace, so skip the allocation entirely to save GPU memory.
  if (!tl_cublasLtDisabled) {
    const size_t CUBLAS_WORKSPACE_SIZE = sd::env_dspCublasWorkspaceMb() * 1024ULL * 1024ULL;
    ensureCublasWorkspace(CUBLAS_WORKSPACE_SIZE);
  }
  setCublasWorkspaceForCapture(stream);

  MmulHelper::resetCastCacheIndices();

  std::vector<std::pair<int, NDArray*>> savedExternalInputs;
  std::vector<std::pair<int, NDArray*>> savedOutputSlots;

  std::vector<SlotPhase> savedSlotPhases(seg.def.endSlot - seg.def.startSlot + 1);
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
    savedSlotPhases[s - seg.def.startSlot] = slots_[s].slotPhase;
    if (slots_[s].slotPhase.isSealed() && !slots_[s].slotPhase.isConstant) {
      slots_[s].slotPhase.unseal(); slots_[s].slotPhase.shapeCacheValid = true;  // PRIMARY: demote for capture
    }
  }

  cudaStream_t resolvedCaptureStream = cudaStr;
  if (resolvedCaptureStream == nullptr) {
    auto* defaultStreamPtr = LaunchContext::defaultContext()->getCudaStream();
    if (defaultStreamPtr != nullptr) {
      resolvedCaptureStream = *defaultStreamPtr;
    }
  }

  // Allocate capture workspace. Single-segment and unknown-size captures keep
  // the configured default. A segmented plan retains one workspace per replay
  // handle for graph lifetime, so use the segment-local output estimate for each
  // known segment instead of reserving the full default repeatedly. Bound the
  // estimate and then scale down to available GPU memory. Trim cached pool
  // buffers before sizing. Read config dynamically for request/test overrides.
  DSP_DIAG_SEG(MEMORY, segIdx, "capture workspace check seg[%d-%d]: ptr=%p bytes=%zu",
               seg.def.startSlot, seg.def.endSlot, seg.exec.replayHandle->getWorkspacePtr(), seg.exec.replayHandle->getWorkspaceBytes());
  if (seg.exec.replayHandle->getWorkspacePtr() == nullptr) {
    int deviceId = 0;
    cudaGetDevice(&deviceId);

    // Trim pool first to reclaim cached memory before workspace allocation.
    // The pool reports reserved memory as "used" to cudaMemGetInfo, but trim
    // releases it back to the driver, making it available for cudaMalloc.
    memory::CudaMemoryPool::getInstance().trimPool(deviceId);

    // Query actual free memory and scale workspace to fit.
    // Reserve at least 256MB headroom for kernel temporaries + cuBLAS workspace.
    size_t gpuFree = 0, gpuTotal = 0;
    cudaMemGetInfo(&gpuFree, &gpuTotal);
    size_t headroom = CAPTURE_WORKSPACE_HEADROOM_BYTES;
    size_t workspaceSize = CONFIGURED_CAPTURE_WORKSPACE;
    if (CONFIGURED_CAPTURE_WORKSPACE > 0 &&
        (estimatedCaptureBytes > 0 || hasWarmupAllocationSample)) {
      size_t adaptiveCeiling = CONFIGURED_CAPTURE_WORKSPACE;
      if (CONFIGURED_CAPTURE_WORKSPACE <= ((size_t)-1) / 4) {
        adaptiveCeiling = CONFIGURED_CAPTURE_WORKSPACE * 4;
      }
      const size_t workspaceEstimateDivisor = segments_.size() > 1 ? 3 : 4;
      size_t workingSetWorkspace = estimatedCaptureBytes / workspaceEstimateDivisor;
      if (workingSetWorkspace > adaptiveCeiling) {
        workingSetWorkspace = adaptiveCeiling;
      }
      if (segments_.size() > 1) {
        size_t segmentWorkspaceTarget = workingSetWorkspace;
        size_t segmentCeiling = adaptiveCeiling;
        const char* targetBasis = "output-byte estimate";
        if (hasWarmupAllocationSample) {
          segmentWorkspaceTarget = seg.exec.warmupWorkspaceAllocationBytes;
          const size_t allocationCount = static_cast<size_t>(
              std::max(0, seg.exec.warmupWorkspaceAllocationCount));
          const size_t maxSize = (size_t)-1;
          const size_t alignmentBytes = allocationCount <= maxSize / 256
              ? allocationCount * 256
              : maxSize;
          segmentWorkspaceTarget = segmentWorkspaceTarget <= maxSize - alignmentBytes
              ? segmentWorkspaceTarget + alignmentBytes
              : maxSize;
          // The declared scratch inside the gross sample is reserved separately
          // after the scale-down below; do not count it twice.
          segmentWorkspaceTarget = withoutReservedCaptureScratch(segmentWorkspaceTarget);
          if (gpuFree > headroom) {
            const size_t freeHalfCeiling = (gpuFree - headroom) / 2;
            if (freeHalfCeiling > segmentCeiling) {
              segmentCeiling = freeHalfCeiling;
            }
          }
          targetBasis = "warmup allocation traffic";
        }
        const size_t minimumSegmentWorkspace =
            std::min(static_cast<size_t>(32) * 1024 * 1024, segmentCeiling);
        workspaceSize = std::max(minimumSegmentWorkspace,
                                 std::min(segmentWorkspaceTarget, segmentCeiling));
        DSP_DIAG_SEG(MEMORY, segIdx,
                     "segmented capture workspace target seg[%d-%d]: basis=%s "
                     "configured=%zuMB outputEstimate=%zuMB warmupGross=%zuMB count=%d "
                     "target=%zuMB ceiling=%zuMB",
                     seg.def.startSlot, seg.def.endSlot, targetBasis,
                     CONFIGURED_CAPTURE_WORKSPACE / (1024*1024),
                     estimatedCaptureBytes / (1024*1024),
                     seg.exec.warmupWorkspaceAllocationBytes / (1024*1024),
                     seg.exec.warmupWorkspaceAllocationCount,
                     workspaceSize / (1024*1024),
                     segmentCeiling / (1024*1024));
      } else if (workingSetWorkspace > workspaceSize) {
        DSP_DIAG_SEG(MEMORY, segIdx,
                     "capture workspace grown from segment working set: configured=%zuMB "
                     "workingSet=%zuMB requested=%zuMB ceiling=%zuMB",
                     CONFIGURED_CAPTURE_WORKSPACE / (1024*1024),
                     estimatedCaptureBytes / (1024*1024),
                     workingSetWorkspace / (1024*1024),
                     adaptiveCeiling / (1024*1024));
        workspaceSize = workingSetWorkspace;
      }
    }
    if (isOomRetry && CONFIGURED_CAPTURE_WORKSPACE > 0) {
      size_t retryWorkspace = CONFIGURED_CAPTURE_WORKSPACE;
      for (int r = 0; r < seg.exec.captureOomRetries && retryWorkspace <= ((size_t)-1) / 2; r++) {
        retryWorkspace *= 2;
      }
      if (retryWorkspace > workspaceSize) {
        DSP_DIAG_SEG(MEMORY, segIdx,
                     "capture workspace grown for retry %d/%d: %zuMB -> %zuMB",
                     seg.exec.captureOomRetries, GraphSegment::maxOomRetries(),
                     workspaceSize / (1024*1024), retryWorkspace / (1024*1024));
        workspaceSize = retryWorkspace;
      }
    }
    if (gpuFree > headroom) {
      size_t availableForWs = gpuFree - headroom;
      if (availableForWs < workspaceSize) {
        workspaceSize = availableForWs;
        DSP_DIAG_SEG(MEMORY, segIdx,
                     "capture workspace scaled down: gpuFree=%zuMB headroom=%zuMB → workspace=%zuMB (max=%zuMB)",
                     gpuFree / (1024*1024), headroom / (1024*1024),
                     workspaceSize / (1024*1024), CONFIGURED_CAPTURE_WORKSPACE / (1024*1024));
      }
    } else {
      // Preserve the existing minimum viable workspace for single/unknown-size
      // captures. A known multi-segment target already carries its per-segment
      // estimate; do not throw that estimate away merely because the 256MB
      // headroom threshold was crossed.
      if (segments_.size() <= 1 || estimatedCaptureBytes == 0 ||
          CONFIGURED_CAPTURE_WORKSPACE == 0) {
        workspaceSize = 32ULL * 1024 * 1024;
        DSP_DIAG_SEG(MEMORY, segIdx,
                     "capture workspace minimal: gpuFree=%zuMB < headroom=%zuMB → workspace=32MB",
                     gpuFree / (1024*1024), headroom / (1024*1024));
      } else {
        DSP_DIAG_SEG(MEMORY, segIdx,
                     "low-free segmented capture retains estimated workspace: "
                     "gpuFree=%zuMB headroom=%zuMB workspace=%zuMB",
                     gpuFree / (1024*1024), headroom / (1024*1024),
                     workspaceSize / (1024*1024));
      }
    }
    // Up-front reservation of the declared device scratch (see
    // reservedCaptureScratch): whatever the policy above chose for the
    // remaining capture traffic, these requests always fit.
    if (reservedCaptureScratch > 0) {
      DSP_DIAG_SEG(MEMORY, segIdx,
                   "capture workspace reserves declared scratch seg[%d-%d]: policy=%zu "
                   "scratch=%zu bytes",
                   seg.def.startSlot, seg.def.endSlot, workspaceSize, reservedCaptureScratch);
      workspaceSize = addReservedCaptureScratch(workspaceSize);
    }

    DSP_DIAG_SEG(MEMORY, segIdx,
                 "capture workspace allocation: device=%d seg[%d-%d] configured=%zu "
                 "estimated=%zu free=%zu headroom=%zu allocated=%zu retry=%d retries=%d",
                 deviceId, seg.def.startSlot, seg.def.endSlot,
                 CONFIGURED_CAPTURE_WORKSPACE, estimatedCaptureBytes, gpuFree,
                 headroom, workspaceSize, isOomRetry ? 1 : 0,
                 seg.exec.captureOomRetries);
    if (!seg.exec.replayHandle->allocateWorkspace(workspaceSize, deviceId, nullptr, seg.def.startSlot)) {
      DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                    "capture workspace allocation failed for seg[%d-%d]: gpuFree=%zuMB, "
                    "requested=%zuMB. Graph would contain cudaMallocAsync nodes which "
                    "cannot be replayed safely",
                    seg.def.startSlot, seg.def.endSlot,
                    gpuFree / (1024*1024), workspaceSize / (1024*1024));
    }
  }

  // This capture bakes live addresses: a drifted in-place external whose
  // replayed writes still sit only in an older captured copy is published to
  // its live buffer first, while no capture TLS is installed (the copy and its
  // write event must execute, not be recorded). Stream-ordered, no host wait.
  {
    const std::string prePublishError =
        publishDirtyReboundWritebacksBeforeCapture(resolvedCaptureStream, "monolithic capture");
    if (!prePublishError.empty()) {
      DSP_THROW_SEG(COMPILE, seg.def.startSlot, "CUDA graph capture for seg[%d-%d] blocked: %s",
                    seg.def.startSlot, seg.def.endSlot, prePublishError.c_str());
    }
  }

  // Acquire a pinned host workspace slice from the plan-owned arena for H2D
  // source copies during capture. Eliminates per-segment cudaMallocHost(32MB)
  // driver calls while keeping committed slices alive until plan teardown.
  void* captureHostWs = nullptr;
  size_t captureHostWsSize = 0;
  auto hostWsErr = dsp_host_arena::acquirePlanCaptureHostSlice(
      this, CAPTURE_HOST_WORKSPACE_SIZE, captureHostWs, captureHostWsSize);
  if (hostWsErr != cudaSuccess) {
    captureHostWs = nullptr;
    captureHostWsSize = 0;
    DSP_THROW_CUDA(MEMORY, hostWsErr,
                   "capture host workspace allocation failed (%zu bytes) for seg[%d-%d]",
                   CAPTURE_HOST_WORKSPACE_SIZE, seg.def.startSlot, seg.def.endSlot);
  }

  // RAII guard manages all capture TLS. On scope exit:
  // - restores previous tl_graphCaptureStream
  // - clears workspace/host workspace TLS
  // - frees non-arena captured host ptrs if commit() was not called
  CaptureStateGuard captureGuard(resolvedCaptureStream,
      seg.exec.replayHandle->getWorkspacePtr(),
      seg.exec.replayHandle->getWorkspaceBytes(),
      captureHostWs,
      (captureHostWs != nullptr) ? captureHostWsSize : 0,
      /*owner=*/this);

  // Ensure stable plan-owned staging buffers for variable (placeholder) inputs
  // BEFORE capture begins. The graph will bake in the staging buffer device pointers,
  // which remain stable for the plan's lifetime. On replay, platformTryFrozenFastPath
  // D2D-copies new token data into these same staging buffers before replay.
  // Without this, capture bakes in Java-side NDArray addresses that may change between
  // decode steps, causing replay to read stale/zero data → "!!!!!" output.
  //
  // Route through performPreReplaySync with GRAPH_CAPTURE target, which handles:
  //   1. H2D sync (variable inputs to device)
  //   2. Cross-stream ordering (default stream → DSP stream)
  //   3. D2D staging (copy to plan-owned stable buffers on the capture stream)
  NDArray** captureExternals = externalArrays;
  {
    auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_);
    if (execCtx != nullptr) {
      execCtx->execTarget = ExecTarget::GRAPH_CAPTURE;
      // performPreReplaySync resets capture ordering/staging after preserving
      // the execute-level external preparation state. Resetting here would
      // re-prepare primary-only inputs on this segment's device.
    }
    DspStagingSyncResult syncResult = performPreReplaySync(
        externalArrays, numExt, stream, "cudagraph_capture");
    if (!syncResult.ok() || (numExt > 0 && syncResult.effectiveExternals == nullptr)) {
      DSP_DIAG_SEG(COMPILE, segIdx,
                   "CUDA graph capture input staging failed status=%d cudaError=%d",
                   static_cast<int>(syncResult.status), syncResult.cudaError);
      platformCleanupSegmentForRebuild(seg);
      SegmentLifecycle::markFailed(
          seg.exec, "cuda_graph_capture_staging_failed",
          seg.def.startSlot, seg.def.endSlot);
      return cudaGraphFailure(
          "CUDA graph capture input staging failed: syncStatus=%d, "
          "cudaError=%d (%s), seg[%d-%d]",
          static_cast<int>(syncResult.status), syncResult.cudaError,
          cudaGetErrorString(static_cast<cudaError_t>(syncResult.cudaError)),
          seg.def.startSlot, seg.def.endSlot);
    }
    captureExternals = syncResult.effectiveExternals;

    // View wrappers must be rebuilt after staging has been established.  If a
    // view aliases a placeholder, capturing the pre-staging wrapper bakes the
    // caller-owned device address into downstream graph nodes.
    int viewRefreshResult =
        refreshStaleViewWrappersInSegment(seg, captureExternals, numExt);
    if (seg.exec.captureRehomePending) {
      for (auto& migrated : migratedInputs_) {
        if (migrated.segmentInPlaceAlias) {
          if (migrated.outputSlotIdx < 0 ||
              migrated.outputSlotIdx >= totalOutputSlots_ ||
              migrated.aliasParentOutputSlotIdx < 0 ||
              migrated.aliasParentOutputSlotIdx >= totalOutputSlots_) {
            return cudaGraphFailure(
                "CUDA capture rehome lost in-place publication metadata for slot %d",
                migrated.outputSlotIdx);
          }
          NDArray* output = outputSlots_[migrated.outputSlotIdx];
          NDArray* parent = outputSlots_[migrated.aliasParentOutputSlotIdx];
          DataBuffer* buffer = output != nullptr ? output->dataBuffer() : nullptr;
          if (output == nullptr || output != parent || output != migrated.migrated ||
              output->isView() || buffer == nullptr ||
              buffer->deviceId() != seg.exec.captureRehomeTargetDevice) {
            return cudaGraphFailure(
                "CUDA capture rehome could not preserve exact in-place publication "
                "for output slot %d over owner slot %d",
                migrated.outputSlotIdx, migrated.aliasParentOutputSlotIdx);
          }
          continue;
        }
        if (!migrated.segmentViewAlias) continue;
        // The source view remains the rollback publication even though the view
        // refresh path may have queued it while installing the target wrapper.
        deferredSlotDeletes_.erase(
            std::remove(deferredSlotDeletes_.begin(), deferredSlotDeletes_.end(), migrated.original),
            deferredSlotDeletes_.end());
        if (migrated.original != nullptr) planOwnedArrays_.insert(migrated.original);
        NDArray* targetView = outputSlots_[migrated.outputSlotIdx];
        NDArray* parent = migrated.aliasParentOutputSlotIdx >= 0 &&
                          migrated.aliasParentOutputSlotIdx < totalOutputSlots_
            ? outputSlots_[migrated.aliasParentOutputSlotIdx] : nullptr;
        if (targetView == nullptr || !targetView->isView() || parent == nullptr ||
            parent->dataBuffer() == nullptr ||
            targetView->dataBuffer() != parent->dataBuffer() ||
            parent->dataBuffer()->deviceId() != seg.exec.captureRehomeTargetDevice ||
            targetView->dataType() != migrated.original->dataType() ||
            targetView->offset() != migrated.original->offset() ||
            targetView->ordering() != migrated.original->ordering() ||
            !shape::equalsStrict(targetView->shapeInfo(), migrated.original->shapeInfo()) ||
            !shape::strideEquals(targetView->shapeInfo(), migrated.original->shapeInfo())) {
          DSP_DIAG_SEG(MEMORY, segIdx,
                       "CAPTURE_DEVICE_REHOME_VIEW_REJECT: outputSlot=%d parentSlot=%d "
                       "targetDevice=%d view/dataBuffer contract changed during refresh",
                       migrated.outputSlotIdx, migrated.aliasParentOutputSlotIdx,
                       seg.exec.captureRehomeTargetDevice);
          return cudaGraphFailure(
              "CUDA capture rehome could not preserve refreshed output-view alias "
              "for slot %d over owner slot %d",
              migrated.outputSlotIdx, migrated.aliasParentOutputSlotIdx);
        }
        migrated.migrated = targetView;
      }
    }
    if (viewRefreshResult < 0) {
      DSP_DIAG_SEG(COMPILE, segIdx,
                   "CUDA graph capture preparation failed while refreshing "
                   "stale view wrappers for seg[%d-%d]",
                   seg.def.startSlot, seg.def.endSlot);
      platformCleanupSegmentForRebuild(seg);
      SegmentLifecycle::markFailed(
          seg.exec, "cuda_graph_capture_view_refresh_failed",
          seg.def.startSlot, seg.def.endSlot);
      return cudaGraphFailure(
          "CUDA graph capture preparation failed while refreshing staged view "
          "wrappers for seg[%d-%d]",
          seg.def.startSlot, seg.def.endSlot);
    }
    if (viewRefreshResult > 0) {
      DSP_DIAG_SEG(MEMORY, segIdx,
                   "CUDA graph capture refreshed %d staged view wrappers "
                   "for seg[%d-%d]",
                   viewRefreshResult, seg.def.startSlot, seg.def.endSlot);
    }
  }

  DSP_DIAG_SEG(MEMORY, segIdx, "tl_captureWorkspace=%p size=%zu for capture",
               tl_captureWorkspace, tl_captureWorkspaceSize);

  // RAII guard: serialize capture with concurrent executions on this device.
  // See DeviceCaptureGuard in _gpubackend.cu for the full explanation.
  // Uses try_to_lock to prevent deadlock when multiple threads try to capture
  // simultaneously — non-winning threads skip capture and execute slot-by-slot.
  struct CudaGraphCaptureGuard {
    int dev_;
    std::unique_lock<std::mutex> lock_;
    bool acquired_;
    bool countedOnDevice_;
    explicit CudaGraphCaptureGuard(const PlanExecutionContext* execution)
        : dev_(0), lock_(), acquired_(false), countedOnDevice_(false) {
      cudaGetDevice(&dev_);
      if (dev_ < 0 || dev_ >= 16) dev_ = 0;
      // Secondary segments have no self-count on this GPU to remove.
      countedOnDevice_ = execution != nullptr && execution->deviceId == dev_;
      lock_ = std::unique_lock<std::mutex>(g_captureMtx[dev_], std::try_to_lock);
      if (!lock_.owns_lock()) {
        return;  // Another thread is capturing — skip
      }
      if (countedOnDevice_) g_execCount[dev_].fetch_sub(1, std::memory_order_acq_rel);
      g_captureActive[dev_].store(true, std::memory_order_release);
      bool waitResult = g_captureCV[dev_].wait_for(lock_, std::chrono::seconds(5),
          [this]{ return g_execCount[dev_].load(std::memory_order_acquire) == 0; });
      if (!waitResult) {
        g_captureActive[dev_].store(false, std::memory_order_release);
        if (countedOnDevice_) g_execCount[dev_].fetch_add(1, std::memory_order_acq_rel);
        lock_.unlock();
        g_captureCV[dev_].notify_all();
        return;  // acquired_ stays false
      }
      acquired_ = true;
    }
    ~CudaGraphCaptureGuard() {
      if (acquired_) {
        g_captureActive[dev_].store(false, std::memory_order_release);
        if (countedOnDevice_) g_execCount[dev_].fetch_add(1, std::memory_order_acq_rel);
        lock_.unlock();
        g_captureCV[dev_].notify_all();
      }
    }
    bool acquired() const { return acquired_; }
  } cudaGraphCaptureGuard(static_cast<PlanExecutionContext*>(activeExecutionContext()));

  // If another thread is already capturing, skip capture for this iteration.
  // Execute slot-by-slot instead — capture will be attempted next execution.
  if (!cudaGraphCaptureGuard.acquired()) {
    restoreCublasWorkspaceAfterCapture(stream);
    // Restore slot states saved before capture. Rehoming has already moved
    // staging to the target and must never execute under the slot-by-slot path.
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      slots_[s].slotPhase = savedSlotPhases[s - seg.def.startSlot];
    }
    if (seg.exec.captureRehomePending) {
      return cudaGraphFailure(
          "CUDA graph capture lock unavailable for rehomed seg[%d-%d]; "
          "refusing slot-by-slot execution",
          seg.def.startSlot, seg.def.endSlot);
    }
    DSP_DIAG(COMPILE, "CUDA_GRAPH_CAPTURE_DEFER: seg[%d-%d] another thread capturing, "
             "executing slot-by-slot this iteration",
             seg.def.startSlot, seg.def.endSlot);
    SegmentLifecycle::markCaptureBailout(seg.exec, seg.def.startSlot, seg.def.endSlot);
    return executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
  }

  // Raw CUDA graph capture must route every LaunchContext-backed op onto the
  // same stream passed to cudaStreamBeginCapture. Composite Triton capture
  // already uses this override for gap ops; monolithic CUDA graph capture needs
  // the same rule or generic elementwise/broadcast ops run on the LC default
  // stream and appear as false "host-only" holes in the capture audit.
  ScopedDspGapStream gapStreamCaptureGuard(cudaStr);
  // Capture reservation can rehome this segment AFTER bindRandomGenerator. Reserve
  // the generator on its actual device now; capture must never allocate RNG state
  // (including the synchronous allocation ABI used by ZLUDA).
  if (hasStatefulSlots_) randomStatePrepare(&planRandomState_);

  // PRE-MATERIALIZE output device shape buffers BEFORE beginCapture. Allocation is illegal
  // once the thread is capturing (cudaMallocAsync → err900 cudaErrorStreamCaptureUnsupported,
  // even on a dedicated stream). An op that looks up a not-yet-cached output shapeInfo during
  // capture (e.g. slice's [4,8] ews=-1 view) hits ConstantShapeHelper cache-miss →
  // CudaShapeBufferCreator::create → replicatePointer → allocateDirect err900 → the op throws →
  // seg KERNEL_FAILURE/status=50. Touch each slot output's shapeInfo here, while alloc is still
  // legal, so every capture-time lookup is a cache HIT (these are process-lifetime shape
  // constants; warming them is off the replay hot path and idempotent).
  //
  // CudaMemoryPool keeps no per-device capture arena. A shape lookup that still allocates here goes
  // CudaShapeBufferCreator -> ConstantHelper::replicatePointer -> CudaMemoryPool::allocate, which
  // bump-allocates from the capture workspace that the CaptureStateGuard above installed.
  for (int preS = seg.def.startSlot; preS <= seg.def.endSlot; preS++) {
    for (int preO = 0; preO < slots_[preS].wiring.numOutputs; preO++) {
      int preSi = slots_[preS].wiring.outputSlotIndices[preO];
      if (preSi >= 0 && preSi < totalOutputSlots_ && outputSlots_[preSi] != nullptr) {
        LongType* preOutShape = const_cast<LongType*>(outputSlots_[preSi]->shapeInfo());
        if (preOutShape != nullptr) {
          ConstantShapeHelper::getInstance().bufferForShapeInfo(preOutShape);
        }
      }
    }
  }

  seg.exec.handleTracker.record(ReplayHandleEvent::Kind::CAPTURE_BEGIN,
                                seg.exec.executionCount, 0, 0, "monolithic");
  if (!handle->beginCapture(cudaStr, cudaStreamCaptureModeThreadLocal)) {
    seg.exec.handleTracker.record(ReplayHandleEvent::Kind::EXEC_ERROR,
                                  seg.exec.executionCount, 0, 0, "beginCapture_failed");
    restoreCublasWorkspaceAfterCapture(stream);
    clearGraphStreamError(cudaStr);
    platformCleanupSegmentForRebuild(seg);
    for (auto& [extIdx, origPtr] : savedExternalInputs) {
      externalArrays[extIdx] = origPtr;
    }
    for (auto& [slotIdx, origPtr] : savedOutputSlots) {
      outputSlots_[slotIdx] = origPtr;
    }
    invalidateSegmentShapeState(seg);
    std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      slots_[s].slotPhase = savedSlotPhases[s - seg.def.startSlot];  // PRIMARY restore
    }
    DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                  "CUDA graph capture beginCapture failed for seg[%d-%d]",
                  seg.def.startSlot, seg.def.endSlot);
  }

  enum class CaptureFailureKind {
    NONE,
    SLOT_EXECUTION,
    CAPTURE_API,
    OOM
  };
  auto isCaptureOom = [](cudaError_t err) {
    return err == cudaErrorMemoryAllocation;
  };

  bool captureOk = true;
  CaptureFailureKind captureFailure = CaptureFailureKind::NONE;
  int lastCaptureSlot = seg.def.startSlot;
  int frozenConstSkipped = 0;
  lastCaptureAudit_.clear();
  handle->resetCaptureAudit();  // per-handle audit — replay reads the handle's copy

  // Contract-driven capture behavior: the mode contract declares whether
  // forceSync and frozen-const-skip are appropriate for this capture style.
  // Monolithic capture (CUDA_GRAPHS): forceSync=false, skipFrozenConsts=false
  // Composite capture (TRITON etc.): forceSync=true, skipFrozenConsts=true
  auto contract = ModeContract::forMode(graphExecutionMode_);
  DSP_DIAG(GRAPH_REPLAY,
           "captureSegment: contract[forceSyncDuringCapture=%d skipFrozenConsts=%d "
           "forcesSyncOnFrozen=%d deterministicCublas=%d] mode=%s seg[%d-%d]",
           (int)contract.forceSyncDuringCapture, (int)contract.skipFrozenConstsDuringCapture,
           (int)contract.forcesSyncOnFrozen, (int)contract.requiresDeterministicCublas,
           ModeContract::modeName(static_cast<int>(graphExecutionMode_)), seg.def.startSlot, seg.def.endSlot);
  // Scoped sync override: if the contract requires sync during capture,
  // push an override so needsSync() returns true for each captured slot.
  // Destroyed at function exit — no manual restore needed.
  std::unique_ptr<SyncOverride> captureSync;
  if (contract.forceSyncDuringCapture) {
    captureSync.reset(new SyncOverride(*this, "cuda_graph_capture"));
  }

  try {
    size_t runningNodes = handle->getNumNodesDuringCapture(cudaStr);
    for (int stepIdx = seg.def.startSlot; stepIdx <= seg.def.endSlot; stepIdx++) {
      lastCaptureSlot = stepIdx;

      // Skip frozen constant slots if the mode contract says to.
      if (contract.skipFrozenConstsDuringCapture && slots_[stepIdx].frozenConstantSlot()) {
        bool allOutputsPopulated = true;
        for (int o = 0; o < slots_[stepIdx].wiring.numOutputs; o++) {
          int si = slots_[stepIdx].wiring.outputSlotIndices[o];
          if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] == nullptr) {
            allOutputsPopulated = false;
            break;
          }
        }
        if (allOutputsPopulated) {
          auto entry = buildSlotCaptureAudit(stepIdx, runningNodes, runningNodes, captureExternals, numExt,
                                             lastCaptureAudit_);
          handle->recordAuditEntry(entry);
          lastCaptureAudit_.push_back(std::move(entry));
          frozenConstSkipped++;
          continue;
        }
      }

      const size_t nodesBefore = runningNodes;

      auto status = executeSlot(stepIdx, captureExternals, numExt, stream);
      if (status != Status::OK) {
        cudaError_t slotErr = cudaPeekAtLastError();
        DSP_DIAG_SLOT(COMPILE, stepIdx,
                      "op execution during capture failed at slot %d "
                      "(status=%s (%d) cudaErr=%d)",
                      stepIdx, dsp::dspStatusName(status), static_cast<int>(status),
                      static_cast<int>(slotErr));
        captureOk = false;
        captureFailure = isCaptureOom(slotErr)
            ? CaptureFailureKind::OOM
            : CaptureFailureKind::SLOT_EXECUTION;
        break;
      }

      size_t nodesAfter = nodesBefore;
      {
        cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
        cudaGraph_t capGraph = nullptr;
        unsigned long long capId = 0;
        cudaError_t capErr = cudaStreamGetCaptureInfo_v2(cudaStr, &capStatus, &capId, &capGraph, nullptr, nullptr);
        if (capErr != cudaSuccess || capStatus != cudaStreamCaptureStatusActive) {
          DSP_DIAG_SLOT(COMPILE, stepIdx, "CAPTURE INVALIDATED by slot %d (%s)! "
                       "capErr=%d capStatus=%d",
                        stepIdx, slots_[stepIdx].ident.opName.c_str(),
                       static_cast<int>(capErr), static_cast<int>(capStatus));
          captureOk = false;
          captureFailure = isCaptureOom(capErr)
              ? CaptureFailureKind::OOM
              : CaptureFailureKind::CAPTURE_API;
          break;
        }
        if (capGraph != nullptr) {
          size_t n = 0;
          cudaError_t nErr = cudaGraphGetNodes(capGraph, nullptr, &n);
          if (nErr == cudaSuccess) {
            nodesAfter = n;
          } else {
            DebugHelper::clearExpectedCudaError(nErr, "captureSegment: cudaGraphGetNodes failed");
          }
        }
      }
      runningNodes = nodesAfter;
      size_t nodesContributed = (nodesAfter > nodesBefore) ? (nodesAfter - nodesBefore) : 0;
      {
        auto entry = buildSlotCaptureAudit(stepIdx, nodesBefore, nodesAfter,
                                           captureExternals, numExt, lastCaptureAudit_);
        handle->recordAuditEntry(entry);  // per-handle copy
        lastCaptureAudit_.push_back(std::move(entry));
      }

      DSP_DIAG(GRAPH_REPLAY,
               "CAPTURE_SLOT[%d/%d] op='%s' nodesBefore=%zu nodesAfter=%zu "
               "nodesContributed=%zu hostOnly=%s replayStable=%s totalSoFar=%zu",
               stepIdx, seg.def.endSlot,
               slots_[stepIdx].ident.opName.c_str(),
               nodesBefore, nodesAfter, nodesContributed,
               lastCaptureAudit_.back().isHostOnly() ? "YES" : "no",
               lastCaptureAudit_.back().hasReplayStableOutputs() ? "yes" : "no",
               nodesAfter);

    }
    // Single O(N) pass to populate exact per-slot kernel/memcpy/memset counts before endCapture.
    if (handle->finalizeAuditNodeTypesDuringCapture(cudaStr)) {
      const auto& hAudit = handle->getCaptureAudit();
      const size_t n = std::min(hAudit.size(), lastCaptureAudit_.size());
      const size_t hOff = hAudit.size() - n;
      const size_t lOff = lastCaptureAudit_.size() - n;
      for (size_t ai = 0; ai < n; ++ai) {
        if (lastCaptureAudit_[lOff + ai].slotIndex == hAudit[hOff + ai].slotIndex) {
          lastCaptureAudit_[lOff + ai].kernels = hAudit[hOff + ai].kernels;
          lastCaptureAudit_[lOff + ai].memcpys = hAudit[hOff + ai].memcpys;
          lastCaptureAudit_[lOff + ai].memsets = hAudit[hOff + ai].memsets;
          lastCaptureAudit_[lOff + ai].memAllocs = hAudit[hOff + ai].memAllocs;
          lastCaptureAudit_[lOff + ai].memFrees = hAudit[hOff + ai].memFrees;
        }
      }
    }
    // captureSync (SyncOverride) destroyed automatically at scope exit.
    // Log total graph node count after all slots have been captured.
    {
      size_t totalNodeCount = handle->getNumNodesDuringCapture(cudaStr);
      DSP_DIAG(GRAPH_REPLAY,
               "CAPTURE_COMPLETE: seg[%d-%d] totalSlots=%d frozenConstSkipped=%d "
               "totalGraphNodes=%zu captureOk=%s",
               seg.def.startSlot, seg.def.endSlot,
               seg.def.endSlot - seg.def.startSlot + 1,
               frozenConstSkipped, totalNodeCount,
               captureOk ? "YES" : "FAILED");
    }
  } catch (const std::exception& e) {
    // Guard destructor handles TLS cleanup + host ptr freeing on rethrow.
    // captureSync (SyncOverride) destroyed automatically by stack unwinding.
    tl_graphExecutionActive = false;  // deactivate before endCapture
    handle->endCapture(cudaStr);
    clearGraphStreamError(cudaStr);
    restoreCublasWorkspaceAfterCapture(stream);
    size_t captureDeviceFree = 0, captureDeviceTotal = 0;
    cudaMemGetInfo(&captureDeviceFree, &captureDeviceTotal);
    size_t capturePoolUsed = 0, capturePoolReserved = 0;
    memory::CudaMemoryPool::getInstance().getStats(
        currentDevice, capturePoolUsed, capturePoolReserved);
    const size_t captureWorkspaceUsed = captureGuard.workspaceUsed();
    const size_t captureWorkspaceBytes = seg.exec.replayHandle != nullptr
        ? seg.exec.replayHandle->getWorkspaceBytes()
        : 0;
    const size_t currentPlanOwnedBytes = estimatedOwnedBytes();
    char captureSnapshot[768];
    std::snprintf(
        captureSnapshot, sizeof(captureSnapshot),
        " [capture snapshot: plan=%p segment=[%d-%d] slot=%d op=%s "
        "workspace=%zu/%zu planOwned=%zuMB ownedArrays=%zu segments=%zu "
        "deviceFree=%zuMB deviceTotal=%zuMB poolUsed=%zuMB poolReserved=%zuMB]",
        static_cast<void*>(this), seg.def.startSlot, seg.def.endSlot,
        lastCaptureSlot,
        lastCaptureSlot >= 0 && lastCaptureSlot < numSlots_
            ? slots_[lastCaptureSlot].ident.opName.c_str()
            : "<out-of-range>",
        captureWorkspaceUsed, captureWorkspaceBytes,
        currentPlanOwnedBytes / (1024 * 1024), planOwnedArrays_.size(),
        segments_.size(), captureDeviceFree / (1024 * 1024),
        captureDeviceTotal / (1024 * 1024), capturePoolUsed / (1024 * 1024),
        capturePoolReserved / (1024 * 1024));
    std::string enrichedCaptureError(e.what());
    enrichedCaptureError.append(captureSnapshot);
    for (auto& [extIdx, origPtr] : savedExternalInputs) {
      externalArrays[extIdx] = origPtr;
    }
    for (auto& [slotIdx, origPtr] : savedOutputSlots) {
      outputSlots_[slotIdx] = origPtr;
    }
    std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      slots_[s].slotPhase = savedSlotPhases[s - seg.def.startSlot];  // PRIMARY restore
    }
    platformCleanupSegmentForRebuild(seg);
    THROW_EXCEPTION(enrichedCaptureError.c_str());
  } catch (...) {
    tl_graphExecutionActive = false;
    handle->endCapture(cudaStr);
    clearGraphStreamError(cudaStr);
    restoreCublasWorkspaceAfterCapture(stream);
    for (auto& [extIdx, origPtr] : savedExternalInputs) {
      externalArrays[extIdx] = origPtr;
    }
    for (auto& [slotIdx, origPtr] : savedOutputSlots) {
      outputSlots_[slotIdx] = origPtr;
    }
    std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      slots_[s].slotPhase = savedSlotPhases[s - seg.def.startSlot];  // PRIMARY restore
    }
    platformCleanupSegmentForRebuild(seg);
    THROW_EXCEPTION("Unknown exception during CUDA graph capture");
  }

  if (frozenConstSkipped > 0) {
    DSP_DIAG_SEG(COMPILE, segIdx, "capture skipped %d frozen constant slots (of %d total)",
                 frozenConstSkipped, seg.def.endSlot - seg.def.startSlot + 1);
  }

  // Capture phase complete — save workspace used before guard clears TLS.
  // The guard destructor will run at function scope exit and restore all
  // capture TLS. We save the offset now while it is still valid.
  size_t captureWorkspaceUsed = captureGuard.workspaceUsed();
  const size_t trackedWorkspaceBytes =
      tl_captureWorkspaceDataBufferBytes + tl_captureWorkspacePointerBytes +
      tl_captureWorkspacePoolBytes + tl_captureWorkspaceExtraArgsBytes;
  const size_t untrackedWorkspaceBytes = captureWorkspaceUsed > trackedWorkspaceBytes
      ? captureWorkspaceUsed - trackedWorkspaceBytes : 0;
  DSP_DIAG_SEG(MEMORY, segIdx,
               "capture workspace consumers seg[%d-%d]: total=%zu dataBuffer=%zu "
               "pointerManager=%zu cudaMemoryPool=%zu extraArgs=%zu untracked=%zu",
               seg.def.startSlot, seg.def.endSlot, captureWorkspaceUsed,
               tl_captureWorkspaceDataBufferBytes, tl_captureWorkspacePointerBytes,
               tl_captureWorkspacePoolBytes, tl_captureWorkspaceExtraArgsBytes,
               untrackedWorkspaceBytes);
  tl_graphExecutionActive = false;  // deactivate before endCapture (guard restores remaining TLS at scope exit)
  restoreCublasWorkspaceAfterCapture(stream);

  for (auto& [extIdx, origPtr] : savedExternalInputs) {
    externalArrays[extIdx] = origPtr;
  }
  for (auto& [slotIdx, origPtr] : savedOutputSlots) {
    outputSlots_[slotIdx] = origPtr;
  }

  if (!captureOk) {
    auto* captureErrorReference =
        sd::LaunchContext::defaultContext()->errorReference();
    const char* existingCaptureDetail = captureErrorReference->errorMessage();
    const std::string originatingCaptureDetail =
        existingCaptureDetail != nullptr && existingCaptureDetail[0] != '\0'
            ? std::string(existingCaptureDetail)
            : std::string();
    handle->endCapture(cudaStr);

    // endCapture after a failed capture; no single expected code (the
    // capture failure itself is already recorded in captureErrorReference
    // above). Report, then clear so retry starts clean.
    if (const cudaError_t endCaptureErr = cudaGetLastError(); endCaptureErr != cudaSuccess) {
      DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "cuda_graph_capture: endCapture after failed capture "
                   "left a pending CUDA error (cleared): %s", cudaGetErrorString(endCaptureErr));
    }

    if (cudaStr != nullptr) {
      if (const cudaError_t postEndCaptureErr = cudaGetLastError(); postEndCaptureErr != cudaSuccess) {
        DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "cuda_graph_capture: pending CUDA error after "
                     "endCapture stream check (cleared): %s", cudaGetErrorString(postEndCaptureErr));
      }
    }

    // Guard destructor will free captured host ptrs (commit() not called yet).
    size_t captureDeviceFree = 0, captureDeviceTotal = 0;
    cudaMemGetInfo(&captureDeviceFree, &captureDeviceTotal);
    size_t capturePoolUsed = 0, capturePoolReserved = 0;
    memory::CudaMemoryPool::getInstance().getStats(
        currentDevice, capturePoolUsed, capturePoolReserved);
    const size_t captureWorkspaceUsed = captureGuard.workspaceUsed();
    const size_t captureWorkspaceBytes = seg.exec.replayHandle != nullptr
        ? seg.exec.replayHandle->getWorkspaceBytes()
        : 0;
    const size_t currentPlanOwnedBytes = estimatedOwnedBytes();
    char captureSnapshot[768];
    std::snprintf(
        captureSnapshot, sizeof(captureSnapshot),
        " [capture snapshot: plan=%p segment=[%d-%d] slot=%d kind=%d "
        "workspace=%zu/%zu planOwned=%zuMB ownedArrays=%zu segments=%zu "
        "deviceFree=%zuMB deviceTotal=%zuMB poolUsed=%zuMB poolReserved=%zuMB]",
        static_cast<void*>(this), seg.def.startSlot, seg.def.endSlot,
        lastCaptureSlot, static_cast<int>(captureFailure), captureWorkspaceUsed,
        captureWorkspaceBytes, currentPlanOwnedBytes / (1024 * 1024),
        planOwnedArrays_.size(), segments_.size(),
        captureDeviceFree / (1024 * 1024), captureDeviceTotal / (1024 * 1024),
        capturePoolUsed / (1024 * 1024), capturePoolReserved / (1024 * 1024));
    std::string captureFailureDetail = originatingCaptureDetail;
    captureFailureDetail.append(captureSnapshot);

    if (captureFailure == CaptureFailureKind::OOM &&
        seg.exec.captureOomRetries < GraphSegment::maxOomRetries()) {
      dspSegScheduleOomRetry(seg);
      DSP_DIAG_SEG(MEMORY, segIdx,
                   "graph capture OOM for seg[%d-%d], retry %d/%d after exec %d",
                   seg.def.startSlot, seg.def.endSlot,
                   seg.exec.captureOomRetries, GraphSegment::maxOomRetries(),
                   seg.exec.captureRetryAfterExec);
    } else {
      const char* failureReason =
          captureFailure == CaptureFailureKind::OOM
              ? "cuda_graph_capture_oom_exhausted"
              : "cuda_graph_capture_failed";
      SegmentLifecycle::markFailed(seg.exec, failureReason,
                                   seg.def.startSlot, seg.def.endSlot);
    }

    // Arrays persist across capture failures — only slot state needs restoring.
    platformCleanupSegmentForRebuild(seg);

    const char* failureKind =
        captureFailure == CaptureFailureKind::SLOT_EXECUTION
            ? "SLOT_EXECUTION"
            : (captureFailure == CaptureFailureKind::CAPTURE_API
                   ? "CAPTURE_API"
                   : (captureFailure == CaptureFailureKind::OOM ? "OOM" : "UNKNOWN"));
    const char* opName =
        lastCaptureSlot >= 0 && lastCaptureSlot < numSlots_
            ? slots_[lastCaptureSlot].ident.opName.c_str()
            : "<out-of-range>";
    if (!captureFailureDetail.empty()) {
      cudaGraphFailure(
          "%s [CUDA graph capture kind=%s seg[%d-%d] slot=%d op=%s]",
          captureFailureDetail.c_str(), failureKind,
          seg.def.startSlot, seg.def.endSlot, lastCaptureSlot, opName);
    } else {
      cudaGraphFailure(
          "CUDA graph capture failed: kind=%s seg[%d-%d] slot=%d op=%s; "
          "the capture API/slot path returned no lower-level detail",
          failureKind, seg.def.startSlot, seg.def.endSlot,
          lastCaptureSlot, opName);
    }
    std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      slots_[s].slotPhase = savedSlotPhases[s - seg.def.startSlot];  // PRIMARY restore
    }
    invalidateSegmentShapeState(seg);

    // Return KERNEL_FAILURE — the caller in _cuda.cu propagates this via
    // DSP_THROW_SEG so the error surfaces to the user. With memory-budget
    // segment splitting, this should not happen for well-sized segments.
    DSP_DIAG_SEG(COMPILE, 0,
                 "CUDA graph capture failed for seg[%d-%d] (failureKind=%d, retries=%d) "
                 "— returning KERNEL_FAILURE to caller",
                 seg.def.startSlot, seg.def.endSlot,
                 static_cast<int>(captureFailure),
                 seg.exec.captureOomRetries);
    return Status::KERNEL_FAILURE;
  }

  // Helper lambda to restore slot state on capture failure.
  auto cleanupCaptureBuffersOnFailure = [&seg, &savedSlotPhases, this]() {
    // Arrays persist across capture failures — only slot state needs restoring.
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      slots_[s].slotPhase = savedSlotPhases[s - seg.def.startSlot];  // PRIMARY restore
    }
  };

  if (!handle->endCapture(cudaStr)) {
    seg.exec.handleTracker.record(ReplayHandleEvent::Kind::EXEC_ERROR,
                                  seg.exec.executionCount, 0, 0, "endCapture_failed");
    // endCapture failure is already recorded above (EXEC_ERROR); no single
    // expected code survives to here.
    if (const cudaError_t endCaptureFailedErr = cudaGetLastError(); endCaptureFailedErr != cudaSuccess) {
      DSP_DIAG_SEG(EXECUTE, seg.def.startSlot, "endCapture failed, pending CUDA error (cleared): %s",
                   cudaGetErrorString(endCaptureFailedErr));
    }
    // Guard destructor frees host ptrs (commit() not called).
    cleanupCaptureBuffersOnFailure();
    platformCleanupSegmentForRebuild(seg);
    std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
    invalidateSegmentShapeState(seg);
    DSP_DIAG_SEG(COMPILE, 0, "CUDA graph endCapture failed for seg[%d-%d] "
                  "— returning KERNEL_FAILURE to caller",
                  seg.def.startSlot, seg.def.endSlot);
    return cudaGraphFailure(
        "CUDA graph endCapture failed for seg[%d-%d]: the capture stream was "
        "invalidated or produced no graph",
        seg.def.startSlot, seg.def.endSlot);
  }

  seg.exec.handleTracker.record(ReplayHandleEvent::Kind::CAPTURE_END,
                                seg.exec.executionCount,
                                static_cast<int>(handle->getNumNodes()), 0, "monolithic");

  // D4: from the successful endCapture to the seal below, every to-be-pinned address is watched.
  // RAII: the pool registration is dropped on any exit from this function.
  memory::CaptureFreeWindow sealWindow;
  std::string sealDetail;
  watchSealCandidates(seg, captureExternals, numExt, sealWindow);

  auto* priorCudaHandle = priorReplayHandleForUpdate
      ? static_cast<CudaGraphReplayHandle*>(priorReplayHandleForUpdate.get())->getNativeHandle()
      : nullptr;
  const bool instantiated = handle->instantiateOrUpdateFrom(priorCudaHandle);
  // Done with the prior replay handle (its exec was either adopted in place or destroyed).
  priorReplayHandleForUpdate.reset();
  if (!instantiated) {
    // platformCleanupSegmentForRebuild() below destroys the replay handle. Keep
    // the native error snapshot now so the diagnostic never dereferences it after cleanup.
    const int instantiateError = handle->getLastInstantiateError();
    const bool instantiateWasOom = handle->wasLastInstantiateOom();
    // ── OOM eviction: free smallest captured graphs to reclaim GPU memory ──
    // instantiate() destroys _graph on failure, so we defer re-capture to the
    // next execution via captureRetryAfterExec.
    int numEvicted = 0;
    if (instantiateWasOom) {
      DSP_DIAG(MEMORY, "graph instantiate OOM for seg[%d-%d], attempting eviction (up to %d segments)",
               seg.def.startSlot, seg.def.endSlot, GraphSegment::maxOomRetries());

      for (int evictAttempt = 0; evictAttempt < GraphSegment::maxOomRetries(); evictAttempt++) {
        // Find the segment with the smallest captured graph (fewest nodes) to evict.
        // Skip the current segment being instantiated.
        int evictIdx = -1;
        size_t smallestNodes = SIZE_MAX;
        for (size_t si = 0; si < segments_.size(); si++) {
          if (static_cast<int>(si) == segIdx) continue;
          auto& candidate = segments_[si];
          if (!candidate.exec.replayHandle || !candidate.exec.replayHandle->isReady()) continue;
          // Get node count from the CUDA replay handle
          auto* candidateCudaReplay = dynamic_cast<CudaGraphReplayHandle*>(candidate.exec.replayHandle.get());
          size_t nodeCount = candidateCudaReplay ? candidateCudaReplay->getNumNodes() : 0;
          if (nodeCount == 0) nodeCount = 1;  // Treat unknown as minimal
          if (nodeCount < smallestNodes) {
            smallestNodes = nodeCount;
            evictIdx = static_cast<int>(si);
          }
        }

        if (evictIdx < 0) {
          DSP_DIAG(MEMORY, "no more evictable graph segments found for OOM recovery (evicted %d so far)",
                   numEvicted);
          break;
        }

        // Evict the selected segment's graph with full cleanup
        auto& evictSeg = segments_[evictIdx];
        DSP_DIAG(MEMORY, "evicting graph for seg[%d-%d] (%zu nodes) to free memory for seg[%d-%d] (attempt %d/%d)",
                 evictSeg.def.startSlot, evictSeg.def.endSlot, smallestNodes,
                 seg.def.startSlot, seg.def.endSlot, evictAttempt + 1, GraphSegment::maxOomRetries());

        SegmentLifecycle::evictSegmentCapture(evictSeg.exec,
                                              evictSeg.def.startSlot, evictSeg.def.endSlot);

        numEvicted++;

        // evictSegmentCapture() frees CUDA graph resources; no single
        // expected code here. Report, then clear before the next eviction
        // or retry attempt.
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "evictSegmentCapture: pending CUDA error");

        DSP_DIAG(MEMORY, "evicted seg[%d-%d] (%zu nodes), total evicted: %d",
                 evictSeg.def.startSlot, evictSeg.def.endSlot, smallestNodes, numEvicted);
      }
    }

    // The current segment's _graph was destroyed by instantiate() on failure,
    // so we cannot retry instantiation. Fall through to OOM retry or permanent
    // failure. The instantiate failure itself is already recorded by
    // SegmentLifecycle::markFailed/the OOM retry scheduling below; no single
    // expected code survives to here, so report and clear instead of a blind
    // discard.
    if (const cudaError_t instantiateCleanupErr = cudaGetLastError(); instantiateCleanupErr != cudaSuccess) {
      DSP_DIAG_SEG(COMPILE, seg.def.startSlot, "cuda_graph_instantiate: pending CUDA error after "
                   "failed instantiate (cleared): %s", cudaGetErrorString(instantiateCleanupErr));
    }

    if (instantiateWasOom && seg.exec.captureOomRetries < GraphSegment::maxOomRetries()) {
      // Use the OOM retry mechanism: defer re-capture to a future execution.
      // If we evicted segments above, retry on the very next execution (interval=1)
      // since the freed memory should be immediately available. Otherwise use
      // the standard retry interval to wait for memory pressure to decrease.
      // dspSegScheduleOomRetry uses GraphSegment::retryInterval() for the standard case.
      // When segments were evicted, freed memory is immediately available so retry sooner.
      dspSegScheduleOomRetry(seg);
      if (numEvicted > 0) {
        seg.exec.captureRetryAfterExec = seg.exec.executionCount + 1;
      }
      int retryInterval = seg.exec.captureRetryAfterExec - seg.exec.executionCount;
      DSP_DIAG(MEMORY, "graph instantiate OOM for seg[%d-%d], will retry %d/%d after exec %d (evicted %d segments, interval=%d)",
               seg.def.startSlot, seg.def.endSlot,
               seg.exec.captureOomRetries, GraphSegment::maxOomRetries(),
               seg.exec.captureRetryAfterExec, numEvicted, retryInterval);
    } else {
      SegmentLifecycle::markFailed(seg.exec, "cuda_graph_instantiate_failed",
                                   seg.def.startSlot, seg.def.endSlot);
    }

    const int instantiateRetries = seg.exec.captureOomRetries;
    // Guard destructor frees host ptrs (commit() not called).
    clearGraphStreamError(cudaStr);
    cleanupCaptureBuffersOnFailure();
    platformCleanupSegmentForRebuild(seg);
    std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
    invalidateSegmentShapeState(seg);
    DSP_DIAG_SEG(COMPILE, 0, "CUDA graph instantiate failed for seg[%d-%d] (oom=%s, retries=%d, evicted=%d) "
                  "— returning KERNEL_FAILURE to caller",
                  seg.def.startSlot, seg.def.endSlot,
                  instantiateWasOom ? "true" : "false",
                  instantiateRetries, numEvicted);
    return cudaGraphFailure(
        "CUDA graph instantiate failed for seg[%d-%d]: cudaError=%d (%s), "
        "oom=%d, retries=%d, evicted=%d",
        seg.def.startSlot, seg.def.endSlot, instantiateError,
        cudaGetErrorString(static_cast<cudaError_t>(instantiateError)),
        instantiateWasOom ? 1 : 0,
        instantiateRetries, numEvicted);
  }

  // Instantiate just succeeded (the failure branch above already returned);
  // pre-upload the executable graph so the first replay launch pays no upload
  // stall, then sweep any unexpected residue.
  handle->upload(resolvedCaptureStream);
  DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
      "cuda_graph_instantiate: pending CUDA error after successful instantiate");

  {
    auto stats = handle->getStatistics();
    DSP_DIAG_SEG(COMPILE, segIdx, "graph captured for seg[%d-%d]: "
                 "%zu nodes, %zu edges, %d kernels, %d memcpys, %d memsets, "
                 "%d memAllocs, %d memFrees, %d hostCallbacks, %d events, %d empty",
                 seg.def.startSlot, seg.def.endSlot,
                 handle->getNumNodes(), handle->getNumEdges(),
                 stats.numKernels, stats.numMemcpyH2D, stats.numMemsets,
                 stats.numMemAllocs, stats.numMemFrees,
                 stats.numHostCallbacks, stats.numEvents, stats.numEmpty);
    if (stats.numMemAllocs != stats.numMemFrees) {
      DSP_DIAG_SEG(COMPILE, segIdx, "WARNING: Unbalanced memory nodes: %d allocs vs %d frees. "
                   "This WILL cause graph launch failure",
                   stats.numMemAllocs, stats.numMemFrees);
    }
    // Empty graphs (0 kernels, 0 memcpys, 0 memsets) have no GPU work.
    // Don't replay them — the slot-by-slot warmup already produced the correct
    // output, and replaying an empty graph just wastes launch overhead + causes
    // spurious fingerprint mismatches when slot addresses change.
    if (stats.numKernels == 0 && stats.numMemcpyH2D == 0 && stats.numMemsets == 0) {
      DSP_DIAG_SEG(COMPILE, segIdx, "empty graph for seg[%d-%d] (0 kernels) — skipping replay, "
                   "marking segment as zero-kernel slot-by-slot",
                   seg.def.startSlot, seg.def.endSlot);
      SegmentLifecycle::markZeroKernel(seg.exec, "empty_cuda_graph", seg.def.startSlot, seg.def.endSlot);
      tl_captureReplicateCache.clear();
      platformCleanupSegmentForRebuild(seg);
      if (graphExecutionMode_ == GraphExecutionMode::GEM_PORTABLE_REPLAY) {
        // Portable replay promises an executable recorder even when CUDA graph
        // capture contributes no nodes (identity/view-only ranges). Transfer
        // ownership to the functional recorder before the next invocation;
        // never re-enter CUDA capture for this segment.
        seg.def.selectedBackend = SelectedBackend::EMULATED_REPLAY;
        SegmentLifecycle::prepareFunctionalReplayHandoff(
            seg.exec, seg.def.startSlot, seg.def.endSlot);
        DSP_DIAG_SEG(EXECUTE, segIdx,
                     "PORTABLE_REPLAY: empty CUDA graph transferred to FunctionalReplay "
                     "for seg[%d-%d]",
                     seg.def.startSlot, seg.def.endSlot);
      }
      dspSegIncrementExecCount(seg, "cuda-graph-zero-kernel");
      return Status::OK;
    }

    // Interleaved host-only check: after the gap-stream capture override above,
    // ordinary GPU-capable ops must contribute graph nodes. If a materializing
    // op (not replay-stable) still contributes 0 nodes before a downstream GPU op, the
    // segment topology is invalid for monolithic capture and must be fixed at
    // segmentation level rather than hidden behind permanent slot-by-slot. This is a
    // narrower, more actionable check than the general coverage validation below: it
    // runs first so a specific interleaving bug reports which two slots are involved
    // instead of only "uncaptured tensor outputs".
    if (!lastCaptureAudit_.empty()) {
      bool hasInterleavedHostOnly = false;
      for (size_t ai = 0; ai < lastCaptureAudit_.size(); ai++) {
        if (lastCaptureAudit_[ai].isHostOnly()) {
          for (size_t aj = ai + 1; aj < lastCaptureAudit_.size(); aj++) {
            if (lastCaptureAudit_[aj].nodesContributed > 0) {
              DSP_DIAG_SEG(COMPILE, segIdx,
                           "INTERLEAVED_HOST_ONLY: seg[%d-%d] slot %d (%s) is host-only (0 nodes) "
                           "but downstream slot %d (%s) has %zu GPU nodes after capture-stream "
                           "unification. This is a segmentation/capture coverage bug, not a "
                           "valid terminal slot-by-slot outcome.",
                           seg.def.startSlot, seg.def.endSlot,
                           lastCaptureAudit_[ai].slotIndex,
                           lastCaptureAudit_[ai].opName.c_str(),
                           lastCaptureAudit_[aj].slotIndex,
                           lastCaptureAudit_[aj].opName.c_str(),
                           lastCaptureAudit_[aj].nodesContributed);
              hasInterleavedHostOnly = true;
              break;
            }
          }
          if (hasInterleavedHostOnly) break;
        }
      }
      if (hasInterleavedHostOnly) {
        tl_captureReplicateCache.clear();
        clearGraphStreamError(cudaStr);
        platformCleanupSegmentForRebuild(seg);
        clearGraphStreamError(cudaStr);
        std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
        for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
          slots_[s].slotPhase = savedSlotPhases[s - seg.def.startSlot];
        }
        invalidateSegmentShapeState(seg);
        return cudaGraphFailure(
            "CUDA graph capture coverage failed for seg[%d-%d]: a host-only "
            "materializing slot precedes a downstream GPU slot",
            seg.def.startSlot, seg.def.endSlot);
      }
    }

    // Validate the same capture-time output evidence used by diagnostics and the public
    // validation API. Reject unrecorded tensor work before launch, including terminal ops;
    // enabling timing must not introduce a different coverage policy after sealing. This
    // is a strict superset of the interleaving check above (it fails on ANY host-only
    // entry, including a terminal one with no downstream reader), so it stays as an
    // unconditional second pass rather than an else-branch.
    if (!validateCapturedGraph(segIdx)) {
      tl_captureReplicateCache.clear();
      clearGraphStreamError(cudaStr);
      platformCleanupSegmentForRebuild(seg);
      clearGraphStreamError(cudaStr);
      std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        slots_[s].slotPhase = savedSlotPhases[s - seg.def.startSlot];
      }
      invalidateSegmentShapeState(seg);
      return cudaGraphFailure(
          "CUDA graph capture coverage failed for seg[%d-%d]: uncaptured tensor outputs",
          seg.def.startSlot, seg.def.endSlot);
    }
  }

  // Record the device address this capture baked in for every device-managed
  // external input the segment reads. The staging passthrough later verifies
  // ADDRESS IDENTITY against this baseline on every replay: a skip is only
  // valid while the live address still equals the baked address. Recorded
  // BEFORE the first launch: that launch writes the live buffer directly, and
  // its post-replay fixup must not treat a REBOUND entry queued against the
  // previous captured copy as current (it would copy that stale copy over the
  // new writes).
  recordManagedExtBakedAddrsForCapture(seg, captureExternals, numExt);

  // Publish ownership BEFORE the first asynchronous launch. Post-launch
  // fixup or completion bookkeeping can throw/fail; the capture guard must not
  // free TLS resources while an already submitted graph is still using them.
  if (tl_captureHostWorkspace != nullptr) {
    dsp_host_arena::commitPlanCaptureHostSlice(
        this, tl_captureHostWorkspace, tl_captureHostWorkspaceOffset);
  }
  while (!tl_capturedHostPtrs.empty()) {
    seg.exec.replayHandle->addCapturedHostPtr(tl_capturedHostPtrs.back());
    tl_capturedHostPtrs.pop_back();
  }
  while (!tl_capturedModules.empty()) {
    seg.exec.replayHandle->addCapturedModule(tl_capturedModules.back());
    tl_capturedModules.pop_back();
  }
  tl_captureReplicateCache.clear();
  captureGuard.commit();  // every transferred ref now follows handle retirement

  const bool launchSucceeded = handle->launchAsync(cudaStr);
#if HAVE_TRITON
  if (auto* backend = dynamic_cast<TritonGraphBackend*>(seg.resolvedGraphBackend))
    backend->recordArgumentSubmission(seg, stream);
#endif
  if (!launchSucceeded) {
    // clearGraphStreamError below is the single report+clear point for this
    // failure (nothing CUDA-related runs between here and there).
    // Resources already belong to the handle; rebuild cleanup retires them.
    clearGraphStreamError(cudaStr);
    SegmentLifecycle::markFailed(seg.exec, "cuda_graph_launch_failed",
                                 seg.def.startSlot, seg.def.endSlot);
    cleanupCaptureBuffersOnFailure();
    platformCleanupSegmentForRebuild(seg);
    std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
    invalidateSegmentShapeState(seg);
    DSP_THROW_SEG(COMPILE, seg.def.startSlot,
                  "CUDA graph launchAsync failed for seg[%d-%d]",
                  seg.def.startSlot, seg.def.endSlot);
  }

  // Post-replay fixup: tick device actuality + re-execute host-only ops.
  // During capture, host-only ops (0 graph nodes) executed with stale inputs
  // because their GPU-dependent inputs were only RECORDED, not executed.
  // The launchAsync above produced fresh GPU outputs — re-execute host-only
  // ops now to pick up the correct values.
  {
    auto fixupStatus = postGraphReplayFixup(seg, externalArrays, numExt,
                                            stream, "post_capture");
    if (fixupStatus != Status::OK) return fixupStatus;
  }

  // replayHandle is already set (created before capture began)
  seg.exec.cachedShapeKey = segShapeKey;
  // Use captureExternals for addr key + snapshot: the graph was captured against
  // staging buffer addresses for variable inputs, and raw addresses for weights.
  // computeSegmentInputAddrKey skips variable inputs, so using captureExternals
  // gives the same result as externalArrays for the weight-only hash.
  seg.exec.sealCapture(
      computeSegmentInputAddrKey(seg, captureExternals, numExt),
      computeCreateOpValueKey(seg, captureExternals, numExt),
      dspObservedSlotAddrHash(slots_, numSlots_, outputSlots_, seg.def.startSlot,
                          seg.def.endSlot, totalOutputSlots_),
      "CUDA",
      /*gapsCaptured=*/false);
  snapshotExternalAddrs(seg, captureExternals, numExt);

  if (seg.exec.captureRehomePending) {
    // Verify every materialized output still uses its staged target allocation,
    // every view keeps its logical layout, and every in-place child publication
    // remains the exact staged owner wrapper. Any change aborts before commit.
    for (const auto& migrated : migratedInputs_) {
      if (!migrated.segmentOutput) continue;
      if (migrated.outputSlotIdx < 0 ||
          migrated.outputSlotIdx >= totalOutputSlots_ || migrated.migrated == nullptr) {
        return cudaGraphFailure(
            "CUDA capture rehome lost staged output publication for seg[%d-%d]",
            seg.def.startSlot, seg.def.endSlot);
      }
      NDArray* capturedOutput = outputSlots_[migrated.outputSlotIdx];
      if (migrated.segmentInPlaceAlias) {
        NDArray* parent = migrated.aliasParentOutputSlotIdx >= 0 &&
                          migrated.aliasParentOutputSlotIdx < totalOutputSlots_
            ? outputSlots_[migrated.aliasParentOutputSlotIdx] : nullptr;
        DataBuffer* buffer = capturedOutput != nullptr
            ? capturedOutput->dataBuffer() : nullptr;
        void* pointer = buffer != nullptr ? buffer->special() : nullptr;
        cudaPointerAttributes attributes;
        const cudaError_t attrError = pointer != nullptr
            ? cudaPointerGetAttributes(&attributes, pointer) : cudaErrorInvalidValue;
        if (attrError != cudaSuccess) DebugHelper::clearExpectedCudaError(attrError, "capture rehome verify (in-place): cudaPointerGetAttributes failed");
        if (parent == nullptr || capturedOutput != parent ||
            capturedOutput != migrated.migrated || capturedOutput->isView() ||
            buffer == nullptr || attrError != cudaSuccess ||
            attributes.type != cudaMemoryTypeDevice ||
            attributes.device != seg.exec.captureRehomeTargetDevice ||
            buffer->deviceId() != seg.exec.captureRehomeTargetDevice) {
          return cudaGraphFailure(
              "CUDA capture rehome exact in-place publication changed: "
              "seg[%d-%d] outputSlot=%d parentSlot=%d targetDevice=%d",
              seg.def.startSlot, seg.def.endSlot, migrated.outputSlotIdx,
              migrated.aliasParentOutputSlotIdx, seg.exec.captureRehomeTargetDevice);
        }
        continue;
      }
      if (migrated.segmentViewAlias) {
        NDArray* parent = migrated.aliasParentOutputSlotIdx >= 0 &&
                          migrated.aliasParentOutputSlotIdx < totalOutputSlots_
            ? outputSlots_[migrated.aliasParentOutputSlotIdx] : nullptr;
        DataBuffer* parentBuffer = parent != nullptr ? parent->dataBuffer() : nullptr;
        DataBuffer* capturedBuffer = capturedOutput != nullptr
            ? capturedOutput->dataBuffer() : nullptr;
        void* capturedPointer = capturedBuffer != nullptr
            ? capturedBuffer->special() : nullptr;
        cudaPointerAttributes capturedAttributes;
        const cudaError_t attrError = capturedPointer != nullptr
            ? cudaPointerGetAttributes(&capturedAttributes, capturedPointer)
            : cudaErrorInvalidValue;
        if (attrError != cudaSuccess) DebugHelper::clearExpectedCudaError(attrError, "capture rehome verify (view alias): cudaPointerGetAttributes failed");
        if (parentBuffer == nullptr || parentBuffer != migrated.migrated->dataBuffer() ||
            capturedOutput == nullptr || !capturedOutput->isView() ||
            capturedBuffer != parentBuffer || attrError != cudaSuccess ||
            capturedAttributes.type != cudaMemoryTypeDevice ||
            capturedAttributes.device != seg.exec.captureRehomeTargetDevice ||
            capturedOutput->dataType() != migrated.migrated->dataType() ||
            capturedOutput->offset() != migrated.migrated->offset() ||
            capturedOutput->ordering() != migrated.migrated->ordering() ||
            !shape::equalsStrict(capturedOutput->shapeInfo(), migrated.migrated->shapeInfo()) ||
            !shape::strideEquals(capturedOutput->shapeInfo(), migrated.migrated->shapeInfo())) {
          return cudaGraphFailure(
              "CUDA capture rehome view alias changed: seg[%d-%d] outputSlot=%d "
              "parentSlot=%d targetDevice=%d",
              seg.def.startSlot, seg.def.endSlot, migrated.outputSlotIdx,
              migrated.aliasParentOutputSlotIdx, seg.exec.captureRehomeTargetDevice);
        }
        continue;
      }
      DataBuffer* capturedBuffer = capturedOutput != nullptr
          ? capturedOutput->dataBuffer() : nullptr;
      DataBuffer* stagedBuffer = migrated.migrated->dataBuffer();
      void* capturedPointer = capturedBuffer != nullptr
          ? capturedBuffer->special() : nullptr;
      cudaPointerAttributes capturedAttributes;
      const cudaError_t attrError = capturedPointer != nullptr
          ? cudaPointerGetAttributes(&capturedAttributes, capturedPointer)
          : cudaErrorInvalidValue;
      if (attrError != cudaSuccess) DebugHelper::clearExpectedCudaError(attrError, "capture rehome verify (staged): cudaPointerGetAttributes failed");
      if (capturedBuffer == nullptr || stagedBuffer == nullptr ||
          capturedBuffer != stagedBuffer || attrError != cudaSuccess ||
          capturedAttributes.type != cudaMemoryTypeDevice ||
          capturedAttributes.device != seg.exec.captureRehomeTargetDevice) {
        return cudaGraphFailure(
            "CUDA capture rehome output address changed during capture: "
            "seg[%d-%d] outputSlot=%d targetDevice=%d actualDevice=%d attrError=%d",
            seg.def.startSlot, seg.def.endSlot, migrated.outputSlotIdx,
            seg.exec.captureRehomeTargetDevice,
            attrError == cudaSuccess ? capturedAttributes.device : -1,
            static_cast<int>(attrError));
      }
    }
  }

  // Pin every device address this captured graph baked in (weights/intermediates/outputs),
  // at seal — so no later close()/rebind/pool-reuse can dangle a buffer a live replay reads.
  // pinOwnedOutputs=true: a captured graph bakes raw intermediate addresses, which must outlive it.
  // D4 seal window, pre-pin: nothing the capture baked may have been released since endCapture.
  // Teardown order: unwind this flavor's capture state, then failSealWindow (markFailed + throw).
  if (!checkSealWindow(seg, sealWindow, "pre_pin", sealDetail)) {
    cleanupCaptureBuffersOnFailure();
    platformCleanupSegmentForRebuild(seg);
    std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
    invalidateSegmentShapeState(seg);
    failSealWindow(seg, sealDetail);
    return Status::KERNEL_FAILURE;
  }
  pinSegmentGraphBakedSlots(seg, captureExternals, numExt, /*pinOwnedOutputs=*/true);
  // Post-pin: catches a release that raced the pin loop; the pins just taken are flushed by the
  // platformCleanupSegmentForRebuild below.
  if (!checkSealWindow(seg, sealWindow, "post_pin", sealDetail)) {
    cleanupCaptureBuffersOnFailure();
    platformCleanupSegmentForRebuild(seg);
    std::memcpy(outputSlots_, preCapOutputSlots.data(), sizeof(NDArray*) * totalOutputSlots_);
    invalidateSegmentShapeState(seg);
    failSealWindow(seg, sealDetail);
    return Status::KERNEL_FAILURE;
  }
  sealWindow.close();

  dspSegIncrementExecCount(seg, "cuda-graph-capture-complete");
  totalGraphReplays_++;

  // Mark as captured by raw CUDA graph path (not Triton).
  // This prevents the Triton replay path in NativeDynamicShapePlan_gpubackend.cpp
  // from incorrectly handling this segment — Triton replay has incompatible
  // D2D copy and arg table logic that can corrupt cross-segment data.
  // Note: compiledByBackend is already set by sealCapture() above.

  // Clear compilationFailed — the CUDA graph path succeeded even if the Triton path
  // failed earlier. Without this, cleanup treats this segment as non-graph-managed
  // and frees its output/cross-segment slots, causing stale data on replay.
  SegmentLifecycle::clearCompilationFailedOnRecovery(seg.exec,
      "cuda_graph_capture_succeeded", seg.def.startSlot, seg.def.endSlot);

  // ── LIFECYCLE STATE TRANSITION ──
  // The CUDA graph path goes NEEDS_WARMUP → captured+replaying in one shot
  // (there's no separate compile step — capture IS compilation for CUDA graphs).
  // Transition through all required states so segmentIsFullyReplayingForPlanPhase()
  // recognizes this segment as SEALED (was REPLAYING).
  if (seg.exec.segPhase.needsWarmup()) {
    SegmentLifecycle::markWarmupDone(seg.exec);
    SegmentLifecycle::markCompiled(seg.exec, "CUDA", segShapeKey);
    SegmentLifecycle::markCaptured(seg.exec, seg.exec.capturedInputAddrKey,
                                   seg.exec.capturedCreateValueKey,
                                   seg.exec.capturedSlotAddrHash, "CUDA");
  } else if (seg.exec.segPhase.needsCapture()) {
    // Re-capture after invalidation — already compiled, just needs capture transition
    SegmentLifecycle::markCaptured(seg.exec, seg.exec.capturedInputAddrKey,
                                   seg.exec.capturedCreateValueKey,
                                   seg.exec.capturedSlotAddrHash, "CUDA");
  } else if (seg.exec.segPhase.needsCompile()) {
    SegmentLifecycle::markCompiled(seg.exec, "CUDA", segShapeKey);
    SegmentLifecycle::markCaptured(seg.exec, seg.exec.capturedInputAddrKey,
                                   seg.exec.capturedCreateValueKey,
                                   seg.exec.capturedSlotAddrHash, "CUDA");
  }


  if (seg.exec.captureOomRetries > 0) {
    DSP_DIAG_SEG(MEMORY, segIdx, "graph capture SUCCEEDED on OOM retry %d for seg[%d-%d]",
                 seg.exec.captureOomRetries, seg.def.startSlot, seg.def.endSlot);
    seg.exec.captureOomRetries = 0;
    seg.exec.captureRetryAfterExec = 0;
  }

  for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
    slots_[s].slotPhase = savedSlotPhases[s - seg.def.startSlot];  // PRIMARY restore
  }

  if (executionTimingEnabled_) {
    auto stats = handle->getStatistics();
    double wsUtilPct = seg.exec.replayHandle->getWorkspaceBytes() > 0
        ? (100.0 * captureWorkspaceUsed / seg.exec.replayHandle->getWorkspaceBytes()) : 0.0;
    DSP_DIAG_SEG(TIMING, segIdx, "captured CUDA graph seg[%d-%d] (%zu nodes, %zu edges) "
                 "[%d kern, %d memcpy, %d memset, %d alloc, %d free] ws=%zuKB/%zuKB (%.1f%%)",
                 seg.def.startSlot, seg.def.endSlot,
                 handle->getNumNodes(), handle->getNumEdges(),
                 stats.numKernels, stats.numMemcpyH2D, stats.numMemsets,
                 stats.numMemAllocs, stats.numMemFrees,
                 seg.exec.replayHandle->getWorkspacePtr() ? (captureWorkspaceUsed / 1024) : 0,
                 seg.exec.replayHandle->getWorkspaceBytes() / 1024, wsUtilPct);

    if (!lastCaptureAudit_.empty()) {
      printCaptureAudit();
    }
  }

  if (seg.exec.captureRehomePending) {
    // Publish the target output wrappers only after all capture, launch, fixup,
    // timing, and audit work has returned without error.
    for (auto& migrated : migratedInputs_) {
      if (migrated.segmentOutput) migrated.persistOutput = true;
    }
    seg.exec.captureRehomeCommitted = true;
  }

  return Status::OK;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Replay Verification — reusable by all paths (Triton, CUDA_GRAPHS, etc.)
// ═══════════════════════════════════════════════════════════════════════════════

void NativeDynamicShapePlan::performReplayVerify(
    GraphSegment& seg, NDArray** externalArrays, int numExt,
    void* stream, const char* pathLabel) {
  DSP_DIAG(VERIFY, "performReplayVerify ENTERED path=%s execCount=%d",
           pathLabel, seg.exec.executionCount);

  // Ensure the VERIFY category is enabled (may have been set after DspDiagnostics construction).
  // NOTE: do NOT force the global level to DSP_LEVEL_FULL here — that permanently cranks the
  // verbosity of every category for the rest of the process. Respect the configured level.
  DspDiagnostics::getInstance().enableCategories(DSP_DIAG_VERIFY);

  auto reportUnavailable = [&](const char* reason) {
    DSP_DIAG(VERIFY,
             "REPLAY_VERIFY UNAVAILABLE path=%s reason=%s comparedElements=0 "
             "replayExecCount=%d",
             pathLabel ? pathLabel : "unknown", reason,
             seg.exec.executionCount);
  };

  // A cloned serialized plan gives verification a separate lifecycle, slot
  // array, ownership set, and replay state. FlatGraph plans and stateful paths
  // cannot be cloned safely at this boundary, so they must not mutate the live
  // plan merely to manufacture a reference result.
  if (serializedPlanBytes_.empty()) {
    reportUnavailable("serialized_plan_unavailable");
    return;
  }
  if (externalArrays == nullptr || numExt != numExternalInputs_ ||
      hasControlFlow_ || kvScatterConfigured_) {
    reportUnavailable("stateful_or_control_flow_inputs");
    return;
  }
  // An in-place fused slot writes its result over its source slot, the output of
  // another op of this segment (compile admits only plan-internal, single-consumer,
  // non-requested sources). After the replay that source holds the in-place op's
  // value, not its producer's, while the reference plan may run the pair without
  // the alias. The overwritten sources are therefore not compared; every other
  // output of the segment, the in-place op's own output included, is.
  std::unordered_set<int> overwrittenSources;
  for (int slotIndex = seg.def.startSlot;
       slotIndex <= seg.def.endSlot && slotIndex < numSlots_; ++slotIndex) {
    const int source = slots_[slotIndex].inPlaceSourceSlot();
    if (source >= 0) overwrittenSources.insert(source);
  }

  cudaStream_t verificationStream =
      stream != nullptr ? *static_cast<cudaStream_t*>(stream) : nullptr;
  struct ReplaySample {
    int slotIndex = -1;
    DataType dtype = DataType::UNKNOWN;
    int elementCount = 0;
    std::vector<uint8_t> replay;
    std::vector<uint8_t> reference;
  };
  std::vector<ReplaySample> samples;
  std::unordered_set<int> seenSlots;
  constexpr int kMaxSampleElements = 16;

  for (int slotIndex = seg.def.startSlot;
       slotIndex <= seg.def.endSlot && slotIndex < numSlots_; ++slotIndex) {
    const NativeSlot& slot = slots_[slotIndex];
    for (int output = 0; output < slot.wiring.numOutputs; ++output) {
      const int outputSlot = slot.wiring.outputSlotIndices[output];
      if (outputSlot < 0 || outputSlot >= totalOutputSlots_ ||
          overwrittenSources.count(outputSlot) != 0 ||
          !seenSlots.insert(outputSlot).second) {
        continue;
      }
      NDArray* array = outputSlots_[outputSlot];
      if (array == nullptr || array->lengthOf() <= 0 ||
          array->specialBuffer() == nullptr ||
          !DataTypeUtils::isR(array->dataType())) {
        continue;
      }
      const int elementSize = DataTypeUtils::sizeOf(array->dataType());
      const int elementCount = std::min<LongType>(
          array->lengthOf(), kMaxSampleElements);
      if (elementSize <= 0 || elementCount <= 0) continue;
      ReplaySample sample;
      sample.slotIndex = outputSlot;
      sample.dtype = array->dataType();
      sample.elementCount = elementCount;
      sample.replay.resize(static_cast<size_t>(elementSize) * elementCount);
      const cudaError_t copyStatus = cudaMemcpyAsync(
          sample.replay.data(), array->specialBuffer(), sample.replay.size(),
          cudaMemcpyDeviceToHost, verificationStream);
      if (copyStatus != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(copyStatus, "replay verification: D2H copy failed");
        reportUnavailable("replay_output_copy_failed");
        return;
      }
      samples.push_back(std::move(sample));
    }
  }
  if (samples.empty()) {
    reportUnavailable("no_numeric_replay_outputs");
    return;
  }
  noteHostWait();  // opt-in replay verification only (tritonVerifyKernels)
  {
    const cudaError_t syncStatus = cudaStreamSynchronize(verificationStream);
    if (syncStatus != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(syncStatus, "replay verification: stream sync failed");
      reportUnavailable("replay_output_sync_failed");
      return;
    }
  }

  std::unique_ptr<NativeDynamicShapePlan> referencePlan;
  try {
    referencePlan.reset(NativeDynamicShapePlan::fromSerializedPlan(
        serializedPlanBytes_.data(),
        static_cast<LongType>(serializedPlanBytes_.size()),
        GraphExecutionMode::GEM_SLOT_BY_SLOT));
  } catch (...) {
    safeSetErrorContext(1, "CUDA graph verification: failed to clone reference plan");
    referencePlan.reset();
  }
  if (!referencePlan) {
    reportUnavailable("reference_plan_clone_failed");
    return;
  }

  // Declared after referencePlan, so it is destroyed first: records the thread state the clone and the reference
  // execution leave behind immediately BEFORE the nested ~NativeDynamicShapePlan runs (INC-79a345ba443c).
  struct ReferencePlanTlsProbe {
    ~ReferencePlanTlsProbe() { emitReplayVerifyTls("pre_dtor"); }
  } referencePlanTlsProbe;

  // The live plan is still inside NativeDynamicShapePlan::execute() here and
  // may hold the device warmup-serialization guard. Calling a second top-level
  // execute lifecycle would deadlock on that guard. Dispatch the isolated plan's
  // segments directly instead: it keeps separate slots/ownership while avoiding
  // the live plan's lock, counters, and lifecycle state.
  // The reference plan must NOT share the live caller's external input table.
  // platformMigrateSegmentInputs may replace table entries with reference-plan
  // owned replicas (writable-state staging :1353, cross-device weight copies
  // :1955). Those replacements historically leaked into the LIVE plan's table:
  // per-segment cleanup restored originals, but any skip path (bind failure at
  // :2121, capacity shift `continue`, or a thrown cleanup) left a reference
  // plan-owned NDArray* published in the caller's table. The reference plan is
  // destroyed at scope end, so the live plan then tears down dangling pointers
  // -> glibc "double free or corruption (out)" inside ~NativeDynamicShapePlan
  // called from NativePlanCache::clear(). Verify against a PRIVATE copy of the
  // table; the live plan's table is never touched.
  std::vector<NDArray*> verifyExternalTable(externalArrays, externalArrays + numExt);
  NDArray** verifyExternals = verifyExternalTable.data();

  // The reference plan's random slots draw from a PRIVATE copy of the plan generator's value at
  // this execution's entry (the value the live segments started from), never from the live
  // generator: verification must not advance or diverge the live stream, host or device copy.
  // The copy lives until the reference plan (bound to it, never published) is destroyed below.
  RandomGenerator verifyRandomState =
      verifyRandomStateValid_ ? verifyRandomState_ : randomStateSnapshot(&planRandomState_);
  referencePlan->bindRandomGenerator(&verifyRandomState);

  Status referenceStatus = Status::OK;
  for (auto& referenceSegment : referencePlan->segments_) {
    if (!referencePlan->platformBindSegmentDevice(referenceSegment)) {
      referenceStatus = Status::KERNEL_FAILURE;
      break;
    }
    // The reference plan must not cast into the live segment's slots, which
    // the live graphs baked. Its scopes are freed with the reference plan.
    MmulHelper::CastCacheScopeGuard castScope(referencePlan.get(),
                                              referenceSegment.def.startSlot);
    const Status migrationStatus = referencePlan->platformMigrateSegmentInputs(
        referenceSegment, verifyExternals, numExt);
    if (migrationStatus != Status::OK) {
      referencePlan->platformCleanupMigratedInputs();
      referencePlan->platformRestoreSegmentDevice();
      referenceStatus = migrationStatus;
      break;
    }
    referenceStatus = referencePlan->executeSegmentSlotBySlot(
        referenceSegment, verifyExternals, numExt, stream);
    referencePlan->platformCleanupMigratedInputs();
    referencePlan->platformRestoreSegmentDevice();
    if (referenceStatus != Status::OK) break;
  }
  if (referenceStatus != Status::OK) {
    reportUnavailable("reference_execution_failed");
    return;
  }

  for (auto& sample : samples) {
    NDArray* referenceArray =
        referencePlan->getSlotOutputArray(sample.slotIndex);
    if (referenceArray == nullptr ||
        referenceArray->dataType() != sample.dtype ||
        referenceArray->lengthOf() < sample.elementCount ||
        referenceArray->specialBuffer() == nullptr) {
      reportUnavailable("reference_output_unpublished");
      return;
    }
    sample.reference.resize(sample.replay.size());
    const cudaError_t copyStatus = cudaMemcpyAsync(
        sample.reference.data(), referenceArray->specialBuffer(),
        sample.reference.size(), cudaMemcpyDeviceToHost, verificationStream);
    if (copyStatus != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(copyStatus, "reference verification: D2H copy failed");
      reportUnavailable("reference_output_copy_failed");
      return;
    }
  }
  noteHostWait();
  {
    const cudaError_t refSyncStatus = cudaStreamSynchronize(verificationStream);
    if (refSyncStatus != cudaSuccess) {
      DebugHelper::clearExpectedCudaError(refSyncStatus, "reference verification: stream sync failed");
      reportUnavailable("reference_output_sync_failed");
      return;
    }
  }

  long long comparedElements = 0;
  int mismatchCount = 0;
  float worstMaxDiff = 0.0f;
  int firstMismatchSlot = -1;
  for (const auto& sample : samples) {
    const float maxDiff = dspMaxDiff(
        sample.replay.data(), sample.reference.data(), sample.dtype,
        sample.elementCount);
    comparedElements += sample.elementCount;
    worstMaxDiff = std::max(worstMaxDiff, maxDiff);
    if (maxDiff > 1e-3f) {
      ++mismatchCount;
      if (firstMismatchSlot < 0) firstMismatchSlot = sample.slotIndex;
    }
  }

  if (comparedElements <= 0) {
    reportUnavailable("zero_comparison_elements");
  } else if (mismatchCount > 0) {
    DSP_DIAG(VERIFY,
             "REPLAY_VERIFY MISMATCH path=%s comparedElements=%lld "
             "mismatchedSlots=%d firstMismatchSlot=%d worstMaxDiff=%.6g",
             pathLabel ? pathLabel : "unknown", comparedElements,
             mismatchCount, firstMismatchSlot, worstMaxDiff);
  } else {
    DSP_DIAG(VERIFY,
             "REPLAY_VERIFY VERIFIED path=%s comparedElements=%lld "
             "sampledSlots=%zu worstMaxDiff=%.6g",
             pathLabel ? pathLabel : "unknown", comparedElements,
             samples.size(), worstMaxDiff);
  }

#if 0
  cudaStream_t cudaStr = stream ? *static_cast<cudaStream_t*>(stream) : nullptr;

  // Find final output slot for argmax
  int finalOutputSlot = -1;
  if (seg.def.endSlot >= 0 && seg.def.endSlot < numSlots_ && slots_[seg.def.endSlot].wiring.numOutputs > 0) {
    finalOutputSlot = slots_[seg.def.endSlot].wiring.outputSlotIndices[0];
  }
  if (finalOutputSlot < 0 || finalOutputSlot >= totalOutputSlots_) {
    finalOutputSlot = dsp::firstSegmentOutputSlot(
        slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
        totalOutputSlots_);
  }

  // 1. Compute argmax from REPLAY output
  int replayArgmax = -1;
  if (finalOutputSlot >= 0 && finalOutputSlot < totalOutputSlots_ &&
      outputSlots_[finalOutputSlot] != nullptr) {
    auto* replayFinal = outputSlots_[finalOutputSlot];
    if (replayFinal->lengthOf() > 0 && replayFinal->specialBuffer() != nullptr) {
      replayArgmax = dspArgmax(replayFinal->specialBuffer(), replayFinal->dataType(),
                                replayFinal->lengthOf());
      DSP_DIAG(VERIFY, "REPLAY_VERIFY ARGMAX(replay): slot=%d argmax=%d (of %lld elements) path=%s",
                finalOutputSlot, replayArgmax, (long long)replayFinal->lengthOf(), pathLabel);
    }
  }

  // 2. Snapshot all output slots from replay
  struct SlotSnap {
    int slotIdx, stepIdx;
    DataType dtype;
    LongType length;
    void* bufAddr;
    std::vector<uint8_t> data;
  };
  std::vector<SlotSnap> snaps;

  std::unordered_map<int, int> slotToStep;
  for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
    for (int oi = 0; oi < slots_[s].wiring.numOutputs; oi++) {
      int si = slots_[s].wiring.outputSlotIndices[oi];
      if (si >= 0 && si < totalOutputSlots_) slotToStep[si] = s;
    }
  }

  for (int si = 0; si < totalOutputSlots_; si++) {
    NDArray* arr = outputSlots_[si];
    if (!arr || arr->lengthOf() <= 0 || !arr->specialBuffer()) continue;
    if (slotToStep.find(si) == slotToStep.end()) continue;
    DataType dt = arr->dataType();
    int elemSize = DataTypeUtils::sizeOf(dt);
    if (elemSize <= 0) continue;
    int snapCount = std::min(static_cast<int>(arr->lengthOf()), 16);
    SlotSnap snap;
    snap.slotIdx = si;
    snap.stepIdx = slotToStep[si];
    snap.dtype = dt;
    snap.length = arr->lengthOf();
    snap.bufAddr = arr->specialBuffer();
    snap.data.clear();
    snaps.push_back(std::move(snap));
  }
  DSP_DIAG(VERIFY, "REPLAY_VERIFY: saved %zu snapshots from replay (%s path)", snaps.size(), pathLabel);

  // 3. Re-execute slot-by-slot for ground truth
  // RAII guard overrides compilationFailed+executionCount to force slot-by-slot,
  // then restores original state on scope exit (even if an exception occurs).
  ReplayVerifyStateGuard verifyGuard(seg.exec);

  // Disable releaseAtStep (prevents nullifying outputs before comparison)
  // EXCEPTION-SAFETY HARDENING (glibc "double free or corruption (out)" at
  // ~NativeDynamicShapePlan via NativePlanCache::clear): the previous manual
  // swap/restore left releaseAtStep_/releaseAtStepCounts_ pointing at the
  // temporaries if executeSegmentSlotBySlot threw (the only restore was the
  // straight-line code below). The plan destructor then delete[]'d the SAME
  // temporaries this function already deleted -> double free. ScopeRAII now
  // guarantees restore, and the temporaries are deleted only after restore.
  int** savedReleaseAtStep = releaseAtStep_;
  int* savedReleaseAtStepCounts = releaseAtStepCounts_;
  int* zeroedCounts = new int[numSlots_]();
  int** dummyRelease = new int*[numSlots_]();
  struct ReleaseAtStepSwapGuard {
    NativeDynamicShapePlan* plan;
    int** savedStep;
    int* savedCounts;
    int** dummyStep;
    int* dummyCounts;
    ~ReleaseAtStepSwapGuard() {
      // Restore originals FIRST, then free temporaries; mark temporaries null.
      plan->releaseAtStep_ = savedStep;
      plan->releaseAtStepCounts_ = savedCounts;
      delete[] dummyStep;
      delete[] dummyCounts;
    }
  } releaseAtStepGuard{this, savedReleaseAtStep, savedReleaseAtStepCounts,
                       dummyRelease, zeroedCounts};
  releaseAtStep_ = dummyRelease;
  releaseAtStepCounts_ = zeroedCounts;

  // Reset frozenContextReady to force normal execution path.
  // The frozen path only refreshes external/view-producer inputs — it does NOT
  // refresh regular slot-to-slot inputs, so downstream ops would read stale
  // warmup-era data instead of freshly computed outputs.
  std::vector<SlotPhase> savedVerifySlotPhases(seg.def.endSlot - seg.def.startSlot + 1);
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
    savedVerifySlotPhases[s - seg.def.startSlot] = slots_[s].slotPhase;
    if (slots_[s].slotPhase.isSealed() && !slots_[s].slotPhase.isConstant) {
      slots_[s].slotPhase.unseal();
      slots_[s].slotPhase.shapeCacheValid = true;
    }
  }
  // Set executeCount_ to 0 so shape inference runs fresh
  int savedExecCountGlobal = executeCount_;
  executeCount_ = 0;

  // Dump VARIABLE externals before fresh re-execution
  dspDumpVariableExternals(externalArrays, numExt, externalInputIsVariable_,
                           externalInputNames_, "before-fresh");


  auto freshStatus = executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);

  // Restore all state (temporaries are freed once by releaseAtStepGuard's
  // destructor; the guard also re-restores these same pointers harmlessly).
  releaseAtStep_ = savedReleaseAtStep;
  releaseAtStepCounts_ = savedReleaseAtStepCounts;
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
    slots_[s].slotPhase = savedVerifySlotPhases[s - seg.def.startSlot];  // PRIMARY restore
  }
  executeCount_ = savedExecCountGlobal;
  // seg.exec.executionCount and seg.exec.compilationFailed are restored
  // by ReplayVerifyStateGuard destructor at scope exit.

  if (freshStatus != Status::OK) {
    DSP_DIAG(VERIFY, "REPLAY_VERIFY: slot-by-slot re-execution FAILED (%s path)", pathLabel);
    return;
  }

  DSP_DIAG(VERIFY, "REPLAY_VERIFY: fresh slot-by-slot execution queued on stream=%p "
                   "(no blocking stream sync)", (void*)cudaStr);

  // 4. Compute argmax from FRESH execution
  int freshArgmax = -1;
  if (finalOutputSlot >= 0 && finalOutputSlot < totalOutputSlots_ &&
      outputSlots_[finalOutputSlot] != nullptr) {
    auto* freshFinal = outputSlots_[finalOutputSlot];
    if (freshFinal->lengthOf() > 0 && freshFinal->specialBuffer() != nullptr) {
      freshArgmax = dspArgmax(freshFinal->specialBuffer(), freshFinal->dataType(),
                               freshFinal->lengthOf());
      DSP_DIAG(VERIFY, "REPLAY_VERIFY ARGMAX(fresh): slot=%d argmax=%d (of %lld elements)",
                finalOutputSlot, freshArgmax, (long long)freshFinal->lengthOf());
    }
  }

  // 5. Compare snapshots vs fresh
  int mismatchCount = 0;
  int firstMismatchSlot = -1;
  float worstMaxDiff = 0.0f;
  for (auto& snap : snaps) {
    NDArray* fresh = outputSlots_[snap.slotIdx];
    if (!fresh || !fresh->specialBuffer()) continue;
    int elemSize = DataTypeUtils::sizeOf(snap.dtype);
    if (elemSize <= 0) continue;
    int compareCount = std::min(static_cast<int>(snap.data.size()) / elemSize,
                                 std::min(static_cast<int>(fresh->lengthOf()), 16));
    if (snap.data.empty()) continue;
    std::vector<uint8_t> freshData(compareCount * elemSize);
    float maxDiff = dspMaxDiff(snap.data.data(), freshData.data(), snap.dtype, compareCount);
    if (maxDiff > worstMaxDiff) worstMaxDiff = maxDiff;
    if (maxDiff > 1e-3f) {
      mismatchCount++;
      if (firstMismatchSlot < 0) firstMismatchSlot = snap.slotIdx;
       const char* opName = (snap.stepIdx < numSlots_) ? slots_[snap.stepIdx].ident.opName.c_str() : "?";
      int nShow = std::min(compareCount, 4);
      float rv[4]={0}, fv[4]={0};
      dspBytesToFloat(snap.data.data(), snap.dtype, rv, nShow);
      dspBytesToFloat(freshData.data(), snap.dtype, fv, nShow);
      // Build input info
      std::string inputInfo;
      if (snap.stepIdx < numSlots_) {
        auto& slot = slots_[snap.stepIdx];
        for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
          if (ii > 0) inputInfo += " ";
          int srcIdx = slot.wiring.inputSourceIndices[ii];
          if (srcIdx >= 0) {
            inputInfo += "slot#" + std::to_string(srcIdx);
            if (srcIdx < totalOutputSlots_ && outputSlots_[srcIdx])
              inputInfo += "(len=" + std::to_string(outputSlots_[srcIdx]->lengthOf()) + ")";
          } else {
            int extIdx = -(srcIdx+1);
            inputInfo += "ext#" + std::to_string(extIdx);
            if (extIdx < (int)externalInputNames_.size())
              inputInfo += ":\"" + externalInputNames_[extIdx] + "\"";
          }
        }
      }
      DSP_DIAG(VERIFY, "REPLAY_VERIFY MISMATCH slot=%d step=%d op=%s maxDiff=%.6f "
                "replay=[%.4f,%.4f,%.4f,%.4f] fresh=[%.4f,%.4f,%.4f,%.4f] inputs=[%s]",
                snap.slotIdx, snap.stepIdx, opName, maxDiff,
                rv[0], rv[1], rv[2], rv[3], fv[0], fv[1], fv[2], fv[3],
                inputInfo.c_str());
    }
  }

  if (mismatchCount > 0) {
    DSP_DIAG(VERIFY, "REPLAY_VERIFY SUMMARY: %d/%zu slots exceed 1e-3 tolerance "
              "(first mismatch slot=%d, worst maxDiff=%.6g) path=%s execCount=%d",
              mismatchCount, snaps.size(), firstMismatchSlot, worstMaxDiff,
              pathLabel, executeCount_);
    if (replayArgmax == freshArgmax) {
      DSP_DIAG(VERIFY, "REPLAY_VERIFY ARGMAX: MATCH (replay=%d fresh=%d)", replayArgmax, freshArgmax);
    } else {
      DSP_DIAG(VERIFY, "REPLAY_VERIFY ARGMAX: *** MISMATCH *** (replay=%d fresh=%d)", replayArgmax, freshArgmax);
    }
  } else {
    DSP_DIAG(VERIFY, "REPLAY_VERIFY SUMMARY: ALL MATCH (%zu slots, maxDiff=%.6g) path=%s execCount=%d",
              snaps.size(), worstMaxDiff, pathLabel, executeCount_);
  }
#endif
}

// ═══════════════════════════════════════════════════════════════════════════
// postGraphReplayFixup — unified post-replay fixup for all graph replay paths.
// 1. Ticks device actuality on all slot outputs (graph replay writes device
//    memory directly without registerSpecialUse — without this tick,
//    syncToHost sees stale host data).
// 2. Re-executes ops that need live execution after graph replay:
//    a) Host-only ops (0 CUDA graph nodes, e.g. shape, identity)
//    b) Setup-only ops (contributed graph nodes but 0 compute kernels,
//       e.g. relu whose only nodes are memcpy for alpha + memset — no kernel
//       that reads the input and writes the output). On replay, these ops'
//       memcpy/memset nodes run with baked-in capture-time addresses, so
//       the output stays frozen at capture-time values.
// ═══════════════════════════════════════════════════════════════════════════
Status NativeDynamicShapePlan::postGraphReplayFixup(
    GraphSegment& seg, NDArray** externalArrays, int numExt,
    void* stream, const char* diagTag) {
  return postReplayFixupRange(seg.exec.replayHandle.get(),
                              seg.def.startSlot, seg.def.endSlot,
                              externalArrays, numExt, stream, diagTag);
}

thread_local bool tl_lastPostReplayFixupRanCudaWork = false;

// Records which managed external inputs were already verified and ticked via
// fastPublishesInPlaceWrites + tickWriteDevice during ensureAndSyncStagingBuffers
// in this exact (plan, executeCount) step, so postReplayFixupRange does not
// repeat the same 270 input checks and 60 atomic write-tick RMWs 20us later.
struct TickedManagedExtState {
  const NativeDynamicShapePlan* plan = nullptr;
  int execCount = -1;
  uint64_t token = 0;
  std::vector<uint64_t> extToken;
  std::vector<const NDArray*> extArr;
};
static thread_local TickedManagedExtState tl_tickedManagedExt;

Status NativeDynamicShapePlan::postReplayFixupRange(
    GraphReplayHandle* replayHandle, int startSlot, int endSlot,
    NDArray** externalArrays, int numExt, void* stream, const char* diagTag) {
  tl_lastPostReplayFixupRanCudaWork = false;

  // Authoritative audit = the replayed handle's own capture audit.
  // The plan-global lastCaptureAudit_ is only populated by captureSegment
  // (monolithic path) and was empty or stale-from-another-segment for
  // composite/JIT-captured segments — Step 1 then blanket-ticked device
  // actuality on slots the graph never wrote and Step 2 silently skipped
  // host-only re-exec → host reads D2H'd never-written device memory
  // (initcheck: uninit cudaMemcpy-source via DataBuffer::syncToPrimary) →
  // oscillating ~4% divergence (bgeEncoder NVRTC/PTX).
  const std::vector<::sd::cuda::CaptureAuditEntry>* audit = nullptr;
  if (replayHandle != nullptr) {
    auto* cudaReplay = dynamic_cast<CudaGraphReplayHandle*>(replayHandle);
    if (cudaReplay != nullptr && cudaReplay->getNativeHandle() != nullptr &&
        cudaReplay->getNativeHandle()->hasCaptureAudit()) {
      audit = &cudaReplay->getNativeHandle()->getCaptureAudit();
    }
  }
  if (audit == nullptr && !lastCaptureAudit_.empty()) {
    audit = &lastCaptureAudit_;  // legacy fallback (monolithic path compat)
  }

  // Cache the static per-(plan, audit, range) fixup plan so steady-state replay
  // avoids three O(|audit|) scans and 1500+ OpDescriptor lookups every step.
  struct CachedPostReplayFixupPlan {
    struct VerifiedZeroNodeEntry {
      size_t auditIdx = 0;
      int slotIndex = -1;
      int outSlot0 = -1;
      int inSrc0 = 0;
      const NDArray* verifiedOutArr = nullptr;
      const DataBuffer* verifiedOutDb = nullptr;
      const NDArray* verifiedIn0Arr = nullptr;
      const DataBuffer* verifiedIn0Db = nullptr;
      bool verifiedStable = false;
    };
    struct CachedWrittenInputSlot {
      int stepIdx = -1;
      int numInputs = 0;
      int inSrcIdx[10] = {};
      const NDArray* inArrs[10] = {};
      const LongType* inShapes[10] = {};
      int numWritten = 0;
      int writtenInput[4] = {};
      int writtenSource[4] = {};
      bool allExternalWritten = false;
      bool valid = false;
    };
    const NativeDynamicShapePlan* plan = nullptr;
    const NativeSlot* slotsPtr = nullptr;
    int numSlots = 0;
    int totalOutputSlots = 0;
    const std::vector<::sd::cuda::CaptureAuditEntry>* auditVec = nullptr;
    const ::sd::cuda::CaptureAuditEntry* auditData = nullptr;
    size_t auditSize = 0;
    int startSlot = 0;
    int endSlot = 0;
    uint64_t placementEpoch = 0;
    bool coversRange = false;
    std::vector<int> outputSlotsToTick;
    std::vector<int> alwaysTickOutputSlots;
    std::vector<int> deviceOnlyOutputSlots;
    std::vector<int> writtenInputSlots;
    std::vector<CachedWrittenInputSlot> writtenInputSlotCache;
    std::vector<size_t> step2AuditIndices;
    std::vector<VerifiedZeroNodeEntry> step2ZeroNodeCache;
  };
  struct FixupPlanLookupKey {
    const NativeDynamicShapePlan* plan;
    const std::vector<::sd::cuda::CaptureAuditEntry>* auditVec;
    int startSlot;
    int endSlot;
    bool operator==(const FixupPlanLookupKey& o) const {
      return plan == o.plan && auditVec == o.auditVec &&
             startSlot == o.startSlot && endSlot == o.endSlot;
    }
  };
  struct FixupPlanLookupHash {
    size_t operator()(const FixupPlanLookupKey& k) const {
      size_t h = reinterpret_cast<uintptr_t>(k.plan);
      h ^= reinterpret_cast<uintptr_t>(k.auditVec) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
      h ^= (static_cast<size_t>(k.startSlot) * 2654435761ULL) + (h << 6) + (h >> 2);
      h ^= (static_cast<size_t>(k.endSlot) * 2246822519ULL) + (h << 6) + (h >> 2);
      return h;
    }
  };
  static thread_local std::unordered_map<FixupPlanLookupKey, CachedPostReplayFixupPlan, FixupPlanLookupHash>
      tl_fixupPlanCache;
  const uint64_t fixupPlacementEpoch = dspGetPlacementEpoch();
  CachedPostReplayFixupPlan* cachedPlan = nullptr;
  if (audit != nullptr) {
    const ::sd::cuda::CaptureAuditEntry* auditData = audit->data();
    const size_t auditSize = audit->size();
    const FixupPlanLookupKey fixupKey{this, audit, startSlot, endSlot};
    auto fixupIt = tl_fixupPlanCache.find(fixupKey);
    if (fixupIt != tl_fixupPlanCache.end()) {
      auto& p = fixupIt->second;
      if (p.slotsPtr == slots_ && p.numSlots == numSlots_ &&
          p.totalOutputSlots == totalOutputSlots_ &&
          p.auditData == auditData && p.auditSize == auditSize &&
          p.placementEpoch == fixupPlacementEpoch) {
        cachedPlan = &p;
      }
    }
    if (cachedPlan == nullptr) {
      CachedPostReplayFixupPlan planEntry;
      planEntry.plan = this;
      planEntry.slotsPtr = slots_;
      planEntry.numSlots = numSlots_;
      planEntry.totalOutputSlots = totalOutputSlots_;
      planEntry.auditVec = audit;
      planEntry.auditData = auditData;
      planEntry.auditSize = auditSize;
      planEntry.startSlot = startSlot;
      planEntry.endSlot = endSlot;
      planEntry.placementEpoch = fixupPlacementEpoch;

      std::vector<uint8_t> seenStep(static_cast<size_t>(std::max(0, numSlots_)), 0);
      std::vector<uint8_t> seenOut(static_cast<size_t>(std::max(0, totalOutputSlots_)), 0);
      for (size_t idx = 0; idx < auditSize; ++idx) {
        const auto& entry = (*audit)[idx];
        const int stepIdx = entry.slotIndex;
        if (stepIdx < startSlot || stepIdx > endSlot) continue;
        planEntry.coversRange = true;
        if (stepIdx < 0 || stepIdx >= numSlots_) continue;
        if (entry.nodesContributed > 0 && !seenStep[static_cast<size_t>(stepIdx)]) {
          seenStep[static_cast<size_t>(stepIdx)] = 1;
          const NativeSlot& slot = slots_[stepIdx];
          if (entry.hasDeviceWriteSet) {
            for (int output : entry.deviceWrittenOutputSlots) {
              if (output >= 0 && output < totalOutputSlots_ && !seenOut[static_cast<size_t>(output)]) {
                seenOut[static_cast<size_t>(output)] = 1;
                planEntry.outputSlotsToTick.push_back(output);
              }
            }
          } else {
            for (int o = 0; o < slot.wiring.numOutputs; ++o) {
              const int outIdx = slot.wiring.outputSlotIndices[o];
              if (outIdx >= 0 && outIdx < totalOutputSlots_ && !seenOut[static_cast<size_t>(outIdx)]) {
                seenOut[static_cast<size_t>(outIdx)] = 1;
                planEntry.outputSlotsToTick.push_back(outIdx);
              }
            }
          }
          if (slot.ident.op != nullptr && slot.wiring.inputSourceIndices != nullptr) {
            const auto* descriptor = slot.ident.op->getOpDescriptor();
            if (descriptor != nullptr &&
                (!descriptor->getInputWriteGroups().empty() || descriptor->hasInPlaceWrittenInputs())) {
              planEntry.writtenInputSlots.push_back(stepIdx);
              CachedPostReplayFixupPlan::CachedWrittenInputSlot wCache;
              wCache.stepIdx = stepIdx;
              planEntry.writtenInputSlotCache.push_back(wCache);
            }
          }
        }
        if (entry.nodesContributed == 0 || entry.kernels == 0) {
          // Statically skip entries that are unconditionally proven replay-stable
          // (non-empty outputCoverage with all outputs verified). Entries with empty
          // outputCoverage or setup-only kernels stay in step2AuditIndices for dynamic checks.
          if (entry.nodesContributed == 0 && !entry.outputCoverage.empty() && entry.hasReplayStableOutputs()) {
            continue;
          }
          planEntry.step2AuditIndices.push_back(idx);
          CachedPostReplayFixupPlan::VerifiedZeroNodeEntry zne;
          zne.auditIdx = idx;
          zne.slotIndex = entry.slotIndex;
          if (entry.nodesContributed == 0 && entry.outputCoverage.empty() &&
              entry.slotIndex >= 0 && entry.slotIndex < numSlots_) {
            const NativeSlot& zSlot = slots_[entry.slotIndex];
            if (zSlot.wiring.numOutputs == 1 && zSlot.wiring.outputSlotIndices != nullptr &&
                zSlot.wiring.numInputs >= 1 && zSlot.wiring.inputSourceIndices != nullptr) {
              zne.outSlot0 = zSlot.wiring.outputSlotIndices[0];
              zne.inSrc0 = zSlot.wiring.inputSourceIndices[0];
            }
          }
          planEntry.step2ZeroNodeCache.push_back(zne);
        }
      }
      // Partition outputSlotsToTick into:
      //  - alwaysTickOutputSlots: requested plan outputs and any extra tensor
      //    inputs of ViewOffsetFn slots (whose lastWriteTick() is observed by
      //    refreshStaleViewWrappersInSegment or callers), which always advance
      //    their write tick on every replay.
      //  - deviceOnlyOutputSlots: purely internal intermediate buffers that
      //    never escape the plan; once already exclusively device-actual
      //    (isSpecialActual() && !isPrimaryActual()), skipping redundant atomic
      //    fetch_add + noteSpecialUse() saves ~400 atomic RMWs per decode step.
      std::vector<uint8_t> mustAlwaysTick(static_cast<size_t>(std::max(0, totalOutputSlots_)), 0);
      if (requestedOutputSlotIndices_ != nullptr) {
        for (int ri = 0; ri < numRequestedOutputs_; ++ri) {
          const int reqSlot = requestedOutputSlotIndices_[ri];
          if (reqSlot >= 0 && reqSlot < totalOutputSlots_) {
            mustAlwaysTick[static_cast<size_t>(reqSlot)] = 1;
          }
        }
      }
      for (int s = 0; s < numSlots_; ++s) {
        const NativeSlot& sl = slots_[s];
        if (!sl.hasValueDependentShape() || sl.wiring.numInputs <= 1 || sl.wiring.inputSourceIndices == nullptr) continue;
        const auto* opDesc = sl.ident.op != nullptr ? sl.ident.op->getOpDescriptor() : nullptr;
        if (opDesc == nullptr || opDesc->getViewOffsetFn() == nullptr) continue;
        for (int ii = 1; ii < sl.wiring.numInputs; ++ii) {
          const int src = sl.wiring.inputSourceIndices[ii];
          if (src >= 0 && src < totalOutputSlots_) {
            mustAlwaysTick[static_cast<size_t>(src)] = 1;
          }
        }
      }
      for (int outIdx : planEntry.outputSlotsToTick) {
        if (outIdx >= 0 && outIdx < totalOutputSlots_ && mustAlwaysTick[static_cast<size_t>(outIdx)]) {
          planEntry.alwaysTickOutputSlots.push_back(outIdx);
        } else {
          planEntry.deviceOnlyOutputSlots.push_back(outIdx);
        }
      }
      if (tl_fixupPlanCache.size() >= 512) tl_fixupPlanCache.clear();
      cachedPlan = &(tl_fixupPlanCache[fixupKey] = std::move(planEntry));
    }
    if (!cachedPlan->coversRange) {
      audit = nullptr;
      cachedPlan = nullptr;
    }
  }

  // Step 1: tick device actuality on slot outputs the replayed graph WROTE.
  if (audit == nullptr) {
    DSP_DIAG(FALLBACK,
             "%s: postReplayFixupRange has NO capture audit for [%d-%d] — "
             "blanket-ticking device actuality on ALL outputs (unwritten slots "
             "may be marked device-actual; capture site must populate "
             "CudaGraphHandle's audit via recordSlotAudit/recordAuditEntry)",
             diagTag, startSlot, endSlot);
  }
  if (cachedPlan != nullptr) {
    const auto& alwaysTick = cachedPlan->alwaysTickOutputSlots;
    for (int outIdx : alwaysTick) {
      NDArray* arr = outputSlots_[outIdx];
      if (arr != nullptr && arr->dataBuffer() != nullptr && !arr->dataBuffer()->isClosed()) {
        arr->tickWriteDevice();
      }
    }
    const auto& devOnlyTick = cachedPlan->deviceOnlyOutputSlots;
    const size_t nDevOnly = devOnlyTick.size();
    for (size_t ti = 0; ti < nDevOnly; ++ti) {
#if defined(__GNUC__) || defined(__clang__)
      if (ti + 2 < nDevOnly) {
        NDArray* nextArr = outputSlots_[devOnlyTick[ti + 2]];
        if (nextArr != nullptr) __builtin_prefetch(nextArr, 0, 1);
      }
#endif
      NDArray* arr = outputSlots_[devOnlyTick[ti]];
      if (arr == nullptr) continue;
      DataBuffer* db = arr->dataBuffer();
      if (db == nullptr || db->isClosed()) continue;
      if (!db->isSpecialActual() || db->isPrimaryActual()) {
        arr->tickWriteDevice();
      }
    }
    auto resolveCachedSrc = [&](int src) -> NDArray* {
      if (src >= 0) return (outputSlots_ != nullptr && src < totalOutputSlots_) ? outputSlots_[src] : nullptr;
      const int eIdx = -(src + 1);
      return (externalArrays != nullptr && eIdx < numExt) ? externalArrays[eIdx] : nullptr;
    };
    const bool stagingTickedThisExec =
        (tl_tickedManagedExt.plan == this &&
         tl_tickedManagedExt.execCount == executeCount_ &&
         tl_tickedManagedExt.token != 0);
    const uint64_t stagingTickTok = tl_tickedManagedExt.token;
    const size_t stagingTickSize = tl_tickedManagedExt.extToken.size();
    for (size_t wi = 0; wi < cachedPlan->writtenInputSlots.size(); ++wi) {
      auto& wCache = cachedPlan->writtenInputSlotCache[wi];
      if (wCache.valid) {
        if (stagingTickedThisExec && wCache.allExternalWritten && wCache.numWritten > 0 &&
            externalArrays != nullptr) {
          bool allAlreadyTicked = true;
          for (int r = 0; r < wCache.numWritten; ++r) {
            const int eIdx = -(wCache.writtenSource[r] + 1);
            if (eIdx < 0 || eIdx >= numExt || static_cast<size_t>(eIdx) >= stagingTickSize ||
                tl_tickedManagedExt.extToken[static_cast<size_t>(eIdx)] != stagingTickTok ||
                tl_tickedManagedExt.extArr[static_cast<size_t>(eIdx)] != externalArrays[eIdx]) {
              allAlreadyTicked = false;
              break;
            }
          }
          if (allAlreadyTicked) {
            continue;
          }
        }
        bool inputsMatch = true;
        const int nIn = wCache.numInputs;
        for (int k = 0; k < nIn; ++k) {
          NDArray* a = resolveCachedSrc(wCache.inSrcIdx[k]);
          if (a != wCache.inArrs[k] || (a != nullptr && a->shapeInfo() != wCache.inShapes[k])) {
            inputsMatch = false;
            break;
          }
        }
        if (inputsMatch) {
          for (int r = 0; r < wCache.numWritten; ++r) {
            const int source = wCache.writtenSource[r];
            NDArray* array = resolveCachedSrc(source);
            if (array == nullptr || array->dataBuffer() == nullptr || array->dataBuffer()->isClosed()) continue;
            array->tickWriteDevice();
            if (source >= 0) dirtySlotGenerations_[source] = currentDirtyGeneration_;
            DSP_DIAG(EXECUTE, "%s: input-write publication slot=%d input=%d source=%d",
                     diagTag, wCache.stepIdx, wCache.writtenInput[r], source);
          }
          continue;
        }
      }
      const int stepIdx = cachedPlan->writtenInputSlots[wi];
      const NativeSlot& wSlot = slots_[stepIdx];
      const int nIn = wSlot.wiring.numInputs;
      if (nIn > 0 && nIn <= 10 && wSlot.wiring.inputSourceIndices != nullptr) {
        int numWritten = 0;
        bool cacheable = true;
        bool allExtWritten = true;
        dsp::forEachOpWrittenInput(wSlot, externalArrays, numExt, outputSlots_, totalOutputSlots_,
            [&](int input, int source, NDArray* array) {
              if (numWritten < 4) {
                wCache.writtenInput[numWritten] = input;
                wCache.writtenSource[numWritten] = source;
                if (source >= 0) allExtWritten = false;
                ++numWritten;
              } else {
                cacheable = false;
              }
              if (array->dataBuffer() == nullptr || array->dataBuffer()->isClosed()) return;
              array->tickWriteDevice();
              if (source >= 0) dirtySlotGenerations_[source] = currentDirtyGeneration_;
              DSP_DIAG(EXECUTE, "%s: input-write publication slot=%d input=%d source=%d",
                       diagTag, stepIdx, input, source);
            });
        if (cacheable) {
          wCache.numInputs = nIn;
          for (int k = 0; k < nIn; ++k) {
            const int src = wSlot.wiring.inputSourceIndices[k];
            wCache.inSrcIdx[k] = src;
            NDArray* a = resolveCachedSrc(src);
            wCache.inArrs[k] = a;
            wCache.inShapes[k] = a != nullptr ? a->shapeInfo() : nullptr;
          }
          wCache.numWritten = numWritten;
          wCache.allExternalWritten = allExtWritten;
          wCache.valid = true;
        } else {
          wCache.valid = false;
        }
      } else {
        dsp::forEachOpWrittenInput(wSlot, externalArrays, numExt, outputSlots_, totalOutputSlots_,
            [&](int input, int source, NDArray* array) {
              if (array->dataBuffer() == nullptr || array->dataBuffer()->isClosed()) return;
              array->tickWriteDevice();
              if (source >= 0) dirtySlotGenerations_[source] = currentDirtyGeneration_;
              DSP_DIAG(EXECUTE, "%s: input-write publication slot=%d input=%d source=%d",
                       diagTag, stepIdx, input, source);
            });
      }
    }
  } else {
    for (int stepIdx = startSlot; stepIdx <= endSlot; stepIdx++) {
      if (stepIdx < 0 || stepIdx >= numSlots_) continue;
      const NativeSlot& slot = slots_[stepIdx];
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        int outIdx = slot.wiring.outputSlotIndices[o];
        if (outIdx < 0 || outIdx >= totalOutputSlots_) continue;
        NDArray* arr = outputSlots_[outIdx];
        if (arr != nullptr && arr->dataBuffer() != nullptr && !arr->dataBuffer()->isClosed()) {
          arr->tickWriteDevice();
        }
      }
      dsp::forEachOpWrittenInput(slot, externalArrays, numExt, outputSlots_, totalOutputSlots_,
          [&](int input, int source, NDArray* array) {
            if (array->dataBuffer() == nullptr || array->dataBuffer()->isClosed()) return;
            array->tickWriteDevice();
            if (source >= 0) dirtySlotGenerations_[source] = currentDirtyGeneration_;
            DSP_DIAG(EXECUTE, "%s: input-write publication slot=%d input=%d source=%d",
                     diagTag, stepIdx, input, source);
          });
    }
  }

  // Step 1b: drifted (REBOUND) device-managed externals this range writes in
  // place were written at their captured address. Mark them dirty; copy them
  // back into the caller's live buffers, ordered after the replay, once the
  // range holding their LAST writer slot has replayed. Step 2's host
  // re-executions and any other eager accessor publish a still-dirty entry
  // first (platformExecuteSlot), as do the next staging pass and the end of
  // the execution.
  if (!pendingReboundWritebacks_.empty()) {
    tl_lastPostReplayFixupRanCudaWork = true;
    const std::string writebackError = flushReboundWritebacks(
        stream != nullptr ? *static_cast<cudaStream_t*>(stream) : nullptr, startSlot, endSlot);
    if (!writebackError.empty()) {
      DSP_DIAG(EXECUTE, "%s: REBOUND write-back failed for [%d-%d]: %s",
               diagTag, startSlot, endSlot, writebackError.c_str());
      recordCudaGraphStatusDetailIfMissing(
          Status::KERNEL_FAILURE,
          std::string("CUDA graph replay REBOUND write-back [") +
              std::to_string(startSlot) + "-" + std::to_string(endSlot) + "]: " +
              writebackError);
      return Status::KERNEL_FAILURE;
    }
  }

  // Step 2: re-execute ops that have no compute kernel in the captured graph.
  if (cachedPlan != nullptr && !cachedPlan->step2AuditIndices.empty()) {
    const cudaStream_t fixupStream =
        stream != nullptr ? *static_cast<cudaStream_t*>(stream) : nullptr;
    for (size_t s2Pos = 0; s2Pos < cachedPlan->step2AuditIndices.size(); ++s2Pos) {
      const size_t idx = cachedPlan->step2AuditIndices[s2Pos];
      const auto& entry = (*audit)[idx];
      if (entry.slotIndex >= 0 && entry.slotIndex < numSlots_) {
        if (entry.nodesContributed == 0) {
          bool stableOutputs = entry.hasReplayStableOutputs();
          if (entry.outputCoverage.empty()) {
            auto& zne = cachedPlan->step2ZeroNodeCache[s2Pos];
            NDArray* curOut0 = (zne.outSlot0 >= 0 && zne.outSlot0 < totalOutputSlots_)
                                   ? outputSlots_[zne.outSlot0] : nullptr;
            const DataBuffer* curOutDb0 = curOut0 != nullptr ? curOut0->dataBuffer() : nullptr;
            NDArray* curIn0 = zne.outSlot0 >= 0 ? resolveViewInput(zne.inSrc0, externalArrays, numExt) : nullptr;
            const DataBuffer* curInDb0 = curIn0 != nullptr ? curIn0->dataBuffer() : nullptr;
            if (zne.verifiedStable && zne.outSlot0 >= 0 &&
                curOut0 != nullptr && curOut0 == zne.verifiedOutArr && curOutDb0 == zne.verifiedOutDb &&
                curIn0 == zne.verifiedIn0Arr && curInDb0 == zne.verifiedIn0Db) {
              stableOutputs = true;
            } else {
              const auto coverage = classifyZeroNodeOutputs(
                  slots_[entry.slotIndex], outputSlots_, totalOutputSlots_,
                  [&](int source) { return resolveViewInput(source, externalArrays, numExt); },
                  slots_, numSlots_, *audit, requestedOutputSlotIndices_, numRequestedOutputs_);
              stableOutputs = !coverage.empty();
              for (auto output : coverage) {
                if (output == ::sd::cuda::CaptureOutputCoverage::UNVERIFIED) stableOutputs = false;
              }
              if (stableOutputs && zne.outSlot0 >= 0 && curOut0 != nullptr) {
                zne.verifiedOutArr = curOut0;
                zne.verifiedOutDb = curOutDb0;
                zne.verifiedIn0Arr = curIn0;
                zne.verifiedIn0Db = curInDb0;
                zne.verifiedStable = true;
              } else {
                zne.verifiedStable = false;
              }
            }
          }
          if (stableOutputs) {
            DSP_DIAG(EXECUTE, "%s: post-replay fixup skip slot %d (%s) — proven replay-stable outputs",
                     diagTag, entry.slotIndex, entry.opName.c_str());
            continue;
          }
          recordCudaGraphStatusDetailIfMissing(
              Status::KERNEL_FAILURE, "CUDA replay has unverified zero-node tensor outputs at step " +
                  std::to_string(entry.slotIndex) + " (" + entry.opName + ")");
          return Status::KERNEL_FAILURE;
        }
        if (slotSkipsPostReplayFixup(slots_[entry.slotIndex])) {
          DSP_DIAG(EXECUTE, "%s: post-replay fixup skip slot %d (%s) — %s",
                   diagTag, entry.slotIndex, entry.opName.c_str(),
                   postReplayFixupSkipReason(slots_[entry.slotIndex]));
          continue;
        }
      }
      const char* reason = (entry.nodesContributed == 0) ? "host-only (0 nodes)"
                           : "setup-only (0 kernels)";
      DSP_DIAG(EXECUTE, "%s: post-replay re-exec slot %d (%s) — %s "
               "(nodes=%zu kernels=%d memcpys=%d memsets=%d)",
               diagTag, entry.slotIndex, entry.opName.c_str(), reason,
               entry.nodesContributed, entry.kernels, entry.memcpys, entry.memsets);
      ScopedDspGapStream gapStreamFixupGuard(fixupStream);
      SyncOverride reExecSync(*this, diagTag);
      tl_lastPostReplayFixupRanCudaWork = true;
      auto slotStatus = executeSlot(entry.slotIndex, externalArrays, numExt, stream);
      if (slotStatus != Status::OK) {
        DSP_DIAG(EXECUTE, "%s: re-exec slot %d FAILED status=%s (%d)",
                 diagTag, entry.slotIndex, dsp::dspStatusName(slotStatus),
                 static_cast<int>(slotStatus));
        recordCudaGraphStatusDetailIfMissing(
            slotStatus,
            std::string("CUDA graph replay fixup slot ") +
                std::to_string(entry.slotIndex) + " (" + entry.opName +
                ") returned " + dsp::dspStatusName(slotStatus) + " (" +
                std::to_string(static_cast<int>(slotStatus)) + ")");
        return slotStatus;
      }
    }
  }

  return Status::OK;
}

// ═══════════════════════════════════════════════════════════════════════════
// flushReboundWritebacks — publish a drifted in-place external's graph writes.
//
// A device-managed external whose live allocation moved after capture is
// refreshed INTO the captured address before replay (refreshCapturedManaged-
// Address). When an op of the replayed range writes that external in place
// (OpDescriptor in-place-written metadata, resolved per external by
// computeExternalInputsWrittenInPlace), the graph's writes land in the captured
// copy; the caller's live buffer must receive them too. Per queued entry of
// this device whose writer slot lies in [startSlot, endSlot]:
//   contiguous  -> stream-ordered copy captured -> live, ordered after the
//                  replay (same device: on the replay stream; other device:
//                  dspOrderedCrossDeviceCopy with the replay stream as the
//                  RAW producer), then the live buffer's write event is
//                  recorded on the issuing stream and the replay stream waits
//                  for it (WAR: the next replay rewrites the captured copy);
//   strided view -> stride-aware assign from a non-owning wrapper over the
//                  captured address, on the replay stream (same rule as the
//                  REBOUND refresh).
// The live buffer is then marked device-authoritative. No host wait.
//
// Write-back happens ONCE per call per external, after the replay range that
// holds its LAST in-place writer slot (externalInPlaceWriterSlots_.back()):
// an earlier writer range only marks the entry dirty, because later graph
// readers and writers use the captured copy. Anything that reads the LIVE
// buffer before that point publishes the dirty entry first
// (flushDirtyReboundWritebacks: eager accessor slot, next staging pass, end of
// execution), and publishing clears the mark.
// ═══════════════════════════════════════════════════════════════════════════
bool NativeDynamicShapePlan::reboundBakedAddressCurrent(const PendingReboundWriteback& entry) const {
  if (entry.isStagingCopy) {
    NDArray* staging = nullptr;
    if (entry.device == 0) {
      if (placeholderStagingBuffers_ != nullptr && entry.extIdx >= 0 && entry.extIdx < numExternalInputs_) {
        staging = placeholderStagingBuffers_[entry.extIdx];
      }
    } else {
      auto it = deviceStagingBuffers_.find(entry.device);
      if (it != deviceStagingBuffers_.end() && entry.extIdx >= 0 &&
          entry.extIdx < static_cast<int>(it->second.size())) {
        staging = it->second[entry.extIdx];
      }
    }
    return staging != nullptr && residentDeviceAddress(staging) == entry.bakedAddr;
  }
  // A capture during this call re-baked the live address: the graph wrote
  // the live buffer directly and the old captured copy is stale.
  auto deviceBaked = managedExtBakedAddrs_.find(entry.device);
  if (deviceBaked == managedExtBakedAddrs_.end()) return false;
  auto baked = deviceBaked->second.find(entry.extIdx);
  return baked != deviceBaked->second.end() && baked->second == entry.bakedAddr;
}

std::string NativeDynamicShapePlan::flushReboundWritebacks(cudaStream_t replayStream,
                                                          int startSlot, int endSlot) {
  if (pendingReboundWritebacks_.empty()) return {};
  if (replayStream != nullptr && DebugHelper::streamIsBeingCaptured(&replayStream)) {
    // A capture is being recorded, not replayed: its graph will bake the live
    // address, so there are no captured-copy writes to publish.
    return {};
  }
  int device = -1;
  const cudaError_t deviceErr = cudaGetDevice(&device);
  if (deviceErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(deviceErr, "flushReboundWritebacks: cudaGetDevice failed");
    return std::string("cudaGetDevice failed: ") + cudaGetErrorString(deviceErr);
  }

  for (PendingReboundWriteback& entry : pendingReboundWritebacks_) {
    if (entry.device != device || entry.ext == nullptr || entry.bakedAddr == nullptr) continue;
    if (entry.extIdx < 0 || entry.extIdx >= static_cast<int>(externalInPlaceWriterSlots_.size())) continue;
    const auto& writers = externalInPlaceWriterSlots_[entry.extIdx];
    if (writers.empty()) continue;
    bool writerReplayed = false;
    for (int writer : writers) {
      if (writer >= startSlot && writer <= endSlot) {
        writerReplayed = true;
        break;
      }
    }
    if (writerReplayed && reboundBakedAddressCurrent(entry)) {
      entry.dirty = true;
      entry.dirtyStream = replayStream;
    }
    // No writer after this range: the captured copy now holds the call's
    // final in-place writes. Publish them once.
    if (entry.dirty && writers.back() <= endSlot) {
      std::string error = writeBackReboundEntry(entry);
      if (!error.empty()) return error;
    }
  }
  return {};
}

std::string NativeDynamicShapePlan::flushDirtyReboundWritebacks(int accessorSlot,
                                                               cudaStream_t orderStream) {
  return flushSelectedDirtyReboundWritebacks(accessorSlot, nullptr, orderStream);
}

std::string NativeDynamicShapePlan::flushDirtyReboundWritebacksForBuffers(
    const std::vector<const DataBuffer*>& buffers, cudaStream_t orderStream) {
  if (buffers.empty()) return {};
  return flushSelectedDirtyReboundWritebacks(-1, &buffers, orderStream);
}

// Every dirty entry is published BEFORE a capture begins (or an arg table is
// re-recorded): the capture bakes the live address, after which
// reboundBakedAddressCurrent no longer recognises the captured copy that
// holds the pending writes. Nothing here may leave an entry dirty silently.
std::string NativeDynamicShapePlan::publishDirtyReboundWritebacksBeforeCapture(cudaStream_t orderStream,
                                                                               const char* reason) {
  if (pendingReboundWritebacks_.empty()) return {};
  int dirtyCount = 0;
  for (const PendingReboundWriteback& entry : pendingReboundWritebacks_) {
    if (entry.dirty) dirtyCount++;
  }
  if (dirtyCount == 0) return {};
  const char* why = reason != nullptr ? reason : "capture";
  // A stream that is already recording would bake the write-back copy into
  // the graph instead of executing it.
  if (orderStream != nullptr && DebugHelper::streamIsBeingCaptured(&orderStream)) {
    return std::string("pre-capture REBOUND publish (") + why + "): " + std::to_string(dirtyCount) +
           " dirty captured-copy write-back(s) pending while the order stream is already capturing";
  }
  const std::string error = flushSelectedDirtyReboundWritebacks(-1, nullptr, orderStream);
  if (!error.empty()) return std::string("pre-capture REBOUND publish (") + why + "): " + error;
  // flushSelected skips an entry whose producing stream is itself recording;
  // such an entry would now be re-baked unpublished.
  for (const PendingReboundWriteback& entry : pendingReboundWritebacks_) {
    if (!entry.dirty) continue;
    return std::string("pre-capture REBOUND publish (") + why + "): ext[" + std::to_string(entry.extIdx) +
           "] dirty on device " + std::to_string(entry.device) +
           " cannot be published: its replay stream is capturing";
  }
  DSP_DIAG(MEMORY, "STAGING_REBOUND: published %d dirty write-back(s) before %s", dirtyCount, why);
  return {};
}

std::string NativeDynamicShapePlan::flushSelectedDirtyReboundWritebacks(
    int accessorSlot, const std::vector<const DataBuffer*>* buffers, cudaStream_t orderStream) {
  if (pendingReboundWritebacks_.empty()) return {};
  auto selected = [&](const PendingReboundWriteback& entry) -> bool {
    if (!entry.dirty) return false;
    if (accessorSlot >= 0 && !slotAccessesExternalStorage(entry.extIdx, accessorSlot)) return false;
    if (buffers != nullptr) {
      const DataBuffer* live = entry.ext != nullptr ? entry.ext->dataBuffer() : nullptr;
      if (live == nullptr || std::find(buffers->begin(), buffers->end(), live) == buffers->end()) return false;
    }
    return true;
  };
  int callerDevice = -1;
  bool anyDirty = false;
  for (const PendingReboundWriteback& entry : pendingReboundWritebacks_) {
    if (!selected(entry)) continue;
    anyDirty = true;
    break;
  }
  if (!anyDirty) return {};
  const cudaError_t deviceErr = cudaGetDevice(&callerDevice);
  if (deviceErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(deviceErr, "flushSelectedDirtyReboundWritebacks: cudaGetDevice failed");
    return std::string("cudaGetDevice failed: ") + cudaGetErrorString(deviceErr);
  }
  // A capturing order stream records, it does not execute: a copy ordered
  // into it would be baked into the graph. The entries stay dirty for the
  // next uncaptured flush point.
  if (orderStream != nullptr && DebugHelper::streamIsBeingCaptured(&orderStream)) return {};

  std::string error;
  for (PendingReboundWriteback& entry : pendingReboundWritebacks_) {
    if (!selected(entry)) continue;
    cudaStream_t dirtyStream = entry.dirtyStream;
    if (dirtyStream != nullptr && DebugHelper::streamIsBeingCaptured(&dirtyStream)) continue;
    DataBuffer* liveBuffer = entry.ext != nullptr ? entry.ext->dataBuffer() : nullptr;
    error = writeBackReboundEntry(entry);
    if (!error.empty()) break;
    if (orderStream != nullptr && liveBuffer != nullptr && !liveBuffer->isClosed()) {
      const cudaError_t rebindDeviceErr = cudaSetDevice(callerDevice);
      if (rebindDeviceErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(rebindDeviceErr, "flushSelectedDirtyReboundWritebacks: cudaSetDevice failed");
        error = "ext[" + std::to_string(entry.extIdx) + "] cannot rebind caller device " +
                std::to_string(callerDevice);
        break;
      }
      try {
        // The accessor / exit stream reads the published live bytes.
        liveBuffer->waitForSpecialWriteEvent(orderStream);
      } catch (const std::exception& e) {
        error = "ext[" + std::to_string(entry.extIdx) + "] write-back ordering failed: " + e.what();
        break;
      }
    }
  }
  const cudaError_t restoreCallerDeviceErr = cudaSetDevice(callerDevice);
  if (restoreCallerDeviceErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(restoreCallerDeviceErr, "flushSelectedDirtyReboundWritebacks: cudaSetDevice restore failed");
    if (error.empty()) error = "cannot restore caller device " + std::to_string(callerDevice);
  }
  return error;
}

int NativeDynamicShapePlan::discardDirtyReboundWritebacks() {
  int dropped = 0;
  for (PendingReboundWriteback& entry : pendingReboundWritebacks_) {
    if (entry.dirty) dropped++;
    entry.dirty = false;
    entry.dirtyStream = nullptr;
  }
  return dropped;
}

std::string NativeDynamicShapePlan::writeBackReboundEntry(PendingReboundWriteback& entry) {
  // Cleared first: whatever the outcome, these replayed writes are published
  // (or reported as failed) exactly once. A dirty entry holds writes the live
  // buffer lacks, so every path that cannot publish them is a failure, never
  // a silent drop.
  const cudaStream_t replayStream = entry.dirtyStream;
  entry.dirty = false;
  entry.dirtyStream = nullptr;
  const std::string label = "ext[" + std::to_string(entry.extIdx) + "] ";
  if (entry.ext == nullptr || entry.bakedAddr == nullptr || entry.device < 0) {
    return label + "dirty captured-copy writes have no live array, captured address or device";
  }
  if (!reboundBakedAddressCurrent(entry)) {
    // A capture re-baked this external before its captured-copy writes were
    // published (publishDirtyReboundWritebacksBeforeCapture must run first).
    return label + "dirty captured-copy writes at " + std::to_string(reinterpret_cast<uintptr_t>(entry.bakedAddr)) +
           " on device " + std::to_string(entry.device) + " were re-baked by a capture before publication";
  }
  NDArray* ext = entry.ext;
  DataBuffer* liveBuffer = ext->dataBuffer();
  if (liveBuffer == nullptr || liveBuffer->isClosed()) {
    return label + "live buffer was closed while it still lacked replayed in-place writes";
  }
  if (ext->isEmpty()) return {};  // no bytes to publish
  void* liveAddr = residentDeviceAddress(ext);
  if (liveAddr == nullptr) {
    return label + "live buffer has no resident device allocation to receive replayed in-place writes";
  }
  if (liveAddr == entry.bakedAddr) return {};  // the graph wrote the live buffer itself
  const size_t bytes = static_cast<size_t>(ext->lengthOf()) * ext->sizeOfT();
  if (bytes == 0) return {};

  const int device = entry.device;
  const cudaError_t bindDeviceErr = cudaSetDevice(device);
  if (bindDeviceErr != cudaSuccess) {
    DebugHelper::clearExpectedCudaError(bindDeviceErr, "writeBackReboundEntry: cudaSetDevice failed");
    return "ext[" + std::to_string(entry.extIdx) + "] cannot bind replay device " + std::to_string(device);
  }
  // The replay stream (or, for a legacy-stream replay, this thread's blocking
  // per-thread stream, which orders after legacy work) is the RAW producer.
  const cudaStream_t producer = replayStream != nullptr ? replayStream : cudaStreamPerThread;

  {
    if (shape::strideDescendingCAscendingF(ext->shapeInfo())) {
      cudaPointerAttributes liveAttrs;
      const cudaError_t attrErr = cudaPointerGetAttributes(&liveAttrs, liveAddr);
      if (attrErr != cudaSuccess) DebugHelper::clearExpectedCudaError(attrErr, "writeBackReboundEntry: cudaPointerGetAttributes failed");
      const int liveDevice = (attrErr == cudaSuccess && liveAttrs.type == cudaMemoryTypeDevice)
          ? liveAttrs.device : device;
      // Same device: on the replay stream itself. Other device: the per-thread
      // stream there, after the replay by event (helper leaves liveDevice current).
      const cudaStream_t issueStream = liveDevice == device ? replayStream : nullptr;
      const cudaError_t copyErr = dspOrderedCrossDeviceCopy(
          liveAddr, liveDevice, issueStream, entry.bakedAddr, device, producer, bytes);
      if (copyErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(copyErr, "writeBackReboundEntry: dspOrderedCrossDeviceCopy failed");
        cudaSetDevice(device);
        return "ext[" + std::to_string(entry.extIdx) + "] copy captured->live failed (source device " +
               std::to_string(device) + ", live device " + std::to_string(liveDevice) + "): " +
               cudaGetErrorString(copyErr);
      }
      try {
        // Publish the live buffer's new contents for its own consumers and
        // order its next free/reuse after the copy. The DSP stream guard is
        // cleared so the record is not suppressed as in-plan traffic.
        DspStreamGuard publishGuard(nullptr);
        liveBuffer->recordSpecialWriteEvent(issueStream != nullptr ? issueStream : cudaStreamPerThread);
        cudaSetDevice(device);
        // WAR: the next replay rewrites the captured copy this copy reads.
        if (liveDevice != device) liveBuffer->waitForSpecialWriteEvent(producer);
      } catch (const std::exception& e) {
        cudaSetDevice(device);
        return "ext[" + std::to_string(entry.extIdx) + "] write-back publish failed: " + e.what();
      }
    } else {
      // The captured address is the view's first element (residentDeviceAddress adds the
      // view offset), so the wrapper's allocation base sits ext->offset() elements before it.
      // The wrapper then carries ext's exact descriptor and offset over a buffer as long as the
      // live one: the constructor's span check bounds every element the strides reach --
      // including below the view start for a negative stride -- instead of claiming the live
      // buffer's whole length from the view start.
      void* bakedSourceBase = static_cast<void*>(static_cast<int8_t*>(entry.bakedAddr) -
                                                 ext->offset() * ext->sizeOfT());
      DataBuffer* bakedSourceDb = new DataBuffer(nullptr, bakedSourceBase,
                                                 liveBuffer->getLenInBytes(), ext->dataType(),
                                                 /*isOwnerPrimary=*/false, /*isOwnerSpecial=*/false);
      // Device-only source: the captured bytes are authoritative.
      bakedSourceDb->writeSpecial();
      NDArray* bakedSource = nullptr;
      try {
        bakedSource = new NDArray(bakedSourceDb, ext->shapeInfo(), LaunchContext::defaultContext(),
                                  ext->offset());
        ScopedDspGapStream writebackGap(replayStream);
        // No specific checked call precedes this; establish a clean baseline
        // so the assignErr check right below reflects only this assign().
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
            "writeBackReboundEntry: pending CUDA error before strided write-back assign");
        ext->assign(bakedSource);
      } catch (const std::exception& e) {
        delete bakedSource;
        delete bakedSourceDb;
        return "ext[" + std::to_string(entry.extIdx) + "] strided write-back failed: " + e.what();
      }
      const cudaError_t assignErr = cudaGetLastError();
      delete bakedSource;
      delete bakedSourceDb;
      if (assignErr != cudaSuccess) {
        return "ext[" + std::to_string(entry.extIdx) + "] strided write-back failed: " +
               cudaGetErrorString(assignErr);
      }
      try {
        // Publish the assign (issued on the replay stream) so a reader on
        // another stream - an eager accessor, the exit stream - can order
        // after it.
        DspStreamGuard publishGuard(nullptr);
        liveBuffer->recordSpecialWriteEvent(producer);
      } catch (const std::exception& e) {
        return "ext[" + std::to_string(entry.extIdx) + "] strided write-back publish failed: " + e.what();
      }
    }
    ext->tickWriteDevice();
    noteReboundWriteback(bytes);
    DSP_DIAG(MEMORY, "STAGING_REBOUND[%d]: wrote back %zu in-place bytes captured=%p -> live=%p",
             entry.extIdx, bytes, entry.bakedAddr, liveAddr);
  }
  return {};
}

// ═══════════════════════════════════════════════════════════════════════════
// replayMonolithicGraph — consolidated monolithic CUDA graph replay sequence.
// Replaces duplicated inline replay blocks in executeSegmentWithGraph (regular
// replay) and platformTryFrozenFastPath (monolithic branch).
//
// Sequence:
//   1. Triton arg table refresh (generation-counter gated)
//   2. prezeroSegmentOutputs (zero accumulator slots)
//   3. cuBLAS workspace zero
//   4. replayHandle->replay(stream)
//   5. Counter increments (totalGraphReplays_, executionCount, lastReplayExecCount)
//   6. postGraphReplayFixup (tick device actuality + host-only re-execution)
//   7. performReplayVerify (if tritonVerifyKernels enabled)
//
// Caller is responsible for:
//   - performPreReplaySync (H2D + staging D2D) — done once per execute, not per segment
//   - Slot address drift check (cudagraph.cu caller invalidates before calling this)
//   - Binding CUDA device (bindSegmentCudaDevice)
//   - Checking replayHandle->isReady()
// ═══════════════════════════════════════════════════════════════════════════
Status NativeDynamicShapePlan::replayMonolithicGraph(
    GraphSegment& seg, NDArray** externalArrays, int numExt,
    void* stream, const char* diagTag) {

  cudaStream_t cudaStr = (stream != nullptr)
      ? *static_cast<cudaStream_t*>(stream) : nullptr;

  // ADR-0145 fast-replay gap fix: re-validate EXTERNAL_INPUT checkIndices /
  // band-bound guards on EVERY monolithic replay call, unconditionally —
  // independent of the needsArgRefresh() branch below. needsArgRefresh()
  // tracks whether a buffer ADDRESS changed, not whether a placeholder's
  // VALUE changed; a value can change every call while staged into the same
  // stable address, and on this fast path (needsArgRefresh()==false) no
  // backend-specific refresh (Triton's refreshArgTablesForReplay) or rebind
  // (JIT/NVRTC/PTX's bindJitScatterIndex, only reachable via jitExecuteSegment,
  // which a captured graph's replay never calls) runs at all. externalArrays
  // is this call's own parameter; the guards read only host-actual values,
  // with no coherence call, and leave device-resident ones to the device
  // record, so no sync is introduced. See
  // checkExternalInputRuntimeGuardsForReplay's declaration comment
  // (NativeDynamicShapePlan.h) and definition comment
  // (impl/NativeDynamicShapePlan.cpp) for the full rationale.
  {
    const Status guardStatus =
        checkExternalInputRuntimeGuardsForReplay(seg, externalArrays, numExt);
    if (guardStatus != Status::OK) return guardStatus;
  }

  // ── Step 1: Triton arg table refresh (generation-counter gated) ──
  // needsArgRefresh() is true when:
  //   (a) Triton arg tables need refreshing for a new input shape/address, OR
  //   (b) VIEW-BUF-CHANGE fired (view-of-ext-input address changed) and bumped
  //       argTableGeneration to prevent the frozen fast path from replaying the
  //       segment with stale baked device addresses (→ err700).
  // markArgsCurrent() is called unconditionally so case (b) is always cleared
  // after the segment is successfully replayed in the normal path.
#if HAVE_TRITON
  auto* const tritonBackend =
      dynamic_cast<TritonGraphBackend*>(seg.resolvedGraphBackend);
#endif

  const bool argsRefreshedThisCall = seg.exec.needsArgRefresh();
  if (argsRefreshedThisCall) {
#if HAVE_TRITON
    if (tritonBackend != nullptr) {
      auto refreshStatus = tritonBackend->refreshArgTablesForReplay(
          seg, externalArrays, numExt, outputSlots_, totalOutputSlots_, stream);
      if (refreshStatus != Status::OK) {
        seg.exec.markArgsStale();
        return refreshStatus;
      }
      tritonBackend->copyConsolidatedArgTableToDevice(seg, stream);
    }
#endif

    seg.exec.markArgsCurrent();
  } else {
    DSP_DIAG(EXECUTE, "%s: args current — skip refresh seg[%d-%d]",
             diagTag, seg.def.startSlot, seg.def.endSlot);
  }

  // ── Step 1b: Slot address drift guard for monolithic CUDA graph ───────────
  // Match compositeReplay's stability contract (kMonolithicAddrStableSkipThreshold=3,
  // kMonolithicAddrRecheckInterval=64): once slot addresses have matched across >=3
  // replays and no arg refresh ran on this call, skip the O(numSlots) hash except
  // on every 64th execution. platformTryFrozenFastPath already forces a full hash
  // whenever any view wrapper was refreshed before entering this function.
  static constexpr int kMonolithicAddrStableSkipThreshold = 3;
  static constexpr int kMonolithicAddrRecheckInterval = 64;
  bool slotAddressesVerified = false;
  if (seg.exec.capturedSlotAddrHash != 0) {
    const bool skipSlotHash =
        !argsRefreshedThisCall &&
        (seg.exec.slotAddrStableCount >= kMonolithicAddrStableSkipThreshold) &&
        ((seg.exec.executionCount % kMonolithicAddrRecheckInterval) != 0);
    if (skipSlotHash) {
      seg.exec.slotAddrStableCount++;
      slotAddressesVerified = true;
    } else {
      LongType currentSlotHash = dspObservedSlotAddrHash(
          slots_, numSlots_, outputSlots_, seg.def.startSlot, seg.def.endSlot,
          totalOutputSlots_);
      if (seg.exec.slotAddrDrifted(currentSlotHash)) {
        seg.exec.slotAddrStableCount = 0;
        DSP_DIAG(EXECUTE,
                 "%s: MONOLITHIC_SLOT_ADDR_DRIFT seg[%d-%d] "
                 "captured=0x%llx current=0x%llx — cuBLAS args are stale, "
                 "requesting pre-launch rebuild",
                 diagTag, seg.def.startSlot, seg.def.endSlot,
                 (long long)seg.exec.capturedSlotAddrHash,
                 (long long)currentSlotHash);
        return Status::MAYBE;
      }
      seg.exec.slotAddrStableCount++;
      slotAddressesVerified = true;
      DSP_DIAG(EXECUTE, "%s: slot addr hash stable seg[%d-%d] hash=0x%llx",
               diagTag, seg.def.startSlot, seg.def.endSlot,
               (long long)currentSlotHash);
    }
  }

  // Incoming boundary copies and immutable external inputs are also baked
  // into native graph nodes. Validate after migration, before any launch.
  // Match compositeReplay's managed-only steady-state verification: validate
  // every device-managed external (KV/state caches) on every step while skipping
  // hundreds of immutable weights except on every 64th execution.
  bool inputAddressesVerified = false;
  if (seg.exec.capturedInputAddrKey != 0) {
    const bool stableWindow =
        !argsRefreshedThisCall &&
        (seg.exec.addrKeyStableCount >= kMonolithicAddrStableSkipThreshold) &&
        ((seg.exec.executionCount % kMonolithicAddrRecheckInterval) != 0);
    const bool hasManagedExt = hasDeviceManagedExternalInputs(externalArrays, numExt);
    if (stableWindow && !hasManagedExt) {
      seg.exec.addrKeyStableCount++;
      inputAddressesVerified = true;
    } else {
      struct ScopedMonolithicManagedOnlyAddrKey {
        bool prev;
        explicit ScopedMonolithicManagedOnlyAddrKey(bool enable)
            : prev(tl_addrKeyVerifyManagedOnly) {
          tl_addrKeyVerifyManagedOnly = enable;
        }
        ~ScopedMonolithicManagedOnlyAddrKey() { tl_addrKeyVerifyManagedOnly = prev; }
      } managedOnlyGuard(stableWindow && hasManagedExt);
      if (computeSegmentInputAddrKey(seg, externalArrays, numExt) !=
          seg.exec.capturedInputAddrKey) {
        seg.exec.addrKeyStableCount = 0;
        return Status::MAYBE;
      }
      seg.exec.addrKeyStableCount++;
      inputAddressesVerified = true;
    }
  }

#if HAVE_TRITON
  // Run alias preflight AFTER address verification (matching compositeReplay)
  // so steady-state replays with unchanged addresses hit Triton's O(1)
  // aliasPreflightPassed_ generation cache instead of allocating per-slot vectors
  // and linearly scanning cache_ on every monolithic segment launch.
  if (tritonBackend != nullptr) {
    const bool addressesUnchanged =
        !argsRefreshedThisCall && inputAddressesVerified && slotAddressesVerified;
    auto aliasStatus = tritonBackend->preflightAliasBindings(
        seg, externalArrays, numExt, outputSlots_, totalOutputSlots_, addressesUnchanged);
    if (aliasStatus != Status::OK) return aliasStatus;
  }
#endif

  // ── Step 1.5: Live execution of value-shape create ops ──
  // When create ops (range, create, lin_space — CONSTANT_GENERATION +
  // VALUE_DEPENDENT_SHAPE) were excluded from the CUDA graph during native-only
  // capture (createOpsExcludedFromGraph=true), their output slots contain stable
  // device buffers that the graph reads.  But the VALUES must be updated each step
  // because their inputs change (position IDs, step count, sequence length).
  // Execute them live here — outside the CUDA graph — before launching the graph,
  // so the graph reads up-to-date values from the already-allocated slot buffers.
  if (seg.exec.createOpsExcludedFromGraph) {
    int liveCreateCount = 0;
    SyncOverride liveCreateSync(*this, "live_create_ops");
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      const uint64_t slotTraits = slots_[s].opTraits();
      if ((slotTraits & sd::ops::OP_TRAIT_CONSTANT_GENERATION) != 0 &&
          (slotTraits & sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) != 0) {
        auto liveStatus = executeSlot(s, externalArrays, numExt, stream);
        if (liveStatus != Status::OK) {
          DSP_DIAG(EXECUTE,
                   "%s: live create-op slot %d (%s) FAILED status=%s (%d)",
                   diagTag, s, slots_[s].ident.opName.c_str(),
                   dsp::dspStatusName(liveStatus), static_cast<int>(liveStatus));
          // This value feeds the captured graph. Launching after a failed update
          // would knowingly consume stale state, so fail before graph launch.
          return liveStatus;
        }
        liveCreateCount++;
      }
    }
    DSP_DIAG(EXECUTE, "%s: executed %d value-shape create ops live before graph launch seg[%d-%d]",
             diagTag, liveCreateCount, seg.def.startSlot, seg.def.endSlot);
  }

  // ── Step 1.6: Live execution of excluded view/identity slots ──────────────
  // View/identity slots skipped by native-only capture (see
  // slotHasOnlyTransparentAliasOutputs at the capture site) have their output
  // buffers READ by baked-in graph nodes but never WRITTEN by the graph. The
  // warmup allocator legitimately recycles those buffers across slots, so an
  // in-graph producer can rewrite the same device range on every replay. Re-
  // executing the view slot live here — before cudaGraphLaunch — refreshes its
  // output from its current input so downstream in-graph nodes read correct
  // data. Zero-copy views re-publish the alias; materializing views (reshape of
  // a non-contiguous permute) re-record their copy kernel on the replay stream.
  // Without this, replay returns capture-time/clobbered values deterministically
  // (tripleViewChain / static-KV divergence class).
  if (!seg.exec.excludedViewSlotIndices.empty()) {
    // Fast-path: a zero-copy view/identity slot with no dynamic ViewOffsetFn
    // whose output NDArray STILL points to its live input0's exact DataBuffer,
    // offset, dtype, length, and frozen cached shapeInfo needs no live
    // executeSlot() call (0 GPU kernels, 0 bytes copied — its alias metadata is
    // already live and verified). Materializing views (outDb != in0Db, e.g.
    // tripleViewChain reshape of non-contiguous permute), ViewOffsetFn slices,
    // value-dependent shapes, or changed buffers still execute live below.
    auto canSkipLiveExcludedViewSlot = [&](int s, int& outSiOut) -> bool {
      outSiOut = -1;
      if (planLifecycle_.isSlotBySlot()) return false;
      const NativeSlot& slot = slots_[s];
      const bool isZeroCopyViewOrIdentity =
          (slot.isViewCapableOp() && slot.slotPhase.isViewProducer) || slot.isIdentityOp();
      if (!isZeroCopyViewOrIdentity || slot.hasValueDependentShape()) return false;
      if (slot.wiring.numOutputs != 1 || slot.wiring.numInputs < 1 ||
          slot.wiring.outputSlotIndices == nullptr ||
          slot.wiring.inputSourceIndices == nullptr) {
        return false;
      }
      const auto* opDesc =
          (slot.ident.op != nullptr) ? slot.ident.op->getOpDescriptor() : nullptr;
      if (opDesc == nullptr || opDesc->getViewOffsetFn() != nullptr) return false;
      const int outSi = slot.wiring.outputSlotIndices[0];
      if (outSi < 0 || outSi >= totalOutputSlots_) return false;
      NDArray* outArr = outputSlots_[outSi];
      if (outArr == nullptr || outArr->isEmpty()) return false;
      NDArray* in0Arr = resolveViewInput(slot.wiring.inputSourceIndices[0], externalArrays, numExt);
      if (in0Arr == nullptr || in0Arr->isEmpty()) return false;
      DataBuffer* outDb = outArr->dataBuffer();
      if (outDb == nullptr || outDb != in0Arr->dataBuffer() ||
          !outDb->isValid() || outDb->isClosed()) {
        return false;
      }
      if (outArr->offset() != in0Arr->offset() ||
          outArr->dataType() != in0Arr->dataType() ||
          outArr->lengthOf() != in0Arr->lengthOf()) {
        return false;
      }
      if (!slot.shapeCacheValid() || slot.shapeCache.cachedOutputShapes.empty() ||
          slot.shapeCache.cachedOutputShapes[0] == nullptr ||
          outArr->shapeInfo() != slot.shapeCache.cachedOutputShapes[0]) {
        return false;
      }
      outSiOut = outSi;
      return true;
    };

    int liveViewCount = 0;
    int skippedViewCount = 0;
    const size_t totalExcluded = seg.exec.excludedViewSlotIndices.size();
    size_t firstLiveIdx = totalExcluded;
    for (size_t idx = 0; idx < totalExcluded; ++idx) {
      const int s = seg.exec.excludedViewSlotIndices[idx];
      if (s < seg.def.startSlot || s > seg.def.endSlot || s < 0 || s >= numSlots_) continue;
      int outSi = -1;
      if (canSkipLiveExcludedViewSlot(s, outSi)) {
        dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
        slots_[s].bumpGeneration();
        skippedViewCount++;
      } else {
        firstLiveIdx = idx;
        break;
      }
    }
    if (firstLiveIdx < totalExcluded) {
      SyncOverride liveViewSync(*this, "live_excluded_view_ops");
      ScopedDspGapStream liveViewGapGuard(
          stream != nullptr ? *static_cast<cudaStream_t*>(stream) : nullptr);
      for (size_t idx = firstLiveIdx; idx < totalExcluded; ++idx) {
        const int s = seg.exec.excludedViewSlotIndices[idx];
        if (s < seg.def.startSlot || s > seg.def.endSlot || s < 0 || s >= numSlots_) continue;
        int outSi = -1;
        if (idx > firstLiveIdx && canSkipLiveExcludedViewSlot(s, outSi)) {
          dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
          slots_[s].bumpGeneration();
          skippedViewCount++;
          continue;
        }
        auto liveStatus = executeSlot(s, externalArrays, numExt, stream);
        if (liveStatus != Status::OK) {
          DSP_DIAG(EXECUTE,
                   "%s: live excluded-view slot %d (%s) FAILED status=%s (%d)",
                   diagTag, s, slots_[s].ident.opName.c_str(),
                   dsp::dspStatusName(liveStatus), static_cast<int>(liveStatus));
          // This buffer feeds the captured graph. Launching after a failed refresh
          // would knowingly consume stale state, so fail before graph launch.
          return liveStatus;
        }
        liveViewCount++;
      }
    }
    DSP_DIAG(EXECUTE, "%s: excluded view/identity slots seg[%d-%d] live=%d skipped=%d total=%zu",
             diagTag, seg.def.startSlot, seg.def.endSlot, liveViewCount, skippedViewCount,
             totalExcluded);
  }

  // ── Step 2: Prezero segment outputs ──
  // Slots that accumulate (e.g. scatter-add, reduce) need their output buffers
  // zeroed before each replay to prevent stale value accumulation and FP drift.
  prezeroSegmentOutputs(seg, stream);

  // ── Step 3: cuBLAS workspace zero ──
  // Zero cuBLAS workspace before replay only when this segment actually executes
  // an external-workspace (cuBLAS/GEMM/conv) op; skipping non-cuBLAS monolithic
  // segments avoids redundant 32MB cudaMemsetAsync calls per tiny segment.
  bool segUsesExternalWorkspace = false;
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
    if (s >= 0 && s < numSlots_ && !slots_[s].frozenConstantSlot() &&
        slots_[s].hasOpTrait(sd::ops::OP_TRAIT_EXTERNAL_WORKSPACE)) {
      segUsesExternalWorkspace = true;
      break;
    }
  }
  if (segUsesExternalWorkspace && !cublasWorkspaces_.empty()) {
    int replayDevice = -1;
    if (cudaGetDevice(&replayDevice) != cudaSuccess)
      THROW_EXCEPTION("cuBLAS replay workspace device query failed");
    auto workspace = cublasWorkspaces_.find(replayDevice);
    if (workspace != cublasWorkspaces_.end() && workspace->second.first != nullptr &&
        workspace->second.second > 0) {
      auto error = cudaMemsetAsync(workspace->second.first, 0, workspace->second.second, cudaStr);
      if (error != cudaSuccess)
        THROW_EXCEPTION("cuBLAS replay workspace initialization failed");
    }
  }

  // ── Step 4: Replay ──
  DSP_DIAG(GRAPH_REPLAY,
           "%s: REPLAY seg[%d-%d] execCount=%d segExecCount=%d",
           diagTag, seg.def.startSlot, seg.def.endSlot,
           executeCount_, seg.exec.executionCount);

  seg.exec.handleTracker.record(ReplayHandleEvent::Kind::REPLAY,
                                seg.exec.executionCount, 0, 0, "monolithic");
  const bool replaySucceeded = seg.exec.replayHandle->replay(stream);
#if HAVE_TRITON
  if (tritonBackend != nullptr)
    tritonBackend->recordArgumentSubmission(seg, stream);
#endif
  if (!replaySucceeded) {
    seg.exec.handleTracker.record(ReplayHandleEvent::Kind::EXEC_ERROR,
                                  seg.exec.executionCount, 0, 0, "monolithic_replay_failed");
    DSP_DIAG(EXECUTE, "%s: monolithic replay FAILED seg[%d-%d]",
             diagTag, seg.def.startSlot, seg.def.endSlot);
    auto* replayErrorReference =
        LaunchContext::defaultContext()->errorReference();
    const char* replayDetail = replayErrorReference->errorMessage();
    if (replayDetail != nullptr && replayDetail[0] != '\0') {
      const std::string originatingReplayDetail(replayDetail);
      return cudaGraphFailure(
          "%s [monolithic CUDA graph replay seg[%d-%d] tag=%s]",
          originatingReplayDetail.c_str(), seg.def.startSlot,
          seg.def.endSlot, diagTag);
    }
    return cudaGraphFailure(
        "monolithic CUDA graph replay failed for seg[%d-%d] tag=%s without "
        "a replay-handle error detail",
        seg.def.startSlot, seg.def.endSlot, diagTag);
  }

  // ── Step 5: Counter increments ──
  seg.exec.lastReplayExecCount = executeCount_;
  totalGraphReplays_++;
  dspSegIncrementExecCount(seg, "monolithic-replay");

  DSP_DIAG(GRAPH_REPLAY,
           "%s: REPLAY_SUCCESS seg[%d-%d] execCount=%d segExecCount=%d totalReplays=%d",
           diagTag, seg.def.startSlot, seg.def.endSlot,
           executeCount_, seg.exec.executionCount, totalGraphReplays_);

  // ── Step 6: Post-replay fixup ──
  // Tick device actuality on all slot outputs + re-execute host-only ops.
  auto fixupStatus = postGraphReplayFixup(seg, externalArrays, numExt,
                                          stream, diagTag);
  if (fixupStatus != Status::OK) return fixupStatus;

  // CUDA can also capture native/supplied work. Only a handle recorded from
  // this segment's emitted artifact owns an emitted execution receipt.
  if (seg.emittedReplayArtifactOwner != nullptr &&
      seg.emittedReplayArtifactOwner == seg.resolvedGraphBackend) {
    recordBackendExecution(seg);
  }

  // ── Step 7: Optional replay verify ──
  if (Environment::getInstance().tritonVerifyKernels()) {
    emitReplayVerifyTls("before");
    performReplayVerify(seg, externalArrays, numExt, stream, diagTag);
    emitReplayVerifyTls("after");
  }

  return Status::OK;
}

// ═══════════════════════════════════════════════════════════════════════════
// Batched small same-device D2D staging copy kernel — coalesces multiple small
// placeholder D2D copies (e.g. input_ids, position_ids, attention_mask,
// cache_position) into a single kernel launch with by-value arguments (zero
// H2D pointer-table upload and 1 driver launch instead of N cudaMemcpyAsync).
// ═══════════════════════════════════════════════════════════════════════════
struct DspSmallD2dCopyBatch {
  static constexpr int kMaxCopies = 16;
  static constexpr size_t kMaxBytesPerCopy = 65536;
  void* dst[kMaxCopies];
  const void* src[kMaxCopies];
  size_t bytes[kMaxCopies];
  int extIdx[kMaxCopies];
  int count;
};

static SD_KERNEL void dspBatchSmallD2dCopyKernel(DspSmallD2dCopyBatch batch) {
  const int idx = blockIdx.x;
  if (idx >= batch.count) return;
  uint8_t* dst = static_cast<uint8_t*>(batch.dst[idx]);
  const uint8_t* src = static_cast<const uint8_t*>(batch.src[idx]);
  const size_t n = batch.bytes[idx];
  if (dst == src || n == 0) return;
  if (n >= 16u && (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u)) {
    const size_t n16 = n >> 4;
    uint4* dst16 = reinterpret_cast<uint4*>(dst);
    const uint4* src16 = reinterpret_cast<const uint4*>(src);
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
      dst16[i] = src16[i];
    }
    for (size_t i = (n16 << 4) + threadIdx.x; i < n; i += blockDim.x) {
      dst[i] = src[i];
    }
  } else if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 7u) == 0u) {
    const size_t n8 = n >> 3;
    uint64_t* dst8 = reinterpret_cast<uint64_t*>(dst);
    const uint64_t* src8 = reinterpret_cast<const uint64_t*>(src);
    for (size_t i = threadIdx.x; i < n8; i += blockDim.x) {
      dst8[i] = src8[i];
    }
    for (size_t i = (n8 << 3) + threadIdx.x; i < n; i += blockDim.x) {
      dst[i] = src[i];
    }
  } else {
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
      dst[i] = src[i];
    }
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// ensureAndSyncStagingBuffers — plan-owned stable device buffers for
// variable (placeholder) external inputs. Ensures specialBuffer() pointers
// in CUDA graph arg tables remain valid for the plan's lifetime regardless
// of how Java allocates its input arrays.
// ═══════════════════════════════════════════════════════════════════════════
extern uint64_t dspGetPlacementEpoch();
static std::atomic<uint64_t> g_managedExtAddrMapEpoch{1};
void dspBumpManagedExtAddrMapEpoch() {
  g_managedExtAddrMapEpoch.fetch_add(1, std::memory_order_relaxed);
}
static inline uint64_t dspManagedExtAddrMapEpoch() {
  return g_managedExtAddrMapEpoch.load(std::memory_order_relaxed);
}
extern thread_local bool tl_preReplayLcAlreadyOrdered;
extern thread_local cudaStream_t tl_preReplayOrderedLcStream;
extern thread_local cudaStream_t tl_preReplayOrderedDspStream;
extern thread_local bool tl_lastStagingIssuedDeviceWrites;

DspStagingSyncResult NativeDynamicShapePlan::ensureAndSyncStagingBuffers(
    NDArray** externalArrays, int numExt, void* stream) {
  const bool lcAlreadyOrderedHint = tl_preReplayLcAlreadyOrdered;
  const cudaStream_t alreadyOrderedLcStream = tl_preReplayOrderedLcStream;
  const cudaStream_t alreadyOrderedDspStream = tl_preReplayOrderedDspStream;
  const int hintedCurrentDevice = tl_preReplayCurrentDevice;
  tl_preReplayLcAlreadyOrdered = false;
  tl_preReplayOrderedLcStream = nullptr;
  tl_preReplayOrderedDspStream = nullptr;
  tl_preReplayCurrentDevice = -1;
  tl_lastStagingIssuedDeviceWrites = true;
  tl_lastStagingAllManagedVerifiedPlan = nullptr;
  tl_lastStagingAllManagedVerifiedExecCount = -1;
  if (planLifecycle_.isSlotBySlot() || externalInputIsVariable_.empty() || numExt <= 0) {
    tl_lastStagingIssuedDeviceWrites = false;
    return {externalArrays, DspStagingSyncStatus::NOT_REQUIRED, 0, false};
  }

  auto fail = [&](DspStagingSyncStatus status, cudaError_t error,
                  const char* stage) -> DspStagingSyncResult {
    stagingMaintainedThisExec_ = false;
    char detail[768];
    std::snprintf(detail, sizeof(detail),
                  "DSP staging failed: stage=%s status=%d cudaError=%d (%s)",
                  stage != nullptr ? stage : "unknown",
                  static_cast<int>(status), static_cast<int>(error),
                  cudaGetErrorString(error));
    auto* errorReference = LaunchContext::defaultContext()->errorReference();
    if (errorReference != nullptr) errorReference->setErrorMessage(detail);
    DSP_DIAG(EXECUTE,
             "STAGING_FAIL stage=%s status=%d cudaError=%d (%s) — graph execution must abort",
             stage, static_cast<int>(status), static_cast<int>(error),
             cudaGetErrorString(error));
    return {nullptr, status, static_cast<int>(error), false};
  };

  auto failTransfer = [&](DspStagingSyncStatus status, cudaError_t error,
                          const char* stage, int extIdx, const void* src,
                          const void* dst, size_t bytes, int sourceDevice,
                          int targetDevice) -> DspStagingSyncResult {
    char detail[512];
    const char* name = extIdx >= 0 &&
                               extIdx < static_cast<int>(externalInputNames_.size())
                           ? externalInputNames_[extIdx].c_str()
                           : "?";
    std::snprintf(detail, sizeof(detail),
                  "%s ext=%d name='%s' src=%p dst=%p bytes=%zu srcDevice=%d targetDevice=%d",
                  stage, extIdx, name, src, dst, bytes, sourceDevice, targetDevice);
    return fail(status, error, detail);
  };

  if (externalArrays == nullptr || stream == nullptr) {
    return fail(DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                cudaErrorInvalidValue, "invalid_input_or_stream");
  }

  static const char* const injectedFault = std::getenv("ND4J_DSP_STAGING_FAULT");
  auto faultRequested = [&](const char* name) {
    return injectedFault != nullptr && std::strcmp(injectedFault, name) == 0;
  };

  // One-time activation of fingerprint ring (checks env BUF_FP_RING=1)
  maybeInitFingerprintRing();

  cudaStream_t cudaStr = (stream != nullptr)
      ? *static_cast<cudaStream_t*>(stream) : nullptr;

  // Whether an earlier staging pass of THIS execute() already made the staging
  // replicas current. A caller downstream of that pass (composite capture) holds
  // the staged table itself, so its "external" for an input can be this device's
  // staging replica; see isOwnStagingReplica below.
  const bool stagedThisExecOnEntry = stagingMaintainedThisExec_;

  // Staging content is not current until every allocation, transfer, and
  // ordering operation below has succeeded.  In particular, callers must not
  // fall back to raw external arrays after a partial staging failure.
  stagingMaintainedThisExec_ = false;

  // Staging storage is owned per CUDA device. A single NDArray cannot safely
  // serve graph islands captured on different GPUs: its specialBuffer() may
  // lazily rebind when the active device changes, invalidating a captured
  // pointer. Keep the device-0 raw array for compatibility and use vectors for
  // secondary devices; activeStagingBuffers_ is the only array consumed below.
  int currentDevice = 0;
  if (faultRequested("cuda_get_device")) {
    return fail(DspStagingSyncStatus::DEVICE_SELECTION_FAILED,
                cudaErrorUnknown, "cuda_get_device_injected");
  }
  if (hintedCurrentDevice >= 0) {
    currentDevice = hintedCurrentDevice;
  } else {
    auto deviceStatus = cudaGetDevice(&currentDevice);
    if (deviceStatus != cudaSuccess) {
      DSP_DIAG(MEMORY, "STAGING_DEVICE: cudaGetDevice failed: %s",
               cudaGetErrorString(deviceStatus));
      return fail(DspStagingSyncStatus::DEVICE_SELECTION_FAILED,
                  deviceStatus, "cuda_get_device");
    }
  }

  // ── LC→DSP ordering barrier ─────────────────────────────────────────────
  // Step 2 of performPreReplaySync H2Ds fresh external values via
  // prepareSpecialUse on the LC stream; the D2D copies below READ those same
  // device buffers on the DSP stream (cudaStr). Without an event between the
  // two streams the D2D can execute before the H2D lands and stage the
  // PREVIOUS exec's values — a load-dependent value drift (bgeEncoder/PTX_JIT
  // close-between diverged only past ~70 accumulated params; VERIFY's
  // post-segment syncs masked it). Record on LC, wait on DSP. Skipped during
  // capture: waiting on an outside-capture event on a capturing stream is a
  // capture violation, and pre-capture staging is ordered by the capture
  // machinery itself.
  cudaStream_t orderedLcStreamForWaiter = nullptr;
  bool waiterStreamNotCapturing = false;
  {
    cudaStream_t captureProbe = cudaStr;
    auto* lcStreamPtr2 = LaunchContext::defaultContext()->getCudaStream();
    cudaStream_t lcStream2 = (lcStreamPtr2 != nullptr) ? *lcStreamPtr2 : nullptr;
    const bool skipRedundantLcOrder =
        lcAlreadyOrderedHint && lcStream2 == alreadyOrderedLcStream && cudaStr == alreadyOrderedDspStream;
    const bool isCapturing = (cudaStr != nullptr) && DebugHelper::streamIsBeingCaptured(&captureProbe);
    waiterStreamNotCapturing = (cudaStr != nullptr) && !isCapturing;
    {
      if (tl_dspVerifiedNonCapturingScopeActive) {
        tl_dspVerifiedNonCapturingStream = waiterStreamNotCapturing ? cudaStr : nullptr;
      }
    }
    if (skipRedundantLcOrder || (lcStream2 != nullptr && lcStream2 == cudaStr)) {
      orderedLcStreamForWaiter = lcStream2;
    } else if (lcStream2 != nullptr && lcStream2 != cudaStr && !isCapturing) {
      // An event belongs to the device current at its creation and cannot be
      // recorded on another device's stream; one thread stages for every GPU
      // its plans' segments are bound to.
      if (currentDevice < 0 || currentDevice >= kMaxSegmentDevices) {
        return fail(DspStagingSyncStatus::DEVICE_SELECTION_FAILED,
                    cudaErrorInvalidDevice, "cross_stream_event_device");
      }
      static thread_local cudaEvent_t tlStagingOrderEvts[kMaxSegmentDevices] = {};
      cudaEvent_t& tlStagingOrderEvt = tlStagingOrderEvts[currentDevice];
      if (tlStagingOrderEvt == nullptr) {
        if (faultRequested("cross_stream")) {
          return fail(DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                      cudaErrorUnknown, "cross_stream_injected");
        }
        cudaError_t createErr = cudaEventCreateWithFlags(&tlStagingOrderEvt,
                                                         cudaEventDisableTiming);
        if (createErr != cudaSuccess) {
          return fail(DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                      createErr, "cross_stream_event_create");
        }
      }
      if (tlStagingOrderEvt != nullptr) {
        if (faultRequested("cross_stream")) {
          return fail(DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                      cudaErrorUnknown, "cross_stream_injected");
        }
        cudaError_t recordErr = cudaEventRecord(tlStagingOrderEvt, lcStream2);
        if (recordErr != cudaSuccess) {
          return fail(DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                      recordErr, "cross_stream_event_record");
        }
        cudaError_t waitErr = cudaStreamWaitEvent(cudaStr, tlStagingOrderEvt, 0);
        if (waitErr != cudaSuccess) {
          return fail(DspStagingSyncStatus::SYNCHRONIZATION_FAILED,
                      waitErr, "cross_stream_event_wait");
        }
        orderedLcStreamForWaiter = lcStream2;
        DSP_DIAG(EXECUTE,
                 "STAGING_D2D: LC->DSP order event (lc=%p dsp=%p) — H2D of fresh "
                 "externals ordered before staging D2D",
                 (void*)lcStream2, (void*)cudaStr);
      }
    }
  }
  struct ScopedDspWaiterHints {
    cudaStream_t prevStream;
    int prevDevice;
    cudaStream_t prevLc;
    bool prevLegacy;
    ScopedDspWaiterHints(bool enable, cudaStream_t stream, int dev, cudaStream_t orderedLc)
        : prevStream(::sd::tl_dspWaiterStream),
          prevDevice(::sd::tl_dspWaiterDevice),
          prevLc(::sd::tl_dspWaiterPreOrderedLcStream),
          prevLegacy(::sd::tl_dspWaiterLegacyOrdered) {
      if (enable) {
        ::sd::tl_dspWaiterStream = stream;
        ::sd::tl_dspWaiterDevice = dev;
        ::sd::tl_dspWaiterPreOrderedLcStream = orderedLc;
        // A blocking stream (created without cudaStreamNonBlocking) is implicitly
        // ordered after CUDA legacy stream 0 on every operation; avoid issuing a
        // redundant cudaStreamLegacy event fence in DataBuffer::orderStreamAfterUses.
        ::sd::tl_dspWaiterLegacyOrdered = dspIsBlockingCudaStream(stream);
      }
    }
    ~ScopedDspWaiterHints() {
      ::sd::tl_dspWaiterStream = prevStream;
      ::sd::tl_dspWaiterDevice = prevDevice;
      ::sd::tl_dspWaiterPreOrderedLcStream = prevLc;
      ::sd::tl_dspWaiterLegacyOrdered = prevLegacy;
    }
  } dspWaiterHintsGuard(waiterStreamNotCapturing, cudaStr, currentDevice, orderedLcStreamForWaiter);

  if (activeStagingDevice_ != -1 && activeStagingDevice_ != currentDevice) {
    // Address checks are per-device; comparing a dev0 capture against a dev1
    // capture is a false positive even when both buffers are stable.
    prevStagingAddresses_.clear();
  }
  activeStagingDevice_ = currentDevice;
  // Replayed writes still held only by a captured copy are published before
  // this pass: its REBOUND refresh reads the live buffer and would otherwise
  // overwrite the captured copy with stale bytes. Ordered on GPU (write event
  // waited by cudaStr), no host wait.
  {
    const std::string writebackError = flushDirtyReboundWritebacks(-1, cudaStr);
    if (!writebackError.empty()) {
      DSP_DIAG(MEMORY, "STAGING_REBOUND: pending write-back failed before staging: %s",
               writebackError.c_str());
      return fail(DspStagingSyncStatus::TRANSFER_FAILED, cudaErrorUnknown,
                  "rebound_pending_writeback");
    }
  }
  // A new staging pass for this device starts a new set of drifted in-place
  // externals; entries for other devices stay until their replays flush them.
  // When performPreReplaySync is re-entered within the SAME execution with
  // already-staged replicas (isOwnStagingReplica), keep their staging-copy
  // writebacks intact because the caller's live array is stored in entry.ext
  // and the loop below skips re-queueing own staging replicas.
  auto existingStagingFor = [&](int extIdx) -> NDArray* {
    if (extIdx < 0 || extIdx >= numExt) return nullptr;
    if (currentDevice == 0) {
      return placeholderStagingBuffers_ != nullptr ? placeholderStagingBuffers_[extIdx] : nullptr;
    }
    auto it = deviceStagingBuffers_.find(currentDevice);
    if (it == deviceStagingBuffers_.end() || extIdx >= static_cast<int>(it->second.size())) return nullptr;
    return it->second[extIdx];
  };
  if (!pendingReboundWritebacks_.empty()) {
    pendingReboundWritebacks_.erase(
        std::remove_if(pendingReboundWritebacks_.begin(), pendingReboundWritebacks_.end(),
                       [&](const PendingReboundWriteback& entry) {
                         if (entry.device != currentDevice) return false;
                         if (stagedThisExecOnEntry && entry.isStagingCopy && entry.extIdx >= 0 && entry.extIdx < numExt) {
                           NDArray* existingStaging = existingStagingFor(entry.extIdx);
                           NDArray* incoming = externalArrays[entry.extIdx];
                           if (existingStaging != nullptr && incoming != nullptr &&
                               existingStaging->dataBuffer() != nullptr &&
                               existingStaging->dataBuffer() == incoming->dataBuffer()) {
                             return false;
                           }
                         }
                         return true;
                       }),
        pendingReboundWritebacks_.end());
  }

  // The external table belongs to the whole plan, not this device. Preparing
  // or staging an unrelated input can migrate a primary-only weight merely
  // by asking for specialBuffer(). Include shared inputs on each consumer
  // device; unassigned slots conservatively remain eligible on every device.
  // Cache per (plan, slots_, numSlots_, numExt, currentDevice, placementEpoch)
  // so steady-state replays do not scan 1,500+ slots on every step.
  struct CachedRequiredOnDevice {
    const NativeDynamicShapePlan* plan = nullptr;
    const NativeSlot* slotsPtr = nullptr;
    int numSlots = 0;
    int numExt = 0;
    int device = -1;
    uint64_t placementEpoch = 0;
    std::vector<uint8_t> required;
  };
  static thread_local std::vector<CachedRequiredOnDevice> tl_requiredOnDeviceCache;
  const uint64_t placementEpoch = dspGetPlacementEpoch();
  const std::vector<uint8_t>* requiredOnDevicePtr = nullptr;
  for (const auto& entry : tl_requiredOnDeviceCache) {
    if (entry.plan == this && entry.slotsPtr == slots_ && entry.numSlots == numSlots_ &&
        entry.numExt == numExt && entry.device == currentDevice &&
        entry.placementEpoch == placementEpoch) {
      requiredOnDevicePtr = &entry.required;
      break;
    }
  }
  if (requiredOnDevicePtr == nullptr) {
    CachedRequiredOnDevice entry;
    entry.plan = this;
    entry.slotsPtr = slots_;
    entry.numSlots = numSlots_;
    entry.numExt = numExt;
    entry.device = currentDevice;
    entry.placementEpoch = placementEpoch;
    entry.required.assign(static_cast<size_t>(numExt), 0);
    for (int s = 0; s < numSlots_; ++s) {
      if (slots_[s].targetDeviceId >= 0 && slots_[s].targetDeviceId != currentDevice) continue;
      const auto& wiring = slots_[s].wiring;
      for (int j = 0; j < wiring.numInputs; ++j) {
        const int source = wiring.inputSourceIndices[j];
        if (source < 0) {
          const int external = -(source + 1);
          if (external >= 0 && external < numExt) entry.required[static_cast<size_t>(external)] = 1;
        }
      }
    }
    if (tl_requiredOnDeviceCache.size() >= 512) tl_requiredOnDeviceCache.clear();
    tl_requiredOnDeviceCache.push_back(std::move(entry));
    requiredOnDevicePtr = &tl_requiredOnDeviceCache.back().required;
  }
  const std::vector<uint8_t>& requiredOnDevice = *requiredOnDevicePtr;

  if (faultRequested("allocation")) {
    return fail(DspStagingSyncStatus::ALLOCATION_FAILED,
                cudaErrorMemoryAllocation, "allocation_injected");
  }
  try {
    if (currentDevice == 0) {
      if (placeholderStagingBuffers_ == nullptr) {
        placeholderStagingBuffers_ = new NDArray*[numExt]();  // zero-initialized
      }
      activeStagingBuffers_ = placeholderStagingBuffers_;
    } else {
      auto& perDevice = deviceStagingBuffers_[currentDevice];
      if (perDevice.size() != static_cast<size_t>(numExt)) {
        perDevice.resize(static_cast<size_t>(numExt), nullptr);
      }
      activeStagingBuffers_ = perDevice.data();
    }
    if (effectiveExternals_ == nullptr) {
      effectiveExternals_ = new NDArray*[numExt]();
    }
  } catch (const std::bad_alloc&) {
    safeSetErrorContext(1, "CUDA input staging: failed to allocate staging array tables");
    return fail(DspStagingSyncStatus::ALLOCATION_FAILED,
                cudaErrorMemoryAllocation, "staging_array_allocation");
  }

  auto isPlanManagedDeviceBuffer = [&](int extIdx, NDArray* ext) -> bool {
    return isDeviceManagedExternalInput(extIdx, ext);
  };

  // Writable state homed on another device is consumed through the
  // segment-bound replica (platformMigrateSegmentInputs); its cleanup
  // write-back is the device write that publishes the caller's new bytes.
  // Ticking the caller here would record a write that has not happened yet
  // and force the replica to be re-copied on every call even though neither
  // side changed. Same predicate as the identity check's replica early-out.
  auto servedByStateReplica = [&](int extIdx, NDArray* ext) -> bool {
    return isExternalInputVariable(extIdx) && !isExternalInputPlaceholder(extIdx) &&
           ext->dataBuffer() != nullptr && ext->dataBuffer()->deviceId() != currentDevice;
  };
  // Whether a slot that executes on THIS device writes the external in place.
  // A device whose slots only read it must not mark the caller written: its
  // writer runs elsewhere and publishes there (directly, or through the
  // replica write-back). The writer's device is the one its segment was
  // actually bound to at launch (slotLaunchDevice), never the planned
  // assignment. A writer that has not launched under its current assignment
  // has no known device yet and is conservatively treated as local (a tick
  // of a buffer homed here never loses a write).
  // The writer set is derived from wiring alone (OpDescriptor::mayWriteInput at seal), so it
  // names every input an op MAY write. Whether this call writes the external is the op's own
  // input-write contract evaluated on this call's arrays (dsp::forEachOpWrittenInput: rank and
  // presence guards, e.g. dot_product_attention_v2 writes caches 5/6 only when both have rank >= 2
  // and cache_position 7 is non-empty). A slot that publishes no write for the external this call
  // must not make the caller's device copy authoritative: a rank-0 sentinel or a plain attention
  // bias wired at those ordinals stays host-actual.
  auto writerWritesExternalThisCall = [&](int writer, int extIdx, NDArray* ext) -> bool {
    bool writes = false;
    dsp::forEachOpWrittenInput(slots_[writer], externalArrays, numExt, outputSlots_, totalOutputSlots_,
        [&](int, int source, NDArray* array) {
          if ((source < 0 && -(source + 1) == extIdx) ||
              (array != nullptr && array->dataBuffer() != nullptr &&
               array->dataBuffer() == ext->dataBuffer())) {
            writes = true;
          }
        });
    return writes;
  };
  auto writtenInPlaceOnThisDevice = [&](int extIdx, NDArray* ext) -> bool {
    if (extIdx < 0 || extIdx >= static_cast<int>(externalInPlaceWriterSlots_.size())) return false;
    for (int writer : externalInPlaceWriterSlots_[extIdx]) {
      if (writer < 0 || writer >= numSlots_) continue;
      if (!writerWritesExternalThisCall(writer, extIdx, ext)) continue;
      const int launchedDevice = slotLaunchDevice(writer);
#ifndef NDEBUG
      const int plannedDevice = slots_[writer].targetDeviceId;
      if (launchedDevice >= 0 && plannedDevice >= 0 && launchedDevice != plannedDevice) {
        const std::string message = "staging tick: writer slot " + std::to_string(writer) + " of ext[" +
                               std::to_string(extIdx) + "] executed on device " +
                               std::to_string(launchedDevice) + " but is assigned to device " +
                               std::to_string(plannedDevice);
        THROW_EXCEPTION(message.c_str());
      }
#endif
      if (launchedDevice < 0 || launchedDevice == currentDevice) return true;
    }
    return false;
  };
  auto publishesInPlaceWrites = [&](int extIdx, NDArray* ext) -> bool {
    return isExternalInputWrittenInPlace(extIdx) && ext->dataBuffer() != nullptr &&
           !ext->dataBuffer()->isClosed() && writtenInPlaceOnThisDevice(extIdx, ext) &&
           !servedByStateReplica(extIdx, ext);
  };

  // Captured arguments use this exact view of a complete storage replica.
  // A different descriptor/capacity is a different staging contract, not a
  // license to overrun the captured allocation or reinterpret packed bytes.
  auto stagingStorageMatches = [](NDArray* staging, NDArray* ext) {
    return staging != nullptr && ext != nullptr && staging->dataBuffer() != nullptr &&
        ext->dataBuffer() != nullptr && staging->dataBuffer()->isValid() && ext->dataBuffer()->isValid() &&
        staging->dataBuffer()->getLenInBytes() == ext->dataBuffer()->getLenInBytes() &&
        staging->dataType() == ext->dataType() && staging->offset() == ext->offset() &&
        staging->ordering() == ext->ordering() &&
        shape::shapeEquals(staging->shapeInfo(), ext->shapeInfo()) &&
        shape::strideEquals(staging->shapeInfo(), ext->shapeInfo());
  };

  // A variable placeholder can carry the same logical array over different
  // backing storage on successive calls: a row view of a larger parent, then a
  // dense dup of it, or a view whose offset advances. The replica keeps the
  // storage contract it was first staged with, because its addresses and
  // descriptor are what compiled and captured arguments bind. A source with a
  // different storage contract is staged by its LOGICAL elements into that
  // same replica (restageExternalLogically, shared with Vulkan). That is exact
  // for every LOGICAL reader, which addresses the replica through the replica's
  // own unchanged offset and strides; a raw-byte reader fails closed.
  // Stages `ext` into `staging` by logical elements on cudaStr (no host wait).
  // Returns nullptr on success, else the fail-closed reason.
  auto restageLogicalElements = [&](int extIdx, NDArray* staging, NDArray* ext) -> const char* {
    ScopedDspGapStream gapToCudaStr(cudaStr);
    return restageExternalLogically(extIdx, staging, ext, currentDevice);
  };

  // Ops that read an input value on the host (shape/control ops, lin_space's
  // start/stop, random ranges, ...) execute between captured device segments
  // during composite replay, so the replica must be coherent in BOTH memory
  // spaces. The staging D2D below refreshes special(), but
  // DataBuffer::syncToPrimary skips D2H while DSP replay is active; without
  // this host copy such an op keeps reading an earlier call's value even
  // though downstream device kernels see fresh data.
  //
  // Copy only when the external host value is authoritative. readPrimary()
  // records that the copied host value is current without invalidating the
  // equally-current special buffer populated by the D2D copy. Independent of
  // dtype, size and layout: the replica is the source's whole storage with its
  // offset and strides (stagingStorageMatches), so the full storage copy below
  // is exact for dense, offset and strided views alike.
  auto refreshHostVisibleControl = [&](NDArray* staging, NDArray* ext) {
    if (staging == nullptr || ext == nullptr || ext->isEmpty()) return;
    const auto dataType = ext->dataType();

    auto* srcData = ext->dataBuffer();
    auto* dstData = staging->dataBuffer();
    if (srcData == nullptr || dstData == nullptr || !srcData->isPrimaryActual()) {
      return;
    }

    void* srcPrimary = srcData->primary();
    if (srcPrimary == nullptr) return;
    dstData->allocatePrimary();
    void* dstPrimary = dstData->primary();
    if (dstPrimary == nullptr) return;

    // Staging retains the original descriptor and offset. Its host mirror must
    // therefore retain the backing storage too, including holes before/inside a view.
    const size_t bytes = static_cast<size_t>(srcData->getLenInBytes());
    std::memcpy(dstPrimary, srcPrimary, bytes);
    dstData->readPrimary();
    DSP_DIAG(STREAM_SYNC,
             "STAGING_CONTROL_HOST[%lld]: refreshed %zu host bytes dtype=%d",
             (long long)ext->lengthOf(), bytes, static_cast<int>(dataType));
  };

  // An input that IS this device's staging replica is its own staged copy: there
  // is no source to copy from. Re-staging it would copy the replica onto itself
  // and then writeSpecial() it, which marks its host mirror stale while nothing
  // can refresh it (refreshHostVisibleControl reads the now-stale source). Host
  // readers of that replica then saw a different value representation than the
  // pass that staged it: the create-value key hashed the values at lookup but
  // only the address at capture, so every composite capture was invalidated on
  // its first replay. The replica is current only if an earlier pass of this
  // execute() staged it; otherwise it holds a previous execution's bytes and
  // the caller has lost the real source, so staging must fail closed.
  int alreadyStagedCount = 0;
  auto isOwnStagingReplica = [](NDArray* staging, NDArray* ext) -> bool {
    return staging != nullptr && ext == staging;
  };

  // ── Stream-ordered staging copy of external backing storage ────────────
  // Copies `bytes` of `source` (resident at `src` on sourceDevice) into `dst`
  // on cudaStr (currentDevice): same-device/host copy, peer copy, or the bounded
  // pinned relay with event hand-offs - never a host wait on the replay path.
  // RAW: cudaStr first waits for the source's last recorded write. WAR: a
  // source on another device re-records its write event behind the copy, so
  // its next writer or free orders after the transfer that reads it (the
  // relay used to guarantee this with two host syncs per chunk).
  auto orderedStagingCopy = [&](NDArray* source, void* dst, const void* src, int sourceDevice,
                                size_t bytes) -> cudaError_t {
    DataBuffer* sourceBuffer = source != nullptr ? source->dataBuffer() : nullptr;
    try {
      if (sourceBuffer != nullptr) sourceBuffer->waitForSpecialWriteEvent(cudaStr);
    } catch (const std::exception&) {
      const cudaError_t waitErr = cudaGetLastError();
      return waitErr != cudaSuccess ? waitErr : cudaErrorUnknown;
    }
    cudaError_t copyErr = dspOrderedCrossDeviceCopy(dst, currentDevice, cudaStr, src, sourceDevice,
                                                    nullptr, bytes);
    if (copyErr != cudaSuccess || sourceDevice == currentDevice || sourceBuffer == nullptr ||
        DebugHelper::streamIsBeingCaptured(&cudaStr))
      return copyErr;
    try {
      DspStreamGuard sourceRetire(nullptr);
      sourceBuffer->recordSpecialWriteEvent(cudaStr);
    } catch (const std::exception&) {
      const cudaError_t recordErr = cudaGetLastError();
      return recordErr != cudaSuccess ? recordErr : cudaErrorUnknown;
    }
    return cudaSuccess;
  };

  // ── Captured-address refresh for a drifted device-managed external ──────
  // The captured CUDA graph reads the address baked at capture time (bakedAddr,
  // pool-pinned since seal). The live allocation moved. Refresh the captured
  // bytes from the live buffer so the next replay reads current data:
  // destination is a NON-OWNING wrapper carrying ext's descriptor over the
  // captured base allocation (specialBuffer() == bakedAddr); source is the live
  // ext itself.
  //   contiguous ext  → raw async byte copy (view start is packed; same proof
  //     the ordinary staging fast copy uses);
  //   strided-view ext → stride-aware assign routed onto cudaStr (a raw linear
  //     copy cannot express stride gaps — the same rule the ordinary staging
  //     D2D enforces).
  // Mirrors the cross-device guard and the bounded pinned-host fallback used by
  // the ordinary staging copies. The wrapper temporaries own nothing.
  // ok=false on failure; the returned result carries the precise staging error
  // (callers propagate it directly to abort the execution).
  auto refreshCapturedManagedAddress = [&](int i, NDArray* ext, void* bakedAddr,
                                           bool& ok) -> DspStagingSyncResult {
    ok = false;
    NDArray* bakedTarget = nullptr;
    DataBuffer* bakedTargetDb = nullptr;
    const bool contiguous = shape::strideDescendingCAscendingF(ext->shapeInfo());
    // Non-owning wrapper: DataBuffer holds raw pointers (nothing freed) and the
    // NDArray carries ext's exact descriptor and offset. bakedAddr is the
    // captured view start (residentDeviceAddress adds the view offset), so the
    // wrapper's device base sits ext->offset() elements before it, and its host
    // base is ext's own allocation base: the wrapper's view start is the
    // captured address itself, and the constructor's span check bounds every
    // element the strides reach against a buffer as long as ext's.
    void* bakedTargetBase = static_cast<void*>(static_cast<int8_t*>(bakedAddr) -
                                               ext->offset() * ext->sizeOfT());
    bakedTargetDb = new DataBuffer(ext->dataBuffer()->primary(), bakedTargetBase,
                                   ext->dataBuffer()->getLenInBytes(),
                                   ext->dataType(),
                                   /*isOwnerPrimary=*/false, /*isOwnerSpecial=*/false);
    try {
      bakedTarget = new NDArray(bakedTargetDb, ext->shapeInfo(), LaunchContext::defaultContext(),
                                ext->offset());
    } catch (...) {
      delete bakedTarget;
      delete bakedTargetDb;
      throw;
    }

    void* bakedDst = bakedTarget->specialBuffer();
    // Resident allocation, wherever it lives: the transfer below handles a
    // source on another device, and specialBuffer() would relocate caller state.
    void* refreshSrc = residentDeviceAddress(ext);
    const size_t refreshBytes = static_cast<size_t>(ext->lengthOf()) * ext->sizeOfT();

    if (bakedDst == nullptr || refreshSrc == nullptr || refreshBytes == 0) {
      delete bakedTarget;
      delete bakedTargetDb;
      return failTransfer(DspStagingSyncStatus::TRANSFER_FAILED,
                          cudaErrorInvalidDevicePointer, "rebound_null_buffer",
                          i, refreshSrc, bakedDst, refreshBytes, -1, currentDevice);
    }

    if (contiguous) {
      cudaPointerAttributes rebindAttrs;
      auto rebindAttrErr = cudaPointerGetAttributes(&rebindAttrs, refreshSrc);
      if (rebindAttrErr != cudaSuccess) DebugHelper::clearExpectedCudaError(rebindAttrErr, "STAGING_REBOUND: cudaPointerGetAttributes failed");
      int rebindSourceDevice = (rebindAttrErr == cudaSuccess &&
                                rebindAttrs.type == cudaMemoryTypeDevice)
          ? rebindAttrs.device : currentDevice;
      // Stream-ordered on cudaStr: same-device / host copy, peer copy, or the
      // bounded pinned relay with event hand-offs (no host wait).
      cudaError_t rebindErr =
          orderedStagingCopy(ext, bakedDst, refreshSrc, rebindSourceDevice, refreshBytes);
      if (rebindErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(rebindErr, "STAGING_REBOUND: orderedStagingCopy failed");
        DSP_DIAG(MULTI_DEVICE,
                 "STAGING_REBOUND[%d]: transfer failed source=%d target=%d "
                 "bytes=%zu err=%s",
                 i, rebindSourceDevice, currentDevice, refreshBytes,
                 cudaGetErrorString(rebindErr));
        delete bakedTarget;
        delete bakedTargetDb;
        return failTransfer(DspStagingSyncStatus::TRANSFER_FAILED, rebindErr,
                            "rebound_transfer", i, refreshSrc, bakedDst,
                            refreshBytes, rebindSourceDevice, currentDevice);
      }
    } else {
      ScopedDspGapStream reboundGap(cudaStr);
      // No specific checked call precedes this; establish a clean baseline so
      // the assignErr check right below reflects only this assign().
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
          "STAGING_REBOUND: pending CUDA error before assign");
      bakedTarget->assign(ext);
      cudaError_t assignErr = cudaGetLastError();
      if (assignErr != cudaSuccess) {
        delete bakedTarget;
        delete bakedTargetDb;
        return failTransfer(DspStagingSyncStatus::TRANSFER_FAILED, assignErr,
                            "rebound_assign", i, refreshSrc, bakedDst,
                            refreshBytes, -1, currentDevice);
      }
    }

    delete bakedTarget;
    delete bakedTargetDb;
    noteReboundCopy(refreshBytes);
    ok = true;
    return {effectiveExternals_, DspStagingSyncStatus::SUCCESS, 0, true};
  };

  // A drifted external the graph writes in place: replay writes the captured
  // copy at bakedAddr, so queue a stream-ordered write-back into the live
  // buffer (flushReboundWritebacks, after the replay is enqueued). Read-only
  // inputs (no in-place-writer op per OpDescriptor metadata) need nothing.
  auto queueReboundWriteback = [&](int i, NDArray* ext, void* bakedAddr, bool isStagingCopy = false) {
    if (!isExternalInputWrittenInPlace(i) || ext == nullptr || bakedAddr == nullptr) return;
    for (auto& entry : pendingReboundWritebacks_) {
      if (entry.extIdx == i && entry.device == currentDevice) {
        entry.ext = ext;
        entry.bakedAddr = bakedAddr;
        entry.isStagingCopy = isStagingCopy;
        return;
      }
    }
    PendingReboundWriteback entry;
    entry.extIdx = i;
    entry.ext = ext;
    entry.bakedAddr = bakedAddr;
    entry.device = currentDevice;
    entry.isStagingCopy = isStagingCopy;
    pendingReboundWritebacks_.push_back(entry);
  };
  auto queueStagingInPlaceWriteback = [&](int i, NDArray* ext, NDArray* staging) {
    if (!publishesInPlaceWrites(i, ext) || staging == nullptr) return;
    void* stagingAddr = residentDeviceAddress(staging);
    if (stagingAddr != nullptr) queueReboundWriteback(i, ext, stagingAddr, /*isStagingCopy=*/true);
  };

  // A baked baseline describes a LIVE capture on this device. Capture
  // invalidation (protected rebind, shape change, capture retry) destroys the
  // graphs but leaves the per-device baseline, so the next pass reads the live
  // buffer as drifted and refreshes a captured address no graph reads any more
  // - one full copy of the external per call for as long as the segment stays
  // uncaptured. Drop such a baseline; the next capture bakes the live address
  // afresh. A segment still sealed or holding any graph handle on this device
  // counts as baking it (conservative). This pass already published and
  // cleared this device's pending write-backs, so none refers to the baseline.
  auto hasLiveCaptureReadingExt = [&](int extIdx) -> bool {
    auto handleHasCapturedGraph = [](const std::unique_ptr<GraphReplayHandle>& h) -> bool {
      if (h == nullptr) return false;
      const ReplayState st = h->getState();
      return st == ReplayState::CAPTURED || st == ReplayState::READY;
    };
    for (const auto& seg : segments_) {
      // A freshly constructed replayHandle created before capture to hold the
      // capture workspace has state EMPTY (no graph recorded yet) — only a
      // CAPTURED/READY handle or a SEALED segment actually holds a live graph
      // that already baked input addresses.
      bool holdsCapture =
          handleHasCapturedGraph(seg.exec.replayHandle) || seg.exec.segPhase.isSealed();
      for (const auto& h : seg.exec.compositeReplaySchedule.mergedReplayHandles) {
        if (holdsCapture) break;
        holdsCapture = handleHasCapturedGraph(h);
      }
      for (const auto& h : seg.exec.compositeReplaySchedule.compositeReplayHandles) {
        if (holdsCapture) break;
        holdsCapture = handleHasCapturedGraph(h);
      }
      if (!holdsCapture) continue;
      const int start = seg.def.startSlot;
      if (start < 0 || start >= numSlots_) continue;
      int segDevice = slotLaunchDevice(start);
      if (segDevice < 0) segDevice = slots_[start].targetDeviceId;
      if (segDevice >= 0 && segDevice != currentDevice) continue;
      for (int s = start; s <= seg.def.endSlot && s < numSlots_; s++) {
        const SlotWiring& w = slots_[s].wiring;
        if (w.inputSourceIndices == nullptr) continue;
        for (int j = 0; j < w.numInputs; j++) {
          if (w.inputSourceIndices[j] == -(extIdx + 1)) return true;
        }
      }
    }
    return false;
  };
  auto pruneUncapturedManagedBaseline = [&](int extIdx) -> bool {
    if (hasLiveCaptureReadingExt(extIdx)) return false;
    auto deviceBaked = managedExtBakedAddrs_.find(currentDevice);
    if (deviceBaked == managedExtBakedAddrs_.end()) return false;
    auto baked = deviceBaked->second.find(extIdx);
    if (baked == deviceBaked->second.end()) return false;
    DSP_DIAG(MEMORY,
             "MANAGED_EXT_BAKED: ext[%d] device=%d baseline %p pruned — no live "
             "capture on this device bakes it (live=%p)",
             extIdx, currentDevice, baked->second,
             residentDeviceAddress(externalArrays[extIdx]));
    deviceBaked->second.erase(baked);
    auto deviceLive = managedExtLastLiveAddrs_.find(currentDevice);
    if (deviceLive != managedExtLastLiveAddrs_.end()) deviceLive->second.erase(extIdx);
    dspBumpManagedExtAddrMapEpoch();
    return true;
  };
  // Identity-checked managed routing with stale baselines dropped first.
  auto routeManagedExternal = [&](int i, NDArray* ext, bool& drifted, void*& bakedAddr,
                                  bool& reboundEvent) -> bool {
    bool routed = isDeviceManagedExternalInputIdentityChecked(currentDevice, i, ext, drifted,
                                                              bakedAddr, reboundEvent);
    if (routed && drifted && pruneUncapturedManagedBaseline(i)) {
      routed = isDeviceManagedExternalInputIdentityChecked(currentDevice, i, ext, drifted,
                                                           bakedAddr, reboundEvent);
    }
    // If ext[i] was registered as device-managed AFTER a live capture on this device
    // already baked its staging buffer (no raw baked baseline in managedExtBakedAddrs_
    // for (currentDevice, i), while a staging buffer exists and a live capture reads i),
    // skipping staging would leave the captured graph reading stale pre-registration
    // bytes from the staging buffer forever. Route through staging until re-captured.
    if (routed && !drifted && existingStagingFor(i) != nullptr) {
      auto deviceBaked = managedExtBakedAddrs_.find(currentDevice);
      const bool hasBakedRaw =
          deviceBaked != managedExtBakedAddrs_.end() &&
          deviceBaked->second.find(i) != deviceBaked->second.end();
      if (!hasBakedRaw && hasLiveCaptureReadingExt(i)) {
        return false;
      }
    }
    return routed;
  };

  // Hoist per-device map lookups and maintain a multi-plan epoch-guarded cache
  // (keyed by plan/slots/device) so multi-plan loops (e.g. MTP draft/verify/repair)
  // never wipe and rebuild managed-slot pointers, writer-contract caches, or
  // per-external staging/device caches on plan switches.
  const auto deviceBakedIt = managedExtBakedAddrs_.find(currentDevice);
  const auto* deviceBakedMap = (deviceBakedIt != managedExtBakedAddrs_.end()) ? &deviceBakedIt->second : nullptr;
  auto deviceLiveIt = managedExtLastLiveAddrs_.find(currentDevice);
  auto* deviceLiveMap = (deviceLiveIt != managedExtLastLiveAddrs_.end()) ? &deviceLiveIt->second : nullptr;
  const uint64_t stagingPlacementEpoch = dspGetPlacementEpoch();
  const uint64_t managedMapEpoch = dspManagedExtAddrMapEpoch();
  struct CachedManagedFastSlot {
    void* const* bakedAddrPtr = nullptr;
    void* const* liveAddrPtr = nullptr;
  };
  struct CachedWriterInputs {
    int numInputs = 0;
    int inSrcIdx[10] = {};
    const NDArray* inArrs[10] = {};
    const LongType* inShapes[10] = {};
    uint64_t inputsEpoch = 0;
    uint64_t verifiedStepGen = 0;
    bool valid = false;
  };
  struct CachedExtWriteContract {
    int writerSlot = -1;
    int launchedDevice = -2;
    uint64_t writerInputsEpoch = 0;
    const NDArray* extArr = nullptr;
    const DataBuffer* extDb = nullptr;
    bool writes = false;
    bool valid = false;
  };
  struct CachedStagingMatch {
    const NDArray* staging = nullptr;
    const DataBuffer* stagingDb = nullptr;
    const LongType* stagingShape = nullptr;
    LongType stagingOffset = 0;
    size_t stagingBytes = 0;
    const NDArray* ext = nullptr;
    const DataBuffer* extDb = nullptr;
    const LongType* extShape = nullptr;
    LongType extOffset = 0;
    size_t extBytes = 0;
  };
  struct CachedSrcDevice {
    const void* ptr = nullptr;
    const DataBuffer* db = nullptr;
    int dbDevice = -1;
    int sourceDevice = -1;
    bool isDeviceMem = false;
  };
  struct CachedPlanStagingFastState {
    const NativeDynamicShapePlan* plan = nullptr;
    const NativeSlot* slotsPtr = nullptr;
    int numSlots = 0;
    int numExt = 0;
    int device = -1;
    uint64_t managedFastEpoch = 0;
    const void* managedFastBakedMap = nullptr;
    const void* managedFastLiveMap = nullptr;
    uint64_t writeContractEpoch = 0;
    std::vector<CachedManagedFastSlot> managedFastSlots;
    std::vector<CachedExtWriteContract> extWriteContractCache;
    std::vector<CachedWriterInputs> writerInputsCache;
    std::vector<CachedStagingMatch> stagingMatchByExt;
    std::vector<CachedSrcDevice> srcDevByExt;
  };
  static thread_local std::vector<CachedPlanStagingFastState> tl_planStagingFastStates;
  CachedPlanStagingFastState* planFastState = nullptr;
  for (auto& st : tl_planStagingFastStates) {
    if (st.plan == this && st.slotsPtr == slots_ && st.numSlots == numSlots_ &&
        st.numExt == numExt && st.device == currentDevice) {
      planFastState = &st;
      break;
    }
  }
  if (planFastState == nullptr) {
    if (tl_planStagingFastStates.size() >= 16) {
      tl_planStagingFastStates.erase(tl_planStagingFastStates.begin());
    }
    CachedPlanStagingFastState st;
    st.plan = this;
    st.slotsPtr = slots_;
    st.numSlots = numSlots_;
    st.numExt = numExt;
    st.device = currentDevice;
    st.managedFastEpoch = managedMapEpoch;
    st.managedFastBakedMap = deviceBakedMap;
    st.managedFastLiveMap = deviceLiveMap;
    st.writeContractEpoch = stagingPlacementEpoch;
    st.managedFastSlots.assign(static_cast<size_t>(std::max(0, numExt)), CachedManagedFastSlot{});
    st.extWriteContractCache.assign(static_cast<size_t>(std::max(0, numExt)), CachedExtWriteContract{});
    st.writerInputsCache.assign(static_cast<size_t>(std::max(0, numSlots_)), CachedWriterInputs{});
    st.stagingMatchByExt.assign(static_cast<size_t>(std::max(0, numExt)), CachedStagingMatch{});
    st.srcDevByExt.assign(static_cast<size_t>(std::max(0, numExt)), CachedSrcDevice{});
    tl_planStagingFastStates.push_back(std::move(st));
    planFastState = &tl_planStagingFastStates.back();
  } else {
    if (planFastState->managedFastEpoch != managedMapEpoch ||
        planFastState->managedFastBakedMap != deviceBakedMap ||
        planFastState->managedFastLiveMap != deviceLiveMap) {
      planFastState->managedFastSlots.assign(static_cast<size_t>(std::max(0, numExt)), CachedManagedFastSlot{});
      planFastState->managedFastEpoch = managedMapEpoch;
      planFastState->managedFastBakedMap = deviceBakedMap;
      planFastState->managedFastLiveMap = deviceLiveMap;
    }
    if (planFastState->writeContractEpoch != stagingPlacementEpoch) {
      planFastState->extWriteContractCache.assign(static_cast<size_t>(std::max(0, numExt)), CachedExtWriteContract{});
      planFastState->writerInputsCache.assign(static_cast<size_t>(std::max(0, numSlots_)), CachedWriterInputs{});
      planFastState->writeContractEpoch = stagingPlacementEpoch;
    }
  }
  auto& tl_managedFastSlots = planFastState->managedFastSlots;
  auto& tl_extWriteContractCache = planFastState->extWriteContractCache;
  auto& tl_writerInputsCache = planFastState->writerInputsCache;
  auto& tl_stagingMatchByExt = planFastState->stagingMatchByExt;
  auto& tl_srcDevByExt = planFastState->srcDevByExt;

  // Fast path: after first call, only iterate variable input indices
  // instead of all 1000+ entries. Non-variable (weight) pointers are stable.
  // Guard: fast path requires all variable staging buffers to be allocated.
  // After markExternalInputVariable, cachedVariableExtIndices_ is populated
  // immediately but staging buffers haven't been allocated yet — fall through
  // to the slow path which handles allocation.
  bool allStagingAllocated = !cachedVariableExtIndices_.empty();
  static thread_local std::vector<uint8_t> tl_varManagedHit;
  if (allStagingAllocated) {
    const size_t nVarCheck = cachedVariableExtIndices_.size();
    if (tl_varManagedHit.size() < nVarCheck) tl_varManagedHit.resize(nVarCheck);
    for (size_t vi = 0; vi < nVarCheck; ++vi) {
      const int i = cachedVariableExtIndices_[vi];
      tl_varManagedHit[vi] = 0;
      if (i < 0 || i >= numExt) {
        allStagingAllocated = false;
        break;
      }
      if (!requiredOnDevice[i]) continue;
      if (activeStagingBuffers_[i] == nullptr) {
        const auto& mf = tl_managedFastSlots[static_cast<size_t>(i)];
        NDArray* ext = externalArrays[i];
        bool fastManagedHit = false;
        if (mf.bakedAddrPtr != nullptr && mf.liveAddrPtr != nullptr &&
            ext != nullptr && !ext->isEmpty() && ext->dataBuffer() != nullptr &&
            !(isExternalInputVariable(i) && !isExternalInputPlaceholder(i) &&
              ext->dataBuffer()->deviceId() != currentDevice)) {
          void* liveAddr = residentDeviceAddress(ext);
          if (liveAddr != nullptr && *mf.bakedAddrPtr == liveAddr && *mf.liveAddrPtr == liveAddr) {
            fastManagedHit = true;
            tl_varManagedHit[vi] = 1;
          }
        }
        if (!fastManagedHit && !isPlanManagedDeviceBuffer(i, ext)) {
          allStagingAllocated = false;
          break;
        }
      }
    }
  }

  if (allStagingAllocated) {
    // Populate ALL entries from externalArrays first — the loop below only
    // overwrites variable entries with staging buffers. Without this, non-variable
    // entries (weights/constants) stay null from the zero-initialized allocation,
    // causing NULL input errors during CUDA graph capture. A caller holding the
    // staged table passes effectiveExternals_ itself; there is nothing to copy.
    if (externalArrays != effectiveExternals_) {
      std::memcpy(effectiveExternals_, externalArrays, sizeof(NDArray*) * numExt);
    }

    // Weight rebinding (associateArrayWithVariable) is handled on the Java side:
    // DynamicShapePlanExecutor detects identity changes and passes the updated
    // INDArray via setGraphContextInputArray before calling into C++. No need
    // to scan all ~1333 non-variable inputs for isPrimaryActual() here.

    int copiedCount = 0, skippedNull = 0, skippedEmpty = 0, skippedNullBuf = 0, skippedJniWrite = 0, skippedManaged = 0, reboundCount = 0;
    int skippedOtherDevice = 0;
    // Cache verified single-writer in-place-write contracts per external AND
    // deduplicate shared writer-slot input checks across paired KV externals
    // (e.g. past_key_values.L.key and .value sharing the same attention writer).
    static thread_local uint64_t tl_stagingStepGen = 0;
    const uint64_t curStepGen = ++tl_stagingStepGen;
    const uint64_t curManagedTickToken = ++tl_tickedManagedExt.token;
    tl_tickedManagedExt.plan = this;
    tl_tickedManagedExt.execCount = executeCount_;
    if (static_cast<int>(tl_tickedManagedExt.extToken.size()) < numExt) {
      tl_tickedManagedExt.extToken.assign(static_cast<size_t>(numExt), 0);
      tl_tickedManagedExt.extArr.assign(static_cast<size_t>(numExt), nullptr);
    }
    auto stampTickedManagedExt = [&](int extIdx, NDArray* extPtr) {
      if (extIdx >= 0 && extIdx < numExt) {
        tl_tickedManagedExt.extToken[static_cast<size_t>(extIdx)] = curManagedTickToken;
        tl_tickedManagedExt.extArr[static_cast<size_t>(extIdx)] = extPtr;
      }
    };
    auto resolveCachedIn = [&](int src) -> NDArray* {
      if (src >= 0) return (outputSlots_ != nullptr && src < totalOutputSlots_) ? outputSlots_[src] : nullptr;
      const int eIdx = -(src + 1);
      return (externalArrays != nullptr && eIdx < numExt) ? externalArrays[eIdx] : nullptr;
    };
    auto fastPublishesInPlaceWrites = [&](int extIdx, NDArray* ext) -> bool {
      if (!isExternalInputWrittenInPlace(extIdx) || ext->dataBuffer() == nullptr ||
          ext->dataBuffer()->isClosed() || servedByStateReplica(extIdx, ext)) {
        return false;
      }
      if (extIdx >= 0 && extIdx < static_cast<int>(externalInPlaceWriterSlots_.size()) &&
          externalInPlaceWriterSlots_[extIdx].size() == 1) {
        const int writer = externalInPlaceWriterSlots_[extIdx][0];
        if (writer >= 0 && writer < numSlots_) {
          const int launchedDev = slotLaunchDevice(writer);
          auto& wIn = tl_writerInputsCache[static_cast<size_t>(writer)];
          bool writerInputsVerified = (wIn.valid && wIn.verifiedStepGen == curStepGen);
          if (!writerInputsVerified && wIn.valid) {
            bool inputsMatch = true;
            const int nIn = wIn.numInputs;
            const bool frozenSlots = planLifecycle_.pointersStable();
            for (int k = 0; k < nIn; ++k) {
              const int src = wIn.inSrcIdx[k];
              NDArray* a = resolveCachedIn(src);
              if (a != wIn.inArrs[k]) {
                inputsMatch = false;
                break;
              }
              if (!(frozenSlots && src >= 0) && a != nullptr && a->shapeInfo() != wIn.inShapes[k]) {
                inputsMatch = false;
                break;
              }
            }
            if (inputsMatch) {
              wIn.verifiedStepGen = curStepGen;
              writerInputsVerified = true;
            }
          }
          auto& c = tl_extWriteContractCache[static_cast<size_t>(extIdx)];
          if (writerInputsVerified && c.valid && c.writerSlot == writer &&
              c.writerInputsEpoch == wIn.inputsEpoch && c.launchedDevice == launchedDev &&
              c.extArr == ext && c.extDb == ext->dataBuffer()) {
            return c.writes;
          }
          const NativeSlot& wSlot = slots_[writer];
          const int nIn = wSlot.wiring.numInputs;
          if (nIn > 0 && nIn <= 10 && wSlot.wiring.inputSourceIndices != nullptr) {
            const bool result = writtenInPlaceOnThisDevice(extIdx, ext);
            if (!writerInputsVerified) {
              wIn.numInputs = nIn;
              for (int k = 0; k < nIn; ++k) {
                const int src = wSlot.wiring.inputSourceIndices[k];
                wIn.inSrcIdx[k] = src;
                NDArray* a = resolveCachedIn(src);
                wIn.inArrs[k] = a;
                wIn.inShapes[k] = a != nullptr ? a->shapeInfo() : nullptr;
              }
              wIn.inputsEpoch++;
              wIn.verifiedStepGen = curStepGen;
              wIn.valid = true;
            }
            c.writerSlot = writer;
            c.launchedDevice = launchedDev;
            c.writerInputsEpoch = wIn.inputsEpoch;
            c.extArr = ext;
            c.extDb = ext->dataBuffer();
            c.writes = result;
            c.valid = true;
            return result;
          }
        }
      }
      return writtenInPlaceOnThisDevice(extIdx, ext);
    };

    DspSmallD2dCopyBatch smallD2dBatch{};
    smallD2dBatch.count = 0;
    auto flushSmallD2dBatch = [&]() -> cudaError_t {
      const int n = smallD2dBatch.count;
      if (n <= 0) return cudaSuccess;
      DspSmallD2dCopyBatch launchBatch = smallD2dBatch;
      smallD2dBatch.count = 0;
      if (n == 1) {
        return cudaMemcpyAsync(launchBatch.dst[0], launchBatch.src[0],
                               launchBatch.bytes[0], cudaMemcpyDeviceToDevice, cudaStr);
      }
      void* kernelArgs[] = {&launchBatch};
      return cudaLaunchKernel(reinterpret_cast<const void*>(&dspBatchSmallD2dCopyKernel),
                              dim3(static_cast<unsigned int>(n)), dim3(128u), kernelArgs, 0, cudaStr);
    };

    const size_t nVarExt = cachedVariableExtIndices_.size();
    for (size_t vi = 0; vi < nVarExt; ++vi) {
#if defined(__GNUC__) || defined(__clang__)
      if (vi + 2 < nVarExt) {
        NDArray* nextExt = externalArrays[cachedVariableExtIndices_[vi + 2]];
        if (nextExt != nullptr) __builtin_prefetch(nextExt, 0, 1);
      }
#endif
      const int i = cachedVariableExtIndices_[vi];
      NDArray* ext = externalArrays[i];
      // Fast exact identity check for steady-state device-managed externals (e.g.
      // 60 static KV caches) already verified non-empty, required-on-device, and
      // matching their baked capture address in Loop 1.
      if (tl_varManagedHit[vi] != 0) {
        skippedManaged++;
        effectiveExternals_[i] = ext;
        if (fastPublishesInPlaceWrites(i, ext)) {
          ext->tickWriteDevice();
          stampTickedManagedExt(i, ext);
        }
        DSP_DIAG(MEMORY,
                 "STAGING_D2D[%d]: SKIPPED — plan-managed device buffer "
                 "(devAddr=%p), passing through directly",
                 i, residentDeviceAddress(ext));
        continue;
      }
      effectiveExternals_[i] = ext;  // default passthrough
      if (!requiredOnDevice[i]) {
        // No slot on this device reads the input; its consumer device stages it
        // when that device's segment is bound.
        skippedOtherDevice++;
        continue;
      }
      if (ext == nullptr || ext->isEmpty()) {
        skippedEmpty++;
        continue;
      }
      if (deviceBakedMap != nullptr && deviceLiveMap != nullptr &&
          ext->dataBuffer() != nullptr &&
          !(isExternalInputVariable(i) && !isExternalInputPlaceholder(i) &&
            ext->dataBuffer()->deviceId() != currentDevice)) {
        void* liveAddr = residentDeviceAddress(ext);
        if (liveAddr != nullptr) {
          auto& mf = tl_managedFastSlots[static_cast<size_t>(i)];
          bool managedMatched = false;
          if (mf.bakedAddrPtr != nullptr && mf.liveAddrPtr != nullptr) {
            managedMatched = (*mf.bakedAddrPtr == liveAddr && *mf.liveAddrPtr == liveAddr);
          } else {
            auto bakedIt = deviceBakedMap->find(i);
            if (bakedIt != deviceBakedMap->end() && bakedIt->second == liveAddr) {
              auto prevIt = deviceLiveMap->find(i);
              if (prevIt != deviceLiveMap->end() && prevIt->second == liveAddr) {
                mf.bakedAddrPtr = &bakedIt->second;
                mf.liveAddrPtr = &prevIt->second;
                managedMatched = true;
              }
            }
          }
          if (managedMatched) {
            skippedManaged++;
            effectiveExternals_[i] = externalArrays[i];
            if (fastPublishesInPlaceWrites(i, ext)) {
              ext->tickWriteDevice();
              stampTickedManagedExt(i, ext);
            }
            DSP_DIAG(MEMORY,
                     "STAGING_D2D[%d]: SKIPPED — plan-managed device buffer "
                     "(devAddr=%p), passing through directly",
                     i, liveAddr);
            continue;
          }
        }
      }

      // ── Device-managed passthrough, gated on ADDRESS IDENTITY ─────────────
      // Classification alone is not proof the captured graph still reads this
      // buffer's live bytes: post-capture re-registration (or relocation) can
      // move the live device address away from the address baked into the
      // captured graph. If identity holds, keep the O(1) fast skip. If it
      // drifted, DO NOT skip — refresh the CAPTURED address (plan-pinned since
      // seal) from the relocated live buffer.
      bool managedDrifted = false;
      void* managedBakedAddr = nullptr;
      bool managedReboundEvent = false;
      if (routeManagedExternal(i, ext, managedDrifted, managedBakedAddr,
                               managedReboundEvent)) {
        if (!managedDrifted) {
          skippedManaged++;
          effectiveExternals_[i] = externalArrays[i];
          // The captured graph consumes this caller buffer IN PLACE, and in-graph
          // kernels may write it (KV/state caches, e.g. dot_product_attention_v2
          // inputs 5/6 via kvInPlaceWrite*). Replay never runs the op's
          // registerSpecialUse and postReplayFixupRange ticks slot outputs only,
          // so without this the caller's host copy (made actual by any earlier
          // host read) stays "authoritative" and later host reads return stale
          // rows. Publish the device copy as authoritative here — after
          // performPreReplaySync Step 2's H2D prepare, before replay is enqueued.
          // Counter-only (no host sync); CUDA analogue of Vulkan's
          // inPlaceWrittenInputMask -> writtenBySegment. Only for externals some
          // slot's op declares as written in place (OpDescriptor metadata):
          // read-only managed inputs keep their host copy authoritative.
          if (fastPublishesInPlaceWrites(i, ext)) {
            ext->tickWriteDevice();
            stampTickedManagedExt(i, ext);
          }
          DSP_DIAG(MEMORY,
                   "STAGING_D2D[%d]: SKIPPED — plan-managed device buffer "
                   "(devAddr=%p), passing through directly",
                   i, residentDeviceAddress(ext));
          continue;
        }
        // Fires once per relocation (live address changed vs. previous call),
        // never per call while the drift persists.
        if (managedReboundEvent) {
          DSP_DIAG(MEMORY,
                   "STAGING_D2D[%d]: REBOUND — devAddr drift %p -> %p, "
                   "refreshing captured address",
                   i, managedBakedAddr, residentDeviceAddress(ext));
        }
        bool reboundOk = false;
        DspStagingSyncResult reboundResult =
            refreshCapturedManagedAddress(i, ext, managedBakedAddr, reboundOk);
        if (!reboundResult.ok() || !reboundOk) {
          return reboundResult;
        }
        queueReboundWriteback(i, ext, managedBakedAddr);
        reboundCount++;
        effectiveExternals_[i] = externalArrays[i];
        continue;
      }

      NDArray* staging = activeStagingBuffers_[i];
      if (staging == nullptr) {
        return fail(DspStagingSyncStatus::ALLOCATION_FAILED,
                    cudaErrorMemoryAllocation, "fast_path_missing_staging");
      }
      if (isOwnStagingReplica(staging, ext)) {
        if (!stagedThisExecOnEntry) {
          return fail(DspStagingSyncStatus::TRANSFER_FAILED,
                      cudaErrorInvalidValue, "fast_path_staging_replica_not_current");
        }
        effectiveExternals_[i] = staging;
        alreadyStagedCount++;
        continue;
      }
      bool storageMatched = false;
      {
        const DataBuffer* sDb = staging->dataBuffer();
        const DataBuffer* eDb = ext->dataBuffer();
        if (sDb != nullptr && eDb != nullptr && sDb->isValid() && eDb->isValid()) {
          const LongType* sShape = staging->shapeInfo();
          const LongType* eShape = ext->shapeInfo();
          const LongType sOff = staging->offset();
          const LongType eOff = ext->offset();
          const size_t sBytes = static_cast<size_t>(sDb->getLenInBytes());
          const size_t eBytes = static_cast<size_t>(eDb->getLenInBytes());
          auto& m = tl_stagingMatchByExt[static_cast<size_t>(i)];
          if (m.staging == staging && m.stagingDb == sDb && m.stagingShape == sShape &&
              m.stagingOffset == sOff && m.stagingBytes == sBytes &&
              m.ext == ext && m.extDb == eDb && m.extShape == eShape &&
              m.extOffset == eOff && m.extBytes == eBytes) {
            storageMatched = true;
          } else if (stagingStorageMatches(staging, ext)) {
            storageMatched = true;
            m = {staging, sDb, sShape, sOff, sBytes,
                 ext, eDb, eShape, eOff, eBytes};
          }
        }
      }
      if (!storageMatched) {
        if (deviceWritePending_.size() > static_cast<size_t>(i) && deviceWritePending_[i]) {
          return fail(DspStagingSyncStatus::TRANSFER_FAILED,
                      cudaErrorInvalidValue, "fast_path_staging_storage_contract_changed_jni_write");
        }
        if (const char* reason = restageLogicalElements(i, staging, ext)) {
          return fail(DspStagingSyncStatus::TRANSFER_FAILED, cudaErrorInvalidValue, reason);
        }
        copiedCount++;
        queueStagingInPlaceWriteback(i, ext, staging);
        effectiveExternals_[i] = staging;
        continue;
      }

      // If JNI wrote directly to staging via writeDeviceBuffer*, skip D2D overwrite
      // — the staging buffer already has the fresh data from the JNI write.
      bool jniWritten = (i < static_cast<int>(deviceWritePending_.size()) && deviceWritePending_[i]);
      if (jniWritten) {
        deviceWritePending_[i] = false;
        skippedJniWrite++;
        staging->dataBuffer()->writeSpecial();
        queueStagingInPlaceWriteback(i, ext, staging);
        effectiveExternals_[i] = staging;
        DSP_DIAG(MEMORY,
                 "STAGING_D2D[%d]: SKIPPED — JNI direct write pending (deviceWritePending), "
                 "staging=%p already has fresh device data",
                 i, DSP_BUF(staging));
        continue;
      }

      void* dstBuf = staging->dataBuffer()->special();
      void* srcBuf = ext->dataBuffer()->special();
      const size_t bytes = static_cast<size_t>(ext->dataBuffer()->getLenInBytes());
      if (bytes > 0 && (dstBuf == nullptr || srcBuf == nullptr)) {
        return failTransfer(DspStagingSyncStatus::TRANSFER_FAILED,
                            cudaErrorInvalidDevicePointer,
                            "fast_path_null_transfer_buffer", i, srcBuf, dstBuf,
                            bytes, -1, currentDevice);
      }
      DSP_LIFECYCLE_EVENT(executeCount_, i, "STAGING_D2D_SRC", ext);
      DSP_LIFECYCLE_EVENT(executeCount_, i, "STAGING_D2D_DST_BEFORE", staging);
      if (dstBuf != nullptr && srcBuf != nullptr) {
        if (bytes > 0) {
          if (faultRequested("d2d_copy")) {
            return fail(DspStagingSyncStatus::TRANSFER_FAILED,
                        cudaErrorUnknown, "d2d_copy_injected");
          }
          // Preserve the full DataBuffer, not a packed logical view. LayoutContract
          // BUFFER_BYTES programs read buffer-start bytes, while logical programs
          // use the unchanged offset/strides over this same storage replica.
          {
            // External inputs can be allocated on a different GPU from this
            // graph island. A raw DeviceToDevice copy is only valid for
            // same-device pointers, so use peer transfer or bounded pinned
            // host chunks as appropriate. Cache (srcBuf, extDb, extDb->deviceId(),
            // currentDevice) -> sourceDevice across steady-state steps to avoid
            // repeated cudaPointerGetAttributes driver calls. Note: do NOT key on
            // contentGeneration(), which bumps on every token write to the same
            // allocation on the same GPU (forcing 4 driver calls per decode step).
            const DataBuffer* srcDb = ext->dataBuffer();
            const int srcDbDev = srcDb != nullptr ? srcDb->deviceId() : -1;
            int sourceDevice = -1;
            bool srcIsDeviceMem = false;
            auto& sd = tl_srcDevByExt[static_cast<size_t>(i)];
            if (sd.ptr == srcBuf && sd.db == srcDb && sd.dbDevice == srcDbDev) {
              sourceDevice = sd.sourceDevice;
              srcIsDeviceMem = sd.isDeviceMem;
            }
            if (sourceDevice < 0) {
              cudaPointerAttributes srcAttrs;
              auto srcAttrErr = cudaPointerGetAttributes(&srcAttrs, srcBuf);
              srcIsDeviceMem = (srcAttrErr == cudaSuccess &&
                                srcAttrs.type == cudaMemoryTypeDevice);
              sourceDevice = srcIsDeviceMem ? srcAttrs.device : currentDevice;
              if (srcAttrErr != cudaSuccess) {
                DebugHelper::clearExpectedCudaError(srcAttrErr, "STAGING_D2D: cudaPointerGetAttributes failed");
              } else {
                sd = {srcBuf, srcDb, srcDbDev, sourceDevice, srcIsDeviceMem};
              }
            }
            cudaError_t copyErr = cudaSuccess;
            if (!fpRingEnabled_ && srcIsDeviceMem && sourceDevice == currentDevice &&
                bytes <= DspSmallD2dCopyBatch::kMaxBytesPerCopy) {
              // Preserve exact RAW stream ordering before deferring the small same-device D2D copy.
              DataBuffer* sourceBuffer = ext->dataBuffer();
              try {
                if (sourceBuffer != nullptr) sourceBuffer->waitForSpecialWriteEvent(cudaStr);
              } catch (const std::exception&) {
                const cudaError_t waitErr = cudaGetLastError();
                copyErr = waitErr != cudaSuccess ? waitErr : cudaErrorUnknown;
              }
              if (copyErr == cudaSuccess) {
                if (smallD2dBatch.count == DspSmallD2dCopyBatch::kMaxCopies) {
                  copyErr = flushSmallD2dBatch();
                }
                if (copyErr == cudaSuccess) {
                  const int slot = smallD2dBatch.count++;
                  smallD2dBatch.dst[slot] = dstBuf;
                  smallD2dBatch.src[slot] = srcBuf;
                  smallD2dBatch.bytes[slot] = bytes;
                  smallD2dBatch.extIdx[slot] = i;
                }
              }
            } else {
              // Same-device large/host copy, peer copy, or the bounded pinned relay with
              // event hand-offs - all stream-ordered on cudaStr, no host wait.
              copyErr = orderedStagingCopy(ext, dstBuf, srcBuf, sourceDevice, bytes);
            }
            if (sourceDevice != currentDevice) {
              DSP_DIAG(MULTI_DEVICE,
                       "STAGING_D2D[%d]: cross-device copy source=%d target=%d "
                       "bytes=%zu err=%s",
                       i, sourceDevice, currentDevice, bytes, cudaGetErrorString(copyErr));
            }
            if (copyErr != cudaSuccess) {
              DSP_DIAG(MULTI_DEVICE,
                       "STAGING_D2D[%d]: transfer failed source=%d target=%d "
                       "bytes=%zu err=%s",
                       i, sourceDevice, currentDevice, bytes,
                       cudaGetErrorString(copyErr));
              DebugHelper::clearExpectedCudaError(copyErr, "STAGING_D2D: orderedStagingCopy failed");
              return failTransfer(DspStagingSyncStatus::TRANSFER_FAILED,
                                  copyErr, "fast_path_transfer", i, srcBuf,
                                  dstBuf, bytes, sourceDevice, currentDevice);
            }
          }
          DSP_LIFECYCLE_RAW(executeCount_, i, "STAGING_D2D_ISSUED",
                            (void*)ext, (void*)ext->dataBuffer(), srcBuf, DSP_HOST_BUF(ext),
                            ext->dataBuffer()->isPrimaryActual(),
                            ext->dataBuffer()->isSpecialActual(),
                            (int64_t)bytes);
          copiedCount++;
        }
      } else {
        skippedNullBuf++;
      }

      staging->dataBuffer()->writeSpecial();
      refreshHostVisibleControl(staging, ext);
      DSP_LIFECYCLE_EVENT(executeCount_, i, "STAGING_D2D_DST_AFTER", staging);

      // ── Shape corruption detector ─────────────────────────────────
      // Validates that the D2D copy did not overwrite the staging
      // NDArray's shapeInfo memory. The shapeInfo is a CPU pointer into
      // ConstantShapeHelper's trie; if a buffer overrun or address
      // aliasing causes the D2D copy to land on CPU shape memory, the
      // rank field will contain data values (e.g., float32 200.0 =
      // 0x43480000) instead of a small integer.
      if (staging->shapeInfo() != nullptr) {
        LongType sRank = staging->shapeInfo()[0];
        if (sRank < 0 || sRank > SD_MAX_RANK) {
          DSP_DIAG(MEMORY,
                   "STAGING_SHAPE_CORRUPTION_DETECTED: ext[%d] shapeInfo[0]=%lld (0x%llx) "
                   "after D2D copy. staging=%p shapeInfo=%p specialBuffer=%p "
                   "primaryBuffer=%p lenInBytes=%lld",
                   i, (long long)sRank, (unsigned long long)sRank,
                   (void*)staging, (void*)staging->shapeInfo(),
                   DSP_BUF(staging), DSP_HOST_BUF(staging),
                   (long long)staging->dataBuffer()->getLenInBytes());
        }
      }

      // ── Sync-free fingerprint (BUF_FP_RING=1) ─────────────────────
      // Record XOR fingerprint of the staging buffer AFTER D2D, on the same
      // stream — no host sync, ordered with the copy above.
      if (fpRingEnabled_) {
        // Assign a stable DISJOINT track: BUF_FP_STAGING_BASE + position of i in
        // cachedVariableExtIndices_ (determined once; order is fixed after first
        // entry into the fast path). Disjoint from the e<*> external-entry tracks
        // [0, BUF_FP_MAX_STAGING) — the previous colliding assignment let the
        // segment-entry recorder zero-and-overwrite every staging fingerprint in
        // the same step, so no staging content was ever observable.
        int trackSlot = BUF_FP_STAGING_BASE + fpRingStagingCount_;
        // Walk cachedVariableExtIndices_ to find the slot for i
        for (int ci = 0; ci < static_cast<int>(cachedVariableExtIndices_.size()); ci++) {
          if (cachedVariableExtIndices_[ci] == i) { trackSlot = BUF_FP_STAGING_BASE + ci; break; }
        }
        if (trackSlot < BUF_FP_STAGING_BASE + BUF_FP_MAX_STAGING && trackSlot < BUF_FP_TRACE_TRACK) {
          // Register label on first step (executeCount_ == stable first step)
          if (fpLabels_[trackSlot].tag[0] == '\0') {
            snprintf(fpLabels_[trackSlot].tag, sizeof(fpLabels_[trackSlot].tag), "stg%d", i);
            fpLabels_[trackSlot].extIdx   = i;
            fpLabels_[trackSlot].groupIdx = -1;
            fpLabels_[trackSlot].whichAB  = -1;
            if (trackSlot + 1 - BUF_FP_STAGING_BASE > fpRingStagingCount_)
              fpRingStagingCount_ = trackSlot + 1 - BUF_FP_STAGING_BASE;
            DSP_DIAG(MEMORY,
                     "STAGING_D2D_TRACK_LABEL: ext[%d] track=%d tag='%s' base=%d — "
                     "staging fingerprint track assigned",
                     i, trackSlot, fpLabels_[trackSlot].tag, (int)BUF_FP_STAGING_BASE);
          }
          size_t fpBytes = static_cast<size_t>(staging->dataBuffer()->getLenInBytes());
          recordBufFingerprintPublic(cudaStr, executeCount_, trackSlot,
                                     DSP_BUF(staging), fpBytes);
        }
      }

      queueStagingInPlaceWriteback(i, ext, staging);
      effectiveExternals_[i] = staging;
    }

    if (smallD2dBatch.count > 0) {
      const int lastIdx = smallD2dBatch.extIdx[smallD2dBatch.count - 1];
      const void* lastSrc = smallD2dBatch.src[smallD2dBatch.count - 1];
      void* lastDst = smallD2dBatch.dst[smallD2dBatch.count - 1];
      const size_t lastBytes = smallD2dBatch.bytes[smallD2dBatch.count - 1];
      cudaError_t batchErr = flushSmallD2dBatch();
      if (batchErr != cudaSuccess) {
        DebugHelper::clearExpectedCudaError(batchErr, "STAGING_D2D: batched small D2D copy failed");
        return failTransfer(DspStagingSyncStatus::TRANSFER_FAILED,
                            batchErr, "fast_path_batched_transfer", lastIdx, lastSrc,
                            lastDst, lastBytes, currentDevice, currentDevice);
      }
    }

    // Detect silent D2D skip conditions — O(1) counter checks, zero perf impact.
    // Inputs consumed only on another device are not stale here: they are staged
    // by that device's pass, so they do not count toward the all-skipped check.
    const int requiredVariableCount =
        static_cast<int>(cachedVariableExtIndices_.size()) - skippedOtherDevice;
    if (copiedCount == 0 && skippedManaged == 0 && reboundCount == 0 &&
        alreadyStagedCount == 0 && requiredVariableCount > 0) {
      DSP_DIAG(EXECUTE,
               "STAGING_D2D_WARNING: ALL %d variable inputs required on device %d "
               "skipped D2D copy! Breakdown: empty=%d nullBuf=%d managed=%d "
               "rebound=%d otherDevice=%d. CUDA graph replay will use STALE "
               "staging data.",
               requiredVariableCount, currentDevice, skippedEmpty, skippedNullBuf,
               skippedManaged, reboundCount, skippedOtherDevice);
    }
    DSP_DIAG(EXECUTE, "STAGING_D2D: device=%d copied=%d alreadyStaged=%d skippedEmpty=%d "
             "skippedNullBuf=%d skippedManaged=%d rebound=%d otherDevice=%d total=%d",
             currentDevice, copiedCount, alreadyStagedCount, skippedEmpty, skippedNullBuf,
             skippedManaged, reboundCount, skippedOtherDevice,
             static_cast<int>(cachedVariableExtIndices_.size()));

    stagingMaintainedThisExec_ = true;
    tl_lastStagingIssuedDeviceWrites = (copiedCount > 0 || reboundCount > 0);
    if (reboundCount == 0 && skippedOtherDevice == 0) {
      tl_lastStagingAllManagedVerifiedPlan = this;
      tl_lastStagingAllManagedVerifiedExecCount = executeCount_;
    }
    return {effectiveExternals_, DspStagingSyncStatus::SUCCESS, 0, true};
  }

  for (int i = 0; i < numExt; i++) {
    // Non-variable inputs (model weights) — pass through directly.
    // Their specialBuffer() is stable (same DataBuffer for plan lifetime).
    // Weight rebinding is handled on the Java side via identity detection.
    if (i >= static_cast<int>(externalInputIsVariable_.size()) ||
        !externalInputIsVariable_[i]) {
      effectiveExternals_[i] = externalArrays[i];
      continue;
    }

    NDArray* ext = externalArrays[i];
    if (ext == nullptr || ext->isEmpty()) {
      effectiveExternals_[i] = ext;
      continue;
    }

    // Every variable external participates in the fast-path index, including
    // device-managed inputs that bypass staging. The replay validator scans this
    // cache to decide whether raw graph-baked addresses require checking on every
    // launch; omitting managed K/V here silently restores the 64-step check.
    if (std::find(cachedVariableExtIndices_.begin(), cachedVariableExtIndices_.end(), i)
        == cachedVariableExtIndices_.end()) {
      cachedVariableExtIndices_.push_back(i);
    }

    if (!requiredOnDevice[i]) {
      effectiveExternals_[i] = ext;
      continue;
    }

    // ── Device-managed passthrough, gated on ADDRESS IDENTITY (slow path) ──
    // Same contract as the fast-path branch above: skip only when the live
    // device address still equals the address the capture baked in. On drift,
    // refresh the captured address instead of passing the graph stale bytes.
    bool managedDrifted = false;
    void* managedBakedAddr = nullptr;
    bool managedReboundEvent = false;
    if (routeManagedExternal(i, ext, managedDrifted, managedBakedAddr,
                             managedReboundEvent)) {
      if (!managedDrifted) {
        DSP_DIAG(MEMORY,
                 "STAGING_D2D_SLOW[%d]: SKIPPED — plan-managed device buffer "
                 "(devAddr=%p), passing through directly",
                 i, residentDeviceAddress(ext));
        // In-place consumed (and possibly in-graph written) caller buffer:
        // publish the device copy as authoritative — see the fast-path branch.
        // Only for externals an op declares as written in place.
        if (publishesInPlaceWrites(i, ext)) {
          ext->tickWriteDevice();
        }
        effectiveExternals_[i] = externalArrays[i];
        continue;
      }
      // Fires once per relocation (live address changed vs. previous call),
      // never per call while the drift persists.
      if (managedReboundEvent) {
        DSP_DIAG(MEMORY,
                 "STAGING_D2D_SLOW[%d]: REBOUND — devAddr drift %p -> %p, "
                 "refreshing captured address",
                 i, managedBakedAddr, residentDeviceAddress(ext));
      }
      bool reboundOk = false;
      DspStagingSyncResult reboundResult =
          refreshCapturedManagedAddress(i, ext, managedBakedAddr, reboundOk);
      if (!reboundResult.ok() || !reboundOk) {
        return reboundResult;
      }
      queueReboundWriteback(i, ext, managedBakedAddr);
      effectiveExternals_[i] = externalArrays[i];
      continue;
    }

    NDArray* staging = activeStagingBuffers_[i];

    // Allocate staging buffer on first use. Shapes are frozen — this
    // allocation happens exactly once per variable input. The staging
    // NDArray and its device buffer persist for the plan's lifetime,
    // giving all arg tables a stable specialBuffer() pointer.
    if (staging == nullptr) {
      if (faultRequested("allocation")) {
        return fail(DspStagingSyncStatus::ALLOCATION_FAILED,
                    cudaErrorMemoryAllocation, "staging_buffer_allocation_injected");
      }
      try {
        // The full-storage copy below initializes every byte on cudaStr. A constructor
        // memset would run on the context stream after our cross-stream barrier
        // and could race that write. A logical-length/dense allocation loses the
        // native buffer-start semantics of BUFFER_BYTES and the input's view layout.
        auto* storage = new DataBuffer(ext->dataBuffer()->getLenInBytes(), ext->dataType(), nullptr, false);
        try {
          // Built with the input's real descriptor and offset (the constructor checks that
          // span, not a dense stand-in's); the staging array owns the storage.
          staging = new NDArray(storage, ext->shapeInfo(), LaunchContext::defaultContext(),
                                ext->offset(), /*ownsBuffer=*/true);
        } catch (...) {
          if (staging != nullptr) delete staging;
          else delete storage;
          throw;
        }
      } catch (const std::bad_alloc&) {
        safeSetErrorContext(1, "CUDA input staging: failed to allocate staging buffer");
        return fail(DspStagingSyncStatus::ALLOCATION_FAILED,
                    cudaErrorMemoryAllocation, "staging_buffer_allocation");
      }
      activeStagingBuffers_[i] = staging;
      // storageBytes is what the D2D below copies (the whole DataBuffer); a view's
      // highest addressed element must fall inside it.
      DSP_DIAG(MEMORY,
               "STAGING_ALLOC: ext[%d] name='%s' dtype=%d len=%lld logicalBytes=%lld "
               "storageBytes=%lld offset=%lld view=%d srcBuf=%p dstBuf=%p — first-time staging buffer allocated",
               i,
               (i < static_cast<int>(externalInputNames_.size()))
                   ? externalInputNames_[i].c_str() : "?",
               static_cast<int>(ext->dataType()),
               (long long)ext->lengthOf(),
               (long long)(ext->lengthOf() * ext->sizeOfT()),
               (long long)ext->dataBuffer()->getLenInBytes(),
               (long long)ext->offset(),
               shape::isViewConst(ext->shapeInfo()) ? 1 : 0,
               DSP_BUF(ext), DSP_BUF(staging));

      // Verify shape immediately after allocation
      if (staging->shapeInfo() != nullptr) {
        LongType sRank = staging->shapeInfo()[0];
        if (sRank < 0 || sRank > SD_MAX_RANK) {
          DSP_DIAG(MEMORY,
                   "STAGING_SHAPE_CORRUPT_AT_ALLOC: ext[%d] rank=%lld (0x%llx) "
                   "shapeInfo=%p specialBuffer=%p primaryBuffer=%p",
                   i, (long long)sRank, (unsigned long long)sRank,
                   (void*)staging->shapeInfo(), DSP_BUF(staging),
                   DSP_HOST_BUF(staging));
        }
      }
    }

    if (isOwnStagingReplica(staging, ext)) {
      if (!stagedThisExecOnEntry) {
        return fail(DspStagingSyncStatus::TRANSFER_FAILED,
                    cudaErrorInvalidValue, "slow_path_staging_replica_not_current");
      }
      effectiveExternals_[i] = staging;
      alreadyStagedCount++;
      continue;
    }
    if (!stagingStorageMatches(staging, ext)) {
      if (deviceWritePending_.size() > static_cast<size_t>(i) && deviceWritePending_[i]) {
        return fail(DspStagingSyncStatus::TRANSFER_FAILED,
                    cudaErrorInvalidValue, "slow_path_staging_storage_contract_changed_jni_write");
      }
      if (const char* reason = restageLogicalElements(i, staging, ext)) {
        return fail(DspStagingSyncStatus::TRANSFER_FAILED, cudaErrorInvalidValue, reason);
      }
      queueStagingInPlaceWriteback(i, ext, staging);
      effectiveExternals_[i] = staging;
      continue;
    }

    // If JNI wrote directly to staging, skip D2D overwrite (slow path)
    bool jniWritten = (i < static_cast<int>(deviceWritePending_.size()) && deviceWritePending_[i]);
    if (jniWritten) {
      deviceWritePending_[i] = false;
      DSP_DIAG(MEMORY,
               "STAGING_D2D_SLOW[%d]: SKIPPED — JNI direct write pending (deviceWritePending), "
               "staging already has fresh device data. srcBuf=%p dstBuf=%p",
               i, DSP_BUF(ext), DSP_BUF(staging));
    } else {
      // D2D copy: external input (already H2D-synced) → plan-owned staging buffer.
      // Async on the execution stream — no CPU sync needed.
      void* dstBuf = staging->dataBuffer()->special();
      void* srcBuf = ext->dataBuffer()->special();
      const size_t bytes = static_cast<size_t>(ext->dataBuffer()->getLenInBytes());
      if (bytes > 0 && (dstBuf == nullptr || srcBuf == nullptr)) {
        return failTransfer(DspStagingSyncStatus::TRANSFER_FAILED,
                            cudaErrorInvalidDevicePointer,
                            "slow_path_null_transfer_buffer", i, srcBuf, dstBuf,
                            bytes, -1, currentDevice);
      }
      if (dstBuf != nullptr && srcBuf != nullptr) {
        if (bytes > 0) {
          if (faultRequested("d2d_copy")) {
            return fail(DspStagingSyncStatus::TRANSFER_FAILED,
                        cudaErrorUnknown, "d2d_copy_injected");
          }
          // Same full-storage representation as the fast refresh path: never
          // gather/pack away bytes or strides needed by a shared layout program.
          {
            // External inputs can be allocated on a different GPU from this
            // graph island. A raw DeviceToDevice copy is only valid for
            // same-device pointers, so use peer transfer or bounded pinned
            // host chunks as appropriate. Cache (srcBuf, extDb, extDb->deviceId(),
            // currentDevice) -> sourceDevice across steady-state steps to avoid
            // repeated cudaPointerGetAttributes driver calls. Note: do NOT key on
            // contentGeneration(), which bumps on every token write to the same
            // allocation on the same GPU (forcing 4 driver calls per decode step).
            struct CachedSrcDevice {
              const void* ptr = nullptr;
              const DataBuffer* db = nullptr;
              int dbDevice = -1;
              int targetDevice = -1;
              int sourceDevice = -1;
            };
            static thread_local CachedSrcDevice tl_srcDevCache[16];
            static thread_local int tl_srcDevNext = 0;
            const DataBuffer* srcDb = ext->dataBuffer();
            const int srcDbDev = srcDb != nullptr ? srcDb->deviceId() : -1;
            int sourceDevice = -1;
            for (int ci = 0; ci < 16; ++ci) {
              if (tl_srcDevCache[ci].ptr == srcBuf &&
                  tl_srcDevCache[ci].db == srcDb &&
                  tl_srcDevCache[ci].dbDevice == srcDbDev &&
                  tl_srcDevCache[ci].targetDevice == currentDevice) {
                sourceDevice = tl_srcDevCache[ci].sourceDevice;
                break;
              }
            }
            if (sourceDevice < 0) {
              cudaPointerAttributes srcAttrs;
              auto srcAttrErr = cudaPointerGetAttributes(&srcAttrs, srcBuf);
              sourceDevice = (srcAttrErr == cudaSuccess &&
                              srcAttrs.type == cudaMemoryTypeDevice)
                  ? srcAttrs.device : currentDevice;
              if (srcAttrErr != cudaSuccess) {
                DebugHelper::clearExpectedCudaError(srcAttrErr, "STAGING_D2D: cudaPointerGetAttributes failed");
              } else {
                tl_srcDevCache[tl_srcDevNext] = {srcBuf, srcDb, srcDbDev, currentDevice, sourceDevice};
                tl_srcDevNext = (tl_srcDevNext + 1) & 15;
              }
            }
            // Same-device/host copy, peer copy, or the bounded pinned relay with
            // event hand-offs - all stream-ordered on cudaStr, no host wait.
            cudaError_t copyErr = orderedStagingCopy(ext, dstBuf, srcBuf, sourceDevice, bytes);
            if (sourceDevice != currentDevice) {
              DSP_DIAG(MULTI_DEVICE,
                       "STAGING_D2D[%d]: cross-device copy source=%d target=%d "
                       "bytes=%zu err=%s",
                       i, sourceDevice, currentDevice, bytes, cudaGetErrorString(copyErr));
            }
            if (copyErr != cudaSuccess) {
              DSP_DIAG(MULTI_DEVICE,
                       "STAGING_D2D[%d]: transfer failed source=%d target=%d "
                       "bytes=%zu err=%s",
                       i, sourceDevice, currentDevice, bytes,
                       cudaGetErrorString(copyErr));
              DebugHelper::clearExpectedCudaError(copyErr, "STAGING_D2D: orderedStagingCopy failed");
              return failTransfer(DspStagingSyncStatus::TRANSFER_FAILED,
                                  copyErr, "slow_path_transfer", i, srcBuf,
                                  dstBuf, bytes, sourceDevice, currentDevice);
            }
          }
          DSP_DIAG(MEMORY,
                   "STAGING_D2D_SLOW[%d]: name='%s' srcBuf=%p dstBuf=%p bytes=%zu "
                   "stream=%p — D2D copy issued",
                   i,
                   (i < static_cast<int>(externalInputNames_.size()))
                       ? externalInputNames_[i].c_str() : "?",
                   srcBuf, dstBuf, bytes, (void*)cudaStr);
        } else {
          DSP_DIAG(MEMORY,
                   "STAGING_D2D_SLOW[%d]: SKIPPED — empty array (bytes=0) srcBuf=%p dstBuf=%p",
                   i, srcBuf, dstBuf);
        }
      } else {
        DSP_DIAG(MEMORY,
                 "STAGING_D2D_SLOW[%d]: SKIPPED — null buffer: srcBuf=%p dstBuf=%p",
                 i, srcBuf, dstBuf);
      }
    }
    staging->dataBuffer()->writeSpecial();
    if (!jniWritten) {
      refreshHostVisibleControl(staging, ext);
    }

    // ── Shape corruption detector (slow path) ──────────────────────
    if (staging->shapeInfo() != nullptr) {
      LongType sRank = staging->shapeInfo()[0];
      if (sRank < 0 || sRank > SD_MAX_RANK) {
        DSP_DIAG(MEMORY,
                 "STAGING_SHAPE_CORRUPT_AFTER_D2D (slow): ext[%d] rank=%lld (0x%llx) "
                 "shapeInfo=%p specialBuffer=%p primaryBuffer=%p",
                 i, (long long)sRank, (unsigned long long)sRank,
                 (void*)staging->shapeInfo(), DSP_BUF(staging),
                 DSP_HOST_BUF(staging));
      }
    }

    queueStagingInPlaceWriteback(i, ext, staging);
    effectiveExternals_[i] = staging;
  }

  stagingMaintainedThisExec_ = true;
  return {effectiveExternals_, DspStagingSyncStatus::SUCCESS, 0, true};
}

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
