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
 * NativeOps JNI entry points for the native C++ graph executor (DSP).
 * Split from NativeOps.cu for modularity.
 *
 * Provides:
 *   - compileDynamicShapePlan / executeDynamicShapePlan / freeDynamicShapePlan
 *   - clearDynamicShapePlanCaches
 *   - loadModelFromFile / compileModelPlan / freeLoadedModel
 *   - getPlanNumExternalInputs / getPlanNumRequestedOutputs / getPlanNumSlots
 */

#include <cuda.h>
#include <dsp/NativeOpsDsp.h>
#include <execution/LaunchContext.h>
#include <execution/ZludaRuntime.h>
#include <graph/DspBufferPool.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspVerifyUtils.h>
#include <helpers/ShapeUtils.h>
#include <array/DataTypeUtils.h>
#include <legacy/NativeOps.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/NativePlanCache.h>
#include <graph/dispatch/ArtifactIdentitySlot.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/Context.h>
#include <graph/cuda/CudaGraphReplayHandle.h>
#include <graph/CaptureStateGuard.h>
#include <graph/TeardownFault.h>
#include <cstring>
#include <graph/NativePlanCompiler.h>
#include <graph/SdnbReader.h>
#include <graph/SdzReader.h>
#include <system/common.h>
#include <system/config/DispatchEpoch.h>
#include <system/config/RoutingPolicy.h>
#include <memory/Workspace.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <memory/cuda/DeviceAllocationFailureCounters.h>
#include <memory/DspFaultCounters.h>
#include <memory/cuda/CudaCopyRoute.h>
#include <helpers/DebugHelper.h>
#include <execution/AffinityManager.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ConstantHelper.h>
#include <helpers/MmulHelper.h>

#include <config.h>
#if HAVE_TRITON
#include <graph/gpu/TritonGraphBackend.h>
#endif

#if defined(__linux__)
#include <malloc.h>
#endif

#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <fstream>
#include <thread>
#include <algorithm>
#include <sstream>
#include <map>
#include <graph/ReplayCacheManager.h>
#include <cctype>

using namespace sd;
using namespace sd::graph;

#if defined(__linux__)
namespace {
std::atomic<int64_t> g_dspPlanCompileHeapCumulativeDelta{0};
std::atomic<int64_t> g_dspPlanExecuteHeapCumulativeDelta{0};
std::atomic<int64_t> g_dspPlanTeardownHeapCumulativeDelta{0};

// Read-only MEMORY-diag event for plan/cache teardown. who= names the call site
// (freeNativePlanCache / freeAbandonedNativePlanCache). Reports the cumulative host-heap
// delta attributed to teardown plus every process-global shape/dims/dtype-keyed native
// cache's entry/byte counters so a coordinator run can see which one tracks the leak 1:1.
void emitPlanTeardownHeapEvent(size_t uordblksBefore, const char* who) {
  const size_t uordblksAfter = static_cast<size_t>(mallinfo2().uordblks);
  const int64_t delta = static_cast<int64_t>(uordblksAfter) - static_cast<int64_t>(uordblksBefore);
  const int64_t cumulative =
      g_dspPlanTeardownHeapCumulativeDelta.fetch_add(delta, std::memory_order_relaxed) + delta;
  int deviceId = 0;
  cudaGetDevice(&deviceId);
  DSP_DIAG(MEMORY,
           "DSP plan teardown heap: phase=teardown who=%s uordblksBefore=%zu uordblksAfter=%zu "
           "delta=%lld cumulative=%lld shapeCacheEntries=%lld shapeCacheBytes=%lld "
           "tadCacheEntries=%lld tadCacheBytes=%lld constantCacheEntries[dev=%d]=%lld "
           "ltAlgoCacheEntries=%zu probeCacheEntries=%zu",
           who, uordblksBefore, uordblksAfter, static_cast<long long>(delta),
           static_cast<long long>(cumulative),
           static_cast<long long>(ConstantShapeHelper::getInstance().getCachedEntries()),
           static_cast<long long>(ConstantShapeHelper::getInstance().getCachedBytes()),
           static_cast<long long>(ConstantTadHelper::getInstance().getCachedEntries()),
           static_cast<long long>(ConstantTadHelper::getInstance().getCachedBytes()),
           deviceId, static_cast<long long>(ConstantHelper::getInstance().getCachedAmount(deviceId)),
           MmulHelper::getLtAlgoCacheSize(), sd::kernelspec::probeCacheSize());
}
}  // namespace
#endif

// ─── Plan compilation and execution ──────────────────────────────────────────

sd::Pointer compileDynamicShapePlan(sd::Pointer serializedPlan, sd::LongType planSize) {
  try {
    if (serializedPlan == nullptr || planSize <= 0) {
      DSP_DIAG(COMPILE, "compileDynamicShapePlan: null or empty plan data");
      return nullptr;
    }

#if defined(__linux__)
    const bool memDiagEnabledCompile = DSP_DIAG_ENABLED(MEMORY);
    const size_t uordblksBeforeCompile =
        memDiagEnabledCompile ? static_cast<size_t>(mallinfo2().uordblks) : 0;
#endif
    auto* plan = NativeDynamicShapePlan::fromSerializedPlan(serializedPlan, planSize);
#if defined(__linux__)
    if (memDiagEnabledCompile) {
      const size_t uordblksAfterCompile = static_cast<size_t>(mallinfo2().uordblks);
      const int64_t delta =
          static_cast<int64_t>(uordblksAfterCompile) - static_cast<int64_t>(uordblksBeforeCompile);
      const int64_t cumulative =
          g_dspPlanCompileHeapCumulativeDelta.fetch_add(delta, std::memory_order_relaxed) + delta;
      DSP_DIAG(MEMORY,
               "DSP plan compile heap: phase=compile uordblksBefore=%zu uordblksAfter=%zu "
               "delta=%lld cumulative=%lld",
               uordblksBeforeCompile, uordblksAfterCompile, static_cast<long long>(delta),
               static_cast<long long>(cumulative));
    }
#endif
    if (plan == nullptr) {
      DSP_DIAG(COMPILE, "compileDynamicShapePlan: failed to parse plan (%lld bytes)",
               static_cast<long long>(planSize));
      return nullptr;
    }

    DSP_DIAG(COMPILE, "compiled plan: %d slots, %d inputs, %d outputs",
             plan->getNumSlots(), plan->getNumExternalInputs(), plan->getNumRequestedOutputs());

    return reinterpret_cast<sd::Pointer>(plan);
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    DSP_DIAG(COMPILE, "compileDynamicShapePlan: exception: %s", e.what());
    return nullptr;
  }
}

namespace sd {
namespace graph {
void pushOutputAxis1Slices(const sd::LongType* iArgs, size_t count);
void popOutputAxis1Slices();
}  // namespace graph
}  // namespace sd

// Both JNI entries share validation, output mapping and non-owning publication.
static int executePlanContext(
    sd::Pointer planHandle,
    OpaqueContext* opContext,
    sd::Pointer stream, bool steadyState) {
  const char* entryPoint = steadyState ? "executeSteadyStatePlan" : "executeDynamicShapePlan";
  // Native execute() publishes/disarms on its own exits. JNI validation can return
  // before reaching it; those exits must also discard the borrowed generator.
  struct RandomBindingReset {
    NativeDynamicShapePlan* plan;
    ~RandomBindingReset() { if (plan != nullptr) plan->bindRandomGenerator(nullptr); }
  } randomBindingReset{reinterpret_cast<NativeDynamicShapePlan*>(planHandle)};
  // Helper to set error on LaunchContext so Java can read via lastErrorMessage()
  auto setError = [](int code, const char* msg) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(code);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(msg);
  };
  // Every failure returns a Status code (-1 for a native exception) so callers can name it:
  // the plan's own status passes through, and this entry's own failures map onto Status.
  const int badInput = static_cast<int>(Status::BAD_INPUT);
  const int badArguments = static_cast<int>(Status::BAD_ARGUMENTS);
  const int kernelFailure = static_cast<int>(Status::KERNEL_FAILURE);

  try {
    if (planHandle == nullptr) {
      const char* msg = steadyState ? "executeSteadyStatePlan: null plan handle"
                                    : "executeDynamicShapePlan: null plan handle";
      DSP_DIAG(EXECUTE, "%s", msg);
      setError(badInput, msg);
      return badInput;
    }
    if (opContext == nullptr) {
      const char* msg = steadyState ? "executeSteadyStatePlan: null opContext"
                                    : "executeDynamicShapePlan: null opContext";
      DSP_DIAG(EXECUTE, "%s", msg);
      setError(badInput, msg);
      return badInput;
    }

    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);

    // Read inputs/outputs from the context's fastpath vectors.
    int numInputs = static_cast<int>(opContext->width());
    const int boundOutputCount = static_cast<int>(opContext->outputWidth());
    const int numOutputs = plan->resolveExecutionOutputCount(boundOutputCount);

    // Validate input/output counts
    if (numInputs != plan->getNumExternalInputs()) {
      char buf[256];
      snprintf(buf, sizeof(buf), "%s: input count mismatch: got %d, expected %d",
               entryPoint, numInputs, plan->getNumExternalInputs());
      DSP_DIAG(EXECUTE, "%s", buf);
      setError(badInput, buf);
      return badInput;
    }
    if (numOutputs < 0) {
      char buf[256];
      snprintf(buf, sizeof(buf), "%s: output count mismatch: got %d, expected %d",
               entryPoint, boundOutputCount, plan->getNumRequestedOutputs());
      DSP_DIAG(EXECUTE, "%s", buf);
      setError(badArguments, buf);
      return badArguments;
    }

    // Build input/output arrays from context
    std::vector<NDArray*> inputPtrs(numInputs);
    for (int i = 0; i < numInputs; i++) {
      inputPtrs[i] = opContext->array(i);
      if (inputPtrs[i] == nullptr) {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s: null input at index %d", entryPoint, i);
        DSP_DIAG(EXECUTE, "%s", buf);
        setError(badInput, buf);
        return badInput;
      }
      // A closed, destroyed or invalid input buffer is the caller's error; the message
      // names the input.
      auto* db = inputPtrs[i]->dataBuffer();
      if (db != nullptr && (db->isClosed() || db->isDestroyed() || !db->isValid())) {
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "%s: stale buffer at input %d (closed=%d destroyed=%d valid=%d)",
                 entryPoint, i, db->isClosed() ? 1 : 0, db->isDestroyed() ? 1 : 0, db->isValid() ? 1 : 0);
        DSP_DIAG(EXECUTE, "%s", buf);
        setError(badInput, buf);
        return badInput;
      }
    }

    // Initialize outputPtrs to nullptr — NOT from opContext->outputArray(i).
    //
    // Rationale: the Java side places dummy Nd4j.empty(FLOAT) arrays (shape=[])
    // into the opContext output slots before calling here.  If we pre-populate
    // outputPtrs from those dummies and plan->execute() then writes nullptr for
    // an output whose slotIdx==-1 (CONSTANT/VARIABLE/pruned-op-output), the
    // post-execute loop sees nullptr and skips setOutputArray — leaving the dummy
    // in _fastpath_out.  Java then reads shape [] from getOutputArrayNative and
    // crashes downstream (e.g. "Illegal set of indices for array: []").
    //
    // By starting with nullptr, plan->execute() can only fill slots it actually
    // produced.  Any slot that stays nullptr after execute is either a
    // CONSTANT/VARIABLE (Java handles those before calling getOutputArrayNative)
    // or a genuine plan bug (Java throws a clear RuntimeException at index i).
    std::vector<NDArray*> outputPtrs(numOutputs, nullptr);

    // Validate external input GPU pointers before execution.
    // Detect corrupted/freed _specialBuffer pointers that would cause SIGSEGV
    // in cudaMemcpyAsync during slot execution.
    // WS-N4 NOTE: an attempt to skip this in frozen sealed steady state
    // regressed testCachedPlanReuseAfterDonorCloseWithPoison (NVRTC borrower
    // exec #4 read a stale pointer with the historical 1e-2 drift): the
    // invalid-pointer drop below is LOAD-BEARING for cached-plan
    // checkout — it heals freed device pointers carried by borrowed plans.
    // Do not gate this loop until borrowed-plan inputs are sanitized ONCE at
    // checkout time instead of per-exec here.
    {
      int badCount = 0;
      for (int i = 0; i < numInputs; i++) {
        auto* arr = inputPtrs[i];
        if (arr == nullptr) continue;
        auto* db = arr->dataBuffer();
        if (db == nullptr || db->isClosed()) continue;
        void* specialBuf = db->special();
        if (specialBuf == nullptr) continue;  // null is OK — will be allocated on demand

        cudaPointerAttributes attrs;
        auto attrRes = cudaPointerGetAttributes(&attrs, specialBuf);
        if (attrRes != cudaSuccess) {
          if (badCount < 5) {
            DSP_DIAG(MEMORY, "input[%d] INVALID _specialBuffer=%p (err=%d: %s) "
                     "rank=%d len=%lld dtype=%d pAct=%d sAct=%d",
                     i, specialBuf, static_cast<int>(attrRes), cudaGetErrorString(attrRes),
                     arr->rankOf(), (long long)arr->lengthOf(),
                     static_cast<int>(arr->dataType()),
                     db->isPrimaryActual() ? 1 : 0, db->isSpecialActual() ? 1 : 0);
          }
          DebugHelper::clearExpectedCudaErrorNoexcept(attrRes, "executePlan: input special buffer invalid");
          badCount++;
          // Drop the invalid pointer so syncToSpecial reallocates it. replaceSpecialBuffer frees nothing
          // (setSpecialBuffer's deleteSpecial freed an owned invalid pointer again) and keeps the length
          // (setSpecialBuffer(nullptr, 0) re-allocated the input as one element).
          db->replaceSpecialBuffer(nullptr, false);
        }
      }
      if (badCount > 0) {
        DSP_DIAG(MEMORY, "%d of %d inputs had invalid GPU pointers (nulled for recovery)",
                 badCount, numInputs);
      }
    }

    void* cudaStream = (stream != nullptr) ? reinterpret_cast<void*>(stream) : nullptr;

    // Trim the CUDA memory pool to reclaim reserved-but-unused memory.
    // Only trim during early executions (warmup/capture) when large transient
    // allocations create pool bloat. In frozen steady-state replay, no new
    // allocations occur and trimPool's internal cudaStreamSynchronize on dirty
    // free streams would needlessly block the CPU.
    if (!plan->isShapesFrozen() || !plan->isCompilationSealed()) {
      int devId = 0;
      cudaGetDevice(&devId);
      memory::CudaMemoryPool::getInstance().trimPool(devId);
      DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "executePlan: pending CUDA error after trimPool");
    }

#if defined(__linux__)
    const bool memDiagEnabledExecute = DSP_DIAG_ENABLED(MEMORY);
    const size_t uordblksBeforeExecute =
        memDiagEnabledExecute ? static_cast<size_t>(mallinfo2().uordblks) : 0;
#endif
    struct OutputAxis1SliceScope {
      explicit OutputAxis1SliceScope(OpaqueContext* c) {
        auto* iArgs = c != nullptr ? c->getIArguments() : nullptr;
        sd::graph::pushOutputAxis1Slices(iArgs != nullptr ? iArgs->data() : nullptr,
                                         iArgs != nullptr ? iArgs->size() : 0);
      }
      ~OutputAxis1SliceScope() { sd::graph::popOutputAxis1Slices(); }
    } outputAxis1SliceScope(opContext);

    auto status = steadyState
        ? plan->executeSteadyState(inputPtrs.data(), numInputs, outputPtrs.data(), numOutputs, cudaStream)
        : plan->execute(inputPtrs.data(), numInputs, outputPtrs.data(), numOutputs, cudaStream);
#if defined(__linux__)
    if (memDiagEnabledExecute) {
      const size_t uordblksAfterExecute = static_cast<size_t>(mallinfo2().uordblks);
      const int64_t delta =
          static_cast<int64_t>(uordblksAfterExecute) - static_cast<int64_t>(uordblksBeforeExecute);
      const int64_t cumulative =
          g_dspPlanExecuteHeapCumulativeDelta.fetch_add(delta, std::memory_order_relaxed) + delta;
      DSP_DIAG(MEMORY,
               "DSP plan execute heap: phase=execute entry=%s uordblksBefore=%zu uordblksAfter=%zu "
               "delta=%lld cumulative=%lld",
               entryPoint, uordblksBeforeExecute, uordblksAfterExecute, static_cast<long long>(delta),
               static_cast<long long>(cumulative));
    }
#endif

    // ── CRITICAL: clear tl_dspReplayActive at JNI boundary ─────────────────
    // plan->execute() sets tl_dspReplayActive=true during composite replay of
    // gap segments (via DspReplayGuard). The RAII guard should restore it to
    // false when compositeReplay() returns. However, if ANY code path leaks
    // the flag (exception during gap execution, signal handler, etc.), it
    // persists on this thread. When Java calls copyBuffer() + syncToPrimary()
    // to read the output, syncToPrimary() checks tl_dspReplayActive and
    // early-returns WITHOUT doing the D2H transfer — Java reads uninitialized
    // zeros from the host buffer.
    // This defensive clear ensures the flag is always false before we return
    // to Java, regardless of how execute() exited internally.
    tl_dspReplayActive = false;
    // Belt-and-suspenders: clear the execution stream TLS at the JNI boundary so
    // that asyncTransferStream() cannot accidentally route H2D copies to a stale
    // plan-owned stream on the next call.  platformBeginExecution's DspStreamGuard
    // would restore to null anyway on a clean exit, but exceptions or aborted
    // captures may bypass it.
    tl_dspExecutionStream = nullptr;

    if (status != Status::OK) {
      // Preserve the detailed C++ error message (e.g., "CUDA error after segment [X-Y]: 700 (...")
      // that was set by the plan's execute() — don't overwrite it with a generic message.
      // The existing errorReference message contains segment range and CUDA error code.
      const char* existingMsg = sd::LaunchContext::defaultContext()->errorReference()->errorMessage();
      char buf[512];
      if (existingMsg != nullptr && existingMsg[0] != '\0') {
        // Keep the originating detail first: ErrorReference stores only 256 bytes,
        // so a wrapper prefix here used to truncate the actual slot/backend cause.
        snprintf(buf, sizeof(buf), "%s [%s returned %s (%d)]",
                 existingMsg, entryPoint, dsp::dspStatusName(status), static_cast<int>(status));
      } else {
        snprintf(buf, sizeof(buf),
                 "%s returned %s (%d) without native failure detail; "
                 "the originating plan path did not set LaunchContext::errorReference",
                 entryPoint, dsp::dspStatusName(status), static_cast<int>(status));
      }
      // A teardown fault recorded during this call is part of why it failed: keep it in the message the caller reads.
      char teardownFault[384];
      if (sd::graph::TeardownFault::take(teardownFault, sizeof(teardownFault))) {
        const size_t used = std::strlen(buf);
        snprintf(buf + used, sizeof(buf) - used, " [%s]", teardownFault);
      }
      DSP_DIAG(EXECUTE, "%s", buf);
      setError(static_cast<int>(status), buf);
      // Clear any sticky CUDA errors left by the failed execution
      cudaGetLastError();
      return static_cast<int>(status);
    }

    // A plan destroyed on this thread under another plan's live capture recorded a teardown fault (the destructor
    // cannot throw). It outranks success: report it instead of clearing it with the stale-error reset below.
    {
      char teardownFault[384];
      if (sd::graph::TeardownFault::take(teardownFault, sizeof(teardownFault))) {
        DSP_DIAG(EXECUTE, "%s: %s", entryPoint, teardownFault);
        setError(kernelFailure, teardownFault);
        return kernelFailure;
      }
    }

    // Clear any stale error from previous failed operations (e.g., graph capture failures).
    // Without this, a successful DSP execution leaves a stale errorCode/errorMessage that
    // causes subsequent standalone ops (e.g., token_sample) to spuriously fail when
    // CudaExecutioner checks lastErrorCode() after execCustomOp2.
    setError(0, "");

    // ── Non-blocking post-execute CUDA error check ─────────────────────────
    // Check for sticky CUDA errors (e.g., error 700 from kernels that wrote to
    // invalid GPU memory) WITHOUT blocking the CPU. platformEndExecution() already
    // handles stream ordering via event-based sync (cudaEventRecord +
    // cudaStreamWaitEvent) — a full cudaDeviceSynchronize here would serialize the
    // entire GPU pipeline and destroy throughput (measured: 9.6 vs 87 tok/s).
    //
    // cudaPeekAtLastError() returns any sticky error from a prior async kernel
    // failure without blocking. If a kernel truly wrote to invalid memory, the
    // error will be caught here on this step or the next.
    {
      cudaError_t peekErr = cudaPeekAtLastError();
      if (peekErr != cudaSuccess) {
        char buf[512];
        snprintf(buf, sizeof(buf),
                 "POST-EXECUTE CUDA ERROR: cudaPeekAtLastError after plan->execute() "
                 "returned error %d (%s). A kernel during execution accessed invalid GPU memory. "
                 "numInputs=%d numOutputs=%d",
                 static_cast<int>(peekErr), cudaGetErrorString(peekErr),
                 numInputs, numOutputs);
        DSP_DIAG(EXECUTE, "%s", buf);
        cudaGetLastError(); // clear sticky error
        setError(kernelFailure, buf);
        return kernelFailure;
      }
    }

    // ── CRITICAL: Block CPU until ALL GPU work completes before returning ──
    // platformEndExecution() uses syncLevel=EVENT which records a CUDA event on
    // the DSP stream and makes stream 0 / LC default stream wait — but that is
    // GPU-side ordering only, it does NOT block the CPU thread.  When this
    // function returns to Java, the caller immediately reads the output arrays
    // (via copyBuffer + syncToPrimary, or direct host-buffer reads).  Without a
    // CPU-blocking sync here, Java reads host buffers before the GPU finishes.
    //
    // Sync the actual DSP execution stream, not just the caller/JNI stream
    // pointer. platformEndExecution orders LC default work through CUDA events;
    // after the real DSP stream is drained, Java-side readback can safely copy
    // from completed output buffers.
    {
      // cudaStream is the caller/JNI stream pointer. On the first execution,
      // platformBeginExecution may create and switch to a plan-owned stream after
      // Java has already resolved that pointer. Sync the actual plan execution
      // stream after execute(), falling back to the caller stream only if needed.
      // Both getExecutionStream() and the legacy JNI cudaStream argument
      // use the established cudaStream_t* ABI. Dereference exactly once here
      // because cudaStreamSynchronize accepts the cudaStream_t handle value.
      void* planStream = plan->getExecutionStream();
      void* syncStreamStorage = planStream != nullptr ? planStream : cudaStream;
      cudaStream_t dspStream = syncStreamStorage != nullptr
          ? *static_cast<cudaStream_t*>(syncStreamStorage)
          : *sd::LaunchContext::defaultContext()->getCudaStream();
      // Class (c) host-readback barrier, scoped to the plan execution stream only (never the
      // device): this entry point's contract is "outputs are host-readable on return" —
      // InferenceSession skips commit() for frozen DSP steps on that basis, and on the
      // null-JNI-stream path platformEndExecution publishes no GPU event handoff at all.
      // A host wait cannot be recorded into a CUDA graph; plan->execute() ends every capture it
      // begins, so a stream still capturing here is a broken capture and is rejected explicitly
      // rather than invalidated by a sync.
      if (sd::DebugHelper::streamIsBeingCaptured(&dspStream)) {
        char buf[512];
        snprintf(buf, sizeof(buf),
                 "%s: the DSP execution stream is still in CUDA graph capture after plan execution; "
                 "a host-readable result cannot be produced during capture",
                 entryPoint);
        DSP_DIAG(EXECUTE, "%s", buf);
        setError(static_cast<int>(cudaErrorStreamCaptureUnsupported), buf);
        return static_cast<int>(cudaErrorStreamCaptureUnsupported);
      }
      cudaError_t syncErr = cudaStreamSynchronize(dspStream);
      if (syncErr != cudaSuccess) {
        char buf[512];
        snprintf(buf, sizeof(buf),
                 "%s: cudaStreamSynchronize(dsp) failed: %d (%s)",
                 entryPoint, static_cast<int>(syncErr), cudaGetErrorString(syncErr));
        DSP_DIAG(EXECUTE, "%s", buf);
        cudaGetLastError();
        setError(kernelFailure, buf);
        return kernelFailure;
      }

      // NOTE: LC default stream sync removed — platformEndExecution already makes
      // LC default wait on DSP via cudaStreamWaitEvent, and DSP sync above ensures
      // all plan GPU work is done. The Java-side copyBuffer D2D is on the LC stream
      // and is synced by Nd4j.getExecutioner().commit() in DynamicShapePlanExecutor
      // after the copy loop, BEFORE returning results to the caller.
    }

    // Write output arrays back to context so Java can read them
    for (int i = 0; i < numOutputs; i++) {
      if (outputPtrs[i] != nullptr) {
        opContext->setOutputArray(i, outputPtrs[i], false);
        auto* arr = outputPtrs[i];
        if (Environment::getInstance().isDebugAndVerbose()) {
          auto shape = ShapeUtils::shapeAsString(arr);
          auto type = DataTypeUtils::asString(arr->dataType());
          auto shapeInfoStr = ShapeUtils::shapeInfoAsString(arr->shapeInfo());
          DSP_DIAG(EXECUTE, "PLAN_OUTPUT[%d] shapeInfo=%s dtype=%s len=%lld isView=%d "
                   "ptr=%p specialPtr=%p asyncValues=true",
                   i, shapeInfoStr.c_str(), type.c_str(),
                   (long long)arr->lengthOf(), arr->isView() ? 1 : 0,
                   (void*)arr, arr->dataBuffer() != nullptr ? arr->dataBuffer()->special() : nullptr);
        }
      }
    }

    return 0;
  } catch (const std::exception& e) {
    DSP_DIAG(EXECUTE, "%s: exception: %s", entryPoint, e.what());
    // Clear DSP TLS — exception may have bypassed DspReplayGuard/DspStreamGuard destructors
    tl_dspReplayActive = false;
    tl_dspExecutionStream = nullptr;
    // Clear any sticky CUDA errors and ensure stream is not in capture mode
    cudaGetLastError();
    // Set error message for Java side
    std::string failure = e.what();
    char teardownFault[384];
    if (sd::graph::TeardownFault::take(teardownFault, sizeof(teardownFault))) {
      failure += " [";
      failure += teardownFault;
      failure += "]";
    }
    setError(-1, failure.c_str());
    return -1;
  }
}

SD_LIB_EXPORT int updatePlanRuntimeIArgs(sd::Pointer planHandle, OpaqueContext* invocation, int count,
                                         const int* slotIndices, const int* offsets, int valueCount,
                                         const sd::LongType* values) {
  auto* error = sd::LaunchContext::defaultContext()->errorReference();
  error->setErrorCode(0);
  error->setErrorMessage("");
  try {
    if (planHandle == nullptr || invocation == nullptr)
      THROW_EXCEPTION("updatePlanRuntimeIArgs requires a live plan and invocation Context");
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->updateRuntimeIArgs(
        invocation, count, slotIndices, offsets, valueCount, values);
    return 0;
  } catch (const std::exception& e) {
    error->setErrorCode(1);
    error->setErrorMessage(e.what());
    return 1;
  }
}

int executeDynamicShapePlan(sd::Pointer planHandle, OpaqueContext* opContext, sd::Pointer stream) {
  return executePlanContext(planHandle, opContext, stream, false);
}

int executeSteadyStatePlan(sd::Pointer planHandle, OpaqueContext* opContext, sd::Pointer stream) {
  return executePlanContext(planHandle, opContext, stream, true);
}

void freeDynamicShapePlan(sd::Pointer planHandle) {
  if (planHandle != nullptr) {
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    delete plan;
    // The destructor cannot throw; a fault it recorded surfaces here through the thread's error context.
    char teardownFault[384];
    if (sd::graph::TeardownFault::take(teardownFault, sizeof(teardownFault))) {
      safeSetErrorContext(1, teardownFault);
    }
  }
}

// ─── NativePlanCache JNI entry points ────────────────────────────────────────

sd::Pointer createNativePlanCache() {
  try {
    return reinterpret_cast<sd::Pointer>(new sd::graph::NativePlanCache());
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    return nullptr;
  }
}

int freeNativePlanCache(sd::Pointer cacheHandle) {
  if (!cacheHandle) return 1;
  try {
    auto* cache = reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle);
#if defined(__linux__)
    const bool memDiagEnabledTeardown = DSP_DIAG_ENABLED(MEMORY);
    const size_t uordblksBeforeTeardown =
        memDiagEnabledTeardown ? static_cast<size_t>(mallinfo2().uordblks) : 0;
#endif
    // Never destroy a cache while a borrower still owns a raw plan handle.
    cache->clear();
    if (cache->pinnedCount() != 0) {
      DSP_DIAG(MEMORY, "freeNativePlanCache: refused while %zu plan lease(s) remain",
               cache->pinnedCount());
      return 0;
    }
    // A plan destructor cannot throw; the fault it recorded fails the free instead. The cache is kept (it is
    // empty now), so the owner's retry deletes it.
    char teardownFault[384];
    if (sd::graph::TeardownFault::take(teardownFault, sizeof(teardownFault))) {
      DSP_DIAG(MEMORY, "freeNativePlanCache: %s", teardownFault);
      safeSetErrorContext(1, teardownFault);
      return -1;
    }
    delete cache;
#if defined(__linux__)
    if (memDiagEnabledTeardown) emitPlanTeardownHeapEvent(uordblksBeforeTeardown, "freeNativePlanCache");
#endif
    return 1;
  } catch (const std::exception& e) {
    // The teardown failed part-way: the cache is kept so its owner's release can retry it.
    safeSetErrorContext(1, e.what());
    return -1;
  }
}

int freeAbandonedNativePlanCache(sd::Pointer cacheHandle) {
  if (!cacheHandle) return 1;
  // During JVM shutdown no CUDA teardown may race the context's destruction; the
  // process reclaims the cache.
  if (sd::graph::NativePlanCache::isShutdownInProgress()) return 1;
  try {
    auto* cache = reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle);
#if defined(__linux__)
    const bool memDiagEnabledTeardown = DSP_DIAG_ENABLED(MEMORY);
    const size_t uordblksBeforeTeardown =
        memDiagEnabledTeardown ? static_cast<size_t>(mallinfo2().uordblks) : 0;
#endif
    // The owning graph was collected, and every borrower of these leases with it:
    // drop them and run the normal teardown (per-plan cuBLAS workspaces, CUDA
    // graphs, intermediates) before deleting the cache.
    cache->releaseOrphanedLeasesAndClear();
    if (cache->size() != 0 || cache->pinnedCount() != 0) {
      if (sd::graph::NativePlanCache::isShutdownInProgress()) return 1;
      // A borrower leased a plan after its owner was collected; deleting the cache
      // would leave it dangling, so keep the cache and fail.
      char message[192];
      snprintf(message, sizeof(message),
               "freeAbandonedNativePlanCache: cache %p kept %zu plan(s), %zu leased, after its owner was collected",
               cacheHandle, cache->size(), cache->pinnedCount());
      DSP_DIAG(MEMORY, "%s", message);
      safeSetErrorContext(1, message);
      return 0;
    }
    char teardownFault[384];
    if (sd::graph::TeardownFault::take(teardownFault, sizeof(teardownFault))) {
      DSP_DIAG(MEMORY, "freeAbandonedNativePlanCache: %s", teardownFault);
      safeSetErrorContext(1, teardownFault);
      return 0;
    }
    delete cache;
#if defined(__linux__)
    if (memDiagEnabledTeardown) {
      emitPlanTeardownHeapEvent(uordblksBeforeTeardown, "freeAbandonedNativePlanCache");
    }
#endif
    return 1;
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    return 0;
  }
}

void clearNativePlanCacheHandle(sd::Pointer cacheHandle) {
  if (!cacheHandle) return;
  reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle)->clear();
  DSP_DIAG(MEMORY, "clearNativePlanCacheHandle: cleared cache=%p", cacheHandle);
}

void setNativePlanCacheMaxBytes(sd::LongType maxBytes) {
  sd::graph::NativePlanCache::setGlobalMaxCacheBytes(maxBytes > 0 ? static_cast<size_t>(maxBytes) : 0);
}

sd::LongType getNativePlanCacheMaxBytes() {
  return static_cast<sd::LongType>(sd::graph::NativePlanCache::globalMaxCacheBytes());
}

sd::LongType trimNativePlanCacheHandle(sd::Pointer cacheHandle, sd::LongType targetMaxBytes) {
  if (!cacheHandle) return 0;
  size_t target = targetMaxBytes > 0 ? static_cast<size_t>(targetMaxBytes) : 0;
  return static_cast<sd::LongType>(
      reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle)->trimUnpinned(target));
}

sd::LongType getNativePlanCacheEstimatedBytes(sd::Pointer cacheHandle) {
  if (!cacheHandle) return 0;
  return static_cast<sd::LongType>(
      reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle)->estimatedTotalOwnedBytes());
}

sd::LongType getDirectAllocationFailureCount(int deviceId) {
  return static_cast<sd::LongType>(sd::memory::directAllocationFailureCount(deviceId));
}

sd::LongType getCublasWorkspaceAllocationFailureCount(int deviceId) {
  return static_cast<sd::LongType>(sd::memory::cublasWorkspaceAllocationFailureCount(deviceId));
}

sd::LongType getDspFaultCount(int kind) {
  return static_cast<sd::LongType>(sd::memory::dspFaultCount(kind));
}

const char* getDspLastFaultReason(int kind) {
  return sd::memory::dspLastFaultReason(kind);
}

sd::Pointer dispatchNativePlan(sd::Pointer cacheHandle,
                               sd::Pointer planBytes,
                               sd::LongType planBytesLen,
                               sd::Pointer outputNames,
                               sd::LongType numOutputs,
                               sd::Pointer phShapeInfoPtrs,
                               sd::LongType numPlaceholders,
                               int graphExecutionMode,
                               int newBorrower) {
  try {
    if (!cacheHandle) THROW_EXCEPTION("dispatchNativePlan: cacheHandle is null");

    auto* cache = reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle);

    // Build the output-set hash: FNV-1a over sorted names (order-independent).
    // outputNames is a char** (array of C-string pointers), matching compileDynamicShapePlan's
    // requestedOutputNames convention (passed from Java as PointerPointer of BytePointers).
    auto** namesArr = reinterpret_cast<const char**>(outputNames);
    std::vector<std::string> names;
    names.reserve(numOutputs);
    for (sd::LongType i = 0; i < numOutputs; i++) {
      if (namesArr[i]) names.emplace_back(namesArr[i]);
    }
    std::sort(names.begin(), names.end());

    uint64_t h = 14695981039346656037ULL;  // FNV-1a offset basis
    for (auto& n : names) {
      for (char c : n) { h ^= static_cast<uint8_t>(c); h *= 1099511628211ULL; }
      h ^= 0; h *= 1099511628211ULL;  // NUL separator
    }

    sd::graph::NativePlanCache::Key key;
    key.outputSetHash = h;
    {
      // Full-plan structural identity (see Key::planContentHash contract).
      uint64_t ph = 14695981039346656037ULL;
      const auto* pb = reinterpret_cast<const uint8_t*>(planBytes);
      for (sd::LongType i = 0; i < planBytesLen; i++) {
        ph ^= pb[i];
        ph *= 1099511628211ULL;
      }
      key.planContentHash = ph;
    }
    auto** ptrs = reinterpret_cast<sd::LongType**>(phShapeInfoPtrs);
    key.phShapeContentHash = sd::graph::NativePlanCache::hashShapeInfoContents(ptrs, numPlaceholders);
    key.phCount = numPlaceholders;
    key.graphExecutionMode = graphExecutionMode;
    // Thread isolation: hash std::this_thread::get_id() into a uint64_t so each
    // thread gets its own plan instance with independent execution state.
    key.threadId = std::hash<std::thread::id>{}(std::this_thread::get_id());
    // ADR-0168: fold the dispatch fingerprint into the cache key
    // (see Key::dispatchFingerprint's doc comment).
    key.dispatchFingerprint = sd::config::DispatchEpoch::getInstance().fingerprint();

    // Factory: deserialize and build the plan on cold miss.
    // Mode is passed to fromSerializedPlan so it's set BEFORE buildSegments() —
    // segments are born with the correct selectedBackend (one flow, no reclassification).
    auto factory = [&]() -> sd::graph::NativeDynamicShapePlan* {
      return NativeDynamicShapePlan::fromSerializedPlan(
          planBytes, planBytesLen,
          static_cast<sd::graph::GraphExecutionMode>(graphExecutionMode));
    };

    // Cache hits acquire a lease only for a distinct borrower. Same-executor
    // redispatches pass newBorrower=0 and must not accumulate pins.
    auto* plan = cache->getOrInsert(key, factory, newBorrower != 0);
    if (plan && newBorrower != 0) {
      // First dispatch from this Java executor: on a cache HIT the plan is
      // switching borrowers — clear view slots minted over the previous
      // borrower's (possibly closed) external arrays. Fresh plans have all
      // slots null, so this is a no-op on cache miss.
      plan->invalidateExternalViewSlotsOnReacquire();
    }
    if (plan) {
      DSP_DIAG(COMPILE, "dispatchNativePlan: plan=%p slots=%d contentHash=0x%016llx cacheSize=%zu",
               (void*)plan, plan->getNumSlots(),
               (unsigned long long)key.phShapeContentHash, cache->size());
      if (DSP_DIAG_ENABLED(COMPILE)) {
        for (sd::LongType pi = 0; pi < numPlaceholders; pi++) {
          const sd::LongType* si = ptrs[pi];
          if (si == nullptr) {
            DSP_DIAG(COMPILE, "  ph[%lld]: NULL", (long long)pi);
            continue;
          }
          auto infoStr = ShapeUtils::shapeInfoAsString(si);
          DSP_DIAG(COMPILE, "  ph[%lld]: %s", (long long)pi, infoStr.c_str());
        }
      }
    }
    return reinterpret_cast<sd::Pointer>(plan);
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    return nullptr;
  }
}

int retainNativePlan(sd::Pointer cacheHandle, sd::Pointer planHandle) {
  if (!cacheHandle || !planHandle) return 0;
  auto* cache = reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle);
  auto* plan = reinterpret_cast<sd::graph::NativeDynamicShapePlan*>(planHandle);
  return cache->retainPlan(plan) ? 1 : 0;
}

void unpinNativePlan(sd::Pointer cacheHandle, sd::Pointer planHandle) {
  if (!cacheHandle || !planHandle) return;
  auto* cache = reinterpret_cast<sd::graph::NativePlanCache*>(cacheHandle);
  auto* plan  = reinterpret_cast<sd::graph::NativeDynamicShapePlan*>(planHandle);
  cache->unpinPlan(plan);
}

void setPlanCacheShutdownInProgress(bool inProgress) {
  sd::graph::NativePlanCache::setShutdownInProgress(inProgress);
  if (inProgress) {
    sd::graph::DspBufferPool::destroyAll();
  }
}

void clearDynamicShapePlanCaches(sd::Pointer planHandle) {
  if (planHandle != nullptr) {
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    plan->clearShapeCaches();
  }
}

void clearAllDynamicShapePlanCachesForce(sd::Pointer planHandle) {
  if (planHandle != nullptr) {
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    plan->clearAllShapeCachesForce();
  }
}

int releaseGpuIntermediatesAfterOutputCopy(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->releaseGpuIntermediatesAfterOutputCopy();
}

int releaseGpuIntermediates(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  int freed = plan->releaseGpuIntermediates();

  // Trim the CUDA memory pool after freeing intermediates.
  // releaseGpuIntermediates routes frees through stream-ordered CUDA APIs.
  int deviceId = 0;
  cudaGetDevice(&deviceId);
  memory::CudaMemoryPool::getInstance().trimPool(deviceId);

  return freed;
}

// ─── Replay diagnostics (Phase 2) ──────────────────────────────────────────

unsigned long long getPlanReplaySignatureHash(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr || segIdx < 0) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  const auto& segments = plan->getSegments();
  if (segIdx >= static_cast<int>(segments.size())) return 0;
  return segments[segIdx].exec.replaySignatureHash;
}

int getPlanReplayUnitCount(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr || segIdx < 0) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  const auto& segments = plan->getSegments();
  if (segIdx >= static_cast<int>(segments.size())) return 0;
  return segments[segIdx].exec.replayUnitCount;
}

int getSegmentExecutionCount(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr || segIdx < 0) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  const auto& segments = plan->getSegments();
  if (segIdx >= static_cast<int>(segments.size())) return -1;
  return segments[segIdx].exec.executionCount;
}

int getPlanSegmentCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return static_cast<int>(plan->getSegments().size());
}

// isPlanCompilationSealed / getPlanMidExecutionCompileCount / resetPlanMidExecutionCompileCount
// live in legacy/impl/NativeOps_dsp_shared.cpp so they are shared between CPU and CUDA builds.

// ─── Plan introspection ──────────────────────────────────────────────────────

int getPlanNumExternalInputs(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumExternalInputs();
}

const char* getPlanExternalInputName(sd::Pointer planHandle, int index) {
  if (planHandle == nullptr) return nullptr;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  if (index < 0 || index >= plan->getNumExternalInputs()) return nullptr;
  const std::string& name = plan->getExternalInputName(index);
  return name.empty() ? nullptr : name.c_str();
}

int getPlanGraphExecutionMode(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return static_cast<int>(
      reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getGraphExecutionMode());
}

int getPlanNumRequestedOutputs(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumRequestedOutputs();
}

int getPlanNumSlots(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumSlots();
}

// ─── CUDA Graph control ─────────────────────────────────────────────────────

void setPlanCudaGraphsEnabled(sd::Pointer planHandle, bool enabled) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setCudaGraphsEnabled(enabled);
  }
}

void setPlanJitMode(sd::Pointer planHandle, int mode) {
  if (planHandle != nullptr) {
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    if (mode == 3) {
      plan->setJitMode(sd::graph::JitMode::GRAPH_ONLY);
      plan->setRuntimeCompilationAllowed(false);
      return;
    }
    sd::graph::JitMode jitMode;
    switch (mode) {
      case 1: jitMode = sd::graph::JitMode::JIT_ONLY; break;
      case 2: jitMode = sd::graph::JitMode::GRAPH_PLUS_JIT; break;
      default: jitMode = sd::graph::JitMode::GRAPH_ONLY; break;
    }
    plan->setJitMode(jitMode);
  }
}

void setPlanRuntimeCompilationAllowed(sd::Pointer planHandle, bool allowed) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setRuntimeCompilationAllowed(allowed);
  }
}

void setPlanRuntimeArtifactDirectory(sd::Pointer planHandle, const char* directory) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setRuntimeArtifactDirectory(
        directory == nullptr ? std::string() : std::string(directory));
  }
}

void setPlanArtifactOutputDirectory(sd::Pointer planHandle, const char* directory) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setArtifactOutputDirectory(
        directory == nullptr ? std::string() : std::string(directory));
  }
}

void setPlanMinCaptureSegmentSize(sd::Pointer planHandle, int minSize) {
  // Segment sizes are now auto-discovered from graph structure; this is a no-op.
}

void setPlanMaxCaptureSegmentSize(sd::Pointer planHandle, int maxSize) {
  // Segment sizes are now auto-discovered from graph structure; this is a no-op.
}

void setPlanShapesFrozen(sd::Pointer planHandle, bool frozen) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setShapesFrozen(frozen);
  }
}

void setPlanShapeOnlyMode(sd::Pointer planHandle, bool enabled) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setShapeOnlyMode(enabled);
  }
}

void setPlanExecutionTimingEnabled(sd::Pointer planHandle, bool enabled) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setExecutionTimingEnabled(enabled);
  }
}

void setPlanTraceEnabled(sd::Pointer planHandle, bool enabled) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setTraceEnabled(enabled);
  }
}

void setPlanExplicitPlacement(sd::Pointer planHandle, bool pinned) {
  if (planHandle != nullptr) {
    reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setExplicitPlacement(pinned);
  }
}

void setPlanOutputSlotMaxSizes(sd::Pointer planHandle, sd::LongType numSlots,
                                 const int* slotIndices, const sd::LongType* maxSizes) {
  if (planHandle == nullptr || numSlots <= 0 || slotIndices == nullptr || maxSizes == nullptr) return;
  reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->setOutputSlotMaxSizes(slotIndices, maxSizes, static_cast<int>(numSlots));
}

int getPlanNumSegments(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return static_cast<int>(
      reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegments().size());
}

int getPlanNumCapturedGraphSegments(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumCapturedGraphSegments();
}

int getPlanTotalGraphReplays(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getTotalGraphReplays();
}

bool validatePlanCapturedGraph(sd::Pointer planHandle) {
  if (planHandle == nullptr) return true;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->validateCapturedGraph(-1);
}

int getPlanNumHostOnlyOps(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  auto hostOnly = reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getHostOnlyOps();
  return static_cast<int>(hostOnly.size());
}

const char* getPlanHostOnlyOpNames(sd::Pointer planHandle) {
  static thread_local std::string result;
  result.clear();
  if (planHandle == nullptr) return result.c_str();

  auto hostOnly = reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getHostOnlyOps();
  for (size_t i = 0; i < hostOnly.size(); i++) {
    if (i > 0) result += "|";
    result += hostOnly[i].opName;
  }
  return result.c_str();
}

// Helper: extract native CudaGraphHandle from a replayHandle (returns nullptr if not CUDA)
static sd::cuda::CudaGraphHandle* getNativeCudaGraph(const GraphSegment& seg) {
  if (!seg.exec.replayHandle || !seg.exec.replayHandle->isReady()) return nullptr;
  auto* cudaReplay = dynamic_cast<CudaGraphReplayHandle*>(seg.exec.replayHandle.get());
  if (!cudaReplay) return nullptr;
  auto* nativeHandle = cudaReplay->getNativeHandle();
  return nativeHandle;
}

void printPlanCapturedGraphDebug(sd::Pointer planHandle) {
  if (planHandle == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  plan->printCaptureAudit();

  // Also print graph contents for each cached segment
  for (const auto& seg : plan->getSegments()) {
    auto* nativeGraph = getNativeCudaGraph(seg);
    if (nativeGraph) {
      nativeGraph->printGraphContents();
    }
  }
}

const char* getPlanCaptureStats(sd::Pointer planHandle) {
  static thread_local char buf[1024];
  if (planHandle == nullptr) {
    snprintf(buf, sizeof(buf), "null");
    return buf;
  }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  const auto& segs = plan->getSegments();

  int captured = 0, oomRetrying = 0, permFailed = 0, nonCapt = 0;
  int captSlots = 0, oomSlots = 0, permSlots = 0, nonCaptSlots = 0;
  int maxOomRetries = 0;

  for (const auto& seg : segs) {
    int segSlots = seg.def.endSlot - seg.def.startSlot + 1;
    if (!seg.def.isCapturable) {
      nonCapt++;
      nonCaptSlots += segSlots;
    } else if (seg.exec.replayHandle && seg.exec.replayHandle->isReady()) {
      captured++;
      captSlots += segSlots;
    } else if (seg.exec.compilationFailed) {
      permFailed++;
      permSlots += segSlots;
    } else if (seg.exec.captureOomRetries > 0) {
      oomRetrying++;
      oomSlots += segSlots;
      if (seg.exec.captureOomRetries > maxOomRetries) maxOomRetries = seg.exec.captureOomRetries;
    }
  }

  // Get GPU memory info
  size_t gpuFree = 0, gpuTotal = 0;
  cudaMemGetInfo(&gpuFree, &gpuTotal);

  // Get pool stats
  size_t poolUsed = 0, poolReserved = 0;
  int devId = sd::AffinityManager::currentDeviceId();
  sd::memory::CudaMemoryPool::getInstance().getStats(devId, poolUsed, poolReserved);

  snprintf(buf, sizeof(buf),
           "captured=%d(%dslots)|oomRetrying=%d(%dslots,maxRetry=%d)|permFailed=%d(%dslots)|nonCapt=%d(%dslots)|total=%d"
           "|gpuFree=%zuMB|poolUsed=%zuMB|poolRes=%zuMB|hostWaits=%llu"
           "|reboundCopies=%llu|reboundCopyBytes=%llu|reboundWritebacks=%llu|reboundWritebackBytes=%llu"
           "|stateCopies=%llu|stateCopyBytes=%llu|stateWritebacks=%llu|stateWritebackBytes=%llu"
           "|rngHostSyncs=%llu",
           captured, captSlots, oomRetrying, oomSlots, maxOomRetries,
           permFailed, permSlots, nonCapt, nonCaptSlots,
           static_cast<int>(segs.size()),
           gpuFree / (1024*1024), poolUsed / (1024*1024), poolReserved / (1024*1024),
           static_cast<unsigned long long>(plan->getHostWaitCount()),
           static_cast<unsigned long long>(plan->getReboundCopyCount()),
           static_cast<unsigned long long>(plan->getReboundCopyBytes()),
           static_cast<unsigned long long>(plan->getReboundWritebackCount()),
           static_cast<unsigned long long>(plan->getReboundWritebackBytes()),
           static_cast<unsigned long long>(plan->getStateCopyCount()),
           static_cast<unsigned long long>(plan->getStateCopyBytes()),
           static_cast<unsigned long long>(plan->getStateWritebackCount()),
           static_cast<unsigned long long>(plan->getStateWritebackBytes()),
           // Process-wide device->host random-state read-backs (RandomGeneratorDeviceState.h):
           // eager ops after a replay must not add any.
           static_cast<unsigned long long>(sd::graph::randomStateHostSyncCount()));
  return buf;
}

// =============================================================================
// Per-Segment Replay State (CUDA backend)
// =============================================================================

int getPlanSegmentReplayState(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return -1;
  auto& seg = segs[segmentIdx];
  // Composite capture uses merged/composite replay handles instead of the
  // monolithic replayHandle (which is an EMPTY sentinel for workspace only).
  // Report READY when any composite handle is ready.
  if (plan->hasCompositeHandles(seg)) {
    return static_cast<int>(sd::graph::ReplayState::READY);
  }
  if (!seg.exec.replayHandle) return -1;
  return static_cast<int>(seg.exec.replayHandle->getState());
}

int getPlanSegmentReplayCount(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return 0;
  auto& seg = segs[segmentIdx];
  // Aggregate replay counts from composite handles (merged + per-island).
  // Composite capture stores graphs in mergedReplayHandles/compositeReplayHandles,
  // NOT in the monolithic replayHandle (which is an EMPTY sentinel).
  auto& sched = seg.exec.compositeReplaySchedule;
  int compositeReplays = 0;
  for (auto& h : sched.mergedReplayHandles) {
    if (h != nullptr && h->isReady()) {
      compositeReplays += h->getStatistics().replayCount;
    }
  }
  for (auto& h : sched.compositeReplayHandles) {
    if (h != nullptr && h->isReady()) {
      compositeReplays += h->getStatistics().replayCount;
    }
  }
  if (compositeReplays > 0) return compositeReplays;
  // Fallback to monolithic handle
  if (!seg.exec.replayHandle) return 0;
  return seg.exec.replayHandle->getStatistics().replayCount;
}

const char* getPlanSegmentBackendName(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return "";
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return "";
  auto& seg = segs[segmentIdx];
  // Use compiledByBackend first — it's set for both composite and monolithic paths
  if (!seg.exec.compiledByBackend.empty()) return seg.exec.compiledByBackend.c_str();
  if (!seg.exec.replayHandle) return "";
  return seg.exec.replayHandle->backendName();
}

const char* getPlanSegmentStatisticsJson(sd::Pointer planHandle, int segmentIdx) {
  static thread_local char buf[1024];
  if (planHandle == nullptr) { buf[0] = '\0'; return buf; }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) { buf[0] = '\0'; return buf; }
  auto& seg = segs[segmentIdx];
  int numOps = seg.def.endSlot - seg.def.startSlot + 1;
  // Composite-aware: prefer compiledByBackend, aggregate composite replay counts
  const char* backend = !seg.exec.compiledByBackend.empty()
      ? seg.exec.compiledByBackend.c_str()
      : (seg.exec.replayHandle ? seg.exec.replayHandle->backendName() : "");
  int replayCount = 0;
  int replayState = -1;
  int mergedGroups = static_cast<int>(seg.exec.compositeReplaySchedule.mergedReplayHandles.size());
  int compositeIslands = 0;
  // Check composite handles first
  bool hasComposite = plan->hasCompositeHandles(seg);
  if (hasComposite) {
    replayState = static_cast<int>(sd::graph::ReplayState::READY);
    for (auto& h : seg.exec.compositeReplaySchedule.mergedReplayHandles) {
      if (h && h->isReady()) replayCount += h->getStatistics().replayCount;
    }
    for (auto& h : seg.exec.compositeReplaySchedule.compositeReplayHandles) {
      if (h && h->isReady()) { replayCount += h->getStatistics().replayCount; compositeIslands++; }
    }
  } else if (seg.exec.replayHandle) {
    replayCount = seg.exec.replayHandle->getStatistics().replayCount;
    replayState = static_cast<int>(seg.exec.replayHandle->getState());
  }
  const auto& rs = seg.exec.replayStability;
  snprintf(buf, sizeof(buf),
           "{\"numOperations\":%d,\"startSlot\":%d,\"endSlot\":%d,\"replayCount\":%d,\"replayState\":%d,"
           "\"backendName\":\"%s\",\"executionCount\":%d,"
           "\"capturable\":%s,\"compilationFailed\":%s,\"compiledByBackend\":\"%s\","
           "\"mergedGroups\":%d,\"compositeIslands\":%d,"
           "\"stabValid\":%d,\"extAddrsStable\":%d,\"createValuesStable\":%d,"
           "\"shapeKeyStable\":%d,\"hasValueShapeInputs\":%d,\"gapSlotCount\":%d,"
           "\"isStable\":%d,\"needsArgRefresh\":%d}",
           numOps, seg.def.startSlot, seg.def.endSlot, replayCount, replayState, backend, seg.exec.executionCount,
           seg.def.isCapturable ? "true" : "false",
           seg.exec.compilationFailed ? "true" : "false",
           seg.exec.compiledByBackend.c_str(),
           mergedGroups, compositeIslands,
           rs.valid() ? 1 : 0, rs.extAddrsStable() ? 1 : 0, rs.createValuesStable() ? 1 : 0,
           rs.shapeKeyStable() ? 1 : 0, rs.hasValueShapeInputs() ? 1 : 0, rs.gapSlotCount(),
           rs.isStable() ? 1 : 0, seg.exec.needsArgRefresh() ? 1 : 0);
  return buf;
}

int getPlanSegmentExecutionCount(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return 0;
  return segs[segmentIdx].exec.executionCount;
}

int getPlanSegmentExecutionPhase(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return -1;
  return segs[segmentIdx].exec.getExecutionPhaseCode();
}

int getPlanPhase(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return plan->getPlanPhaseCode();
}

int getPlanPointersStable(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return plan->arePointersStable() ? 1 : 0;
}

int getPlanFrozenExecutionCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  if (!plan->isShapesFrozen()) return -1;
  // Return the executeCount_ which tracks executions since shapes were frozen
  // (exposed indirectly via the segments — but we need a direct accessor)
  // Use the plan phase to infer: frozenExecCount is internal, but we can
  // iterate segments to count. For simplicity, return the total graph replays
  // as a proxy — or better, just expose via getPlanPhaseCode context.
  // Actually we have postFreezeExecCount_ but no getter yet — use segments.
  auto& segs = plan->getSegments();
  int maxExecCount = 0;
  for (auto& seg : segs) {
    if (seg.exec.executionCount > maxExecCount)
      maxExecCount = seg.exec.executionCount;
  }
  return maxExecCount;
}

int getPlanSlotState(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return plan->getSlotStateCode(slotIdx);
}

const char* getPlanSlotOpName(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return "";
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  if (slotIdx < 0 || slotIdx >= plan->getNumSlots()) return "";
  return plan->getSlots()[slotIdx].ident.opName.c_str();
}

int getPlanSlotFlags(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  if (slotIdx < 0 || slotIdx >= plan->getNumSlots()) return -1;
  auto& slot = plan->getSlots()[slotIdx];
  int flags = 0;
  if (slot.isViewCapableOp())                    flags |= (1 << 0);
  if (slot.isDataDependent())                    flags |= (1 << 1);
  if (slot.flags.outputShapeDependsOnInputValues) flags |= (1 << 2);
  if (slot.isIdentityOp())                       flags |= (1 << 3);
  if (slot.flags.inPlaceFused)                  flags |= (1 << 4);
  if (slot.fusedChain.isFusedChainHead)              flags |= (1 << 5);
  if (slot.fusedChain.isFusedChainTail)              flags |= (1 << 6);
  if (slot.needsZeroedOutput())                  flags |= (1 << 7);
  if (slot.flags.needsIntLongSync)              flags |= (1 << 8);
  if (slot.shapeCache.shapeStatic)                   flags |= (1 << 9);
  if (slot.slotPhase.isSealed() && slot.slotPhase.isConstant) flags |= (1 << 10);
  return flags;
}

int getPlanSlotTargetDevice(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -2;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSlotTargetDevice(slotIdx);
}

int getPlanSegmentTargetDevice(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return -2;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentTargetDevice(segmentIdx);
}

int getPlanSlotIOCounts(sd::Pointer planHandle, int slotIdx,
                         int* numInputsOut, int* numOutputsOut) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  if (slotIdx < 0 || slotIdx >= plan->getNumSlots()) return -1;
  auto& slot = plan->getSlots()[slotIdx];
  if (numInputsOut) *numInputsOut = slot.wiring.numInputs;
  if (numOutputsOut) *numOutputsOut = slot.wiring.numOutputs;
  return 0;
}

bool isPlanSegmentCapturable(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return false;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return false;
  return segs[segmentIdx].def.isCapturable;
}

bool isPlanSegmentCaptureFailed(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return false;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return false;
  return segs[segmentIdx].exec.compilationFailed;
}

// =============================================================================
// Per-Segment Pointer Tracking (CUDA backend)
// =============================================================================

const char* getPlanSegmentTrackedPointers(sd::Pointer planHandle, int segmentIdx) {
  static thread_local std::string result;
  if (planHandle == nullptr) { result = "[]"; return result.c_str(); }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) { result = "[]"; return result.c_str(); }
  auto& seg = segs[segmentIdx];
  if (!seg.exec.replayHandle) { result = "[]"; return result.c_str(); }

  auto& addrs = seg.exec.replayHandle->getCapturedExternalAddresses();
  std::ostringstream ss;
  ss << "[";
  for (size_t i = 0; i < addrs.size(); ++i) {
    if (i > 0) ss << ",";
    ss << "{\"inputIdx\":" << i
       << ",\"capturedAddr\":\"0x" << std::hex << addrs[i] << std::dec << "\""
       << ",\"match\":true}";
  }
  ss << "]";
  result = ss.str();
  return result.c_str();
}

int getPlanSegmentNumCaptureBuffers(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return 0;
  auto& seg = segs[segmentIdx];
  if (!seg.exec.replayHandle) return 0;
  return 0;
}

const char* getPlanSegmentCaptureBuffersJson(sd::Pointer planHandle, int segmentIdx) {
  static thread_local std::string result;
  if (planHandle == nullptr) { result = "[]"; return result.c_str(); }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) { result = "[]"; return result.c_str(); }
  auto& seg = segs[segmentIdx];
  if (!seg.exec.replayHandle) { result = "[]"; return result.c_str(); }

  result = "[]";
  return result.c_str();
}

int getPlanSegmentNumHostPointers(sd::Pointer planHandle, int segmentIdx) {
  if (planHandle == nullptr) return 0;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segmentIdx < 0 || segmentIdx >= static_cast<int>(segs.size())) return 0;
  auto& seg = segs[segmentIdx];
  // Aggregate host ptrs from composite handles
  int total = 0;
  for (auto& h : seg.exec.compositeReplaySchedule.mergedReplayHandles) {
    if (h) total += static_cast<int>(h->getCapturedHostPtrs().size());
  }
  for (auto& h : seg.exec.compositeReplaySchedule.compositeReplayHandles) {
    if (h) total += static_cast<int>(h->getCapturedHostPtrs().size());
  }
  if (total > 0) return total;
  // Fallback to monolithic handle
  if (!seg.exec.replayHandle) return 0;
  return static_cast<int>(seg.exec.replayHandle->getCapturedHostPtrs().size());
}

// =============================================================================
// Replay Cache Management (CUDA backend)
// =============================================================================

bool isReplayCacheEnabled() {
  return sd::graph::ReplayCacheManager::getInstance().isEnabled();
}

int getReplayCacheHits() {
  return sd::graph::ReplayCacheManager::getInstance().getCacheHits();
}

int getReplayCacheMisses() {
  return sd::graph::ReplayCacheManager::getInstance().getCacheMisses();
}

void clearReplayCache() {
  sd::graph::ReplayCacheManager::getInstance().clearAll();
}

const char* getReplayCacheDir() {
  static thread_local std::string dir;
  dir = sd::graph::ReplayCacheManager::getInstance().getCacheDir();
  return dir.c_str();
}

const char* getReplayCacheDeviceStatsJson() {
  static thread_local std::string result;
  result = sd::graph::ReplayCacheManager::getInstance().getDeviceCacheStatsJson();
  return result.c_str();
}

int getReplayCacheDeviceEntryCount(int deviceType, int deviceIndex) {
  using namespace sd::graph;
  auto key = ReplayCacheDeviceKey::fromDeviceManager(
      static_cast<sd::modelparallel::DeviceType>(deviceType), deviceIndex);
  return ReplayCacheManager::getInstance().getDeviceCacheEntryCount(key);
}

void clearReplayCacheForDevice(int deviceType, int deviceIndex) {
  using namespace sd::graph;
  auto key = ReplayCacheDeviceKey::fromDeviceManager(
      static_cast<sd::modelparallel::DeviceType>(deviceType), deviceIndex);
  ReplayCacheManager::getInstance().clearDevice(key);
}

bool migrateReplayCache(int fromType, int fromIdx, int toType, int toIdx) {
  using namespace sd::graph;
  auto from = ReplayCacheDeviceKey::fromDeviceManager(
      static_cast<sd::modelparallel::DeviceType>(fromType), fromIdx);
  auto to = ReplayCacheDeviceKey::fromDeviceManager(
      static_cast<sd::modelparallel::DeviceType>(toType), toIdx);
  return ReplayCacheManager::getInstance().migrateDeviceCache(from, to);
}

int pruneStaleReplayCacheDevices() {
  return sd::graph::ReplayCacheManager::getInstance().pruneStaleDevices();
}

int loadReplayCacheForDevice(sd::Pointer planHandle, int deviceType, int deviceIndex) {
  using namespace sd::graph;
  auto key = ReplayCacheDeviceKey::fromDeviceManager(
      static_cast<sd::modelparallel::DeviceType>(deviceType), deviceIndex);
  return ReplayCacheManager::getInstance().loadAllForDevice(key);
}

const char* getReplayCachedDevicesJson() {
  static thread_local std::string result;
  result = sd::graph::ReplayCacheManager::getInstance().getCachedDevicesJson();
  return result.c_str();
}

// =============================================================================
// Backend Plan Management (CUDA backend)
// =============================================================================

// The native CUDA executor first, then the plan's resolved graph-backend
// candidates in cascade order (mode- and priority-dependent, read from the plan).
const char* getPlanAvailableBackends(sd::Pointer planHandle) {
  static thread_local std::string result;
  std::ostringstream json;
  json << "[{\"name\":\"CUDA\",\"type\":\"GPU\",\"available\":true,\"priority\":0,\"requiresCompleteLowering\":false}";
  if (planHandle != nullptr) {
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    const auto& candidates = plan->getGraphBackendCandidates();
    // Whether the candidate's planning policy under the plan's execution mode requires complete lowering: a
    // range it admits none of then fails the plan instead of running native. Every backend decides it from the
    // request's execution mode alone.
    GraphBackendRequest modeRequest{};
    modeRequest.executionMode = plan->getGraphExecutionMode();
    for (size_t i = 0; i < candidates.size(); ++i) {
      json << ",{\"name\":\"" << candidates[i]->name() << "\",\"type\":\"GPU\",\"available\":"
           << (candidates[i]->isAvailable() ? "true" : "false") << ",\"priority\":" << (i + 1)
           << ",\"requiresCompleteLowering\":"
           << (candidates[i]->planningPolicy(modeRequest).requiresCompleteLowering ? "true" : "false") << '}';
    }
  }
  json << ']';
  result = json.str();
  return result.c_str();
}

const char* getPlanSegmentCompiledBackend(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return "";
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segIdx < 0 || segIdx >= static_cast<int>(segs.size())) return "";
  static thread_local std::string result;
  result = segs[segIdx].exec.compiledByBackend;
  return result.c_str();
}

const char* getPlanSegmentCompilationAudit(sd::Pointer planHandle, int segIdx) {
  static thread_local std::string result;
  if (planHandle == nullptr) { result = "{}"; return result.c_str(); }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  auto& segs = plan->getSegments();
  if (segIdx < 0 || segIdx >= static_cast<int>(segs.size())) { result = "{}"; return result.c_str(); }
  // Query the GPU backend for compilation audit if available
  result = plan->getSegmentCompilationAudit(segIdx);
  return result.c_str();
}

void invalidatePlanSegmentCache(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  plan->invalidateSegmentCache(segIdx, "jni_segment_cache_invalidation");
}

void invalidatePlanBackendCaches(sd::Pointer planHandle, const char* backendName) {
  if (planHandle == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  std::string name = backendName ? backendName : "";
  plan->invalidateBackendCaches(name, "jni_backend_cache_invalidation");
}

const char* getPlanBackendCacheStats(sd::Pointer planHandle) {
  static thread_local std::string result;
  if (planHandle == nullptr) { result = "{}"; return result.c_str(); }
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);

  std::map<std::string, int> backendCounts;
  for (const auto& seg : plan->getSegments()) {
    if (!seg.exec.compiledByBackend.empty()) {
      backendCounts[seg.exec.compiledByBackend]++;
    }
  }

  std::ostringstream ss;
  ss << "{\"backends\":[";
  bool first = true;
  for (const auto& entry : backendCounts) {
    if (!first) ss << ",";
    first = false;
    ss << "{\"name\":\"" << entry.first << "\",\"compiledSegments\":" << entry.second << "}";
  }
  ss << "]}";
  result = ss.str();
  return result.c_str();
}

void setPlanSegmentBackendOverride(sd::Pointer planHandle, int segIdx, const char* backendName) {
  if (planHandle == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  try {
    plan->setSegmentBackendOverride(segIdx, backendName ? backendName : "",
                                    "jni_segment_backend_override");
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
  }
}

void setPlanBackendPriority(sd::Pointer planHandle, const char* priorityList) {
  if (planHandle == nullptr || priorityList == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  // Parse comma-separated priority list
  std::string list(priorityList);
  std::vector<std::string> priority;
  std::istringstream iss(list);
  std::string token;
  while (std::getline(iss, token, ',')) {
    // Trim whitespace
    size_t start = token.find_first_not_of(" \t");
    size_t end = token.find_last_not_of(" \t");
    if (start != std::string::npos) {
      priority.push_back(token.substr(start, end - start + 1));
    }
  }
  try {
    plan->setBackendPriority(priority);
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
  }
}

// ─── CUDA Graph Visualization (PyTorch-style) ──────────────────────────────────

bool exportPlanCudaGraphChromeTrace(sd::Pointer planHandle, const char* outputPath) {
  if (planHandle == nullptr || outputPath == nullptr) return false;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);

  // Export each captured segment's graph as a combined trace
  std::ofstream file(outputPath);
  if (!file.is_open()) {
    DSP_DIAG(COMPILE, "exportPlanCudaGraphChromeTrace: failed to open file: %s", outputPath);
    return false;
  }

  file << "{\n  \"traceEvents\": [\n";
  bool first = true;
  int segmentIdx = 0;

  for (const auto& seg : plan->getSegments()) {
    auto* nativeGraph = getNativeCudaGraph(seg);
    if (nativeGraph) {
      // Get the Chrome trace JSON for this segment
      std::string traceJson = nativeGraph->getChromeTraceJson();
      // Parse out the traceEvents array and add segment prefix
      // For simplicity, we'll just include the whole trace with segment metadata
      if (!first) file << ",\n";
      first = false;

      // Add segment metadata
      file << "    {\"name\": \"segment_" << segmentIdx << "\", \"ph\": \"M\", \"pid\": 0, "
           << "\"tid\": 0, \"ts\": 0, \"args\": {\"startSlot\": " << seg.def.startSlot
           << ", \"endSlot\": " << seg.def.endSlot << "}},\n";

      // Extract trace events from the segment's JSON (simplified - just use debug dump)
    }
    segmentIdx++;
  }

  file << "  ]\n}\n";
  file.close();
  DSP_DIAG(SEGMENT, "exportPlanCudaGraphChromeTrace: exported to %s", outputPath);
  return true;
}

bool exportPlanCudaGraphHtml(sd::Pointer planHandle, const char* outputPath) {
  if (planHandle == nullptr || outputPath == nullptr) return false;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);

  // Export the first captured segment's HTML (or combine all)
  for (const auto& seg : plan->getSegments()) {
    auto* nativeGraph = getNativeCudaGraph(seg);
    if (nativeGraph) {
      return nativeGraph->exportToHtml(std::string(outputPath));
    }
  }
  return false;
}

bool debugDumpPlanCudaGraph(sd::Pointer planHandle, const char* outputPath) {
  if (planHandle == nullptr || outputPath == nullptr) return false;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);

  bool success = false;
  int segmentIdx = 0;

  for (const auto& seg : plan->getSegments()) {
    auto* nativeGraph = getNativeCudaGraph(seg);
    if (nativeGraph) {
      std::string basePath = std::string(outputPath) + "_seg" + std::to_string(segmentIdx);
      if (nativeGraph->debugDump(basePath)) {
        success = true;
      }
    }
    segmentIdx++;
  }

  if (!success) {
    DSP_DIAG(SEGMENT, "debugDumpPlanCudaGraph: no captured graphs to dump");
  }
  return success;
}

const char* getPlanCudaGraphChromeTraceJson(sd::Pointer planHandle) {
  static thread_local std::string result;
  result.clear();

  if (planHandle == nullptr) return "";
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);

  // Combine all segment traces into one JSON
  result = "{\n  \"traceEvents\": [\n";
  bool first = true;
  int segmentIdx = 0;

  for (const auto& seg : plan->getSegments()) {
    auto* nativeGraph = getNativeCudaGraph(seg);
    if (nativeGraph) {
      std::string segJson = nativeGraph->getChromeTraceJson();
      if (!segJson.empty() && segJson != "{}") {
        if (!first) result += ",\n";
        first = false;
        result += "    {\"name\": \"segment_" + std::to_string(segmentIdx) + "\", "
                  "\"ph\": \"M\", \"pid\": 0, \"tid\": 0, \"ts\": 0},\n";
        // Add segment's trace events (simplified)
      }
    }
    segmentIdx++;
  }

  result += "  ]\n}\n";
  return result.c_str();
}

void clearPlanCudaGraphTimeline(sd::Pointer planHandle) {
  if (planHandle == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);

  for (const auto& seg : plan->getSegments()) {
    auto* nativeGraph = getNativeCudaGraph(seg);
    if (nativeGraph) {
      nativeGraph->clearExecutionTimeline();
    }
  }
}

// =============================================================================
// NCCL Collective Communication Operations
// =============================================================================

#ifdef HAVE_NCCL
#include <nccl.h>

static ncclDataType_t toNcclDataType(int dt) {
    switch (dt) {
        case 1:  return ncclFloat16;   // HALF
        case 5:  return ncclFloat32;   // FLOAT
        case 7:  return ncclFloat64;   // DOUBLE
        case 3:  return ncclInt32;     // INT32
        case 9:  return ncclInt64;     // INT64
        case 2:  return ncclInt8;      // INT8
        case 6:  return ncclUint8;     // UINT8
#if NCCL_VERSION_CODE >= 21000
        case 16: return ncclBfloat16;  // BFLOAT16
#endif
        default:
            DSP_DIAG(FALLBACK, "NCCL: unsupported data type %d, falling back to float", dt);
            return ncclFloat32;
    }
}

static ncclRedOp_t toNcclReduceOp(int op) {
    switch (op) {
        case 0:  return ncclSum;
        case 1:  return ncclProd;
        case 2:  return ncclMax;
        case 3:  return ncclMin;
#if NCCL_VERSION_CODE >= 21000
        case 4:  return ncclAvg;
#endif
        default: return ncclSum;
    }
}
#endif // HAVE_NCCL

sd::Pointer ncclCommInit(int numRanks, int rankId, int deviceId) {
#ifdef HAVE_NCCL
    ncclComm_t comm;
    ncclUniqueId id;

    // For single-process multi-GPU, rank 0 generates the ID
    // and all ranks use it. In this simple case, we generate + init all at once.
    ncclResult_t res = ncclCommInitAll(&comm, 1, &deviceId);
    if (res != ncclSuccess) {
        DSP_DIAG(BACKEND, "NCCL ncclCommInitAll failed: %s", ncclGetErrorString(res));
        return nullptr;
    }

    // For multi-GPU in single process, use ncclCommInitAll with all devices
    // For now, return single communicator
    auto* commPtr = new ncclComm_t(comm);
    return reinterpret_cast<sd::Pointer>(commPtr);
#else
    DSP_DIAG(BACKEND, "NCCL not available. Build with -DHELPERS_nccl=ON");
    return nullptr;
#endif
}

sd::Pointer ncclCommInitWithId(int numRanks, int rankId, sd::Pointer uniqueId) {
#ifdef HAVE_NCCL
    if (uniqueId == nullptr) {
        DSP_DIAG(BACKEND, "NCCL ncclCommInitWithId: uniqueId is null");
        return nullptr;
    }

    ncclComm_t comm;
    ncclUniqueId* id = reinterpret_cast<ncclUniqueId*>(uniqueId);
    ncclResult_t res = ncclCommInitRank(&comm, numRanks, *id, rankId);
    if (res != ncclSuccess) {
        DSP_DIAG(BACKEND, "NCCL ncclCommInitRank failed: %s", ncclGetErrorString(res));
        return nullptr;
    }

    auto* commPtr = new ncclComm_t(comm);
    return reinterpret_cast<sd::Pointer>(commPtr);
#else
    DSP_DIAG(BACKEND, "NCCL not available. Build with -DHELPERS_nccl=ON");
    return nullptr;
#endif
}

sd::Pointer ncclGetUniqueId() {
#ifdef HAVE_NCCL
    auto* id = new ncclUniqueId();
    ncclResult_t res = ncclGetUniqueId(id);
    if (res != ncclSuccess) {
        DSP_DIAG(BACKEND, "NCCL ncclGetUniqueId failed: %s", ncclGetErrorString(res));
        delete id;
        return nullptr;
    }
    return reinterpret_cast<sd::Pointer>(id);
#else
    DSP_DIAG(BACKEND, "NCCL not available. Build with -DHELPERS_nccl=ON");
    return nullptr;
#endif
}

void ncclCommDestroy(sd::Pointer commHandle) {
#ifdef HAVE_NCCL
    if (commHandle == nullptr) return;
    auto* commPtr = reinterpret_cast<ncclComm_t*>(commHandle);
    ncclCommDestroy(*commPtr);
    delete commPtr;
#endif
}

int ncclDoAllReduce(sd::Pointer commHandle,
                    sd::Pointer sendBuf, sd::Pointer recvBuf,
                    sd::LongType numElements, int dataType,
                    int reduceOp, sd::Pointer stream) {
#ifdef HAVE_NCCL
    if (commHandle == nullptr) return -1;
    auto* commPtr = reinterpret_cast<ncclComm_t*>(commHandle);

    cudaStream_t cudaStr = (stream != nullptr)
        ? *reinterpret_cast<cudaStream_t*>(stream)
        : 0;

    ncclResult_t res = ncclAllReduce(
        sendBuf, recvBuf, numElements,
        toNcclDataType(dataType), toNcclReduceOp(reduceOp),
        *commPtr, cudaStr
    );

    if (res != ncclSuccess) {
        DSP_DIAG(BACKEND, "NCCL AllReduce failed: %s", ncclGetErrorString(res));
        return -1;
    }
    return 0;
#else
    DSP_DIAG(BACKEND, "NCCL not available. Build with -DHELPERS_nccl=ON");
    return -1;
#endif
}

int ncclDoAllGather(sd::Pointer commHandle,
                    sd::Pointer sendBuf, sd::Pointer recvBuf,
                    sd::LongType sendCount, int dataType,
                    sd::Pointer stream) {
#ifdef HAVE_NCCL
    if (commHandle == nullptr) return -1;
    auto* commPtr = reinterpret_cast<ncclComm_t*>(commHandle);

    cudaStream_t cudaStr = (stream != nullptr)
        ? *reinterpret_cast<cudaStream_t*>(stream)
        : 0;

    ncclResult_t res = ncclAllGather(
        sendBuf, recvBuf, sendCount,
        toNcclDataType(dataType),
        *commPtr, cudaStr
    );

    if (res != ncclSuccess) {
        DSP_DIAG(BACKEND, "NCCL AllGather failed: %s", ncclGetErrorString(res));
        return -1;
    }
    return 0;
#else
    DSP_DIAG(BACKEND, "NCCL not available. Build with -DHELPERS_nccl=ON");
    return -1;
#endif
}

int ncclDoReduceScatter(sd::Pointer commHandle,
                        sd::Pointer sendBuf, sd::Pointer recvBuf,
                        sd::LongType recvCount, int dataType,
                        int reduceOp, sd::Pointer stream) {
#ifdef HAVE_NCCL
    if (commHandle == nullptr) return -1;
    auto* commPtr = reinterpret_cast<ncclComm_t*>(commHandle);

    cudaStream_t cudaStr = (stream != nullptr)
        ? *reinterpret_cast<cudaStream_t*>(stream)
        : 0;

    ncclResult_t res = ncclReduceScatter(
        sendBuf, recvBuf, recvCount,
        toNcclDataType(dataType), toNcclReduceOp(reduceOp),
        *commPtr, cudaStr
    );

    if (res != ncclSuccess) {
        DSP_DIAG(BACKEND, "NCCL ReduceScatter failed: %s", ncclGetErrorString(res));
        return -1;
    }
    return 0;
#else
    DSP_DIAG(BACKEND, "NCCL not available. Build with -DHELPERS_nccl=ON");
    return -1;
#endif
}

int ncclDoSend(sd::Pointer commHandle,
               sd::Pointer sendBuf, sd::LongType numElements,
               int dataType, int peerRank, sd::Pointer stream) {
#ifdef HAVE_NCCL
    if (commHandle == nullptr) return -1;
    auto* commPtr = reinterpret_cast<ncclComm_t*>(commHandle);

    cudaStream_t cudaStr = (stream != nullptr)
        ? *reinterpret_cast<cudaStream_t*>(stream)
        : 0;

    ncclResult_t res = ncclSend(
        sendBuf, numElements,
        toNcclDataType(dataType), peerRank,
        *commPtr, cudaStr
    );

    if (res != ncclSuccess) {
        DSP_DIAG(BACKEND, "NCCL Send failed: %s", ncclGetErrorString(res));
        return -1;
    }
    return 0;
#else
    DSP_DIAG(BACKEND, "NCCL not available. Build with -DHELPERS_nccl=ON");
    return -1;
#endif
}

int ncclDoRecv(sd::Pointer commHandle,
               sd::Pointer recvBuf, sd::LongType numElements,
               int dataType, int peerRank, sd::Pointer stream) {
#ifdef HAVE_NCCL
    if (commHandle == nullptr) return -1;
    auto* commPtr = reinterpret_cast<ncclComm_t*>(commHandle);

    cudaStream_t cudaStr = (stream != nullptr)
        ? *reinterpret_cast<cudaStream_t*>(stream)
        : 0;

    ncclResult_t res = ncclRecv(
        recvBuf, numElements,
        toNcclDataType(dataType), peerRank,
        *commPtr, cudaStr
    );

    if (res != ncclSuccess) {
        DSP_DIAG(BACKEND, "NCCL Recv failed: %s", ncclGetErrorString(res));
        return -1;
    }
    return 0;
#else
    DSP_DIAG(BACKEND, "NCCL not available. Build with -DHELPERS_nccl=ON");
    return -1;
#endif
}

int ncclGroupStart() {
#ifdef HAVE_NCCL
    ncclResult_t res = ::ncclGroupStart();
    return (res == ncclSuccess) ? 0 : -1;
#else
    return -1;
#endif
}

int ncclGroupEnd() {
#ifdef HAVE_NCCL
    ncclResult_t res = ::ncclGroupEnd();
    return (res == ncclSuccess) ? 0 : -1;
#else
    return -1;
#endif
}

// =============================================================================
// Triton GPU Backend Counters
// =============================================================================

bool isTritonAvailable() {
#if HAVE_TRITON
    return sd::graph::TritonGraphBackend::getInstance().isAvailable();
#else
    return false;
#endif
}

sd::LongType getTritonKernelLaunchCount() {
#if HAVE_TRITON
    return sd::graph::TritonGraphBackend::getInstance().getTotalKernelLaunches();
#else
    return 0;
#endif
}

sd::LongType getTritonCacheHitCount() {
#if HAVE_TRITON
    return sd::graph::TritonGraphBackend::getInstance().getTotalCacheHits();
#else
    return 0;
#endif
}

void resetTritonCounters() {
#if HAVE_TRITON
    sd::graph::TritonGraphBackend::getInstance().resetCounters();
#endif
}

// Vulkan pipeline-cache compile counters: no Vulkan pipeline cache in the
// CUDA backend, reported as -1 (not applicable) so callers cannot mistake
// this backend for a Vulkan runtime that compiled nothing.
sd::LongType getVulkanPipelineCompileCount() { return -1; }
sd::LongType getVulkanSpirvCompileCount() { return -1; }
void resetVulkanPipelineCompileCount() {}
// No Vulkan pipeline cache in this backend: naming pipelines to retire is a caller error, never a silent 0.
int invalidateVulkanPipelinesNamed(const char*) {
  THROW_EXCEPTION("invalidateVulkanPipelinesNamed: this backend has no Vulkan pipeline cache");
}

// Triton CUmodule bytes resident on `deviceId` (what the residency LRU
// enforces the budget against); -1 without Triton.
sd::LongType getModuleResidencyBytes(int deviceId) {
#if HAVE_TRITON
  if (deviceId < 0 || deviceId >= sd::graph::TritonGraphBackend::kMaxTritonDevices) {
    return -1;
  }
  return static_cast<sd::LongType>(
      sd::graph::TritonGraphBackend::getInstance().getResidentModuleBytes(deviceId));
#else
  return -1;
#endif
}

// Bytes of the shared Triton CUmodules on `deviceId` that a live capture
// handle still references (unevictable); -1 without Triton.
sd::LongType getModuleResidencyPinnedBytes(int deviceId) {
#if HAVE_TRITON
  if (deviceId < 0 || deviceId >= sd::graph::TritonGraphBackend::kMaxTritonDevices) {
    return -1;
  }
  return static_cast<sd::LongType>(
      sd::graph::TritonGraphBackend::getInstance().getPinnedModuleBytes(deviceId));
#else
  return -1;
#endif
}

// The Triton LRU sweep with no module excluded (the load path excludes the
// module it just loaded); returns the device's resident bytes afterwards.
sd::LongType enforceModuleResidencyBudget(int deviceId) {
#if HAVE_TRITON
  if (deviceId < 0 || deviceId >= sd::graph::TritonGraphBackend::kMaxTritonDevices) {
    return -1;
  }
  auto& backend = sd::graph::TritonGraphBackend::getInstance();
  backend.evictIfOverBudget(deviceId, nullptr);
  return static_cast<sd::LongType>(backend.getResidentModuleBytes(deviceId));
#else
  return -1;
#endif
}

// Content hashes of the loaded shared Triton CUmodules on `deviceId`.
const char* getModuleResidencyKeys(int deviceId) {
#if HAVE_TRITON
  if (deviceId < 0 || deviceId >= sd::graph::TritonGraphBackend::kMaxTritonDevices) {
    return nullptr;
  }
  static thread_local std::string keys;
  keys = sd::graph::TritonGraphBackend::getInstance().getResidentModuleKeys(deviceId);
  return keys.c_str();
#else
  return nullptr;
#endif
}

void invalidateTritonCache() {
#if HAVE_TRITON
    sd::graph::TritonGraphBackend::getInstance().invalidateCache();
#endif
    // Clear any sticky CUDA errors left by failed kernel launches
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "invalidateTritonCache: pending CUDA error");
}

// ─── Triton cache bundle export/import ──────────────────────────────────────

#if HAVE_TRITON
// Defined in TritonCacheBundle.cpp
namespace sd::graph {
  int exportTritonCacheBundleImpl(const char* outputPath);
  int importTritonCacheBundleImpl(const char* bundlePath, bool validateArch);
  const char* inspectTritonCacheBundleImpl(const char* bundlePath);
}
#endif

int exportTritonCacheBundle(const char* outputPath) {
#if HAVE_TRITON
    return sd::graph::exportTritonCacheBundleImpl(outputPath);
#else
    return -1;
#endif
}

int importTritonCacheBundle(const char* bundlePath, bool validateArch) {
#if HAVE_TRITON
    return sd::graph::importTritonCacheBundleImpl(bundlePath, validateArch);
#else
    return -1;
#endif
}

const char* inspectTritonCacheBundle(const char* bundlePath) {
#if HAVE_TRITON
    return sd::graph::inspectTritonCacheBundleImpl(bundlePath);
#else
    static const char* err = "{\"error\": \"Triton not available\"}";
    return err;
#endif
}

// ─── DSP Diagnostics JNI bridge ──────────────────────────────────────────────

void dspDiagSetCategories(int mask) {
    sd::graph::DspDiagnostics::getInstance().setCategories(static_cast<uint32_t>(mask));
}

void dspDiagEnableCategories(int mask) {
    sd::graph::DspDiagnostics::getInstance().enableCategories(static_cast<uint32_t>(mask));
}

void dspDiagDisableCategories(int mask) {
    sd::graph::DspDiagnostics::getInstance().disableCategories(static_cast<uint32_t>(mask));
}

int dspDiagGetEnabledMask() {
    return static_cast<int>(sd::graph::DspDiagnostics::getInstance().getEnabledMask());
}

void dspDiagSetLevel(int level) {
    sd::graph::DspDiagnostics::getInstance().setLevel(
        static_cast<sd::graph::DspDiagLevel>(level));
}

int dspDiagGetLevel() {
    return static_cast<int>(sd::graph::DspDiagnostics::getInstance().getLevel());
}

void dspDiagSetJsonPath(const char* path) {
    if (path != nullptr) {
        sd::graph::DspDiagnostics::getInstance().setJsonPath(path);
    }
}

void dspDiagRecordJavaEvent(int category, int slotId, int segmentId,
                             const char* opName, sd::LongType timingUs,
                             const char* message) {
    if (sd::graph::DspDiagnostics::getInstance().isEnabled(static_cast<uint32_t>(category))) {
        sd::graph::DspDiagnostics::getInstance().recordEvent(
            static_cast<uint32_t>(category), slotId, segmentId, -1,
            opName, static_cast<int64_t>(timingUs), "%s", message != nullptr ? message : "");
    }
}

const char* dspDiagGetPlanReport() {
    thread_local std::string reportBuf;
    reportBuf = sd::graph::DspDiagnostics::getInstance().generatePlanReport();
    return reportBuf.c_str();
}

const char* dspDiagGetJsonReport() {
    thread_local std::string jsonBuf;
    jsonBuf = sd::graph::DspDiagnostics::getInstance().generateJsonReport();
    return jsonBuf.c_str();
}

void dspDiagClear() {
    sd::graph::DspDiagnostics::getInstance().clear();
}

// ─── Freeze config + segment summary ─────────────────────────────────────────

void setDspFreezeMergeSegments(bool enable) {
    sd::Environment::getInstance().setDspFreezeMergeSegments(enable);
}

void setDspFreezeRecompile(bool enable) {
    sd::Environment::getInstance().setDspFreezeRecompile(enable);
}

bool getDspFreezeMergeSegments() {
    return sd::Environment::getInstance().dspFreezeMergeSegments();
}

bool getDspFreezeRecompile() {
    return sd::Environment::getInstance().dspFreezeRecompile();
}

void setMtpMultiRowCommit(bool enable) {
    sd::Environment::getInstance().dsp().setMtpMultiRowCommit(enable);
}

bool getMtpMultiRowCommit() {
    return sd::Environment::getInstance().dsp().mtpMultiRowCommit();
}

const char* getPlanSegmentsSummaryJson(sd::Pointer planHandle) {
    static thread_local std::string result;
    if (planHandle == nullptr) { result = "[]"; return result.c_str(); }
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    auto& segs = plan->getSegments();
    auto* slots = plan->getSlots();

    std::string json = "[";
    for (int i = 0; i < (int)segs.size(); i++) {
        auto& seg = segs[i];
        int numOps = seg.def.endSlot - seg.def.startSlot + 1;
        // Count op types in this segment
        std::unordered_map<std::string, int> opCounts;
        if (slots != nullptr) {
            for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
                opCounts[slots[s].ident.opName]++;
            }
        }
        if (i > 0) json += ",";
        json += "{";
        json += "\"index\":" + std::to_string(i);
        json += ",\"planSegmentIdentity\":\"" + std::to_string(reinterpret_cast<std::uintptr_t>(&seg.exec)) + "\"";
        json += ",\"startSlot\":" + std::to_string(seg.def.startSlot);
        json += ",\"endSlot\":" + std::to_string(seg.def.endSlot);
        json += ",\"numOps\":" + std::to_string(numOps);
        json += ",\"executionCount\":" + std::to_string(seg.exec.executionCount);
        json += ",\"isCapturable\":" + std::string(seg.def.isCapturable ? "true" : "false");
        json += ",\"compilationFailed\":" + std::string(seg.exec.compilationFailed ? "true" : "false");
        json += ",\"hasReplayHandle\":" + std::string(seg.exec.replayHandle ? "true" : "false");
        json += ",\"shapeKey\":" + std::to_string(seg.def.shapeKeyState.compiledShapeKey);
        json += ",\"shapeKeyStatus\":\"" + std::string(seg.def.shapeKeyState.statusName()) + "\"";
        json += sd::kernelspec::segmentAdmissionIdentityJson(seg.resolvedGraphBackend,
                                                             plan->makeSegmentGraphBackendRequest(seg), slots,
                                                             seg.def.startSlot, seg.def.endSlot);
        // Op histogram
        json += ",\"ops\":{";
        bool first = true;
        for (auto& kv : opCounts) {
            if (!first) json += ",";
            json += "\"" + kv.first + "\":" + std::to_string(kv.second);
            first = false;
        }
        json += "}";
        json += "}";
    }
    json += "]";
    result = json;
    return result.c_str();
}

// ─── Output validation ──────────────────────────────────────────────────────

int dspValidateOutputs(sd::Pointer planHandle, int* flagsOut) {
    if (planHandle == nullptr || flagsOut == nullptr) return -1;
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    int numOutputs = plan->getNumRequestedOutputs();
    if (numOutputs <= 0) return 0;

    auto* def = plan->getPlanDefinition();
    if (def == nullptr) return -1;
    auto* outputSlots = plan->getOutputSlots();
    if (outputSlots == nullptr) return -1;

    // Validation runs between executes, when an output slot can hold the caller's
    // input (an identity output) or a plan view over it, and the caller may have
    // freed that storage. Such an output is the caller's data: it is reported OK
    // without being read. An empty slot is still NULL.
    std::vector<NDArray*> outputs(numOutputs, nullptr);
    std::vector<uint8_t> callerOwned(numOutputs, 0);
    for (int i = 0; i < numOutputs; i++) {
        int slotIdx = def->requestedOutputSlotIndices()[i];
        if (slotIdx < 0 || slotIdx >= plan->getTotalOutputSlots() || outputSlots[slotIdx] == nullptr) continue;
        outputs[i] = plan->getIntrospectableSlotArray(slotIdx);
        callerOwned[i] = outputs[i] == nullptr;
    }
    int issues = sd::graph::dspValidateOutputs(outputs.data(), numOutputs, flagsOut);
    for (int i = 0; i < numOutputs; i++) {
        if (callerOwned[i] && flagsOut[i] == sd::graph::DSP_VALIDATE_NULL) {
            flagsOut[i] = sd::graph::DSP_VALIDATE_OK;
            issues--;
        }
    }
    return issues;
}

int dspDetectStaleOutputs(sd::Pointer planHandle, float* prevNorms, bool* staleOut, float epsilon) {
    if (planHandle == nullptr || prevNorms == nullptr || staleOut == nullptr) return -1;
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    int numOutputs = plan->getNumRequestedOutputs();
    if (numOutputs <= 0) return 0;

    auto* def = plan->getPlanDefinition();
    if (def == nullptr) return -1;
    auto* outputSlots = plan->getOutputSlots();
    if (outputSlots == nullptr) return -1;

    // Between executes: an output that is the caller's input, or a plan view
    // over it, is not read and not tracked (as for an empty slot).
    std::vector<NDArray*> outputs(numOutputs, nullptr);
    for (int i = 0; i < numOutputs; i++) {
        int slotIdx = def->requestedOutputSlotIndices()[i];
        if (slotIdx < 0 || slotIdx >= plan->getTotalOutputSlots()) continue;
        outputs[i] = plan->getIntrospectableSlotArray(slotIdx);
    }
    return sd::graph::dspDetectStaleOutputs(outputs.data(), numOutputs, prevNorms, staleOut, epsilon);
}

// ─── Native KV scatter configuration ────────────────────────────────────────

/**
 * Configure plan-managed KV scatter for CUDA-graph-compatible decode loops.
 *
 * After this call, the plan executes a batched KV scatter after each execute(),
 * updating the static KV buffers at the current position and incrementing the
 * position scalar. This eliminates the Java-side scatterNewEntries() round-trip.
 *
 * @param planHandle          The native plan handle
 * @param presentSlotIndices  Array of output slot indices for present KV tensors
 * @param staticKvBuffers     Array of sd::Pointer (NDArray*) for static KV buffers
 * @param numPairs            Number of (present, static) pairs
 * @param dtypeInt            DataType code of the KV tensors
 * @param heads               Number of attention heads
 * @param srcSeqLen           Present sequence length (typically 1 for decode)
 * @param dstSeqLen           Static buffer sequence length (= maxKvLen)
 * @param dim                 Head dimension
 * @param kvPositionPtr       Pointer to device-side int64 position scalar (plan updates it)
 */
void configurePlanKvScatter(sd::Pointer planHandle,
                             const int* presentSlotIndices,
                             const sd::Pointer* staticKvBufferPtrs,
                             sd::LongType numPairs,
                             int dtypeInt,
                             sd::LongType heads,
                             sd::LongType srcSeqLen,
                             sd::LongType dstSeqLen,
                             sd::LongType dim,
                             sd::LongType* kvPositionPtr) {
    auto* error = sd::LaunchContext::defaultContext()->errorReference();
    error->setErrorCode(0);
    error->setErrorMessage("");
    try {
    if (planHandle == nullptr || presentSlotIndices == nullptr ||
        staticKvBufferPtrs == nullptr || numPairs <= 0 || numPairs > 2147483647LL || kvPositionPtr == nullptr) {
        THROW_EXCEPTION("configurePlanKvScatter: missing plan, KV buffers or position / invalid pair count");
    }

    // Collect NDArray* from opaque Pointer array
    std::vector<NDArray*> staticBufs(numPairs);
    for (sd::LongType i = 0; i < numPairs; i++) {
        staticBufs[i] = reinterpret_cast<NDArray*>(staticKvBufferPtrs[i]);
    }

    auto dtype = static_cast<sd::DataType>(dtypeInt);
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    plan->configureKvScatter(presentSlotIndices, staticBufs.data(),
                              static_cast<int>(numPairs),
                              dtype, heads, srcSeqLen, dstSeqLen, dim,
                              kvPositionPtr);
    } catch (const std::exception& failure) {
        error->setErrorCode(1);
        error->setErrorMessage(failure.what());
    }
}

/**
 * Reset the KV cache position managed by the plan (e.g., after prefill).
 */
void resetPlanKvCachePosition(sd::Pointer planHandle, sd::LongType position) {
    auto* error = sd::LaunchContext::defaultContext()->errorReference();
    error->setErrorCode(0);
    error->setErrorMessage("");
    try {
        if (planHandle == nullptr) THROW_EXCEPTION("resetPlanKvCachePosition: missing plan");
        reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->resetKvCachePosition(position);
    } catch (const std::exception& failure) {
        error->setErrorCode(1);
        error->setErrorMessage(failure.what());
    }
}

/**
 * Get the current KV cache position managed by the plan.
 * Returns -1 if KV scatter is not configured.
 */
sd::LongType getPlanKvCachePosition(sd::Pointer planHandle) {
    auto* error = sd::LaunchContext::defaultContext()->errorReference();
    error->setErrorCode(0);
    error->setErrorMessage("");
    try {
        if (planHandle == nullptr) THROW_EXCEPTION("getPlanKvCachePosition: missing plan");
        return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getKvCachePosition();
    } catch (const std::exception& failure) {
        error->setErrorCode(1);
        error->setErrorMessage(failure.what());
        return -1LL;
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// FrozenPlan Hierarchy API (Step 6)
// ═══════════════════════════════════════════════════════════════════════════════

int executeFrozenPlan(sd::Pointer planHandle, OpaqueContext* opContext, sd::Pointer stream) {
    // Step 1 compatibility: delegates to existing executeDynamicShapePlan
    return executeDynamicShapePlan(planHandle, opContext, stream);
}

int isFrozenPlanSealed(sd::Pointer planHandle) {
    if (planHandle == nullptr) return -1;
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    return plan->getPlanPhaseCode() >= 3 ? 1 : 0;
}

int getFrozenPlanBuildPassCount(sd::Pointer planHandle) {
    if (planHandle == nullptr) return -1;
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    int phase = plan->getPlanPhaseCode();
    if (phase >= 3) return 2;  // REPLAYING = sealed
    return phase;
}

int getSegmentExecutorPhase(sd::Pointer planHandle, int segIdx) {
    if (planHandle == nullptr) return -1;
    auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
    const auto& segments = plan->getSegments();
    if (segIdx < 0 || segIdx >= static_cast<int>(segments.size())) return -1;

    int phaseCode = segments[segIdx].exec.getExecutionPhaseCode();
    switch (phaseCode) {
        case 0: return 0;  // WARMUP → BUILDING
        case 1: return 0;  // COMPILING → BUILDING
        case 2: return 0;  // COMPILED → BUILDING
        case 3: return 1;  // REPLAYING → SEALED
        case 4: return 2;  // SLOT_BY_SLOT (failed) → FAILED
        default: return -1;
    }
}

// ─── External input variable management ─────────────────────────────────────

void markPlanExternalInputVariable(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return;
  reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->markExternalInputVariable(extIdx);
}

int getPlanNumCachedVariableExtIndices(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumCachedVariableExtIndices();
}

int getPlanCachedVariableExtIndex(sd::Pointer planHandle, int i) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getCachedVariableExtIndex(i);
}

void markPlanExternalInputPlaceholder(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return;
  reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->markExternalInputPlaceholder(extIdx);
}

bool getPlanIsExternalInputVariable(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return false;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->isExternalInputVariable(extIdx);
}

bool getPlanIsExternalInputPlaceholder(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return false;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->isExternalInputPlaceholder(extIdx);
}

int getPlanNumVariableExternalInputs(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumVariableExternalInputs();
}

int getPlanExecuteCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getExecuteCount();
}

// =============================================================================
// DSP Diagnostics (additional counters)
// =============================================================================

int dspDiagGetStepCount() {
  return sd::graph::DspDiagnostics::getInstance().getStepsExecuted();
}

long long dspDiagGetTotalEventCount() {
  return sd::graph::DspDiagnostics::getInstance().getTotalEventCount();
}

long long dspDiagGetCategoryEventCount(int categoryIndex) {
  return sd::graph::DspDiagnostics::getInstance().getCategoryEventCount(categoryIndex);
}

// =============================================================================
// Staging Buffer Introspection
// =============================================================================

int getPlanNumStagingBuffers(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getNumStagingBuffers();
}

long long getPlanStagingBufferAddress(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getStagingBufferAddress(extIdx);
}

long long getPlanStagingBufferAddressOnDevice(sd::Pointer planHandle, int extIdx, int deviceId) {
  if (planHandle == nullptr) return 0;
  if (deviceId < 0) deviceId = sd::AffinityManager::currentDeviceId();
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getStagingBufferAddressOnDevice(extIdx, deviceId);
}

long long getPlanEffectiveExternalAddress(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getEffectiveExternalAddress(extIdx);
}

long long getPlanLastExternalInputAddress(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExternalInputAddress(extIdx);
}

OpaqueNDArray getPlanStagingBufferArray(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return nullptr;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getStagingBufferArray(extIdx);
}

int copyPlanStagingToBuffer(sd::Pointer planHandle, int extIdx, OpaqueDataBuffer* dstBuffer) {
  if (planHandle == nullptr) return -1;
  if (dstBuffer == nullptr) return -3;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->copyStagingToBuffer(extIdx, dstBuffer->dataBuffer());
}

// =============================================================================
// Slot Output Introspection
// =============================================================================

OpaqueNDArray getPlanSlotOutputArray(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return nullptr;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  // Java reads slots between executes, when a slot may still hold a caller's
  // wrapper that the caller has deleted. Only plan-controlled wrappers come back.
  auto* result = plan->getIntrospectableSlotArray(slotIdx);
  if (result == nullptr) {
    // Null-read tracing for the longViewChain/JIT null-slot investigation:
    // pairs with WRITE_SLOT's plan=%p to show whether the Java handle reads
    // the same plan instance the writers populated. held= is the
    // caller's wrapper an empty answer withholds, printed by address only.
    DSP_DIAG(MEMORY, "GET_SLOT_OUTPUT_NULL: slot=%d held=%p plan=%p", slotIdx,
             (void*)plan->getSlotOutputArray(slotIdx), (void*)plan);
  } else if (DSP_DIAG_ENABLED(MEMORY)) {
    // Buffer-state fingerprint at Java read time: distinguishes a truly-null
    // slot from a live wrapper whose underlying buffer is closed/zero-length
    // (dead ext-fed view) — the Java side only sees "length 0" for both.
    // getIntrospectableSlotArray() already withheld any non-plan-controlled
    // (caller-owned) wrapper and any non-owning view over an external buffer
    // that isn't frozen-pin-proven, so result here is always plan-controlled;
    // isRecordedExternalBuffer below can only be true for the frozen-pin-proven
    // external-view case.
    auto* rdb = result->dataBuffer();
    if (plan->isRecordedExternalBuffer(rdb)) {
      // A plan-owned view over a caller's input: the wrapper is live but the
      // caller may have closed or freed the buffer, so it is not probed.
      DSP_DIAG(MEMORY,
               "GET_SLOT_OUTPUT: slot=%d arr=%p db=%p external=1 wrapperLen=%lld plan=%p",
               slotIdx, (void*)result, (void*)rdb, (long long)result->lengthOf(), (void*)plan);
    } else {
      DSP_DIAG(MEMORY,
               "GET_SLOT_OUTPUT: slot=%d arr=%p db=%p dbValid=%d dbClosed=%d lenBytes=%zu "
               "wrapperLen=%lld plan=%p",
               slotIdx, (void*)result, (void*)rdb,
               rdb != nullptr && rdb->isValid() ? 1 : 0,
               rdb != nullptr && rdb->isClosed() ? 1 : 0,
               rdb != nullptr ? rdb->getLenInBytes() : 0,
               (long long)result->lengthOf(), (void*)plan);
    }
  }
  return result;
}

sd::LongType getPlanOwnedArrayBytes(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return static_cast<sd::LongType>(
      reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->estimatedOwnedBytes(false));
}

int getTotalPlanOutputSlots(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getTotalOutputSlots();
}

long long getPlanEstimatedOwnedBytes(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return static_cast<long long>(
      reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->estimatedOwnedBytes());
}

int getPlanSlotGeneration(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSlotGeneration(slotIdx);
}

// =============================================================================
// Replay Mode & Arg Generation
// =============================================================================

int getPlanSegmentReplayMode(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentReplayMode(segIdx);
}

int getPlanSegmentGapUnitCount(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentGapUnitCount(segIdx);
}

int getPlanSegmentIslandUnitCount(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentIslandUnitCount(segIdx);
}

int getPlanSegmentGapSlotCount(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentGapSlotCount(segIdx);
}

int getPlanSegmentIslandHandleReady(sd::Pointer planHandle, int segIdx, int islandIdx) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentIslandHandleReady(segIdx, islandIdx);
}

int getPlanSegmentMonolithicHandleReady(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentMonolithicHandleReady(segIdx);
}

long long getPlanSegmentArgGeneration(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentArgGeneration(segIdx);
}

long long getPlanSegmentCapturedArgGeneration(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentCapturedArgGeneration(segIdx);
}

int getPlanSegmentNeedsArgRefresh(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentNeedsArgRefresh(segIdx);
}

long long getPlanSegmentCapturedInputAddrKey(sd::Pointer planHandle, int segIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getSegmentCapturedInputAddrKey(segIdx);
}

// =============================================================================
// Per-Execution Stats
// =============================================================================

int getLastExecSegmentsWarmup(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsWarmup();
}

int getLastExecSegmentsCaptured(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsCaptured();
}

int getLastExecSegmentsReplayed(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsReplayed();
}

int getLastExecSegmentsSlotBySlot(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsSlotBySlot();
}

int getLastExecSegmentsFailed(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsFailed();
}

int getLastExecSegmentsTotal(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSegmentsTotal();
}

int getLastExecSyncLevel(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecSyncLevel();
}

int getLastExecStreamSyncCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecStreamSyncCount();
}

int getLastExecConsecutiveUnchangedCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getLastExecConsecutiveUnchangedCount();
}

// =============================================================================
// Cross-Stream Testing API
// =============================================================================

// Test streams use the JNI entry-point representation (a heap cudaStream_t*), like
// lcExecutionStream and dspGetExecutionStream, so one can be handed to any entry point.
// executeSteadyStatePlan dereferences its stream; a raw cudaStream_t passed there was
// read as a host pointer and gave cudaStreamWaitEvent a garbage stream.
sd::Pointer dspCreateTestStream() {
  cudaStream_t stream = nullptr;
  auto err = cudaStreamCreate(&stream);
  if (err != cudaSuccess) {
    DSP_DIAG(EXECUTE, "dspCreateTestStream: cudaStreamCreate failed err=%d (%s)",
             (int)err, cudaGetErrorString(err));
    DebugHelper::clearExpectedCudaErrorNoexcept(err, "dspCreateTestStream: cudaStreamCreate failed");
    return nullptr;
  }
  return reinterpret_cast<sd::Pointer>(new cudaStream_t(stream));
}

void dspDestroyTestStream(sd::Pointer streamPtr) {
  if (streamPtr != nullptr) {
    auto* stream = reinterpret_cast<cudaStream_t*>(streamPtr);
    cudaStreamDestroy(*stream);
    delete stream;
  }
}

int dspWriteDeviceBufferOnDefaultStream(sd::Pointer planHandle, int extIdx, sd::Pointer srcHost, long long numBytes) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->writeDeviceBufferOnDefaultStream(
      extIdx, reinterpret_cast<void*>(srcHost), numBytes);
}

int dspWriteDeviceBufferOnExplicitStream(sd::Pointer planHandle, int extIdx, sd::Pointer srcHost, long long numBytes, sd::Pointer streamPtr) {
  if (planHandle == nullptr) return -1;
  // The plan's stream helpers consume a stream value.
  void* stream = streamPtr == nullptr ? nullptr : static_cast<void*>(*reinterpret_cast<cudaStream_t*>(streamPtr));
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->writeDeviceBufferOnExplicitStream(
      extIdx, reinterpret_cast<void*>(srcHost), numBytes, stream);
}

int dspSyncStream(sd::Pointer streamPtr) {
  cudaStream_t src = streamPtr == nullptr ? nullptr : *reinterpret_cast<cudaStream_t*>(streamPtr);
  cudaEvent_t event = nullptr;
  auto err = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
  if (err != cudaSuccess) {
    DSP_DIAG(EXECUTE, "dspSyncStream: cudaEventCreateWithFlags failed err=%d (%s)",
             (int)err, cudaGetErrorString(err));
    DebugHelper::clearExpectedCudaErrorNoexcept(err, "dspSyncStream: cudaEventCreateWithFlags failed");
    return -1;
  }
  err = cudaEventRecord(event, src);
  if (err == cudaSuccess) {
    err = cudaStreamWaitEvent(nullptr, event, 0);
  }
  cudaEventDestroy(event);
  if (err != cudaSuccess) {
    DSP_DIAG(EXECUTE, "dspSyncStream: cudaEventRecord/cudaStreamWaitEvent failed err=%d (%s)",
             (int)err, cudaGetErrorString(err));
    DebugHelper::clearExpectedCudaErrorNoexcept(err, "dspSyncStream: cudaEventRecord/cudaStreamWaitEvent failed");
    return -1;
  }
  return 0;
}

int dspIsExtInputDeviceAuthoritative(sd::Pointer planHandle, int extIdx) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->isExtInputDeviceAuthoritative(extIdx);
}

sd::Pointer dspGetExecutionStream(sd::Pointer planHandle) {
  if (planHandle == nullptr) return nullptr;
  return static_cast<sd::Pointer>(reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getExecutionStream());
}

sd::Pointer dspGetDefaultStream() {
  auto lc = sd::LaunchContext::defaultContext();
  return lc != nullptr ? reinterpret_cast<sd::Pointer>(lc->getCudaStream()) : nullptr;
}

// ─── Async cross-device buffer copy ─────────────────────────────────────────
// tl_dspExecutionStream is declared extern in DataBuffer.h, defined in DataBuffer.cu

// Replaces the sync host-relay path (D2H + memcpySync H2D) with a single
// cudaMemcpyPeerAsync call. The CUDA driver handles P2P vs host-staging
// internally — no manual host relay needed.
//
// This is the ONLY correct way to do cross-device copies in DSP context:
// - cudaMemcpyPeerAsync is ordered on dstStream — the plan executes on the
//   same stream, so data is visible without any sync
// - No pipeline drain (no cudaStreamSynchronize, no cudaMemcpy blocking)
// - No host relay (no syncToPrimary, no isPrimaryActual checks, no TLS guards)
// - Works with cudaMallocAsync stream-ordered allocations
void dbAsyncCrossDeviceCopy(OpaqueDataBuffer *dstBuffer, OpaqueDataBuffer *srcBuffer, void *dstStream) {
  if (dstBuffer == nullptr || srcBuffer == nullptr) {
    THROW_EXCEPTION("dbAsyncCrossDeviceCopy: null buffer");
  }

  auto* dst = dstBuffer->dataBuffer();
  auto* src = srcBuffer->dataBuffer();
  if (dst == nullptr || src == nullptr) {
    THROW_EXCEPTION("dbAsyncCrossDeviceCopy: null inner DataBuffer");
  }

  void* dstPtr = dst->special();
  void* srcPtr = src->special();
  if (dstPtr == nullptr || srcPtr == nullptr) {
    THROW_EXCEPTION("dbAsyncCrossDeviceCopy: null special (device) buffer");
  }

  size_t bytes = std::min(dst->getLenInBytes(), src->getLenInBytes());
  if (bytes == 0) return;

  // Resolve pointer attributes — metadata can be stale
  cudaPointerAttributes srcAttrs{}, dstAttrs{};
  auto srcRes = cudaPointerGetAttributes(&srcAttrs, srcPtr);
  auto dstRes = cudaPointerGetAttributes(&dstAttrs, dstPtr);
  if (srcRes != cudaSuccess || dstRes != cudaSuccess) {
    cudaGetLastError();
    THROW_EXCEPTION("dbAsyncCrossDeviceCopy: cudaPointerGetAttributes failed");
  }

  // Resolve the stream to use for the copy
  cudaStream_t stream = nullptr;
  if (dstStream != nullptr) {
    stream = *reinterpret_cast<cudaStream_t*>(dstStream);
  } else {
    // Fall back to the DSP execution stream or default LaunchContext stream
    if (sd::tl_dspExecutionStream != nullptr) {
      stream = reinterpret_cast<cudaStream_t>(sd::tl_dspExecutionStream);
    } else {
      auto* lc = sd::LaunchContext::defaultContext();
      if (lc != nullptr && lc->getCudaStream() != nullptr) {
        stream = *lc->getCudaStream();
      }
    }
  }

  // Route exactly like NativeOps.cu's raw copies (routeRawCopy/issueRawCopy):
  // issue from the side that is device memory, through the peer API only when
  // both sides are device memory on two different devices
  // (sd::memory::routeCudaCopy — see its header comment for the probed 4090 +
  // 3070 Ti behavior without P2P). The prior direct cudaMemcpyAsync/
  // cudaMemcpyPeerAsync calls here skipped both that routing and the
  // CudaMemoryPool allocation-readiness wait memcpyAsync/memcpyPeerAsync
  // perform, so a destination or source that was still a pending stream-
  // ordered (cudaMallocAsync) allocation on another stream could be read or
  // written before it was actually ready on `stream`.
  int currentDevice = -1;
  cudaGetDevice(&currentDevice);
  const auto route = sd::memory::routeCudaCopy(dstAttrs, &srcAttrs, currentDevice);

  // A peer copy cannot be recorded under stream capture (it invalidates the
  // capture), and a pseudo-stream (null/per-thread/legacy) names a different
  // physical stream once the device switches, so it cannot stand in for the
  // captured stream either. Follow the same DSP rule as every other capture-
  // aware copy path in this codebase (NativeOps.cu memcpyAsync): refuse
  // rather than silently corrupt or break the capture.
  const bool pseudoStream = stream == nullptr || stream == cudaStreamPerThread || stream == cudaStreamLegacy;
  const bool routedAway = route.device >= 0 && route.device != currentDevice;
  if (sd::DebugHelper::streamIsBeingCaptured(&stream) && (route.peer || (routedAway && pseudoStream))) {
    THROW_EXCEPTION("dbAsyncCrossDeviceCopy: a copy between device memory on two devices, or "
                     "routed off a per-thread/legacy stream, cannot be recorded under stream "
                     "capture");
  }

  const bool switchedDevice = routedAway;
  if (switchedDevice) cudaSetDevice(route.device);

  cudaError_t copyRes = route.peer
      ? sd::memory::CudaMemoryPool::memcpyPeerAsync(dstPtr, route.device, srcPtr, srcAttrs.device, bytes, stream)
      : sd::memory::CudaMemoryPool::memcpyAsync(dstPtr, srcPtr, bytes, cudaMemcpyDeviceToDevice, stream);

  if (switchedDevice) cudaSetDevice(currentDevice);

  if (copyRes != cudaSuccess) {
    cudaGetLastError();
    std::string err = "dbAsyncCrossDeviceCopy failed: " + std::string(cudaGetErrorString(copyRes))
        + " bytes=" + std::to_string(bytes)
        + " src(dev=" + std::to_string(srcAttrs.device) + " ptr=" + std::to_string((uintptr_t)srcPtr) + ")"
        + " dst(dev=" + std::to_string(dstAttrs.device) + " ptr=" + std::to_string((uintptr_t)dstPtr) + ")";
    THROW_EXCEPTION(err.c_str());
  }

  // Mark destination as device-actual. No host sync needed — the data
  // flows directly device-to-device (or via driver-managed host staging).
  dst->writeSpecial();

  DSP_DIAG(TRANSFER, "ASYNC_CROSS_DEVICE: %zu bytes src(dev=%d) -> dst(dev=%d) stream=%p "
           "route_device=%d peer=%d",
           bytes, srcAttrs.device, dstAttrs.device, (void*)stream, route.device, route.peer ? 1 : 0);
}

// ── DataBuffer capture/replay test hook ──────────────────────────────────────

namespace {
// Everything dbCaptureAndReplay creates, released on every exit path. A failed launch may leave
// replay work queued, so the stream is synchronized before the graph and its staging are freed.
struct CapturedTransferReplay {
  int originalDevice = -1;
  int captureDevice = -1;
  cudaStream_t stream = nullptr;
  // False for the capture device's per-thread stream, which belongs to the thread.
  bool ownsStream = true;
  void* hostWorkspace = nullptr;
  // Only an upload and an expansion get a device workspace. Unregistering it frees what the capture retired.
  void* deviceWorkspace = nullptr;
  std::vector<void*> capturedHostPtrs;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  bool capturing = false;

  // Ends a capture an exception left open, discarding the partial graph. A per-thread handle names the
  // current device's stream, so the capture device is made current first.
  void abandonCapture() noexcept {
    if (!capturing) return;
    capturing = false;
    if (captureDevice >= 0) cudaSetDevice(captureDevice);
    cudaGraph_t partial = nullptr;
    cudaStreamEndCapture(stream, &partial);
    if (captureDevice >= 0) CaptureStateGuard::releaseStreamCaptureIfEnded(captureDevice, stream);
    if (partial != nullptr) cudaGraphDestroy(partial);
    // Explicitly noexcept (also called from ~CapturedTransferReplay()) -- never throw here.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "abandonCapture: pending CUDA error");
  }

  ~CapturedTransferReplay() {
    abandonCapture();
    if (captureDevice >= 0) cudaSetDevice(captureDevice);
    // Scoped to the private replay stream, never the device. On success every launch was already
    // drained (the replay loop's readback barrier), so this returns immediately; it only waits on
    // the failure path, where a launch may still be queued that reads the graph exec, the capture
    // device workspace and the pinned staging released right below with stream-oblivious
    // cudaGraphExecDestroy / cudaFreeHost. The capture was ended by abandonCapture() above, so
    // this is never issued on a capturing stream.
    if (stream != nullptr) cudaStreamSynchronize(stream);
    if (exec != nullptr) cudaGraphExecDestroy(exec);
    if (graph != nullptr) cudaGraphDestroy(graph);
    if (stream != nullptr && ownsStream) cudaStreamDestroy(stream);
    // Released once the graph is gone, as CudaGraphReplayHandle does.
    if (deviceWorkspace != nullptr) {
      try {
        auto& pool = sd::memory::CudaMemoryPool::getInstance();
        pool.unregisterCaptureWorkspace(deviceWorkspace);
        pool.free(deviceWorkspace, captureDevice);
      } catch (const std::exception& e) {
        safeSetErrorContext(1, e.what());
        fprintf(stderr, "dbCaptureAndReplay: capture workspace release failed: %s\n", e.what());
      }
    }
    for (auto* ptr : capturedHostPtrs) {
      if (ptr != nullptr) cudaFreeHost(ptr);
    }
    if (hostWorkspace != nullptr) cudaFreeHost(hostWorkspace);
    // ~CapturedTransferReplay() -- implicitly noexcept, never throw here.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess,
        "~CapturedTransferReplay: pending CUDA error while freeing host buffers");
    if (originalDevice >= 0) cudaSetDevice(originalDevice);
  }
};

void throwIfCaptureReplayFailed(cudaError_t err, const char* step) {
  if (err == cudaSuccess) return;
  cudaGetLastError();
  std::string msg = std::string("dbCaptureAndReplay: ") + step + " failed: " + cudaGetErrorString(err) + " (" +
                    std::to_string(static_cast<int>(err)) + ")";
  THROW_EXCEPTION(msg.c_str());
}

// Initializes this thread's launch context on every device and drains the streams this thread's
// DataBuffer transfers run on there. A context initializes lazily with pool and pinned
// allocations, which a capture must not record, and the transfer may switch to any device.
// The drain is a host-access barrier (class c), scoped to THIS thread's streams — never
// device-wide: the caller (and overwriteHostCopy right after) rewrites host copies that queued
// H2D/D2H transfers may still be reading or writing. On each device those transfers are on the
// thread's LaunchContext exec stream (same-device path) or that device's per-thread stream
// (DataBuffer asyncTransferStream's switched-device path); allocation readiness is handled by
// the pool's event waits, so nothing else needs draining. Always called outside capture (before
// cudaStreamBeginCapture and between replays); a capturing stream makes cudaStreamSynchronize
// fail, which throwIfCaptureReplayFailed reports — capture is rejected, never silently invalidated.
// Leaves the last device current.
void prepareAllDevicesForCapture(const char* step) {
  int count = 0;
  throwIfCaptureReplayFailed(cudaGetDeviceCount(&count), step);
  for (int device = 0; device < count; device++) {
    throwIfCaptureReplayFailed(cudaSetDevice(device), step);
    auto* execStream = sd::LaunchContext::defaultContext()->getCudaStream();
    if (execStream != nullptr && *execStream != nullptr)
      throwIfCaptureReplayFailed(cudaStreamSynchronize(*execStream), step);
    throwIfCaptureReplayFailed(cudaStreamSynchronize(cudaStreamPerThread), step);
  }
}

// A replay must reproduce what the capture saw, not re-read host memory: overwrites a host copy the
// capture may have recorded. Never touches a special allocation, or the canary past `bytes`.
void overwriteHostCopy(void* host, size_t bytes, const void* special) {
  if (host == nullptr || bytes == 0 || host == special) return;
  std::memset(host, 0x5A, bytes);
}

void runCapturedTransfer(sd::DataBuffer* dst, sd::DataBuffer* src, int operation, cudaStream_t stream) {
  switch (operation) {
    case 0: sd::DataBuffer::memcpy(dst, src, 0, 0, 0); break;
    case 1: dst->copyBufferFrom(*src, 0, 0, 0); break;
    case 2: dst->setToZeroBuffers(false); break;
    case 3: dst->syncToSpecial(false); break;
    case 4: {
      // The host-data constructor, as an op building an array from host values runs it under capture:
      // the special comes from the capture workspace, and copyBufferFromHost uploads src's host copy.
      sd::DataBuffer uploaded(static_cast<const void*>(src->primary()), src->getDataType(),
                              static_cast<size_t>(src->getLenInBytes()));
      sd::DataBuffer::memcpy(dst, &uploaded, 0, 0, 0);
      break;
    }
    case 5: dst->expand(static_cast<uint64_t>(src->getLenInBytes())); break;
    case 6:
    case 7:
      // The raw device-to-device copy (flags 3) between the special allocations, onto the capture stream.
      if (memcpyAsync(dst->special(), src->special(), src->getLenInBytes(), 3, &stream) == 0)
        THROW_EXCEPTION(sd::LaunchContext::defaultContext()->errorReference()->errorMessage());
      break;
    case 8: {
      // Exercises dbAsyncCrossDeviceCopy itself — a separate NativeOps entry point from the
      // legacy memcpyAsync path operations 6/7 drive — so its own routeCudaCopy/CudaMemoryPool
      // routing and its capture-refusal check are what gets recorded (or correctly refused)
      // here. Wrapping already-owned DataBuffers in a non-owning OpaqueDataBuffer is safe:
      // InteropDataBuffer(DataBuffer*) always sets owner=false.
      OpaqueDataBuffer dstWrap(dst);
      OpaqueDataBuffer srcWrap(src);
      dbAsyncCrossDeviceCopy(&dstWrap, &srcWrap, &stream);
      break;
    }
    default: THROW_EXCEPTION("dbCaptureAndReplay: unknown operation");
  }
}

// ── Workspace storage ledger scenarios (operations 9 to 12) ──────────────────

// Holds a stream at a host function until opened, so the work queued behind it stays pending while
// the host proves what a workspace reuse does. A reuse that waited for the held stream on the host
// would never return; the gate gives up at its deadline instead and records that it expired.
struct StreamGate {
  std::atomic<bool> open{false};
  std::atomic<bool> expired{false};

  static void CUDART_CB hold(void* data) {
    auto* gate = static_cast<StreamGate*>(data);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!gate->open.load(std::memory_order_acquire)) {
      if (std::chrono::steady_clock::now() >= deadline) {
        gate->expired.store(true, std::memory_order_release);
        return;
      }
      std::this_thread::yield();
    }
  }
};

// Everything a ledger scenario creates, released on every exit path in dependency order: the gate
// opens so nothing stays held, an open capture ends, the private stream drains (class c: the graph
// and the workspace storage below are released stream-obliviously), the graph goes before the pin
// on the address it bakes, and the workspace goes before the stream its accesses were recorded on.
struct WorkspaceLedgerScenario {
  int originalDevice = -1;
  int device = -1;
  cudaStream_t stream = nullptr;
  StreamGate gate;
  bool capturing = false;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  sd::memory::Workspace* workspace = nullptr;
  void* bakedAddress = nullptr;

  void abandonCapture() noexcept {
    if (!capturing) return;
    capturing = false;
    if (device >= 0) cudaSetDevice(device);
    cudaGraph_t partial = nullptr;
    cudaStreamEndCapture(stream, &partial);
    CaptureStateGuard::releaseStreamCaptureIfEnded(device, stream);
    if (partial != nullptr) cudaGraphDestroy(partial);
    // Explicitly noexcept (also called from ~WorkspaceLedgerScenario()) -- never throw here.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "abandonCapture: pending CUDA error");
  }

  ~WorkspaceLedgerScenario() {
    gate.open.store(true, std::memory_order_release);
    abandonCapture();
    if (device >= 0) cudaSetDevice(device);
    if (stream != nullptr) cudaStreamSynchronize(stream);
    if (exec != nullptr) cudaGraphExecDestroy(exec);
    if (graph != nullptr) cudaGraphDestroy(graph);
    try {
      // The last lease returns the storage the workspace swapped away from.
      if (bakedAddress != nullptr) sd::memory::CudaMemoryPool::getInstance().unpinGraphBakedAddress(bakedAddress, device);
    } catch (const std::exception& e) {
      safeSetErrorContext(1, e.what());
      fprintf(stderr, "dbCaptureAndReplay: graph pin release failed: %s\n", e.what());
    }
    delete workspace;
    if (stream != nullptr) cudaStreamDestroy(stream);
    // ~WorkspaceLedgerScenario() -- implicitly noexcept, never throw here.
    DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "~WorkspaceLedgerScenario: pending CUDA error");
    if (originalDevice >= 0) cudaSetDevice(originalDevice);
  }
};

// The stream a workspace on the current device orders its allocations and scope fences on.
cudaStream_t workspaceStream() {
  auto* stream = sd::LaunchContext::defaultContext()->getCudaStream();
  if (stream == nullptr || *stream == nullptr) THROW_EXCEPTION("dbCaptureAndReplay: the launch context has no stream");
  return *stream;
}

bool insideStorage(const void* ptr, const void* base, size_t bytes) {
  auto address = reinterpret_cast<uintptr_t>(ptr);
  auto start = reinterpret_cast<uintptr_t>(base);
  return address >= start && address - start < bytes;
}

// Copies src's special into workspace host storage. Class (c) readback barrier on the private stream:
// the host owns the staged bytes once it returns.
void stageOnHost(WorkspaceLedgerScenario& scenario, void* staged, sd::DataBuffer* src, size_t bytes) {
  throwIfCaptureReplayFailed(sd::memory::CudaMemoryPool::memcpyAsync(staged, src->special(), bytes,
                                                                     cudaMemcpyDeviceToHost, scenario.stream),
                             "host staging");
  throwIfCaptureReplayFailed(cudaStreamSynchronize(scenario.stream), "host staging readback");
}

// Records one copy through the pool's copy wrapper under capture of the private stream, as a DSP
// segment records a transfer, and instantiates it.
void captureCopy(WorkspaceLedgerScenario& scenario, void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
  {
    CaptureStateGuard guard(scenario.stream, nullptr, 0, nullptr, 0);
    // Declared after the guard so it runs first: an open capture ends before the thread state is restored.
    struct EndOpenCapture {
      WorkspaceLedgerScenario& scenario;
      ~EndOpenCapture() { scenario.abandonCapture(); }
    } endOpenCapture{scenario};
    // The guard's one begin: claims the stream in the pool, then begins. Released after the end (or by abandonCapture).
    throwIfCaptureReplayFailed(CaptureStateGuard::beginStreamCapture(scenario.device, scenario.stream,
                                                                     cudaStreamCaptureModeThreadLocal),
                               "cudaStreamBeginCapture");
    scenario.capturing = true;
    throwIfCaptureReplayFailed(sd::memory::CudaMemoryPool::memcpyAsync(dst, src, bytes, kind, scenario.stream),
                               "captured copy");
    scenario.capturing = false;
    const cudaError_t ended = cudaStreamEndCapture(scenario.stream, &scenario.graph);
    CaptureStateGuard::releaseStreamCapture(scenario.device, scenario.stream);
    throwIfCaptureReplayFailed(ended, "cudaStreamEndCapture");
    guard.commit();
  }
  if (scenario.graph == nullptr) THROW_EXCEPTION("dbCaptureAndReplay: the capture produced no graph");
  {
    const cudaError_t instErr = cudaGraphInstantiateWithFlags(&scenario.exec, scenario.graph, 0);
    sd::zluda::clearGraphInstantiateFenceAfterSuccess(instErr);
    throwIfCaptureReplayFailed(instErr, "cudaGraphInstantiateWithFlags");
  }
}

// A stream ordered after the held read cannot complete while the gate holds it; one that is not
// finishes its own short copy at once. The window only bounds how long a correct run is observed.
void requireHeldBehindGate(cudaStream_t stream, const char* failure) {
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (std::chrono::steady_clock::now() < until) {
    auto status = cudaStreamQuery(stream);
    if (status == cudaSuccess) THROW_EXCEPTION(failure);
    if (status != cudaErrorNotReady) throwIfCaptureReplayFailed(status, "held stream query");
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

// Opens the gate and drains the streams the scenario queued on (class c readback barriers: the
// caller inspects dst on return).
void openGateAndDrain(WorkspaceLedgerScenario& scenario, cudaStream_t other) {
  scenario.gate.open.store(true, std::memory_order_release);
  throwIfCaptureReplayFailed(cudaStreamSynchronize(scenario.stream), "held stream drain");
  if (other != nullptr) throwIfCaptureReplayFailed(cudaStreamSynchronize(other), "reuse stream drain");
  if (scenario.gate.expired.load(std::memory_order_acquire))
    THROW_EXCEPTION("dbCaptureAndReplay: the stream gate expired: the host waited for the held stream");
}

// Operation 9. Device storage read on the private stream behind the gate, then reused by the next
// scope: the allocation must order the workspace stream after the held read on the GPU, so the
// overwrite with refill cannot finish first and the read still delivers src.
void runDeviceReuseAfterHeldRead(WorkspaceLedgerScenario& scenario, sd::DataBuffer* dst, sd::DataBuffer* src,
                                 sd::DataBuffer* refill, size_t bytes) {
  scenario.workspace = new sd::memory::Workspace(static_cast<sd::LongType>(bytes), 0);
  auto* workspace = scenario.workspace;
  workspace->scopeIn();
  void* staged = workspace->allocateBytes(sd::memory::DEVICE, static_cast<sd::LongType>(bytes));
  throwIfCaptureReplayFailed(sd::memory::CudaMemoryPool::memcpyAsync(staged, src->special(), bytes,
                                                                     cudaMemcpyDeviceToDevice, scenario.stream),
                             "device staging");
  throwIfCaptureReplayFailed(cudaLaunchHostFunc(scenario.stream, StreamGate::hold, &scenario.gate), "stream gate");
  throwIfCaptureReplayFailed(sd::memory::CudaMemoryPool::memcpyAsync(dst->special(), staged, bytes,
                                                                     cudaMemcpyDeviceToDevice, scenario.stream),
                             "held read");
  workspace->scopeOut();
  workspace->scopeIn();
  void* reused = workspace->allocateBytes(sd::memory::DEVICE, static_cast<sd::LongType>(bytes));
  if (reused != staged) THROW_EXCEPTION("dbCaptureAndReplay: the next scope did not reuse the device workspace storage");
  cudaStream_t reuseStream = workspaceStream();
  throwIfCaptureReplayFailed(sd::memory::CudaMemoryPool::memcpyAsync(reused, refill->special(), bytes,
                                                                     cudaMemcpyDeviceToDevice, reuseStream),
                             "reuse overwrite");
  requireHeldBehindGate(reuseStream, "dbCaptureAndReplay: the reusing stream ran ahead of the earlier scope's held read");
  openGateAndDrain(scenario, reuseStream);
}

// Operation 10. Device storage whose address a captured graph bakes: the pin's lease makes the next
// scope continue on fresh storage, so overwriting the next allocation with refill never reaches
// what the replays read.
void runDeviceLeasedByCapture(WorkspaceLedgerScenario& scenario, sd::DataBuffer* dst, sd::DataBuffer* src,
                              sd::DataBuffer* refill, size_t bytes, int launches) {
  scenario.workspace = new sd::memory::Workspace(static_cast<sd::LongType>(bytes), 0);
  auto* workspace = scenario.workspace;
  workspace->scopeIn();
  void* staged = workspace->allocateBytes(sd::memory::DEVICE, static_cast<sd::LongType>(bytes));
  throwIfCaptureReplayFailed(sd::memory::CudaMemoryPool::memcpyAsync(staged, src->special(), bytes,
                                                                     cudaMemcpyDeviceToDevice, scenario.stream),
                             "device staging");
  captureCopy(scenario, dst->special(), staged, bytes, cudaMemcpyDeviceToDevice);
  sd::memory::CudaMemoryPool::getInstance().pinGraphBakedAddress(staged, scenario.device);
  scenario.bakedAddress = staged;
  for (int launch = 0; launch < launches; launch++) {
    workspace->scopeOut();
    workspace->scopeIn();
    void* next = workspace->allocateBytes(sd::memory::DEVICE, static_cast<sd::LongType>(bytes));
    if (insideStorage(next, staged, bytes))
      THROW_EXCEPTION("dbCaptureAndReplay: device workspace storage a captured graph addresses was handed out again");
    if (refill != nullptr)
      throwIfCaptureReplayFailed(sd::memory::CudaMemoryPool::memcpyAsync(next, refill->special(), bytes,
                                                                         cudaMemcpyDeviceToDevice, workspaceStream()),
                                 "reuse overwrite");
    throwIfCaptureReplayFailed(cudaGraphLaunch(scenario.exec, scenario.stream), "cudaGraphLaunch");
    throwIfCaptureReplayFailed(cudaStreamSynchronize(scenario.stream), "replay synchronization");
  }
  throwIfCaptureReplayFailed(cudaStreamSynchronize(workspaceStream()), "reuse stream drain");
}

// Operation 11. Pinned host storage an upload behind the gate still reads: the scope end cannot
// prove the bytes free without waiting, so the workspace continues on fresh pinned storage, and the
// host's overwrite of the next allocation never reaches what the upload reads.
void runPinnedReuseAfterHeldRead(WorkspaceLedgerScenario& scenario, sd::DataBuffer* dst, sd::DataBuffer* src,
                                 size_t bytes) {
  scenario.workspace = new sd::memory::Workspace(0, static_cast<sd::LongType>(bytes));
  auto* workspace = scenario.workspace;
  workspace->scopeIn();
  void* staged = workspace->allocateBytes(sd::memory::HOST, static_cast<sd::LongType>(bytes));
  stageOnHost(scenario, staged, src, bytes);
  throwIfCaptureReplayFailed(cudaLaunchHostFunc(scenario.stream, StreamGate::hold, &scenario.gate), "stream gate");
  throwIfCaptureReplayFailed(sd::memory::CudaMemoryPool::memcpyAsync(dst->special(), staged, bytes,
                                                                     cudaMemcpyHostToDevice, scenario.stream),
                             "held upload");
  workspace->scopeOut();
  workspace->scopeIn();
  void* next = workspace->allocateBytes(sd::memory::HOST, static_cast<sd::LongType>(bytes));
  if (insideStorage(next, staged, bytes + sd::memory::Workspace::CANARY_SIZE))
    THROW_EXCEPTION("dbCaptureAndReplay: pinned workspace storage a pending upload reads was handed out again");
  std::memset(next, 0x5A, bytes);
  openGateAndDrain(scenario, nullptr);
}

// Operation 12. Pinned host storage a captured upload bakes: the lease swaps the workspace to fresh
// pinned storage at the next scope end, so the host's overwrite never reaches what the replays upload.
void runPinnedLeasedByCapture(WorkspaceLedgerScenario& scenario, sd::DataBuffer* dst, sd::DataBuffer* src,
                              size_t bytes, int launches) {
  scenario.workspace = new sd::memory::Workspace(0, static_cast<sd::LongType>(bytes));
  auto* workspace = scenario.workspace;
  workspace->scopeIn();
  void* staged = workspace->allocateBytes(sd::memory::HOST, static_cast<sd::LongType>(bytes));
  stageOnHost(scenario, staged, src, bytes);
  captureCopy(scenario, dst->special(), staged, bytes, cudaMemcpyHostToDevice);
  sd::memory::CudaMemoryPool::getInstance().pinGraphBakedAddress(staged, scenario.device);
  scenario.bakedAddress = staged;
  for (int launch = 0; launch < launches; launch++) {
    workspace->scopeOut();
    workspace->scopeIn();
    void* next = workspace->allocateBytes(sd::memory::HOST, static_cast<sd::LongType>(bytes));
    if (insideStorage(next, staged, bytes + sd::memory::Workspace::CANARY_SIZE))
      THROW_EXCEPTION("dbCaptureAndReplay: pinned workspace storage a captured graph addresses was handed out again");
    std::memset(next, 0x5A, bytes);
    throwIfCaptureReplayFailed(cudaGraphLaunch(scenario.exec, scenario.stream), "cudaGraphLaunch");
    throwIfCaptureReplayFailed(cudaStreamSynchronize(scenario.stream), "replay synchronization");
  }
}

void runWorkspaceLedgerScenario(sd::DataBuffer* dst, sd::DataBuffer* src, sd::DataBuffer* refill, int device,
                                int operation, int launches) {
  if (src == nullptr || src->special() == nullptr || dst->special() == nullptr)
    THROW_EXCEPTION("dbCaptureAndReplay: operations 9 to 12 need source and destination special allocations");
  const size_t bytes = static_cast<size_t>(src->getLenInBytes());
  if (bytes == 0 || bytes > static_cast<size_t>(dst->getLenInBytes()))
    THROW_EXCEPTION("dbCaptureAndReplay: operations 9 to 12 need a non-empty source no longer than the destination");
  const bool deviceOverwrite = operation == 9 || (operation == 10 && refill != nullptr);
  if (deviceOverwrite && (refill == nullptr || refill->special() == nullptr ||
                          static_cast<size_t>(refill->getLenInBytes()) < bytes))
    THROW_EXCEPTION("dbCaptureAndReplay: operations 9 and 10 overwrite from a refill special at least as long as the source");
  if ((operation == 9 || operation == 11) && launches != 1)
    THROW_EXCEPTION("dbCaptureAndReplay: operations 9 and 11 run one held read, so launches must be 1");

  WorkspaceLedgerScenario scenario;
  throwIfCaptureReplayFailed(cudaGetDevice(&scenario.originalDevice), "current device query");
  // The buffers' uploads were queued on this thread's streams; the private stream reads them.
  prepareAllDevicesForCapture("pre-scenario device preparation");
  scenario.device = device;
  throwIfCaptureReplayFailed(cudaSetDevice(device), "scenario device switch");
  throwIfCaptureReplayFailed(cudaStreamCreateWithFlags(&scenario.stream, cudaStreamNonBlocking),
                             "scenario stream creation");
  switch (operation) {
    case 9: runDeviceReuseAfterHeldRead(scenario, dst, src, refill, bytes); break;
    case 10: runDeviceLeasedByCapture(scenario, dst, src, refill, bytes, launches); break;
    case 11: runPinnedReuseAfterHeldRead(scenario, dst, src, bytes); break;
    case 12: runPinnedLeasedByCapture(scenario, dst, src, bytes, launches); break;
    default: THROW_EXCEPTION("dbCaptureAndReplay: unknown workspace scenario");
  }
  dst->writeSpecial();
}
}  // namespace

void dbCaptureAndReplay(OpaqueDataBuffer *dstBuffer, OpaqueDataBuffer *srcBuffer, OpaqueDataBuffer *refillBuffer,
                        int captureDevice, int operation, int launches) {
  if (dstBuffer == nullptr || dstBuffer->dataBuffer() == nullptr)
    THROW_EXCEPTION("dbCaptureAndReplay: destination buffer is null");
  if (operation < 0 || operation > 12) THROW_EXCEPTION("dbCaptureAndReplay: operation must be 0 to 12");
  const bool rawCopy = operation == 6 || operation == 7 || operation == 8;
  const bool copies = operation <= 1 || rawCopy;
  const bool needsSource = operation != 2 && operation != 3;
  if (needsSource && (srcBuffer == nullptr || srcBuffer->dataBuffer() == nullptr))
    THROW_EXCEPTION("dbCaptureAndReplay: every operation but 2 and 3 needs a source buffer");
  if (launches < 1) THROW_EXCEPTION("dbCaptureAndReplay: launches must be at least 1");
  auto* dst = dstBuffer->dataBuffer();
  auto* src = needsSource ? srcBuffer->dataBuffer() : nullptr;
  auto* refill = refillBuffer != nullptr ? refillBuffer->dataBuffer() : nullptr;
  if (operation == 4 && (src->primary() == nullptr || src->getLenInBytes() > dst->getLenInBytes()))
    THROW_EXCEPTION("dbCaptureAndReplay: operation 4 needs a host source no longer than the destination");
  if (operation == 5 && src->getLenInBytes() <= dst->getLenInBytes())
    THROW_EXCEPTION("dbCaptureAndReplay: operation 5 needs a source longer than the destination");
  if (rawCopy && (src->special() == nullptr || src->getLenInBytes() > dst->getLenInBytes()))
    THROW_EXCEPTION("dbCaptureAndReplay: operations 6, 7 and 8 need a source special no longer than the destination");
  // Only an expansion allocates the destination's special (from the device workspace), so every special
  // another operation writes must exist already.
  if (operation != 5 && dst->special() == nullptr)
    THROW_EXCEPTION("dbCaptureAndReplay: the destination has no special allocation, and a capture cannot allocate one");
  int deviceCount = 0;
  throwIfCaptureReplayFailed(cudaGetDeviceCount(&deviceCount), "device count query");
  if (captureDevice < 0 || captureDevice >= deviceCount)
    THROW_EXCEPTION("dbCaptureAndReplay: captureDevice is not a CUDA device");
  if (operation >= 9) {
    runWorkspaceLedgerScenario(dst, src, refill, captureDevice, operation, launches);
    return;
  }

  CapturedTransferReplay replay;
  throwIfCaptureReplayFailed(cudaGetDevice(&replay.originalDevice), "current device query");
  prepareAllDevicesForCapture("pre-capture device preparation");
  replay.captureDevice = captureDevice;
  throwIfCaptureReplayFailed(cudaSetDevice(captureDevice), "capture device switch");
  if (operation == 7) {
    // The capture device's per-thread stream, the handle a caller without a stream of its own passes.
    replay.stream = cudaStreamPerThread;
    replay.ownsStream = false;
  } else {
    throwIfCaptureReplayFailed(cudaStreamCreateWithFlags(&replay.stream, cudaStreamNonBlocking),
                               "capture stream creation");
  }
  // Snapshots and staging never need more than both buffers twice over, plus their alignment.
  const size_t srcBytes = src != nullptr ? static_cast<size_t>(src->getLenInBytes()) : 0;
  const size_t hostWorkspaceBytes = 2 * (srcBytes + static_cast<size_t>(dst->getLenInBytes())) + 4096;
  throwIfCaptureReplayFailed(cudaMallocHost(&replay.hostWorkspace, hostWorkspaceBytes),
                             "capture host workspace allocation");
  // The upload's or expansion's capture allocation: the source length plus 8, rounded up to 256.
  const bool allocatesUnderCapture = operation == 4 || operation == 5;
  const size_t deviceWorkspaceBytes = allocatesUnderCapture ? static_cast<size_t>(src->getLenInBytes()) + 512 : 0;
  if (allocatesUnderCapture) {
    auto& pool = sd::memory::CudaMemoryPool::getInstance();
    replay.deviceWorkspace = pool.allocateDirect(deviceWorkspaceBytes, captureDevice);
    if (replay.deviceWorkspace == nullptr) THROW_EXCEPTION("dbCaptureAndReplay: capture workspace allocation failed");
    pool.registerCaptureWorkspace(replay.deviceWorkspace, deviceWorkspaceBytes);
  }
  // An expansion retires this host copy into the workspace, which keeps it alive for the replays.
  void* const capturedPrimary = dst->primary();
  const size_t capturedPrimaryBytes = static_cast<size_t>(dst->getLenInBytes());

  {
    CaptureStateGuard guard(replay.stream, replay.deviceWorkspace, deviceWorkspaceBytes, replay.hostWorkspace,
                            hostWorkspaceBytes);
    // Declared after the guard so it runs first: an open capture ends before the guard frees the
    // capture's host pointers and restores the thread state.
    struct EndOpenCapture {
      CapturedTransferReplay& replay;
      ~EndOpenCapture() { replay.abandonCapture(); }
    } endOpenCapture{replay};
    // The guard's one begin: claims the stream in the pool, then begins. Released after the end (or by abandonCapture).
    throwIfCaptureReplayFailed(CaptureStateGuard::beginStreamCapture(captureDevice, replay.stream,
                                                                     cudaStreamCaptureModeThreadLocal),
                               "cudaStreamBeginCapture");
    replay.capturing = true;
    runCapturedTransfer(dst, src, operation, replay.stream);
    replay.capturing = false;
    const cudaError_t ended = cudaStreamEndCapture(replay.stream, &replay.graph);
    CaptureStateGuard::releaseStreamCapture(captureDevice, replay.stream);
    throwIfCaptureReplayFailed(ended, "cudaStreamEndCapture");
    // The replays still use whatever the capture registered for release.
    replay.capturedHostPtrs.swap(tl_capturedHostPtrs);
    guard.commit();
  }
  if (replay.graph == nullptr) THROW_EXCEPTION("dbCaptureAndReplay: the capture produced no graph");
  {
    const cudaError_t instErr = cudaGraphInstantiateWithFlags(&replay.exec, replay.graph, 0);
    sd::zluda::clearGraphInstantiateFenceAfterSuccess(instErr);
    throwIfCaptureReplayFailed(instErr, "cudaGraphInstantiateWithFlags");
  }

  sd::DataBuffer* refillTarget = copies ? src : dst;
  for (int launch = 0; launch < launches; launch++) {
    if (launch > 0 && refill != nullptr) {
      sd::DataBuffer::memcpy(refillTarget, refill, 0, 0, 0);
      prepareAllDevicesForCapture("refill synchronization");
      throwIfCaptureReplayFailed(cudaSetDevice(captureDevice), "capture device switch");
    }
    overwriteHostCopy(dst->primary(), static_cast<size_t>(dst->getLenInBytes()), dst->special());
    if (src != nullptr) overwriteHostCopy(src->primary(), static_cast<size_t>(src->getLenInBytes()), src->special());
    if (capturedPrimary != dst->primary()) overwriteHostCopy(capturedPrimary, capturedPrimaryBytes, dst->special());
    throwIfCaptureReplayFailed(cudaGraphLaunch(replay.exec, replay.stream), "cudaGraphLaunch");
    // Class (c) readback barrier on the replay stream only: the next iteration overwrites the host
    // copies on the host, and the caller inspects dst on return. Issued after the capture ended.
    throwIfCaptureReplayFailed(cudaStreamSynchronize(replay.stream), "replay synchronization");
  }
  // The replays wrote the special; the host copy holds the overwrite pattern.
  dst->writeSpecial();
  // Moves the destination out of the workspace `replay` frees, by expanding it eagerly by one element.
  if (operation == 5)
    dst->expand(static_cast<uint64_t>(dst->getLenInBytes()) + sd::DataTypeUtils::sizeOfElement(dst->getDataType()));
}

// ── Buffer coloring introspection ────────────────────────────────────────────

bool getPlanBufferColoringApplied(sd::Pointer planHandle) {
  if (planHandle == nullptr) return false;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->bufferColorMap().isApplied();
}

int getPlanBufferColoringNumColors(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->bufferColorMap().numColors();
}

sd::LongType getPlanBufferColoringBytesSaved(sd::Pointer planHandle) {
  if (planHandle == nullptr) return 0;
  return static_cast<sd::LongType>(
      reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->bufferColorMap().estimatedBytesSaved());
}

int getPlanSlotColor(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -1;
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->bufferColorMap().colorOf(slotIdx);
}

// ── Buffer pool introspection ────────────────────────────────────────────────

sd::LongType getBufferPoolPooledBytes(int deviceId) {
  return static_cast<sd::LongType>(DspBufferPool::forDevice(deviceId).pooledBytes());
}

int getBufferPoolPooledCount(int deviceId) {
  return DspBufferPool::forDevice(deviceId).pooledCount();
}

sd::LongType getBufferPoolTotalAcquired(int deviceId) {
  return static_cast<sd::LongType>(DspBufferPool::forDevice(deviceId).totalAcquired());
}

sd::LongType getBufferPoolTotalReused(int deviceId) {
  return static_cast<sd::LongType>(DspBufferPool::forDevice(deviceId).totalReused());
}

// ── Sync-free buffer fingerprint ring ────────────────────────────────────────

void drainPlanFingerprintRing(sd::Pointer planHandle) {
  if (planHandle == nullptr) return;
  reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->drainFingerprintRingPublic();
}

const char* getPlanFingerprintJson(sd::Pointer planHandle) {
  if (planHandle == nullptr) return "null";
  return reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->getFingerprintJson();
}

// FrozenPlan API v1 - cache invalidation marker
