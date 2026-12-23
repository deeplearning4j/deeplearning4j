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

// cuBLAS workspace management for NativeDynamicShapePlan.
// Separated into a .cu file because cublas_v2.h includes cuda_fp16.h which
// defines __half with constructors/members that conflict with our float16.h
// when compiled by g++ (non-nvcc). This file is compiled by nvcc where both
// __half definitions are compatible.

#include <graph/NativeDynamicShapePlan.h>
#include <graph/ModeContract.h>
#include <graph/DspDiagnostics.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <memory/cuda/DeviceAllocationFailureCounters.h>
#include <system/Environment.h>
#include <cublas_v2.h>
#include <execution/ZludaRuntime.h>
#include <helpers/cublasHelper.h>

namespace sd {

namespace graph {

namespace {

// The numeric configuration a plan applies to the cuBLAS handle its GEMMs run on, for warmup and capture alike so both
// select the same algorithms: atomics never allowed, because a routine that accumulates through atomic adds sums in
// whatever order its blocks finish and its bits would differ between replays, and the math mode the execution mode's
// determinism contract asks for. Where the runtime does not expose the atomics knob (ZLUDA) there is nothing to set.
// The atomics call is first because it is the one that can throw: a failure leaves the handle as it was.
void configurePlanCublasNumerics(cublasHandle_t handle, bool deterministic) {
  if (zluda::supportsCublasAtomicsMode()) {
    const cublasStatus_t status = cublasSetAtomicsMode(
        handle, deterministic ? CUBLAS_ATOMICS_NOT_ALLOWED : CUBLAS_ATOMICS_ALLOWED);
    if (status != CUBLAS_STATUS_SUCCESS) {
      DSP_THROW(EXECUTE, "DSP plan could not configure cuBLAS atomics; cublasSetAtomicsMode status [%d]",
                static_cast<int>(status));
    }
  }
  // ZLUDA has no PEDANTIC math mode (supportsCublasPedanticMathMode: the FromCuda translation has only
  // DEFAULT and TF32 arms), so the set below returns NOT_SUPPORTED there and the plan's GEMMs keep the
  // handle's previous mode — the GEMM stays VENDOR-ordered (nativeContractionOrder), never assumed deterministic.
  if (!zluda::supportsCublasPedanticMathMode()) {
    DSP_DIAG(EXECUTE, "CUBLAS_HANDLE_MODE: ZLUDA declines the plan's PEDANTIC math mode; the GEMMs run "
             "with the handle's previous mode while the plan executes");
  }
  cublasSetMathMode(handle, zluda::cublasHandleMathMode(deterministic ? CUBLAS_PEDANTIC_MATH : CUBLAS_DEFAULT_MATH));
}

}  // namespace

void NativeDynamicShapePlan::ensureCublasWorkspace(size_t minBytes) {
  int deviceId = 0;
  if (cudaGetDevice(&deviceId) != cudaSuccess)
    THROW_EXCEPTION("cuBLAS workspace device query failed");
  // Each captured graph retains a device-local workspace address. Selecting
  // another GPU must not reuse or free the first GPU's captured allocation.
  auto& workspace = cublasWorkspaces_[deviceId];
  cublasWorkspaceBuffer_ = workspace.first;
  cublasWorkspaceSize_ = workspace.second;
  cublasWorkspaceDevice_ = deviceId;
  if (cublasWorkspaceBuffer_ != nullptr && cublasWorkspaceSize_ >= minBytes) return;
  auto& pool = memory::CudaMemoryPool::getInstance();

  // Free old workspace if it exists
  if (cublasWorkspaceBuffer_ != nullptr) {
    pool.free(cublasWorkspaceBuffer_, deviceId);
    cublasWorkspaceBuffer_ = nullptr;
    cublasWorkspaceSize_ = 0;
    cublasWorkspaceDevice_ = -1;
    workspace = {nullptr, 0};
  }

  // Allocate workspace on the current device.
  // allocateDirect: this buffer is set on the cuBLAS handle before CUDA graph capture
  // and baked as a workspace pointer into captured GEMM nodes — it must survive across
  // capture/replay cycles without going through the async pool.
  cublasWorkspaceBuffer_ = pool.allocateDirect(minBytes, deviceId);
  if (cublasWorkspaceBuffer_ == nullptr && !tl_graphExecutionActive) {
    // The pool may hold what is missing reserved but unused: give it back and
    // try once more. (Trimming synchronizes streams, which capture forbids.)
    pool.trimPool(deviceId);
    cublasWorkspaceBuffer_ = pool.allocateDirect(minBytes, deviceId);
  }
  if (cublasWorkspaceBuffer_ == nullptr) {
    // Without its workspace a plan's GEMMs are wrong rather than slow: pedantic
    // math picks an algorithm that returns zeros for FP16, and a capture would
    // record cuBLAS's own allocations into the graph. That makes this fatal
    // rather than a silent degraded-execution fallback; record the failure
    // first so NativeOps getCublasWorkspaceAllocationFailureCount still
    // reflects it for diagnostics/tests before the throw below.
    memory::recordCublasWorkspaceAllocationFailure(deviceId);
    DSP_DIAG(MEMORY, "failed to allocate cuBLAS workspace (%zu bytes) on device %d",
             minBytes, deviceId);
    const std::string message = "DSP plan could not allocate its cuBLAS workspace of " +
                                std::to_string(minBytes / (1024 * 1024)) + " MB on device " +
                                std::to_string(deviceId) + ": out of device memory";
    THROW_EXCEPTION(message.c_str());
  }
  cublasWorkspaceSize_ = minBytes;
  cublasWorkspaceDevice_ = deviceId;  // record alloc device for safe teardown free
  workspace = {cublasWorkspaceBuffer_, cublasWorkspaceSize_};
  DSP_DIAG(MEMORY, "allocated cuBLAS workspace: %zu MB",
           minBytes / (1024 * 1024));
}

void NativeDynamicShapePlan::releaseCublasWorkspaces() {
  for (const auto& entry : cublasWorkspaces_) {
    if (entry.second.first != nullptr)
      memory::CudaMemoryPool::getInstance().free(entry.second.first, entry.first);
  }
  cublasWorkspaces_.clear();
  cublasWorkspaceBuffer_ = nullptr;
  cublasWorkspaceSize_ = 0;
  cublasWorkspaceDevice_ = -1;
}

void NativeDynamicShapePlan::setCublasWorkspaceForCapture(void* stream) {
  // Get the cuBLAS handle for the current device.
  // CublasHelper::handle() returns void* which is cublasHandle_t* (pointer to the handle).
  auto* handlePtr = reinterpret_cast<cublasHandle_t*>(CublasHelper::getInstance().handle());
  if (handlePtr == nullptr) {
    DSP_DIAG(EXECUTE, "setCublasWorkspaceForCapture: cuBLAS handle is NULL — cannot configure");
    return;
  }

  // ── Workspace configuration ───────────────────────────────────────────────
  // Provide explicit workspace to prevent per-GEMM MemAlloc/MemFree graph nodes.
  // Allocated before the handle is touched: ensureCublasWorkspace throws when
  // the device cannot hold it.
  bool useCublasWorkspace = sd::Environment::getInstance().cublasCaptureWorkspace();
  if (useCublasWorkspace) {
    ensureCublasWorkspace(sd::Environment::getInstance().dspCublasWorkspaceMb() * 1024ULL * 1024ULL);
  }

  // CUDA graph capture bakes cuBLAS GEMM algorithm choices into the graph.
  // Honor the execution-mode determinism contract during both warmup and capture
  // so captured and live paths cannot diverge numerically. Applied before the
  // stream is set below because it can throw. When cublasTf32Enabled() is
  // explicitly opted in (applyOptimalLLMConfig / BenchmarkConfig.optimal), leave
  // the handle in DEFAULT math so TF32/FP16 Tensor Core GEMMs stay enabled in
  // the captured graph while keeping tl_cublasLtDisabled=true for capture safety.
  const bool deterministic = ModeContract::forMode(graphExecutionMode_).requiresDeterministicCublas &&
                             !sd::Environment::getInstance().cublasTf32Enabled();
  configurePlanCublasNumerics(*handlePtr, deterministic);

  cudaStream_t resolvedStream = stream != nullptr ? *static_cast<cudaStream_t*>(stream) : nullptr;
  DSP_DIAG(EXECUTE, "setCublasWorkspaceForCapture: setting cuBLAS stream=%p (from void*=%p) "
           "tl_graphExecutionActive=%d tl_cublasLtDisabled=%d",
           (void*)resolvedStream, stream, (int)tl_graphExecutionActive, (int)tl_cublasLtDisabled);

  // Set the cuBLAS handle to use the capture stream so GEMM ops are recorded
  // into the graph on the correct stream.
  cublasSetStream_v2(*handlePtr, resolvedStream);
  tl_cublasLtDisabled = true;

  if (useCublasWorkspace) {
    cublasSetWorkspace(*handlePtr, cublasWorkspaceBuffer_, cublasWorkspaceSize_);
    tl_cublasWorkspacePtr = cublasWorkspaceBuffer_;
    tl_cublasWorkspaceSize = cublasWorkspaceSize_;
    DSP_DIAG(EXECUTE, "setCublasWorkspaceForCapture: %s + workspace SET buffer=%p size=%zuMB "
             "tl_cublasLtDisabled=1",
             deterministic ? "PEDANTIC_MATH" : "DEFAULT_MATH",
             cublasWorkspaceBuffer_, cublasWorkspaceSize_ / (1024*1024));
  } else {
    cublasSetWorkspace(*handlePtr, nullptr, 0);
    tl_cublasWorkspacePtr = nullptr;
    tl_cublasWorkspaceSize = 0;
    DSP_DIAG(EXECUTE, "setCublasWorkspaceForCapture: %s + workspace DISABLED "
             "tl_cublasLtDisabled=1",
             deterministic ? "PEDANTIC_MATH" : "DEFAULT_MATH");
  }
}

void NativeDynamicShapePlan::setCublasWorkspaceForWarmup() {
  auto* handlePtr = reinterpret_cast<cublasHandle_t*>(CublasHelper::getInstance().handle());
  if (handlePtr == nullptr) return;

  // Warmup must use the SAME cuBLAS settings as capture so that cuBLAS selects
  // identical GEMM algorithms. Algorithm selection depends on math mode and
  // workspace availability — any mismatch means the warmup pre-allocates output
  // buffers with one algorithm's layout but capture records a different algorithm,
  // causing shape/result divergence on replay.
  //
  // Workspace: match capture's workspace configuration, allocated before the
  // handle is touched (ensureCublasWorkspace throws when it cannot be).
  bool useCublasWorkspace = sd::Environment::getInstance().cublasCaptureWorkspace();
  if (useCublasWorkspace) {
    ensureCublasWorkspace(sd::Environment::getInstance().dspCublasWorkspaceMb() * 1024ULL * 1024ULL);
  }

  const bool deterministic = ModeContract::forMode(graphExecutionMode_).requiresDeterministicCublas &&
                             !sd::Environment::getInstance().cublasTf32Enabled();
  configurePlanCublasNumerics(*handlePtr, deterministic);
  tl_cublasLtDisabled = true;

  if (useCublasWorkspace) {
    cublasSetWorkspace(*handlePtr, cublasWorkspaceBuffer_, cublasWorkspaceSize_);
    tl_cublasWorkspacePtr = cublasWorkspaceBuffer_;
    tl_cublasWorkspaceSize = cublasWorkspaceSize_;
  } else {
    cublasSetWorkspace(*handlePtr, nullptr, 0);
    tl_cublasWorkspacePtr = nullptr;
    tl_cublasWorkspaceSize = 0;
  }
}

void NativeDynamicShapePlan::restoreCublasWorkspaceAfterCapture(void* stream) {
  // Reset cuBLAS to use its own internal workspace allocation again.
  auto* handlePtr = reinterpret_cast<cublasHandle_t*>(CublasHelper::getInstance().handle());
  if (handlePtr == nullptr) {
    DSP_DIAG(EXECUTE, "restoreCublasWorkspaceAfterCapture: cuBLAS handle is NULL — cannot restore");
    return;
  }

  DSP_DIAG(EXECUTE, "restoreCublasWorkspaceAfterCapture: clearing cuBLAS workspace "
           "(was ptr=%p size=%zu) tl_graphExecutionActive=%d tl_cublasLtDisabled=%d",
           (void*)tl_cublasWorkspacePtr, tl_cublasWorkspaceSize,
           (int)tl_graphExecutionActive, (int)tl_cublasLtDisabled);

  cublasSetWorkspace(*handlePtr, nullptr, 0);

  // cuBLAS math mode for live gap ops after capture ends:
  // For modes with requiresDeterministicCublas=true (AUTO), platformBeginExecution
  // or platformSetDeterministicCublas already sets PEDANTIC for live execution.
  // Captured CUDA graphs are immune to runtime math mode — they replay the exact
  // algorithms selected at capture time.
  //
  // platformEndExecution restores the cuBLAS math mode to DEFAULT at plan end.
  if (!ModeContract::forMode(graphExecutionMode_).requiresDeterministicCublas) {
    tl_cublasLtDisabled = false;
  }

  // Clear thread-locals so MmulHelper stops re-applying workspace
  tl_cublasWorkspacePtr = nullptr;
  tl_cublasWorkspaceSize = 0;
}

}  // namespace graph
}  // namespace sd
