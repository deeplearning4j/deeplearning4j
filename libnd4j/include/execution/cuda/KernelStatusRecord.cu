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
// CUDA owner of the per-device kernel status record (execution/KernelStatusRecord.h).
//
// Same mechanics as the plan-owned kv_scatter runtime (helpers/cuda/kv_scatter.cu): device words, a
// pinned host mirror, an asynchronous publication (D2H + event) and a non-blocking consume that is a
// cudaEventQuery. Nothing here waits on the host.
//
// Ordering. Producers launch on any stream and are not ordered against the record's management: a
// publication copies whatever the words hold at that point of its stream, and the first failure is
// sticky, so a publication that runs early only delays a failure to a later one. The only write that
// can lose data is the clear after a consume; publications and consumes on another stream wait for
// that clear (and stop waiting once it has completed). Two failures on two streams racing a consume
// can lose the second one; the first is reported and fails its op either way.
//
// A record lives as long as the process, like the managed LaunchContext that holds it.
//
#include <execution/KernelStatusRecord.h>
#include <execution/LaunchContext.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>

#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>

namespace sd {

namespace {

constexpr size_t KERNEL_STATUS_BYTES = sizeof(int32_t) * KERNEL_STATUS_WORDS;

void kernelStatusCheck(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("kernel status record: ") + what + " failed: " +
                             cudaGetErrorString(status));
  }
}

cudaStream_t kernelStatusStream(LaunchContext* context, void* streamPtr) {
  if (streamPtr != nullptr) return *static_cast<cudaStream_t*>(streamPtr);
  cudaStream_t* stream = context->getCudaStream();
  if (stream == nullptr) THROW_EXCEPTION("kernel status record: the LaunchContext has no CUDA stream");
  return *stream;
}

}  // namespace

class KernelStatusRecord {
 public:
  KernelStatusRecord(int deviceId, cudaStream_t stream) : deviceId_(deviceId) {
    try {
      words_ = static_cast<int32_t*>(memory::CudaMemoryPool::getInstance().allocateDirect(KERNEL_STATUS_BYTES, deviceId));
      if (words_ == nullptr) throw std::runtime_error("kernel status record: device words allocation failed");
      host_ = static_cast<int32_t*>(memory::CudaMemoryPool::getInstance().allocatePinnedHost(KERNEL_STATUS_BYTES));
      if (host_ == nullptr) throw std::runtime_error("kernel status record: pinned mirror allocation failed");
      for (int i = 0; i < KERNEL_STATUS_WORDS; ++i) host_[i] = KERNEL_STATUS_OK;
      kernelStatusCheck(cudaEventCreateWithFlags(&publishEvent_, cudaEventDisableTiming), "publish event create");
      kernelStatusCheck(cudaEventCreateWithFlags(&clearEvent_, cudaEventDisableTiming), "clear event create");
      clearLocked(stream);
    } catch (...) {
      release();
      throw;
    }
  }

  int32_t* deviceWords() const { return words_; }

  bool hasPendingPublish() const { return publishPending_.load(std::memory_order_acquire); }

  void publish(cudaStream_t stream) {
    // Capture authority before anything else (the stream predicate of DebugHelper, INC-30effbd0a500): no event
    // query, copy or event record is issued while the stream is being captured. A replay publishes at the plan exit.
    if (DebugHelper::streamIsBeingCaptured(&stream)) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (publishPending_.load(std::memory_order_relaxed)) {
      const cudaError_t query = cudaEventQuery(publishEvent_);
      if (query == cudaErrorNotReady) return;
      kernelStatusCheck(query, "publish event query");
      // The landed snapshot was not consumed yet; a fresher one supersedes it (the record is sticky).
    }
    orderAfterClearLocked(stream);
    kernelStatusCheck(memory::CudaMemoryPool::memcpyAsync(host_, words_, KERNEL_STATUS_BYTES, cudaMemcpyDeviceToHost, stream),
                      "publish copy");
    kernelStatusCheck(cudaEventRecord(publishEvent_, stream), "publish event record");
    publishPending_.store(true, std::memory_order_release);
  }

  bool consume(cudaStream_t stream, KernelStatusReport& report) {
    // No publication outstanding: nothing to look at (an atomic load, no CUDA call).
    if (!publishPending_.load(std::memory_order_acquire)) return false;
    // Capture authority before any query (the stream predicate of DebugHelper, INC-30effbd0a500): while the stream
    // is being captured the event is not queried and the record not cleared; a landed failure stays for the next
    // consumer that is not capturing.
    if (DebugHelper::streamIsBeingCaptured(&stream)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!publishPending_.load(std::memory_order_relaxed)) return false;
    const cudaError_t query = cudaEventQuery(publishEvent_);
    if (query == cudaErrorNotReady) return false;
    kernelStatusCheck(query, "publish event query");
    const KernelStatusReport landed = decodeKernelStatus(host_);
    if (landed.code == KERNEL_STATUS_OK) {
      publishPending_.store(false, std::memory_order_release);
      return false;
    }
    if (landed.code == KERNEL_STATUS_CLAIMED) {
      // A writer on another stream was filling the record when it was copied: the next publication
      // carries the complete failure.
      publishPending_.store(false, std::memory_order_release);
      return false;
    }
    orderAfterClearLocked(stream);
    // The publication that carried the failure has completed, so the kernel that recorded it has too.
    clearLocked(stream);
    publishPending_.store(false, std::memory_order_release);
    report = landed;
    return true;
  }

 private:
  void clearLocked(cudaStream_t stream) {
    kernelStatusCheck(memory::CudaMemoryPool::memsetAsync(words_, 0, KERNEL_STATUS_BYTES, stream), "record clear");
    kernelStatusCheck(cudaEventRecord(clearEvent_, stream), "clear event record");
    clearStream_ = stream;
    clearPending_ = true;
  }

  void orderAfterClearLocked(cudaStream_t stream) {
    if (!clearPending_) return;
    const cudaError_t query = cudaEventQuery(clearEvent_);
    if (query == cudaSuccess) {
      clearPending_ = false;
      return;
    }
    if (query != cudaErrorNotReady) kernelStatusCheck(query, "clear event query");
    if (clearStream_ != stream) {
      kernelStatusCheck(cudaStreamWaitEvent(stream, clearEvent_, 0), "clear dependency");
    }
  }

  void release() {
    if (publishEvent_ != nullptr) cudaEventDestroy(publishEvent_);
    if (clearEvent_ != nullptr) cudaEventDestroy(clearEvent_);
    if (words_ != nullptr) memory::CudaMemoryPool::getInstance().free(words_, deviceId_);
    if (host_ != nullptr) memory::CudaMemoryPool::getInstance().freePinnedHost(host_);
    publishEvent_ = nullptr;
    clearEvent_ = nullptr;
    words_ = nullptr;
    host_ = nullptr;
  }

  int deviceId_ = -1;
  int32_t* words_ = nullptr;
  int32_t* host_ = nullptr;
  cudaEvent_t publishEvent_ = nullptr;
  cudaEvent_t clearEvent_ = nullptr;
  cudaStream_t clearStream_ = nullptr;
  bool clearPending_ = false;
  std::atomic<bool> publishPending_{false};
  std::mutex mutex_;
};

KernelStatusRecord* createKernelStatusRecord(int deviceId, void* streamValue) {
  return new KernelStatusRecord(deviceId, static_cast<cudaStream_t>(streamValue));
}

int32_t* kernelStatusDeviceWords(LaunchContext* context) {
  if (context == nullptr) context = LaunchContext::defaultContext();
  return context->kernelStatusRecord(true)->deviceWords();
}

bool consumeKernelStatus(LaunchContext* context, void* streamPtr, KernelStatusReport& report) {
  if (context == nullptr) context = LaunchContext::defaultContext();
  KernelStatusRecord* record = context->kernelStatusRecord(false);
  if (record == nullptr || !record->hasPendingPublish()) return false;
  return record->consume(kernelStatusStream(context, streamPtr), report);
}

// The capture check of surfacing is consume's: DebugHelper::streamIsBeingCaptured on the context's stream, before
// the event query.
void surfaceKernelStatus(LaunchContext* context) {
  KernelStatusReport report;
  if (consumeKernelStatus(context, nullptr, report)) throwKernelStatus(report);
}

void publishKernelStatus(LaunchContext* context, void* streamPtr) {
  if (context == nullptr) context = LaunchContext::defaultContext();
  KernelStatusRecord* record = context->kernelStatusRecord(false);
  if (record == nullptr) return;
  record->publish(kernelStatusStream(context, streamPtr));
}

}  // namespace sd
