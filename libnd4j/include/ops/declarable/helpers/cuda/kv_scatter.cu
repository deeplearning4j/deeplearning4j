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

#include <ops/declarable/helpers/kv_scatter.h>
#include <ops/declarable/helpers/kv_window.h>
#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <execution/cuda/LaunchDims.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspVerifyUtils.h>
#include <array/DataTypeUtils.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

template <typename T>
SD_DEVICE SD_INLINE void kvCopySlice(const T* __restrict__ src, T* __restrict__ dst, const LongType dim) {
    const size_t totalBytes = static_cast<size_t>(dim) * sizeof(T);
    if ((totalBytes & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(src) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
        const LongType vecCount = static_cast<LongType>(totalBytes >> 4);
        const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
        for (LongType d = threadIdx.x; d < vecCount; d += blockDim.x) {
            dst4[d] = src4[d];
        }
        return;
    }
    for (LongType d = threadIdx.x; d < dim; d += blockDim.x) {
        dst[d] = src[d];
    }
}

/**
 * CUDA kernel: copies present[b, h, lastPos, :] -> output[b, h, cachePos, :]
 *
 * Grid: one block per (batch, head) slice
 * Block: 256 threads, vectorized 16-byte uint4 copy when aligned (headDim=64/128/256)
 */
template <typename T>
SD_KERNEL void kvScatterKernel(const T* __restrict__ present,
                                 T* __restrict__ output,
                                 const LongType batch,
                                 const LongType heads,
                                 const LongType srcSeqLen,
                                 const LongType dstSeqLen,
                                 const LongType dim,
                                 const LongType lastPos,
                                 const LongType cachePos) {
    // Each block handles one (batch, head) slice
    auto slice = blockIdx.x;
    auto b = slice / heads;
    auto h = slice % heads;

    auto srcOffset = b * heads * srcSeqLen * dim + h * srcSeqLen * dim + lastPos * dim;
    auto dstOffset = b * heads * dstSeqLen * dim + h * dstSeqLen * dim + cachePos * dim;

    kvCopySlice<T>(present + srcOffset, output + dstOffset, dim);
}

template <typename T>
static void kvScatterCudaLauncher(const cudaStream_t* stream,
                                   const void* vPresent, void* vOutput,
                                   LongType batch, LongType heads,
                                   LongType srcSeqLen, LongType dstSeqLen,
                                   LongType dim, LongType lastPos,
                                   LongType cachePos) {
    auto present = reinterpret_cast<const T*>(vPresent);
    auto output = reinterpret_cast<T*>(vOutput);

    auto numSlices = batch * heads;
    dim3 launchDims = getLaunchDims("kv_scatter");

    kvScatterKernel<T><<<numSlices, launchDims.y, launchDims.z, *stream>>>(
        present, output, batch, heads, srcSeqLen, dstSeqLen, dim, lastPos, cachePos);
    DebugHelper::checkGlobalErrorCode("kvScatter kernel failed");
}

BUILD_SINGLE_TEMPLATE(void kvScatterCudaLauncher, (const cudaStream_t* stream, const void* vPresent, void* vOutput, LongType batch, LongType heads, LongType srcSeqLen, LongType dstSeqLen, LongType dim, LongType lastPos, LongType cachePos), SD_FLOAT_TYPES);
template void kvScatterCudaLauncher<uint8_t>(const cudaStream_t* stream, const void* vPresent, void* vOutput, LongType batch, LongType heads, LongType srcSeqLen, LongType dstSeqLen, LongType dim, LongType lastPos, LongType cachePos);

void kvScatter(NDArray* present, NDArray* output,
               LongType cachePos, LaunchContext* context) {
    auto stream = context->getCudaStream();

    auto batch = present->sizeAt(0);
    auto heads = present->sizeAt(1);
    auto srcSeqLen = present->sizeAt(2);
    auto dstSeqLen = output->sizeAt(2);
    auto dim = present->sizeAt(3);
    auto lastPos = srcSeqLen - 1;

    NDArray::prepareSpecialUse({output}, {present});

    const DataType dtype = present->dataType();
    if (dtype == DataType::FLOAT8 || dtype == DataType::FLOAT8_E5M2) {
        kvScatterCudaLauncher<uint8_t>(stream, present->specialBuffer(), output->specialBuffer(),
                                       batch, heads, srcSeqLen, dstSeqLen, dim, lastPos, cachePos);
    } else {
        BUILD_SINGLE_SELECTOR(dtype, kvScatterCudaLauncher,
                              (stream, present->specialBuffer(), output->specialBuffer(),
                               batch, heads, srcSeqLen, dstSeqLen, dim, lastPos, cachePos),
                              SD_FLOAT_TYPES);
    }

    NDArray::registerSpecialUse({output}, {present});
}

// ═══════════════════════════════════════════════════════════════════════════════
// Batched KV scatter: single kernel launch for all mappings
// ═══════════════════════════════════════════════════════════════════════════════

/**
 * Batched kernel: each block handles one (mapping, head) pair.
 * Grid: total_slices = sum(entries[i].heads) across all entries
 * Block: 256 threads, grid-stride over dim
 */
template <typename T>
SD_KERNEL void kvScatterBatchedKernel(const KvScatterEntry* __restrict__ entries,
                                        const int* __restrict__ entrySliceOffsets,
                                        int numEntries,
                                        int totalSlices) {
    int globalSlice = blockIdx.x;
    if (globalSlice >= totalSlices) return;

    // Binary search for the entry this block belongs to
    int lo = 0, hi = numEntries - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (entrySliceOffsets[mid + 1] <= globalSlice) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int entryIdx = lo;
    const KvScatterEntry& e = entries[entryIdx];

    int localSlice = globalSlice - entrySliceOffsets[entryIdx];
    auto h = static_cast<LongType>(localSlice);

    auto srcOffset = h * e.srcSeqLen * e.dim + e.lastPos * e.dim;
    auto dstOffset = h * e.dstSeqLen * e.dim + e.cachePos * e.dim;

    auto* src = reinterpret_cast<const T*>(e.srcPtr);
    auto* dst = reinterpret_cast<T*>(e.dstPtr);

    kvCopySlice<T>(src + srcOffset, dst + dstOffset, e.dim);
}

// Device copies of a batched-scatter call's entry table and slice offsets.
//
// Eager execution reuses grow-only thread-local tables (no per-step allocation) homed on the
// stream/device that first used them: a re-upload on that stream is ordered after the previous
// call's kernel, and a regrow frees the old tables stream-ordered on that same stream.
// A call on any other stream/device, or under CUDA graph capture, uploads through
// PointersManager::replicatePointer instead. That path stages the host tables (pinned ring when
// eager; capture host workspace under capture, so the recorded H2D never reads a dead host
// vector) and owns the device copies for exactly as long as the kernel / captured graph needs
// them, so a later regrow can never free a table that a captured graph still references and a
// second stream can never overwrite a table an in-flight kernel is reading.
template <typename Entry>
struct KvScatterTables {
    Entry* entries = nullptr;
    int* offsets = nullptr;
    int capacity = 0;
    cudaStream_t stream = nullptr;
    int device = -1;
};

// SWEPT for the thread-exit CUDA-call-in-destructor hazard (see
// helpers/cuda/ThreadCudaHandleRetirement.h): KvScatterTables has no custom destructor — a plain
// aggregate of raw pointers/scalars. The implicit destructor at thread exit touches no CUDA API;
// an unconsumed table's device pointers just leak silently. Safe as-is; no retire-pattern fix
// needed.
static thread_local KvScatterTables<KvScatterEntry> tl_staticTables;

template <typename Entry>
static void uploadKvScatterTables(KvScatterTables<Entry>& cache, PointersManager& manager,
                                  cudaStream_t* stream, const Entry* entries,
                                  const std::vector<int>& offsets, int numEntries,
                                  const Entry*& dEntries, const int*& dOffsets, const char* what) {
    const size_t entryBytes = static_cast<size_t>(numEntries) * sizeof(Entry);
    const size_t offsetBytes = static_cast<size_t>(numEntries + 1) * sizeof(int);
    const int deviceId = sd::AffinityManager::currentDeviceId();
    const bool homedHere = cache.entries == nullptr || (cache.stream == *stream && cache.device == deviceId);

    if (DebugHelper::streamIsBeingCaptured(stream) || !homedHere) {
        dEntries = reinterpret_cast<const Entry*>(manager.replicatePointer(entries, entryBytes));
        dOffsets = reinterpret_cast<const int*>(manager.replicatePointer(offsets.data(), offsetBytes));
        return;
    }

    if (numEntries > cache.capacity) {
        auto& pool = sd::memory::CudaMemoryPool::getInstance();
        if (cache.entries != nullptr) pool.free(cache.entries, cache.device, cache.stream);
        if (cache.offsets != nullptr) pool.free(cache.offsets, cache.device, cache.stream);
        cache = KvScatterTables<Entry>();
        auto newEntries = reinterpret_cast<Entry*>(pool.allocate(entryBytes, deviceId, *stream));
        auto newOffsets = reinterpret_cast<int*>(pool.allocate(offsetBytes, deviceId, *stream));
        if (newEntries == nullptr || newOffsets == nullptr) {
            if (newEntries != nullptr) pool.free(newEntries, deviceId, *stream);
            if (newOffsets != nullptr) pool.free(newOffsets, deviceId, *stream);
            std::string msg = std::string(what) + ": cannot allocate device scatter tables";
            THROW_EXCEPTION(msg.c_str());
        }
        cache.entries = newEntries;
        cache.offsets = newOffsets;
        cache.capacity = numEntries;
        cache.stream = *stream;
        cache.device = deviceId;
    }

    // Pageable H2D: CUDA consumes the host source before returning, so the caller's entry
    // vector and the local offsets vector may be released immediately.
    auto status = sd::memory::CudaMemoryPool::memcpyAsync(cache.entries, entries, entryBytes,
                                                          cudaMemcpyHostToDevice, *stream);
    if (status == cudaSuccess) {
        status = sd::memory::CudaMemoryPool::memcpyAsync(cache.offsets, offsets.data(), offsetBytes,
                                                         cudaMemcpyHostToDevice, *stream);
    }
    if (status != cudaSuccess) {
        std::string msg = std::string(what) + ": scatter table upload failed: " + cudaGetErrorString(status);
        THROW_EXCEPTION(msg.c_str());
    }
    dEntries = cache.entries;
    dOffsets = cache.offsets;
}

template <typename T>
static void kvScatterBatchedCudaLauncher(LaunchContext* context,
                                          const KvScatterEntry* entries, int numEntries) {
    cudaStream_t* stream = context->getCudaStream();
    // Compute prefix sums of slice counts (on host, then copy to device)
    std::vector<int> offsets(numEntries + 1);
    offsets[0] = 0;
    for (int i = 0; i < numEntries; i++) {
        offsets[i + 1] = offsets[i] + static_cast<int>(entries[i].heads);
    }
    int totalSlices = offsets[numEntries];

    PointersManager manager(context, "kvScatterBatched");
    const KvScatterEntry* dEntries = nullptr;
    const int* dOffsets = nullptr;
    uploadKvScatterTables(tl_staticTables, manager, stream, entries, offsets, numEntries,
                          dEntries, dOffsets, "kvScatterBatched");

    dim3 launchDims = getLaunchDims("kv_scatter");
    kvScatterBatchedKernel<T><<<totalSlices, launchDims.y, launchDims.z, *stream>>>(
        dEntries, dOffsets, numEntries, totalSlices);

    DebugHelper::checkGlobalErrorCode("kvScatterBatched kernel failed");
}

BUILD_SINGLE_TEMPLATE(void kvScatterBatchedCudaLauncher, (LaunchContext* context, const KvScatterEntry* entries, int numEntries), SD_FLOAT_TYPES);
template void kvScatterBatchedCudaLauncher<uint8_t>(LaunchContext* context, const KvScatterEntry* entries, int numEntries);

void kvScatterBatched(const KvScatterEntry* entries, int numEntries,
                       DataType dtype, LaunchContext* context) {
    if (numEntries == 0) return;

    if (dtype == DataType::FLOAT8 || dtype == DataType::FLOAT8_E5M2) {
        kvScatterBatchedCudaLauncher<uint8_t>(context, entries, numEntries);
        return;
    }

    BUILD_SINGLE_SELECTOR(dtype, kvScatterBatchedCudaLauncher,
                          (context, entries, numEntries),
                          SD_FLOAT_TYPES);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Checked KV scatter at a device-resident cache position
// ═══════════════════════════════════════════════════════════════════════════════
//
// The position is a caller-owned device INT64 scalar that only the device reads
// and advances: the scatter kernel range-checks it against each static cache's
// sequence length and, instead of writing out of bounds, records the first
// failure in a sticky device status record (see KV_SCATTER_STATUS_WORDS). The
// advance is a one-thread kernel on the same stream. The pair table travels BY
// VALUE as a kernel parameter, so a step uploads nothing and the launches are
// capture-safe.

using sd::memory::CudaMemoryPool;

namespace {

constexpr int KV_CHECKED_MAX_PAIRS = 24;

struct KvCheckedPair {
  const void* src;
  void* dst;
  LongType heads;
  LongType rows;  // batch * heads
  LongType dim;
  LongType lastPos;
  LongType dstSeqLen;
  LongType srcStride[4];
  LongType dstStride[4];
};

struct KvCheckedBatch {
  KvCheckedPair pairs[KV_CHECKED_MAX_PAIRS];
  int count;
};

// Kernel parameters are limited to 4 KiB: the batch plus the position/status pointers.
static_assert(sizeof(KvCheckedBatch) + 2 * sizeof(void*) <= 4096,
              "KvCheckedBatch must fit the CUDA kernel parameter limit");

template <typename W>
SD_KERNEL void kvScatterCheckedKernel(KvCheckedBatch batch, const LongType* __restrict__ position,
                                      int32_t* __restrict__ status) {
  const int pairIndex = static_cast<int>(blockIdx.y);
  if (pairIndex >= batch.count) return;
  const KvCheckedPair& p = batch.pairs[pairIndex];
  const LongType pos = *position;
  if (pos < 0 || pos >= p.dstSeqLen) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      recordKernelStatus(status, KV_SCATTER_STATUS_POSITION_OUT_OF_RANGE, pos, p.dstSeqLen);
    }
    return;
  }
  const W* src = reinterpret_cast<const W*>(p.src);
  W* dst = reinterpret_cast<W*>(p.dst);
  const LongType total = p.rows * p.dim;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step) {
    const LongType d = i % p.dim;
    const LongType row = i / p.dim;
    const LongType b = row / p.heads;
    const LongType h = row % p.heads;
    dst[b * p.dstStride[0] + h * p.dstStride[1] + pos * p.dstStride[2] + d * p.dstStride[3]] =
        src[b * p.srcStride[0] + h * p.srcStride[1] + p.lastPos * p.srcStride[2] + d * p.srcStride[3]];
  }
}

SD_KERNEL void kvScatterAdvanceKernel(LongType* position) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *position += 1;
}

void kvCheckCuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("kv_scatter: ") + what + " failed: " + cudaGetErrorString(status));
  }
}

KvCheckedPair kvCheckedPairFor(NDArray* staticBuf, NDArray* present) {
  KvCheckedPair p{};
  p.src = present->specialBuffer();
  p.dst = staticBuf->specialBuffer();
  p.heads = present->sizeAt(1);
  p.rows = present->sizeAt(0) * p.heads;
  p.dim = present->sizeAt(3);
  p.lastPos = present->sizeAt(2) - 1;
  p.dstSeqLen = staticBuf->sizeAt(2);
  for (int i = 0; i < 4; ++i) {
    p.srcStride[i] = present->strideAt(i);
    p.dstStride[i] = staticBuf->strideAt(i);
  }
  return p;
}

template <typename W>
void kvLaunchCheckedChunk(const KvCheckedBatch& batch, LongType maxElements, const LongType* position,
                          int32_t* status, cudaStream_t stream) {
  dim3 launchDims = getLaunchDims("kv_scatter");
  if (maxElements <= 0 || batch.count <= 0) return;
  if (launchDims.x == 0 || launchDims.x > 2147483647u || launchDims.y == 0 || launchDims.y > 1024) {
    THROW_EXCEPTION("kv_scatter: invalid registered grid/block dimensions");
  }
  const LongType threads = static_cast<LongType>(launchDims.y);
  LongType blocks = 1 + (maxElements - 1) / threads;
  if (blocks > launchDims.x) blocks = launchDims.x;
  dim3 grid(static_cast<unsigned int>(blocks), static_cast<unsigned int>(batch.count), 1);
  kvScatterCheckedKernel<W><<<grid, static_cast<unsigned int>(threads), 0, stream>>>(batch, position, status);
  if (!DebugHelper::streamIsBeingCaptured(&stream)) kvCheckCuda(cudaGetLastError(), "checked scatter launch");
}

// Pairs are grouped by element size (the copy is a raw word move) and chunked
// KV_CHECKED_MAX_PAIRS per launch. Every launch reads the same position, so the
// whole step scatters at one position before the advance runs.
void kvLaunchChecked(const LongType* position, int32_t* status, NDArray** statics, NDArray** presents,
                     int numPairs, cudaStream_t stream) {
  const size_t widths[4] = {1, 2, 4, 8};
  for (size_t width : widths) {
    KvCheckedBatch batch{};
    LongType maxElements = 0;
    auto flush = [&]() {
      if (batch.count == 0) return;
      switch (width) {
        case 1: kvLaunchCheckedChunk<uint8_t>(batch, maxElements, position, status, stream); break;
        case 2: kvLaunchCheckedChunk<uint16_t>(batch, maxElements, position, status, stream); break;
        case 4: kvLaunchCheckedChunk<uint32_t>(batch, maxElements, position, status, stream); break;
        default: kvLaunchCheckedChunk<unsigned long long>(batch, maxElements, position, status, stream); break;
      }
      batch.count = 0;
      maxElements = 0;
    };
    for (int i = 0; i < numPairs; ++i) {
      if (DataTypeUtils::sizeOf(statics[i]->dataType()) != width) continue;
      batch.pairs[batch.count] = kvCheckedPairFor(statics[i], presents[i]);
      const LongType elements = batch.pairs[batch.count].rows * batch.pairs[batch.count].dim;
      if (elements > maxElements) maxElements = elements;
      if (++batch.count == KV_CHECKED_MAX_PAIRS) flush();
    }
    flush();
  }
}

void kvLaunchAdvance(LongType* position, cudaStream_t stream) {
  const dim3 dims = getLaunchDims("kv_scatter_advance");
  // Exactly one invocation changes the shared counter, independent of tuning.
  if (dims.x == 0 || dims.x > 2147483647u || dims.y == 0 || dims.y > 1024 || dims.z != 0) {
    THROW_EXCEPTION("kv_scatter_advance: invalid registered launch dimensions");
  }
  kvScatterAdvanceKernel<<<dims.x, dims.y, 0, stream>>>(position);
  if (!DebugHelper::streamIsBeingCaptured(&stream)) kvCheckCuda(cudaGetLastError(), "position advance launch");
}

bool kvStreamCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  kvCheckCuda(cudaStreamIsCapturing(stream, &capture), "capture status query");
  return capture != cudaStreamCaptureStatusNone;
}

}  // namespace

void kvScatterDynamic(NDArray* position, NDArray* status, NDArray** statics, NDArray** presents, int numPairs,
                      LaunchContext* context) {
  if (numPairs <= 0) return;
  std::vector<NDArray*> writes(statics, statics + numPairs);
  writes.push_back(status);
  std::vector<NDArray*> reads(presents, presents + numPairs);
  reads.push_back(position);
  // Statics are partially written: a host-dirty static must reach the device first.
  NDArray::prepareSpecialUse(writes, reads, true);
  kvLaunchChecked(reinterpret_cast<const LongType*>(position->specialBuffer()),
                  reinterpret_cast<int32_t*>(status->specialBuffer()), statics, presents, numPairs,
                  *context->getCudaStream());
  NDArray::registerSpecialUse(writes, reads);
}

void kvScatterAdvance(NDArray* position, LaunchContext* context) {
  NDArray::prepareSpecialUse({position}, {}, true);
  kvLaunchAdvance(reinterpret_cast<LongType*>(position->specialBuffer()), *context->getCudaStream());
  NDArray::registerSpecialUse({position}, {});
}

// ── Plan-owned runtime ──────────────────────────────────────────────────────────
//
// Owns the device status record, a pinned host mirror of it and the events
// that publish it without a host wait. A step publishes the status (async D2H
// + event) only when the previous publish has completed; because the device
// record is sticky until reset, a skipped publish delays — never loses — a
// failure. Poll is a cudaEventQuery. Read is the only host wait.
struct KvScatterRuntime {
  LongType* position = nullptr;
  int deviceId = -1;
  int32_t* statusDevice = nullptr;
  void* pinned = nullptr;
  int32_t* statusHost = nullptr;
  LongType* positionHost = nullptr;
  LongType* resetHost = nullptr;
  cudaEvent_t statusEvent = nullptr;
  cudaEvent_t resetEvent = nullptr;
  cudaEvent_t doneEvent = nullptr;
  cudaStream_t lastStream = nullptr;
  bool statusPending = false;
  bool resetPending = false;
  bool doneRecorded = false;
  KvScatterStatusReport last;
  std::mutex mutex;
};

namespace {

constexpr size_t KV_STATUS_BYTES = sizeof(int32_t) * KV_SCATTER_STATUS_WORDS;

void kvRecordDone(KvScatterRuntime* rt, cudaStream_t stream) {
  if (kvStreamCapturing(stream)) return;
  kvCheckCuda(cudaEventRecord(rt->doneEvent, stream), "completion event record");
  rt->doneRecorded = true;
  rt->lastStream = stream;
}

// Every control/scatter call may arrive on a different stream. Order its
// accesses after the runtime's last writer without a host wait. This also
// protects the single pinned mirror against overlapping cross-stream copies.
void kvOrderRuntime(KvScatterRuntime* rt, cudaStream_t stream) {
  if (rt->doneRecorded && rt->lastStream != stream) {
    kvCheckCuda(cudaStreamWaitEvent(stream, rt->doneEvent, 0), "runtime writer dependency");
  }
}

// Consume a completed publish. Returns without blocking while it is in flight.
void kvConsumePublishLocked(KvScatterRuntime* rt) {
  if (!rt->statusPending) return;
  const cudaError_t query = cudaEventQuery(rt->statusEvent);
  if (query == cudaErrorNotReady) return;
  kvCheckCuda(query, "status event query");
  rt->statusPending = false;
  const KvScatterStatusReport report = decodeKernelStatus(rt->statusHost);
  if (report.code != KV_SCATTER_STATUS_OK && rt->last.code == KV_SCATTER_STATUS_OK) rt->last = report;
}

void kvPublishStatusLocked(KvScatterRuntime* rt, cudaStream_t stream) {
  kvConsumePublishLocked(rt);
  if (rt->statusPending || kvStreamCapturing(stream)) return;
  kvCheckCuda(CudaMemoryPool::memcpyAsync(rt->statusHost, rt->statusDevice, KV_STATUS_BYTES,
                                          cudaMemcpyDeviceToHost, stream),
              "status publish copy");
  kvCheckCuda(cudaEventRecord(rt->statusEvent, stream), "status event record");
  rt->statusPending = true;
}

void kvReleaseRuntime(KvScatterRuntime* rt) {
  if (rt->statusEvent != nullptr) cudaEventDestroy(rt->statusEvent);
  if (rt->resetEvent != nullptr) cudaEventDestroy(rt->resetEvent);
  if (rt->doneEvent != nullptr) cudaEventDestroy(rt->doneEvent);
  if (rt->statusDevice != nullptr) CudaMemoryPool::getInstance().free(rt->statusDevice, rt->deviceId);
  if (rt->pinned != nullptr) CudaMemoryPool::getInstance().freePinnedHost(rt->pinned);
  delete rt;
}

}  // namespace

KvScatterRuntime* kvScatterRuntimeCreate(LongType* position, LaunchContext* context, std::string& error,
                                         const graph::GraphCompilationPolicy& policy) {
  if (position == nullptr) {
    error = "kv scatter position pointer is null";
    return nullptr;
  }
  if (reinterpret_cast<uintptr_t>(position) % alignof(LongType) != 0) {
    error = "kv scatter position pointer is not 8-byte aligned";
    return nullptr;
  }
  const int deviceId = context->getDeviceID();
  cudaPointerAttributes attributes{};
  const cudaError_t attrStatus = cudaPointerGetAttributes(&attributes, position);
  if (attrStatus != cudaSuccess) {
    // kvScatterRuntimeCreate runs once at plan setup, not per decode step; not capture-reachable.
    DebugHelper::clearExpectedCudaError(attrStatus,
        "kv_scatter.cu: kvScatterRuntimeCreate cudaPointerGetAttributes failed");
    error = std::string("kv scatter position pointer is not a CUDA allocation: ") + cudaGetErrorString(attrStatus);
    return nullptr;
  }
  if (attributes.type != cudaMemoryTypeDevice && attributes.type != cudaMemoryTypeManaged) {
    error = "kv scatter position must be device memory (got memory type " +
            std::to_string(static_cast<int>(attributes.type)) + ")";
    return nullptr;
  }
  // Managed fallback allocations remain accessible on non-P2P devices through
  // UVA migration; never exclude them because their allocator device differs.
  if (attributes.type == cudaMemoryTypeDevice && attributes.device != deviceId) {
    error = "kv scatter position lives on device " + std::to_string(attributes.device) +
            " but the plan executes on device " + std::to_string(deviceId);
    return nullptr;
  }

  auto* rt = new KvScatterRuntime();
  rt->position = position;
  rt->deviceId = deviceId;
  try {
    rt->statusDevice =
        static_cast<int32_t*>(CudaMemoryPool::getInstance().allocateDirect(KV_STATUS_BYTES, deviceId));
    if (rt->statusDevice == nullptr) throw std::runtime_error("kv_scatter: status record allocation failed");
    rt->pinned = CudaMemoryPool::getInstance().allocatePinnedHost(64);
    if (rt->pinned == nullptr) throw std::runtime_error("kv_scatter: pinned status mirror allocation failed");
    auto* bytes = static_cast<unsigned char*>(rt->pinned);
    rt->statusHost = reinterpret_cast<int32_t*>(bytes);
    rt->positionHost = reinterpret_cast<LongType*>(bytes + 32);
    rt->resetHost = reinterpret_cast<LongType*>(bytes + 40);
    kvCheckCuda(cudaEventCreateWithFlags(&rt->statusEvent, cudaEventDisableTiming), "status event create");
    kvCheckCuda(cudaEventCreateWithFlags(&rt->resetEvent, cudaEventDisableTiming), "reset event create");
    kvCheckCuda(cudaEventCreateWithFlags(&rt->doneEvent, cudaEventDisableTiming), "completion event create");
    cudaStream_t stream = *context->getCudaStream();
    kvCheckCuda(CudaMemoryPool::memsetAsync(rt->statusDevice, 0, KV_STATUS_BYTES, stream), "status clear");
    kvRecordDone(rt, stream);
  } catch (const std::exception& e) {
    error = e.what();
    kvReleaseRuntime(rt);
    return nullptr;
  }
  return rt;
}

void kvScatterRuntimeDestroy(KvScatterRuntime* runtime) {
  if (runtime == nullptr) return;
  {
    std::lock_guard<std::mutex> lock(runtime->mutex);
    // Teardown only: every enqueued use of the status record and the pinned
    // mirror must retire before they are released.
    if (runtime->doneRecorded) cudaEventSynchronize(runtime->doneEvent);
    if (runtime->statusPending) cudaEventSynchronize(runtime->statusEvent);
    if (runtime->resetPending) cudaEventSynchronize(runtime->resetEvent);
  }
  kvReleaseRuntime(runtime);
}

void kvScatterRuntimeScatter(KvScatterRuntime* runtime, NDArray** statics, NDArray** presents, int numPairs,
                             LaunchContext* context) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  cudaStream_t stream = *context->getCudaStream();
  kvOrderRuntime(runtime, stream);
  if (numPairs <= 0 || statics == nullptr || presents == nullptr) {
    THROW_EXCEPTION("kv_scatter: plan runtime requires every KV pair");
  }
  try {
  if (numPairs > 0) {
    std::vector<NDArray*> writes(statics, statics + numPairs);
    std::vector<NDArray*> reads(presents, presents + numPairs);
    NDArray::prepareSpecialUse(writes, reads, true);
    kvLaunchChecked(runtime->position, runtime->statusDevice, statics, presents, numPairs, stream);
    NDArray::registerSpecialUse(writes, reads);
  }
  // Unconditional: a failed step leaves the status sticky until reset, so
  // advancing past it cannot hide the failure.
  kvLaunchAdvance(runtime->position, stream);
  kvPublishStatusLocked(runtime, stream);
  kvRecordDone(runtime, stream);
  } catch (...) {
    // A later chunk/advance can fail after an earlier chunk was enqueued. The
    // runtime's storage must still outlive that work on the error path.
    try { kvRecordDone(runtime, stream); } catch (const std::exception& completionFailure) {
      DSP_DIAG(KV_CACHE, "kv_scatter error-path completion record failed: %s", completionFailure.what());
    }
    throw;
  }
}

bool kvScatterRuntimePoll(KvScatterRuntime* runtime, KvScatterStatusReport& report) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  kvConsumePublishLocked(runtime);
  report = runtime->last;
  return report.code != KV_SCATTER_STATUS_OK;
}

void kvScatterRuntimeReset(KvScatterRuntime* runtime, LongType position, LaunchContext* context) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  cudaStream_t stream = *context->getCudaStream();
  kvOrderRuntime(runtime, stream);
  // The pinned reset source must not be rewritten while the previous reset's
  // H2D copy can still read it (reset is a control call, never per step).
  if (runtime->resetPending) {
    kvCheckCuda(cudaEventSynchronize(runtime->resetEvent), "previous reset wait");
    runtime->resetPending = false;
  }
  *runtime->resetHost = position;
  kvCheckCuda(CudaMemoryPool::memcpyAsync(runtime->position, runtime->resetHost, sizeof(LongType),
                                          cudaMemcpyHostToDevice, stream),
              "position reset copy");
  kvCheckCuda(CudaMemoryPool::memsetAsync(runtime->statusDevice, 0, KV_STATUS_BYTES, stream), "status clear");
  kvCheckCuda(cudaEventRecord(runtime->resetEvent, stream), "reset event record");
  runtime->resetPending = true;
  // An in-flight publish carries pre-reset words; drop it (the next publish is
  // stream-ordered after the clear).
  runtime->statusPending = false;
  runtime->last = KvScatterStatusReport{};
  kvRecordDone(runtime, stream);
}

LongType kvScatterRuntimeRead(KvScatterRuntime* runtime, LaunchContext* context, KvScatterStatusReport& report) {
  std::lock_guard<std::mutex> lock(runtime->mutex);
  cudaStream_t stream = *context->getCudaStream();
  kvOrderRuntime(runtime, stream);
  kvCheckCuda(CudaMemoryPool::memcpyAsync(runtime->positionHost, runtime->position, sizeof(LongType),
                                          cudaMemcpyDeviceToHost, stream),
              "position read copy");
  kvCheckCuda(CudaMemoryPool::memcpyAsync(runtime->statusHost, runtime->statusDevice, KV_STATUS_BYTES,
                                          cudaMemcpyDeviceToHost, stream),
              "status read copy");
  kvCheckCuda(cudaStreamSynchronize(stream), "position read wait");
  runtime->statusPending = false;
  runtime->resetPending = false;
  const KvScatterStatusReport current = decodeKernelStatus(runtime->statusHost);
  if (current.code != KV_SCATTER_STATUS_OK && runtime->last.code == KV_SCATTER_STATUS_OK) runtime->last = current;
  report = runtime->last;
  kvRecordDone(runtime, stream);
  return *runtime->positionHost;
}

// ═══════════════════════════════════════════════════════════════════════════════
// In-place KV write: write newKv at device-side cache_position into pastKv
// ═══════════════════════════════════════════════════════════════════════════════

/**
 * CUDA kernel: writes newKv[b, s, h, d] -> pastKv[b, h, cachePos+s, d]
 *
 * newKv layout:  BSHD [batch, seqKV, numKvHeads, headDim]
 * pastKv layout: BHSD [batch, numKvHeads, maxSeqLen, headDim]
 * cachePosPtr:   device pointer to int64 scalar (current cache position)
 *
 * Grid: one block per (batch, seqKV, head) triple
 * Block: 256 threads, grid-stride over headDim
 *
 * Because cachePosPtr is dereferenced at kernel runtime (not baked as a
 * literal), this kernel is CUDA graph compatible: the pointer ADDRESS is
 * captured, and the VALUE at that address can change between replays.
 *
 * Whole-window admission (KvWindow::admits, helpers/kv_window.h): [cachePos, cachePos + rows) must fit
 * the capacity. Otherwise no block writes and block 0 records window.code (KERNEL_STATUS_KV_IN_PLACE_WRITE)
 * in `status` (the device's kernel status record).
 */
template <typename X, typename Y>
SD_KERNEL void kvInPlaceWriteKernel(const X* __restrict__ newKv,
                                     Y* __restrict__ pastKv,
                                     const LongType* __restrict__ cachePosPtr,
                                     LongType cachePosBatchStride,
                                     LongType batch,
                                     LongType numKvHeads,
                                     LongType headDim,
                                     const KvWindow window,
                                     LongType src0, LongType src1, LongType src2, LongType src3,
                                     LongType dst0, LongType dst1, LongType dst2, LongType dst3,
                                     int32_t* __restrict__ status) {
    const LongType seqKV = window.rows;
    if (cachePosBatchStride == 0) {
        const LongType cp = *cachePosPtr;
        if (!window.admits(cp)) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                recordKernelStatus(status, window.code, cp, window.maxStart());
            }
            return;
        }
    } else {
        for (LongType bb = 0; bb < batch; ++bb) {
            const LongType cp = cachePosPtr[bb * cachePosBatchStride];
            if (!window.admits(cp)) {
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    recordKernelStatus(status, window.code, cp, window.maxStart());
                }
                return;
            }
        }
    }
    // A call without rows launches one block, for the check above, and writes nothing.
    if (static_cast<LongType>(blockIdx.x) >= batch * seqKV * numKvHeads) return;

    // Each block handles one (b, s, h) triple
    LongType slice = blockIdx.x;
    LongType bsh = slice;
    LongType h = bsh % numKvHeads;
    bsh /= numKvHeads;
    LongType s = bsh % seqKV;
    LongType b = bsh / seqKV;
    const LongType cachePos = cachePosPtr[b * cachePosBatchStride];

    // newKv is logical BSHD [b, s, h, d] indexed via explicit strides (view-safe for strided slices)
    const LongType srcBase = b * src0 + s * src1 + h * src2;
    // pastKv is logical BHSD [b, h, cachePos + s, d] indexed via explicit strides
    const LongType dstBase = b * dst0 + h * dst1 + (cachePos + s) * dst2;

    // Grid-stride loop over headDim
    for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
        pastKv[dstBase + d * dst3] = static_cast<Y>(newKv[srcBase + d * src3]);
    }
}

template <typename X, typename Y>
static void kvInPlaceWriteCudaLauncher(const cudaStream_t* stream,
                                        const void* vNewKv, void* vPastKv,
                                        const void* cachePosPtr,
                                        LongType cachePosBatchStride,
                                        LongType batch,
                                        LongType numKvHeads, LongType headDim,
                                        const KvWindow& window,
                                        LongType src0, LongType src1, LongType src2, LongType src3,
                                        LongType dst0, LongType dst1, LongType dst2, LongType dst3,
                                        int32_t* status) {
    auto newKv = reinterpret_cast<const X*>(vNewKv);
    auto pastKv = reinterpret_cast<Y*>(vPastKv);
    auto posPtr = reinterpret_cast<const LongType*>(cachePosPtr);

    // One block per (b, s, h); a call without rows still launches one block, which checks the position.
    auto numSlices = batch * window.rows * numKvHeads;
    const LongType blocks = numSlices > 0 ? numSlices : 1;
    dim3 launchDims = getLaunchDims("kv_scatter");

    kvInPlaceWriteKernel<X, Y><<<blocks, launchDims.y, launchDims.z, *stream>>>(
        newKv, pastKv, posPtr, cachePosBatchStride, batch, numKvHeads, headDim, window,
        src0, src1, src2, src3, dst0, dst1, dst2, dst3, status);
    DebugHelper::checkGlobalErrorCode("kvInPlaceWrite kernel failed");
}

BUILD_DOUBLE_TEMPLATE(void kvInPlaceWriteCudaLauncher,
    (const cudaStream_t* stream, const void* vNewKv, void* vPastKv,
     const void* cachePosPtr, LongType cachePosBatchStride, LongType batch,
     LongType numKvHeads, LongType headDim, const KvWindow& window,
     LongType src0, LongType src1, LongType src2, LongType src3,
     LongType dst0, LongType dst1, LongType dst2, LongType dst3, int32_t* status),
    SD_FLOAT_TYPES, SD_FLOAT_TYPES);

void kvInPlaceWrite(NDArray* pastKv, NDArray* newKv,
                     const void* cachePosPtr, LaunchContext* context,
                     LongType cachePosBatchStride) {
    auto stream = context->getCudaStream();

    // newKv (src) and pastKv (cache/dst) may differ in dtype (e.g. FLOAT->HALF after
    // FusedRoPE promotion). The copy kernel is templated on (src,dst) and casts
    // per-element, so NO host-side cast()/allocation is done here -- essential for
    // CUDA-graph capture safety (cudaMallocAsync/cudaFreeAsync are illegal mid-capture).
    // newKv is BSHD [batch, seqKV, numKvHeads, headDim]
    auto batch = newKv->sizeAt(0);
    auto numKvHeads = newKv->sizeAt(2);
    auto headDim = newKv->sizeAt(3);

    // pastKv is BHSD [batch, numKvHeads, maxSeqLen, headDim]. The window (newKv's rows on pastKv's sequence axis)
    // comes from the one window decode the CPU writer, the op and the plan's guard use (helpers/kv_window.h).
    const KvWindow window = describeKvWindow(KvWindowLayout::BHSD, pastKv, newKv->sizeAt(1));

    // The position is device-resident, so the whole-window admission runs in the kernel; a newKv without
    // rows (a call that adds no key) launches one block that only checks it.
    int32_t* status = kernelStatusDeviceWords(context);

    const LongType src0 = newKv->strideAt(0);
    const LongType src1 = newKv->strideAt(1);
    const LongType src2 = newKv->strideAt(2);
    const LongType src3 = newKv->strideAt(3);
    const LongType dst0 = pastKv->strideAt(0);
    const LongType dst1 = pastKv->strideAt(1);
    const LongType dst2 = pastKv->strideAt(2);
    const LongType dst3 = pastKv->strideAt(3);

    NDArray::prepareSpecialUse({pastKv}, {newKv});

    BUILD_DOUBLE_SELECTOR(newKv->dataType(), pastKv->dataType(), kvInPlaceWriteCudaLauncher,
                          (stream, newKv->specialBuffer(), pastKv->specialBuffer(),
                           cachePosPtr, cachePosBatchStride, batch, numKvHeads, headDim, window,
                           src0, src1, src2, src3, dst0, dst1, dst2, dst3, status),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({pastKv}, {newKv});
    // No host wait: a refusal reaches the host mirror asynchronously (skipped under capture).
    publishKernelStatus(context, static_cast<void*>(stream));
}

// ═══════════════════════════════════════════════════════════════════════════════
// BSHD→BSHD in-place KV write (for dot_product_attention_v2)
// ═══════════════════════════════════════════════════════════════════════════════

/**
 * CUDA kernel: writes newKv[b, s, h, d] → cache[b, cachePos+s, h, d]
 *
 * Both arrays are logical BSHD layout. For rank-3 BSF, outerDim is the feature
 * dimension and innerDim is one. Source and destination strides are explicit so
 * permuted/reshaped views are copied by logical coordinates rather than by flat
 * physical spans.
 *
 * cachePosPtr is dereferenced at kernel runtime (not baked as a literal),
 * making this kernel CUDA graph compatible.
 *
 * Whole-window admission (KvWindow::admits, helpers/kv_window.h): [cachePos, cachePos + rows) must fit
 * the capacity. Otherwise no block writes and block 0 records window.code
 * (KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD) in `status` (the device's kernel status record).
 */
template <typename X, typename Y>
SD_KERNEL __launch_bounds__(256, 4) void kvInPlaceWriteBSHDKernel(const X* __restrict__ newKv,
                                         Y* __restrict__ cache,
                                         const LongType* __restrict__ cachePosPtr,
                                         LongType cachePosBatchStride,
                                         LongType batch,
                                         const KvWindow window,
                                         LongType outerDim,
                                         LongType innerDim,
                                         LongType srcStride0,
                                         LongType srcStride1,
                                         LongType srcStride2,
                                         LongType srcStride3,
                                         LongType dstStride0,
                                         LongType dstStride1,
                                         LongType dstStride2,
                                         LongType dstStride3,
                                         int32_t* __restrict__ status) {
    const LongType seqKV = window.rows;
    if (cachePosBatchStride == 0) {
        const LongType cp = *cachePosPtr;
        if (!window.admits(cp)) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                recordKernelStatus(status, window.code, cp, window.maxStart());
            }
            return;
        }
    } else {
        for (LongType bb = 0; bb < batch; ++bb) {
            const LongType cp = cachePosPtr[bb * cachePosBatchStride];
            if (!window.admits(cp)) {
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    recordKernelStatus(status, window.code, cp, window.maxStart());
                }
                return;
            }
        }
    }
    // A call without rows launches one block, for the check above, and writes nothing.
    LongType slice = blockIdx.x;
    if (slice >= batch * seqKV) return;

    // Each block handles one (b, s) pair; grid-stride over logical heads*dim
    // (rank 4) or features (rank 3).
    LongType s = slice % seqKV;
    LongType b = slice / seqKV;
    LongType dstSeq = cachePosPtr[b * cachePosBatchStride] + s;

    const LongType innerSize = outerDim * innerDim;
    const LongType srcBase = b * srcStride0 + s * srcStride1;
    const LongType dstBase = b * dstStride0 + dstSeq * dstStride1;
    if constexpr (std::is_same<X, Y>::value) {
        if (srcStride3 == 1 && dstStride3 == 1) {
            if (srcStride2 == innerDim && dstStride2 == innerDim) {
                const X* __restrict__ srcPtr = newKv + srcBase;
                X* __restrict__ dstPtr = cache + dstBase;
                const size_t totalBytes = static_cast<size_t>(innerSize) * sizeof(X);
                if (totalBytes >= 16u &&
                    ((reinterpret_cast<uintptr_t>(srcPtr) | reinterpret_cast<uintptr_t>(dstPtr)) & 15u) == 0u) {
                    const LongType vecCount = static_cast<LongType>(totalBytes >> 4);
                    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(srcPtr);
                    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dstPtr);
                    const LongType bd = static_cast<LongType>(blockDim.x);
                    LongType i = static_cast<LongType>(threadIdx.x);
                    for (; i + bd < vecCount; i += (bd << 1)) {
                        const uint4 v0 = __ldg(src4 + i);
                        const uint4 v1 = __ldg(src4 + i + bd);
                        dst4[i] = v0;
                        dst4[i + bd] = v1;
                    }
                    if (i < vecCount) {
                        dst4[i] = __ldg(src4 + i);
                    }
                    const LongType doneElems = (vecCount << 4) / static_cast<LongType>(sizeof(X));
                    for (LongType j = doneElems + threadIdx.x; j < innerSize; j += blockDim.x) {
                        dstPtr[j] = srcPtr[j];
                    }
                    return;
                }
                for (LongType i = threadIdx.x; i < innerSize; i += blockDim.x) {
                    dstPtr[i] = srcPtr[i];
                }
                return;
            }
            for (LongType outer = 0; outer < outerDim; ++outer) {
                kvCopySlice<X>(newKv + srcBase + outer * srcStride2,
                               cache + dstBase + outer * dstStride2, innerDim);
            }
            return;
        }
    }
    for (LongType i = threadIdx.x; i < innerSize; i += blockDim.x) {
        LongType outer = i / innerDim;
        LongType inner = i - outer * innerDim;
        LongType srcOffset = srcBase + outer * srcStride2 + inner * srcStride3;
        LongType dstOffset = dstBase + outer * dstStride2 + inner * dstStride3;
        cache[dstOffset] = static_cast<Y>(newKv[srcOffset]);
    }
}

template <typename X, typename Y>
static void kvInPlaceWriteBSHDCudaLauncher(const cudaStream_t* stream,
                                            const void* vNewKv, void* vCache,
                                            const void* cachePosPtr,
                                            LongType cachePosBatchStride,
                                            LongType batch, const KvWindow& window,
                                            LongType outerDim, LongType innerDim,
                                            LongType srcStride0, LongType srcStride1,
                                            LongType srcStride2, LongType srcStride3,
                                            LongType dstStride0, LongType dstStride1,
                                            LongType dstStride2, LongType dstStride3,
                                            int32_t* status) {
    auto newKv = reinterpret_cast<const X*>(vNewKv);
    auto cache = reinterpret_cast<Y*>(vCache);
    auto posPtr = reinterpret_cast<const LongType*>(cachePosPtr);

    // One block per (b, s); a call without rows still launches one block, which checks the position.
    auto numSlices = batch * window.rows;
    const LongType blocks = numSlices > 0 ? numSlices : 1;
    dim3 launchDims = getLaunchDims("kv_scatter");
    const unsigned int threads = launchDims.y > 256u ? 256u : launchDims.y;

    kvInPlaceWriteBSHDKernel<X, Y><<<blocks, threads, launchDims.z, *stream>>>(
        newKv, cache, posPtr, cachePosBatchStride, batch, window, outerDim, innerDim,
        srcStride0, srcStride1, srcStride2, srcStride3,
        dstStride0, dstStride1, dstStride2, dstStride3, status);
    DebugHelper::checkGlobalErrorCode("kvInPlaceWriteBSHD kernel failed");
}

BUILD_DOUBLE_TEMPLATE(void kvInPlaceWriteBSHDCudaLauncher,
    (const cudaStream_t* stream, const void* vNewKv, void* vCache,
     const void* cachePosPtr, LongType cachePosBatchStride, LongType batch, const KvWindow& window,
     LongType outerDim, LongType innerDim,
     LongType srcStride0, LongType srcStride1, LongType srcStride2, LongType srcStride3,
     LongType dstStride0, LongType dstStride1, LongType dstStride2, LongType dstStride3, int32_t* status),
    SD_FLOAT_TYPES, SD_FLOAT_TYPES);

void kvInPlaceWriteBSHD(NDArray* cache, NDArray* newKv,
                         const void* cachePosPtr, LaunchContext* context,
                         LongType cachePosBatchStride) {
    auto stream = context->getCudaStream();

    // newKv (src) and cache (dst) may differ in dtype (FLOAT->HALF after FusedRoPE
    // promotion). The copy kernel is templated on (src,dst) and casts per-element,
    // so NO host-side cast()/allocation is done here -- essential for CUDA-graph
    // capture safety (cudaMallocAsync/cudaFreeAsync are illegal mid-capture).
    auto batch = newKv->sizeAt(0);
    auto seqKV = newKv->sizeAt(1);
    bool rank4 = newKv->rankOf() == 4;
    LongType outerDim = newKv->sizeAt(2);
    LongType innerDim = rank4 ? newKv->sizeAt(3) : 1;
    // The window (newKv's rows on the cache's sequence axis), from the one window decode the CPU writer, the op
    // and the plan's guard use (helpers/kv_window.h).
    const KvWindow window = describeKvWindow(KvWindowLayout::BSHD, cache, seqKV);

    // The position is device-resident, so the whole-window admission runs in the kernel; a newKv without
    // rows (a call that adds no key) launches one block that only checks it.
    int32_t* status = kernelStatusDeviceWords(context);

    LongType srcStride0 = newKv->strideAt(0);
    LongType srcStride1 = newKv->strideAt(1);
    LongType srcStride2 = newKv->strideAt(2);
    LongType srcStride3 = rank4 ? newKv->strideAt(3) : 0;
    LongType dstStride0 = cache->strideAt(0);
    LongType dstStride1 = cache->strideAt(1);
    LongType dstStride2 = cache->strideAt(2);
    LongType dstStride3 = rank4 ? cache->strideAt(3) : 0;

    NDArray::prepareSpecialUse({cache}, {newKv});

    // Window-write source discriminator for multi-row (W>1) writes, from metadata
    // only (INC-a446361bea71: diagnostics observe, never copy/sync/throw). The
    // declared row stride either equals the C-contiguous row pitch or it does not;
    // a mismatch means the wrapper's strides describe a non-contiguous view.
    if (DSP_DIAG_ENABLED(KV_CACHE) && rank4 && seqKV > 1) {
        const LongType contigRowPitch = outerDim * innerDim;
        DSP_DIAG(KV_CACHE,
                 "KV_WRITE_SRC seq=%lld dtype=%d shape=[%lld,%lld,%lld,%lld] strides=[%lld,%lld,%lld,%lld] "
                 "contigRowPitch=%lld rowStrideMatchesContig=%d src=%p cacheDst=%p",
                 seqKV, static_cast<int>(newKv->dataType()), batch, seqKV, outerDim, innerDim,
                 srcStride0, srcStride1, srcStride2, srcStride3,
                 contigRowPitch, srcStride1 == contigRowPitch ? 1 : 0,
                 DSP_BUF(newKv), DSP_BUF(cache));
    }

    const void* sourceBuffer = newKv->specialBuffer();
    void* destinationBuffer = cache->specialBuffer();
    BUILD_DOUBLE_SELECTOR(newKv->dataType(), cache->dataType(), kvInPlaceWriteBSHDCudaLauncher,
                          (stream, sourceBuffer, destinationBuffer,
                           cachePosPtr, cachePosBatchStride, batch, window, outerDim, innerDim,
                           srcStride0, srcStride1, srcStride2, srcStride3,
                           dstStride0, dstStride1, dstStride2, dstStride3, status),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({cache}, {newKv});
    // No host wait: a refusal reaches the host mirror asynchronously (skipped under capture).
    publishKernelStatus(context, static_cast<void*>(stream));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Fused K+V pair in-place writes (BHSD and BSHD) — single kernel launch
// ═══════════════════════════════════════════════════════════════════════════════

template <typename X, typename Y>
SD_KERNEL void kvInPlaceWritePairKernel(const X* __restrict__ newK,
                                         Y* __restrict__ pastK,
                                         const X* __restrict__ newV,
                                         Y* __restrict__ pastV,
                                         const LongType* __restrict__ cachePosPtr,
                                         LongType cachePosBatchStride,
                                         LongType batch,
                                         LongType numKvHeads,
                                         LongType headDimK,
                                         LongType headDimV,
                                         const KvWindow windowK,
                                         const KvWindow windowV,
                                         LongType srcK0, LongType srcK1, LongType srcK2, LongType srcK3,
                                         LongType dstK0, LongType dstK1, LongType dstK2, LongType dstK3,
                                         LongType srcV0, LongType srcV1, LongType srcV2, LongType srcV3,
                                         LongType dstV0, LongType dstV1, LongType dstV2, LongType dstV3,
                                         int32_t* __restrict__ status) {
    const bool isV = (blockIdx.y != 0);
    const KvWindow window = isV ? windowV : windowK;

    if (cachePosBatchStride == 0) {
        const LongType cp = *cachePosPtr;
        if (!window.admits(cp)) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                if (!isV || windowK.admits(cp)) {
                    recordKernelStatus(status, window.code, cp, window.maxStart());
                }
            }
            return;
        }
    } else {
        for (LongType bb = 0; bb < batch; ++bb) {
            const LongType cp = cachePosPtr[bb * cachePosBatchStride];
            if (!window.admits(cp)) {
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    bool kAllAdmitted = true;
                    if (isV) {
                        for (LongType kb = 0; kb < batch; ++kb) {
                            if (!windowK.admits(cachePosPtr[kb * cachePosBatchStride])) {
                                kAllAdmitted = false;
                                break;
                            }
                        }
                    }
                    if (!isV || kAllAdmitted) {
                        recordKernelStatus(status, window.code, cp, window.maxStart());
                    }
                }
                return;
            }
        }
    }

    const LongType seqKV = window.rows;
    const LongType slice = blockIdx.x;
    if (slice >= batch * seqKV * numKvHeads) return;

    LongType bsh = slice;
    const LongType h = bsh % numKvHeads;
    bsh /= numKvHeads;
    const LongType s = bsh % seqKV;
    const LongType b = bsh / seqKV;
    const LongType cachePos = cachePosPtr[b * cachePosBatchStride];

    const X* __restrict__ src = isV ? newV : newK;
    Y* __restrict__ dst = isV ? pastV : pastK;
    const LongType headDim = isV ? headDimV : headDimK;
    const LongType s0 = isV ? srcV0 : srcK0;
    const LongType s1 = isV ? srcV1 : srcK1;
    const LongType s2 = isV ? srcV2 : srcK2;
    const LongType s3 = isV ? srcV3 : srcK3;
    const LongType d0 = isV ? dstV0 : dstK0;
    const LongType d1 = isV ? dstV1 : dstK1;
    const LongType d2 = isV ? dstV2 : dstK2;
    const LongType d3 = isV ? dstV3 : dstK3;

    const LongType srcBase = b * s0 + s * s1 + h * s2;
    const LongType dstBase = b * d0 + h * d1 + (cachePos + s) * d2;

    for (LongType d = threadIdx.x; d < headDim; d += blockDim.x) {
        dst[dstBase + d * d3] = static_cast<Y>(src[srcBase + d * s3]);
    }
}

template <typename X, typename Y>
static void kvInPlaceWritePairCudaLauncher(const cudaStream_t* stream,
                                            const void* vNewK, void* vPastK,
                                            const void* vNewV, void* vPastV,
                                            const void* cachePosPtr,
                                            LongType cachePosBatchStride,
                                            LongType batch, LongType numKvHeads,
                                            LongType headDimK, LongType headDimV,
                                            const KvWindow& windowK, const KvWindow& windowV,
                                            LongType srcK0, LongType srcK1, LongType srcK2, LongType srcK3,
                                            LongType dstK0, LongType dstK1, LongType dstK2, LongType dstK3,
                                            LongType srcV0, LongType srcV1, LongType srcV2, LongType srcV3,
                                            LongType dstV0, LongType dstV1, LongType dstV2, LongType dstV3,
                                            int32_t* status) {
    const LongType numSlices = batch * windowK.rows * numKvHeads;
    const LongType blocks = numSlices > 0 ? numSlices : 1;
    const dim3 launchDims = getLaunchDims("kv_scatter");
    const dim3 grid(static_cast<unsigned int>(blocks), 2u, 1u);

    kvInPlaceWritePairKernel<X, Y><<<grid, launchDims.y, launchDims.z, *stream>>>(
        reinterpret_cast<const X*>(vNewK), reinterpret_cast<Y*>(vPastK),
        reinterpret_cast<const X*>(vNewV), reinterpret_cast<Y*>(vPastV),
        reinterpret_cast<const LongType*>(cachePosPtr), cachePosBatchStride,
        batch, numKvHeads, headDimK, headDimV, windowK, windowV,
        srcK0, srcK1, srcK2, srcK3, dstK0, dstK1, dstK2, dstK3,
        srcV0, srcV1, srcV2, srcV3, dstV0, dstV1, dstV2, dstV3,
        status);
    DebugHelper::checkGlobalErrorCode("kvInPlaceWritePair kernel failed");
}

BUILD_DOUBLE_TEMPLATE(void kvInPlaceWritePairCudaLauncher,
    (const cudaStream_t* stream,
     const void* vNewK, void* vPastK, const void* vNewV, void* vPastV,
     const void* cachePosPtr, LongType cachePosBatchStride,
     LongType batch, LongType numKvHeads, LongType headDimK, LongType headDimV,
     const KvWindow& windowK, const KvWindow& windowV,
     LongType srcK0, LongType srcK1, LongType srcK2, LongType srcK3,
     LongType dstK0, LongType dstK1, LongType dstK2, LongType dstK3,
     LongType srcV0, LongType srcV1, LongType srcV2, LongType srcV3,
     LongType dstV0, LongType dstV1, LongType dstV2, LongType dstV3,
     int32_t* status),
    SD_FLOAT_TYPES, SD_FLOAT_TYPES);

void kvInPlaceWritePair(NDArray* pastK, NDArray* newK,
                        NDArray* pastV, NDArray* newV,
                        const void* cachePosPtr, LaunchContext* context,
                        LongType cachePosBatchStride) {
    if (newK->dataType() != newV->dataType() ||
        pastK->dataType() != pastV->dataType() ||
        newK->sizeAt(0) != newV->sizeAt(0) ||
        newK->sizeAt(1) != newV->sizeAt(1) ||
        newK->sizeAt(2) != newV->sizeAt(2)) {
        kvInPlaceWrite(pastK, newK, cachePosPtr, context, cachePosBatchStride);
        kvInPlaceWrite(pastV, newV, cachePosPtr, context, cachePosBatchStride);
        return;
    }

    auto stream = context->getCudaStream();
    const LongType batch = newK->sizeAt(0);
    const LongType numKvHeads = newK->sizeAt(2);
    const LongType headDimK = newK->sizeAt(3);
    const LongType headDimV = newV->sizeAt(3);
    const KvWindow windowK = describeKvWindow(KvWindowLayout::BHSD, pastK, newK->sizeAt(1));
    const KvWindow windowV = describeKvWindow(KvWindowLayout::BHSD, pastV, newV->sizeAt(1));
    int32_t* status = kernelStatusDeviceWords(context);

    const LongType srcK0 = newK->strideAt(0);
    const LongType srcK1 = newK->strideAt(1);
    const LongType srcK2 = newK->strideAt(2);
    const LongType srcK3 = newK->strideAt(3);
    const LongType dstK0 = pastK->strideAt(0);
    const LongType dstK1 = pastK->strideAt(1);
    const LongType dstK2 = pastK->strideAt(2);
    const LongType dstK3 = pastK->strideAt(3);

    const LongType srcV0 = newV->strideAt(0);
    const LongType srcV1 = newV->strideAt(1);
    const LongType srcV2 = newV->strideAt(2);
    const LongType srcV3 = newV->strideAt(3);
    const LongType dstV0 = pastV->strideAt(0);
    const LongType dstV1 = pastV->strideAt(1);
    const LongType dstV2 = pastV->strideAt(2);
    const LongType dstV3 = pastV->strideAt(3);

    NDArray::prepareSpecialUse({pastK, pastV}, {newK, newV});

    BUILD_DOUBLE_SELECTOR(newK->dataType(), pastK->dataType(), kvInPlaceWritePairCudaLauncher,
                          (stream, newK->specialBuffer(), pastK->specialBuffer(),
                           newV->specialBuffer(), pastV->specialBuffer(),
                           cachePosPtr, cachePosBatchStride, batch, numKvHeads, headDimK, headDimV,
                           windowK, windowV,
                           srcK0, srcK1, srcK2, srcK3, dstK0, dstK1, dstK2, dstK3,
                           srcV0, srcV1, srcV2, srcV3, dstV0, dstV1, dstV2, dstV3,
                           status),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({pastK, pastV}, {newK, newV});
    publishKernelStatus(context, static_cast<void*>(stream));
}

// Persistent 4x-unrolled 1D contiguous uint4 BSHD KV-pair writer for batch==1 dense prefill slices:
// eliminates thousands of 1-iteration per-token CTAs and 64-bit div/mod per token (6 CTAs/SM, 0 SMEM).
template <typename X>
SD_KERNEL __launch_bounds__(256, 6) void kvInPlaceWriteBSHDPairContigKernel(
    const X* __restrict__ newK,
    X* __restrict__ cacheK,
    const X* __restrict__ newV,
    X* __restrict__ cacheV,
    const LongType* __restrict__ cachePosPtr,
    const KvWindow windowK,
    const KvWindow windowV,
    LongType rowElemsK,
    LongType rowElemsV,
    int32_t* __restrict__ status) {
    const LongType cachePos = *cachePosPtr;
    const bool isV = (blockIdx.y != 0);
    const KvWindow window = isV ? windowV : windowK;

    if (!window.admits(cachePos)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            if (!isV || windowK.admits(cachePos)) {
                recordKernelStatus(status, window.code, cachePos, window.maxStart());
            }
        }
        return;
    }

    const LongType rowElems = isV ? rowElemsV : rowElemsK;
    const LongType totalElems = window.rows * rowElems;
    if (totalElems <= 0) return;

    const X* __restrict__ srcPtr = isV ? newV : newK;
    X* __restrict__ dstPtr = (isV ? cacheV : cacheK) + cachePos * rowElems;
    const size_t totalBytes = static_cast<size_t>(totalElems) * sizeof(X);
    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;

    if (totalBytes >= 16u &&
        ((reinterpret_cast<uintptr_t>(srcPtr) | reinterpret_cast<uintptr_t>(dstPtr)) & 15u) == 0u) {
        const LongType vecCount = static_cast<LongType>(totalBytes >> 4);
        const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(srcPtr);
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dstPtr);
        LongType i = tid;
        const LongType stride4 = stride << 2;
        if (vecCount >= 8192) {
            for (; i + stride * 3 < vecCount; i += stride4) {
                const uint4 v0 = __ldcs(src4 + i);
                const uint4 v1 = __ldcs(src4 + i + stride);
                const uint4 v2 = __ldcs(src4 + i + (stride << 1));
                const uint4 v3 = __ldcs(src4 + i + stride * 3);
                __stcs(dst4 + i, v0);
                __stcs(dst4 + i + stride, v1);
                __stcs(dst4 + i + (stride << 1), v2);
                __stcs(dst4 + i + stride * 3, v3);
            }
            for (; i < vecCount; i += stride) {
                __stcs(dst4 + i, __ldcs(src4 + i));
            }
        } else {
            for (; i + stride * 3 < vecCount; i += stride4) {
                const uint4 v0 = __ldg(src4 + i);
                const uint4 v1 = __ldg(src4 + i + stride);
                const uint4 v2 = __ldg(src4 + i + (stride << 1));
                const uint4 v3 = __ldg(src4 + i + stride * 3);
                dst4[i] = v0;
                dst4[i + stride] = v1;
                dst4[i + (stride << 1)] = v2;
                dst4[i + stride * 3] = v3;
            }
            for (; i < vecCount; i += stride) {
                dst4[i] = __ldg(src4 + i);
            }
        }
        const LongType doneElems = (vecCount << 4) / static_cast<LongType>(sizeof(X));
        for (LongType j = doneElems + tid; j < totalElems; j += stride) {
            dstPtr[j] = srcPtr[j];
        }
        return;
    }
    for (LongType j = tid; j < totalElems; j += stride) {
        dstPtr[j] = srcPtr[j];
    }
}

template <typename X, typename Y>
SD_KERNEL __launch_bounds__(256, 6) void kvInPlaceWriteBSHDPairKernel(const X* __restrict__ newK,
                                             Y* __restrict__ cacheK,
                                             const X* __restrict__ newV,
                                             Y* __restrict__ cacheV,
                                             const LongType* __restrict__ cachePosPtr,
                                             LongType cachePosBatchStride,
                                             LongType batch,
                                             const KvWindow windowK,
                                             const KvWindow windowV,
                                             LongType outerDimK, LongType innerDimK,
                                             LongType srcK0, LongType srcK1, LongType srcK2, LongType srcK3,
                                             LongType dstK0, LongType dstK1, LongType dstK2, LongType dstK3,
                                             LongType outerDimV, LongType innerDimV,
                                             LongType srcV0, LongType srcV1, LongType srcV2, LongType srcV3,
                                             LongType dstV0, LongType dstV1, LongType dstV2, LongType dstV3,
                                             int32_t* __restrict__ status) {
    const bool isV = (blockIdx.y != 0);
    const KvWindow window = isV ? windowV : windowK;

    if (cachePosBatchStride == 0) {
        const LongType cp = *cachePosPtr;
        if (!window.admits(cp)) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                if (!isV || windowK.admits(cp)) {
                    recordKernelStatus(status, window.code, cp, window.maxStart());
                }
            }
            return;
        }
    } else {
        for (LongType bb = 0; bb < batch; ++bb) {
            const LongType cp = cachePosPtr[bb * cachePosBatchStride];
            if (!window.admits(cp)) {
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    bool kAllAdmitted = true;
                    if (isV) {
                        for (LongType kb = 0; kb < batch; ++kb) {
                            if (!windowK.admits(cachePosPtr[kb * cachePosBatchStride])) {
                                kAllAdmitted = false;
                                break;
                            }
                        }
                    }
                    if (!isV || kAllAdmitted) {
                        recordKernelStatus(status, window.code, cp, window.maxStart());
                    }
                }
                return;
            }
        }
    }

    const LongType seqKV = window.rows;
    const LongType slice = blockIdx.x;
    if (slice >= batch * seqKV) return;

    const LongType s = slice % seqKV;
    const LongType b = slice / seqKV;
    const LongType dstSeq = cachePosPtr[b * cachePosBatchStride] + s;

    const X* __restrict__ src = isV ? newV : newK;
    Y* __restrict__ dst = isV ? cacheV : cacheK;
    const LongType outerDim = isV ? outerDimV : outerDimK;
    const LongType innerDim = isV ? innerDimV : innerDimK;
    const LongType s0 = isV ? srcV0 : srcK0;
    const LongType s1 = isV ? srcV1 : srcK1;
    const LongType s2 = isV ? srcV2 : srcK2;
    const LongType s3 = isV ? srcV3 : srcK3;
    const LongType d0 = isV ? dstV0 : dstK0;
    const LongType d1 = isV ? dstV1 : dstK1;
    const LongType d2 = isV ? dstV2 : dstK2;
    const LongType d3 = isV ? dstV3 : dstK3;

    const LongType innerSize = outerDim * innerDim;
    const LongType srcBase = b * s0 + s * s1;
    const LongType dstBase = b * d0 + dstSeq * d1;
    if constexpr (std::is_same<X, Y>::value) {
        if (s3 == 1 && d3 == 1) {
            if (s2 == innerDim && d2 == innerDim) {
                const X* __restrict__ srcPtr = src + srcBase;
                X* __restrict__ dstPtr = dst + dstBase;
                const size_t totalBytes = static_cast<size_t>(innerSize) * sizeof(X);
                if (totalBytes >= 16u &&
                    ((reinterpret_cast<uintptr_t>(srcPtr) | reinterpret_cast<uintptr_t>(dstPtr)) & 15u) == 0u) {
                    const LongType vecCount = static_cast<LongType>(totalBytes >> 4);
                    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(srcPtr);
                    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dstPtr);
                    const LongType bd = static_cast<LongType>(blockDim.x);
                    LongType i = static_cast<LongType>(threadIdx.x);
                    for (; i + bd < vecCount; i += (bd << 1)) {
                        const uint4 v0 = __ldg(src4 + i);
                        const uint4 v1 = __ldg(src4 + i + bd);
                        dst4[i] = v0;
                        dst4[i + bd] = v1;
                    }
                    if (i < vecCount) {
                        dst4[i] = __ldg(src4 + i);
                    }
                    const LongType doneElems = (vecCount << 4) / static_cast<LongType>(sizeof(X));
                    for (LongType j = doneElems + threadIdx.x; j < innerSize; j += blockDim.x) {
                        dstPtr[j] = srcPtr[j];
                    }
                    return;
                }
                for (LongType i = threadIdx.x; i < innerSize; i += blockDim.x) {
                    dstPtr[i] = srcPtr[i];
                }
                return;
            }
            for (LongType outer = 0; outer < outerDim; ++outer) {
                kvCopySlice<X>(src + srcBase + outer * s2,
                               dst + dstBase + outer * d2, innerDim);
            }
            return;
        }
    }
    for (LongType i = threadIdx.x; i < innerSize; i += blockDim.x) {
        const LongType outer = i / innerDim;
        const LongType inner = i - outer * innerDim;
        dst[dstBase + outer * d2 + inner * d3] = static_cast<Y>(src[srcBase + outer * s2 + inner * s3]);
    }
}

template <typename X, typename Y>
static void kvInPlaceWriteBSHDPairCudaLauncher(const cudaStream_t* stream,
                                                const void* vNewK, void* vCacheK,
                                                const void* vNewV, void* vCacheV,
                                                const void* cachePosPtr,
                                                LongType cachePosBatchStride,
                                                LongType batch,
                                                const KvWindow& windowK, const KvWindow& windowV,
                                                LongType outerDimK, LongType innerDimK,
                                                LongType srcK0, LongType srcK1, LongType srcK2, LongType srcK3,
                                                LongType dstK0, LongType dstK1, LongType dstK2, LongType dstK3,
                                                LongType outerDimV, LongType innerDimV,
                                                LongType srcV0, LongType srcV1, LongType srcV2, LongType srcV3,
                                                LongType dstV0, LongType dstV1, LongType dstV2, LongType dstV3,
                                                int32_t* status) {
    if constexpr (std::is_same<X, Y>::value) {
        const LongType rowElemsK = outerDimK * innerDimK;
        const LongType rowElemsV = outerDimV * innerDimV;
        if (batch == 1 && windowK.rows > 1 &&
            srcK3 == 1 && dstK3 == 1 && srcK2 == innerDimK && dstK2 == innerDimK &&
            srcK1 == rowElemsK && dstK1 == rowElemsK &&
            srcV3 == 1 && dstV3 == 1 && srcV2 == innerDimV && dstV2 == innerDimV &&
            srcV1 == rowElemsV && dstV1 == rowElemsV) {
            const LongType maxElems = windowK.rows * (rowElemsK > rowElemsV ? rowElemsK : rowElemsV);
            const LongType vecCount = (maxElems * static_cast<LongType>(sizeof(X))) >> 4;
            const LongType neededBlocks = (vecCount + 1023LL) >> 10;  // 4 uint4/thread * 256 threads
            const unsigned int contigBlocks = neededBlocks > 288LL
                ? 288u
                : static_cast<unsigned int>(neededBlocks > 0 ? neededBlocks : 1);
            const dim3 contigGrid(contigBlocks, 2u, 1u);
            kvInPlaceWriteBSHDPairContigKernel<X><<<contigGrid, 256u, 0, *stream>>>(
                reinterpret_cast<const X*>(vNewK), reinterpret_cast<X*>(vCacheK),
                reinterpret_cast<const X*>(vNewV), reinterpret_cast<X*>(vCacheV),
                reinterpret_cast<const LongType*>(cachePosPtr),
                windowK, windowV, rowElemsK, rowElemsV, status);
            DebugHelper::checkGlobalErrorCode("kvInPlaceWriteBSHDPairContig kernel failed");
            return;
        }
    }

    const LongType numSlices = batch * windowK.rows;
    const LongType blocks = numSlices > 0 ? numSlices : 1;
    const dim3 launchDims = getLaunchDims("kv_scatter");
    const unsigned int threads = launchDims.y > 256u ? 256u : launchDims.y;
    const dim3 grid(static_cast<unsigned int>(blocks), 2u, 1u);

    kvInPlaceWriteBSHDPairKernel<X, Y><<<grid, threads, 0, *stream>>>(
        reinterpret_cast<const X*>(vNewK), reinterpret_cast<Y*>(vCacheK),
        reinterpret_cast<const X*>(vNewV), reinterpret_cast<Y*>(vCacheV),
        reinterpret_cast<const LongType*>(cachePosPtr), cachePosBatchStride,
        batch, windowK, windowV,
        outerDimK, innerDimK, srcK0, srcK1, srcK2, srcK3, dstK0, dstK1, dstK2, dstK3,
        outerDimV, innerDimV, srcV0, srcV1, srcV2, srcV3, dstV0, dstV1, dstV2, dstV3,
        status);
    DebugHelper::checkGlobalErrorCode("kvInPlaceWriteBSHDPair kernel failed");
}

BUILD_DOUBLE_TEMPLATE(void kvInPlaceWriteBSHDPairCudaLauncher,
    (const cudaStream_t* stream,
     const void* vNewK, void* vCacheK, const void* vNewV, void* vCacheV,
     const void* cachePosPtr, LongType cachePosBatchStride,
     LongType batch, const KvWindow& windowK, const KvWindow& windowV,
     LongType outerDimK, LongType innerDimK,
     LongType srcK0, LongType srcK1, LongType srcK2, LongType srcK3,
     LongType dstK0, LongType dstK1, LongType dstK2, LongType dstK3,
     LongType outerDimV, LongType innerDimV,
     LongType srcV0, LongType srcV1, LongType srcV2, LongType srcV3,
     LongType dstV0, LongType dstV1, LongType dstV2, LongType dstV3,
     int32_t* status),
    SD_FLOAT_TYPES, SD_FLOAT_TYPES);

void kvInPlaceWriteBSHDPair(NDArray* cacheK, NDArray* newK,
                            NDArray* cacheV, NDArray* newV,
                            const void* cachePosPtr, LaunchContext* context,
                            LongType cachePosBatchStride) {
    if (newK->dataType() != newV->dataType() ||
        cacheK->dataType() != cacheV->dataType() ||
        newK->rankOf() != newV->rankOf() ||
        newK->sizeAt(0) != newV->sizeAt(0) ||
        newK->sizeAt(1) != newV->sizeAt(1)) {
        kvInPlaceWriteBSHD(cacheK, newK, cachePosPtr, context, cachePosBatchStride);
        kvInPlaceWriteBSHD(cacheV, newV, cachePosPtr, context, cachePosBatchStride);
        return;
    }

    auto stream = context->getCudaStream();
    const LongType batch = newK->sizeAt(0);
    const LongType seqKV = newK->sizeAt(1);
    const bool rank4 = newK->rankOf() == 4;
    const LongType outerDimK = newK->sizeAt(2);
    const LongType innerDimK = rank4 ? newK->sizeAt(3) : 1;
    const LongType outerDimV = newV->sizeAt(2);
    const LongType innerDimV = rank4 ? newV->sizeAt(3) : 1;
    const KvWindow windowK = describeKvWindow(KvWindowLayout::BSHD, cacheK, seqKV);
    const KvWindow windowV = describeKvWindow(KvWindowLayout::BSHD, cacheV, seqKV);
    int32_t* status = kernelStatusDeviceWords(context);

    const LongType srcK0 = newK->strideAt(0);
    const LongType srcK1 = newK->strideAt(1);
    const LongType srcK2 = newK->strideAt(2);
    const LongType srcK3 = rank4 ? newK->strideAt(3) : 0;
    const LongType dstK0 = cacheK->strideAt(0);
    const LongType dstK1 = cacheK->strideAt(1);
    const LongType dstK2 = cacheK->strideAt(2);
    const LongType dstK3 = rank4 ? cacheK->strideAt(3) : 0;

    const LongType srcV0 = newV->strideAt(0);
    const LongType srcV1 = newV->strideAt(1);
    const LongType srcV2 = newV->strideAt(2);
    const LongType srcV3 = rank4 ? newV->strideAt(3) : 0;
    const LongType dstV0 = cacheV->strideAt(0);
    const LongType dstV1 = cacheV->strideAt(1);
    const LongType dstV2 = cacheV->strideAt(2);
    const LongType dstV3 = rank4 ? cacheV->strideAt(3) : 0;

    NDArray::prepareSpecialUse({cacheK, cacheV}, {newK, newV});

    BUILD_DOUBLE_SELECTOR(newK->dataType(), cacheK->dataType(), kvInPlaceWriteBSHDPairCudaLauncher,
                          (stream, newK->specialBuffer(), cacheK->specialBuffer(),
                           newV->specialBuffer(), cacheV->specialBuffer(),
                           cachePosPtr, cachePosBatchStride, batch, windowK, windowV,
                           outerDimK, innerDimK, srcK0, srcK1, srcK2, srcK3, dstK0, dstK1, dstK2, dstK3,
                           outerDimV, innerDimV, srcV0, srcV1, srcV2, srcV3, dstV0, dstV1, dstV2, dstV3,
                           status),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({cacheK, cacheV}, {newK, newV});
    publishKernelStatus(context, static_cast<void*>(stream));
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
