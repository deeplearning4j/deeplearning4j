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
// CUDA implementations for CSC (compressed-sparse-column) ops.
//
// csr_to_csc:  pure on-GPU capture-safe counting-sort transpose —
//              Phase 1: count nonzeros per column → colCounts[cols]
//              Phase 2: portable single-block Hillis-Steele prefix-sum kernel
//                       → cscColPtr[1..cols], set [0]=0
//              Phase 3: scatter (binary-search row in csrRowPtr + atomicAdd cursor)
//                       followed by per-column ascending row-index sort.
//              Handles all SD_FLOAT_TYPES and SD_INDEXING_TYPES natively with
//              CudaMemoryPool temporaries; 100% CUDA-graph capture-safe.
//
// csc_to_dense: zeros output via cudaMemsetAsync, then a __global__ scatter
//               kernel (one thread per nonzero) writes stride-aware into dense.
//
// dense_to_csc: fully on-GPU construction —
//               Phase 1: count-per-column kernel → colCounts[cols]
//               Phase 2: portable single-block Hillis-Steele prefix-sum kernel
//                        → cscColPtr[1..cols], set [0]=0
//               Phase 3: scatter kernel (one thread per column, sequential row
//                        scan) writes cscValues + cscRowIdx stride-aware.
//               Temporaries from CudaMemoryPool only; no host buffers.
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/MmulHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/helpers/sparse_csc.h>
#include <system/op_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <memory>
#include <type_traits>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// Forward declaration of the portable chunked prefix-sum kernel shared by csr_to_csc and dense_to_csc.
template <typename I>
static SD_KERNEL void inclusivePrefixSumKernel(const I* __restrict__ src, I* __restrict__ dst, int n);

// One thread per item: the sparse kernels do not stride, so the named grid cap must cover ceil(work / block).
// getGridStrideLaunchDims validates every axis of the named key (environment overrides included) and throws on an
// invalid one; the check below additionally rejects a cap that would silently leave items unprocessed.
static dim3 sparseItemLaunchDims(const char* key, LongType work) {
  const dim3 launchDims = getGridStrideLaunchDims(key, work);
  if (static_cast<LongType>(launchDims.x) * static_cast<LongType>(launchDims.y) < work)
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(launchDims.x) + " x block " +
                     std::to_string(launchDims.y) + " does not cover " + std::to_string(work) +
                     " items; the sparse kernels map one thread per item and do not stride").c_str());
  return launchDims;
}

// Pool-aware stream-ordered byte-zero on the launch stream (waits for allocation readiness).
static void cscZeroAsync(void* dst, size_t bytes, cudaStream_t stream, const char* what) {
  const cudaError_t s = sd::memory::CudaMemoryPool::memsetAsync(dst, 0, bytes, stream);
  if (s != cudaSuccess)
    THROW_EXCEPTION((std::string(what) + " failed: " + std::string(cudaGetErrorString(s))).c_str());
}

// ═══════════════════════════════════════════════════════════════════════════
// Section A: csr_to_csc — pure CUDA capture-safe counting-sort transpose
// ═══════════════════════════════════════════════════════════════════════════

// Phase 1: count nonzeros per column.
template <typename I>
static SD_KERNEL void csrCountColsKernel(const I* __restrict__ csrColIdx, LongType nnz, LongType cols,
                                         int32_t* __restrict__ colCounts) {
  const LongType k = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nnz) return;
  const int32_t c = static_cast<int32_t>(csrColIdx[k]);
  if (c >= 0 && static_cast<LongType>(c) < cols) {
    atomicAdd(&colCounts[c], 1);
  }
}

// Phase 3a: scatter CSR entries into CSC column buckets via atomic per-column cursor.
template <typename X, typename I>
static SD_KERNEL void csrScatterToCscKernel(const X* __restrict__ csrValues, const I* __restrict__ csrColIdx,
                                            const I* __restrict__ csrRowPtr, LongType rows, LongType cols,
                                            LongType nnz, int32_t* __restrict__ colCursor,
                                            X* __restrict__ cscValues, int32_t* __restrict__ cscRowIdx) {
  const LongType k = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nnz) return;

  // Binary search csrRowPtr[0..rows] for row r with csrRowPtr[r] <= k < csrRowPtr[r + 1].
  LongType lo = 0;
  LongType hi = rows;
  while (lo < hi) {
    const LongType mid = lo + (hi - lo) / 2;
    if (static_cast<LongType>(csrRowPtr[mid + 1]) <= k)
      lo = mid + 1;
    else
      hi = mid;
  }

  const int32_t r = static_cast<int32_t>(lo);
  const int32_t c = static_cast<int32_t>(csrColIdx[k]);
  if (c >= 0 && static_cast<LongType>(c) < cols) {
    const int32_t slot = atomicAdd(&colCursor[c], 1);
    cscRowIdx[slot] = r;
    cscValues[slot] = csrValues[k];
  }
}

// Phase 3b: sort each CSC column by ascending row index (deterministic, matches CPU row-major order).
template <typename X>
static SD_KERNEL void sortCscColsByRowKernel(const int32_t* __restrict__ cscColPtr, X* __restrict__ cscValues,
                                             int32_t* __restrict__ cscRowIdx, LongType cols) {
  const LongType c = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const int32_t start = cscColPtr[c];
  const int32_t end = cscColPtr[c + 1];
  const int32_t len = end - start;
  if (len <= 1) return;

  int32_t* rIdx = cscRowIdx + start;
  X* vals = cscValues + start;

  if (len <= 16) {
    for (int32_t i = 1; i < len; ++i) {
      const int32_t keyR = rIdx[i];
      const X keyV = vals[i];
      int32_t j = i - 1;
      while (j >= 0 && rIdx[j] > keyR) {
        rIdx[j + 1] = rIdx[j];
        vals[j + 1] = vals[j];
        --j;
      }
      rIdx[j + 1] = keyR;
      vals[j + 1] = keyV;
    }
    return;
  }

  // In-place heapsort: O(len log len) worst-case, zero recursion, zero scratch memory.
  auto siftDown = [&](int32_t root, int32_t heapSize) {
    while (true) {
      int32_t child = 2 * root + 1;
      if (child >= heapSize) break;
      if (child + 1 < heapSize && rIdx[child] < rIdx[child + 1]) ++child;
      if (rIdx[root] >= rIdx[child]) break;
      const int32_t tmpR = rIdx[root];
      const X tmpV = vals[root];
      rIdx[root] = rIdx[child];
      vals[root] = vals[child];
      rIdx[child] = tmpR;
      vals[child] = tmpV;
      root = child;
    }
  };

  for (int32_t i = len / 2 - 1; i >= 0; --i) {
    siftDown(i, len);
  }
  for (int32_t endIdx = len - 1; endIdx > 0; --endIdx) {
    const int32_t tmpR = rIdx[0];
    const X tmpV = vals[0];
    rIdx[0] = rIdx[endIdx];
    vals[0] = vals[endIdx];
    rIdx[endIdx] = tmpR;
    vals[endIdx] = tmpV;
    siftDown(0, endIdx);
  }
}

template <typename X, typename I>
static void csrToCscCuda_(NDArray& csrValues, NDArray& csrColIdx, NDArray& csrRowPtr,
                           NDArray& cscValues, NDArray& cscRowIdx, NDArray& cscColPtr,
                           LongType rows, LongType cols) {
  auto* ctx = cscValues.getContext();
  auto stream = *ctx->getCudaStream();
  const int devId = ctx->getDeviceID();
  const LongType nnz = csrValues.lengthOf();

  // Output index arrays are always INT32 per op contract.
  int32_t* cscColOff32 = reinterpret_cast<int32_t*>(cscColPtr.specialBuffer());
  int32_t* cscRowInd32 = reinterpret_cast<int32_t*>(cscRowIdx.specialBuffer());

  if (cols <= 0 || nnz <= 0) {
    cscZeroAsync(cscColOff32, static_cast<size_t>(cols + 1) * sizeof(int32_t), stream,
                 "csr_to_csc: zeroing cscColPtr");
    return;
  }

  const X* csrValBuf = reinterpret_cast<const X*>(csrValues.specialBuffer());
  const I* csrColBuf = reinterpret_cast<const I*>(csrColIdx.specialBuffer());
  const I* csrRowBuf = reinterpret_cast<const I*>(csrRowPtr.specialBuffer());
  X* cscValBuf = reinterpret_cast<X*>(cscValues.specialBuffer());

  // Pool-allocated temp buffer reused as colCounts (Phase 1) and colCursor (Phase 3a).
  // Under CUDA graph capture, CudaMemoryPool carves from tl_captureWorkspace and keeps it alive for replay.
  const size_t colCountsBytes = static_cast<size_t>(cols) * sizeof(int32_t);
  void* colCountsMem = memory::CudaMemoryPool::getInstance().allocate(colCountsBytes, devId, stream);
  if (!colCountsMem) THROW_EXCEPTION("csr_to_csc: CudaMemoryPool failed to allocate colCounts");
  int32_t* colCounts = reinterpret_cast<int32_t*>(colCountsMem);
  cscZeroAsync(colCounts, colCountsBytes, stream, "csr_to_csc: zeroing colCounts");

  // Phase 1: count nonzeros per column.
  const dim3 nnzDims = sparseItemLaunchDims("sparse_map", nnz);
  csrCountColsKernel<I><<<nnzDims.x, nnzDims.y, nnzDims.z, stream>>>(csrColBuf, nnz, cols, colCounts);

  // Phase 2: inclusive prefix sum colCounts[0..cols-1] → cscColPtr[1..cols], with cscColPtr[0] = 0.
  cscZeroAsync(cscColOff32, sizeof(int32_t), stream, "csr_to_csc: zeroing cscColPtr[0]");
  {
    const dim3 scanNamed = getGridStrideLaunchDims("sparse_scan_chunked", 1);
    const size_t derivedSmem = (static_cast<size_t>(scanNamed.y) + 1) * sizeof(int32_t);
    const size_t scanSmem =
        derivedSmem > static_cast<size_t>(scanNamed.z) ? derivedSmem : static_cast<size_t>(scanNamed.z);
    inclusivePrefixSumKernel<int32_t><<<1, scanNamed.y, scanSmem, stream>>>(
        colCounts, cscColOff32 + 1, static_cast<int>(cols));
  }

  // Phase 3a: copy column start offsets into colCounts (now colCursor) and scatter entries.
  const cudaError_t copyStatus =
      memory::CudaMemoryPool::memcpyAsync(colCounts, cscColOff32, colCountsBytes, cudaMemcpyDeviceToDevice, stream);
  if (copyStatus != cudaSuccess) {
    memory::CudaMemoryPool::getInstance().free(colCountsMem, devId, stream);
    THROW_EXCEPTION(
        (std::string("csr_to_csc: copying column cursors failed: ") + std::string(cudaGetErrorString(copyStatus)))
            .c_str());
  }
  csrScatterToCscKernel<X, I><<<nnzDims.x, nnzDims.y, nnzDims.z, stream>>>(
      csrValBuf, csrColBuf, csrRowBuf, rows, cols, nnz, colCounts, cscValBuf, cscRowInd32);

  // Phase 3b: sort row indices within each column in ascending order.
  const dim3 colDims = sparseItemLaunchDims("sparse_map", cols);
  sortCscColsByRowKernel<X><<<colDims.x, colDims.y, colDims.z, stream>>>(
      cscColOff32, cscValBuf, cscRowInd32, cols);

  memory::CudaMemoryPool::getInstance().free(colCountsMem, devId, stream);
}

// ── A.5  Public csr_to_csc entry point ──────────────────────────────────────

void csr_to_csc(NDArray& csrValues, NDArray& csrColIdx, NDArray& csrRowPtr,
                NDArray& cscValues, NDArray& cscRowIdx, NDArray& cscColPtr,
                LongType rows, LongType cols) {
  (void)getGridStrideLaunchDims("sparse_scan_chunked", 1);
  NDArray::prepareSpecialUse({&cscValues, &cscRowIdx, &cscColPtr},
                             {&csrValues, &csrColIdx, &csrRowPtr});

  BUILD_DOUBLE_SELECTOR(csrValues.dataType(), csrColIdx.dataType(), csrToCscCuda_,
                        (csrValues, csrColIdx, csrRowPtr,
                         cscValues, cscRowIdx, cscColPtr, rows, cols),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({&cscValues, &cscRowIdx, &cscColPtr},
                              {&csrValues, &csrColIdx, &csrRowPtr});
}


// ═══════════════════════════════════════════════════════════════════════════
// Section B: csc_to_dense — CUDA kernel
//
// Steps:
//   1. Zero the output via cudaMemsetAsync (output is contiguous, freshly
//      allocated by the op).
//   2. Launch cscToDenseKernel: one thread per nonzero element.  Each thread
//      binary-searches cscColPtr to find its column j, reads its row i from
//      cscRowIdx, then writes stride-aware: output[i*outS0 + j*outS1].
//
// Thread mapping: one thread per nonzero (nnz total), avoids per-column
// serialisation for wide-but-sparse matrices.
// ═══════════════════════════════════════════════════════════════════════════

template <typename X, typename I>
static SD_KERNEL void cscToDenseKernel(const X* cscValues, const I* cscRowIdx,
                                        const I* cscColPtr, X* output,
                                        LongType rows, LongType cols,
                                        LongType outS0, LongType outS1,
                                        LongType nnz) {
  // One thread per nonzero entry.
  const LongType e = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= nnz) return;

  // Binary-search cscColPtr[0..cols] to find column j such that
  // cscColPtr[j] <= e < cscColPtr[j+1].
  I lo = 0, hi = static_cast<I>(cols);
  while (lo < hi) {
    I mid = lo + (hi - lo) / 2;
    if (cscColPtr[mid + 1] <= static_cast<I>(e))
      lo = mid + 1;
    else
      hi = mid;
  }
  const LongType j = static_cast<LongType>(lo);
  const LongType i = static_cast<LongType>(cscRowIdx[e]);

  // Stride-aware write into dense output.
  output[i * outS0 + j * outS1] = cscValues[e];
}

template <typename X, typename I>
static void cscToDenseCuda_(NDArray& cscValues, NDArray& cscRowIdx, NDArray& cscColPtr,
                             NDArray& output) {
  const LongType rows = output.sizeAt(0);
  const LongType cols = output.sizeAt(1);
  const LongType nnz  = cscValues.lengthOf();

  const auto* outStrides = output.stridesOf();
  const LongType outS0   = outStrides[0];
  const LongType outS1   = outStrides[1];

  auto  stream = *output.getContext()->getCudaStream();

  // Zero the output device buffer before scattering nonzeros.
  cscZeroAsync(output.specialBuffer(), static_cast<size_t>(output.lengthOf()) * sizeof(X), stream,
               "csc_to_dense: zeroing the dense output");

  if (nnz == 0) return;

  const X* vBuf  = reinterpret_cast<const X*>(cscValues.specialBuffer());
  const I* riBuf = reinterpret_cast<const I*>(cscRowIdx.specialBuffer());
  const I* cpBuf = reinterpret_cast<const I*>(cscColPtr.specialBuffer());
  X*       oBuf  = reinterpret_cast<X*>(output.specialBuffer());

  const dim3 launchDims = sparseItemLaunchDims("sparse_map", nnz);

  cscToDenseKernel<X, I><<<launchDims.x, launchDims.y, launchDims.z, stream>>>(
      vBuf, riBuf, cpBuf, oBuf, rows, cols, outS0, outS1, nnz);
}

void csc_to_dense(NDArray& cscValues, NDArray& cscRowIdx, NDArray& cscColPtr,
                  NDArray& output) {
  NDArray::prepareSpecialUse({&output}, {&cscValues, &cscRowIdx, &cscColPtr});

  BUILD_DOUBLE_SELECTOR(cscValues.dataType(), cscRowIdx.dataType(), cscToDenseCuda_,
                        (cscValues, cscRowIdx, cscColPtr, output),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({&output}, {&cscValues, &cscRowIdx, &cscColPtr});
}


// ═══════════════════════════════════════════════════════════════════════════
// Section C: dense_to_csc — fully GPU construction
//
// Three-phase pipeline, all on the CUDA stream; no host compute:
//
//   Phase 1 – countPerColKernel:
//     One thread per column j.  Scans rows 0..rows-1 stride-aware via
//     input.stridesOf().  Counts |val| > threshold → colCounts[j].
//     Temporary colCounts allocated via CudaMemoryPool.
//
//   Phase 2 – prefix sum:
//     cscColPtr[0] = 0 via cudaMemsetAsync.
//     inclusivePrefixSumKernel(colCounts[0..cols-1]) → cscColPtr[1..cols].
//     Portable single-block Hillis-Steele scan; processes cols in chunks of
//     the scan block (registry key sparse_scan_chunked, default 512) with a shared carry for arbitrarily large col counts.
//     This gives cscColPtr[c] = start offset of column c for c in [0,cols].
//
//   Phase 3 – scatterCscKernel:
//     One thread per column j.  Re-scans rows 0..rows-1 stride-aware;
//     starts writing at cscColPtr[j] and increments a local counter —
//     no atomics, no contention (each column is owned by exactly one thread).
// ═══════════════════════════════════════════════════════════════════════════

// Phase 1: count nonzeros per column.
template <typename X, typename I>
static SD_KERNEL void countPerColKernel(const X* input,
                                         LongType rows, LongType cols,
                                         LongType s0, LongType s1,
                                         X threshold, I* colCounts) {
  const LongType c = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  I cnt = 0;
  for (LongType r = 0; r < rows; ++r) {
    X val = input[r * s0 + c * s1];
    if (val < static_cast<X>(0)) val = -val;
    if (val > threshold) ++cnt;
  }
  colCounts[c] = cnt;
}

// Phase 3: scatter values and row indices column by column.
template <typename X, typename I>
static SD_KERNEL void scatterCscKernel(const X* input,
                                        LongType rows, LongType cols,
                                        LongType s0, LongType s1,
                                        X threshold,
                                        const I* cscColPtr,
                                        X* cscValues, I* cscRowIdx) {
  const LongType c = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  I pos = cscColPtr[c];  // start of this column's slot in cscValues/cscRowIdx
  for (LongType r = 0; r < rows; ++r) {
    X val    = input[r * s0 + c * s1];
    X absVal = val < static_cast<X>(0) ? -val : val;
    if (absVal > threshold) {
      cscValues[pos] = val;
      cscRowIdx[pos] = static_cast<I>(r);
      ++pos;
    }
  }
}

// ── Phase 2 helper: portable inclusive prefix-sum (no Thrust) ────────────────
//
// Single-block Hillis-Steele scan whose chunk width is blockDim.x (any block size 1..1024 is correct).
// Handles arbitrarily large n by processing it in chunks of blockDim.x
// with an inter-chunk carry cell in shared memory.
//
// Launch as: <<<1, B, (B+1)*sizeof(I), stream>>> with B = BLOCK of the registry key "sparse_scan_chunked" (default 512;
// GRID is structural and not configurable: one block carries the running total; SHARED_MEM_SIZE is a floor on (B+1)*sizeof(I)).
//
// Semantics: dst[i] = src[0] + src[1] + ... + src[i]  for i in [0, n).
// Used as: src=colCounts[0..cols-1], dst=cscColPtr[1..cols]
// so that cscColPtr[c] (=dst[c-1]) = start offset for column c.  ✓
// cscColPtr[0] = 0 is set separately by cudaMemsetAsync before this kernel.

template <typename I>
static SD_KERNEL void inclusivePrefixSumKernel(const I* __restrict__ src,
                                                I* __restrict__ dst,
                                                int n) {
  // smem layout: [0 .. B-1] scan workspace, [B] inter-chunk carry.
  extern __shared__ char smem_raw[];
  I* smem  = reinterpret_cast<I*>(smem_raw);
  I* carry = smem + blockDim.x;  // single carry cell

  const int B = static_cast<int>(blockDim.x);

  if (threadIdx.x == 0) carry[0] = static_cast<I>(0);
  __syncthreads();

  for (int base = 0; base < n; base += B) {
    const int tid = threadIdx.x;
    const int gid = base + tid;

    // Load one chunk; zero-pad threads past the end of src.
    smem[tid] = (gid < n) ? src[gid] : static_cast<I>(0);
    __syncthreads();

    // Hillis-Steele inclusive scan over smem[0..B-1].
    for (int stride = 1; stride < B; stride <<= 1) {
      I val = (tid >= stride) ? smem[tid - stride] : static_cast<I>(0);
      __syncthreads();
      smem[tid] += val;
      __syncthreads();
    }

    // Write chunk result, adjusted by the inter-chunk carry.
    if (gid < n) dst[gid] = smem[tid] + carry[0];
    __syncthreads();

    // Update carry: add this chunk's inclusive total.
    // smem[last_valid] holds the local inclusive sum of the last element
    // in this chunk (without the carry), so carry += smem[last_valid].
    if (threadIdx.x == 0) {
      const int last = (base + B <= n) ? (B - 1) : (n - base - 1);
      carry[0] += smem[last];
    }
    __syncthreads();  // ensure carry[0] is visible to all threads in next iter
  }
}

template <typename X, typename I>
static void denseToCscCuda_(sd::LaunchContext* context, NDArray& input, NDArray& cscValues,
                             NDArray& cscRowIdx, NDArray& cscColPtr, double threshold) {
  const LongType rows = input.sizeAt(0);
  const LongType cols = input.sizeAt(1);
  const X        thr  = static_cast<X>(threshold);

  const auto* strides = input.stridesOf();
  const LongType s0   = strides[0];
  const LongType s1   = strides[1];

  auto* ctx    = context;
  auto  stream = *ctx->getCudaStream();
  const int devId = ctx->getDeviceID();

  const X* inBuf     = reinterpret_cast<const X*>(input.specialBuffer());
  X*       valBuf    = reinterpret_cast<X*>(cscValues.specialBuffer());
  I*       rowBuf    = reinterpret_cast<I*>(cscRowIdx.specialBuffer());
  I*       colPtrBuf = reinterpret_cast<I*>(cscColPtr.specialBuffer());

  // Allocate temp colCounts[cols] from pool — no raw cudaMalloc.
  const size_t colCountsBytes = static_cast<size_t>(cols) * sizeof(I);
  void* colCountsMem = memory::CudaMemoryPool::getInstance().allocate(colCountsBytes, devId, stream);
  if (!colCountsMem) THROW_EXCEPTION("dense_to_csc: CudaMemoryPool failed to allocate colCounts");
  I* colCounts = reinterpret_cast<I*>(colCountsMem);
  cscZeroAsync(colCounts, colCountsBytes, stream, "dense_to_csc: zeroing column counts");

  const dim3 launchDims = sparseItemLaunchDims("sparse_map", cols);

  // ── Phase 1: count nonzeros per column ────────────────────────────────────
  countPerColKernel<X, I><<<launchDims.x, launchDims.y, launchDims.z, stream>>>(
      inBuf, rows, cols, s0, s1, thr, colCounts);

  // ── Phase 2: build cscColPtr via portable inclusive prefix sum ───────────────
  //   cscColPtr[0]       = 0  (set by cudaMemsetAsync)
  //   cscColPtr[1..cols] = inclusive_scan(colCounts[0..cols-1])
  //   → cscColPtr[c] is the start offset for column c (c in 0..cols-1),
  //     and cscColPtr[cols] is the total nnz.
  //   Uses single-block Hillis-Steele with the registry key "sparse_scan_chunked" BLOCK threads (default 512); for cols > BLOCK the
  //   kernel iterates over chunks and carries the running total via shared mem.
  cscZeroAsync(colPtrBuf, sizeof(I), stream, "dense_to_csc: zeroing cscColPtr[0]");
  {
    // BLOCK of "sparse_scan_chunked" (range 1..1024 already checked by csc-G before prepareSpecialUse). GRID is structural: the
    // single block carries the running total across chunks, so the launch is always one block.
    const dim3 scanNamed = getGridStrideLaunchDims("sparse_scan_chunked", 1);
    const size_t derivedSmem = (static_cast<size_t>(scanNamed.y) + 1) * sizeof(I);
    const size_t scanSmem =
        derivedSmem > static_cast<size_t>(scanNamed.z) ? derivedSmem : static_cast<size_t>(scanNamed.z);
    inclusivePrefixSumKernel<I><<<1, scanNamed.y, scanSmem, stream>>>(
        colCounts, colPtrBuf + 1, static_cast<int>(cols));
  }

  // ── Phase 3: scatter values and row indices ────────────────────────────────
  scatterCscKernel<X, I><<<launchDims.x, launchDims.y, launchDims.z, stream>>>(
      inBuf, rows, cols, s0, s1, thr,
      colPtrBuf, valBuf, rowBuf);

  memory::CudaMemoryPool::getInstance().free(colCountsMem, devId, stream);
}

void dense_to_csc(sd::LaunchContext* context, NDArray& input, NDArray& cscValues,
                  NDArray& cscRowIdx, NDArray& cscColPtr, double threshold) {
  // Reject an out-of-range BLOCK_SIZE_SPARSE_SCAN_CHUNKED (getGridStrideLaunchDims range-checks every axis of the key,
  // environment overrides included, and rejects rather than clamps) while no prepare/register bracket is open. The kernel
  // is blockDim-agnostic, so every block size in 1..1024 is valid.
  (void)getGridStrideLaunchDims("sparse_scan_chunked", 1);
  NDArray::prepareSpecialUse({&cscValues, &cscRowIdx, &cscColPtr}, {&input});

  BUILD_DOUBLE_SELECTOR(input.dataType(), cscRowIdx.dataType(), denseToCscCuda_,
                        (context, input, cscValues, cscRowIdx, cscColPtr, threshold),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({&cscValues, &cscRowIdx, &cscColPtr}, {&input});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
