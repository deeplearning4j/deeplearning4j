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

#include <cuda_runtime.h>
#include <array/DataTypeUtils.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/helpers/sparse_blas.h>
#include <system/op_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <math/templatemath.h>

#include <type_traits>

#if defined(HAVE_CUSPARSE)
#include <cusparse_v2.h>
#endif

namespace sd {
namespace ops {
namespace helpers {

// The dtype contract of csr_spmv / csr_spmm / sddmm (generic/sparse/*.cpp DECLARE_TYPES), kept whole:
// - the values X (values, or D1 for sddmm) and the dense operand Y (x, B, or D2) are independent floating types;
// - the index arrays (colIdx, rowPtr) are any integer type (ALL_INTS; the ops REQUIRE the two to match);
// - the output is any floating type, the shape function's default being X.
// Every product folds in AccT = DOUBLE_OR_FLOAT32 of X and Y (kernelspec::DoubleOrFloat32AccT: DOUBLE when either is
// DOUBLE, FLOAT32 otherwise), from 0 in ascending k, and is written into the output's own type once, at the store.
// The index arrays are read as LongType: an INT64 array in place through its stride, any other type widened once per
// call into a stream-ordered dense LongType copy (widenIndexKernel), so no kernel switches on a dtype per element.
// Every operand is read through its own stride, from specialBuffer(), which already points at a view's first element.
//
// Instantiations: each fold kernel and dispatcher is templated on (X, Y) over SD_FLOAT_TYPES x SD_FLOAT_TYPES; the
// index widening on the index type over SD_INTEGER_TYPES; the store on (AccT, output) -- AccT is FLOAT32 or DOUBLE.
// With the 4 float and 8 integer types of a full build that is 16 per fold kernel, against 8 (4 floats x the 2
// SD_INDEXING_TYPES) before, plus 8 widening and 8 store kernels shared by the three ops.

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

// sparse_spmm_tile: the 2-D SpMM kernels use no shared tile, so BLOCK_SIZE_SPARSE_SPMM_TILE (T) is a free tile edge:
// block = dim3(T, T), grid = ceil(rows / T) x ceil(n / T) (GRID_SIZE_SPARSE_SPMM_TILE is unused, the grid is
// structural and not configurable). T must keep T * T <= 1024 threads and grid.y = ceil(n / T) must stay within the
// 65535 CUDA limit.
static void sparseSpmmTileLaunchDims(LongType rows, LongType n, dim3& grid, dim3& block, unsigned int& shared) {
  const dim3 named = getLaunchDims("sparse_spmm_tile");
  const int tile = static_cast<int>(named.y);
  const int smem = static_cast<int>(named.z);
  if (tile < 1 || tile > 32)
    THROW_EXCEPTION(("sparse_spmm_tile: BLOCK_SIZE_SPARSE_SPMM_TILE " + std::to_string(tile) +
                     " is outside [1, 32] (the block is tile x tile threads, at most 1024)").c_str());
  if (smem < 0 || smem > 48 * 1024)
    THROW_EXCEPTION(("sparse_spmm_tile: SHARED_MEM_SIZE_SPARSE_SPMM_TILE " + std::to_string(smem) +
                     " is outside [0, 49152]").c_str());
  const LongType gridX = (rows + tile - 1) / tile;
  const LongType gridY = (n + tile - 1) / tile;
  if (gridX > 2147483647LL || gridY > 65535)
    THROW_EXCEPTION(("sparse_spmm_tile: grid " + std::to_string(gridX) + " x " + std::to_string(gridY) +
                     " exceeds the CUDA limits (2147483647 x 65535)").c_str());
  block = dim3(static_cast<unsigned int>(tile), static_cast<unsigned int>(tile));
  grid = dim3(static_cast<unsigned int>(gridX), static_cast<unsigned int>(gridY));
  shared = static_cast<unsigned int>(smem);
}

// The stride of a rank-1 operand (1 for an empty one, which no kernel reads).
static LongType vectorStride(NDArray& a) { return a.lengthOf() > 0 ? a.stridesOf()[0] : 1; }

// A rank-1 operand cuSPARSE may read as a dense vector: unit stride (a one-element operand has no step to honour).
// cuSPARSE descriptors take a base pointer and an extent, never a stride, so a stepped view must take the kernels below.
static bool unitStrideVector(NDArray& a) { return a.lengthOf() <= 1 || a.stridesOf()[0] == 1; }

// ===========================================================================
// Type-mapping helpers (compile-time, host-callable)
// ===========================================================================

#if defined(HAVE_CUSPARSE)

// Map C++ floating type → CUDA data type constant used by cuSPARSE generic API
template <typename T>
static cudaDataType cusparseValueType();

template <> SD_INLINE cudaDataType cusparseValueType<float>()    { return CUDA_R_32F; }
template <> SD_INLINE cudaDataType cusparseValueType<double>()   { return CUDA_R_64F; }
template <> SD_INLINE cudaDataType cusparseValueType<float16>()  { return CUDA_R_16F; }
template <> SD_INLINE cudaDataType cusparseValueType<bfloat16>() { return CUDA_R_16BF; }

// The cuSPARSE index types: 32- and 64-bit signed. Any other index type takes the hand-written kernels.
static bool cusparseIndexable(DataType t) { return t == DataType::INT32 || t == DataType::INT64; }
static cusparseIndexType_t cusparseIndexTypeOf(DataType t) {
  return t == DataType::INT64 ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
}

// Per-type cuSPARSE compute traits.
// float and double have a natural cuSPARSE compute type.
// float16/bfloat16 require CUDA_R_32F compute with float scalars — but cuSPARSE
// support for those type combinations varies across versions.  Mark them as
// unsupported here so the code falls through to the hand-written kernels.
template <typename X>
struct CusparseComputeTraits {
  static constexpr bool    supported   = false;
  static constexpr cudaDataType computeType = CUDA_R_32F;  // placeholder
  using scalar_t = float;
  static scalar_t one()  { return 1.0f; }
  static scalar_t zero() { return 0.0f; }
};
template <>
struct CusparseComputeTraits<float> {
  static constexpr bool    supported   = true;
  static constexpr cudaDataType computeType = CUDA_R_32F;
  using scalar_t = float;
  static scalar_t one()  { return 1.0f; }
  static scalar_t zero() { return 0.0f; }
};
template <>
struct CusparseComputeTraits<double> {
  static constexpr bool    supported   = true;
  static constexpr cudaDataType computeType = CUDA_R_64F;
  using scalar_t = double;
  static scalar_t one()  { return 1.0; }
  static scalar_t zero() { return 0.0; }
};

// cuSPARSE computes in the value type itself: only a call whose values, dense operand and output are one type it
// supports, with 32/64-bit indices, may take it.
template <typename X, typename Y>
static constexpr bool cusparseTyped() {
  return std::is_same<X, Y>::value && CusparseComputeTraits<X>::supported;
}

#endif  // HAVE_CUSPARSE

// ===========================================================================
// Index widening and the AccT store (shared by the three ops)
// ===========================================================================

template <typename I>
static SD_KERNEL void widenIndexKernel(const I* src, LongType srcStride, LongType* dst, LongType length) {
  const LongType k = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= length) return;
  dst[k] = static_cast<LongType>(src[k * srcStride]);
}

template <typename I>
static void launchWidenIndex(NDArray& index, LongType* dst, cudaStream_t* stream) {
  const LongType length = index.lengthOf();
  const dim3 dims = sparseItemLaunchDims("sparse_map", length);
  widenIndexKernel<I><<<dims.x, dims.y, dims.z, *stream>>>(reinterpret_cast<const I*>(index.specialBuffer()),
                                                           vectorStride(index), dst, length);
}

// An index array as the fold kernels read it: LongType elements at `stride`. `owned` is the stream-ordered widened copy
// to release, null when the array is INT64 and read in place.
struct SparseIndexOperand {
  const LongType* data = nullptr;
  LongType stride = 1;
  LongType* owned = nullptr;
};

static SparseIndexOperand sparseIndexOperand(NDArray& index, int deviceId, cudaStream_t* stream) {
  SparseIndexOperand operand;
  if (index.dataType() == DataType::INT64) {
    operand.data = reinterpret_cast<const LongType*>(index.specialBuffer());
    operand.stride = vectorStride(index);
    return operand;
  }
  const LongType length = index.lengthOf();
  if (length == 0) return operand;
  operand.owned = reinterpret_cast<LongType*>(memory::CudaMemoryPool::getInstance().allocate(
      static_cast<size_t>(length) * sizeof(LongType), deviceId, *stream));
  BUILD_SINGLE_SELECTOR(index.dataType(), launchWidenIndex, (index, operand.owned, stream), SD_INTEGER_TYPES);
  operand.data = operand.owned;
  return operand;
}

static void releaseSparseIndexOperand(SparseIndexOperand& operand, int deviceId, cudaStream_t* stream) {
  if (operand.owned != nullptr) memory::CudaMemoryPool::getInstance().free(operand.owned, deviceId, *stream);
  operand.owned = nullptr;
}

// The AccT results cast into their output: element p of the row-major [length / n, n] results lands at output
// (p / n, p % n) through the output's own strides, in the output's own type Z.
template <typename A, typename Z>
static SD_KERNEL void storeAccumulatedKernel(const A* acc, Z* out, LongType length, LongType n,
                                             LongType outStride0, LongType outStride1) {
  const LongType p = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= length) return;
  out[(p / n) * outStride0 + (p % n) * outStride1] = static_cast<Z>(acc[p]);
}

template <typename Z, typename A>
static void launchStoreAccumulated(const A* acc, NDArray& out, LongType length, LongType n, LongType outStride0,
                                   LongType outStride1, cudaStream_t* stream) {
  const dim3 dims = sparseItemLaunchDims("sparse_map", length);
  storeAccumulatedKernel<A, Z><<<dims.x, dims.y, dims.z, *stream>>>(acc, reinterpret_cast<Z*>(out.specialBuffer()),
                                                                    length, n, outStride0, outStride1);
}

// Where a fold kernel writes its AccT results: straight into the output when the output's type IS AccT (its own
// strides), otherwise into a stream-ordered dense AccT scratch that finishAccumulatorTarget casts into the output. A
// scatter (transposed) fold needs its target zeroed: the output already is (OUTPUT_NULLIFIED), the scratch is zeroed on
// the stream.
template <typename A>
struct AccumulatorTarget {
  A* data = nullptr;
  LongType stride0 = 1;
  LongType stride1 = 1;
  A* scratch = nullptr;
};

template <typename A>
static AccumulatorTarget<A> accumulatorTarget(NDArray& out, LongType n, bool zeroed, int deviceId, cudaStream_t* stream,
                                              const char* op) {
  AccumulatorTarget<A> target;
  if (out.dataType() == DataTypeUtils::fromT<A>()) {
    target.data = reinterpret_cast<A*>(out.specialBuffer());
    target.stride0 = out.rankOf() >= 1 ? out.stridesOf()[0] : 1;
    target.stride1 = out.rankOf() >= 2 ? out.stridesOf()[1] : 0;
    return target;
  }
  const size_t bytes = static_cast<size_t>(out.lengthOf()) * sizeof(A);
  target.scratch = reinterpret_cast<A*>(memory::CudaMemoryPool::getInstance().allocate(bytes, deviceId, *stream));
  if (zeroed && cudaMemsetAsync(target.scratch, 0, bytes, *stream) != cudaSuccess) {
    memory::CudaMemoryPool::getInstance().free(target.scratch, deviceId, *stream);
    THROW_EXCEPTION((std::string(op) + ": zeroing the AccT accumulator failed").c_str());
  }
  target.data = target.scratch;
  target.stride0 = n;
  target.stride1 = 1;
  return target;
}

// A scratch target cast into the output, then released (stream-ordered); nothing to do for a direct target.
template <typename A>
static void finishAccumulatorTarget(AccumulatorTarget<A>& target, NDArray& out, LongType n, int deviceId,
                                    cudaStream_t* stream) {
  if (target.scratch == nullptr) return;
  const LongType outStride0 = out.rankOf() >= 1 ? out.stridesOf()[0] : 1;
  const LongType outStride1 = out.rankOf() >= 2 ? out.stridesOf()[1] : 0;
  BUILD_SINGLE_SELECTOR(out.dataType(), launchStoreAccumulated,
                        (target.scratch, out, out.lengthOf(), n, outStride0, outStride1, stream), SD_FLOAT_TYPES);
  memory::CudaMemoryPool::getInstance().free(target.scratch, deviceId, *stream);
  target.scratch = nullptr;
}

// ===========================================================================
// Hand-written CUDA kernels (every type combination; cuSPARSE takes the dense same-type float/double calls)
// ===========================================================================

// ---- SpMV kernels ----------------------------------------------------------

template <typename X, typename Y, typename A>
static SD_KERNEL void csrSpMVKernel(const X* values, const LongType* colIdx, const LongType* rowPtr,
                                     const Y* x, A* target,
                                     LongType rows, LongType vStride, LongType ciStride, LongType rpStride,
                                     LongType xStride0, LongType targetStride) {
  const LongType r = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const LongType start = rowPtr[r * rpStride];
  const LongType end   = rowPtr[(r + 1) * rpStride];
  A acc = static_cast<A>(0);
  for (LongType k = start; k < end; ++k) {
    acc += static_cast<A>(values[k * vStride]) * static_cast<A>(x[colIdx[k * ciStride] * xStride0]);
  }
  target[r * targetStride] = acc;
}

// Transpose SpMV: target[colIdx[k]] += values[k]*x[i] — requires atomicAdd.
// Generic atomicAdd for double (CUDA < 6.0 lacked it; we define it defensively).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
SD_DEVICE static double atomicAddDouble(double* addr, double val) {
  unsigned long long int* ptr = (unsigned long long int*)addr;
  unsigned long long int old  = *ptr, assumed;
  do {
    assumed = old;
    old = atomicCAS(ptr, assumed,
                    __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
  return __longlong_as_double(old);
}
#endif

template <typename X, typename Y, typename A>
static SD_KERNEL void csrSpMVTransposeKernel(const X* values, const LongType* colIdx, const LongType* rowPtr,
                                              const Y* x, A* target,
                                              LongType rows, LongType vStride, LongType ciStride, LongType rpStride,
                                              LongType xStride0, LongType targetStride) {
  const LongType r = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const LongType start = rowPtr[r * rpStride];
  const LongType end   = rowPtr[(r + 1) * rpStride];
  const A xi = static_cast<A>(x[r * xStride0]);
  for (LongType k = start; k < end; ++k) {
    sd::math::atomics::sd_atomicAdd(&target[colIdx[k * ciStride] * targetStride],
                                    static_cast<A>(static_cast<A>(values[k * vStride]) * xi));
  }
}

// ---- SpMM kernels ----------------------------------------------------------

template <typename X, typename Y, typename A>
static SD_KERNEL void csrSpMMKernel(const X* values, const LongType* colIdx, const LongType* rowPtr,
                                     const Y* B, A* target,
                                     LongType rows, LongType n,
                                     LongType vStride, LongType ciStride, LongType rpStride,
                                     LongType bStride0, LongType bStride1,
                                     LongType targetStride0, LongType targetStride1) {
  // Map threadIdx.x -> column j and threadIdx.y -> row r (block is square tile x tile):
  // threads in the same warp share row r (uniform CSR scan, zero warp divergence) and
  // issue coalesced reads/writes across consecutive columns j of B and target.
  const LongType j = static_cast<LongType>(blockIdx.y) * blockDim.x + threadIdx.x;
  const LongType r = static_cast<LongType>(blockIdx.x) * blockDim.y + threadIdx.y;
  if (r >= rows || j >= n) return;

  const LongType start = rowPtr[r * rpStride];
  const LongType end   = rowPtr[(r + 1) * rpStride];
  const LongType jBOff = j * bStride1;
  A acc = static_cast<A>(0);
  for (LongType k = start; k < end; ++k) {
    acc += static_cast<A>(values[k * vStride]) * static_cast<A>(B[colIdx[k * ciStride] * bStride0 + jBOff]);
  }
  target[r * targetStride0 + j * targetStride1] = acc;
}

template <typename X, typename Y, typename A>
static SD_KERNEL void csrSpMMTransposeKernel(const X* values, const LongType* colIdx, const LongType* rowPtr,
                                              const Y* B, A* target,
                                              LongType rows, LongType n,
                                              LongType vStride, LongType ciStride, LongType rpStride,
                                              LongType bStride0, LongType bStride1,
                                              LongType targetStride0, LongType targetStride1) {
  // 2D tile mapping matching csrSpMMKernel: threadIdx.x -> j, threadIdx.y -> r.
  // B[r, j] is loaded once per (r, j), threads in a warp share row r, and atomicAdds
  // into target[ci, j] are coalesced across j.
  const LongType j = static_cast<LongType>(blockIdx.y) * blockDim.x + threadIdx.x;
  const LongType r = static_cast<LongType>(blockIdx.x) * blockDim.y + threadIdx.y;
  if (r >= rows || j >= n) return;

  const LongType start = rowPtr[r * rpStride];
  const LongType end   = rowPtr[(r + 1) * rpStride];
  const A brj = static_cast<A>(B[r * bStride0 + j * bStride1]);
  const LongType jTOff = j * targetStride1;
  for (LongType k = start; k < end; ++k) {
    const LongType ci = colIdx[k * ciStride];
    const A v = static_cast<A>(values[k * vStride]);
    sd::math::atomics::sd_atomicAdd(&target[ci * targetStride0 + jTOff],
                                    static_cast<A>(v * brj));
  }
}

// ---- SDDMM kernel ----------------------------------------------------------

template <typename X, typename Y, typename A>
static SD_KERNEL void sddmmKernel(const LongType* rowPtr, const LongType* colIdx,
                                   const X* D1, const Y* D2, A* target,
                                   LongType rows, LongType nnz, LongType p,
                                   LongType rpStride, LongType ciStride, LongType targetStride,
                                   LongType d1Stride0, LongType d1Stride1,
                                   LongType d2Stride0, LongType d2Stride1) {
  // One thread per CSR nonzero k
  const LongType k = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nnz) return;

  // Binary search for row i such that rowPtr[i] <= k < rowPtr[i+1]
  LongType lo = 0, hi = rows - 1, row = 0;
  while (lo <= hi) {
    LongType mid = (lo + hi) / 2;
    const LongType rowStart = rowPtr[mid * rpStride];
    if (rowStart <= k && k < rowPtr[(mid + 1) * rpStride]) {
      row = mid;
      break;
    } else if (rowStart > k) {
      hi = mid - 1;
    } else {
      lo = mid + 1;
    }
  }

  const LongType j = colIdx[k * ciStride];
  const X* d1Row = D1 + row * d1Stride0;
  const Y* d2Row = D2 + j * d2Stride0;
  A acc = static_cast<A>(0);
  if (d1Stride1 == 1 && d2Stride1 == 1) {
    for (LongType l = 0; l < p; ++l) {
      acc += static_cast<A>(d1Row[l]) * static_cast<A>(d2Row[l]);
    }
  } else {
    for (LongType l = 0; l < p; ++l) {
      acc += static_cast<A>(d1Row[l * d1Stride1]) * static_cast<A>(d2Row[l * d2Stride1]);
    }
  }
  target[k * targetStride] = acc;
}

// ===========================================================================
// csr_spmv  — CUDA dispatch
// ===========================================================================

template <typename X, typename Y>
static void csrSpMVCuda_(NDArray& values, NDArray& colIdx, NDArray& rowPtr,
                          NDArray& x, NDArray& y,
                          sd::LongType rows, sd::LongType cols, int transposeA) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Y>;
  auto stream   = y.getContext()->getCudaStream();
  const int deviceId = y.getContext()->getDeviceID();

  const X* vBuf  = reinterpret_cast<const X*>(values.specialBuffer());
  const Y* xBuf  = reinterpret_cast<const Y*>(x.specialBuffer());

  const LongType vStride  = vectorStride(values);
  const LongType xStride0 = vectorStride(x);

#if defined(HAVE_CUSPARSE)
  // cuSPARSE reads every operand as a dense vector of one type (see unitStrideVector, cusparseTyped); any other call
  // takes the kernels below.
  if constexpr (cusparseTyped<X, Y>()) {
   if (y.dataType() == values.dataType() && cusparseIndexable(colIdx.dataType()) && unitStrideVector(values) &&
       unitStrideVector(colIdx) && unitStrideVector(rowPtr) && unitStrideVector(x) && unitStrideVector(y)) {
    auto* handle = reinterpret_cast<cusparseHandle_t*>(y.getContext()->getCusparseHandle());
    cusparseSetStream(*handle, *stream);

    const LongType nnz     = values.lengthOf();
    const cudaDataType valType  = cusparseValueType<X>();
    const cusparseIndexType_t idxType = cusparseIndexTypeOf(colIdx.dataType());
    using CT = CusparseComputeTraits<X>;
    typename CT::scalar_t alpha = CT::one(), beta = CT::zero();

    // Create sparse CSR descriptor
    cusparseSpMatDescr_t spA;
    cusparseCreateCsr(&spA,
                      static_cast<int64_t>(rows), static_cast<int64_t>(cols),
                      static_cast<int64_t>(nnz),
                      const_cast<void*>(rowPtr.specialBuffer()),
                      const_cast<void*>(colIdx.specialBuffer()),
                      const_cast<void*>(reinterpret_cast<const void*>(vBuf)),
                      idxType,   // rowPtr index type (same as colIdx — enforced by op)
                      idxType,   // colIdx index type
                      CUSPARSE_INDEX_BASE_ZERO,
                      valType);

    const LongType xLen = x.lengthOf();
    const LongType yLen = y.lengthOf();

    cusparseDnVecDescr_t dnX, dnY;
    cusparseCreateDnVec(&dnX, static_cast<int64_t>(xLen),
                        const_cast<void*>(reinterpret_cast<const void*>(xBuf)), valType);
    cusparseCreateDnVec(&dnY, static_cast<int64_t>(yLen), y.specialBuffer(), valType);

    const cusparseOperation_t op = transposeA ? CUSPARSE_OPERATION_TRANSPOSE
                                              : CUSPARSE_OPERATION_NON_TRANSPOSE;

    size_t bufSize = 0;
    cusparseSpMV_bufferSize(*handle, op, &alpha, spA, dnX, &beta, dnY,
                            CT::computeType, CUSPARSE_SPMV_ALG_DEFAULT, &bufSize);

    void* workBuf = nullptr;
    if (bufSize > 0) {
      workBuf = memory::CudaMemoryPool::getInstance().allocate(bufSize, deviceId, *stream);
    }

    cusparseSpMV(*handle, op, &alpha, spA, dnX, &beta, dnY,
                 CT::computeType, CUSPARSE_SPMV_ALG_DEFAULT, workBuf);

    if (workBuf) memory::CudaMemoryPool::getInstance().free(workBuf, deviceId, *stream);
    cusparseDestroyDnVec(dnX);
    cusparseDestroyDnVec(dnY);
    cusparseDestroySpMat(spA);
    return;
   }
  }
#endif

  // ---- Hand-written CUDA kernels ----
  // No row, or no output: y is OUTPUT_NULLIFIED, which is A * x (or A^T * x) of an empty A.
  if (rows == 0 || y.lengthOf() == 0) return;
  SparseIndexOperand ci = sparseIndexOperand(colIdx, deviceId, stream);
  SparseIndexOperand rp = sparseIndexOperand(rowPtr, deviceId, stream);
  AccumulatorTarget<AccT> target = accumulatorTarget<AccT>(y, 1, transposeA != 0, deviceId, stream, "csr_spmv");
  const dim3 launchDims = sparseItemLaunchDims("sparse_map", rows);
  if (transposeA == 0) {
    csrSpMVKernel<X, Y, AccT><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
        vBuf, ci.data, rp.data, xBuf, target.data, rows, vStride, ci.stride, rp.stride, xStride0, target.stride0);
  } else {
    csrSpMVTransposeKernel<X, Y, AccT><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
        vBuf, ci.data, rp.data, xBuf, target.data, rows, vStride, ci.stride, rp.stride, xStride0, target.stride0);
  }
  finishAccumulatorTarget(target, y, 1, deviceId, stream);
  releaseSparseIndexOperand(ci, deviceId, stream);
  releaseSparseIndexOperand(rp, deviceId, stream);
}

void csr_spmv(NDArray& values, NDArray& colIdx, NDArray& rowPtr,
              NDArray& x, NDArray& y,
              sd::LongType rows, sd::LongType cols, int transposeA) {
  NDArray::prepareSpecialUse({&y}, {&values, &colIdx, &rowPtr, &x});

  BUILD_DOUBLE_SELECTOR(values.dataType(), x.dataType(), csrSpMVCuda_,
                        (values, colIdx, rowPtr, x, y, rows, cols, transposeA),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);

  NDArray::registerSpecialUse({&y}, {&values, &colIdx, &rowPtr, &x});
}

// ===========================================================================
// csr_spmm  — CUDA dispatch
// ===========================================================================

template <typename X, typename Y>
static void csrSpMMCuda_(NDArray& values, NDArray& colIdx, NDArray& rowPtr,
                          NDArray& B, NDArray& C,
                          sd::LongType rows, sd::LongType cols, int transposeA) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Y>;
  auto stream    = C.getContext()->getCudaStream();
  const int deviceId = C.getContext()->getDeviceID();

  const X* vBuf  = reinterpret_cast<const X*>(values.specialBuffer());
  const Y* bBuf  = reinterpret_cast<const Y*>(B.specialBuffer());

  const LongType n       = B.sizeAt(1);
  const LongType vStride  = vectorStride(values);
  const LongType bStride0 = B.stridesOf()[0];
  const LongType bStride1 = B.stridesOf()[1];
  const LongType cStride0 = C.stridesOf()[0];
  const LongType cStride1 = C.stridesOf()[1];

#if defined(HAVE_CUSPARSE)
  if constexpr (cusparseTyped<X, Y>()) {
    // B and C must be contiguous row-major for cuSPARSE DnMat, the sparse arrays dense vectors (the CSR descriptor
    // takes base pointers only), every operand one type and the indices 32/64-bit; otherwise the kernels below.
    const bool bContiguous = (bStride1 == 1 && bStride0 == n);
    const bool cContiguous = (cStride1 == 1);
    const bool sparseContiguous = unitStrideVector(values) && unitStrideVector(colIdx) && unitStrideVector(rowPtr);
    const bool typed = C.dataType() == values.dataType() && cusparseIndexable(colIdx.dataType());

    if (bContiguous && cContiguous && sparseContiguous && typed) {
      auto* handle = reinterpret_cast<cusparseHandle_t*>(C.getContext()->getCusparseHandle());
      cusparseSetStream(*handle, *stream);

      const LongType nnz = values.lengthOf();
      const cudaDataType valType = cusparseValueType<X>();
      const cusparseIndexType_t idxType = cusparseIndexTypeOf(colIdx.dataType());
      using CT = CusparseComputeTraits<X>;
      typename CT::scalar_t alpha = CT::one(), beta = CT::zero();

      // Sparse A
      cusparseSpMatDescr_t spA;
      cusparseCreateCsr(&spA,
                        static_cast<int64_t>(rows), static_cast<int64_t>(cols),
                        static_cast<int64_t>(nnz),
                        const_cast<void*>(rowPtr.specialBuffer()),
                        const_cast<void*>(colIdx.specialBuffer()),
                        const_cast<void*>(reinterpret_cast<const void*>(vBuf)),
                        idxType,   // rowPtr — same integer type as colIdx
                        idxType,   // colIdx
                        CUSPARSE_INDEX_BASE_ZERO,
                        valType);

      // Dense B: [Brows, n]
      const LongType Brows = B.sizeAt(0);
      cusparseDnMatDescr_t dnB, dnC;
      cusparseCreateDnMat(&dnB,
                          static_cast<int64_t>(Brows), static_cast<int64_t>(n),
                          static_cast<int64_t>(n),  // leading dim (row-major)
                          const_cast<void*>(reinterpret_cast<const void*>(bBuf)),
                          valType, CUSPARSE_ORDER_ROW);

      // Dense C: [Crows, n], leading dim = cStride0
      const LongType Crows = C.sizeAt(0);
      cusparseCreateDnMat(&dnC,
                          static_cast<int64_t>(Crows), static_cast<int64_t>(n),
                          static_cast<int64_t>(cStride0),
                          C.specialBuffer(),
                          valType, CUSPARSE_ORDER_ROW);

      const cusparseOperation_t op = transposeA ? CUSPARSE_OPERATION_TRANSPOSE
                                                : CUSPARSE_OPERATION_NON_TRANSPOSE;

      size_t bufSize = 0;
      cusparseSpMM_bufferSize(*handle, op, CUSPARSE_OPERATION_NON_TRANSPOSE,
                              &alpha, spA, dnB, &beta, dnC,
                              CT::computeType, CUSPARSE_SPMM_ALG_DEFAULT, &bufSize);

      void* workBuf = nullptr;
      if (bufSize > 0) {
        workBuf = memory::CudaMemoryPool::getInstance().allocate(bufSize, deviceId, *stream);
      }

      cusparseSpMM(*handle, op, CUSPARSE_OPERATION_NON_TRANSPOSE,
                   &alpha, spA, dnB, &beta, dnC,
                   CT::computeType, CUSPARSE_SPMM_ALG_DEFAULT, workBuf);

      if (workBuf) memory::CudaMemoryPool::getInstance().free(workBuf, deviceId, *stream);
      cusparseDestroyDnMat(dnB);
      cusparseDestroyDnMat(dnC);
      cusparseDestroySpMat(spA);
      return;
    }
  }
#endif

  // ---- Hand-written CUDA kernels ----
  // No row, no column of B, or no output: C is OUTPUT_NULLIFIED, which is the product of an empty operand.
  if (rows == 0 || n == 0 || C.lengthOf() == 0) return;
  SparseIndexOperand ci = sparseIndexOperand(colIdx, deviceId, stream);
  SparseIndexOperand rp = sparseIndexOperand(rowPtr, deviceId, stream);
  AccumulatorTarget<AccT> target = accumulatorTarget<AccT>(C, n, transposeA != 0, deviceId, stream, "csr_spmm");
  dim3 grid, block;
  unsigned int tileShared = 0;
  sparseSpmmTileLaunchDims(rows, n, grid, block, tileShared);
  if (transposeA == 0) {
    csrSpMMKernel<X, Y, AccT><<<grid, block, tileShared, *stream>>>(
        vBuf, ci.data, rp.data, bBuf, target.data,
        rows, n, vStride, ci.stride, rp.stride, bStride0, bStride1, target.stride0, target.stride1);
  } else {
    csrSpMMTransposeKernel<X, Y, AccT><<<grid, block, tileShared, *stream>>>(
        vBuf, ci.data, rp.data, bBuf, target.data,
        rows, n, vStride, ci.stride, rp.stride, bStride0, bStride1, target.stride0, target.stride1);
  }
  finishAccumulatorTarget(target, C, n, deviceId, stream);
  releaseSparseIndexOperand(ci, deviceId, stream);
  releaseSparseIndexOperand(rp, deviceId, stream);
}

void csr_spmm(NDArray& values, NDArray& colIdx, NDArray& rowPtr,
              NDArray& B, NDArray& C,
              sd::LongType rows, sd::LongType cols, int transposeA) {
  NDArray::prepareSpecialUse({&C}, {&values, &colIdx, &rowPtr, &B});

  BUILD_DOUBLE_SELECTOR(values.dataType(), B.dataType(), csrSpMMCuda_,
                        (values, colIdx, rowPtr, B, C, rows, cols, transposeA),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);

  NDArray::registerSpecialUse({&C}, {&values, &colIdx, &rowPtr, &B});
}

// ===========================================================================
// sddmm  — CUDA dispatch
// ===========================================================================

template <typename X, typename Y>
static void sddmmCuda_(NDArray& rowPtr, NDArray& colIdx,
                        NDArray& D1, NDArray& D2, NDArray& outValues,
                        sd::LongType rows, sd::LongType cols) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Y>;
  auto stream    = outValues.getContext()->getCudaStream();
  const int deviceId = outValues.getContext()->getDeviceID();

  const X* d1Buf  = reinterpret_cast<const X*>(D1.specialBuffer());
  const Y* d2Buf  = reinterpret_cast<const Y*>(D2.specialBuffer());

  const LongType p  = D1.sizeAt(1);
  const LongType nnz = outValues.lengthOf();

  const LongType d1Stride0 = D1.stridesOf()[0];
  const LongType d1Stride1 = D1.stridesOf()[1];
  const LongType d2Stride0 = D2.stridesOf()[0];
  const LongType d2Stride1 = D2.stridesOf()[1];

#if defined(HAVE_CUSPARSE)
  if constexpr (cusparseTyped<X, Y>()) {
    // cusparseSDDMM: C = alpha * (A * B) ⊙ spy(C) + beta * C
    // A = D1 [rows, p] (dense), opA = NON_TRANSPOSE
    // B = D2 [cols, p] (dense), opB = TRANSPOSE  → effective B = [p, cols]
    // C = sparse [rows, cols] (our output)
    //
    // Only valid when D1/D2 are contiguous row-major, the sparse pattern and its values dense vectors (the CSR
    // descriptor takes base pointers only), every operand one type and the indices 32/64-bit.
    const bool d1Contiguous = (d1Stride1 == 1 && d1Stride0 == p);
    const bool d2Contiguous = (d2Stride1 == 1 && d2Stride0 == p);
    const bool sparseContiguous =
        unitStrideVector(rowPtr) && unitStrideVector(colIdx) && unitStrideVector(outValues);
    const bool typed = outValues.dataType() == D1.dataType() && cusparseIndexable(colIdx.dataType());

    if (d1Contiguous && d2Contiguous && sparseContiguous && typed) {
      auto* handle = reinterpret_cast<cusparseHandle_t*>(outValues.getContext()->getCusparseHandle());
      cusparseSetStream(*handle, *stream);

      const cudaDataType valType = cusparseValueType<X>();
      const cusparseIndexType_t idxType = cusparseIndexTypeOf(colIdx.dataType());
      using CT = CusparseComputeTraits<X>;
      typename CT::scalar_t alpha = CT::one(), beta = CT::zero();

      // Sparse output C descriptor
      cusparseSpMatDescr_t spC;
      cusparseCreateCsr(&spC,
                        static_cast<int64_t>(rows), static_cast<int64_t>(cols),
                        static_cast<int64_t>(nnz),
                        const_cast<void*>(rowPtr.specialBuffer()),
                        const_cast<void*>(colIdx.specialBuffer()),
                        outValues.specialBuffer(),
                        idxType,   // rowPtr — same integer type as colIdx
                        idxType,   // colIdx
                        CUSPARSE_INDEX_BASE_ZERO,
                        valType);

      // Dense A = D1 [rows, p]
      cusparseDnMatDescr_t dnA, dnB;
      cusparseCreateDnMat(&dnA,
                          static_cast<int64_t>(rows), static_cast<int64_t>(p),
                          static_cast<int64_t>(p),
                          const_cast<void*>(reinterpret_cast<const void*>(d1Buf)),
                          valType, CUSPARSE_ORDER_ROW);

      // Dense B = D2 [cols, p] (transposed in the call → effective [p, cols])
      cusparseCreateDnMat(&dnB,
                          static_cast<int64_t>(cols), static_cast<int64_t>(p),
                          static_cast<int64_t>(p),
                          const_cast<void*>(reinterpret_cast<const void*>(d2Buf)),
                          valType, CUSPARSE_ORDER_ROW);

      size_t bufSize = 0;
      cusparseSDDMM_bufferSize(*handle,
                               CUSPARSE_OPERATION_NON_TRANSPOSE,  // opA: D1
                               CUSPARSE_OPERATION_TRANSPOSE,      // opB: D2^T
                               &alpha, dnA, dnB, &beta, spC,
                               CT::computeType, CUSPARSE_SDDMM_ALG_DEFAULT, &bufSize);

      void* workBuf = nullptr;
      if (bufSize > 0) {
        workBuf = memory::CudaMemoryPool::getInstance().allocate(bufSize, deviceId, *stream);
      }

      // Preprocess (required by cuSPARSE SDDMM before the compute call)
      cusparseSDDMM_preprocess(*handle,
                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                               CUSPARSE_OPERATION_TRANSPOSE,
                               &alpha, dnA, dnB, &beta, spC,
                               CT::computeType, CUSPARSE_SDDMM_ALG_DEFAULT, workBuf);

      cusparseSDDMM(*handle,
                    CUSPARSE_OPERATION_NON_TRANSPOSE,
                    CUSPARSE_OPERATION_TRANSPOSE,
                    &alpha, dnA, dnB, &beta, spC,
                    CT::computeType, CUSPARSE_SDDMM_ALG_DEFAULT, workBuf);

      if (workBuf) memory::CudaMemoryPool::getInstance().free(workBuf, deviceId, *stream);
      cusparseDestroyDnMat(dnA);
      cusparseDestroyDnMat(dnB);
      cusparseDestroySpMat(spC);
      return;
    }
  }
#endif

  // ---- Hand-written CUDA kernel (one thread per NNZ) ----
  if (nnz == 0) return;
  SparseIndexOperand rp = sparseIndexOperand(rowPtr, deviceId, stream);
  SparseIndexOperand ci = sparseIndexOperand(colIdx, deviceId, stream);
  AccumulatorTarget<AccT> target = accumulatorTarget<AccT>(outValues, 1, false, deviceId, stream, "sddmm");
  const dim3 launchDims = sparseItemLaunchDims("sparse_map", nnz);
  sddmmKernel<X, Y, AccT><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      rp.data, ci.data, d1Buf, d2Buf, target.data,
      rows, nnz, p, rp.stride, ci.stride, target.stride0,
      d1Stride0, d1Stride1, d2Stride0, d2Stride1);
  finishAccumulatorTarget(target, outValues, 1, deviceId, stream);
  releaseSparseIndexOperand(rp, deviceId, stream);
  releaseSparseIndexOperand(ci, deviceId, stream);
}

void sddmm(NDArray& rowPtr, NDArray& colIdx,
           NDArray& D1, NDArray& D2, NDArray& outValues,
           sd::LongType rows, sd::LongType cols) {
  NDArray::prepareSpecialUse({&outValues}, {&rowPtr, &colIdx, &D1, &D2});

  BUILD_DOUBLE_SELECTOR(D1.dataType(), D2.dataType(), sddmmCuda_,
                        (rowPtr, colIdx, D1, D2, outValues, rows, cols),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);

  NDArray::registerSpecialUse({&outValues}, {&rowPtr, &colIdx, &D1, &D2});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
