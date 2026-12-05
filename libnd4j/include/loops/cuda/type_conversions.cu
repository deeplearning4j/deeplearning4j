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
//
//
#include <execution/LaunchContext.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <loops/type_conversions.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <types/types.h>

#include <string>
#include <type_traits>

namespace sd {
namespace {
// convertTypes contract: work runs on the caller's stream and falls back to the default
// LaunchContext stream when none is supplied. extras[1] is the Java CudaContext.getOldStream()
// pointer, which addresses a cell HOLDING the cudaStream_t (getCublasStream() dereferences it),
// so it already is a cudaStream_t* - the same reading as prescanArrayRecursive.
SD_HOST cudaStream_t *convertTypesStream(Pointer *extras) {
  if (extras != nullptr && extras[1] != nullptr) return reinterpret_cast<cudaStream_t *>(extras[1]);
  return LaunchContext::defaultContext()->getCudaStream();
}

// 1-D grid-stride launch shape from the LaunchDims registry: GRID is a cap, shrunk to the work.
SD_HOST dim3 convertTypesDims(const char *key, LongType work) {
  dim3 dims = getLaunchDims(key);
  int device = 0;
  int maxThreads = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&maxThreads, cudaDevAttrMaxThreadsPerBlock, device);
  if (dims.x == 0 || dims.y == 0 || (maxThreads > 0 && dims.y > static_cast<unsigned int>(maxThreads))) {
    std::string msg = std::string("convertTypes: invalid launch dims for '") + key + "': grid=" +
                      std::to_string(dims.x) + " block=" + std::to_string(dims.y) +
                      " (max threads per block " + std::to_string(maxThreads) + ")";
    THROW_EXCEPTION(msg.c_str());
  }
  const LongType needed = (work + dims.y - 1) / dims.y;
  if (needed < static_cast<LongType>(dims.x)) dims.x = needed < 1 ? 1u : static_cast<unsigned int>(needed);
  return dims;
}
}  // namespace

template <typename S, typename T>
void TypeCast::convertGenericCuda(Pointer *extras, void *dx, LongType N, void *dz) {
  if (N <= 0) return;
  auto stream = convertTypesStream(extras);

  if constexpr (std::is_same<S, T>::value) {
    // Same-type conversion is a copy; stream-ordered, no host synchronization.
    if (dx == dz) return;
    // Through CudaMemoryPool: either side may be pool memory, whose readiness the copy must honour.
    cudaError_t res = memory::CudaMemoryPool::memcpyAsync(dz, dx, static_cast<size_t>(N) * sizeof(T),
                                                          cudaMemcpyDefault, *stream);
    if (res != cudaSuccess) {
      std::string msg = std::string("convertTypes: same-type device copy failed: ") + cudaGetErrorString(res);
      THROW_EXCEPTION(msg.c_str());
    }
  } else {
    dim3 dims = convertTypesDims("convert_types", N);
    sd::convertKernel<S, T><<<dims.x, dims.y, dims.z, *stream>>>(dx, N, dz);
    // Launch-error check only (capture-aware): the conversion stays asynchronous on the stream.
    DebugHelper::checkGlobalErrorCode("convertTypes: convertKernel launch failed ");
  }
}

template <typename S, typename T>
SD_DEVICE void convertKernelGeneric(S *x, LongType N, T *z) {
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
  // The host conversion's element rule (TypeCast::convertElement): built-in types convert directly,
  // so doubles and 32/64-bit integers stay exact; only the framework's float classes go through float.
  for (LongType i = tid; i < N; i += step) {
    z[i] = TypeCast::convertElement<S, T>(x[i]);
  }
}

  // Define this to more rigorously avoid bank conflicts, even at the lower (root) levels of the tree
  //#define ZERO_BANK_CONFLICTS

#ifdef ZERO_BANK_CONFLICTS
#define CONFLICT_FREE_OFFSET(index) ((index) >> LOG_NUM_BANKS + (index) >> (2 * LOG_NUM_BANKS))
#else
#define CONFLICT_FREE_OFFSET(index) ((index) >> LOG_NUM_BANKS)
#endif

#ifdef CHECK_BANK_CONFLICTS
#define TEMP(index) CUT_BANK_CHECKER(temp, index)
#else
#define TEMP(index) temp[index]
#endif

template <bool isNP2>
SD_DEVICE void loadSharedChunkFromMem(int *s_data, const int *g_idata, int n, int baseIndex, int &ai, int &bi,
                                      int &mem_ai, int &mem_bi, int &bankOffsetA, int &bankOffsetB) {
  int thid = threadIdx.x;
  mem_ai = baseIndex + threadIdx.x;
  mem_bi = mem_ai + blockDim.x;

  ai = thid;
  bi = thid + blockDim.x;

  // compute spacing to avoid bank conflicts
  bankOffsetA = CONFLICT_FREE_OFFSET(ai);
  bankOffsetB = CONFLICT_FREE_OFFSET(bi);

  // Cache the computational window in shared memory
  // pad values beyond n with zeros
  s_data[ai + bankOffsetA] = g_idata[mem_ai];

  if (isNP2) {  // compile-time decision
    s_data[bi + bankOffsetB] = (bi < n) ? g_idata[mem_bi]  : static_cast<LongType>(0) ;
  } else {
    s_data[bi + bankOffsetB] = g_idata[mem_bi];
  }
}

template <bool isNP2>
SD_DEVICE void storeSharedChunkToMem(int *g_odata, int *s_data, int n, int ai, int bi, int mem_ai, int mem_bi,
                                     int bankOffsetA, int bankOffsetB) {
  __syncthreads();

  // write results to global memory
  g_odata[mem_ai] = s_data[ai + bankOffsetA];
  if (isNP2) {  // compile-time decision
    if (bi < n) g_odata[mem_bi] = s_data[bi + bankOffsetB];
  } else {
    g_odata[mem_bi] = s_data[bi + bankOffsetB];
  }
}

template <bool storeSum>
SD_DEVICE void clearLastElement(int *s_data, int *g_blockSums, int blockIndex) {
  if (threadIdx.x == 0) {
    int index = (blockDim.x << 1) - 1;
    index += CONFLICT_FREE_OFFSET(index);

    if (storeSum) {  // compile-time decision
      // write this block's total sum to the corresponding index in the blockSums array
      g_blockSums[blockIndex] = s_data[index];
    }

    // zero the last element in the scan so it will propagate back to the front
    s_data[index] = 0;
  }
}

SD_DEVICE unsigned int buildSum(int *s_data) {
  unsigned int thid = threadIdx.x;
  unsigned int stride = 1;

  // build the sum in place up the tree
  for (int d = blockDim.x; d > 0; d >>= 1) {
    __syncthreads();

    if (thid < d) {
      int i = __mul24(__mul24(2, stride), thid);
      int ai = i + stride - 1;
      int bi = ai + stride;

      ai += CONFLICT_FREE_OFFSET(ai);
      bi += CONFLICT_FREE_OFFSET(bi);

      s_data[bi] += s_data[ai];
    }

    stride *= 2;
  }

  return stride;
}

SD_DEVICE void scanRootToLeaves(int *s_data, unsigned int stride) {
  unsigned int thid = threadIdx.x;

  // traverse down the tree building the scan in place
  for (int d = 1; d <= blockDim.x; d *= 2) {
    stride >>= 1;

    __syncthreads();

    if (thid < d) {
      int i = __mul24(__mul24(2, stride), thid);
      int ai = i + stride - 1;
      int bi = ai + stride;

      ai += CONFLICT_FREE_OFFSET(ai);
      bi += CONFLICT_FREE_OFFSET(bi);

      float t = s_data[ai];
      s_data[ai] = s_data[bi];
      s_data[bi] += t;
    }
  }
}

template <bool storeSum>
SD_DEVICE void prescanBlock(int *data, int blockIndex, int *blockSums) {
  int stride = buildSum(data);  // build the sum in place up the tree
  clearLastElement<storeSum>(data, blockSums, (blockIndex == 0) ? blockIdx.x : blockIndex);
  scanRootToLeaves(data, stride);  // traverse down tree to build the scan
}

template <bool storeSum, bool isNP2>
SD_KERNEL SD_INLINE void prescan(int *g_odata, const int *g_idata, int *g_blockSums, int n, int blockIndex, int baseIndex) {
  int ai, bi, mem_ai, mem_bi, bankOffsetA, bankOffsetB;
  extern __shared__ int s_data[];

  // load data into shared memory
  loadSharedChunkFromMem<isNP2>(reinterpret_cast<int *>(s_data), g_idata, n,
                                (baseIndex == 0) ? __mul24(blockIdx.x, (blockDim.x << 1)) : baseIndex, ai, bi, mem_ai,
                                mem_bi, bankOffsetA, bankOffsetB);

  // scan the data in each block
  prescanBlock<storeSum>(s_data, blockIndex, g_blockSums);

  // write results to device memory
  storeSharedChunkToMem<isNP2>(g_odata, s_data, n, ai, bi, mem_ai, mem_bi, bankOffsetA, bankOffsetB);
}

SD_KERNEL void uniformAdd(int *g_data, int *uniforms, int n, int blockOffset, int baseIndex) {
  __shared__ float uni;
  if (threadIdx.x == 0) uni = uniforms[blockIdx.x + blockOffset];

  unsigned int address = __mul24(blockIdx.x, (blockDim.x << 1)) + baseIndex + threadIdx.x;

  __syncthreads();

  // note two adds per thread
  g_data[address] += uni;
  g_data[address + blockDim.x] += (threadIdx.x + blockDim.x < n) * uni;
}

//////////////////////////////////////////////////////////////////////////
/*
 * PLEASE NOTE: This kernel doesn't allow loop for data. Basically: grid will be huge.
 */
template <typename T>
SD_KERNEL void execEncoderKernelP1(const void *dx, LongType N, void *dz, float threshold) {
  auto x = reinterpret_cast<const T *>(dx);
  auto z = reinterpret_cast<int *>(dz);

  // basically, for phase One we want do calculation: how many eligible values we have, and which blocks will be holding
  // data
  LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  int pass = tid < N && math::sd_abs<T,T>(x[tid]) >= static_cast<T>(threshold) ? static_cast<LongType>(1)   : static_cast<LongType>(0) ;
  int bp = __syncthreads_count(pass);

  if (threadIdx.x == 0) {
    // saving out per-block passes
    z[blockIdx.x + 1] = bp;

    // saving out sum
    atomicAdd(&z[0], bp);
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST void encoderKernelP1Generic(dim3 &launchDims, cudaStream_t *stream, const void *dx, LongType N, void *dz,
                                    float threshold) {
  execEncoderKernelP1<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(dx, N, dz, threshold);
  DebugHelper::checkErrorCode(stream, "encoderP1(...) failed");
}
BUILD_SINGLE_TEMPLATE( void encoderKernelP1Generic,
                      (dim3 & launchDims, cudaStream_t *stream, const void *dx, sd::LongType N, void *dz,
                       float threshold),
                      SD_FLOAT_TYPES);

//////////////////////////////////////////////////////////////////////////
/*
 * PLEASE NOTE: This kernel doesn't allow loop for data. Basically: grid will be huge.
 *
 * Based on: https://github.com/knotman90/cuStreamComp <-- efficient CUDA stream compaction algorithm
 */
template <typename T>
SD_KERNEL void execEncoderKernelP3(void *dx, int *offsets, LongType N, void *dz) {
  auto x = reinterpret_cast<T *>(dx);
  auto z = reinterpret_cast<int *>(dz);

  LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  extern __shared__ int warpTotals[];

  // fetch block offset only once
  __shared__ float threshold;
  __shared__ FloatBits fb;
  __shared__ int bo;
  __shared__ int limit;
  if (threadIdx.x == 0) {
    limit = z[0];
    fb.i_ = z[2];
    threshold = fb.f_;
    bo = offsets[blockIdx.x];
  }
  __syncthreads();

  // out-of-limit threads do not play here
  auto value = tid < N ? x[tid] : (T)0.f;

  // out-of-limit threads just declare they have no changes
  auto pred = tid >= N ? static_cast<LongType>(0)  : math::sd_abs<T,T>(value) >= static_cast<T>(threshold) ? static_cast<LongType>(1)   : static_cast<LongType>(0) ;
  auto w_i = threadIdx.x / warpSize;  // warp index (or, warp number) - index of the Warp within TOTAL_WARPS
  auto t_i = threadIdx.x % warpSize;  // thread index within a warp
  unsigned int t_m = INT_MAX >> (warpSize - t_i - 1);  // thread mask (ERROR IN THE PAPER minus one is required)

  int b = __ballot_sync(t_m, pred);  // balres = number whose ith bit isone if the ith's thread pred is true masked up
                                     // to the current index in warp
  auto t_u = __popc(b);  // popc count the number of bit one. simply count the number predicated true BEFORE MY INDEX

  if (t_i == warpSize - 1) warpTotals[w_i] = t_u + pred;

  __syncthreads();

  int w_i_u = 0;
  for (int j = 0; j <= 5; j++) {
    unsigned int b_j =
        __ballot_sync(t_m, warpTotals[t_i] & pow2i(j));  //# of the ones in the j'th digit of the warp offsets
    w_i_u += (__popc(b_j) << j);
  }

  // we just ignore all results coming from non-0 threads
  if (w_i == 0 && t_i < blockDim.x / warpSize) warpTotals[t_i] = w_i_u;

  __syncthreads();

  // pred is always false if we're out-of-limits
  if (pred) {
    int idx = t_u + warpTotals[w_i] + bo + 4;
    if (idx < limit + 4) {
      z[idx] = value > static_cast<T>(0.0f) ? tid + 1 : -(tid + 1);
      x[tid] = value > static_cast<T>(0.0f) ? x[tid] - threshold : x[tid] + threshold;
    }
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST void encoderKernelP3Generic(dim3 &launchDims, cudaStream_t *stream, void *dx, int *offsets, LongType N,
                                    void *dz) {
  execEncoderKernelP3<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(dx, offsets, N, dz);
  DebugHelper::checkErrorCode(stream, "encoderP3(...) failed");
}
BUILD_SINGLE_TEMPLATE( void encoderKernelP3Generic,
                      (dim3 & launchDims, cudaStream_t *stream, void *dx, int *offsets, sd::LongType N, void *dz),
                      SD_FLOAT_TYPES);

//////////////////////////////////////////////////////////////////////////
/*
 *   This kernel handles decode from sparse threshold array, to dense array
 *
 *   PLEASE NOTE: Z is expected to be memset to 0
 */
template <typename T>
SD_KERNEL void execDecoderKernel(const void *dx, LongType N, void *dz) {
  auto x = reinterpret_cast<const int *>(dx);
  auto z = reinterpret_cast<T *>(dz);

  LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  __shared__ float threshold;
  __shared__ int limit;

  __shared__ FloatBits fb;
  if (threadIdx.x == 0) {
    limit = x[0];
    fb.i_ = x[2];
    threshold = fb.f_;
  }
  __syncthreads();

  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
  for (LongType e = tid; e < limit; e += step) {
    int el = x[e + 4];
    int ael = sd::math::sd_abs<int,int>(el) - 1;
    // Entries are 1-based signed indices; never let a corrupt message write out of bounds.
    if (ael < 0 || static_cast<LongType>(ael) >= N) continue;

    z[ael] += el > 0 ? threshold : -threshold;
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST void decoderKernelGeneric(dim3 &launchDims, cudaStream_t *stream, const void *dx, LongType N, void *dz) {
  execDecoderKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(dx, N, dz);
  DebugHelper::checkErrorCode(stream, "execDecoder(...) failed");
}
BUILD_SINGLE_TEMPLATE( void decoderKernelGeneric,
                      (dim3 & launchDims, cudaStream_t *stream, const void *dx, sd::LongType N, void *dz),
                      SD_FLOAT_TYPES);

//////////////////////////////////////////////////////////////////////////
// convertTypes THRESHOLD decode on the device: stream-ordered accumulation into dz, no sync.
template <typename T>
void TypeCast::convertFromThresholdCuda(Pointer *extras, const void *dx, LongType N, void *dz) {
  if (N <= 0) return;
  auto stream = convertTypesStream(extras);
  // The entry count lives on the device (dx[0]); a valid message never carries more than N
  // entries, so N bounds the useful grid.
  dim3 dims = convertTypesDims("threshold_decode", N);
  execDecoderKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(dx, N, dz);
  DebugHelper::checkGlobalErrorCode("convertTypes: threshold decode launch failed ");
}
BUILD_SINGLE_TEMPLATE( void TypeCast::convertFromThresholdCuda,
                      (sd::Pointer * extras, const void *dx, sd::LongType N, void *dz), SD_FLOAT_TYPES);

//////////////////////////////////////////////////////////////////////////
// convertTypes THRESHOLD / FTHRESHOLD encode on the device. Same int32 wire format and residual
// semantics as the host TypeCast::convertToThreshold:
//   z[0] = capacity on entry, entries written on exit; z[1] = N; z[2] = float threshold bits;
//   z[3] = scratch (0 on exit); z[4..] = +-(index + 1). Encoded elements get the threshold
//   subtracted from x (residual). z[3] is the atomic slot counter, zeroed on the stream first.

// FTHRESHOLD pass 1: max |x| into z[3] as float bits. Non-negative IEEE floats order like their
// int bit patterns, so integer atomicMax is an exact float max here.
template <typename T>
SD_KERNEL void execThresholdAbsMaxKernel(const void *dx, LongType N, void *dz) {
  auto x = reinterpret_cast<const T *>(dx);
  auto z = reinterpret_cast<int *>(dz);
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
  float localMax = 0.f;
  for (LongType e = tid; e < N; e += step) {
    const float v = fabsf(static_cast<float>(x[e]));
    if (v > localMax) localMax = v;
  }
  FloatBits fb;
  fb.f_ = localMax;
  atomicMax(&z[3], fb.i_);
}

// FTHRESHOLD pass 2: z[2] carries the ratio on entry; replace it with max - max * ratio
// (the CpuFlexibleThreshold boundary) and reset the scratch counter.
SD_KERNEL void execThresholdFlexibleResolveKernel(void *dz) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  auto z = reinterpret_cast<int *>(dz);
  FloatBits ratio, amax, eff;
  ratio.i_ = z[2];
  amax.i_ = z[3];
  eff.f_ = amax.f_ - amax.f_ * ratio.f_;
  z[2] = eff.i_;
  z[3] = 0;
}

template <typename T>
SD_KERNEL void execThresholdEncodeKernel(void *dx, LongType N, void *dz) {
  auto x = reinterpret_cast<T *>(dx);
  auto z = reinterpret_cast<int *>(dz);

  __shared__ int limit;
  __shared__ float threshold;
  if (threadIdx.x == 0) {
    FloatBits fb;
    limit = z[0];
    fb.i_ = z[2];
    threshold = fb.f_;
  }
  __syncthreads();

  const T tt = static_cast<T>(threshold);
  const T mtt = static_cast<T>(-threshold);
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
  for (LongType e = tid; e < N; e += step) {
    const T cUpd = x[e];
    int sign = 0;
    if (cUpd >= tt)
      sign = 1;
    else if (cUpd <= mtt)
      sign = -1;
    if (sign == 0) continue;

    const int idx = atomicAdd(&z[3], 1);
    // Capacity exhausted: leave the residual untouched, exactly like the host encoder.
    if (idx >= limit) continue;

    z[4 + idx] = sign * static_cast<int>(e + 1);
    x[e] = sign > 0 ? static_cast<T>(cUpd - tt) : static_cast<T>(cUpd + tt);
  }
}

// Publish the entry count (min(slots claimed, capacity)), N, and clear the scratch counter.
SD_KERNEL void execThresholdEncodeFinalizeKernel(void *dz, LongType N) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  auto z = reinterpret_cast<int *>(dz);
  const int limit = z[0];
  const int written = z[3];
  z[0] = written < limit ? written : limit;
  z[1] = static_cast<int>(N);
  z[3] = 0;
}

template <typename T>
void TypeCast::convertToThresholdCuda(Pointer *extras, void *dx, LongType N, void *dz, bool flexible) {
  auto stream = convertTypesStream(extras);
  auto z = reinterpret_cast<int *>(dz);

  cudaError_t res = memory::CudaMemoryPool::memsetAsync(z + 3, 0, sizeof(int), *stream);
  if (res != cudaSuccess) {
    std::string msg = std::string("convertTypes: threshold encode scratch reset failed: ") + cudaGetErrorString(res);
    THROW_EXCEPTION(msg.c_str());
  }

  if (N > 0) {
    dim3 dims = convertTypesDims("threshold_encode", N);
    if (flexible) {
      execThresholdAbsMaxKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(dx, N, dz);
      execThresholdFlexibleResolveKernel<<<1, 1, 0, *stream>>>(dz);
    }
    execThresholdEncodeKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(dx, N, dz);
  }
  execThresholdEncodeFinalizeKernel<<<1, 1, 0, *stream>>>(dz, N);
  DebugHelper::checkGlobalErrorCode("convertTypes: threshold encode launch failed ");
}
BUILD_SINGLE_TEMPLATE( void TypeCast::convertToThresholdCuda,
                      (sd::Pointer * extras, void *dx, sd::LongType N, void *dz, bool flexible), SD_FLOAT_TYPES);

//////////////////////////////////////////////////////////////////////////
bool TypeCast::isDeviceResident(const void *ptr, const char *operandName) {
  cudaPointerAttributes attr;
  cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
  if (err != cudaSuccess) {
    // err is the value cudaPointerGetAttributes just left pending; passing it as the
    // expected value always matches here (nothing else has run in between), so this
    // never throws regardless of which branch below runs next.
    DebugHelper::clearExpectedCudaError(err, "type_conversions.cu: isDeviceResident cudaPointerGetAttributes failed");
    // Pre-CUDA-11 drivers report plain pageable host memory as cudaErrorInvalidValue.
    if (err == cudaErrorInvalidValue) return false;
    std::string msg = std::string("convertTypes: cannot classify ") + operandName +
                      " pointer residency: " + cudaGetErrorString(err);
    THROW_EXCEPTION(msg.c_str());
  }

  switch (attr.type) {
    case cudaMemoryTypeManaged:
      return true;
    case cudaMemoryTypeDevice: {
      int current = -1;
      cudaGetDevice(&current);
      if (attr.device != current) {
        std::string msg = std::string("convertTypes: ") + operandName + " is device memory on device " +
                          std::to_string(attr.device) + " but the calling thread is bound to device " +
                          std::to_string(current) +
                          "; bind the thread to the buffer's device (AffinityManager) before converting";
        THROW_EXCEPTION(msg.c_str());
      }
      return true;
    }
    default:
      // cudaMemoryTypeHost (pinned) and cudaMemoryTypeUnregistered (pageable) are host memory.
      return false;
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void execCudaEncodeBitmapKernel(void *vdx, LongType N, int *dz, int *scalar, int *reductionBuffer,
                                                 float threshold) {
  auto dx = reinterpret_cast<T *>(vdx);
  LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  T off(0.0f);
  __shared__ int counter;
  __shared__ int *shmem;
  __shared__ T *vals;
  if (threadIdx.x == 0) {
    extern __shared__ char mem[];
    shmem = reinterpret_cast<int *>(mem);
    vals = reinterpret_cast<T *>(shmem + blockDim.x);
    counter = 0;
  }
  __syncthreads();

  LongType loopRemainder = N % (static_cast<LongType>(blockDim.x) * gridDim.x);
  LongType loopLimit = N + (static_cast<LongType>(blockDim.x) * gridDim.x - loopRemainder);

  for (LongType i = tid; i < loopLimit; i += static_cast<LongType>(blockDim.x) * gridDim.x) {
    // all threads in block reading stuff
    T val = i < N ? dx[i] : off;
    T abs = math::sd_abs<T,T>(val);

    int byteId = i / 16 + 4;
    int bitId = i % 16;

    shmem[threadIdx.x] = 0;
    vals[threadIdx.x] = val;

    if (abs >= static_cast<T>(threshold) && i < N) {
      shmem[threadIdx.x] = 1 << (bitId);
      atomicAdd(&counter, 1);
      if (val < static_cast<T>(0.0f)) {
        shmem[threadIdx.x] |= 1 << (bitId + 16);
        vals[threadIdx.x] += static_cast<T>(threshold);
      } else {
        vals[threadIdx.x] -= static_cast<T>(threshold);
      }
    } else if (abs >= static_cast<T>(threshold) / static_cast<T>(2.0f) && val < static_cast<T>(0.0f) && i < N) {
      atomicAdd(&counter, 1);
      shmem[threadIdx.x] = 1 << (bitId + 16);

      vals[threadIdx.x] += static_cast<T>(threshold) / static_cast<T>(2.0f);
    }
    __syncthreads();

    if (threadIdx.x % 16 == 0 && i < N) {
      int byte = 0;
      for (int e = 0; e < 16; e++) {
        if (i + e >= N) continue;

        byte |= shmem[threadIdx.x + e];
      }
      dz[byteId] = byte;
    }
    __syncthreads();

    if (i < N) dx[i] = vals[threadIdx.x];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    atomicAdd(scalar, counter);
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST void cudaEncodeBitmapGeneric(dim3 &launchDims, cudaStream_t *stream, void *vdx, LongType N, int *dz,
                                     int *scalar, int *reductionBuffer, float threshold) {
  execCudaEncodeBitmapKernel<T>
      <<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(vdx, N, dz, scalar, reductionBuffer, threshold);
  DebugHelper::checkErrorCode(stream, "encodeBitmap(...) failed");
}
BUILD_SINGLE_TEMPLATE( void cudaEncodeBitmapGeneric,
                      (dim3 & launchDims, cudaStream_t *stream, void *vdx, sd::LongType N, int *dz, int *scalar,
                       int *reductionBuffer, float threshold),
                      SD_FLOAT_TYPES);

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void execCudaDecodeBitmapKernel(const void *dx, LongType N, void *vdz) {
  auto dz = static_cast<T *>(vdz);

  __shared__ T *shmem;
  __shared__ FloatBits fb;
  __shared__ float threshold;
  __shared__ const int *x;
  if (threadIdx.x == 0) {
    extern __shared__ char mem[];
    shmem = reinterpret_cast<T *>(mem);
    x = reinterpret_cast<const int *>(dx);
    fb.i_ = x[2];
    threshold = fb.f_;
  }
  __syncthreads();

  // The loop bound is the block's chunk base, uniform across the block, so every thread reaches
  // both barriers on every pass; a per-thread i < N bound would leave the tail chunk's barriers
  // divergent. 64-bit, as N is.
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType base = static_cast<LongType>(blockIdx.x) * blockDim.x; base < N; base += step) {
    const LongType i = base + threadIdx.x;
    const bool inRange = i < N;
    const LongType byteId = i / 16 + 4;
    if (inRange) shmem[threadIdx.x] = dz[i];
    __syncthreads();

    if (inRange && threadIdx.x % 16 == 0) {
      int byte = x[byteId];

      for (int e = 0; e < 16; e++) {
        if (i + e >= N) continue;

        const int bitId = static_cast<int>((i + e) % 16);

        bool hasBit = (byte & 1 << (bitId)) != 0;
        bool hasSign = (byte & 1 << (bitId + 16)) != 0;

        if (hasBit) {
          if (hasSign)
            shmem[threadIdx.x + bitId] -= threshold;
          else
            shmem[threadIdx.x + bitId] += threshold;
        } else if (hasSign) {
          shmem[threadIdx.x + bitId] -= threshold / 2;
        }
      }
    }
    __syncthreads();

    if (inRange) dz[i] = shmem[threadIdx.x];
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST void cudaDecodeBitmapGeneric(dim3 &launchDims, cudaStream_t *stream, const void *dx, LongType N,
                                     void *vdz) {
  execCudaDecodeBitmapKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(dx, N, vdz);
  DebugHelper::checkErrorCode(stream, "cudeDecodeBitmap(...) failed");
}
BUILD_SINGLE_TEMPLATE( void cudaDecodeBitmapGeneric,
                      (dim3 & launchDims, cudaStream_t *stream, const void *dx, sd::LongType N, void *vdz),
                      SD_FLOAT_TYPES);

template <bool storeSum, bool isNP2>
SD_HOST void prescanLauncher(dim3 &blocks, dim3 &threads, int shmem, cudaStream_t *stream, int *g_odata,
                             const int *g_idata, int *g_blockSums, int n, int blockIndex, int baseIndex) {
  shmem = sd::math::sd_max<int>(shmem, 16384);
  prescan<storeSum, isNP2>
      <<<blocks, threads, shmem, *stream>>>(g_odata, g_idata, g_blockSums, n, blockIndex, baseIndex);
  sd::DebugHelper::checkErrorCode(stream, "prescanLauncher  failed");

};

template <typename S, typename T>
SD_KERNEL SD_INLINE void convertKernel(void *dx, LongType N, void *dz) {
  auto x = reinterpret_cast<S *>(dx);
  auto z = reinterpret_cast<T *>(dz);

  sd::convertKernelGeneric(x, N, z);
}

BUILD_DOUBLE_TEMPLATE( void TypeCast::convertGenericCuda,
                      (sd::Pointer * extras, void *dx, sd::LongType N, void *dz), SD_COMMON_TYPES,
                      SD_COMMON_TYPES);

#ifdef HAS_FLOAT8
// FLOAT8 (E4M3, sd::float8 -- see types/float8.h) support for convertTypes/DataTypeEx (ordinal
// FLOAT8=0, see legacy/impl/NativeOpsHelpers_TypeConversions.cpp). FLOAT8 is deliberately excluded
// from SD_COMMON_TYPES/SD_NUMERIC_TYPES ("NOT added to SD_COMMON_TYPES_ALL_L to avoid template
// explosion across all ops", types.h) so it is not covered by the BUILD_DOUBLE_TEMPLATE call above.
// Explicit (non-macro) instantiation for exactly the DataTypeEx plain numeric element types
// (INT8/UINT8/FLOAT16/INT16/UINT16/FLOAT/DOUBLE -- SignedChar/UnsignedChar/float16/Int16Type/
// UInt16Type/float/double are always-defined C++ aliases regardless of selective rendering, see
// types/types.h), matching the FLOAT8 scoping convention already used in
// ops/declarable/helpers/cuda/assign.cu for the cast op.
template void TypeCast::convertGenericCuda<SignedChar, sd::float8>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<UnsignedChar, sd::float8>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<float16, sd::float8>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<Int16Type, sd::float8>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<UInt16Type, sd::float8>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<float, sd::float8>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<double, sd::float8>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);

template void TypeCast::convertGenericCuda<sd::float8, SignedChar>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<sd::float8, UnsignedChar>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<sd::float8, float16>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<sd::float8, Int16Type>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<sd::float8, UInt16Type>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<sd::float8, float>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
template void TypeCast::convertGenericCuda<sd::float8, double>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);

template void TypeCast::convertGenericCuda<sd::float8, sd::float8>(sd::Pointer *extras, void *dx, sd::LongType N, void *dz);
#endif  // HAS_FLOAT8

// Explicit template instantiations for prescanLauncher with boolean non-type template parameters
template SD_HOST void prescanLauncher<false, false>(dim3 &blocks, dim3 &threads, int shmem, cudaStream_t *stream,
                                                     int *g_odata, const int *g_idata, int *g_blockSums, int n,
                                                     int blockIndex, int baseIndex);
template SD_HOST void prescanLauncher<false, true>(dim3 &blocks, dim3 &threads, int shmem, cudaStream_t *stream,
                                                    int *g_odata, const int *g_idata, int *g_blockSums, int n,
                                                    int blockIndex, int baseIndex);
template SD_HOST void prescanLauncher<true, false>(dim3 &blocks, dim3 &threads, int shmem, cudaStream_t *stream,
                                                    int *g_odata, const int *g_idata, int *g_blockSums, int n,
                                                    int blockIndex, int baseIndex);
template SD_HOST void prescanLauncher<true, true>(dim3 &blocks, dim3 &threads, int shmem, cudaStream_t *stream,
                                                   int *g_odata, const int *g_idata, int *g_blockSums, int n,
                                                   int blockIndex, int baseIndex);
}  // namespace sd
