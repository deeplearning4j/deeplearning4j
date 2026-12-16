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
// Mamba-2 SSD recurrence — CUDA implementation
//

#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <array/NDArray.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <system/type_boilerplate.h>
#include <types/float16.h>
#include <types/bfloat16.h>
#include <execution/cuda/LaunchDims.h>
#include <ops/declarable/helpers/mamba2_ssm.h>

#include <vector>

namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////////////////
// The recurrence runs in the DOUBLE_OR_FLOAT32 accumulator over the storage T
// (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cpu/mamba2_ssm.cpp takes: the working state is
// carried across the timesteps in the accumulator (float for HALF and BFLOAT16) and every output element is
// rounded to T once, the state when it is written to stateOut.
///////////////////////////////////////////////////////////////////////////////

///////////////////////////////////////////////////////////////////////////////
// CUDA kernel: one block per (batch, head).
// Threads parallelize over (n, p) state dimensions.
// Time steps are sequential (launched per-timestep from host).
///////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void mamba2SsmKernel(
    const T* __restrict__ x,
    const T* __restrict__ A,
    const T* __restrict__ B,
    const T* __restrict__ C,
    const T* __restrict__ dt,
    const T* __restrict__ D,     // may be nullptr
    kernelspec::DoubleOrFloat32AccT<T>* __restrict__ state,  // [B, H, N, P] contiguous working state
    T* __restrict__ y,
    const LongType Batch, const LongType H, const LongType N, const LongType P,
    const LongType t,            // current timestep
    const int hasD,              // 1 if D is non-null
    // x strides [B, L, D]
    const LongType xS0, const LongType xS1, const LongType xS2,
    // A strides [H]
    const LongType aS0,
    // B strides [B, L, N]
    const LongType bS0, const LongType bS1, const LongType bS2,
    // C strides [B, L, N]
    const LongType cS0, const LongType cS1, const LongType cS2,
    // dt strides [B, L, H]
    const LongType dtS0, const LongType dtS1, const LongType dtS2,
    // D strides [H]
    const LongType dS0,
    // y strides [B, L, D]
    const LongType yS0, const LongType yS1, const LongType yS2) {

  const LongType bh = blockIdx.x;
  if (bh >= Batch * H) return;

  const LongType b = bh / H;
  const LongType h = bh % H;

  using AccT = kernelspec::DoubleOrFloat32AccT<T>;

  // A_bar = exp(A[h] * dt[b,t,h])
  const AccT logA = static_cast<AccT>(A[h * aS0]);
  const AccT dtVal = static_cast<AccT>(dt[b * dtS0 + t * dtS1 + h * dtS2]);
  const AccT aBar = sd::math::sd_exp<AccT, AccT>(logA * dtVal);

  AccT* sPtr = state + ((b * H + h) * N) * P;
  const LongType NP = N * P;

  // Each thread handles a subset of (n, p) pairs via grid-stride within block
  for (LongType np = threadIdx.x; np < NP; np += blockDim.x) {
    const LongType n = np / P;
    const LongType p = np % P;

    const AccT bVal = static_cast<AccT>(B[b * bS0 + t * bS1 + n * bS2]);
    const AccT xVal = static_cast<AccT>(x[b * xS0 + t * xS1 + (h * P + p) * xS2]);

    // State update: state[n,p] = aBar * state[n,p] + B[b,t,n] * dt * x[b,t,h*P+p]
    sPtr[np] = aBar * sPtr[np] + bVal * dtVal * xVal;
  }

  __syncthreads();

  // Output computation: y[b,t,h*P+p] = sum_n(C[b,t,n] * state[n,p]) + D[h] * x[b,t,h*P+p]
  // Each thread handles a subset of p values
  for (LongType p = threadIdx.x; p < P; p += blockDim.x) {
    AccT yVal = static_cast<AccT>(0);
    for (LongType n = 0; n < N; ++n) {
      const AccT cVal = static_cast<AccT>(C[b * cS0 + t * cS1 + n * cS2]);
      yVal += cVal * sPtr[n * P + p];
    }

    // Skip connection
    if (hasD) {
      const AccT xVal = static_cast<AccT>(x[b * xS0 + t * xS1 + (h * P + p) * xS2]);
      yVal += static_cast<AccT>(D[h * dS0]) * xVal;
    }

    y[b * yS0 + t * yS1 + (h * P + p) * yS2] = static_cast<T>(yVal);
  }
}

///////////////////////////////////////////////////////////////////////////////
// Launcher — sequential over timesteps, parallel within each step
///////////////////////////////////////////////////////////////////////////////
template <typename T>
static void launchMamba2Ssm(
    const T* x, const T* A, const T* B, const T* C, const T* dt, const T* D,
    kernelspec::DoubleOrFloat32AccT<T>* state, T* y,
    LongType Batch, LongType L, LongType H, LongType N, LongType P,
    int hasD,
    LongType xS0, LongType xS1, LongType xS2,
    LongType aS0,
    LongType bS0, LongType bS1, LongType bS2,
    LongType cS0, LongType cS1, LongType cS2,
    LongType dtS0, LongType dtS1, LongType dtS2,
    LongType dS0,
    LongType yS0, LongType yS1, LongType yS2,
    cudaStream_t stream, unsigned int maxBlockThreads, unsigned int sharedBytes) {

  const int numBlocks = static_cast<int>(Batch * H);
  const LongType NP = N * P;

  // Size threads to cover (N * P) elements, rounded to warp size, capped by the registry key "mamba2_ssm" BLOCK_SIZE (a warp
  // multiple, validated before the caller's bracket opens).
  int threadsPerBlock = static_cast<int>(maxBlockThreads);
  if (NP < threadsPerBlock) {
    threadsPerBlock = static_cast<int>(((NP + 31) / 32) * 32);
    if (threadsPerBlock < 32) threadsPerBlock = 32;
  }

  for (LongType t = 0; t < L; ++t) {
    mamba2SsmKernel<T><<<numBlocks, threadsPerBlock, sharedBytes, stream>>>(
        x, A, B, C, dt, D, state, y,
        Batch, H, N, P, t, hasD,
        xS0, xS1, xS2, aS0,
        bS0, bS1, bS2, cS0, cS1, cS2,
        dtS0, dtS1, dtS2, dS0,
        yS0, yS1, yS2);
  }
  DebugHelper::checkGlobalErrorCode("mamba2SsmKernel failed");
}

///////////////////////////////////////////////////////////////////////////////
// Typed entry (the BUILD_SINGLE_SELECTOR target): stateAcc holds the working state in the accumulator of T.
///////////////////////////////////////////////////////////////////////////////
template <typename T>
static void mamba2SsmTyped(NDArray* x, NDArray* A, NDArray* B, NDArray* C, NDArray* dt, NDArray* D,
                           NDArray* stateAcc, NDArray* y, LongType Batch, LongType L, LongType H, LongType N,
                           LongType P, cudaStream_t stream, unsigned int maxBlockThreads, unsigned int sharedBytes) {
  launchMamba2Ssm<T>(
      reinterpret_cast<const T*>(x->specialBuffer()),
      reinterpret_cast<const T*>(A->specialBuffer()),
      reinterpret_cast<const T*>(B->specialBuffer()),
      reinterpret_cast<const T*>(C->specialBuffer()),
      reinterpret_cast<const T*>(dt->specialBuffer()),
      D != nullptr ? reinterpret_cast<const T*>(D->specialBuffer()) : nullptr,
      reinterpret_cast<kernelspec::DoubleOrFloat32AccT<T>*>(stateAcc->specialBuffer()),
      reinterpret_cast<T*>(y->specialBuffer()),
      Batch, L, H, N, P, D != nullptr ? 1 : 0,
      x->strideAt(0), x->strideAt(1), x->strideAt(2),
      A->strideAt(0),
      B->strideAt(0), B->strideAt(1), B->strideAt(2),
      C->strideAt(0), C->strideAt(1), C->strideAt(2),
      dt->strideAt(0), dt->strideAt(1), dt->strideAt(2),
      D != nullptr ? D->strideAt(0) : 0,
      y->strideAt(0), y->strideAt(1), y->strideAt(2),
      stream, maxBlockThreads, sharedBytes);
}

///////////////////////////////////////////////////////////////////////////////
// Fused register-resident Mamba-2 SSD kernel for N <= 128 and P <= blockDim.x:
// Runs all L timesteps in a single launch with each thread holding one column
// sCol[0..N-1] of state[b, h, :, p] in registers and sharing B[b, t, :] and
// C[b, t, :] via static shared memory. Eliminates L-1 kernel launches, the
// temporary stateAcc allocation/nullify/assign round-trips, and 2*L global
// HBM passes over the [B, H, N, P] state matrix while remaining 0-ULP identical.
// stateIn and stateOut are not __restrict__ because in-place reuse is safe.
///////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void mamba2SsmFusedRegKernel(
    const T* __restrict__ x,
    const T* __restrict__ A,
    const T* __restrict__ B,
    const T* __restrict__ C,
    const T* __restrict__ dt,
    const T* __restrict__ D,
    const T* stateIn,
    T* stateOut,
    T* __restrict__ y,
    const LongType Batch, const LongType L, const LongType H, const LongType N, const LongType P,
    const int hasD,
    const LongType xS0, const LongType xS1, const LongType xS2,
    const LongType aS0,
    const LongType bS0, const LongType bS1, const LongType bS2,
    const LongType cS0, const LongType cS1, const LongType cS2,
    const LongType dtS0, const LongType dtS1, const LongType dtS2,
    const LongType dS0,
    const LongType yS0, const LongType yS1, const LongType yS2,
    const LongType siS0, const LongType siS1, const LongType siS2, const LongType siS3,
    const LongType soS0, const LongType soS1, const LongType soS2, const LongType soS3) {

  using AccT = kernelspec::DoubleOrFloat32AccT<T>;

  const LongType bh = static_cast<LongType>(blockIdx.x);
  if (bh >= Batch * H) return;

  const LongType b = bh / H;
  const LongType h = bh % H;
  const LongType p = static_cast<LongType>(threadIdx.x);
  const bool active = (p < P);

  __shared__ AccT sB[128];
  __shared__ AccT sC[128];

  const AccT logA = static_cast<AccT>(A[h * aS0]);
  const AccT dVal = hasD ? static_cast<AccT>(D[h * dS0]) : static_cast<AccT>(0);

  AccT sCol[128];
  if (active) {
    if (stateIn != nullptr) {
      const LongType siBase = b * siS0 + h * siS1 + p * siS3;
      for (LongType n = 0; n < N; ++n) {
        sCol[n] = static_cast<AccT>(stateIn[siBase + n * siS2]);
      }
    } else {
      for (LongType n = 0; n < N; ++n) {
        sCol[n] = static_cast<AccT>(0);
      }
    }
  }

  const LongType hp = h * P + p;
  const LongType xBaseBH = b * xS0 + hp * xS2;
  const LongType yBaseBH = b * yS0 + hp * yS2;
  const LongType dtBaseBH = b * dtS0 + h * dtS2;
  const LongType bBaseB = b * bS0;
  const LongType cBaseB = b * cS0;

  for (LongType t = 0; t < L; ++t) {
    for (LongType n = static_cast<LongType>(threadIdx.x); n < N; n += static_cast<LongType>(blockDim.x)) {
      sB[n] = static_cast<AccT>(B[bBaseB + t * bS1 + n * bS2]);
      sC[n] = static_cast<AccT>(C[cBaseB + t * cS1 + n * cS2]);
    }
    __syncthreads();

    if (active) {
      const AccT dtVal = static_cast<AccT>(dt[dtBaseBH + t * dtS1]);
      const AccT aBar = sd::math::sd_exp<AccT, AccT>(logA * dtVal);
      const AccT xVal = static_cast<AccT>(x[xBaseBH + t * xS1]);

      AccT yVal = static_cast<AccT>(0);
      for (LongType n = 0; n < N; ++n) {
        const AccT sNew = aBar * sCol[n] + sB[n] * dtVal * xVal;
        sCol[n] = sNew;
        yVal += sC[n] * sNew;
      }
      if (hasD) {
        yVal += dVal * xVal;
      }
      y[yBaseBH + t * yS1] = static_cast<T>(yVal);
    }

    if (t + 1 < L) __syncthreads();
  }

  if (active) {
    const LongType soBase = b * soS0 + h * soS1 + p * soS3;
    for (LongType n = 0; n < N; ++n) {
      stateOut[soBase + n * soS2] = static_cast<T>(sCol[n]);
    }
  }
}

template <typename T>
static void mamba2SsmFusedRegTyped(NDArray* x, NDArray* A, NDArray* B, NDArray* C, NDArray* dt, NDArray* D,
                                   NDArray* stateIn, NDArray* stateOut, NDArray* y,
                                   LongType Batch, LongType L, LongType H, LongType N, LongType P,
                                   cudaStream_t stream, unsigned int maxBlockThreads, unsigned int sharedBytes) {
  if (Batch * H == 0) return;
  const int numBlocks = static_cast<int>(Batch * H);
  int threadsPerBlock = static_cast<int>(((P + 31) / 32) * 32);
  if (threadsPerBlock < 32) threadsPerBlock = 32;
  if (threadsPerBlock > static_cast<int>(maxBlockThreads)) threadsPerBlock = static_cast<int>(maxBlockThreads);

  const LongType siS0 = stateIn != nullptr ? stateIn->strideAt(0) : 0;
  const LongType siS1 = stateIn != nullptr ? stateIn->strideAt(1) : 0;
  const LongType siS2 = stateIn != nullptr ? stateIn->strideAt(2) : 0;
  const LongType siS3 = stateIn != nullptr ? stateIn->strideAt(3) : 0;

  mamba2SsmFusedRegKernel<T><<<numBlocks, threadsPerBlock, sharedBytes, stream>>>(
      reinterpret_cast<const T*>(x->specialBuffer()),
      reinterpret_cast<const T*>(A->specialBuffer()),
      reinterpret_cast<const T*>(B->specialBuffer()),
      reinterpret_cast<const T*>(C->specialBuffer()),
      reinterpret_cast<const T*>(dt->specialBuffer()),
      D != nullptr ? reinterpret_cast<const T*>(D->specialBuffer()) : nullptr,
      stateIn != nullptr ? reinterpret_cast<const T*>(stateIn->specialBuffer()) : nullptr,
      reinterpret_cast<T*>(stateOut->specialBuffer()),
      reinterpret_cast<T*>(y->specialBuffer()),
      Batch, L, H, N, P, D != nullptr ? 1 : 0,
      x->strideAt(0), x->strideAt(1), x->strideAt(2),
      A->strideAt(0),
      B->strideAt(0), B->strideAt(1), B->strideAt(2),
      C->strideAt(0), C->strideAt(1), C->strideAt(2),
      dt->strideAt(0), dt->strideAt(1), dt->strideAt(2),
      D != nullptr ? D->strideAt(0) : 0,
      y->strideAt(0), y->strideAt(1), y->strideAt(2),
      siS0, siS1, siS2, siS3,
      stateOut->strideAt(0), stateOut->strideAt(1), stateOut->strideAt(2), stateOut->strideAt(3));
  DebugHelper::checkGlobalErrorCode("mamba2SsmFusedRegKernel failed");
}

///////////////////////////////////////////////////////////////////////////////
// Public interface
///////////////////////////////////////////////////////////////////////////////
void mamba2Ssm(LaunchContext* context,
               NDArray* x, NDArray* A, NDArray* B, NDArray* C,
               NDArray* dt, NDArray* D, NDArray* stateIn,
               NDArray* y, NDArray* stateOut,
               int numHeads, int headDim, int stateDim) {
  const LongType Batch = x->sizeAt(0);
  const LongType L     = x->sizeAt(1);
  const LongType H     = static_cast<LongType>(numHeads);
  const LongType P     = static_cast<LongType>(headDim);
  const LongType N     = static_cast<LongType>(stateDim);

  // Registry key "mamba2_ssm": GRID unused (the grid is Batch * H: one block per (batch, head)), BLOCK = cap on the threads per
  // block (must be a warp multiple: the launcher rounds N * P up to a warp), SHARED = dynamic shared bytes. Validated before
  // any bracket opens.
  const dim3 ssmDims = getGridStrideLaunchDims("mamba2_ssm", 1);
  if (ssmDims.y % 32 != 0) {
    THROW_EXCEPTION("mamba2_ssm: BLOCK_SIZE_MAMBA2_SSM must be a multiple of 32");
  }

  NDArray::prepareSpecialUse({y, stateOut}, {x, A, B, C, dt});
  if (D != nullptr) NDArray::prepareSpecialUse({}, {D});
  if (stateIn != nullptr) NDArray::prepareSpecialUse({}, {stateIn});

  auto stream = context->getCudaStream();

  // Fast path: register-resident fused recurrence for N <= 128 and P <= maxBlockThreads
  // (requires matching storage dtype on stateIn/stateOut/x).
  const bool typesMatch =
      (stateOut->dataType() == x->dataType()) && (stateIn == nullptr || stateIn->dataType() == x->dataType());
  if (typesMatch && N > 0 && N <= 128 && P > 0 && P <= static_cast<LongType>(ssmDims.y)) {
    BUILD_SINGLE_SELECTOR(x->dataType(), mamba2SsmFusedRegTyped,
                          (x, A, B, C, dt, D, stateIn, stateOut, y, Batch, L, H, N, P, *stream, ssmDims.y, ssmDims.z),
                          SD_FLOAT_TYPES);
  } else {
    // General fallback: working state [B, H, N, P] in the accumulator.
    std::vector<LongType> stateShape = {Batch, H, N, P};
    NDArray stateAcc('c', stateShape, kernelspec::doubleOrFloat32Accumulator(x->dataType()), context);
    stateAcc.nullify();
    if (stateIn != nullptr) stateAcc.assign(stateIn);
    // stateAcc is read-modify-write (every timestep reads and rewrites the working state): in both lists.
    NDArray::prepareSpecialUse({&stateAcc}, {&stateAcc});

    BUILD_SINGLE_SELECTOR(x->dataType(), mamba2SsmTyped,
                          (x, A, B, C, dt, D, &stateAcc, y, Batch, L, H, N, P, *stream, ssmDims.y, ssmDims.z),
                          SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({&stateAcc}, {&stateAcc});
    stateOut->assign(&stateAcc);
  }

  NDArray::registerSpecialUse({y, stateOut}, {x, A, B, C, dt});
  if (D != nullptr) NDArray::registerSpecialUse({}, {D});
  if (stateIn != nullptr) NDArray::registerSpecialUse({}, {stateIn});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
