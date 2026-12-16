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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_rms_norm) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu)
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <math/MaterializedArithmetic.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/rms_norm.h>
#include <ops/op_types.h>

// The native CUDA dedicated kernel for rms_norm_bp (ADR-0141's CUDA row-kernel
// migration, mirroring the CPU migration in
// helpers/cpu/rms_norm_backward.cpp). Previously this op's CUDA math was the
// composite relocated verbatim from the former helpers/impl/
// rms_norm_backward.cpp -- built from NDArray::reduceAlongDimension calls, the
// same generic per-TAD engine a plain REDUCE row uses -- which is why the
// KernelSpec row (KernelSpecOpTable.cpp's "rms_norm_bp") declares
// rmsNormRowBlock() (forward rms_norm's own row block) but native CUDA still
// ran reduceKernelBlock()'s association. This file replaces that composite
// with a dedicated per-row kernel that folds both of this op's row reductions
// (sumSq = sum(x^2), dot = sum(a*x), a = dy*gamma or dy) through
// kernelspec::resolveReduceBlock(rmsNormRowBlock(), rowLen), via the SAME
// device fold forward rms_norm's own fused kernel (helpers/cuda/rms_norm.cu's
// rmsNormKernel) and forward layer_norm already use:
// sd::device::blockAllReduceSum (device_primitives.cuh), launched with the
// SAME registered "rms_norm_linear" launch family (grid + block width) and
// the SAME full-warp / shared-memory validation rms_norm.cu's own
// (file-local) rmsLaunchDims performs -- duplicated here rather than shared,
// matching this file's own existing convention of duplicating small
// file-local helpers (e.g. the row-offset helper below) rather than hoisting
// them into a header.
//
// Formulas are unchanged from the composite: r = 1/sqrt(mean(x^2) + eps);
// with a = dy*gamma (or dy when gamma is absent), dx = a*r - x*r^3*dot/rowLen,
// where dot = sum(a*x). gradGamma = sum over rows of dy*x*r (a rank-1 input is
// a single row) -- the KernelSpec row declines this third operand (it covers
// only the 2-operand [input, gradOut] -> gradIn form), so its own cross-row
// column accumulation below stays a plain sequential fold per column, exactly
// as the CPU kernel's colFunc does: it is not the row-level reduction the
// declared block describes, and the row never claims it is.
//
// Contraction, site by site (graph/kernelspec/FmaSumContraction.h is the
// shared decision; rmsNormBpProgram, NormContract.cpp, is this row's
// declared program):
//   threadSumSq += xi*xi / threadDot += ai*xi: each is a SINGLE product
//     meeting a non-product add (the running sum). The program's two reduce
//     passes state no noContraction/materializedSum boundary at either map,
//     so native CUDA (nvcc --fmad=false) and every lane (all declare
//     NativeFmaPolicy::SEPARATE) round the product and the add separately,
//     matching forward rms_norm.cu's own unguarded `sumSq += v*v`. Written as
//     plain `+=`; nothing fuses it.
//   dx = ai*r - xi*coefficient: TWO independent products meeting a subtract
//     (FmaSumContraction.cpp's walkFmaSumProduct resolves both operands to a
//     raw MUL) -- admitFmaSum declines this shape without an explicit
//     boundary ("two-product sum lacks an explicit native arithmetic/
//     materialization boundary"), the same case the "cross" row
//     (KernelSpecOpTable.cpp) states. rmsNormBpProgram's epilogue now states
//     that boundary via materializedSum; native CUDA states the identical
//     boundary here via math::sd_add_materialized (math/MaterializedArithmetic.h),
//     the separately rounded order every artifact uses anyway.
//   gradGamma's column fold (sum += dy*x*rPerRow[row]): one product (the
//     dy*x*r chain collapses to one outer MUL node) meeting a non-product
//     add, same single-product case as sumSq/dot above -- plain `+=`. This
//     fold is not part of the declared row-block tree either way (the
//     KernelSpec row declines rms_norm_bp's third operand).
namespace sd {
namespace ops {
namespace helpers {

// Rows are logical C-order leading coordinates, not row * strideAt(-2).
// Buffer pointers already include the view base offset. Duplicated from
// rms_norm.cpp/layer_norm.cpp/rms_norm.cu's own identical, file-local helper
// rather than hoisted, matching their existing convention.
SD_DEVICE SD_INLINE LongType rmsBackwardRowOffset(LongType row, const LongType* info) {
  const int leadingRank = shape::rank(info) - 1;
  LongType coords[SD_MAX_RANK];
  LongType offset;
  INDEX2COORDS(row, leadingRank, shape::shapeOf(info), coords);
  COORDS2INDEX(leadingRank, shape::stride(info), coords, offset);
  return offset;
}

// The compile-time "anyDouble" policy: DOUBLE when any of (Tx, Tdy, Tg) is
// DOUBLE, else FLOAT -- the identical rule CPU's rmsNormBackwardRow_
// documents and the host-side rmsNormBackward (CUDA, below) reproduces at
// runtime so dxAcc/rPerRow/gammaGradAcc can be allocated before dispatch.
template <typename Tx, typename Tdy, typename Tg>
struct RmsNormBackwardAcc {
  using type = typename simdOps::AggregateType<typename math::promote_type3<Tx, Tdy, Tg>::type>::type;
};

// One block per row (grid-stride over rows), exactly rmsNormKernel's own walk.
// dx and (optionally) rOut are this op's own freshly allocated AccT
// compute buffers (never aliased with x/dy/g), so they may be __restrict__;
// x/dy/g are not, matching rmsNormKernel's own convention for the forward
// kernel's read-only operands.
template <typename Tx, typename Tdy, typename Tg>
SD_KERNEL void rmsNormBackwardRowKernel(const Tx* x, const Tdy* dy, const Tg* g,
                                        typename RmsNormBackwardAcc<Tx, Tdy, Tg>::type* __restrict__ dx,
                                        typename RmsNormBackwardAcc<Tx, Tdy, Tg>::type* __restrict__ rOut,
                                        const LongType* xInfo, const LongType* dyInfo, const LongType* dxInfo,
                                        LongType gs, LongType numRows, LongType rowLen, double epsilon,
                                        bool xDenseC, bool dyDenseC, bool dxDenseC) {
  using AccT = typename RmsNormBackwardAcc<Tx, Tdy, Tg>::type;
  extern __shared__ double rmsBpShared[];
  AccT* scratch = reinterpret_cast<AccT*>(rmsBpShared);
  const LongType xs = xDenseC ? 1 : shape::stride(xInfo)[shape::rank(xInfo) - 1];
  const LongType dys = dyDenseC ? 1 : shape::stride(dyInfo)[shape::rank(dyInfo) - 1];
  const LongType dxs = dxDenseC ? 1 : shape::stride(dxInfo)[shape::rank(dxInfo) - 1];
  const bool unitStrides = (xs == 1 && dys == 1 && dxs == 1 && (g == nullptr || gs == 1));

  constexpr int kRegCache = std::is_same<AccT, double>::value ? 4 : 8;
  const bool useRegCache = (rowLen <= static_cast<LongType>(kRegCache) * static_cast<LongType>(blockDim.x));

  for (LongType row = blockIdx.x; row < numRows; row += gridDim.x) {
    const LongType xo = xDenseC ? row * rowLen : rmsBackwardRowOffset(row, xInfo);
    const LongType dyo = dyDenseC ? row * rowLen : rmsBackwardRowOffset(row, dyInfo);
    const LongType dxo = dxDenseC ? row * rowLen : rmsBackwardRowOffset(row, dxInfo);

    if (useRegCache) {
      AccT xVals[kRegCache];
      AccT aVals[kRegCache];
      int nVals = 0;
      AccT threadSumSq = static_cast<AccT>(0);
      AccT threadDot = static_cast<AccT>(0);
      if (unitStrides) {
        const Tx* xRow = x + xo;
        const Tdy* dyRow = dy + dyo;
        if (g != nullptr) {
          for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
            const AccT xi = static_cast<AccT>(xRow[i]);
            const AccT ai = static_cast<AccT>(dyRow[i]) * static_cast<AccT>(g[i]);
            xVals[nVals] = xi;
            aVals[nVals] = ai;
            ++nVals;
            threadSumSq += xi * xi;
            threadDot += ai * xi;
          }
        } else {
          for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
            const AccT xi = static_cast<AccT>(xRow[i]);
            const AccT ai = static_cast<AccT>(dyRow[i]);
            xVals[nVals] = xi;
            aVals[nVals] = ai;
            ++nVals;
            threadSumSq += xi * xi;
            threadDot += ai * xi;
          }
        }
      } else {
        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
          const AccT xi = static_cast<AccT>(x[xo + i * xs]);
          const AccT ai = g != nullptr ? static_cast<AccT>(dy[dyo + i * dys]) * static_cast<AccT>(g[i * gs])
                                       : static_cast<AccT>(dy[dyo + i * dys]);
          xVals[nVals] = xi;
          aVals[nVals] = ai;
          ++nVals;
          threadSumSq += xi * xi;
          threadDot += ai * xi;
        }
      }
      const AccT sumSq = sd::device::blockAllReduceSum<AccT>(threadSumSq, scratch);
      const AccT dot = sd::device::blockAllReduceSum<AccT>(threadDot, scratch);

      const AccT r = AccT(1) / math::sd_sqrt<AccT, AccT>(sumSq / AccT(rowLen) + AccT(epsilon));
      if (threadIdx.x == 0 && rOut != nullptr) rOut[row] = r;
      const AccT r3 = r * r * r;
      const AccT coefficient = (dot * r3) / AccT(rowLen);

      int c = 0;
      if (dxs == 1) {
        AccT* dxRow = dx + dxo;
        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x, ++c) {
          dxRow[i] = sd::math::sd_add_materialized(aVals[c] * r, -(xVals[c] * coefficient));
        }
      } else {
        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x, ++c) {
          dx[dxo + i * dxs] = sd::math::sd_add_materialized(aVals[c] * r, -(xVals[c] * coefficient));
        }
      }
      __syncthreads();
      continue;
    }

    AccT threadSumSq = static_cast<AccT>(0);
    AccT threadDot = static_cast<AccT>(0);
    if (unitStrides) {
      const Tx* xRow = x + xo;
      const Tdy* dyRow = dy + dyo;
      if (g != nullptr) {
        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
          const AccT xi = static_cast<AccT>(xRow[i]);
          const AccT ai = static_cast<AccT>(dyRow[i]) * static_cast<AccT>(g[i]);
          threadSumSq += xi * xi;
          threadDot += ai * xi;
        }
      } else {
        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
          const AccT xi = static_cast<AccT>(xRow[i]);
          const AccT ai = static_cast<AccT>(dyRow[i]);
          threadSumSq += xi * xi;
          threadDot += ai * xi;
        }
      }
    } else {
      for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
        const AccT xi = static_cast<AccT>(x[xo + i * xs]);
        const AccT ai = g != nullptr ? static_cast<AccT>(dy[dyo + i * dys]) * static_cast<AccT>(g[i * gs])
                                     : static_cast<AccT>(dy[dyo + i * dys]);
        threadSumSq += xi * xi;
        threadDot += ai * xi;
      }
    }
    // blockAllReduceSum broadcasts to every lane and ends with a barrier, so
    // scratch is safe to reuse immediately for the second fold.
    const AccT sumSq = sd::device::blockAllReduceSum<AccT>(threadSumSq, scratch);
    const AccT dot = sd::device::blockAllReduceSum<AccT>(threadDot, scratch);

    const AccT r = AccT(1) / math::sd_sqrt<AccT, AccT>(sumSq / AccT(rowLen) + AccT(epsilon));
    if (threadIdx.x == 0 && rOut != nullptr) rOut[row] = r;
    const AccT r3 = r * r * r;
    const AccT coefficient = (dot * r3) / AccT(rowLen);

    if (unitStrides) {
      const Tx* xRow = x + xo;
      const Tdy* dyRow = dy + dyo;
      AccT* dxRow = dx + dxo;
      if (g != nullptr) {
        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
          const AccT xi = static_cast<AccT>(xRow[i]);
          const AccT ai = static_cast<AccT>(dyRow[i]) * static_cast<AccT>(g[i]);
          dxRow[i] = sd::math::sd_add_materialized(ai * r, -(xi * coefficient));
        }
      } else {
        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
          const AccT xi = static_cast<AccT>(xRow[i]);
          const AccT ai = static_cast<AccT>(dyRow[i]);
          dxRow[i] = sd::math::sd_add_materialized(ai * r, -(xi * coefficient));
        }
      }
    } else {
      for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
        const AccT xi = static_cast<AccT>(x[xo + i * xs]);
        const AccT ai = g != nullptr ? static_cast<AccT>(dy[dyo + i * dys]) * static_cast<AccT>(g[i * gs])
                                     : static_cast<AccT>(dy[dyo + i * dys]);
        dx[dxo + i * dxs] = sd::math::sd_add_materialized(ai * r, -(xi * coefficient));
      }
    }
    // scratch/row-local state must not be reused until every lane finishes this row.
    __syncthreads();
  }
}

// Grid-stride over columns; each thread sums its column across every row, in
// ascending row order, exactly as the CPU kernel's colFunc does -- a plain
// sequential fold, not the declared row-block tree (the KernelSpec row
// declines this third operand).
template <typename Tx, typename Tdy, typename AccT>
SD_KERNEL void rmsNormBackwardGammaKernel(const Tdy* dy, const Tx* x, const AccT* rPerRow, const LongType* dyInfo,
                                          const LongType* xInfo, LongType dys, LongType xs, LongType ggs,
                                          LongType numRows, LongType rowLen, AccT* gg, bool dyDenseC, bool xDenseC) {
  for (LongType col = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; col < rowLen;
       col += static_cast<LongType>(gridDim.x) * blockDim.x) {
    AccT sum = AccT(0);
    if (dyDenseC && xDenseC) {
      for (LongType row = 0; row < numRows; ++row) {
        const LongType off = row * rowLen + col;
        const AccT product = static_cast<AccT>(dy[off]) * static_cast<AccT>(x[off]) * rPerRow[row];
        sum += product;
      }
    } else {
      for (LongType row = 0; row < numRows; ++row) {
        const LongType dyo = dyDenseC ? (row * rowLen) : rmsBackwardRowOffset(row, dyInfo);
        const LongType xo = xDenseC ? (row * rowLen) : rmsBackwardRowOffset(row, xInfo);
        const AccT product = static_cast<AccT>(dy[dyo + col * dys]) * static_cast<AccT>(x[xo + col * xs]) * rPerRow[row];
        sum += product;
      }
    }
    gg[col * ggs] = sum;
  }
}

struct RmsBackwardLaunchLimits {
  int maxGridX = 0;
  int maxThreads = 0;
  int maxBlockX = 0;
  int maxShared = 0;
};

static RmsBackwardLaunchLimits rmsBackwardLaunchLimits(LaunchContext* context) {
  static RmsBackwardLaunchLimits cached[16];
  static bool cachedValid[16] = {};
  const int device = context->getDeviceID();
  if (device >= 0 && device < 16 && cachedValid[device]) {
    return cached[device];
  }
  RmsBackwardLaunchLimits limits;
  if (cudaDeviceGetAttribute(&limits.maxGridX, cudaDevAttrMaxGridDimX, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&limits.maxThreads, cudaDevAttrMaxThreadsPerBlock, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&limits.maxBlockX, cudaDevAttrMaxBlockDimX, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&limits.maxShared, cudaDevAttrMaxSharedMemoryPerBlock, device) != cudaSuccess) {
    THROW_EXCEPTION("rmsNormBackward (CUDA): cannot query device launch limits");
  }
  if (device >= 0 && device < 16) {
    cached[device] = limits;
    cachedValid[device] = true;
  }
  return limits;
}

// The RMS row block every lowering lane reproduces (kernelspec/ReduceBlock.h),
// in whole warps as device::blockReduceSum needs -- the same validation
// rms_norm.cu's own (file-local) rmsLaunchDims performs for the forward
// kernel. dims.z is left as getLaunchDims("rms_norm_linear")'s own
// SHARED_MEM_SIZE_RMS_NORM_LINEAR value (unused at the launch site, which
// recomputes the exact AccT-sized shared byte count itself, exactly as
// rms_norm.cu's launchRmsNorm does); only x/y are read downstream.
template <typename AccT>
static dim3 rmsBackwardRowDims(LongType rowLen, const RmsBackwardLaunchLimits& limits) {
  dim3 dims = getLaunchDims("rms_norm_linear");
  dims.y = static_cast<unsigned int>(kernelspec::resolveReduceBlock(kernelspec::rmsNormRowBlock(), rowLen).threads);
  if (dims.x == 0 || dims.x > static_cast<unsigned int>(limits.maxGridX) || dims.y == 0 ||
      dims.y > static_cast<unsigned int>(limits.maxThreads) || dims.y > static_cast<unsigned int>(limits.maxBlockX) ||
      dims.y % sd::device::WARP_SIZE != 0)
    THROW_EXCEPTION("rmsNormBackward (CUDA): invalid launch dimensions (full warps required)");
  const size_t requiredShared = static_cast<size_t>(dims.y / sd::device::WARP_SIZE) * sizeof(AccT);
  if (requiredShared > static_cast<size_t>(limits.maxShared))
    THROW_EXCEPTION("rmsNormBackward (CUDA): insufficient shared memory");
  return dims;
}

static dim3 rmsBackwardColumnDims(const RmsBackwardLaunchLimits& limits) {
  const dim3 dims = getLaunchDims("pairwiseTransforms");
  if (dims.x == 0 || dims.x > static_cast<unsigned int>(limits.maxGridX) || dims.y == 0 ||
      dims.y > static_cast<unsigned int>(limits.maxThreads) || dims.y > static_cast<unsigned int>(limits.maxBlockX)) {
    THROW_EXCEPTION("rmsNormBackward (CUDA): invalid pairwiseTransforms launch dimensions");
  }
  return dims;
}

template <typename Tx, typename Tdy, typename Tg>
static void launchRmsNormBackwardRow(LaunchContext* context, NDArray* input, NDArray* gradOut, NDArray* gamma,
                                     NDArray* dxAcc, NDArray* rPerRow, NDArray* gammaGradAcc, LongType rowLen,
                                     LongType numRows, double epsilon) {
  using AccT = typename RmsNormBackwardAcc<Tx, Tdy, Tg>::type;
  const auto limits = rmsBackwardLaunchLimits(context);
  const dim3 dims = rmsBackwardRowDims<AccT>(rowLen, limits);
  const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(numRows, dims.x));
  const size_t shared = static_cast<size_t>(dims.y / sd::device::WARP_SIZE) * sizeof(AccT);
  auto* stream = context->getCudaStream();

  const auto* xInfo = input->specialShapeInfo();
  const auto* dyInfo = gradOut->specialShapeInfo();
  const auto* dxInfo = dxAcc->specialShapeInfo();
  const LongType gs = gamma != nullptr ? gamma->strideAt(0) : 1;
  const bool xDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC();
  const bool dyDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(gradOut->shapeInfo()).isDenseC();
  const bool dxDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(dxAcc->shapeInfo()).isDenseC();

  rmsNormBackwardRowKernel<Tx, Tdy, Tg><<<blocks, dims.y, shared, *stream>>>(
      static_cast<const Tx*>(input->specialBuffer()), static_cast<const Tdy*>(gradOut->specialBuffer()),
      gamma != nullptr ? static_cast<const Tg*>(gamma->specialBuffer()) : nullptr,
      static_cast<AccT*>(dxAcc->specialBuffer()), rPerRow != nullptr ? static_cast<AccT*>(rPerRow->specialBuffer()) : nullptr,
      xInfo, dyInfo, dxInfo, gs, numRows, rowLen, epsilon, xDenseC, dyDenseC, dxDenseC);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("rmsNormBackwardRowKernel failed");

  if (gammaGradAcc != nullptr) {
    const dim3 columnDims = rmsBackwardColumnDims(limits);
    const LongType ggs = gammaGradAcc->strideAt(0);
    const unsigned int columnBlocks =
        static_cast<unsigned int>(std::min<LongType>(columnDims.x, (rowLen + columnDims.y - 1) / columnDims.y));
    rmsNormBackwardGammaKernel<Tx, Tdy, AccT><<<columnBlocks, columnDims.y, 0, *stream>>>(
        static_cast<const Tdy*>(gradOut->specialBuffer()), static_cast<const Tx*>(input->specialBuffer()),
        static_cast<const AccT*>(rPerRow->specialBuffer()), dyInfo, xInfo, gradOut->strideAt(-1), input->strideAt(-1),
        ggs, numRows, rowLen, static_cast<AccT*>(gammaGradAcc->specialBuffer()), dyDenseC, xDenseC);
    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("rmsNormBackwardGammaKernel failed");
  }
}

void rmsNormBackward(LaunchContext* context, NDArray* input, NDArray* gradOut, NDArray* gamma, NDArray* gradIn,
                     NDArray* gradGamma, double epsilon) {
  if (gradGamma != nullptr && gamma == nullptr) THROW_EXCEPTION("rmsNormBackward: gradGamma requires gamma");
  if (input->isEmpty()) {
    // No rows contribute to the gamma gradient.
    if (gradGamma != nullptr && !gradGamma->isEmpty()) gradGamma->nullify();
    return;
  }

  // HALF/BFLOAT16 r^3 overflows where the true gradient is finite, so the
  // arithmetic runs in FLOAT, or DOUBLE when any operand is DOUBLE -- the
  // identical policy native CPU's rmsNormBackward now computes the same way
  // (ADR-0166: DataTypeUtils::accumulatorType on the pairwise-joined input/
  // gradOut/gamma type, through the one canonical join instead of a local
  // "anyDouble" copy), so dxAcc/rPerRow/gammaGradAcc can be allocated before
  // the template dispatch below resolves the exact same AccT.
  const int rank = input->rankOf();
  const LongType rowLen = input->sizeAt(-1);
  const LongType numRows = input->lengthOf() / rowLen;
  DataType joinedType = DataTypeUtils::pickPairwiseResultType(input->dataType(), gradOut->dataType());
  if (gamma != nullptr) joinedType = DataTypeUtils::pickPairwiseResultType(joinedType, gamma->dataType());
  const DataType calcType = DataTypeUtils::accumulatorType(joinedType);

  const bool directDx =
      gradIn->dataType() == calcType && gradIn->dataBuffer() != input->dataBuffer() &&
      gradIn->dataBuffer() != gradOut->dataBuffer() && (gamma == nullptr || gradIn->dataBuffer() != gamma->dataBuffer());
  const bool directGg =
      gradGamma != nullptr && gradGamma->dataType() == calcType && gradGamma->dataBuffer() != input->dataBuffer() &&
      gradGamma->dataBuffer() != gradOut->dataBuffer() &&
      (gamma == nullptr || gradGamma->dataBuffer() != gamma->dataBuffer()) &&
      gradGamma->dataBuffer() != gradIn->dataBuffer();

  NDArray* dxAccOwned = nullptr;
  NDArray* rPerRowOwned = nullptr;
  NDArray* gammaGradAccOwned = nullptr;
  if (!directDx) {
    std::vector<LongType> shape(shape::shapeOf(input->shapeInfo()), shape::shapeOf(input->shapeInfo()) + rank);
    dxAccOwned = new NDArray('c', shape, calcType, context);
  }
  if (gradGamma != nullptr) {
    std::vector<LongType> rShape{numRows};
    rPerRowOwned = new NDArray('c', rShape, calcType, context);
    if (!directGg) {
      std::vector<LongType> gammaGradShape{rowLen};
      gammaGradAccOwned = new NDArray('c', gammaGradShape, calcType, context);
    }
  }
  NDArray* dxTarget = directDx ? gradIn : dxAccOwned;
  NDArray* ggTarget = gradGamma != nullptr ? (directGg ? gradGamma : gammaGradAccOwned) : nullptr;

  std::vector<NDArray*> writes = {dxTarget};
  if (rPerRowOwned != nullptr) writes.push_back(rPerRowOwned);
  if (ggTarget != nullptr) writes.push_back(ggTarget);

  NDArray::prepareSpecialUse(writes, {input, gradOut, gamma});
  const auto gammaType = gamma != nullptr ? gamma->dataType() : input->dataType();
  BUILD_TRIPLE_SELECTOR(input->dataType(), gradOut->dataType(), gammaType, launchRmsNormBackwardRow,
                        (context, input, gradOut, gamma, dxTarget, rPerRowOwned, ggTarget, rowLen, numRows, epsilon),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerSpecialUse(writes, {input, gradOut, gamma});

  if (dxAccOwned != nullptr) {
    gradIn->assign(dxAccOwned);
    MmulHelper::deleteTemporary(dxAccOwned);
  }
  if (gammaGradAccOwned != nullptr) {
    gradGamma->assign(gammaGradAccOwned);
    MmulHelper::deleteTemporary(gammaGradAccOwned);
  }
  if (rPerRowOwned != nullptr) {
    MmulHelper::deleteTemporary(rPerRowOwned);
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
