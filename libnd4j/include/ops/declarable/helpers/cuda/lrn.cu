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
//  @author raver119@gmail.com
//
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/helpers/lrn.h>
#include <ops/op_types.h>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

// Forward along the last axis, window W(e) = [e - depthBefore, e + depthAfter] clipped to the row:
//   z_e = x_e / (bias + alpha * sum_{s in W(e)} x_s^2)^beta
// Same math as helpers/cpu/lrn.cpp. One block per row (last axis); the block's threads stride over the row, so any
// launch width works. Shared memory holds the row in AccT. Every global read of a row happens before the first
// barrier and every write after it, so z may be exactly the x view (lrn is inplaceable).
template <typename T>
static SD_KERNEL void lrnKernel(void const* vx, LongType const* xTadShapeInfo, LongType const* xTadOffsets, void* vz,
                                LongType const* zTadShapeInfo, LongType const* zTadOffsets, LongType numTads,
                                LongType tadLength, int depthBefore, int depthAfter, double bias, double alpha,
                                double beta) {
  using AccT = typename simdOps::AggregateType<T>::type;

  extern __shared__ char sharedChar[];
  AccT* shared = reinterpret_cast<AccT*>(sharedChar);

  auto xTadRank = shape::rank(xTadShapeInfo);
  auto zTadRank = shape::rank(zTadShapeInfo);
  auto xTadShape = shape::shapeOf(xTadShapeInfo);
  auto zTadShape = shape::shapeOf(zTadShapeInfo);
  auto xTadStride = shape::stride(xTadShapeInfo);
  auto zTadStride = shape::stride(zTadShapeInfo);

  const AccT tbias = static_cast<AccT>(bias);
  const AccT tbeta = static_cast<AccT>(beta);
  const AccT talpha = static_cast<AccT>(alpha);

  for (LongType i = blockIdx.x; i < numTads; i += gridDim.x) {
    auto x = reinterpret_cast<T const*>(vx) + xTadOffsets[i];
    auto z = reinterpret_cast<T*>(vz) + zTadOffsets[i];

    for (LongType e = threadIdx.x; e < tadLength; e += blockDim.x) {
      LongType xCoords[SD_MAX_RANK];
      LongType xOff;
      INDEX2COORDS(e, xTadRank, xTadShape, xCoords);
      COORDS2INDEX(xTadRank, xTadStride, xCoords, xOff);
      shared[e] = static_cast<AccT>(x[xOff]);
    }
    __syncthreads();

    for (LongType e = threadIdx.x; e < tadLength; e += blockDim.x) {
      const LongType begin = sd::math::sd_max<LongType>(0, e - depthBefore);
      const LongType end = sd::math::sd_min<LongType>(e + depthAfter + 1, tadLength);

      AccT squares = static_cast<AccT>(0);
      for (LongType s = begin; s < end; s++) squares += shared[s] * shared[s];

      LongType zCoords[SD_MAX_RANK];
      LongType zOff;
      INDEX2COORDS(e, zTadRank, zTadShape, zCoords);
      COORDS2INDEX(zTadRank, zTadStride, zCoords, zOff);
      z[zOff] = static_cast<T>(shared[e] / math::sd_pow<AccT, AccT, AccT>(tbias + talpha * squares, tbeta));
    }
    // the next row reuses the shared row
    __syncthreads();
  }
}

// Forward: y_i = x_i * f_i^-beta, f_i = bias + alpha * S_i, S_i = sum_{s in W(i)} x_s^2 along the last axis, with
// W(i) = [i - depthBefore, i + depthAfter]. Vector-Jacobian product for the upstream gradient g: j lies in W(i)
// exactly when i lies in the mirrored window M(j) = [j - depthAfter, j + depthBefore], so
//   dx_j = g_j * f_j^-beta - 2 * alpha * beta * x_j * sum_{i in M(j)} g_i * x_i * f_i^(-beta-1)
// Same math as helpers/cpu/lrn.cpp. Shared memory holds three AccT rows: x, g_j * f_j^-beta and
// t_j = g_j * x_j * f_j^(-beta-1). Every global read of a row happens before the second barrier and every write
// after it, so gradI may be exactly the input view (lrn_bp is inplaceable) or exactly the gradO view.
template <typename X, typename G>
static SD_KERNEL void lrnBPKernel(void const* vx, LongType const* xTadShapeInfo, LongType const* xTadOffsets,
                                  void const* vg, LongType const* gTadShapeInfo, LongType const* gTadOffsets,
                                  void* vz, LongType const* zTadShapeInfo, LongType const* zTadOffsets,
                                  LongType numTads, LongType tadLength, int depthBefore, int depthAfter, double bias,
                                  double alpha, double beta) {
  using AccT = typename simdOps::AggregateType<X>::type;

  extern __shared__ char sharedChar[];
  AccT* sx = reinterpret_cast<AccT*>(sharedChar);
  AccT* scaledG = sx + tadLength;
  AccT* t = scaledG + tadLength;

  auto xTadRank = shape::rank(xTadShapeInfo);
  auto gTadRank = shape::rank(gTadShapeInfo);
  auto zTadRank = shape::rank(zTadShapeInfo);
  auto xTadShape = shape::shapeOf(xTadShapeInfo);
  auto gTadShape = shape::shapeOf(gTadShapeInfo);
  auto zTadShape = shape::shapeOf(zTadShapeInfo);
  auto xTadStride = shape::stride(xTadShapeInfo);
  auto gTadStride = shape::stride(gTadShapeInfo);
  auto zTadStride = shape::stride(zTadShapeInfo);

  const AccT tbias = static_cast<AccT>(bias);
  const AccT talpha = static_cast<AccT>(alpha);
  const AccT tbeta = static_cast<AccT>(beta);
  const AccT twoAlphaBeta = static_cast<AccT>(2) * talpha * tbeta;

  for (LongType i = blockIdx.x; i < numTads; i += gridDim.x) {
    auto x = reinterpret_cast<X const*>(vx) + xTadOffsets[i];
    auto g = reinterpret_cast<G const*>(vg) + gTadOffsets[i];
    auto z = reinterpret_cast<X*>(vz) + zTadOffsets[i];

    for (LongType e = threadIdx.x; e < tadLength; e += blockDim.x) {
      LongType xCoords[SD_MAX_RANK];
      LongType xOff;
      INDEX2COORDS(e, xTadRank, xTadShape, xCoords);
      COORDS2INDEX(xTadRank, xTadStride, xCoords, xOff);
      sx[e] = static_cast<AccT>(x[xOff]);
    }
    __syncthreads();

    for (LongType e = threadIdx.x; e < tadLength; e += blockDim.x) {
      // forward window W(e)
      const LongType begin = sd::math::sd_max<LongType>(0, e - depthBefore);
      const LongType end = sd::math::sd_min<LongType>(e + depthAfter + 1, tadLength);

      AccT squares = static_cast<AccT>(0);
      for (LongType s = begin; s < end; ++s) squares += sx[s] * sx[s];

      const AccT f = tbias + talpha * squares;
      const AccT fPow = math::sd_pow<AccT, AccT, AccT>(f, -tbeta - static_cast<AccT>(1));

      LongType gCoords[SD_MAX_RANK];
      LongType gOff;
      INDEX2COORDS(e, gTadRank, gTadShape, gCoords);
      COORDS2INDEX(gTadRank, gTadStride, gCoords, gOff);
      const AccT ge = static_cast<AccT>(g[gOff]);

      // g_e * f_e^-beta is its own pow, never g_e * f_e^(-beta-1) * f_e: when x^2 overflows, f_e = inf and that
      // product is 0 * inf = NaN instead of 0 (same as helpers/cpu/lrn.cpp)
      scaledG[e] = ge * math::sd_pow<AccT, AccT, AccT>(f, -tbeta);
      // x_e * f_e^(-beta-1) first: it is bounded and never overflows, while g_e * x_e can, and inf * fPow
      // with fPow = 0 (f = inf) is NaN (same as helpers/cpu/lrn.cpp)
      t[e] = ge * (sx[e] * fPow);
    }
    __syncthreads();

    for (LongType e = threadIdx.x; e < tadLength; e += blockDim.x) {
      // mirrored window M(e)
      const LongType begin = sd::math::sd_max<LongType>(0, e - depthAfter);
      const LongType end = sd::math::sd_min<LongType>(e + depthBefore + 1, tadLength);

      AccT window = static_cast<AccT>(0);
      for (LongType s = begin; s < end; ++s) window += t[s];

      LongType zCoords[SD_MAX_RANK];
      LongType zOff;
      INDEX2COORDS(e, zTadRank, zTadShape, zCoords);
      COORDS2INDEX(zTadRank, zTadStride, zCoords, zOff);
      z[zOff] = static_cast<X>(scaledG[e] - twoAlphaBeta * sx[e] * window);
    }
    // the next row reuses the shared rows
    __syncthreads();
  }
}

template <typename X, typename G>
static void lrnBP_(graph::Context& block, NDArray& input, NDArray& gradO, NDArray& gradI, const int depthBefore,
                   const int depthAfter, const double bias, const double alpha, const double beta) {
  using AccT = typename simdOps::AggregateType<X>::type;

  auto rank = input.rankOf();
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), {rank - 1});
  auto packG = ConstantTadHelper::getInstance().tadForDimensions(gradO.shapeInfo(), {rank - 1});
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(gradI.shapeInfo(), {rank - 1});

  const auto tadLength = shape::length(packX->primaryShapeInfo());
  if (input.lengthOf() == 0) return;
  if (tadLength > 1024 || tadLength < 1) THROW_EXCEPTION("LRN: tadLength > 1024 isn't implemented yet");

  // three AccT rows of shared memory: x, g * f^-beta and g * x * f^(-beta-1)
  dim3 launchDims = lrnDims(tadLength, packX->numberOfTads(), sizeof(AccT), 2 * sizeof(AccT));

  NDArray::prepareSpecialUse({&gradI}, {&input, &gradO});
  lrnBPKernel<X, G><<<launchDims.y, launchDims.x, launchDims.z,
                      *block.launchContext()->getCudaStream()>>>(
      input.specialBuffer(), packX->platformShapeInfo(), packX->platformOffsets(), gradO.specialBuffer(),
      packG->platformShapeInfo(), packG->platformOffsets(), gradI.specialBuffer(), packZ->platformShapeInfo(),
      packZ->platformOffsets(), packX->numberOfTads(), tadLength, depthBefore, depthAfter, bias, alpha, beta);
  sd::DebugHelper::checkErrorCode(block.launchContext()->getCudaStream(), "lrnBPKernel failed");
  NDArray::registerSpecialUse({&gradI}, {&input, &gradO});
}

void lrnBP(graph::Context& block, NDArray& input, NDArray& gradO, NDArray& gradI, const int depthBefore,
           const int depthAfter, const double bias, const double alpha, const double beta) {
  if (lrnBpOutputNeedsScratch(input, gradO, gradI)) {
    NDArray scratch(&gradI, false, gradI.getContext());
    BUILD_DOUBLE_SELECTOR(input.dataType(), gradO.dataType(), lrnBP_,
                          (block, input, gradO, scratch, depthBefore, depthAfter, bias, alpha, beta), SD_FLOAT_TYPES,
                          SD_FLOAT_TYPES);
    gradI.assign(&scratch);
    return;
  }
  BUILD_DOUBLE_SELECTOR(input.dataType(), gradO.dataType(), lrnBP_,
                        (block, input, gradO, gradI, depthBefore, depthAfter, bias, alpha, beta), SD_FLOAT_TYPES,
                        SD_FLOAT_TYPES);
}

template <typename T>
static void lrnFunctor_(graph::Context& block, NDArray* input, NDArray* output, int depthBefore, int depthAfter,
                        double bias, double alpha, double beta) {
  using AccT = typename simdOps::AggregateType<T>::type;

  auto rank = input->rankOf();
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), {rank - 1});
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), {rank - 1});

  const auto tadLength = shape::length(packX->primaryShapeInfo());
  if (input->lengthOf() == 0) return;
  if (tadLength > 1024 || tadLength < 1) THROW_EXCEPTION("LRN: tadLength > 1024 isn't implemented yet");

  // one AccT row of shared memory; the second size slot is unused by the forward kernel
  dim3 launchDims = lrnDims(tadLength, packX->numberOfTads(), sizeof(AccT), 0);

  NDArray::prepareSpecialUse({output}, {input});
  lrnKernel<T><<<launchDims.y, launchDims.x, launchDims.z, *block.launchContext()->getCudaStream()>>>(
      input->specialBuffer(), packX->platformShapeInfo(), packX->platformOffsets(), output->specialBuffer(),
      packZ->platformShapeInfo(), packZ->platformOffsets(), packX->numberOfTads(), tadLength, depthBefore,
      depthAfter, bias, alpha, beta);
  sd::DebugHelper::checkErrorCode(block.launchContext()->getCudaStream(), "lrnKernel failed");
  NDArray::registerSpecialUse({output}, {input});
}

Status lrnFunctor(graph::Context& block, NDArray* input, NDArray* output, int depthBefore, int depthAfter,
                  double bias, double alpha, double beta) {
  if (lrnOutputNeedsScratch(*input, *output)) {
    NDArray scratch(output, false, output->getContext());
    BUILD_SINGLE_SELECTOR(input->dataType(), lrnFunctor_,
                          (block, input, &scratch, depthBefore, depthAfter, bias, alpha, beta), SD_FLOAT_TYPES);
    output->assign(&scratch);
    return Status::OK;
  }
  BUILD_SINGLE_SELECTOR(input->dataType(), lrnFunctor_,
                        (block, input, output, depthBefore, depthAfter, bias, alpha, beta), SD_FLOAT_TYPES);
  return Status::OK;
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
