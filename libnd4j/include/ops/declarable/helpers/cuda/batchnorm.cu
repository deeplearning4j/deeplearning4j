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
// @author Yurii Shyrma, created on 25.02.2018
//

#include <helpers/ConstantTadHelper.h>
#include <helpers/OmpLaunchHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/batchnorm.h>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////


//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void batchnormCuda2(const void* vx, const LongType* xShapeInfo, const void* vMean,
                                     const LongType* meanShapeInfo, const void* vVariance,
                                     const LongType* varianceShapeInfo, const void* vGamma,
                                     const LongType* gammaShapeInfo, const void* vBeta,
                                     const LongType* betaShapeInfo, void* vz, const LongType* zShapeInfo,
                                     const int numDims, const LongType* dims, const T epsilon) {
  const auto x = reinterpret_cast<const T*>(vx);
  auto z = reinterpret_cast<T*>(vz);
  const auto mean = reinterpret_cast<const T*>(vMean);
  const auto variance = reinterpret_cast<const T*>(vVariance);
  const auto gamma = reinterpret_cast<const T*>(vGamma);
  const auto beta = reinterpret_cast<const T*>(vBeta);

  __shared__ int xRank, minRank, singleAxis;
  __shared__ LongType xLen, totalThreads, singleAxisDim, singleAxisInner;
  __shared__ LongType shXShape[SD_MAX_RANK], shXStride[SD_MAX_RANK], shZStride[SD_MAX_RANK];
  __shared__ LongType shMeanStride[SD_MAX_RANK], shVarStride[SD_MAX_RANK];
  __shared__ LongType shGammaStride[SD_MAX_RANK], shBetaStride[SD_MAX_RANK];
  __shared__ bool shKeepAxis[SD_MAX_RANK];
  __shared__ bool xDenseC, zDenseC, fastSingleAxis;

  if (threadIdx.x == 0) {
    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;

    xLen = shape::length(xShapeInfo);
    xRank = shape::rank(xShapeInfo);
    minRank = shape::rank(meanShapeInfo);

    const LongType* xShape = shape::shapeOf(xShapeInfo);
    const LongType* xStride = shape::stride(xShapeInfo);
    const LongType* zStride = shape::stride(zShapeInfo);
    const LongType* mStride = shape::stride(meanShapeInfo);
    const LongType* vStride = shape::stride(varianceShapeInfo);
    const LongType* gStride = gamma ? shape::stride(gammaShapeInfo) : nullptr;
    const LongType* bStride = beta ? shape::stride(betaShapeInfo) : nullptr;

    LongType expected = 1;
    bool xd = true, zd = true;
    for (int d = xRank - 1; d >= 0; --d) {
      shXShape[d] = xShape[d];
      shXStride[d] = xStride[d];
      shZStride[d] = zStride[d];
      if (xShape[d] > 1) {
        if (xStride[d] != expected) xd = false;
        if (zStride[d] != expected) zd = false;
      }
      expected *= xShape[d];
    }
    xDenseC = xd;
    zDenseC = zd;

    for (int d = 0; d < minRank; ++d) {
      shMeanStride[d] = mStride[d];
      shVarStride[d] = vStride[d];
      shGammaStride[d] = gStride ? gStride[d] : 0;
      shBetaStride[d] = bStride ? bStride[d] : 0;
    }

    if (minRank == xRank) {
      for (int d = 0, j = 0; d < xRank; ++d) {
        if (j < numDims && d != dims[j]) {
          shKeepAxis[d] = false;
        } else {
          shKeepAxis[d] = true;
          ++j;
        }
      }
    }

    fastSingleAxis = (xDenseC && zDenseC && minRank == 1 && numDims == 1);
    singleAxis = (numDims >= 1) ? static_cast<int>(dims[0]) : 0;
    singleAxisDim = (singleAxis >= 0 && singleAxis < xRank) ? shXShape[singleAxis] : 1;
    LongType inner = 1;
    for (int d = singleAxis + 1; d < xRank; ++d) inner *= shXShape[d];
    singleAxisInner = inner;
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool useU32 = (xLen <= 0xFFFFFFFFLL);

  if (fastSingleAxis) {
    const LongType mS0 = shMeanStride[0];
    const LongType vS0 = shVarStride[0];
    const LongType gS0 = shGammaStride[0];
    const LongType bS0 = shBetaStride[0];
    const bool unitInner = (singleAxisInner == 1);
    const uint32_t uDim = static_cast<uint32_t>(singleAxisDim);
    const uint32_t uInner = static_cast<uint32_t>(singleAxisInner);

    for (LongType i = tid; i < xLen; i += totalThreads) {
      LongType c;
      if (useU32) {
        const uint32_t ui = static_cast<uint32_t>(i);
        c = static_cast<LongType>(unitInner ? (ui % uDim) : ((ui / uInner) % uDim));
      } else {
        c = unitInner ? (i % singleAxisDim) : ((i / singleAxisInner) % singleAxisDim);
      }

      T sigmaInvGam = 1. / math::sd_sqrt<T, T>(variance[c * vS0] + epsilon);
      if (gamma != nullptr) sigmaInvGam *= gamma[c * gS0];
      T res = (x[i] - mean[c * mS0]) * sigmaInvGam;
      if (beta != nullptr) res += beta[c * bS0];
      z[i] = res;
    }
    return;
  }

  for (LongType i = tid; i < xLen; i += totalThreads) {
    LongType xOffset = xDenseC ? i : 0;
    LongType zOffset = zDenseC ? i : 0;
    LongType meanOffset = 0, varianceOffset = 0, gammaOffset = 0, betaOffset = 0;

    if (useU32) {
      uint32_t q = static_cast<uint32_t>(i);
      for (int d = xRank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shXShape[d]);
        const uint32_t next = q / dim;
        const LongType c = static_cast<LongType>(q - next * dim);
        q = next;
        if (!xDenseC) xOffset += c * shXStride[d];
        if (!zDenseC) zOffset += c * shZStride[d];
        if (minRank == xRank) {
          if (shKeepAxis[d]) {
            meanOffset += c * shMeanStride[d];
            varianceOffset += c * shVarStride[d];
            if (gamma != nullptr) gammaOffset += c * shGammaStride[d];
            if (beta != nullptr) betaOffset += c * shBetaStride[d];
          }
        } else if (d == singleAxis) {
          meanOffset = c * shMeanStride[0];
          varianceOffset = c * shVarStride[0];
          if (gamma != nullptr) gammaOffset = c * shGammaStride[0];
          if (beta != nullptr) betaOffset = c * shBetaStride[0];
        }
      }
    } else {
      LongType q = i;
      for (int d = xRank - 1; d >= 0; --d) {
        const LongType dim = shXShape[d];
        const LongType next = q / dim;
        const LongType c = q - next * dim;
        q = next;
        if (!xDenseC) xOffset += c * shXStride[d];
        if (!zDenseC) zOffset += c * shZStride[d];
        if (minRank == xRank) {
          if (shKeepAxis[d]) {
            meanOffset += c * shMeanStride[d];
            varianceOffset += c * shVarStride[d];
            if (gamma != nullptr) gammaOffset += c * shGammaStride[d];
            if (beta != nullptr) betaOffset += c * shBetaStride[d];
          }
        } else if (d == singleAxis) {
          meanOffset = c * shMeanStride[0];
          varianceOffset = c * shVarStride[0];
          if (gamma != nullptr) gammaOffset = c * shGammaStride[0];
          if (beta != nullptr) betaOffset = c * shBetaStride[0];
        }
      }
    }

    T sigmaInvGam = 1. / math::sd_sqrt<T, T>(variance[varianceOffset] + epsilon);
    if (gamma != nullptr) sigmaInvGam *= gamma[gammaOffset];
    T res = (x[xOffset] - mean[meanOffset]) * sigmaInvGam;
    if (beta != nullptr) res += beta[betaOffset];
    z[zOffset] = res;
  }
}
///////////////////////////////////////////////////////////////////

///////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST static void batchnormCudaLauncher2(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                           const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                           const void* vMean, const LongType* meanShapeInfo, const void* vVariance,
                                           const LongType* varianceShapeInfo, const void* vGamma,
                                           const LongType* gammaShapeInfo, const void* vBeta,
                                           const LongType* betaShapeInfo, void* vz, const LongType* zShapeInfo,
                                           const int numDims, const LongType* dims, const double epsilon) {
  batchnormCuda2<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
      vx, xShapeInfo, vMean, meanShapeInfo, vVariance, varianceShapeInfo, vGamma, gammaShapeInfo, vBeta, betaShapeInfo,
      vz, zShapeInfo, numDims, dims, static_cast<T>(epsilon));
  sd::DebugHelper::checkGlobalErrorCode("batchNormCuda2  failed");

}

//////////////////////////////////////////////////////////////////////////
void batchnorm(NDArray* input, NDArray* mean, NDArray* variance, NDArray* gamma,
                NDArray* beta, NDArray* output, const std::vector<LongType>& axes, const double epsilon) {

  // Grid-stride over the elements; SHARED keeps the 512 bytes this launch has always requested (INC-4db868123421
  // tracks that the kernel uses static shared memory only).
  dim3 batchNormDims = getGridStrideLaunchDims("batchnorm_apply", input->lengthOf());
  PointersManager manager(input->getContext(), "batchnorm");

  const LongType* dims = reinterpret_cast<LongType*>(manager.replicatePointer(axes.data(), axes.size() * sizeof(LongType)));

  NDArray::prepareSpecialUse({output}, {input, mean, variance, gamma, beta});
  BUILD_SINGLE_SELECTOR(input->dataType(), batchnormCudaLauncher2,
                        (batchNormDims.x, batchNormDims.y, batchNormDims.z, input->getContext()->getCudaStream(), input->specialBuffer(),
                         input->specialShapeInfo(), mean->specialBuffer(), mean->specialShapeInfo(),
                         variance->specialBuffer(), variance->specialShapeInfo(),
                         gamma ? gamma->specialBuffer() : nullptr, gamma ? gamma->specialShapeInfo() : nullptr,
                         beta ? beta->specialBuffer() : nullptr, beta ? beta->specialShapeInfo() : nullptr,
                         output->specialBuffer(), output->specialShapeInfo(), axes.size(), dims, epsilon),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input, mean, variance, gamma, beta});
  // `dims` is a PointersManager temporary: freed stream-ordered at scope exit, no host sync needed.
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
