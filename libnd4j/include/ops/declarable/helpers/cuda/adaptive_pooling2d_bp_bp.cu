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

#include <ops/declarable/helpers/adaptive_pooling2d_bp_bp.h>
#include <ops/op_types.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>

namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static SD_KERNEL void adaptiveMaxPool2dBpBpKernel(const void* vx, const LongType* xShapeInfo, const void* vu,
                                                   const LongType* uShapeInfo, void* vz, const LongType* zShapeInfo,
                                                   const LongType bS, const LongType C, const LongType outputH,
                                                   const LongType outputW, const LongType strideH,
                                                   const LongType strideW, const LongType kernelH,
                                                   const LongType kernelW, const bool isNCHW) {
  const auto x = reinterpret_cast<const T*>(vx);
  const auto u = reinterpret_cast<const T*>(vu);
  auto z = reinterpret_cast<T*>(vz);

  __shared__ LongType zRank, xRank;
  __shared__ const LongType *zShape, *zStride, *xStride, *uStride;

  if (threadIdx.x == 0) {
    zRank = shape::rank(zShapeInfo);
    zShape = shape::shapeOf(zShapeInfo);
    zStride = shape::stride(zShapeInfo);
    xRank = shape::rank(xShapeInfo);
    xStride = shape::stride(xShapeInfo);
    uStride = shape::stride(uShapeInfo);
  }
  __syncthreads();

  const LongType total = bS * C * outputH * outputW;

  for (LongType n = blockIdx.x * blockDim.x + threadIdx.x; n < total; n += gridDim.x * blockDim.x) {
    LongType zCoords[4];
    INDEX2COORDS(n, zRank, zShape, zCoords);

    LongType b, c, oh, ow;
    if (isNCHW) {
      b = zCoords[0];
      c = zCoords[1];
      oh = zCoords[2];
      ow = zCoords[3];
    } else {
      b = zCoords[0];
      oh = zCoords[1];
      ow = zCoords[2];
      c = zCoords[3];
    }

    const LongType hStart = oh * strideH;
    const LongType wStart = ow * strideW;

    LongType xCoords[4];
    if (isNCHW) {
      xCoords[0] = b;
      xCoords[1] = c;
    } else {
      xCoords[0] = b;
      xCoords[3] = c;
    }

    T maxVal;
    {
      if (isNCHW) {
        xCoords[2] = hStart;
        xCoords[3] = wStart;
      } else {
        xCoords[1] = hStart;
        xCoords[2] = wStart;
      }
      LongType xOffset;
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      maxVal = x[xOffset];
    }

    for (LongType kh = 0; kh < kernelH; kh++) {
      for (LongType kw = 0; kw < kernelW; kw++) {
        if (isNCHW) {
          xCoords[2] = hStart + kh;
          xCoords[3] = wStart + kw;
        } else {
          xCoords[1] = hStart + kh;
          xCoords[2] = wStart + kw;
        }
        LongType xOffset;
        COORDS2INDEX(xRank, xStride, xCoords, xOffset);
        const T v = x[xOffset];
        // ADR 0182 NaN-first max (same as the CPU helper): the first NaN wins with its own bits, otherwise a
        // strictly greater tap replaces it (the first tap seeded maxVal). A NaN window max routes no gradient.
        if (sd::math::sd_nanFirstMaxReplaces<T>(maxVal, v)) maxVal = v;
      }
    }

    // Accumulate in AccT (AggregateType<T>) so HALF/BFLOAT16 ties summed
    // across a wide kernel window round once at the end instead of
    // saturating storage precision.
    using AccT = typename simdOps::AggregateType<T>::type;
    AccT sum = static_cast<AccT>(0);
    for (LongType kh = 0; kh < kernelH; kh++) {
      for (LongType kw = 0; kw < kernelW; kw++) {
        if (isNCHW) {
          xCoords[2] = hStart + kh;
          xCoords[3] = wStart + kw;
        } else {
          xCoords[1] = hStart + kh;
          xCoords[2] = wStart + kw;
        }
        LongType xOffset;
        COORDS2INDEX(xRank, xStride, xCoords, xOffset);
        if (x[xOffset] == maxVal) {
          LongType uOffset;
          COORDS2INDEX(xRank, uStride, xCoords, uOffset);
          sum += static_cast<AccT>(u[uOffset]);
        }
      }
    }

    LongType zOffset;
    COORDS2INDEX(zRank, zStride, zCoords, zOffset);
    z[zOffset] = static_cast<T>(sum);
  }
}

template <typename T>
static void adaptiveMaxPool2dBpBp_(sd::LaunchContext* context, NDArray* x, NDArray* u, NDArray* dGradOut,
                                   const sd::LongType outputH, const sd::LongType outputW, const bool isNCHW) {
  sd::LongType bS, C, inputH, inputW;
  if (isNCHW) {
    bS = x->sizeAt(0);
    C = x->sizeAt(1);
    inputH = x->sizeAt(2);
    inputW = x->sizeAt(3);
  } else {
    bS = x->sizeAt(0);
    inputH = x->sizeAt(1);
    inputW = x->sizeAt(2);
    C = x->sizeAt(3);
  }

  // Same window-geometry formula adaptive_maxpool2d/adaptive_maxpool2d_bp use internally: a
  // single uniform kernel/stride derived from the real runtime input size, never a static iarg.
  const sd::LongType strideH = inputH / outputH;
  const sd::LongType strideW = inputW / outputW;
  const sd::LongType kernelH = inputH - (outputH - 1) * strideH;
  const sd::LongType kernelW = inputW - (outputW - 1) * strideW;

  dim3 launchDims = getLaunchDims("adaptiveMaxPool2dBpBp");

  NDArray::prepareSpecialUse({dGradOut}, {x, u});
  adaptiveMaxPool2dBpBpKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
      x->specialBuffer(), x->specialShapeInfo(), u->specialBuffer(), u->specialShapeInfo(), dGradOut->specialBuffer(),
      dGradOut->specialShapeInfo(), bS, C, outputH, outputW, strideH, strideW, kernelH, kernelW, isNCHW);
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "adaptiveMaxPool2dBpBp failed");
  NDArray::registerSpecialUse({dGradOut}, {x, u});
}

void adaptiveMaxPool2dBpBp(sd::LaunchContext* context, NDArray* x, NDArray* u, NDArray* dGradOut,
                           sd::LongType outputH, sd::LongType outputW, bool isNCHW) {
  BUILD_SINGLE_SELECTOR(x->dataType(), adaptiveMaxPool2dBpBp_, (context, x, u, dGradOut, outputH, outputW, isNCHW),
                        SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
