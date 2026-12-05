/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <array/DataTypeUtils.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/betaInc.h>

#include <cmath>


#include "execution/cuda/LaunchDims.h"

namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
// modified Lentz’s algorithm for continued fractions,
// reference: Lentz, W.J. 1976, “Generating Bessel Functions in Mie Scattering Calculations Using Continued Fractions,”
// Evaluated in double whatever the storage type (helpers/cpu/betaInc.cpp's betaIncCore<double>): the coefficients the
// block's threads wrote are doubles, and the steps are CPU continuedFraction<double>'s, in its order.
static SD_DEVICE double continuedFractionCuda(const double a, const double b, const double x) {
  extern __shared__ unsigned char shmem[];
  double* coeffs = reinterpret_cast<double*>(shmem);

  const double min = DataTypeUtils::min<double>() / DataTypeUtils::eps<double>();
  double val;

  double t2 = coeffs[1];
  double t1 = coeffs[0];
  if (math::sd_abs<double, double>(t1) < min) t1 = min;
  t1 = 1.0 / t1;
  double result = t1;

  for (LongType i = 1; i <= maxIter; ++i) {
    const LongType i2 = 2 * i;

    // t1
    t1 = 1.0 + coeffs[i2] * t1;
    if (math::sd_abs<double, double>(t1) < min) t1 = min;
    t1 = 1.0 / t1;
    // t2
    t2 = 1.0 + coeffs[i2] / t2;
    if (math::sd_abs<double, double>(t2) < min) t2 = min;
    // result
    result *= t2 * t1;
    // t1
    t1 = 1.0 + coeffs[i2 + 1] * t1;
    if (math::sd_abs<double, double>(t1) < min) t1 = min;
    t1 = 1.0 / t1;
    // t2
    t2 = 1.0 + coeffs[i2 + 1] / t2;
    if (math::sd_abs<double, double>(t2) < min) t2 = min;
    // result
    val = t2 * t1;
    result *= val;

    // condition to stop loop
    if (math::sd_abs<double, double>(val - 1.0) <= DataTypeUtils::eps<double>()) return result;
  }

  return DataTypeUtils::infinityOrMax<double>();  // no convergence, more iterations is required, return infinity
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void betaIncForArrayCuda(const void* va, const LongType* aShapeInfo, const void* vb,
                                   const LongType* bShapeInfo, const void* vx, const LongType* xShapeInfo,
                                   void* vz, const LongType* zShapeInfo) {
  extern __shared__ unsigned char shmem[];
  double* sharedMem = reinterpret_cast<double*>(shmem);
  T* z = reinterpret_cast<T*>(vz);

  __shared__ LongType zLen, zOffset;
  __shared__ int aRank, bRank, xRank, zRank;
  __shared__ const LongType *aShape, *bShape, *xShape, *zShape;
  __shared__ const LongType *aStride, *bStride, *xStride, *zStride;
  // aIn/bIn/xIn: the element's own values widened to double; a/b/x: the continued fraction's operands (swapped for
  // the symmetry relation)
  __shared__ double aIn, bIn, xIn, a, b, x;
  __shared__ bool symmCond;

  if (threadIdx.x == 0) {
    zLen = shape::length(zShapeInfo);

    // Cache ranks
    aRank = shape::rank(aShapeInfo);
    bRank = shape::rank(bShapeInfo);
    xRank = shape::rank(xShapeInfo);
    zRank = shape::rank(zShapeInfo);

    // Cache shapes
    aShape = shape::shapeOf(aShapeInfo);
    bShape = shape::shapeOf(bShapeInfo);
    xShape = shape::shapeOf(xShapeInfo);
    zShape = shape::shapeOf(zShapeInfo);

    // Cache strides
    aStride = shape::stride(aShapeInfo);
    bStride = shape::stride(bShapeInfo);
    xStride = shape::stride(xShapeInfo);
    zStride = shape::stride(zShapeInfo);
  }
  // every thread reads zLen in the loop condition below
  __syncthreads();

  // A block computes one element at a time, the grid striding over the elements. Thread 0 writes an element's shared
  // values and the continued fraction reads the coefficients every thread wrote: the barrier opening each iteration
  // keeps the next element from overwriting them while the previous one is still being computed.
  for (LongType j = blockIdx.x; j < zLen; j += gridDim.x) {
    __syncthreads();

    if (threadIdx.x == 0) {
      LongType aCoords[SD_MAX_RANK];
      LongType bCoords[SD_MAX_RANK];
      LongType xCoords[SD_MAX_RANK];
      LongType zCoords[SD_MAX_RANK];
      LongType aOffset, bOffset, xOffset;

      // the offsets come from in-range coordinates and each array's own strides (a view's may exceed its length)
      INDEX2COORDS(j, aRank, aShape, aCoords);
      COORDS2INDEX(aRank, aStride, aCoords, aOffset);
      INDEX2COORDS(j, bRank, bShape, bCoords);
      COORDS2INDEX(bRank, bStride, bCoords, bOffset);
      INDEX2COORDS(j, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      INDEX2COORDS(j, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);

      // helpers/cpu/betaInc.cpp's contract: every T widens to double once, the result narrows to T once
      aIn = static_cast<double>(*(reinterpret_cast<const T*>(va) + aOffset));
      bIn = static_cast<double>(*(reinterpret_cast<const T*>(vb) + bOffset));
      xIn = static_cast<double>(*(reinterpret_cast<const T*>(vx) + xOffset));
      // betaIncCore's branch: x <= (a + 1) / (a + b + 2) takes cf(a, b, x), otherwise the symmetry relation
      symmCond = xIn > (aIn + 1.0) / (aIn + bIn + 2.0);
      a = symmCond ? bIn : aIn;
      b = symmCond ? aIn : bIn;
      x = symmCond ? 1.0 - xIn : xIn;
    }
    __syncthreads();

    // t^{n-1} * (1 - t)^{n-1} is symmetric function with respect to x = 0.5
    if (aIn == bIn && xIn == 0.5) {
      if (threadIdx.x == 0) z[zOffset] = static_cast<T>(0.5);
      continue;
    }

    if (xIn == 0.0 || xIn == 1.0) {
      if (threadIdx.x == 0) z[zOffset] = static_cast<T>(xIn);
      continue;
    }

    // two coefficients for each iteration 1..maxIter of the continued fraction, whatever the block size; each is
    // CPU continuedFraction<double>'s val, in its order (i * (b - i) * x / ..., -(a + i) * (a + b + i) * x / ...)
    for (int i = threadIdx.x + 1; i <= maxIter; i += blockDim.x) {
      const double di = static_cast<double>(i);
      const double aPlus2i = a + static_cast<double>(2 * i);
      sharedMem[2 * i] = di * (b - di) * x / ((aPlus2i - 1.0) * aPlus2i);
      sharedMem[2 * i + 1] = -(a + di) * (a + b + di) * x / ((aPlus2i + 1.0) * aPlus2i);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
      // front from the element's own (un-swapped) a, b, x, as betaIncCore computes it: log(1 - (1 - x)) is not
      // log(x). sd_lgamma is the lgamma op's own leaf.
      const double gammaPart = math::sd_lgamma<double, double>(aIn) + math::sd_lgamma<double, double>(bIn) -
                               math::sd_lgamma<double, double>(aIn + bIn);
      const double front = math::sd_exp<double, double>(math::sd_log<double, double>(xIn) * aIn +
                                                        math::sd_log<double, double>(1.0 - xIn) * bIn - gammaPart);

      sharedMem[0] = 1.0 - (a + b) * x / (a + 1.0);
      sharedMem[1] = 1.0;

      const double core = front * continuedFractionCuda(a, b, x) / a;
      // symmetry relation: 1 - front * cf(b, a, 1 - x) / b
      z[zOffset] = static_cast<T>(symmCond ? 1.0 - core : core);
    }
  }
}
///////////////////////////////////////////////////////////////////
template <typename T>
static void betaIncForArrayCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                        const cudaStream_t* stream, const void* va, const LongType* aShapeInfo,
                                        const void* vb, const LongType* bShapeInfo, const void* vx,
                                        const LongType* xShapeInfo, void* vz, const LongType* zShapeInfo) {
  betaIncForArrayCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(va, aShapeInfo, vb, bShapeInfo, vx,
                                                                                 xShapeInfo, vz, zShapeInfo);
  sd::DebugHelper::checkGlobalErrorCode("betaInc  failed");

}

///////////////////////////////////////////////////////////////////
// overload betaInc for arrays, shapes of a, b and x must be the same !!!
void betaInc(LaunchContext* context, NDArray& a, NDArray& b, NDArray& x, NDArray& output) {
  // getBetaInc gives (blocks, threads per block, shared memory): a block per element, a thread per pair of
  // continued-fraction coefficients. The kernel strides over the elements, so the grid may be capped. The
  // coefficients are doubles whatever the output type.
  const LongType blocks = sd::math::sd_min<LongType>(output.lengthOf(), static_cast<LongType>(1) << 20);
  dim3 launchDims = getBetaInc(maxIter, blocks, static_cast<int>(sizeof(double)));

  const auto xType = x.dataType();

  NDArray::prepareSpecialUse({&output}, {&a, &b, &x});
  BUILD_SINGLE_SELECTOR(xType, betaIncForArrayCudaLauncher,
                        (launchDims.x, launchDims.y, launchDims.z, context->getCudaStream(), a.specialBuffer(),
                            a.specialShapeInfo(), b.specialBuffer(), b.specialShapeInfo(), x.specialBuffer(),
                            x.specialShapeInfo(), output.specialBuffer(), output.specialShapeInfo()),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({&output}, {&a, &b, &x});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
