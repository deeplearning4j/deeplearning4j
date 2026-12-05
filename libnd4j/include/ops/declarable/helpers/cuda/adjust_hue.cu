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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <execution/cuda/LaunchDims.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/adjust_hue.h>
#include <types/saturating_cast.h>

#include <type_traits>

#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
// Hue rotation is scale-invariant (see helpers/cpu/adjust_hue.cpp): ComputeT is T itself for
// floating storage and float for integer/bool storage, and the result is stored back through the
// framework's shared saturating float->int rule (sd::sd_cast, types/saturating_cast.h).
template <typename T, typename ComputeT>
static void SD_KERNEL adjustHueCuda(const void* vx, const LongType* xShapeInfo, const LongType* xTadOffsets,
                                    void* vz, const LongType* zShapeInfo, const LongType* zTadOffsets,
                                    const LongType numOfTads, const ComputeT delta, const LongType dimC) {
  const T* x = reinterpret_cast<const T*>(vx);
  T* z = reinterpret_cast<T*>(vz);

  __shared__ int rank;
  __shared__ LongType xDimCstride, zDimCstride;

  if (threadIdx.x == 0) {
    rank = shape::rank(xShapeInfo);
    xDimCstride = shape::stride(xShapeInfo)[dimC];
    zDimCstride = shape::stride(zShapeInfo)[dimC];
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (LongType i = tid; i < numOfTads; i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const T* xTad = x + xTadOffsets[i];
    T* zTad = z + zTadOffsets[i];

    ComputeT h, s, v;

    rgbToHsv<ComputeT>(static_cast<ComputeT>(xTad[0]), static_cast<ComputeT>(xTad[xDimCstride]),
                       static_cast<ComputeT>(xTad[2 * xDimCstride]), h, s, v);

    h += delta;
    if (h > ComputeT(1))
      h -= ComputeT(1);
    else if (h < ComputeT(0))
      h += ComputeT(1);

    ComputeT r, g, b;
    hsvToRgb<ComputeT>(h, s, v, r, g, b);
    zTad[0] = sd::sd_cast<ComputeT, T>(r);
    zTad[zDimCstride] = sd::sd_cast<ComputeT, T>(g);
    zTad[2 * zDimCstride] = sd::sd_cast<ComputeT, T>(b);
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static SD_HOST void adjustHueCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                          const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                          const LongType* xTadOffsets, void* vz, const LongType* zShapeInfo,
                                          const LongType* zTadOffsets, const LongType numOfTads,
                                          NDArray* deltaScalarArr, const LongType dimC) {
  using ComputeT = typename std::conditional<std::is_integral<T>::value, float, T>::type;
  const ComputeT delta = deltaScalarArr->e<ComputeT>(0);
  adjustHueCuda<T, ComputeT><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
      vx, xShapeInfo, xTadOffsets, vz, zShapeInfo, zTadOffsets, numOfTads, delta, dimC);
  sd::DebugHelper::checkGlobalErrorCode("sadjustHue  failed");

}

////////////////////////////////////////////////////////////////////////
void adjustHue(LaunchContext* context, NDArray* input, NDArray* deltaScalarArr, NDArray* output,
               const LongType dimC) {
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), {dimC});
  auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), {dimC});

  const LongType numOfTads = packX->numberOfTads();

  dim3 adjustDims = getAdjustDims(numOfTads);

  NDArray::prepareSpecialUse({output}, {input, deltaScalarArr});
  BUILD_SINGLE_SELECTOR(input->dataType(), adjustHueCudaLauncher,
                        (adjustDims.x, adjustDims.y, adjustDims.z, context->getCudaStream(), input->specialBuffer(),
                         input->specialShapeInfo(), packX->platformOffsets(), output->specialBuffer(),
                         output->specialShapeInfo(), packZ->platformOffsets(), numOfTads, deltaScalarArr, dimC),
                        SD_COMMON_TYPES);
  NDArray::registerSpecialUse({output}, {input, deltaScalarArr});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
