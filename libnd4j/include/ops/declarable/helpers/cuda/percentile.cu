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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 17.05.2018
// @author raver119@gmail.com
//
#include <array/NDArrayFactory.h>
#include <array/ResultSet.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/helpers/percentile.h>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

template <typename X>
static SD_KERNEL void percentileKernel(void* vx, const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                                       const LongType numTads, const LongType tadLength, void* vz,
                                       const LongType* zShapeInfo, const LongType zLength,
                                       const LongType position) {
  const auto x = reinterpret_cast<X*>(vx);
  auto z = reinterpret_cast<X*>(vz);

  __shared__ LongType xRank, zRank;
  __shared__ const LongType* xShape;
  __shared__ const LongType* xStride;
  __shared__ const LongType* zShape;
  __shared__ const LongType* zStride;

  if (threadIdx.x == 0) {
    xRank = shape::rank(xTadShapeInfo);
    zRank = shape::rank(zShapeInfo);
    xShape = shape::shapeOf(xTadShapeInfo);
    xStride = shape::stride(xTadShapeInfo);
    zShape = shape::shapeOf(zShapeInfo);
    zStride = shape::stride(zShapeInfo);
  }
  __syncthreads();

  // a TAD's element k through the TAD's own shape and strides (a TAD of a C-ordered copy is strided unless it spans
  // the trailing dimensions)
  auto elementOffset = [&](LongType k) {
    LongType coords[SD_MAX_RANK];
    LongType offset;
    INDEX2COORDS(k, xRank, xShape, coords);
    COORDS2INDEX(xRank, xStride, coords, offset);
    return offset;
  };

  for (LongType t = blockIdx.x; t < numTads; t += gridDim.x) {
    auto tad = x + xTadOffsets[t];

    // Sort TAD using odd-even transposition sort
    for (LongType m = 0; m < tadLength; ++m) {
      for (LongType tid = threadIdx.x; tid < tadLength; tid += blockDim.x) {
        const auto top = (m % 2 == 0) ? 2 * tid + 1 : 2 * tid + 2;
        if (top < tadLength) {
          const LongType below = elementOffset(top - 1);
          const LongType above = elementOffset(top);
          if (tad[below] > tad[above]) {
            // Swap values
            X temp = tad[below];
            tad[below] = tad[above];
            tad[above] = temp;
          }
        }
      }
      __syncthreads();
    }

    // Save the final value to the output: element t of z, through its coordinates
    if (threadIdx.x == 0) {
      const auto value = tad[elementOffset(position)];
      LongType zCoords[SD_MAX_RANK];
      LongType zOffset;
      INDEX2COORDS(t, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);
      z[zOffset] = value;
    }
    __syncthreads();
  }
}


template <typename T>
static void _percentile(LaunchContext* context, NDArray& input, NDArray& output, std::vector<LongType>& axis,
                        const float q, const int interpolation) {
  const int inputRank = input.rankOf();

  if (axis.empty())
    for (int i = 0; i < inputRank; ++i) axis.push_back(i);
  else
    shape::checkDimensions(inputRank, &axis);

  auto tempArray = input.dup();
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(tempArray->shapeInfo(), &axis);

  auto tadLength = shape::length(packX->primaryShapeInfo());

  const float fraction = 1.f - q / 100.;
  LongType position = 0;

  switch (interpolation) {
    case 0:  // lower
      position = sd::sd_cast<T, LongType>(math::sd_ceil<float, T>((tadLength - 1) * fraction));
      break;
    case 1:  // higher
      position = sd::sd_cast<T, LongType>(math::sd_floor<float, T>((tadLength - 1) * fraction));
      break;
    case 2:  // nearest
      position = sd::sd_cast<T, LongType>(math::sd_round<float, T>((tadLength - 1) * fraction));
      break;
  }
  position = tadLength - position - 1;

  dim3 launchDims = getLaunchDims("percentile");
  percentileKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
      tempArray->specialBuffer(), packX->platformShapeInfo(), packX->platformOffsets(), packX->numberOfTads(), tadLength,
      output.specialBuffer(), output.specialShapeInfo(), output.lengthOf(), position);

  DebugHelper::checkErrorCode(context->getCudaStream(), "percentile");

  delete tempArray;
}

void percentile(LaunchContext* context, NDArray& input, NDArray& output, std::vector<LongType>& axises,
                const float q, const int interpolation) {
  NDArray::prepareSpecialUse({&output}, {&input});

  BUILD_SINGLE_SELECTOR(input.dataType(), _percentile, (context, input, output, axises, q, interpolation),
                        SD_COMMON_TYPES);

  NDArray::registerSpecialUse({&output}, {&input});
}

BUILD_SINGLE_TEMPLATE( void _percentile,
                      (sd::LaunchContext * context, NDArray& input, NDArray& output, std::vector<sd::LongType>& axises,
                       const float q, const int interpolation),
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
