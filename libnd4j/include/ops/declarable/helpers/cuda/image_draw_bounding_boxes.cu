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
//  @author sgazeos@gmail.com
//
#include <array/NDArray.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/MmulHelper.h>
#include <system/op_boilerplate.h>
#include <system/type_boilerplate.h>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

typedef NDArray ColorTable_t;
static NDArray DefaultColorTable(int depth, LaunchContext* context) {
  // std::vector<std::vector<float>> colorTable;
  const LongType kDefaultTableLength = 10;
  const LongType kDefaultChannelLength = 4;
  std::vector<sd::LongType> shape = {kDefaultTableLength, kDefaultChannelLength};
  std::vector<double> table =   {
      1,   1,   0,   1,  // yellow
      0,   0,   1,   1,  // 1: blue
      1,   0,   0,   1,  // 2: red
      0,   1,   0,   1,  // 3: lime
      0.5, 0,   0.5, 1,  // 4: purple
      0.5, 0.5, 0,   1,  // 5: olive
      0.5, 0,   0,   1,  // 6: maroon
      0,   0,   0.5, 1,  // 7: navy blue
      0,   1,   1,   1,  // 8: aqua
      1,   0,   1,   1   // 9: fuchsia
  };
  NDArray colorTable('c', shape,
                     table,
                     DOUBLE, context);

  if (depth == 1) {
    double one = 1.;
    colorTable.assign(one);  // all to white when black and white colors
  }
  return colorTable;
}

// The pixel index is trunc((extent - 1) * coordinate), so the multiply's precision decides the outcome: FLOAT
// coords must multiply in float (10f * 0.7f rounds to 7f; double gives 6.99999988 and truncates to 6). The
// multiply is taken in the DOUBLE_OR_FLOAT32 accumulator over the boxes' storage B
// (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cpu/image_draw_bounding_boxes.cpp takes: float for
// HALF, BFLOAT16 and FLOAT32 boxes, double for DOUBLE boxes.
template <typename T, typename B>
static SD_KERNEL void drawBoundingBoxesKernel(T const* images, const LongType* imagesShape, B const* boxes,
                                              const LongType* boxesShape, double const* colorTable,
                                              const LongType* colorTableShape, T* output,
                                              const LongType* outputShape,
                                              LongType batchSize, LongType width, LongType height, LongType channels,
                                              LongType boxSize, LongType numColors, LongType colorChannels) {
  using AccT = kernelspec::DoubleOrFloat32AccT<B>;
  for (auto batch = blockIdx.x; batch < (int)batchSize; batch += gridDim.x) {  // loop by batch
    for (auto boxIndex = 0; boxIndex < boxSize; ++boxIndex) {
      // a later box draws over an earlier one where they overlap, as on the CPU: the block's threads finish the
      // previous box first (batch and boxIndex are the same for all of them)
      __syncthreads();
      // a color per box, cycling through the table's rows (colors), as on the CPU
      auto colorIndex = boxIndex % numColors;
      LongType indices0[] = {batch, boxIndex, 0};
      LongType indices1[] = {batch, boxIndex, 1};
      LongType indices2[] = {batch, boxIndex, 2};
      LongType indices3[] = {batch, boxIndex, 3};

      LongType rowStartOffset, rowEndOffset, colStartOffset, colEndOffset;
      COORDS2INDEX(3, shape::stride(boxesShape), indices0, rowStartOffset);
      COORDS2INDEX(3, shape::stride(boxesShape), indices2, rowEndOffset);
      COORDS2INDEX(3,shape::stride(boxesShape), indices1, colStartOffset);
      COORDS2INDEX(3, shape::stride(boxesShape), indices3, colEndOffset);

      const LongType rowStart = static_cast<LongType>(static_cast<AccT>(height - 1) * static_cast<AccT>(boxes[rowStartOffset]));
      auto rowStartBound = math::sd_max(LongType(0), rowStart);
      const LongType rowEnd = static_cast<LongType>(static_cast<AccT>(height - 1) * static_cast<AccT>(boxes[rowEndOffset]));
      auto rowEndBound = math::sd_min(LongType(height - 1), rowEnd);
      const LongType colStart = static_cast<LongType>(static_cast<AccT>(width - 1) * static_cast<AccT>(boxes[colStartOffset]));
      auto colStartBound = math::sd_max(LongType(0), colStart);
      const LongType colEnd = static_cast<LongType>(static_cast<AccT>(width - 1) * static_cast<AccT>(boxes[colEndOffset]));
      auto colEndBound = math::sd_min(LongType(width - 1), colEnd);

      if (rowStart > rowEnd || colStart > colEnd) {
        continue;
      }
      if (rowStart >= height || rowEnd < 0 || colStart >= width || colEnd < 0) {
        continue;
      }

      // Draw upper line
      if (rowStart >= 0) {
        for (auto j = colStartBound + threadIdx.x; j <= colEndBound; j += blockDim.x)
          for (auto c = 0; c < channels; c++) {
            LongType zPos[] = {batch, rowStart, j, c};
            LongType cPos[] = {colorIndex, c};
            LongType cIndex, zIndex;
            COORDS2INDEX(2, shape::stride(colorTableShape), cPos, cIndex);
            COORDS2INDEX(4, shape::stride(outputShape), zPos, zIndex);
            output[zIndex] = c < colorChannels ? (T)colorTable[cIndex] : T(1.f);
          }
      }
      // Draw bottom line.
      if (rowEnd < height) {
        for (auto j = colStartBound + threadIdx.x; j <= colEndBound; j += blockDim.x)
          for (auto c = 0; c < channels; c++) {
            LongType zPos[] = {batch, rowEnd, j, c};
            LongType cPos[] = {colorIndex, c};
            LongType cIndex, zIndex;
            COORDS2INDEX(2, shape::stride(colorTableShape), cPos, cIndex);
            COORDS2INDEX(4, shape::stride(outputShape), zPos, zIndex);
            output[zIndex] = c < colorChannels ? (T)colorTable[cIndex] : T(1.f);
          }
      }

      // Draw left line.
      if (colStart >= 0) {
        for (auto i = rowStartBound + threadIdx.x; i <= rowEndBound; i += blockDim.x)
          for (auto c = 0; c < channels; c++) {
            LongType zPos[] = {batch, i, colStart, c};
            LongType cPos[] = {colorIndex, c};
            LongType cIndex, zIndex;
            COORDS2INDEX(2, shape::stride(colorTableShape), cPos, cIndex);
            COORDS2INDEX(4, shape::stride(outputShape), zPos, zIndex);
            output[zIndex] = c < colorChannels ? (T)colorTable[cIndex] : T(1.f);
          }
      }
      // Draw right line.
      if (colEnd < width) {
        for (auto i = rowStartBound + threadIdx.x; i <= rowEndBound; i += blockDim.x)
          for (auto c = 0; c < channels; c++) {
            LongType zPos[] = {batch, i, colEnd, c};
            LongType cPos[] = {colorIndex, c};
            LongType cIndex, zIndex;
            COORDS2INDEX(2, shape::stride(colorTableShape), cPos, cIndex);
            COORDS2INDEX(4, shape::stride(outputShape), zPos, zIndex);
            output[zIndex] = c < colorChannels ? (T)colorTable[cIndex] : T(1.f);
          }
      }
    }
  }
}

template <typename T, typename B>
void drawBoundingBoxesH(LaunchContext* context, NDArray * images, NDArray * boxes, NDArray * colors,
                        NDArray* output) {
  auto batchSize = images->sizeAt(0);
  auto height = images->sizeAt(1);
  auto width = images->sizeAt(2);
  auto channels = images->sizeAt(3);
  auto stream = context->getCudaStream();
  auto boxSize = boxes->sizeAt(1);
  NDArray colorsTable = DefaultColorTable(channels, context);
  if ((colors != nullptr && colors->lengthOf() > 0)) {
    colorsTable = *colors;
  }

  // the arrays' own buffers from their offsets (a view's data starts past its buffer's start)
  auto imagesBuf = reinterpret_cast<T const*>(images->specialBuffer());
  // The boxes are read in their own storage B. The color table is consumed at double by the kernel, so any
  // input dtype is accepted and converted here rather than being restricted to float.
  // The conversion must produce a REAL double buffer -- reinterpreting a FLOAT32
  // buffer as double* would read garbage -- so asT() materialises it when needed,
  // and an already-DOUBLE input is used in place.
  const bool ownsColorsD = colorsTable.dataType() != DOUBLE;
  NDArray* colorsTableD = ownsColorsD ? colorsTable.asT(DOUBLE) : &colorsTable;
  auto boxesBuf = reinterpret_cast<B const*>(boxes->specialBuffer());
  auto colorsTableBuf = reinterpret_cast<double const*>(colorsTableD->specialBuffer());
  auto outputBuf = reinterpret_cast<T*>(output->specialBuffer());
  dim3 launchDims = getLaunchDims("draw_bounding_boxes");
  drawBoundingBoxesKernel<T, B><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      imagesBuf, images->specialShapeInfo(), boxesBuf, boxes->specialShapeInfo(), colorsTableBuf,
      colorsTableD->specialShapeInfo(), outputBuf, output->specialShapeInfo(), batchSize, width, height, channels,
      boxSize, colorsTableD->sizeAt(0), colorsTableD->sizeAt(1));
  // A conversion temporary's device buffer belongs to the kernel, so it retires on the launch
  // stream behind the kernel that reads it, without a synchronization. An already-DOUBLE input
  // is used in place and frees nothing.
  if (ownsColorsD) MmulHelper::deleteTemporary(colorsTableD);
}

void drawBoundingBoxesFunctor(LaunchContext* context, NDArray* images, NDArray* boxes, NDArray* colors,
                              NDArray* output) {
  // images - batch of 3D images with BW (last dim = 1), RGB (last dim = 3) or RGBA (last dim = 4) channel set
  // boxes - batch of 2D bounds with last dim (y_start, x_start, y_end, x_end) to compute i and j as
  // floor((height - 1 ) * y_start) => rowStart, floor((height - 1) * y_end) => rowEnd
  // floor((width - 1 ) * x_start) => colStart, floor((width - 1) * x_end) => colEnd
  // height = images->sizeAt(1), width = images->sizeAt(2)
  // colors - colors for each box given
  // set up color for each box as frame
  NDArray::prepareSpecialUse({output}, {images, boxes, colors});
  output->assign(images);
  BUILD_DOUBLE_SELECTOR(output->dataType(), boxes->dataType(), drawBoundingBoxesH,
                        (context, images, boxes, colors, output), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {images, boxes, colors});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
