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
/* Copyright 2016 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

//
//  @author sgazeos@gmail.com
//
#include <array/NDArray.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <system/op_boilerplate.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {
// Colors and box coordinates are carried at double precision, not float. They are
// plain metadata read once per box (four coordinates, at most four channels), so
// there is no throughput argument for narrowing them, and float loses the input's
// own precision whenever the caller supplies DOUBLE -- which the op must accept.
typedef std::vector<std::vector<double>> ColorTable_t;
static ColorTable_t DefaultColorTable(int depth) {
  std::vector<std::vector<double>> colorTable;
  colorTable.emplace_back(std::vector<double>({1, 1, 0, 1}));      // 0: yellow
  colorTable.emplace_back(std::vector<double>({0, 0, 1, 1}));      // 1: blue
  colorTable.emplace_back(std::vector<double>({1, 0, 0, 1}));      // 2: red
  colorTable.emplace_back(std::vector<double>({0, 1, 0, 1}));      // 3: lime
  colorTable.emplace_back(std::vector<double>({0.5, 0, 0.5, 1}));  // 4: purple
  colorTable.emplace_back(std::vector<double>({0.5, 0.5, 0, 1}));  // 5: olive
  colorTable.emplace_back(std::vector<double>({0.5, 0, 0, 1}));    // 6: maroon
  colorTable.emplace_back(std::vector<double>({0, 0, 0.5, 1}));    // 7: navy blue
  colorTable.emplace_back(std::vector<double>({0, 1, 1, 1}));      // 8: aqua
  colorTable.emplace_back(std::vector<double>({1, 0, 1, 1}));      // 9: fuchsia

  if (depth == 1) {
    for (size_t i = 0; i < colorTable.size(); i++) {
      colorTable[i][0] = 1;
    }
  }
  return colorTable;
}

// The pixel index is trunc((extent - 1) * coordinate), so the multiply's precision decides the outcome: FLOAT
// coords must multiply in float (10f * 0.7f rounds to 7f; widening to double gives 6.99999988 and truncates to
// 6). The multiply is taken in the DOUBLE_OR_FLOAT32 accumulator over the boxes' storage B
// (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cuda/image_draw_bounding_boxes.cu takes: float for
// HALF, BFLOAT16 and FLOAT32 boxes, double for DOUBLE boxes. Each box is stored as (rowStart, colStart, rowEnd,
// colEnd), from its (y_start, x_start, y_end, x_end).
template <typename B>
static void boxPixelIndices_(NDArray* boxes, sd::LongType height, sd::LongType width,
                             std::vector<sd::LongType>* pixels) {
  using AccT = kernelspec::DoubleOrFloat32AccT<B>;
  const sd::LongType batches = boxes->sizeAt(0);
  const sd::LongType numBoxes = boxes->sizeAt(1);
  pixels->resize(static_cast<size_t>(batches * numBoxes * 4));
  for (sd::LongType batch = 0; batch < batches; ++batch) {
    for (sd::LongType boxIndex = 0; boxIndex < numBoxes; ++boxIndex) {
      sd::LongType* box = pixels->data() + (batch * numBoxes + boxIndex) * 4;
      box[0] = static_cast<sd::LongType>(static_cast<AccT>(height - 1) *
                                         static_cast<AccT>(boxes->e<B>(batch, boxIndex, 0)));
      box[1] = static_cast<sd::LongType>(static_cast<AccT>(width - 1) *
                                         static_cast<AccT>(boxes->e<B>(batch, boxIndex, 1)));
      box[2] = static_cast<sd::LongType>(static_cast<AccT>(height - 1) *
                                         static_cast<AccT>(boxes->e<B>(batch, boxIndex, 2)));
      box[3] = static_cast<sd::LongType>(static_cast<AccT>(width - 1) *
                                         static_cast<AccT>(boxes->e<B>(batch, boxIndex, 3)));
    }
  }
}

void drawBoundingBoxesFunctor(sd::LaunchContext* context, NDArray* images, NDArray* boxes, NDArray* colors,
                              NDArray* output) {
  // images - batch of 3D images with BW (last dim = 1), RGB (last dim = 3) or RGBA (last dim = 4) channel set
  // boxes - batch of 2D bounds with last dim (y_start, x_start, y_end, x_end) to compute i and j as
  // floor((height - 1 ) * y_start) => rowStart, floor((height - 1) * y_end) => rowEnd
  // floor((width - 1 ) * x_start) => colStart, floor((width - 1) * x_end) => colEnd
  // height = images->sizeAt(1), width = images->sizeAt(2)
  // colors - colors for each box given
  // set up color for each box as frame
  auto batchSize = images->sizeAt(0);
  auto height = images->sizeAt(1);
  auto width = images->sizeAt(2);
  auto channels = images->sizeAt(3);

  output->assign(images);  // fill up all output with input images, then fill up boxes
  ColorTable_t colorTable;
  if (colors) {
    for (auto i = 0; i < colors->sizeAt(0); i++) {
      std::vector<double> colorValue(4);
      for (auto j = 0; j < 4; j++) {
        // e<T>() converts from the array's real dtype (templatedGet), unlike t<T>()
        // which reinterprets the buffer with T and throws when T != the array dtype.
        // That conversion is what lets this accept DOUBLE color tables as-is.
        colorValue[j] = j < colors->sizeAt(1) ? colors->e<double>(i, j) : 1.0;
      }
      colorTable.emplace_back(colorValue);
    }
  }
  if (colorTable.empty()) colorTable = DefaultColorTable(channels);
  std::vector<sd::LongType> boxPixels;
  BUILD_SINGLE_SELECTOR(boxes->dataType(), boxPixelIndices_, (boxes, height, width, &boxPixels), SD_FLOAT_TYPES);
  auto func = PRAGMA_THREADS_FOR {
    for (auto batch = start; batch < stop; ++batch) {  // loop by batch
      const sd::LongType numBoxes = boxes->sizeAt(1);
      for (auto boxIndex = 0; boxIndex < numBoxes; ++boxIndex) {
        auto colorIndex = boxIndex % colorTable.size();
        // (rowStart, colStart, rowEnd, colEnd) of this box, from boxPixelIndices_
        const sd::LongType* boxPixel = boxPixels.data() + (batch * numBoxes + boxIndex) * 4;
        const sd::LongType rowStart = boxPixel[0];
        auto rowStartBound = sd::math::sd_max(sd::LongType(0), rowStart);
        const sd::LongType rowEnd = boxPixel[2];
        auto rowEndBound = sd::math::sd_min(sd::LongType(height - 1), rowEnd);
        const sd::LongType colStart = boxPixel[1];
        auto colStartBound = sd::math::sd_max(sd::LongType(0), colStart);
        const sd::LongType colEnd = boxPixel[3];
        auto colEndBound = sd::math::sd_min(sd::LongType(width - 1), colEnd);

        if (rowStart > rowEnd || colStart > colEnd) {
          sd_debug(
              "helpers::drawBoundingBoxesFunctor: Bounding box (%lld, %lld, %lld, %lld) is inverted "
              "and will not be drawn\n",
              rowStart, colStart, rowEnd, colEnd);
          continue;
        }
        if (rowStart >= height || rowEnd < 0 || colStart >= width || colEnd < 0) {
          sd_debug(
              "helpers::drawBoundingBoxesFunctor: Bounding box (%lld, %lld, %lld, %lld) is completely "
              "outside the image and not be drawn\n ",
              rowStart, colStart, rowEnd, colEnd);
          continue;
        }

        // Draw upper line
        if (rowStart >= 0) {
          for (auto j = colStartBound; j <= colEndBound; ++j)
            for (auto c = 0; c < channels; c++) {
              output->p(batch, rowStart, j, c, colorTable[colorIndex][c]);
            }
        }
        // Draw bottom line.
        if (rowEnd < height) {
          for (auto j = colStartBound; j <= colEndBound; ++j)
            for (auto c = 0; c < channels; c++) {
              output->p(batch, rowEnd, j, c, colorTable[colorIndex][c]);
            }
        }

        // Draw left line.
        if (colStart >= 0) {
          for (auto i = rowStartBound; i <= rowEndBound; ++i)
            for (auto c = 0; c < channels; c++) {
              output->p(batch, i, colStart, c, colorTable[colorIndex][c]);
            }
        }
        // Draw right line.
        if (colEnd < width) {
          for (auto i = rowStartBound; i <= rowEndBound; ++i)
            for (auto c = 0; c < channels; c++) {
              output->p(batch, i, colEnd, c, colorTable[colorIndex][c]);
            }
        }
      }
    }
  };
  samediff::Threads::parallel_tad(func, 0, batchSize);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
