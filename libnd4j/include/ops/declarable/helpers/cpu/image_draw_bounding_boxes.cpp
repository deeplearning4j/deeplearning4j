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
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <system/type_boilerplate.h>

#include <algorithm>
#include <array>
#include <type_traits>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void dbbRunSpinOrParallel_(sd::LongType batchSize, sd::LongType totalWork, Fn&& fn) {
  if (batchSize <= 0) return;
  if (batchSize <= 1 || totalWork <= 8192) {
    fn(0, batchSize);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalWork <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(batchSize, static_cast<sd::LongType>(cap)));
    if (workers > 1) {
      SpinCtx ctx{&fn, batchSize, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(batchSize, static_cast<sd::LongType>(cap)));
    if (workers > 1) {
      SpinCtx ctx{&fn, batchSize, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(work, 0, batchSize, 1, std::min<sd::LongType>(batchSize, physMax));
}
}  // namespace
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
  const B* boxBuf = boxes->bufferAsT<B>();
  const sd::LongType s0 = boxes->strideAt(0);
  const sd::LongType s1 = boxes->strideAt(1);
  const sd::LongType s2 = boxes->strideAt(2);
  const AccT hScale = static_cast<AccT>(height - 1);
  const AccT wScale = static_cast<AccT>(width - 1);
  for (sd::LongType batch = 0; batch < batches; ++batch) {
    const B* batchPtr = boxBuf + batch * s0;
    for (sd::LongType boxIndex = 0; boxIndex < numBoxes; ++boxIndex) {
      const B* bPtr = batchPtr + boxIndex * s1;
      sd::LongType* box = pixels->data() + (batch * numBoxes + boxIndex) * 4;
      box[0] = static_cast<sd::LongType>(hScale * static_cast<AccT>(bPtr[0]));
      box[1] = static_cast<sd::LongType>(wScale * static_cast<AccT>(bPtr[s2]));
      box[2] = static_cast<sd::LongType>(hScale * static_cast<AccT>(bPtr[2 * s2]));
      box[3] = static_cast<sd::LongType>(wScale * static_cast<AccT>(bPtr[3 * s2]));
    }
  }
}

template <typename T>
static void drawBoundingBoxesTyped_(NDArray* output, sd::LongType batchSize, sd::LongType height, sd::LongType width,
                                    sd::LongType channels, sd::LongType numBoxes, const ColorTable_t& colorTable,
                                    const std::vector<sd::LongType>& boxPixels) {
  T* outBuf = output->bufferAsT<T>();
  const sd::LongType outS0 = output->strideAt(0);
  const sd::LongType outS1 = output->strideAt(1);
  const sd::LongType outS2 = output->strideAt(2);
  const sd::LongType outS3 = output->strideAt(3);
  const size_t numColors = colorTable.size();
  const sd::LongType* boxPixelsPtr = boxPixels.data();

  // Pre-cast color table entries once into storage type T (array<T,4> avoids std::vector<bool> specialization).
  std::vector<std::array<T, 4>> colorsT(numColors);
  for (size_t i = 0; i < numColors; ++i) {
    for (size_t c = 0; c < 4; ++c) {
      colorsT[i][c] = static_cast<T>(colorTable[i][c]);
    }
  }
  const std::array<T, 4>* colorsTPtr = colorsT.data();
  const sd::LongType estWork = batchSize * numBoxes * (height + width) * channels * 2;

  dbbRunSpinOrParallel_(batchSize, estWork, [=](sd::LongType start, sd::LongType stop) {
    for (sd::LongType batch = start; batch < stop; ++batch) {
      T* batchOut = outBuf + batch * outS0;
      for (sd::LongType boxIndex = 0; boxIndex < numBoxes; ++boxIndex) {
        const size_t colorIndex = static_cast<size_t>(boxIndex) % numColors;
        const T* color = colorsTPtr[colorIndex].data();
        const sd::LongType* boxPixel = boxPixelsPtr + (batch * numBoxes + boxIndex) * 4;
        const sd::LongType rowStart = boxPixel[0];
        const sd::LongType rowStartBound = sd::math::sd_max(sd::LongType(0), rowStart);
        const sd::LongType rowEnd = boxPixel[2];
        const sd::LongType rowEndBound = sd::math::sd_min(sd::LongType(height - 1), rowEnd);
        const sd::LongType colStart = boxPixel[1];
        const sd::LongType colStartBound = sd::math::sd_max(sd::LongType(0), colStart);
        const sd::LongType colEnd = boxPixel[3];
        const sd::LongType colEndBound = sd::math::sd_min(sd::LongType(width - 1), colEnd);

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
          T* rowPtr = batchOut + rowStart * outS1;
          for (sd::LongType j = colStartBound; j <= colEndBound; ++j) {
            T* px = rowPtr + j * outS2;
            for (sd::LongType c = 0; c < channels; ++c) px[c * outS3] = color[c];
          }
        }
        // Draw bottom line
        if (rowEnd < height) {
          T* rowPtr = batchOut + rowEnd * outS1;
          for (sd::LongType j = colStartBound; j <= colEndBound; ++j) {
            T* px = rowPtr + j * outS2;
            for (sd::LongType c = 0; c < channels; ++c) px[c * outS3] = color[c];
          }
        }
        // Draw left line
        if (colStart >= 0) {
          T* colBase = batchOut + colStart * outS2;
          for (sd::LongType i = rowStartBound; i <= rowEndBound; ++i) {
            T* px = colBase + i * outS1;
            for (sd::LongType c = 0; c < channels; ++c) px[c * outS3] = color[c];
          }
        }
        // Draw right line
        if (colEnd < width) {
          T* colBase = batchOut + colEnd * outS2;
          for (sd::LongType i = rowStartBound; i <= rowEndBound; ++i) {
            T* px = colBase + i * outS1;
            for (sd::LongType c = 0; c < channels; ++c) px[c * outS3] = color[c];
          }
        }
      }
    }
  });
}

void drawBoundingBoxesFunctor(sd::LaunchContext* context, NDArray* images, NDArray* boxes, NDArray* colors,
                              NDArray* output) {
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
        colorValue[j] = j < colors->sizeAt(1) ? colors->e<double>(i, j) : 1.0;
      }
      colorTable.emplace_back(colorValue);
    }
  }
  if (colorTable.empty()) colorTable = DefaultColorTable(channels);
  std::vector<sd::LongType> boxPixels;
  BUILD_SINGLE_SELECTOR(boxes->dataType(), boxPixelIndices_, (boxes, height, width, &boxPixels), SD_FLOAT_TYPES);
  const sd::LongType numBoxes = boxes->sizeAt(1);
  BUILD_SINGLE_SELECTOR(output->dataType(), drawBoundingBoxesTyped_,
                        (output, batchSize, height, width, channels, numBoxes, colorTable, boxPixels),
                        SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
