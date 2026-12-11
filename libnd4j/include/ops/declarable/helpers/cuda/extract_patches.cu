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
//  @author sgazeos@gmail.com
//
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>

#include <ops/declarable/helpers/axis.h>
#include <execution/Threads.h>

#include <array>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// extract patches kernel
//      - theSame - SAME or VALID - output format
//      - batchCount - batches - the first dimension of input
//      - sizeRow, sizeCol - rows and cols sizes for batch
//      - rowDim, colDim - rows and cols dimensions for input patches
//      - outRowDim, outColDim - rows and cols dimensions for output patches
//      - strideRow, strideCol - step between input elements with patches
//      - rateRow, rateCol - counts for input patches
//      - rowCast, colCast - shifts for output placement (1 or 0)
//      - lastDim - last dimension of input/output
//      - input - input tensor buffer
//      - patchShape - input patch TAD shape
//      - inputOffsets - input TAD offsets
//      - output - output tensor buffer
//      - outTadShape - output TAD shape
//      - outputOffsets - output TAD offsets
//
template <typename T>
static SD_KERNEL void globalExtractPatchesKernel(bool theSame, LongType batchCount,
                                                 LongType sizeRow, LongType sizeCol, LongType rowDim,
                                                 LongType colDim, LongType outRowDim,
                                                 LongType outColDim, LongType strideRow,
                                                 LongType strideCol,
                                                 LongType rateRow, LongType rateCol,
                                                 LongType rowCast,
                                                 LongType colCast, LongType lastDim,
                                                 const T* input,
                                                 const LongType* patchShape,
                                                 const LongType* inputOffsets,
                                                 T* output,
                                                 const LongType* outTadShape,
                                                 const LongType* outputOffsets) {
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const LongType totalPatches = batchCount * outRowDim * outColDim;
  const LongType spatialCount = outRowDim * outColDim;

  for (LongType idx = tid; idx < totalPatches; idx += step) {
    const LongType batch = idx / spatialCount;
    const LongType rem = idx % spatialCount;
    const LongType i = rem / outColDim;
    const LongType j = rem % outColDim;

    const T* patch = input + inputOffsets[batch];
    T* outMatrix = output + outputOffsets[batch];

    LongType pos = 0;
    const LongType rowStart = i * strideRow - (theSame ? rowCast : 0);
    const LongType colStart = j * strideCol - (theSame ? colCast : 0);
    LongType rowEnd = rowStart + sizeRow * rateRow;
    LongType colEnd = colStart + sizeCol * rateCol;
    if (!theSame) {
      rowEnd = math::sd_min<LongType>(rowEnd, rowDim);
      colEnd = math::sd_min<LongType>(colEnd, colDim);
    }
    for (LongType row = rowStart; row < rowEnd; row += rateRow) {
      for (LongType col = colStart; col < colEnd; col += rateCol) {
        const bool setUp = (theSame && row >= 0 && col >= 0 && row < rowDim && col < colDim) || (!theSame);
        for (LongType pixel = 0; pixel < lastDim; pixel++) {
          LongType zPos[] = {i, j, pos};
          LongType zOffset;
          COORDS2INDEX(shape::rank(outTadShape), shape::stride(outTadShape), zPos, zOffset);
          if (setUp) {
            LongType xPos[] = {row, col, pixel};
            LongType xOffset;
            COORDS2INDEX(shape::rank(patchShape), shape::stride(patchShape), xPos, xOffset);
            outMatrix[zOffset] = patch[xOffset];
          } else {
            outMatrix[zOffset] = static_cast<T>(0);
          }
          pos++;
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void _extractPatches(LaunchContext* context, NDArray* images, NDArray* output, int sizeRow, int sizeCol,
                            int strideRow, int strideCol, int rateRow, int rateCol, bool theSame) {
  std::vector<LongType> restDims({1, 2, 3});
  auto inputTad = ConstantTadHelper::getInstance().tadForDimensions(images->shapeInfo(), &restDims);
  auto outputTad = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), &restDims);

  const LongType batchCount = images->sizeAt(0);
  const LongType rowDim = images->sizeAt(1);
  const LongType colDim = images->sizeAt(2);
  const LongType lastDim = images->sizeAt(3);
  const LongType outRowDim = output->sizeAt(1);
  const LongType outColDim = output->sizeAt(2);
  // SAME's leading pad (TF's extract_image_patches / conv SAME), as the CPU helper computes it: the total
  // pad that makes the shape function's ceil(in / stride) windows fit, smaller half first.
  const LongType ksizeRowsEffective = sizeRow + (sizeRow - 1) * (rateRow - 1);
  const LongType ksizeColsEffective = sizeCol + (sizeCol - 1) * (rateCol - 1);
  const LongType rowCast =
      math::sd_max<LongType>(0, (outRowDim - 1) * strideRow + ksizeRowsEffective - rowDim) / 2;
  const LongType colCast =
      math::sd_max<LongType>(0, (outColDim - 1) * strideCol + ksizeColsEffective - colDim) / 2;

  const LongType totalPatches = batchCount * outRowDim * outColDim;
  if (totalPatches <= 0 || lastDim <= 0) return;

  NDArray::prepareSpecialUse({output}, {images});

  const dim3 launchDims = getLaunchDims("extract_patches");
  const unsigned int block = launchDims.y > 0 ? launchDims.y : 128u;
  const LongType neededBlocks = (totalPatches + static_cast<LongType>(block) - 1) / static_cast<LongType>(block);
  const unsigned int maxGrid = launchDims.x > 0 ? launchDims.x : 256u;
  const unsigned int grid = static_cast<unsigned int>(math::sd_min<LongType>(neededBlocks, maxGrid));

  auto* stream = context->getCudaStream();
  globalExtractPatchesKernel<T><<<grid, block, 0, *stream>>>(
      theSame, batchCount, sizeRow, sizeCol, rowDim, colDim, outRowDim, outColDim,
      strideRow, strideCol, rateRow, rateCol, rowCast, colCast, lastDim,
      reinterpret_cast<const T*>(images->specialBuffer()), inputTad->specialShapeInfo(), inputTad->specialOffsets(),
      reinterpret_cast<T*>(output->specialBuffer()), outputTad->specialShapeInfo(), outputTad->specialOffsets());

  DebugHelper::checkErrorCode(stream, "globalExtractPatchesKernel failed");
  NDArray::registerSpecialUse({output}, {images});
}
BUILD_SINGLE_TEMPLATE( void _extractPatches,
                      (sd::LaunchContext * context, NDArray* input, NDArray* output, int sizeRow, int sizeCol,
                          int stradeRow, int stradeCol, int rateRow, int rateCol, bool theSame),
                      SD_COMMON_TYPES);

void extractPatches(LaunchContext* context, NDArray* images, NDArray* output, int sizeRow, int sizeCol,
                    int stradeRow, int stradeCol, int rateRow, int rateCol, bool theSame) {
  auto xType = images->dataType();

  BUILD_SINGLE_SELECTOR(xType, _extractPatches,
                        (context, images, output, sizeRow, sizeCol, stradeRow, stradeCol, rateRow, rateCol, theSame),
                        SD_COMMON_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
