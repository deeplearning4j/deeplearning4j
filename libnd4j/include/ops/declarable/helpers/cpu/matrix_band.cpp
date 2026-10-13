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
//  @author George A. Shulinok <sgazeos@gmail.com>
//
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/matrix_band.h>
#if NOT_EXCLUDED(OP_matrix_band_part)
namespace sd {
namespace ops {
namespace helpers {

// Every element is read and written through its own operand's strides, so
// views, F-order and in-place (input == output) all take the same path. The
// last two coordinates are the matrix row and column; leading ones are batch.
template <typename T>
static void matrixBandPart_(NDArray* input, NDArray* output, LongType lowerBand, LongType upperBand) {
  const LongType length = input->lengthOf();
  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();

  const int xRank = input->rankOf();
  const int zRank = output->rankOf();
  const auto xShape = input->shapeOf();
  const auto zShape = output->shapeOf();
  const auto xStrides = input->stridesOf();
  const auto zStrides = output->stridesOf();

  auto func = PRAGMA_THREADS_FOR {
    for (auto linearIndex = start; linearIndex < stop; ++linearIndex) {
      LongType xCoords[SD_MAX_RANK] = {};
      LongType zCoords[SD_MAX_RANK] = {};
      LongType xOffset = 0;
      LongType zOffset = 0;

      INDEX2COORDS(linearIndex, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStrides, xCoords, xOffset);

      INDEX2COORDS(linearIndex, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStrides, zCoords, zOffset);

      const LongType row = xCoords[xRank - 2];
      const LongType column = xCoords[xRank - 1];
      const bool outsideLower = lowerBand >= 0 && row - column > lowerBand;
      const bool outsideUpper = upperBand >= 0 && column - row > upperBand;
      z[zOffset] = outsideLower || outsideUpper ? static_cast<T>(0) : x[xOffset];
    }
  };

  samediff::Threads::parallel_for(func, 0, length);
}

void matrixBandPart(LaunchContext* context, NDArray* input, NDArray* output, LongType lowerBand,
                    LongType upperBand) {
  BUILD_SINGLE_SELECTOR(input->dataType(), matrixBandPart_, (input, output, lowerBand, upperBand), SD_NUMERIC_TYPES);
}
BUILD_SINGLE_TEMPLATE(void matrixBandPart_,
                      (NDArray * input, NDArray* output, LongType lowerBand, LongType upperBand),
                      SD_NUMERIC_TYPES);
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
