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
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <ops/declarable/helpers/adjust_hue.h>
#include <ops/declarable/helpers/adjust_saturation.h>
#include <types/saturating_cast.h>

#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static void adjustSaturation_(NDArray *input, NDArray *factorScalarArr, NDArray *output, const sd::LongType dimC) {
  // Saturation scaling is scale-invariant the same way hue rotation is (see adjust_hue.cpp): an
  // integer/bool image computes in a floating AccT on its raw values and stores back through the
  // shared saturating float->int rule (sd::sd_cast, types/saturating_cast.h). Floating storage
  // keeps ComputeT == T, i.e. unchanged behavior.
  using ComputeT = typename std::conditional<std::is_integral<T>::value, float, T>::type;
  const ComputeT factor = factorScalarArr->e<ComputeT>(0);
  const int rank = input->rankOf();

  const T *x = input->bufferAsT<T>();
  T *z = output->bufferAsT<T>();

  if (dimC == rank - 1 && shape::strideDescendingCAscendingF(input->shapeInfo()) && shape::strideDescendingCAscendingF(output->shapeInfo()) && input->ordering() == 'c' &&
      output->ordering() == 'c') {
    auto func = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i += increment) {
        ComputeT h, s, v;

        rgbToHsv<ComputeT>(static_cast<ComputeT>(x[i]), static_cast<ComputeT>(x[i + 1]),
                           static_cast<ComputeT>(x[i + 2]), h, s, v);

        s *= factor;
        if (s > (ComputeT)1.f)
          s = (ComputeT)1.f;
        else if (s < (ComputeT)0.f)
          s = (ComputeT)0.f;

        ComputeT r, g, b;
        hsvToRgb<ComputeT>(h, s, v, r, g, b);
        z[i] = sd::sd_cast<ComputeT, T>(r);
        z[i + 1] = sd::sd_cast<ComputeT, T>(g);
        z[i + 2] = sd::sd_cast<ComputeT, T>(b);
      }
    };

    samediff::Threads::parallel_for(func, 0, input->lengthOf(), 3);
  } else {
    auto packX = sd::ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), dimC);
    auto packZ = sd::ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), dimC);

    const sd::LongType numOfTads = packX->numberOfTads();
    const sd::LongType xDimCstride = input->stridesOf()[dimC];
    const sd::LongType zDimCstride = output->stridesOf()[dimC];

    auto func = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++) {
        const T *xTad = x + packX->platformOffsets()[i];
        T *zTad = z + packZ->platformOffsets()[i];

        ComputeT h, s, v;

        rgbToHsv<ComputeT>(static_cast<ComputeT>(xTad[0]), static_cast<ComputeT>(xTad[xDimCstride]),
                           static_cast<ComputeT>(xTad[2 * xDimCstride]), h, s, v);

        s *= factor;
        if (s > (ComputeT)1.f)
          s = (ComputeT)1.f;
        else if (s < (ComputeT)0.f)
          s = (ComputeT)0.f;

        ComputeT r, g, b;
        hsvToRgb<ComputeT>(h, s, v, r, g, b);
        zTad[0] = sd::sd_cast<ComputeT, T>(r);
        zTad[zDimCstride] = sd::sd_cast<ComputeT, T>(g);
        zTad[2 * zDimCstride] = sd::sd_cast<ComputeT, T>(b);
      }
    };

    samediff::Threads::parallel_tad(func, 0, numOfTads);
  }
}

void adjustSaturation(sd::LaunchContext *context, NDArray *input, NDArray *factorScalarArr, NDArray *output,
                      const sd::LongType dimC) {
  BUILD_SINGLE_SELECTOR(input->dataType(), adjustSaturation_, (input, factorScalarArr, output, dimC),
                        SD_COMMON_TYPES);
}


}  // namespace helpers
}  // namespace ops
}  // namespace sd
