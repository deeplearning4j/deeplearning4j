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
#include <execution/Threads.h>
#include <ops/op_types.h>
#include <system/openmp_pragmas.h>

namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static void adaptiveMaxPool2dBpBp_(NDArray* x, NDArray* u, NDArray* dGradOut, const sd::LongType outputH,
                                   const sd::LongType outputW, const bool isNCHW) {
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
  const sd::LongType bc = bS * C;

  auto planes = PRAGMA_THREADS_FOR {
  for (auto i = start; i < stop; i++) {
    const sd::LongType b = i / C;
    const sd::LongType c = i % C;

    for (sd::LongType oh = 0; oh < outputH; oh++) {
      for (sd::LongType ow = 0; ow < outputW; ow++) {
        const sd::LongType hStart = oh * strideH;
        const sd::LongType wStart = ow * strideW;

        T maxVal = isNCHW ? x->e<T>(b, c, hStart, wStart) : x->e<T>(b, hStart, wStart, c);
        for (sd::LongType kh = 0; kh < kernelH; kh++) {
          for (sd::LongType kw = 0; kw < kernelW; kw++) {
            const T v =
                isNCHW ? x->e<T>(b, c, hStart + kh, wStart + kw) : x->e<T>(b, hStart + kh, wStart + kw, c);
            // ADR 0182 NaN-first max: the first NaN wins with its own bits, otherwise a strictly greater tap
            // replaces it (the first tap seeded maxVal). A NaN window max ties with nothing below (v == NaN is
            // false), so it routes no gradient, the same as the compiled lanes' eq(value, best).
            if (sd::math::sd_nanFirstMaxReplaces<T>(maxVal, v)) maxVal = v;
          }
        }

        // Ties (exact equality) all contribute, matching Pooling2DDerivative.maxModeDGrad's
        // value-equality convention for the regular (non-adaptive) max-pool second-order case.
        // Accumulate in AccT (AggregateType<T>) so HALF/BFLOAT16 ties summed across a wide
        // kernel window round once at the end instead of saturating storage precision.
        using AccT = typename simdOps::AggregateType<T>::type;
        AccT sum = static_cast<AccT>(0);
        for (sd::LongType kh = 0; kh < kernelH; kh++) {
          for (sd::LongType kw = 0; kw < kernelW; kw++) {
            const T v =
                isNCHW ? x->e<T>(b, c, hStart + kh, wStart + kw) : x->e<T>(b, hStart + kh, wStart + kw, c);
            if (v == maxVal) {
              sum += static_cast<AccT>(isNCHW ? u->e<T>(b, c, hStart + kh, wStart + kw) : u->e<T>(b, hStart + kh, wStart + kw, c));
            }
          }
        }

        if (isNCHW)
          dGradOut->p<T>(b, c, oh, ow, static_cast<T>(sum));
        else
          dGradOut->p<T>(b, oh, ow, c, static_cast<T>(sum));
      }
    }
  }
  };
  samediff::Threads::parallel_tad(planes, 0, bc);
}

void adaptiveMaxPool2dBpBp(sd::LaunchContext* context, NDArray* x, NDArray* u, NDArray* dGradOut,
                           sd::LongType outputH, sd::LongType outputW, bool isNCHW) {
  BUILD_SINGLE_SELECTOR(x->dataType(), adaptiveMaxPool2dBpBp_, (x, u, dGradOut, outputH, outputW, isNCHW),
                        SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
