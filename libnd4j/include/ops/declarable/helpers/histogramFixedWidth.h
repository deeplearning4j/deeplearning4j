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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 31.08.2018
//

#ifndef LIBND4J_HELPERS_HISTOGRAMFIXEDWIDTH_H
#define LIBND4J_HELPERS_HISTOGRAMFIXEDWIDTH_H
#include <math/ExactScaledQuotient.h>
#include <math/WrappingArithmetic.h>
#include <ops/declarable/helpers/helpers.h>
#include <ops/op_types.h>

#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

SD_LIB_HIDDEN void histogramFixedWidth(LaunchContext* context, NDArray& input, NDArray& range,
                                       NDArray& output);

// The bin of an integer value for histogram_fixed_width over [leftEdge, rightEdge) with nbins bins: the op's
// (TensorFlow's) definition, bin = floor((value - leftEdge) * nbins / (rightEdge - leftEdge)) clamped to the outer
// bins, computed exactly. value < leftEdge -> 0; value >= rightEdge -> nbins - 1; otherwise the differences are exact
// in the unsigned twin of T's aggregate type (the op validates leftEdge < rightEdge, and value >= leftEdge here) and
// the scaled quotient is exact through the 128-bit product (math/ExactScaledQuotient.h), below nbins because
// value - leftEdge < rightEdge - leftEdge. No span or difference overflows T and no bin leaves [0, nbins). Shared by
// the CPU and CUDA bodies; float storage keeps its floating formula.
template <typename T>
SD_HOST_DEVICE SD_INLINE LongType histogramFixedWidthIntegerBin(T value, T leftEdge, T rightEdge, LongType nbins) {
  static_assert(std::is_integral<T>::value && !std::is_same<T, bool>::value,
                "histogramFixedWidthIntegerBin: integer storage only");
  if (value < leftEdge) return 0;
  if (value >= rightEdge) return nbins - 1;
  using Unsigned = WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;
  const Unsigned offset = static_cast<Unsigned>(static_cast<Unsigned>(value) - static_cast<Unsigned>(leftEdge));
  const Unsigned span = static_cast<Unsigned>(static_cast<Unsigned>(rightEdge) - static_cast<Unsigned>(leftEdge));
  return static_cast<LongType>(math::scaledQuotientFloor(static_cast<uint64_t>(offset), static_cast<uint64_t>(nbins),
                                                         static_cast<uint64_t>(span)));
}

}
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_HISTOGRAMFIXEDWIDTH_H
