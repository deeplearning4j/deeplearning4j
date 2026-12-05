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
// The axes a clip norm (clipbynorm, clipbyavgnorm and their backprops) runs over, one definition for the native
// helpers helpers/cpu/clip.cpp and helpers/cuda/clip.cu.
//
#ifndef LIBND4J_HELPERS_CLIP_NORM_AXES_H
#define LIBND4J_HELPERS_CLIP_NORM_AXES_H

#include <helpers/shape.h>
#include <system/common.h>

#include <numeric>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// The axes, canonical: negatives wrapped, sorted, repeats collapsed and bounds checked (shape::checkDimensions); no
// axes means every axis. The list is explicit, so a repeat ({0, 0}) is one axis rather than "as many axes as the
// rank", and it never holds the -1 "every axis" sentinel that ShapeUtils::evalDimsToExclude and the CPU
// allTensorsAlongDimension read. The norm is global iff the list covers every axis.
SD_INLINE std::vector<LongType> clipNormAxes(const LongType rank, const std::vector<LongType>& dimensions) {
  std::vector<LongType> axes(dimensions);
  if (axes.empty()) {
    axes.resize(rank);
    std::iota(axes.begin(), axes.end(), 0);
  } else {
    shape::checkDimensions(rank, &axes);
  }
  return axes;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_CLIP_NORM_AXES_H
