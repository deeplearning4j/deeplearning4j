/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#ifndef LIBND4J_RESIZE_NEAREST_INDEX_H
#define LIBND4J_RESIZE_NEAREST_INDEX_H

#include <ops/declarable/helpers/image_resize.h>

namespace sd {
namespace ops {
namespace helpers {

// The source index resize_nearest_neighbor reads for output index y along an axis resized from inSize to
// outSize, as resizeNeighborImpl computes it for the op's three modes: half pixel centers take
// floor((y + 0.5f) * scale), aligned corners roundf(y * scale) and the default floor(y * scale), clamped to
// the axis. Optimized platform helpers admit an axis only when their own index equals this one for every y.
SD_INLINE LongType resizeNearestSourceIndex(LongType y, LongType inSize, LongType outSize, bool alignCorners,
                                            bool halfPixelCenters) {
  const float scale = ImageResizerState::calculateResizeScale(inSize, outSize, alignCorners);
  const int x = static_cast<int>(y);
  float position;
  if (halfPixelCenters)
    position = math::p_floor<float>(HalfPixelScalerNN()(x, scale));
  else if (alignCorners)
    position = math::p_round_prefer_ceil<float>(LegacyScaler()(x, scale));
  else
    position = math::p_floor<float>(LegacyScaler()(x, scale));
  return math::sd_max<LongType>(0, math::sd_min<LongType>(static_cast<LongType>(position), inSize - 1));
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_RESIZE_NEAREST_INDEX_H
