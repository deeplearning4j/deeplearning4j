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

#ifndef LIBND4J_ONEDNN_FAST_CONV1D_H
#define LIBND4J_ONEDNN_FAST_CONV1D_H

#include <array/NDArray.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {
namespace platforms {

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
// Executes an FP32 NCW stride-1 1D convolution with an optional elementwise residual
// addition and/or LeakyReLU activation (z = act(conv1d(x, w, bias) + residual)) inside
// the L1/L2-hot tile epilogue, eliminating intermediate conv output DRAM write+read passes
// when convOut is dead outside the following add/leakyrelu. Returns false if the call does
// not satisfy the fast-path preconditions so the caller can fall back cleanly.
bool tryRunOneDnnFast1dConvWithEpilogueF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual, NDArray* z,
                                           LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                           int weightLayout, bool applyLeakyRelu, float leakyReluAlpha);

inline bool tryRunOneDnnFast1dConvWithResidualF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual, NDArray* z,
                                                  LongType kW, LongType sW, LongType pW, LongType dW,
                                                  bool channelsFirst, int weightLayout) {
  return tryRunOneDnnFast1dConvWithEpilogueF32(x, w, bias, residual, z, kW, sW, pW, dW, channelsFirst, weightLayout,
                                               /*applyLeakyRelu=*/false, /*leakyReluAlpha=*/0.0f);
}
#else
inline bool tryRunOneDnnFast1dConvWithEpilogueF32(NDArray*, NDArray*, NDArray*, NDArray*, NDArray*, LongType, LongType,
                                                  LongType, LongType, bool, int, bool, float) {
  return false;
}

inline bool tryRunOneDnnFast1dConvWithResidualF32(NDArray*, NDArray*, NDArray*, NDArray*, NDArray*, LongType, LongType,
                                                  LongType, LongType, bool, int) {
  return false;
}
#endif

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ONEDNN_FAST_CONV1D_H
