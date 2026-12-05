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

#ifndef LIBND4J_KERNELSPEC_CONVOLUTION_WEIGHT_AXES_H
#define LIBND4J_KERNELSPEC_CONVOLUTION_WEIGHT_AXES_H

#include <vector>

namespace sd {
namespace kernelspec {

// The central reading of a CONVOLUTION row's weight layout ordinal
// (ConvolutionContract::wFormat, projected as the CONVOLUTION/1 "weight_layout"
// attribute). Kept in its own header so delegation lanes consume it without
// re-deriving the native operand comments and without widening
// ConvolutionContract.h's include fan-out.
//
// Returns the axis permutation that takes a weights tensor in `wFormat` order
// to wFormat 1's order: [leading channel slot, trailing channel slot, kernel
// dims in the op's own grouped iArg order]. For a forward convolution and a
// depthwise row those slots are [oC or mC, iC]; for deconv2d's transposed role
// they are [iC, oC] (ConvolutionContract::wFormat's own comment). Element k of
// the result is the source axis of destination axis k. Empty when wFormat is
// not 0/1/2 or spatialRank is outside 1..kConvMaxSpatialDims.
std::vector<int> convolutionWeightsToFormat1(int spatialRank, int wFormat);

// The weights axis holding kernel dim `d` (0 = outermost spatial dim) of a
// convolution weights tensor in `wFormat` order:
//   wFormat 0: [k..., c, c]  -> d
//   wFormat 1: [c, c, k...]  -> 2 + d
//   wFormat 2: [c, k..., c]  -> 1 + d
// The two channel slots' roles (iC/oC, oC/iC for deconv, iC/mC for
// depthwise) never move the kernel dims, so this one formula is every conv,
// depthwise, separable and deconv op's kernel-axis rule at every spatial rank
// -- the generic ops' `INT_ARG(d) > 0 ? INT_ARG(d) : weights->sizeAt(axis)`
// kernel resolution and the central ConvolutionContract both read it here.
// Header-only and dependency-free so native op bodies and shape functions use
// it without linking the kernelspec library.
inline int convolutionWeightKernelAxis(int wFormat, int d) {
  if (wFormat == 1) return 2 + d;
  if (wFormat == 2) return 1 + d;
  return d;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONVOLUTION_WEIGHT_AXES_H
