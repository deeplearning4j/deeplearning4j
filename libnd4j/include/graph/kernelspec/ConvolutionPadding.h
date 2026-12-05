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

#ifndef LIBND4J_KERNELSPEC_CONVOLUTIONPADDING_H
#define LIBND4J_KERNELSPEC_CONVOLUTIONPADDING_H

#include <system/common.h>

namespace sd {
namespace kernelspec {

// The dilated ("effective") extent of a kernel of size `kernel` with dilation `dilation`
// (dilation == 1 is "no dilation"). The one building block every vendor convolution/pooling
// backend in this tree needs before it can relate input extent, output extent, stride and
// padding -- used directly by convolutionOutputSize/convolutionTotalPad/convolutionTrailingPad
// below, and by any backend that only needs the dilated span itself.
inline LongType convolutionEffectiveKernel(LongType kernel, LongType dilation) {
  return (kernel - 1) * dilation + 1;
}

// THE one convolution/pooling output-size relation (floor-division, matching every native
// shape function in this tree):
//   out = floor((in + padBegin + padEnd - effectiveKernel) / stride) + 1
// Every vendor backend that needs an output extent, or needs to invert this relation for a
// total pad or a single trailing pad (below), goes through this function -- never a private
// copy of the arithmetic. Does not validate inputs (negative/zero stride, etc.): callers that
// need a pass/fail admission check compare the result against the output extent they already
// have (as cuDNN's/oneDNN's/MPS's/MIOpen's padding checks all do).
inline LongType convolutionOutputSize(LongType in, LongType padBegin, LongType padEnd, LongType kernel,
                                      LongType stride, LongType dilation) {
  return (in + padBegin + padEnd - convolutionEffectiveKernel(kernel, dilation)) / stride + 1;
}

// Inverts convolutionOutputSize for the TOTAL (both-sided) pad that would produce the known
// `out` from `in` at this kernel/stride/dilation: solves
//   out == convolutionOutputSize(in, 0, totalPad, kernel, stride, dilation)
// for totalPad, assuming (as every caller here does) that `out` is the real, already-resolved
// output extent -- not a value this function rounds toward. cuDNN's symmetric-padding checks
// (cudnnUtils.cu's checkConv2dCUDNNPadAsymmetric/checkConv3dCUDNNPadAsymmetric) use this to get
// the total pad implied by the output size they were given, then compare it against twice the
// candidate symmetric pad. MPS's mpsConvAxisPadding (mps_conv.mm) uses it to solve for the
// far-side pad given a fixed near-side pad.
inline LongType convolutionTotalPad(LongType in, LongType out, LongType kernel, LongType stride,
                                    LongType dilation) {
  return (out - 1) * stride + convolutionEffectiveKernel(kernel, dilation) - in;
}

// The trailing (right/bottom/back) pad a backend must apply given the leading pad it was told
// to use and the known output extent: trailingPad = convolutionTotalPad(...) - padBegin. Every
// oneDNN convolution/pooling geometry in this tree (onednnConvolution.cpp's buildConvGeometry,
// onednnPrimitives.cpp's poolGeometry) derives its padding_r this way -- oneDNN's own
// padding-consistency relation (padding_l + padding_r == (smaller side - 1) * stride +
// effectiveKernel - bigger side) is exactly this formula with `in`/`out` assigned to whichever
// side is "smaller" (conv2d.cpp's own comment on why a separate SAME-style half-pad override
// breaks this relation under CAUSAL + dilation).
inline LongType convolutionTrailingPad(LongType in, LongType out, LongType padBegin, LongType kernel,
                                       LongType stride, LongType dilation) {
  return convolutionTotalPad(in, out, kernel, stride, dilation) - padBegin;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONVOLUTIONPADDING_H
