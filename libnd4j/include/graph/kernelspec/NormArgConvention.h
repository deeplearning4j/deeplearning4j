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

#ifndef LIBND4J_KERNELSPEC_NORMARGCONVENTION_H
#define LIBND4J_KERNELSPEC_NORMARGCONVENTION_H

// On its own so KernelSpec.h can name a row's normalization-argument
// convention (KernelSpec::normArgConvention) without pulling in the contract
// (NormContract.h), the same reason SpatialTransformerKind.h is split out.
namespace sd {
namespace kernelspec {

// How a normalization-family op reads its arguments. One convention per
// argument layout, shared by every op that uses it (a forward op and its _bp).
enum class NormArgConvention {
  NONE,
  // softmax, log_softmax, softmax_bp, log_softmax_bp: iArg 0 is the axis
  // (negative wraps), the last axis without one.
  SOFTMAX_AXIS,
  // layer_norm, layer_norm_bp: the iArgs are the normalized axes (negative ones
  // wrap, repeats collapse, at least one); bArg 0 (default true) puts gain and
  // bias on axis 1 (NCHW), else on the last axis; epsilon is the constant 1e-5.
  LAYER_NORM_AXES,
  // batchnorm, batchnorm_bp: iArgs 0/1 applyScale/applyOffset, iArgs 2.. the
  // feature axes (negative ones wrap; the last axis without any), tArg 0 the
  // epsilon (required, finite and nonnegative).
  SUPPLIED_MOMENTS,
  // lrn, lrn_bp: iArg 0 depthBefore, optional iArg 1 depthAfter (default
  // depthBefore), both nonnegative and within int; tArgs 0/1/2 bias/alpha/beta.
  LRN_WINDOW,
  // l2_normalize: the last axis; tArg 0 the epsilon, 1e-12 without.
  L2_NORMALIZE,
  // standardize, standardize_bp: the axes operand's values (input 1) when
  // wired, else the iArgs; negative ones wrap, repeats collapse, at least one.
  STANDARDIZE_AXES,
  // adjust_contrast (adjust_contrast.cpp:61-62): every axis but the last
  // (channel) axis, rank-derived -- no iArg decode, unlike LAYER_NORM_AXES.
  ADJUST_CONTRAST_AXES,
  // adjust_contrast_v2 (adjust_contrast.cpp:95-99,117): axes {rank - 3,
  // rank - 2} (its reshape to [batch, H * W, channels] and mean over axis 1
  // is the same reduction as the original tensor's H/W axes), also
  // rank-derived with no iArg decode.
  ADJUST_CONTRAST_V2_AXES,
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_NORMARGCONVENTION_H
