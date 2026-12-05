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
// Apple Accelerate framework - 2D Convolution via BNNS
//
// conv2d (forward, non-depthwise) and conv2d_bp (backward) are no longer hand-written here:
// accelerateOps.cpp's addConvolutionRows registers CONV_IM2COL_GEMM (forward) and
// CONV_IM2COL_GEMM_BP (backward) windowRegionMapping rows sharing
// acceleratePrimitives.cpp's AccelerateConvolutionPrimitive, through a WindowRegion ->
// kernelspec::ConvolutionContract bridge instead of describeEagerConvolutionContract.
// AccelerateConvolutionPrimitive::run calls the SAME accelerateUtils::bnnsConvolutionForward
// this file's deleted forward hand pair called, and the new accelerateUtils::
// bnnsConvolutionBackward (BNNSFilterApplyBackwardBatch on the identical BNNSFilter layout) for
// backward. This file's own conv2d_bp PLATFORM_IMPL/PLATFORM_CHECK pair (which always declined
// via `req.expectFalse(true, ...)` -- a dead CHECK, never a real row) is deleted along with the
// forward pair. Depthwise, conv1d and conv3d-family convolution still use their own hand-written
// PLATFORM_IMPL/PLATFORM_CHECK pairs (not ported); depthwise_conv2d_bp has none in this pass
// either. This file has no PLATFORM_IMPL/PLATFORM_CHECK pairs left.
//
