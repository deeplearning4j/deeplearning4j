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
// ADR-0159 Section 3a: oneDNN's CONVOLUTION/1 rows -- convolution, grouped
// (depthwise) convolution and deconvolution, forward and backward, at spatial
// rank 1-3 -- on ONE convolution VendorPrimitive driven by the central window
// region (decodeWindowRegion / windowWeights). The primitive runs the convolution
// alone, with the region's own bias operand; it applies no downstream activation.
//

#ifndef LIBND4J_PLATFORM_ONEDNN_CONVOLUTION_H
#define LIBND4J_PLATFORM_ONEDNN_CONVOLUTION_H

#include <graph/dispatch/DelegationBackend.h>

#include <vector>

namespace sd {
namespace ops {
namespace platforms {

constexpr const char* kOneDnnConvolutionApi = "onednn.convolution";

// Appends every CONVOLUTION/1 row oneDNN provides to the backend's op table.
//
// LOAD-BEARING: windowRegionMapping's non-pool (CONVOLUTION) branch builds
// the "types" attribute's 3rd (compute) slot and the separate "compute_type"
// attribute from the SAME tuple.compute value, and RowDispatchSelect.cpp's
// bindTypes binds the live region's d.compute from d.convolution.accumulatorType
// directly (falling back to storage only when that is UNKNOWN/INHERIT).
// ConvolutionContract.cpp's describeConvolutionContract now assigns
// c.accumulatorType = matmulGemmAccumulator(inputType, weightType, outputType)
// for every non-pooling expansion (CONV_IM2COL_GEMM/DEPTHWISE_IM2COL_GEMM/
// DECONV_GEMM_COL2IM and their _BP/SEPARABLE_* forms), so a tuple that
// declares `compute` as that same accumulator resolves on both sides. See
// onednnConvolution.cpp's file header for the full trace.
void appendOneDnnConvolutionOps(std::vector<kernelspec::DelegatedOp>& ops);

// The one CONVOLUTION/1 VendorPrimitive (onednnConvolution.cpp): im2col+GEMM
// convolution, grouped/depthwise convolution and GEMM+col2im deconvolution,
// forward and backward, at spatial rank 1-3, FLOAT32/HALF/BFLOAT16 (HALF only
// for the plain conv rows; deconv/depthwise admit FLOAT32/BFLOAT16), PLUS
// depthwiseConv2d.cpp/deconv2d.cpp/deconv3d.cpp forward's INT8/UINT8 x INT8 ->
// FLOAT32 quantized combination (capability() bounds the per-output
// contraction length so no s32 partial sum can overflow, mirroring
// OneDnnMatmulPrimitive::mixedRejection). The hand files stay for what these
// rows do NOT cover: an INT8/UINT8/INT32-requantized forward output (its
// accumulator is not native FLOAT32, so it is not delegable the same way),
// and depthwise_conv2d_bp.cpp/deconv2d_bp.cpp/deconv3d_bp.cpp's
// per-operand-independent FLOAT32/BFLOAT16 mixing (each of x/weights/bias/
// gradO/gradI/gradW/gradB independently FLOAT32 OR BFLOAT16, no cross-operand
// equality enforced) that a single storage/compute dtype per
// windowRegionMapping tuple cannot express.
kernelspec::VendorPrimitive& oneDnnConvolutionPrimitive();

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_PLATFORM_ONEDNN_CONVOLUTION_H
