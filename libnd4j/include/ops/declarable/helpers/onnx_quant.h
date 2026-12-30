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

#ifndef LIBND4J_HELPERS_ONNX_QUANT_H
#define LIBND4J_HELPERS_ONNX_QUANT_H

#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

/**
 * ONNX DynamicQuantizeLinear:
 *   x_min = min(0, min_all(x)), x_max = max(0, max_all(x))
 *   scale = (x_max - x_min) / 255
 *   zp    = clamp(nearbyint(-x_min / scale), 0, 255)   [0 when scale == 0]
 *   y     = uint8(clamp(nearbyint(x / scale) + zp, 0, 255))
 */
SD_LIB_HIDDEN void dynamicQuantizeLinear(LaunchContext* context,
                                         NDArray* x,
                                         NDArray* y,
                                         NDArray* yScale,
                                         NDArray* yZeroPoint);

/**
 * ONNX MatMulInteger with optional fused dequantize + bias epilogue:
 *   When aScale == nullptr (standard mode, output INT32):
 *     Y = (A - aZp) @ (B - bZp)
 *   When aScale != nullptr && bScale != nullptr (fused mode, output FLOAT32):
 *     Y = float((A - aZp) @ (B - bZp)) * (aScale * bScale) [+ bias]
 */
SD_LIB_HIDDEN void matmulInteger(LaunchContext* context,
                                 NDArray* a,
                                 NDArray* b,
                                 NDArray* aZp,
                                 NDArray* bZp,
                                 NDArray* aScale,
                                 NDArray* bScale,
                                 NDArray* bias,
                                 NDArray* output);

/**
 * ONNX ConvInteger (1D NCW or 2D NCHW) with optional fused dequantize + bias epilogue:
 *   W has ONNX OIHW / OIW layout [Cout, Cin/group, (kH,) kW].
 *   Padding fills out-of-bounds pixels with xZp so (x_pad - xZp) == 0.
 *   When xScale == nullptr (standard mode, output INT32):
 *     Y = (X - xZp) conv (W - wZp)
 *   When xScale != nullptr && wScale != nullptr (fused mode, output FLOAT32):
 *     Y = float((X - xZp) conv (W - wZp)) * (xScale * wScale) [+ bias]
 */
SD_LIB_HIDDEN void convInteger(LaunchContext* context,
                               NDArray* x,
                               NDArray* w,
                               NDArray* xZp,
                               NDArray* wZp,
                               NDArray* xScale,
                               NDArray* wScale,
                               NDArray* bias,
                               NDArray* output,
                               int spatialDims,
                               LongType kH, LongType kW,
                               LongType sH, LongType sW,
                               LongType pTop, LongType pLeft,
                               LongType pBottom, LongType pRight,
                               LongType dH, LongType dW,
                               LongType group,
                               NDArray* residual = nullptr);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_ONNX_QUANT_H
