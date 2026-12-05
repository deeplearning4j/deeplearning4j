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
// Quantized forward convolution: UINT8 or INT8 data x INT8 weights -> FLOAT32 output, the operand contract of
// oneDNN's int8 convolution/deconvolution primitives (the onednn.convolution quantized rows, onednnConvolution.cpp).
// Ops: conv2d and depthwise_conv2d (one grouped routine: a depthwise conv is a conv with groups == iC), sconv2d (its
// depthwise stage, with an optional FLOAT32 pointwise stage after it), and deconv2d.
//
// The dtype layers, the term count and the int32 overflow bound are the central integer-accumulation contract
// (graph/kernelspec/QuantizedConvolutionContract.h); the host-side geometry functions below validate through its
// describeQuantizedConvolution, the same function the catalog admission and the compiled lanes call.
//
// CPU (helpers/cpu/convolutions_quantized.cpp) and CUDA (helpers/cuda/convolutions_quantized.cu) both evaluate
// one output element with the SD_HOST_DEVICE routines below, so index math, padding and accumulation order are
// identical on both backends. Every operand is addressed through its own shape and strides (any order, any view).
//
#ifndef LIBND4J_HELPERS_CONVOLUTIONS_QUANTIZED_H
#define LIBND4J_HELPERS_CONVOLUTIONS_QUANTIZED_H

#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <helpers/shape.h>
#include <system/op_boilerplate.h>

#include <cstdint>

namespace sd {
namespace ops {
namespace helpers {

// Geometry of one quantized convolution call, resolved on the host (padding included) and passed by value to
// every backend. Spatial extents are logical; layouts say which logical axis is the channel axis.
struct QuantizedConvGeometry {
  LongType kH = 0, kW = 0, sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1;
  LongType iH = 0, iW = 0;
  // grouped (conv2d / depthwise): input channels; deconv: the contracted input-channel extent.
  LongType iC = 0;
  // grouped only: output channels and channel groups. Output channel oc belongs to group oc / (oC / groups) and
  // reads input channels [group * iC / groups, (group + 1) * iC / groups). conv2d: groups 1; depthwise: groups iC,
  // oC = iC * mC (output channel c * mC + m is filter m of input channel c).
  LongType oC = 0;
  LongType groups = 1;
  // grouped only: whether the weights use the depthwise layout, whose in-channel slot spans all iC channels and
  // whose out-channel slot is the per-group filter index (mC); conv2d's slots are (iC / groups, oC).
  bool depthwiseWeights = false;
  // 1: [bS, C, H, W]; 0: [bS, H, W, C].
  int inputNCHW = 1;
  int outputNCHW = 1;
  // conv2d:    0 [kH, kW, iC, oC], 1 [oC, iC, kH, kW], 2 [oC, kH, kW, iC]
  // depthwise: 0 [kH, kW, iC, mC], 1 [mC, iC, kH, kW], 2 [mC, kH, kW, iC]
  // deconv:    0 [kH, kW, oC, iC], 1 [iC, oC, kH, kW], 2 [iC, kH, kW, oC]
  int wFormat = 0;
};

// Which forward op a grouped quantized call serves; decides the weight layout, the groups and (through the central
// contract) the term count.
enum class QuantizedConvKind : int { CONV2D = 0, DEPTHWISE = 1, SEPARABLE_DEPTHWISE_STAGE = 2 };

// Whether (x, w) is the quantized pair: UINT8 or INT8 data, INT8 weights.
SD_LIB_HIDDEN bool isQuantizedConvolutionInput(DataType input, DataType weights);

// Host-side geometry + contract validation for conv2d, depthwise_conv2d and sconv2d's depthwise stage. Throws, naming
// `op`, whatever describeQuantizedConvolution declines: a non-FLOAT32 output, a non-FLOAT32 bias, non-FLOAT32
// pointwise weights (sconv2d: the depthwise stage writes FLOAT32, so the pointwise stage is a FLOAT32 1x1
// convolution -- INT8 pointwise weights would need a requantization scale the op has no input for), or an int32
// accumulation that could exceed INT32_MAX. Also throws when the weights' in-channel extent disagrees with the
// input's. `pointwise` is sconv2d's pointwise weights or null; when it is wired, `output` is the op's own output
// (validated, and the source of oH/oW) and the depthwise stage writes a FLOAT32 [.., iC * mC, ..] intermediate.
SD_LIB_HIDDEN QuantizedConvGeometry groupedConv2dQuantizedGeometry(const char* op, QuantizedConvKind kind,
                                                                   NDArray* input, NDArray* weights, NDArray* bias,
                                                                   NDArray* pointwise, NDArray* output, LongType kH,
                                                                   LongType kW, LongType sH, LongType sW, LongType pH,
                                                                   LongType pW, LongType dH, LongType dW,
                                                                   int paddingMode, int isNCHW, int wFormat);
// `output` is the logical [bS, oC, oH, oW] view (deconv2d permutes an NHWC output before calling); pH/pW are the
// already-resolved (SAME-adjusted) paddings.
SD_LIB_HIDDEN QuantizedConvGeometry deconv2dQuantizedGeometry(NDArray* input, NDArray* weights, NDArray* bias,
                                                              NDArray* output, LongType kH, LongType kW, LongType sH,
                                                              LongType sW, LongType pH, LongType pW, LongType dH,
                                                              LongType dW, int isNCHW, int wFormat);

// Backend entry points (CPU / CUDA translation units). Fully write `output`.
SD_LIB_HIDDEN void groupedConv2dQuantized(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias,
                                          NDArray* output, const QuantizedConvGeometry& geometry);
SD_LIB_HIDDEN void deconv2dQuantized(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias,
                                     NDArray* output, const QuantizedConvGeometry& geometry);

// ── shared per-element math (host and device) ───────────────────────────────────────────────────────────────

SD_HOST_DEVICE SD_INLINE LongType quantizedOffset4(const LongType* shapeInfo, LongType a, LongType b, LongType c,
                                                   LongType d) {
  const LongType* strides = shape::stride(shapeInfo);
  return a * strides[0] + b * strides[1] + c * strides[2] + d * strides[3];
}

SD_HOST_DEVICE SD_INLINE LongType quantizedActivationOffset(const LongType* shapeInfo, int nchw, LongType b,
                                                            LongType c, LongType h, LongType w) {
  return nchw ? quantizedOffset4(shapeInfo, b, c, h, w) : quantizedOffset4(shapeInfo, b, h, w, c);
}

// The bias (rank <= 2, length oC) element `oc`, through the bias's own strides.
SD_HOST_DEVICE SD_INLINE LongType quantizedBiasOffset(const LongType* shapeInfo, LongType oc) {
  LongType coords[SD_MAX_RANK];
  LongType offset = 0;
  const int rank = shape::rank(shapeInfo);
  INDEX2COORDS(oc, rank, shape::shapeOf(shapeInfo), coords);
  COORDS2INDEX(rank, shape::stride(shapeInfo), coords, offset);
  return offset;
}

// Output element `linearIndex` (logical C order over the output's own shape): its relative offset and its
// (batch, channel, row, column) in the layout the geometry states.
SD_HOST_DEVICE SD_INLINE LongType quantizedOutputPosition(const LongType* zShapeInfo, int outputNCHW,
                                                          LongType linearIndex, LongType& b, LongType& oc,
                                                          LongType& oh, LongType& ow) {
  LongType coords[SD_MAX_RANK];
  LongType offset = 0;
  INDEX2COORDS(linearIndex, 4, shape::shapeOf(zShapeInfo), coords);
  COORDS2INDEX(4, shape::stride(zShapeInfo), coords, offset);
  b = coords[0];
  if (outputNCHW) {
    oc = coords[1];
    oh = coords[2];
    ow = coords[3];
  } else {
    oh = coords[1];
    ow = coords[2];
    oc = coords[3];
  }
  return offset;
}

// int32 accumulator -> FLOAT32 once, then the FLOAT32 bias.
SD_HOST_DEVICE SD_INLINE float quantizedDequantize(int32_t acc, const float* bias, const LongType* bShapeInfo,
                                                   LongType oc) {
  float value = static_cast<float>(acc);
  if (bias != nullptr) value += bias[quantizedBiasOffset(bShapeInfo, oc)];
  return value;
}

// conv2d / depthwise_conv2d output element (b, oc, oh, ow): a grouped convolution -- the sum over the kH x kW window
// and the iC / groups input channels of oc's group. Depthwise is groups == iC (one input channel, oc / mC, with
// filter oc % mC); conv2d is groups == 1. Out-of-range (padded) taps contribute zero, as native im2col's zero fill
// does.
template <typename X>
SD_HOST_DEVICE SD_INLINE float groupedConvQuantizedElement(const X* x, const LongType* xShapeInfo, const int8_t* w,
                                                           const LongType* wShapeInfo, const float* bias,
                                                           const LongType* bShapeInfo,
                                                           const QuantizedConvGeometry& g, LongType b, LongType oc,
                                                           LongType oh, LongType ow) {
  const LongType ocPerGroup = g.oC / g.groups;
  const LongType icPerGroup = g.iC / g.groups;
  const LongType firstInputChannel = (oc / ocPerGroup) * icPerGroup;
  // The weights' out-channel slot: the per-group filter (depthwise mC axis) or the output channel itself.
  const LongType wOut = g.depthwiseWeights ? oc % ocPerGroup : oc;
  int32_t acc = 0;
  for (LongType kh = 0; kh < g.kH; ++kh) {
    const LongType ih = oh * g.sH - g.pH + kh * g.dH;
    if (ih < 0 || ih >= g.iH) continue;
    for (LongType kw = 0; kw < g.kW; ++kw) {
      const LongType iw = ow * g.sW - g.pW + kw * g.dW;
      if (iw < 0 || iw >= g.iW) continue;
      for (LongType icg = 0; icg < icPerGroup; ++icg) {
        const LongType ic = firstInputChannel + icg;
        // The weights' in-channel slot: the absolute channel (depthwise layout spans all iC) or the in-group one.
        const LongType wIn = g.depthwiseWeights ? ic : icg;
        const LongType wOffset = g.wFormat == 0   ? quantizedOffset4(wShapeInfo, kh, kw, wIn, wOut)
                                 : g.wFormat == 1 ? quantizedOffset4(wShapeInfo, wOut, wIn, kh, kw)
                                                  : quantizedOffset4(wShapeInfo, wOut, kh, kw, wIn);
        acc += static_cast<int32_t>(x[quantizedActivationOffset(xShapeInfo, g.inputNCHW, b, ic, ih, iw)]) *
               static_cast<int32_t>(w[wOffset]);
      }
    }
  }
  return quantizedDequantize(acc, bias, bShapeInfo, oc);
}

// deconv2d output element (b, oc, oh, ow): the transposed convolution native computes as tensorDot + col2im --
// input position (ih, iw) with tap (kh, kw) lands on oh = ih * sH - pH + kh * dH (and likewise for w), summed
// over every input channel.
template <typename X>
SD_HOST_DEVICE SD_INLINE float deconvQuantizedElement(const X* x, const LongType* xShapeInfo, const int8_t* w,
                                                      const LongType* wShapeInfo, const float* bias,
                                                      const LongType* bShapeInfo, const QuantizedConvGeometry& g,
                                                      LongType b, LongType oc, LongType oh, LongType ow) {
  int32_t acc = 0;
  for (LongType kh = 0; kh < g.kH; ++kh) {
    const LongType hNumerator = oh + g.pH - kh * g.dH;
    if (hNumerator < 0 || hNumerator % g.sH != 0) continue;
    const LongType ih = hNumerator / g.sH;
    if (ih >= g.iH) continue;
    for (LongType kw = 0; kw < g.kW; ++kw) {
      const LongType wNumerator = ow + g.pW - kw * g.dW;
      if (wNumerator < 0 || wNumerator % g.sW != 0) continue;
      const LongType iw = wNumerator / g.sW;
      if (iw >= g.iW) continue;
      for (LongType ic = 0; ic < g.iC; ++ic) {
        const LongType wOffset = g.wFormat == 0   ? quantizedOffset4(wShapeInfo, kh, kw, oc, ic)
                                 : g.wFormat == 1 ? quantizedOffset4(wShapeInfo, ic, oc, kh, kw)
                                                  : quantizedOffset4(wShapeInfo, ic, kh, kw, oc);
        acc += static_cast<int32_t>(x[quantizedActivationOffset(xShapeInfo, g.inputNCHW, b, ic, ih, iw)]) *
               static_cast<int32_t>(w[wOffset]);
      }
    }
  }
  return quantizedDequantize(acc, bias, bShapeInfo, oc);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_CONVOLUTIONS_QUANTIZED_H
