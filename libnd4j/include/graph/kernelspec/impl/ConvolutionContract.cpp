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

#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/ConvolutionTemplates.h>
#include <graph/kernelspec/ConvolutionWeightAxes.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ExprGraphLane.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/QuantizedConvolutionContract.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <array/DataTypeUtils.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/causal_conv1d.h>

namespace sd {
namespace kernelspec {

bool isDepthwiseLike(ConvolutionExpansion e) {
  return e == ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM || e == ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP ||
         e == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM || e == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP;
}

namespace {

bool isAvgPool(ConvolutionExpansion e) {
  return e == ConvolutionExpansion::AVG_POOL || e == ConvolutionExpansion::AVG_POOL_BP;
}

bool isPooling(ConvolutionExpansion e) {
  return e == ConvolutionExpansion::MAX_POOL || e == ConvolutionExpansion::MAX_POOL_BP || isAvgPool(e) ||
         e == ConvolutionExpansion::PNORM_POOL || e == ConvolutionExpansion::PNORM_POOL_BP;
}

bool isDeconv(ConvolutionExpansion e) {
  return e == ConvolutionExpansion::DECONV_GEMM_COL2IM || e == ConvolutionExpansion::DECONV_GEMM_COL2IM_BP;
}

// Rows whose native op reads the isSameMode iArg as a plain BOOL and, when it
// is set, calls the padding solver with its default SAME mode:
// maxpool2d/avgpool2d (`static_cast<bool>(INT_ARG(8))` / `if (isSameMode)
// calcPadding2D(...)`), maxpool3dnew/avgpool3dnew and their _bp ops (`if
// (isSameMode) calcPadding3D(...)`), deconv2d/deconv2d_bp (`if (isSameMode)
// calcPaddingDeconv2D(...)`) and deconv3d/deconv3d_bp (`if (isSameMode)
// calcPadding3D(...)`). Any nonzero value is SAME there -- none of them has a
// CAUSAL mode, so value 2 must never decode as CAUSAL for these rows. The
// same boolean rule is row-declared where the expansion alone cannot state
// it (KernelSpec::convolutionSameModeIsBool): deconv3d_tf tests
// `if (isSameMode) calcPadding3D(...)` (deconv3d_tf.cpp:158) although it
// shares CONV_IM2COL_GEMM_BP with rows whose native op decodes the flag
// three-way. Only the convolution GEMM families
// (conv1d/conv2d/conv3dnew/depthwise/sconv2d and the _tf row that forwards
// to ConvolutionUtils::conv2dBP -- deconv2d_tf, whose execution
// (convolutions_conv2dBP.cpp:86-98) decodes 1 = SAME and 2 = CAUSAL, its
// shape helper calcOutDimConv already treating 1 and 2 alike as SAME), whose
// native paddingMode reaches calcPadding2D/3D's causal branch, keep the
// three-way VALID/SAME/CAUSAL decode.
bool samePaddingFlagIsBool(ConvolutionExpansion e) { return isPooling(e) || isDeconv(e); }

// A convolution gradient's data-operand slot holds an output-shape VECTOR
// instead of an image when the row is conv2d_input_bp/deconv2d_tf-shaped:
// every convolution image is rank >= 3 (batch, channel, >= 1 spatial dim), so
// a rank-1 operand in that slot is unambiguously the data gradient's shape
// (its values), never data -- the same operand-rank discrimination
// describeConvolutionBindings already applies to sconv2d's pointwise/bias.
bool isOutputShapeOperand(int rank) { return rank == 1; }

// The extent of `axis` in a shape vector: a negative axis counts from the last extent.
LongType extentAt(const std::vector<LongType>& shape, int axis) {
  const int normalized = axis < 0 ? axis + static_cast<int>(shape.size()) : axis;
  return shape[static_cast<size_t>(normalized)];
}

// The convolution GEMM families split SAME padding as native's own helpers do
// (convolutions_conv2d / _conv2dBP / _depthwiseConv2d[BP], CPU and CUDA;
// sconv2d and conv1d run through them): max(0, total) / 2. Pooling and the
// standalone im2col/col2im ops use ConvolutionUtils::calcPadding2D's unclamped
// total / 2, which goes negative once the stride exceeds the effective kernel.
bool clampsSamePadding(ConvolutionExpansion e) {
  switch (e) {
    case ConvolutionExpansion::CONV_IM2COL_GEMM:
    case ConvolutionExpansion::CONV_IM2COL_GEMM_BP:
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM:
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP:
    case ConvolutionExpansion::SEPARABLE_IM2COL_GEMM:
    case ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP:
      return true;
    default:
      return false;
  }
}

// The iArg holding isNCHW/isNCW/isNCDHW, after the grouped
// [kernel, stride, pad, dilation] runs and isSameMode. Both pooling families
// reserve one extra slot first -- maxpool2d.cpp/maxpool3d.cpp read it as
// `extraParam0` too (with their own "unnecessary for max case" comment) even
// though only avg/pnorm ever consult the value, specifically so isNCHW/
// isNCDHW stays at the same index (10 for rank 2, 14 for rank 3) for every
// pooling op. Skipping the slot only for avg would misalign every later iArg
// for MAX_POOL/MAX_POOL_BP, reading isNCHW's own slot as if it were this one.
int convolutionLayoutIArg(const KernelSpec* row, int spatialRank) {
  return 4 * spatialRank + 1 + (isPooling(row->convolutionExpansion) ? 1 : 0);
}

// Kernel axis of spatial dim `d` (0-based, in the op's own grouped iArg
// order) in a weights tensor of spatial rank `spatialRank` and layout
// `wFormat`, verified against the operand-shape comments every forward op
// documents on its own INPUT_VARIABLE(1) read: conv1d.cpp's
// "[kW, iC, oC], [oC, iC, kW], [oC, kW, iC]" (spatialRank 1), conv2d.cpp's
// "[kH, kW, iC, oC], [oC, iC, kH, kW], [oC, kH, kW, iC]" (spatialRank 2,
// matching ConvolutionUtils::sizeOfKh/sizeOfKw exactly), and conv3d.cpp's
// "[kD, kH, kW, iC, oC], [oC, iC, kD, kH, kW], [oC, kD, kH, kW, iC]"
// (spatialRank 3). wFormat 0 puts every kernel dim first (axis = d);
// wFormat 1 puts the two channel slots first (axis = 2 + d); wFormat 2 puts
// one channel slot first (axis = 1 + d). The two channel slots' own roles
// (iC/oC vs oC/iC, or iC/mC for depthwise) never affect kernel axis
// placement, so this one formula serves every CONVOLUTION expansion at
// every rank -- the deconv2d.cpp channel-role swap documented on
// ConvolutionContract::depthMultiplier only changes which slot is read by
// ConvolutionUtils::inChannels/outChannels, never this axis. The formula
// itself is kernelspec::convolutionWeightKernelAxis (ConvolutionWeightAxes.h),
// shared with the native op bodies and shape functions.
int weightKernelAxis(int spatialRank, int wFormat, int d) {
  (void)spatialRank;
  return convolutionWeightKernelAxis(wFormat, d);
}

// Resolves one spatial dim's kernel size: the op's own iArg when positive,
// else the weights operand's own shape at weightKernelAxis -- exactly the
// `INT_ARG(d) > 0 ? INT_ARG(d) : weights->sizeAt(convolutionWeightKernelAxis(wFormat, d))`
// rule the native conv ops apply (conv1d.cpp, conv2d.cpp, conv3d.cpp,
// depthwiseConv2d.cpp, deconv2d.cpp, deconv2d_tf.cpp, deconv3d.cpp).
LongType resolveKernelDim(LongType iArgValue, const std::vector<LongType>* weightsShape, int spatialRank, int wFormat,
                           int d) {
  if (iArgValue > 0) return iArgValue;
  if (weightsShape == nullptr) return iArgValue;
  return extentAt(*weightsShape, weightKernelAxis(spatialRank, wFormat, d));
}

}  // namespace

std::vector<int> convolutionWeightsToFormat1(int spatialRank, int wFormat) {
  if (spatialRank < 1 || spatialRank > kConvMaxSpatialDims || wFormat < 0 || wFormat > 2) return {};
  // Channel slots: wFormat 0 holds them last ([k..., trailing-of-format-1,
  // leading-of-format-1]), wFormat 1 first, wFormat 2 around the kernel dims.
  std::vector<int> axes;
  if (wFormat == 0) {
    axes = {spatialRank + 1, spatialRank};
  } else if (wFormat == 1) {
    axes = {0, 1};
  } else {
    axes = {0, spatialRank + 1};
  }
  for (int d = 0; d < spatialRank; ++d) axes.push_back(weightKernelAxis(spatialRank, wFormat, d));
  return axes;
}

bool convolutionChannelsFirst(const KernelSpec* row, const LongType* iArgs, int numIArgs, int spatialRank) {
  // causal_conv1d is channel-last by construction.
  if (row == nullptr || row->convolutionCausal) return false;
  // isNCHW/isNCW/isNCDHW default when the optional iArg is absent: every
  // rank-2/3 op resolves to true (channel-first) -- conv2d.cpp/deconv2d.cpp/
  // depthwiseConv2d.cpp/sconv2d.cpp/conv3d.cpp apply `isNCHW = isNCHW == 0`
  // to a default raw value of 0, and maxpool2d.cpp/avgpool2d.cpp/
  // maxpool3dnew/avgpool3dnew use a literal `: 1` default -- both resolve to
  // true. conv1d.cpp is the one exception: its default raw value is 1 (not
  // 0), and it applies the identical `isNCW = isNCW == 0` transform, so
  // conv1d's absent-iArg default resolves to FALSE (channel-last, NWC) --
  // conv1d.cpp line ~49: `INT_ARG(5) : 1` then `isNCW = isNCW == 0`. conv1d
  // is the only expansion-bearing (non-NONE) CONVOLUTION row at spatial
  // rank 1, so gating this default on `spatialRank == 1` is equivalent to
  // gating it on the op identity without keying off the op's name string.
  constexpr LongType kConv1dDefaultRawIsNCW = 1;
  constexpr LongType kConv2dPlusDefaultRawIsNCHW = 0;
  const int layoutIArg = convolutionLayoutIArg(row, spatialRank);
  if (iArgs != nullptr && numIArgs > layoutIArg) return iArgs[layoutIArg] == 0;
  return (spatialRank == 1 ? kConv1dDefaultRawIsNCW : kConv2dPlusDefaultRawIsNCHW) == 0;
}

ConvolutionContract describeConvolutionContract(const KernelSpec* row, const LongType* iArgs, int numIArgs,
                                                 const std::vector<LongType>& inputShape,
                                                 const std::vector<LongType>& outputShape,
                                                 const std::vector<LongType>* weightsShape, DataType inputType,
                                                 DataType weightType, DataType outputType, bool hasBiasOperand,
                                                 DataType stateType) {
  ConvolutionContract c;
  if (row == nullptr) {
    c.reason = "no KernelSpec row for this op";
    return c;
  }
  if (row->category != KernelCategory::CONVOLUTION) {
    c.reason = "row is not CONVOLUTION category";
    return c;
  }
  if (row->convolutionExpansion == ConvolutionExpansion::NONE) {
    c.reason = "row has no convolution primitive or composition";
    return c;
  }

  c.row = row;
  c.expansion = row->convolutionExpansion;
  c.inputType = inputType;
  c.weightType = weightType;
  c.outputType = outputType;
  c.hasBias = hasBiasOperand;
  c.dataInput = row->convolutionDataInput;
  if (numIArgs > 0 && !iArgs) {
    c.reason = "convolution requires valid argument storage";
    return c;
  }
  auto iarg = [&](int idx) -> LongType { return idx >= 0 && idx < numIArgs ? iArgs[idx] : 0; };
  if (row->convolutionCausal) {
    c.temporalHistory = true;
    c.prefixCapture = row->convolutionPrefix;
    c.stateType = stateType == DataType::UNKNOWN ? inputType : stateType;
    c.rank = ConvSpatialRank::RANK_1D;
    c.isNCHW = false;
    c.padMode = ConvPadMode::CAUSAL;
    // native reads any non-zero weights format as [K,D] (helpers/cpu/causal_conv1d.cpp, helpers/cuda/causal_conv1d.cu,
    // generic/nn/causal_conv1d.cpp: `wFormat != 0`), so every value native accepts is decoded, at 64 bits, the same way
    // the adapter row (convolutionCausalAdapter, native ssm_conv) ignores its own iArgs: native delegates with {0, 0}
    const bool fixedArgs = row->convolutionCausalAdapter;
    c.wFormat = !fixedArgs && iarg(1) != 0 ? 1 : 0;
    // native applies SiLU exactly when the 64-bit activation argument equals 1 (generic/nn/causal_conv1d.cpp)
    c.activation = !fixedArgs && iarg(0) == 1 ? 1 : 0;
    // generic/nn/causal_conv1d.cpp DECLARE_TYPES admits {ALL_FLOATS, ALL_INTS} and the op body auto-casts each integer
    // operand to its own floating compute type before its float-only kernel runs: x (and the bias, which must share
    // x's dtype), the weights and the carried state independently. The decode states those compute types once; the
    // fold, the state and the output run in them, and the lowering widens an integer element through the same cast.
    const auto temporalStorage = [](DataType type) {
      return isNativeFloatStorage(type) || elementTypeInfo(type).isInteger();
    };
    if (!temporalStorage(inputType) || !temporalStorage(weightType) || !temporalStorage(c.stateType)) {
      c.reason = "temporal convolution requires native floating or integer storage for its data, weights and state";
      return c;
    }
    c.inputCompute = DataTypeUtils::pickFloatingType(inputType);
    c.weightCompute = DataTypeUtils::pickFloatingType(weightType);
    c.stateCompute = DataTypeUtils::pickFloatingType(c.stateType);
    if (!isNativeFloatStorage(c.inputCompute) || !isNativeFloatStorage(c.weightCompute) ||
        !isNativeFloatStorage(c.stateCompute) || outputType != c.inputCompute) {
      c.reason = "temporal convolution's output must be its data's floating compute type "
                 "(DataTypeUtils::pickFloatingType of the data)";
      return c;
    }
    if (inputShape.size() != 3 || !weightsShape || weightsShape->size() != 2) {
      c.reason = "temporal convolution requires [B,L,D] data and [D,K] or [K,D] weights";
      return c;
    }
    c.kernel[0] = extentAt(*weightsShape, c.wFormat == 0 ? 1 : 0);
    if (outputShape.size() != 3) {
      c.reason = "temporal convolution output must retain [B,L,D] shape";
      return c;
    }
    for (int d = 0; d < 3; ++d)
      if (extentAt(inputShape, d) != extentAt(outputShape, d)) {
        c.reason = "temporal convolution output must match its input shape";
        return c;
      }
    if (c.kernel[0] < 1 || extentAt(*weightsShape, c.wFormat == 0 ? 0 : 1) != extentAt(inputShape, 2)) {
      c.reason = "temporal convolution kernel/channel extent is invalid";
      return c;
    }
    const LongType dilation = (!fixedArgs && numIArgs > 2) ? iarg(2) : 1;
    if (dilation < 1) {
      c.reason = "temporal convolution dilation must be >= 1";
      return c;
    }
    c.dilation[0] = dilation;
    c.padBefore[0] = (c.kernel[0] - 1) * dilation;
    c.padAfter[0] = 0;
    // Native's AccT: simdOps::AggregateType<promote_type3<X, W, S>> over the COMPUTE types -- double when any of the
    // three is double, float otherwise (HALF and BFLOAT16 aggregate in float).
    c.accumulatorType = doubleOrFloat32Accumulator({c.inputCompute, c.weightCompute, c.stateCompute});
    if (!row->convolutionEpilogue) {
      c.reason = "temporal convolution has no row-authored epilogue";
      return c;
    }
    // The activation is the op's own static iArg: native applies it exactly when `activation == 1`, so the row's
    // authored graph is part of the program only then and no scalar selects it at run time.
    if (c.activation == 1) c.epilogue = row->convolutionEpilogue(elementTypeInfo(c.accumulatorType).valueBits);
    return c;
  }
  if (c.expansion == ConvolutionExpansion::IM2COL || c.expansion == ConvolutionExpansion::COL2IM) {
    const bool unpack = c.expansion == ConvolutionExpansion::COL2IM;
    const std::vector<LongType>& image = unpack ? outputShape : inputShape;
    const std::vector<LongType>& columns = unpack ? inputShape : outputShape;
    if (image.size() != 4 || columns.size() != 6 || numIArgs < 9) {
      c.reason = "column transform requires rank-4 image, rank-6 columns and nine arguments";
      return c;
    }
    c.rank = ConvSpatialRank::RANK_2D;
    c.isNCHW = true;
    const bool kernelFromColumns = row->convolutionKernelFromColumns;
    c.padMode = iarg(8) > 0 ? ConvPadMode::SAME : ConvPadMode::VALID;
    for (int d = 0; d < 2; ++d) {
      c.kernel[d] = kernelFromColumns ? extentAt(columns, 2 + d) : iarg(d);
      c.stride[d] = iarg((kernelFromColumns ? 0 : 2) + d);
      c.dilation[d] = iarg(6 + d);
      c.padBefore[d] = iarg((kernelFromColumns ? 2 : 4) + d);
      if (c.kernel[d] <= 0 || c.stride[d] <= 0 || c.dilation[d] <= 0) {
        c.reason = "column-transform kernel, stride and dilation must be positive";
        return c;
      }
      if (c.padMode == ConvPadMode::SAME) {
        const LongType imageExtent = extentAt(image, 2 + d);
        const LongType columnExtent = extentAt(columns, 4 + d);
        const LongType total = (columnExtent - 1) * c.stride[d] + (c.kernel[d] - 1) * c.dilation[d] + 1 - imageExtent;
        c.padBefore[d] = total > 0 ? total / 2 : 0;
        c.padAfter[d] = total > 0 ? total - c.padBefore[d] : 0;
      } else c.padAfter[d] = c.padBefore[d];
    }
    c.accumulatorType = inputType;
    return c;
  }

  // Spatial rank from the input operand's own rank (batch + channel are the
  // only non-spatial axes in every conv/pool layout, NCHW or NHWC alike) --
  // never from the op's name.
  const LongType inRank = static_cast<LongType>(inputShape.size());
  const int spatialRank = row->convolutionSpatialRank > 0 ? row->convolutionSpatialRank : static_cast<int>(inRank) - 2;
  if (spatialRank < 1 || spatialRank > kConvMaxSpatialDims) {
    c.reason = "input rank does not resolve to a 1D/2D/3D spatial convolution";
    return c;
  }
  c.rank = static_cast<ConvSpatialRank>(spatialRank);

  // Grouped iArg layout verified directly against native: conv1d.cpp
  // ([kW,sW,pW,dW,isSameMode,isNCW?,wFormat?]), conv2d.cpp/deconv2d.cpp/
  // depthwiseConv2d.cpp/sconv2d.cpp ([kH,kW,sH,sW,pH,pW,dH,dW,isSameMode,
  // isNCHW?,wFormat?]), conv3d.cpp ([kD,kH,kW,sD,sH,sW,pD,pH,pW,dD,dH,dW,
  // isSameMode,isNCDHW?,wFormat?]), maxpool2d.cpp/avgpool2d.cpp
  // ([kH,kW,sH,sW,pH,pW,dH,dW,isSameMode,extraParam0(avg only),isNCHW?]),
  // maxpool3dnew/avgpool3dnew follow the identical rank-3 pooling layout.
  const int r = spatialRank;
  const bool pooling = isPooling(c.expansion);
  const bool avg = isAvgPool(c.expansion);
  if (inRank != r + 2 || static_cast<LongType>(outputShape.size()) != r + 2 || numIArgs < 4 * r + 1) {
    c.reason = "convolution ranks or grouped spatial arguments disagree with the row";
    return c;
  }
  // Every documented weight layout (ConvolutionWeightAxes.h) is spatial rank plus two; a weights operand of any
  // other rank cannot carry the kernel and channel axes the decode reads from it.
  if (!pooling && weightsShape != nullptr && static_cast<int>(weightsShape->size()) != r + 2) {
    c.reason = "convolution weights rank must be spatial rank plus two";
    return c;
  }

  LongType rawKernel[kConvMaxSpatialDims] = {0, 0, 0};
  for (int d = 0; d < r; ++d) rawKernel[d] = iarg(d);
  for (int d = 0; d < r; ++d) c.stride[d] = iarg(r + d);
  LongType rawPad[kConvMaxSpatialDims] = {0, 0, 0};
  for (int d = 0; d < r; ++d) rawPad[d] = iarg(2 * r + d);
  for (int d = 0; d < r; ++d) c.dilation[d] = iarg(3 * r + d);
  const LongType isSameModeRaw = iarg(4 * r);
  if (samePaddingFlagIsBool(c.expansion) || row->convolutionSameModeIsBool) {
    c.padMode = isSameModeRaw != 0 ? ConvPadMode::SAME : ConvPadMode::VALID;
  } else {
    c.padMode = isSameModeRaw == 1 ? ConvPadMode::SAME : (isSameModeRaw == 2 ? ConvPadMode::CAUSAL : ConvPadMode::VALID);
  }
  // The padding solvers below receive the DECODED mode, never the raw iArg,
  // so a bool-flag row's nonzero value reaches them as SAME exactly as its
  // native `if (isSameMode) calcPadding...(...)` default-SAME call does.
  const int paddingMode = static_cast<int>(c.padMode);

  const int afterSameMode = convolutionLayoutIArg(row, r);
  if (pooling && avg) {
    c.avgPoolIncludePad = iarg(4 * r + 1) == 1;
    c.avgPoolDivides = iarg(4 * r + 1) == 0 || iarg(4 * r + 1) == 1;
  }
  if (c.expansion == ConvolutionExpansion::PNORM_POOL || c.expansion == ConvolutionExpansion::PNORM_POOL_BP) {
    c.pnorm = static_cast<int>(iarg(4 * r + 1));
    if (numIArgs < 4 * r + 2 || c.pnorm <= 0) {
      c.reason = "p-norm pooling requires a positive integer exponent";
      return c;
    }
  }
  c.isNCHW = convolutionChannelsFirst(row, iArgs, numIArgs, r);
  if (!pooling && numIArgs > afterSameMode + 1) {
    c.wFormat = static_cast<int>(iarg(afterSameMode + 1));
  }
  // Only the three documented weight layouts exist (ConvolutionUtils::inChannels/outChannels throw on any
  // other ordinal); decline rather than let a consumer index a nonexistent layout.
  if (c.wFormat < 0 || c.wFormat > 2) {
    c.reason = "convolution weight format must be 0, 1 or 2";
    return c;
  }

  // Resolve kernel[] from the weights operand when the op's own kernel iArg
  // was <= 0 (pooling ops always carry an explicit positive kernel iArg --
  // they have no weights operand to fall back to).
  for (int d = 0; d < r; ++d) {
    c.kernel[d] = pooling ? rawKernel[d] : resolveKernelDim(rawKernel[d], weightsShape, r, c.wFormat, d);
    if (c.kernel[d] <= 0 || c.stride[d] <= 0 || c.dilation[d] <= 0) {
      c.reason = "convolution kernel, stride and dilation must be positive";
      return c;
    }
  }

  // Resolve padBefore/padAfter. VALID passes the explicit pad iArg through
  // unchanged on both sides (ConvolutionUtils::calcPadding2D/3D's own VALID
  // branch leaves the caller-supplied value untouched); SAME/CAUSAL replace
  // it with the centered/left-only computed value via the exact native
  // formula (ConvolutionUtils::calcPadding2D for rank 1/2, calcPadding3D for
  // rank 3 -- conv1d/causal_conv1d reduce to calcPadding2D with the H
  // dimension pinned to 1/0/1, mirroring conv1d.cpp's own internal reshape
  // to a 4D [bS,1,iW,iC] tensor before calling the 2D conv path).
  if (c.padMode == ConvPadMode::VALID) {
    for (int d = 0; d < r; ++d) {
      c.padBefore[d] = rawPad[d];
      c.padAfter[d] = rawPad[d];
    }
  } else if (r <= 2) {
    const int hAxisIn = c.isNCHW ? 2 : 1;
    const int wAxisIn = c.isNCHW ? 3 : 2;
    const int hAxisOut = c.isNCHW ? 2 : 1;
    const int wAxisOut = c.isNCHW ? 3 : 2;
    LongType iH = 1, iW = 1, oH = 1, oW = 1;
    if (r == 2) {
      iH = extentAt(inputShape, hAxisIn);
      iW = extentAt(inputShape, wAxisIn);
      oH = extentAt(outputShape, hAxisOut);
      oW = extentAt(outputShape, wAxisOut);
    } else {  // r == 1: reduce to the 2D formula with H pinned (conv1d's own approach)
      iW = c.isNCHW ? extentAt(inputShape, 2) : extentAt(inputShape, 1);
      oW = c.isNCHW ? extentAt(outputShape, 2) : extentAt(outputShape, 1);
    }
    // deconv2d/deconv2d_bp solve for padding with input/output roles swapped
    // relative to an ordinary forward convolution (deconv2d.cpp's own
    // isSameMode branches call calcPaddingDeconv2D, never calcPadding2D --
    // helpers/convolutions.h's own comment on calcPaddingDeconv2D documents
    // the swap). Every other rank-1/2 expansion uses the ordinary formula.
    const bool transposedRoles = isDeconv(c.expansion);
    LongType pH = rawPad[0], pW = r == 2 ? rawPad[1] : rawPad[0];
    const bool clampedSame = paddingMode == 1 && clampsSamePadding(c.expansion);
    const auto clampedSamePad = [&](LongType out, LongType in, int d) -> LongType {
      const LongType effectiveKernel = (c.kernel[d] - 1) * c.dilation[d] + 1;
      return std::max<LongType>(0, (out - 1) * c.stride[d] + effectiveKernel - in) / 2;
    };
    if (clampedSame) {
      if (r == 2) {
        c.padBefore[0] = clampedSamePad(oH, iH, 0);
        c.padBefore[1] = clampedSamePad(oW, iW, 1);
      } else {
        c.padBefore[0] = clampedSamePad(oW, iW, 0);
      }
    } else if (r == 2) {
      if (transposedRoles) {
        ops::ConvolutionUtils::calcPaddingDeconv2D(pH, pW, oH, oW, iH, iW, c.kernel[0], c.kernel[1], c.stride[0],
                                                    c.stride[1], c.dilation[0], c.dilation[1], paddingMode);
      } else {
        ops::ConvolutionUtils::calcPadding2D(pH, pW, oH, oW, iH, iW, c.kernel[0], c.kernel[1], c.stride[0],
                                              c.stride[1], c.dilation[0], c.dilation[1], paddingMode);
      }
      c.padBefore[0] = pH;
      c.padBefore[1] = pW;
    } else {
      LongType dummyPH = 0;
      ops::ConvolutionUtils::calcPadding2D(dummyPH, pW, /*oH*/ 1, oW, /*iH*/ 1, iW, /*kH*/ 1, c.kernel[0],
                                            /*sH*/ 1, c.stride[0], /*dH*/ 1, c.dilation[0], paddingMode);
      c.padBefore[0] = pW;
    }
    for (int d = 0; d < r; ++d) c.padAfter[d] = c.padBefore[d];
  } else if (r == 3) {
    const int dAxisIn = c.isNCHW ? 2 : 1;
    const int hAxisIn = c.isNCHW ? 3 : 2;
    const int wAxisIn = c.isNCHW ? 4 : 3;
    const LongType iD = extentAt(inputShape, dAxisIn);
    const LongType iH = extentAt(inputShape, hAxisIn);
    const LongType iW = extentAt(inputShape, wAxisIn);
    const LongType oD = extentAt(outputShape, dAxisIn);
    const LongType oH = extentAt(outputShape, hAxisIn);
    const LongType oW = extentAt(outputShape, wAxisIn);
    LongType pD = rawPad[0], pH = rawPad[1], pW = rawPad[2];
    const bool transposed = isDeconv(c.expansion);
    ops::ConvolutionUtils::calcPadding3D(pD, pH, pW, transposed ? iD : oD, transposed ? iH : oH,
                                          transposed ? iW : oW, transposed ? oD : iD,
                                          transposed ? oH : iH, transposed ? oW : iW, c.kernel[0], c.kernel[1], c.kernel[2],
                                          c.stride[0], c.stride[1], c.stride[2], c.dilation[0], c.dilation[1],
                                          c.dilation[2], paddingMode);
    c.padBefore[0] = pD;
    c.padBefore[1] = pH;
    c.padBefore[2] = pW;
    for (int d = 0; d < r; ++d) c.padAfter[d] = c.padBefore[d];
  } else {
    c.reason = "cannot resolve SAME/CAUSAL padding without both input and output shapes";
    return c;
  }

  // Vendor primitives consume both sides, unlike native's index loops,
  // which only need the before offset. Derive the actual trailing border.
  if (c.padMode != ConvPadMode::VALID) {
    const bool transposed = isDeconv(c.expansion);
    for (int d = 0; d < r; ++d) {
      const int axis = c.isNCHW ? d + 2 : d + 1;
      const LongType in = extentAt(transposed ? outputShape : inputShape, axis);
      const LongType out = extentAt(transposed ? inputShape : outputShape, axis);
      const LongType total = (out - 1) * c.stride[d] + (c.kernel[d] - 1) * c.dilation[d] + 1 - in;
      c.padAfter[d] = c.padMode == ConvPadMode::CAUSAL ? 0 : (total > c.padBefore[d] ? total - c.padBefore[d] : 0);
    }
  }
  if (isDepthwiseLike(c.expansion) && weightsShape != nullptr) {
    // depthwiseConv2d.cpp reads this axis (indWmC) as mC directly; the
    // output's oC = iC*mC is never stored in the weights tensor. The output
    // channel extent is the last weights axis for wFormat 0 and the leading
    // one for wFormat 1 and 2.
    const LongType outCh = extentAt(*weightsShape, c.wFormat == 0 ? -1 : 0);
    c.depthMultiplier = outCh > 0 ? static_cast<int>(outCh) : 1;
  }
  // Every non-pooling expansion here (im2col + GEMM, grouped im2col + GEMM,
  // GEMM + col2im, separable, and their _BP forms) contracts through native's
  // MmulHelper GEMM, so it accumulates where that GEMM does. The region states
  // it as its accumulator (`types`), and bindTypes makes it the compute type. A
  // pool has no contraction and states its own window compute type instead.
  if (!pooling) c.accumulatorType = matmulGemmAccumulator(inputType, weightType, outputType);

  // UINT8/INT8 data x INT8 weights into a floating output on a form the
  // integer-accumulation decode serves (a forward 2D expansion,
  // QuantizedConvolutionContract.h) is that contract, not a GEMM promotion:
  // int32 accumulator, FLOAT32 output, and the term bound decided in exactly
  // one place, so this admission and the lane lowering it can never disagree.
  // Native takes that branch on the same condition (conv2d.cpp: the pair AND a
  // floating output). Every OTHER INT8 x INT8 call -- an integer output on a
  // forward 2D row (conv2d's one-integer-type product), the _bp forms, conv3d,
  // deconv3d, the _tf rows, im2col/col2im -- falls through to the GEMM
  // promotion's integer schedule above: native contracts those rows through
  // MmulHelper's GEMM, which accumulates INT8 x INT8 in AggregateType's INT32
  // and writes the join type (INT8, wrapped), the exact semantics deconv3d_tf's
  // integer parity test proved (Deconv3dTfIntegerLaneParityTest). Bias and
  // pointwise dtypes are unknown here; a lane re-describes with its wired
  // operands.
  if (!pooling && c.rank == ConvSpatialRank::RANK_2D && isQuantizableForwardExpansion(c.expansion) &&
      isQuantizedConvolutionPair(inputType, weightType) && isNativeFloatStorage(outputType)) {
    const QuantizedConvolutionAccumulation q =
        describeQuantizedConvolution(c, row->name.c_str(), inputShape, DataType::UNKNOWN, DataType::UNKNOWN);
    if (!q.supported()) {
      c.reason = q.reason;
      return c;
    }
    c.accumulatorType = q.accumulatorType;
  }

  return c;
}

ConvolutionBindings describeConvolutionBindings(const KernelSpec* row,
                                                const std::vector<int>& inputRanks) {
  ConvolutionBindings bindings;
  if (!row || row->category != KernelCategory::CONVOLUTION) {
    bindings.reason = "no convolution row";
    return bindings;
  }
  bindings.data = row->convolutionDataInput;
  const auto expansion = row->convolutionExpansion;
  const bool separable = expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM ||
                         expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP;
  const bool backward = expansion == ConvolutionExpansion::CONV_IM2COL_GEMM_BP ||
                        expansion == ConvolutionExpansion::DECONV_GEMM_COL2IM_BP ||
                        expansion == ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP ||
                        expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP;
  const int size = static_cast<int>(inputRanks.size());
  if (separable) {
    // Native sconv2d_bp's order is x,gradO,depthWeights,[pointWeights],[bias],
    // unlike the ordinary convolution gradient's x,weights,[bias],gradO.
    bindings.weights = backward ? 2 : 1;
    bindings.gradient = backward ? 1 : -1;
    const int optional = backward ? 3 : 2;
    if (size < optional || size > optional + 2) { bindings.reason = "separable convolution operand arity differs from its native program"; return bindings; }
    if (size > optional) {
      if (inputRanks[static_cast<size_t>(optional)] == 4) bindings.pointwise = optional;
      else bindings.bias = optional;
    }
    if (size == optional + 2) {
      if (bindings.pointwise < 0) { bindings.reason = "separable convolution's pointwise operand must have rank four"; return bindings; }
      bindings.bias = optional + 1;
    }
  } else if (backward) {
    if (size != 3 && size != 4) { bindings.reason = "convolution gradient needs data, weights, optional bias and upstream gradient"; return bindings; }
    bindings.gradient = size - 1;
    bindings.bias = size == 4 ? 2 : -1;
    const int dataSlot = bindings.data;
    if (dataSlot >= 0 && dataSlot < size && isOutputShapeOperand(inputRanks[static_cast<size_t>(dataSlot)])) {
      // conv2d_input_bp / deconv2d_tf: (gradIShape, weights, gradO) -> gradI.
      // Native builds a scratch input of the shape the vector's VALUES name
      // and runs conv2dBP for the data gradient only; there is no data tensor,
      // no bias and no weight/bias gradient output.
      if (size != 3) { bindings.reason = "an output-shape convolution gradient takes exactly shape, weights and upstream gradient"; return bindings; }
      bindings.outputShape = dataSlot;
      bindings.data = -1;
      bindings.dataGradientOutput = 0;
      return bindings;
    }
  }
  if (backward) {
    bindings.dataGradientOutput = 0; bindings.weightGradientOutput = 1;
    if (bindings.pointwise >= 0) bindings.pointwiseGradientOutput = 2;
    if (bindings.bias >= 0) bindings.biasGradientOutput = bindings.pointwise >= 0 ? 3 : 2;
    return bindings;
  }
  if (separable) return bindings;
  if (row->convolutionCausal) {
    ops::helpers::CausalConv1dInputRoles roles;
    ops::helpers::resolveCausalConv1dInputRoles(static_cast<int>(inputRanks.size()),
        [&](int i) { return inputRanks[static_cast<size_t>(i)]; },
        roles, &bindings.reason);
    bindings.bias = roles.bias;
    bindings.history = roles.stateIn;
    bindings.length = roles.actualLen;
    // the adapter row keeps only the convolution output: the state native ssm_conv discards is not a row output
    bindings.historyOutput = row->convolutionCausalAdapter ? -1 : 1;
    if (row->convolutionPrefix) {
      // causal_conv1d_with_prefix: "an INT64 actualLen scalar input is required" (generic/nn/causal_conv1d.cpp).
      if (bindings.reason.empty() && roles.actualLen < 0)
        bindings.reason = "causal_conv1d_with_prefix requires its INT64 actualLen operand";
      bindings.prefixOutput = 2;
    }
  } else if (row->convolutionExpansion == ConvolutionExpansion::IM2COL ||
             row->convolutionExpansion == ConvolutionExpansion::COL2IM || isPooling(row->convolutionExpansion)) {
    bindings.weights = -1;
    // MAX_POOL_BP/AVG_POOL_BP are pooling, not one of the CONV/DECONV/DEPTHWISE/
    // SEPARABLE *_BP expansions `backward` above recognizes, so they fall
    // through to this branch instead of the x/weights/[bias]/gradO binding
    // logic above -- correctly, since pooling has no weights. But that left
    // bindings.gradient/dataGradientOutput at their default -1 for a pool
    // gradient row, which RowDispatch.cpp projects into the window region's
    // "extended_roles" attribute; WindowRegion::forwardOnly() reads all-(-1)
    // extended roles as "forward only" regardless of the row's real
    // direction, so decodeWindowPoolKind() told every vendor's shared POOL
    // capability() check (oneDNN/cuDNN/MIOpen) a backward pool row was
    // forward-only, which expects 1 data operand instead of the 2 the row
    // actually supplies (x, gradO) and declines. Bind them explicitly here,
    // matching WindowInvocation.h's own bp convention: input[1] is the
    // upstream gradient (gradO), output[0] is the data gradient (gradI).
    if (row->convolutionExpansion == ConvolutionExpansion::MAX_POOL_BP ||
        row->convolutionExpansion == ConvolutionExpansion::AVG_POOL_BP ||
        row->convolutionExpansion == ConvolutionExpansion::PNORM_POOL_BP) {
      bindings.gradient = 1;
      bindings.dataGradientOutput = 0;
    }
  } else if (inputRanks.size() > 2) bindings.bias = 2;
  return bindings;
}

ConvMaxPoolBackwardScratch describeMaxPoolBackwardScratch(const ConvolutionContract& contract,
                                                            const std::vector<LongType>& gradOutputShape) {
  ConvMaxPoolBackwardScratch s;
  if (!contract.supported() || contract.expansion != ConvolutionExpansion::MAX_POOL_BP ||
      gradOutputShape.empty()) {
    return s;
  }
  // Shape is already resolved here, so slotCount/elementsPerSlot/dtype are
  // all known at once -- see ConvMaxPoolBackwardScratch's own doc comment
  // for why this differs from DenseRecurrenceContract/ScatterUpdateContract's
  // describe-time/lane-time split.
  LongType elements = 1;
  for (const LongType extent : gradOutputShape) elements *= extent;
  s.scratchRequest.slotCount = 1;
  s.scratchRequest.elementsPerSlot = elements;
  s.scratchRequest.dtype = DataType::INT32;
  return s;
}

size_t ConvMaxPoolBackwardScratch::scratchBytes() const {
  if (!scratchRequest.needed()) return 0;
  return static_cast<size_t>(scratchRequest.totalElements()) * DataTypeUtils::sizeOfElement(scratchRequest.dtype);
}

// The logical column stage is shared by every lane, including columns held
// in permuted/strided scratch views by a contraction. Storage addressing is
// deliberately absent: TAKE is the only operation that touches an operand.
ConvolutionColumnProgram convolutionColumnProgramOf(const ConvolutionContract& c,
    const std::vector<LongType>& image, const std::vector<LongType>& columns,
    DataType storage, bool reverse, double padding) {
  ConvolutionColumnProgram p;
  p.reverse = reverse;
  p.storage = storage;
  auto reject = [&](const std::string& reason) { p.rejection = reason; return p; };
  // Native im2col/col2im dispatch SD_COMMON_TYPES on both CPU and CUDA (helpers/{cpu,cuda}/{im2col,col2im}):
  // every float, every fixed-width integer and bool. im2col moves elements and writes the padding value
  // converted to the storage; col2im adds overlapping taps in the storage type.
  const ElementTypeInfo& storageInfo = elementTypeInfo(storage);
  const bool real = isNativeFloatStorage(storage);
  const bool integral = storageInfo.isBool() || storageInfo.isInteger();
  // An integer `*image += *column` is C++'s promoted add stored back into the storage: BOOL and the narrow
  // integers add in INT32, the 32- and 64-bit ones in themselves, and the store wraps.
  p.accumulator = floatAccumulatorOf(storage, integral ? FloatAccumulatorPolicy::INTEGER_PROMOTING
                                                       : FloatAccumulatorPolicy::WIDEN_HALF_BF16);
  // The padding value in the storage's own domain, as native's conversion of zeroPadVal to T leaves it: any
  // nonzero value is true, and an integer drops the fraction.
  p.padding = !integral ? padding : storage == DataType::BOOL ? (padding != 0.0 ? 1.0 : 0.0) : std::trunc(padding);
  if (!c.reason.empty()) return reject(c.reason);
  if (!real && !integral) return reject("column program storage is outside native SD_COMMON_TYPES");
  const int spatial = static_cast<int>(c.rank);
  if (spatial < 1 || spatial > kConvMaxSpatialDims || image.size() != static_cast<size_t>(2 + spatial) ||
      columns.size() != static_cast<size_t>(2 + 2 * spatial))
    return reject("column program needs [N,C,I...] and [N,C,K...,O...] logical views");
  if (image[0] != columns[0] || image[1] != columns[1])
    return reject("column program image/columns batch and channel axes differ");
  auto elements = [](const std::vector<LongType>& dims, LongType& n) {
    n = 1;
    for (LongType d : dims) {
      if (d < 0 || (d != 0 && n > std::numeric_limits<LongType>::max() / d)) return false;
      n *= d;
    }
    return true;
  };
  LongType imageElements, columnElements;
  if (!elements(image, imageElements) || !elements(columns, columnElements))
    return reject("column program has a negative extent or overflowing element count");
  p.positions = reverse ? imageElements : columnElements;
  p.emptySource = (reverse ? columnElements : imageElements) == 0;
  p.rounds = 1;
  for (int d = 0; d < spatial; ++d) {
    if (c.kernel[d] <= 0 || c.stride[d] <= 0 || c.dilation[d] <= 0 || columns[2 + d] != c.kernel[d])
      return reject("column program needs positive matching kernel, stride and dilation");
    if (p.rounds > std::numeric_limits<LongType>::max() / c.kernel[d])
      return reject("column program kernel volume overflows");
    p.rounds *= c.kernel[d];
  }
  if (p.positions == 0 || p.emptySource) return p;

  ExprGraph& g = p.address;
  const Expr position = g.input(0);
  const Expr round = g.input(1);
  auto coords = [&](Expr flat, const std::vector<LongType>& dims) {
    std::vector<Expr> result(dims.size(), g.c(0.0));
    for (int d = static_cast<int>(dims.size()) - 1; d >= 0; --d) {
      const Expr q = flat / static_cast<double>(dims[d]);
      result[d] = flat - q * static_cast<double>(dims[d]);
      flat = q;
    }
    return result;
  };
  const auto out = coords(position, reverse ? image : columns);
  std::vector<Expr> source{out[0], out[1]};
  Expr valid = eq(g.c(0.0), g.c(0.0));
  if (!reverse) {
    // ConvolutionTemplates.h's one forward tap formula, over ExprGraphLane --
    // the SAME instantiation ConvolutionSchedule.cpp's implicit-GEMM gather uses.
    ExprGraphLane lane{g};
    for (int d = 0; d < spatial; ++d) {
      const Expr base = forwardTapBase(lane, out[2 + spatial + d], c.stride[d], c.padBefore[d]);
      const Expr x = forwardTapPosition(lane, base, out[2 + d], c.dilation[d]);
      valid = logicalAnd(valid, logicalAnd(x >= 0.0, x < static_cast<double>(image[2 + d])));
      source.push_back(x);
    }
  } else {
    std::vector<LongType> kernel(c.kernel, c.kernel + spatial);
    const auto tap = coords(round, kernel);
    std::vector<Expr> window;
    for (int d = 0; d < spatial; ++d) {
      // Native col2im visits output windows in ascending C order. The tap
      // map is decreasing in the window coordinate, so reflect each tap
      // before taking the quotient -- never reverse the native fold.
      const Expr k = g.c(static_cast<double>(c.kernel[d] - 1)) - tap[d];
      const Expr numerator = out[2 + d] + static_cast<double>(c.padBefore[d]) -
                             k * static_cast<double>(c.dilation[d]);
      const Expr o = numerator / static_cast<double>(c.stride[d]);
      const Expr divisible = eq(numerator - o * static_cast<double>(c.stride[d]), g.c(0.0));
      valid = logicalAnd(valid, logicalAnd(divisible,
          logicalAnd(numerator >= 0.0, o < static_cast<double>(columns[2 + spatial + d]))));
      source.push_back(k);
      window.push_back(o);
    }
    source.insert(source.end(), window.begin(), window.end());
  }
  const auto& input = reverse ? columns : image;
  Expr offset = g.c(0.0);
  for (size_t d = 0; d < input.size(); ++d) offset = offset * static_cast<double>(input[d]) + source[d];
  // TAKE never observes an invalid position, even on speculative/vector
  // execution: select the safe address before loading, not after it.
  g.setRoot(select(valid, offset, g.c(0.0)));
  g.addOutput(valid);
  // A bool sum is "any tap set" (bool += bool converts the promoted sum back to bool): a + b - a * b over
  // {0, 1} stays in {0, 1}, so the store back to BOOL never depends on how a lane narrows a count.
  p.add = storage == DataType::BOOL
              ? exprGraphOf([](ExprGraph& any) {
                  return any.input(0) + any.input(1) - any.input(0) * any.input(1);
                })
              : exprGraphOf([](ExprGraph& sum) { return sum.input(0) + sum.input(1); });
  return p;
}

KernelStages convolutionColumnStagesOf(const ConvolutionColumnProgram& p) {
  KernelStages plan;
  plan.rejection = p.rejection;
  if (plan.ok()) plan.stages.push_back(KernelStage{0, -1, p.positions, 0, {}});
  return plan;
}

}  // namespace kernelspec
}  // namespace sd
