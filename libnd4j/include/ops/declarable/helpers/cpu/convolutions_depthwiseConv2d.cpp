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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 18.09.2018
//
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/addBias.h>
#include <ops/declarable/helpers/col2im.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/convolution_compute_target.h>
#include <ops/declarable/helpers/im2col.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>
#if NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_sconv2d)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {

namespace {

inline bool depthwiseIsDenseC_(NDArray* arr) {
  return arr != nullptr && arr->ordering() == 'c' && shape::isDenseRowMajor(arr->shapeInfo());
}

template <typename Fn>
void depthwiseRunSpinOrParallel_(LongType totalTasks, LongType totalWork, Fn&& fn) {
  if (totalTasks <= 0) return;
  if (totalTasks <= 1 || totalWork <= 8192) {
    fn(0, totalTasks);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType totalTasks;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->totalTasks / c->numTasks;
    const LongType rem = c->totalTasks % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalWork <= 131072) {
    const int numTasks = static_cast<int>(std::min<LongType>({totalTasks, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalTasks, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(totalTasks, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalTasks, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto ompFunc = PRAGMA_THREADS_FOR {
    fn(start, stop);
  };
  samediff::Threads::parallel_for(ompFunc, 0, totalTasks, 1);
}

template <typename T>
bool depthwiseConv2dCpuDirectNchw_(NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                                   LongType bS, LongType iC, LongType iH, LongType iW,
                                   LongType mC, LongType oC, LongType oH, LongType oW,
                                   LongType kH, LongType kW, LongType sH, LongType sW,
                                   LongType pH, LongType pW, LongType dH, LongType dW,
                                   int wFormat) {
  if (wFormat < 0 || wFormat > 2) return false;
  if (!depthwiseIsDenseC_(input) || !depthwiseIsDenseC_(weights) || !depthwiseIsDenseC_(output)) return false;
  if (bias != nullptr && (!depthwiseIsDenseC_(bias) || bias->lengthOf() != oC)) return false;

  const T* inPtr = input->bufferAsT<T>();
  const T* wPtr = weights->bufferAsT<T>();
  const T* bPtr = bias != nullptr ? bias->bufferAsT<T>() : nullptr;
  T* outPtr = output->bufferAsT<T>();

  const LongType inSpatial = iH * iW;
  const LongType outSpatial = oH * oW;
  const LongType totalOutCh = bS * oC;
  const LongType totalWork = totalOutCh * outSpatial * kH * kW;

  if (kH == 1 && iH == 1 && oH == 1 && pH == 0 && sH == 1) {
    // 1D NCHW depthwise conv (e.g. TTS/audio conv1d groups==channels): zero-alloc cache-hot inner loop.
    const LongType wTapStride = (wFormat == 0) ? (iC * mC) : (wFormat == 1 ? 1 : iC);
    depthwiseRunSpinOrParallel_(totalOutCh, totalWork, [&](LongType chStart, LongType chEnd) {
      for (LongType bo = chStart; bo < chEnd; ++bo) {
        const LongType b = bo / oC;
        const LongType oc = bo - b * oC;
        const LongType ic = oc / mC;
        const LongType m = oc - ic * mC;
        const T* inRow = inPtr + (b * iC + ic) * iW;
        T* outRow = outPtr + bo * oW;
        const T biasVal = bPtr != nullptr ? bPtr[oc] : static_cast<T>(0);
        const LongType wBase = (wFormat == 0)
            ? (ic * mC + m)
            : (wFormat == 1 ? ((m * iC + ic) * kW) : (m * kW * iC + ic));
        const T* wCh = wPtr + wBase;

        // Compute interior [owStart, owEnd) where all kW taps are guaranteed in-bounds.
        const LongType maxSpan = (kW - 1) * dW;
        LongType owInteriorStart = (pW > 0) ? ((pW + sW - 1) / sW) : 0;
        if (owInteriorStart > oW) owInteriorStart = oW;
        LongType owInteriorEnd = 0;
        if (iW > maxSpan) {
          const LongType maxIw0 = iW - 1 - maxSpan;
          owInteriorEnd = (maxIw0 + pW >= 0) ? ((maxIw0 + pW) / sW + 1) : 0;
          if (owInteriorEnd > oW) owInteriorEnd = oW;
        }
        if (owInteriorEnd < owInteriorStart) owInteriorEnd = owInteriorStart;

        auto evalBoundary = [&](LongType ow) {
          T acc = biasVal;
          const LongType iw0 = ow * sW - pW;
          for (LongType kw = 0; kw < kW; ++kw) {
            const LongType iw = iw0 + kw * dW;
            if (static_cast<uint64_t>(iw) < static_cast<uint64_t>(iW)) {
              acc += inRow[iw] * wCh[kw * wTapStride];
            }
          }
          outRow[ow] = acc;
        };

        for (LongType ow = 0; ow < owInteriorStart; ++ow) evalBoundary(ow);
        if (owInteriorStart < owInteriorEnd) {
          // Initialize interior output with bias then accumulate per tap so inner loop over ow vectorizes cleanly.
          for (LongType ow = owInteriorStart; ow < owInteriorEnd; ++ow) outRow[ow] = biasVal;
          if (sW == 1) {
            for (LongType kw = 0; kw < kW; ++kw) {
              const T wv = wCh[kw * wTapStride];
              const T* src = inRow + (owInteriorStart - pW + kw * dW);
              T* dst = outRow + owInteriorStart;
              const LongType len = owInteriorEnd - owInteriorStart;
              for (LongType j = 0; j < len; ++j) {
                dst[j] += src[j] * wv;
              }
            }
          } else {
            for (LongType kw = 0; kw < kW; ++kw) {
              const T wv = wCh[kw * wTapStride];
              const LongType offset = kw * dW - pW;
              for (LongType ow = owInteriorStart; ow < owInteriorEnd; ++ow) {
                outRow[ow] += inRow[ow * sW + offset] * wv;
              }
            }
          }
        }
        for (LongType ow = owInteriorEnd; ow < oW; ++ow) evalBoundary(ow);
      }
    });
    return true;
  }

  // General 2D NCHW direct depthwise conv: zero-alloc parallel over (b, oc).
  depthwiseRunSpinOrParallel_(totalOutCh, totalWork, [&](LongType chStart, LongType chEnd) {
    for (LongType bo = chStart; bo < chEnd; ++bo) {
      const LongType b = bo / oC;
      const LongType oc = bo - b * oC;
      const LongType ic = oc / mC;
      const LongType m = oc - ic * mC;
      const T* inPlane = inPtr + (b * iC + ic) * inSpatial;
      T* outPlane = outPtr + bo * outSpatial;
      const T biasVal = bPtr != nullptr ? bPtr[oc] : static_cast<T>(0);

      for (LongType oh = 0; oh < oH; ++oh) {
        T* outRow = outPlane + oh * oW;
        for (LongType ow = 0; ow < oW; ++ow) outRow[ow] = biasVal;
        const LongType ih0 = oh * sH - pH;
        for (LongType kh = 0; kh < kH; ++kh) {
          const LongType ih = ih0 + kh * dH;
          if (static_cast<uint64_t>(ih) >= static_cast<uint64_t>(iH)) continue;
          const T* inRow = inPlane + ih * iW;
          for (LongType kw = 0; kw < kW; ++kw) {
            const LongType wIdx = (wFormat == 0)
                ? (((kh * kW + kw) * iC + ic) * mC + m)
                : (wFormat == 1 ? (((m * iC + ic) * kH + kh) * kW + kw)
                                : (((m * kH + kh) * kW + kw) * iC + ic));
            const T wv = wPtr[wIdx];
            const LongType offset = kw * dW - pW;
            if (sW == 1) {
              const LongType owStart = std::max<LongType>(0, -offset);
              const LongType owEnd = std::min<LongType>(oW, iW - offset);
              for (LongType ow = owStart; ow < owEnd; ++ow) {
                outRow[ow] += inRow[ow + offset] * wv;
              }
            } else {
              for (LongType ow = 0; ow < oW; ++ow) {
                const LongType iw = ow * sW + offset;
                if (static_cast<uint64_t>(iw) < static_cast<uint64_t>(iW)) {
                  outRow[ow] += inRow[iw] * wv;
                }
              }
            }
          }
        }
      }
    }
  });
  return true;
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
static void depthwiseConv2d_(sd::graph::Context& block, NDArray* input, NDArray* weights,
                             NDArray* bias, NDArray* output, const LongType kH, const LongType kW, const LongType sH,
                             const LongType sW, LongType pH, LongType pW, const LongType dH, const LongType dW, const int paddingMode,
                             const int isNCHW, const int wFormat) {
  // input     [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  // weights   [kH, kW, iC, mC], [mC, iC, kH, kW], [mC, kH, kW, iC]
  // bias      [oC] = iC*mC
  // output    [bS, oH, oW, iC*mC] (NHWC) or [bS, iC*mC, oH, oW] (NCHW)

  // kH           filter(kernel) height
  // kW           filter(kernel) width
  // sH           strides height
  // sW           strides width
  // pH           paddings height
  // pW           paddings width
  // dH           dilations height
  // dW           dilations width
  // paddingMode  0-VALID, 1-SAME
  // isNCHW       0-NCHW,  1-NHWC

  LongType bS, iC, iH, iW, mC, oC, oH, oW;  // batch size, input channels, input height/width, channels multiplier(oC =
  // iC*mC), output channels, output height/width
  LongType indIOioC, indIiH, indWmC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWiC, indWmC, indWkH, indOoH);
  mC = weights->sizeAt(indWmC);  // channels multiplier

  std::vector<std::vector<sd::LongType>> modifColumns = {
      {1, 0, 4, 5, 2, 3},
      {iC, bS * oH * oW, kH * kW}};  // [bS,iC,kH,kW,oH,oW] -> [iC,bS,oH,oW,kH,kW] -> [iC,bS*oH*oW,kH*kW]
  std::vector<std::vector<sd::LongType>> modifOutput, modifWeights;
  std::vector<sd::LongType> outReShape;

  if (!isNCHW) {
    outReShape = {bS, oH, oW, iC, mC};  // [bS,oH,oW,iC*mC] -> [bS,oH,oW,iC,mC]
    modifOutput = {{3, 0, 1, 2, 4},
                   {iC, bS * oH * oW, mC}};             // [bS,oH,oW,iC,mC] -> [iC,bS,oH,oW,mC] -> [iC,bS*oH*oW,mC]
    std::vector<sd::LongType> perm = {0, 3, 1, 2};  // [bS,iH,iW,iC]    -> [bS,iC,iH,iW]
    input = input->permute(perm, false, false);  // [bS,iH,iW,iC]    -> [bS,iC,iH,iW]
  } else {
    outReShape = {bS, iC, mC, oH, oW};  // [bS,iC*mC,oH,oW] -> [bS,iC,mC,oH,oW]
    modifOutput = {{1, 0, 3, 4, 2},
                   {iC, bS * oH * oW, mC}};  // [bS,iC,mC,oH,oW] -> [iC,bS,oH,oW,mC] -> [iC,bS*oH*oW,mC]
  }

  if (0 == wFormat)
    modifWeights = {{2, 0, 1, 3}, {iC, kH * kW, mC}};
  else if (1 == wFormat)
    modifWeights = {{1, 2, 3, 0}, {iC, kH * kW, mC}};
  else
    modifWeights = {{3, 1, 2, 0}, {iC, kH * kW, mC}};

  // For SAME/CAUSAL padding modes, compute padding values using the TF formula.
  // NOTE: Do NOT use calcPadding2D's SAME branch here -- its symmetry adjustment
  // can produce negative padding values for stride>1 cases. Compute directly,
  // mirroring convolutions_conv2d.cpp/convolutions_conv2dBP.cpp.
  if (paddingMode == 1 || paddingMode == 2) {
    const LongType eKH = (kH - 1) * dH + 1;
    const LongType eKW = (kW - 1) * dW + 1;
    LongType totalPadH = std::max((LongType)0, (oH - 1) * sH + eKH - iH);
    LongType totalPadW = std::max((LongType)0, (oW - 1) * sW + eKW - iW);
    if (paddingMode == 1) {
      // SAME: centered padding, extra goes to bottom/right (TF convention)
      pH = totalPadH / 2;
      pW = totalPadW / 2;
    } else {
      // CAUSAL: explicit left-only padding = (kernel-1) * dilation
      pH = (kH - 1) * dH;
      pW = (kW - 1) * dW;
    }
  }

  // Direct zero-alloc NCHW CPU fast path for dense C-order float/double (eliminates 6D im2col + tensorDot).
  if (isNCHW && !sd::Environment::getInstance().isDebug() &&
      input->dataType() == weights->dataType() && input->dataType() == output->dataType() &&
      (bias == nullptr || bias->dataType() == output->dataType())) {
    if (input->dataType() == DataType::FLOAT32 &&
        depthwiseConv2dCpuDirectNchw_<float>(input, weights, bias, output,
                                             bS, iC, iH, iW, mC, oC, oH, oW,
                                             kH, kW, sH, sW, pH, pW, dH, dW, wFormat)) {
      return;
    }
    if (input->dataType() == DataType::DOUBLE &&
        depthwiseConv2dCpuDirectNchw_<double>(input, weights, bias, output,
                                              bS, iC, iH, iW, mC, oC, oH, oW,
                                              kH, kW, sH, sW, pH, pW, dH, dW, wFormat)) {
      return;
    }
  }

  std::vector<sd::LongType> colShape = {bS, iC, kH, kW, oH, oW};
  // Output channel c * mC + m is filter m of input channel c: the output's channels split in logical
  // (C) order whatever its memory order (splitting one axis always gives a view)
  NDArray columns('c', colShape, input->dataType(), input->getContext());
  // The GEMM writes the compute target (convolution_compute_target.h): the output's type joined with the data, the
  // weights and the bias, so a bias wider than the output is added at its own precision and the sum is rounded into
  // the output once. It has the output's shape and order, so the channel split below is a view of it as of output.
  helpers::ConvolutionComputeTarget target(
      output, helpers::convolutionComputeType(output->dataType(), {input, weights, bias}));
  NDArray *outputReshaped = target.get()->reshape('c', outReShape, false);
  NDArray *zero = NDArrayFactory::create(0.f, input->getContext());

  // CAUSAL (paddingMode==2) and SAME (paddingMode==1) both hand pH/pW straight to im2col, exactly
  // like VALID (paddingMode==0) does -- im2col's own index arithmetic (helpers/cpu/im2col.cpp)
  // applies the left-only/centered padding by bounds-checking each window read and writing *zero
  // for any out-of-range coordinate, with no floating-point operation of its own. There is no
  // materialized padded copy here: do not reintroduce one as a way to influence downstream
  // allocation/alignment -- that masks a real MmulHelper/tensorDot determinism bug (or a genuine
  // im2col content bug) instead of fixing it. See the DEPTHWISE_CONV2D_COLUMNS dump below (enabled
  // via Nd4j.getEnvironment().setDebug(true)) for bit-level comparison against the pad-then-VALID
  // reference when chasing non-bit-exact CAUSAL results.
  helpers::im2col(*output->getContext(), *input, columns, kH, kW, sH, sW, pH, pW, dH, dW,
                  *zero);  // [bS, iC, iH, iW] is convoluted to [bS, iC, kH, kW, oH, oW]

  if (sd::Environment::getInstance().isDebug()) {
    columns.printIndexedBuffer(("DEPTHWISE_CONV2D_COLUMNS paddingMode=" + std::to_string(paddingMode) +
                                 " pH=" + std::to_string(pH) + " pW=" + std::to_string(pW)).c_str());
  }

  MmulHelper::tensorDot(&columns, weights, outputReshaped, modifColumns, modifWeights,
                        modifOutput);  // [iC, bS*oH*oW, kW*kH] x [iC, kH*kW, mC] = [iC, bS*oH*oW, mC]
   delete zero;

  helpers::addConvolutionBias(block, *target.get(), bias, isNCHW);
  target.roundIntoOutput();

  delete outputReshaped;
  if (!isNCHW) delete input;
}

void ConvolutionUtils::depthwiseConv2d(sd::graph::Context& block, NDArray* input, NDArray* weights,
                                       NDArray* bias, NDArray* output, const LongType kH, const LongType kW, const LongType sH,
                                       const LongType sW, LongType pH, LongType pW, const LongType dH, const LongType dW, const int paddingMode,
                                       const int isNCHW, const int wFormat) {
  // depthwiseConv2d_ never touches X/Y either: columns/output flow through MmulHelper::tensorDot,
  // which already promotes mixed int/float operands (ops::helpers::mixedGemmComputeType -- BOOL
  // included, cast() covers BOOL->FLOAT32). The op's own descriptor admits ANY input 0 and its
  // DECLARE_SHAPE_FN allocates output in the weights' floating type, so only the dispatch here
  // needs widening: every common type (BOOL added to the numeric types), matching conv2d above.
  BUILD_SINGLE_SELECTOR_TWICE(
      input->dataType(), depthwiseConv2d_,
      (block, input, weights, bias, output, kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, isNCHW, wFormat),
      SD_COMMON_TYPES);
}

}  // namespace ops
}  // namespace sd
#endif