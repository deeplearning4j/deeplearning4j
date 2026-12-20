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
// CPU quantized conv2d / depthwise_conv2d / sconv2d / deconv2d forward (u8/s8 x s8 -> f32, int32 accumulation).
// Each output element is one call of the shared SD_HOST_DEVICE routine in convolutions_quantized.h -- the CUDA TU
// runs the same one.
//
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_conv2d) || NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_deconv2d) || \
    NOT_EXCLUDED(OP_sconv2d)

#include <execution/Threads.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/convolutions_quantized.h>
#include <system/Environment.h>
#include <algorithm>
#include <utility>
#include <vector>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuWideSpinPoolMaxThreads();
}  // namespace detail

namespace ops {
namespace helpers {

namespace {

template <typename Fn>
inline void qconvRunSpinOrParallel_(LongType totalRows, LongType totalOps, Fn&& fn) {
  if (totalRows <= 0) return;
  const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
  if (totalRows <= 1 || physMax <= 1 || totalOps < 16384) {
    fn(0, totalRows);
    return;
  }
  struct SpinCtx {
    Fn* fn;
    LongType total;
    int workers;
  };
  auto spinFn = [](int tid, void* raw) {
    auto* c = static_cast<SpinCtx*>(raw);
    const LongType s = (c->total * tid) / c->workers;
    const LongType e = (c->total * (tid + 1)) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  if (totalOps < 262144) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
}

}  // namespace

#if NOT_EXCLUDED(OP_conv2d) || NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_sconv2d)
template <typename X>
static void groupedConv2dQuantized_(NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                                    const QuantizedConvGeometry& g) {
  const LongType length = output->lengthOf();
  if (length == 0) return;
  if (bias != nullptr)
    NDArray::preparePrimaryUse({output}, {input, weights, bias});
  else
    NDArray::preparePrimaryUse({output}, {input, weights});

  const X* x = input->bufferAsT<X>();
  const LongType* xStride = shape::stride(input->shapeInfo());
  const int8_t* w = weights->bufferAsT<int8_t>();
  const LongType* wStride = shape::stride(weights->shapeInfo());
  float* z = output->bufferAsT<float>();
  const LongType* zShape = shape::shapeOf(output->shapeInfo());
  const LongType* zStride = shape::stride(output->shapeInfo());

  const LongType bS = zShape[0];
  const LongType oC = g.outputNCHW ? zShape[1] : zShape[3];
  const LongType oH = g.outputNCHW ? zShape[2] : zShape[1];
  const LongType oW = g.outputNCHW ? zShape[3] : zShape[2];

  const LongType zSB = zStride[0];
  const LongType zSC = g.outputNCHW ? zStride[1] : zStride[3];
  const LongType zSH = g.outputNCHW ? zStride[2] : zStride[1];
  const LongType zSW = g.outputNCHW ? zStride[3] : zStride[2];

  const LongType xSB = xStride[0];
  const LongType xSC = g.inputNCHW ? xStride[1] : xStride[3];
  const LongType xSH = g.inputNCHW ? xStride[2] : xStride[1];
  const LongType xSW = g.inputNCHW ? xStride[3] : xStride[2];

  const LongType wSKH = g.wFormat == 0 ? wStride[0] : (g.wFormat == 1 ? wStride[2] : wStride[1]);
  const LongType wSKW = g.wFormat == 0 ? wStride[1] : (g.wFormat == 1 ? wStride[3] : wStride[2]);
  const LongType wSIn = g.wFormat == 0 ? wStride[2] : (g.wFormat == 1 ? wStride[1] : wStride[3]);
  const LongType wSOut = g.wFormat == 0 ? wStride[3] : wStride[0];

  const bool hasBias = bias != nullptr;
  std::vector<float> biasVals;
  if (hasBias) {
    biasVals.resize(static_cast<size_t>(oC));
    const float* bBuf = bias->bufferAsT<float>();
    const LongType* bShapeInfo = bias->shapeInfo();
    for (LongType oc = 0; oc < oC; ++oc) biasVals[oc] = bBuf[quantizedBiasOffset(bShapeInfo, oc)];
  }
  const float* biasPtr = hasBias ? biasVals.data() : nullptr;

  const LongType ocPerGroup = g.oC / g.groups;
  const LongType icPerGroup = g.iC / g.groups;
  const bool contiguousCh = (xSC == 1 && wSIn == 1);
  const LongType coH = oC * oH;
  const LongType totalRows = bS * coH;
  const LongType totalOps = length * std::max<LongType>(1, g.kH * g.kW * icPerGroup);

  qconvRunSpinOrParallel_(totalRows, totalOps, [=](LongType start, LongType stop) {
    for (LongType row = start; row < stop; ++row) {
      const LongType b = row / coH;
      const LongType rem = row % coH;
      const LongType oc = rem / oH;
      const LongType oh = rem % oH;

      const LongType firstInputChannel = (oc / ocPerGroup) * icPerGroup;
      const LongType wOut = g.depthwiseWeights ? (oc % ocPerGroup) : oc;
      const X* xBase = x + b * xSB + firstInputChannel * xSC;
      const int8_t* wBase = w + wOut * wSOut + (g.depthwiseWeights ? firstInputChannel * wSIn : 0);
      float* zRow = z + b * zSB + oc * zSC + oh * zSH;
      const float biasVal = hasBias ? biasPtr[oc] : 0.0f;

      const LongType hBase = oh * g.sH - g.pH;
      LongType khStart = 0;
      if (hBase < 0) khStart = (-hBase + g.dH - 1) / g.dH;
      LongType khEnd = g.kH;
      if (khStart < khEnd) {
        const LongType maxValid = g.iH - 1 - hBase;
        if (maxValid < 0)
          khEnd = 0;
        else
          khEnd = std::min(g.kH, maxValid / g.dH + 1);
      }

      for (LongType ow = 0; ow < oW; ++ow) {
        const LongType wBaseIdx = ow * g.sW - g.pW;
        LongType kwStart = 0;
        if (wBaseIdx < 0) kwStart = (-wBaseIdx + g.dW - 1) / g.dW;
        LongType kwEnd = g.kW;
        if (kwStart < kwEnd) {
          const LongType maxValidW = g.iW - 1 - wBaseIdx;
          if (maxValidW < 0)
            kwEnd = 0;
          else
            kwEnd = std::min(g.kW, maxValidW / g.dW + 1);
        }

        int32_t acc = 0;
        if (contiguousCh) {
          for (LongType kh = khStart; kh < khEnd; ++kh) {
            const X* xH = xBase + (hBase + kh * g.dH) * xSH;
            const int8_t* wH = wBase + kh * wSKH;
            for (LongType kw = kwStart; kw < kwEnd; ++kw) {
              const X* px = xH + (wBaseIdx + kw * g.dW) * xSW;
              const int8_t* pw = wH + kw * wSKW;
              for (LongType icg = 0; icg < icPerGroup; ++icg)
                acc += static_cast<int32_t>(px[icg]) * static_cast<int32_t>(pw[icg]);
            }
          }
        } else {
          for (LongType kh = khStart; kh < khEnd; ++kh) {
            const X* xH = xBase + (hBase + kh * g.dH) * xSH;
            const int8_t* wH = wBase + kh * wSKH;
            for (LongType kw = kwStart; kw < kwEnd; ++kw) {
              const X* px = xH + (wBaseIdx + kw * g.dW) * xSW;
              const int8_t* pw = wH + kw * wSKW;
              for (LongType icg = 0; icg < icPerGroup; ++icg)
                acc += static_cast<int32_t>(px[icg * xSC]) * static_cast<int32_t>(pw[icg * wSIn]);
            }
          }
        }
        float value = static_cast<float>(acc);
        if (hasBias) value += biasVal;
        zRow[ow * zSW] = value;
      }
    }
  });

  if (bias != nullptr)
    NDArray::registerPrimaryUse({output}, {input, weights, bias});
  else
    NDArray::registerPrimaryUse({output}, {input, weights});
}

void groupedConv2dQuantized(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                            const QuantizedConvGeometry& geometry) {
#if defined(HAS_INT8) || defined(HAS_UINT8)
  BUILD_SINGLE_SELECTOR(input->dataType(), groupedConv2dQuantized_, (input, weights, bias, output, geometry),
                        SKIP_FIRST_COMMA(TTYPE_INT8 TTYPE_UINT8));
#else
  THROW_EXCEPTION("conv2d: this build compiles neither INT8 nor UINT8, so no quantized input is admitted");
#endif
}
#endif

#if NOT_EXCLUDED(OP_deconv2d)
template <typename X>
static void deconv2dQuantized_(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                               const QuantizedConvGeometry& g) {
  const LongType length = output->lengthOf();
  if (length == 0) return;
  if (bias != nullptr)
    NDArray::preparePrimaryUse({output}, {input, weights, bias});
  else
    NDArray::preparePrimaryUse({output}, {input, weights});

  const X* x = input->bufferAsT<X>();
  const LongType* xStride = shape::stride(input->shapeInfo());
  const int8_t* w = weights->bufferAsT<int8_t>();
  const LongType* wStride = shape::stride(weights->shapeInfo());
  float* z = output->bufferAsT<float>();
  const LongType* zShape = shape::shapeOf(output->shapeInfo());
  const LongType* zStride = shape::stride(output->shapeInfo());

  const LongType bS = zShape[0];
  const LongType oC = g.outputNCHW ? zShape[1] : zShape[3];
  const LongType oH = g.outputNCHW ? zShape[2] : zShape[1];
  const LongType oW = g.outputNCHW ? zShape[3] : zShape[2];

  const LongType zSB = zStride[0];
  const LongType zSC = g.outputNCHW ? zStride[1] : zStride[3];
  const LongType zSH = g.outputNCHW ? zStride[2] : zStride[1];
  const LongType zSW = g.outputNCHW ? zStride[3] : zStride[2];

  const LongType xSB = xStride[0];
  const LongType xSC = g.inputNCHW ? xStride[1] : xStride[3];
  const LongType xSH = g.inputNCHW ? xStride[2] : xStride[1];
  const LongType xSW = g.inputNCHW ? xStride[3] : xStride[2];

  // deconv: wFormat 0 [kH, kW, oC, iC], 1 [iC, oC, kH, kW], 2 [iC, kH, kW, oC]
  const LongType wSKH = g.wFormat == 0 ? wStride[0] : (g.wFormat == 1 ? wStride[2] : wStride[1]);
  const LongType wSKW = g.wFormat == 0 ? wStride[1] : (g.wFormat == 1 ? wStride[3] : wStride[2]);
  const LongType wSOut = g.wFormat == 0 ? wStride[2] : (g.wFormat == 1 ? wStride[1] : wStride[3]);
  const LongType wSIn = g.wFormat == 0 ? wStride[3] : wStride[0];

  const bool hasBias = bias != nullptr;
  std::vector<float> biasVals;
  if (hasBias) {
    biasVals.resize(static_cast<size_t>(oC));
    const float* bBuf = bias->bufferAsT<float>();
    const LongType* bShapeInfo = bias->shapeInfo();
    for (LongType oc = 0; oc < oC; ++oc) biasVals[oc] = bBuf[quantizedBiasOffset(bShapeInfo, oc)];
  }
  const float* biasPtr = hasBias ? biasVals.data() : nullptr;

  // Fast bit-exact 1D tiled GEMM + write-only col2im path (covers Kokoro INT8 iSTFT oC=1 and ups.0/ups.1):
  // For iC <= 512 and uint8/int8 * int8, max |sum_{ic=0..iC-1} x[ic]*w[ic]| <= 512 * 255 * 128 = 16,711,680 < 2^24,
  // so every partial and final SGEMM product is an exact integer in IEEE 754 float32. The col2im overlap sum
  // converts each exact integer back to int32_t and accumulates in int32_t, preserving exact int32 semantics.
  if (g.iH == 1 && oH == 1 && g.kH == 1 && g.pH == 0 && g.sH == 1 && g.dH == 1 && g.dW == 1 &&
      g.sW >= 1 && g.kW >= 1 && g.iC > 0 && g.iC <= 512 && g.iW > 0 && oW > 0 && oC > 0) {
    const LongType colRows = oC * g.kW;
    LaunchContext* ctx = context != nullptr ? context : LaunchContext::defaultContext();
    std::vector<float> wPack(static_cast<size_t>(colRows * g.iC));
    qconvRunSpinOrParallel_(oC, colRows * g.iC, [&](LongType ocStart, LongType ocStop) {
      for (LongType oc = ocStart; oc < ocStop; ++oc) {
        const int8_t* wOc = w + oc * wSOut;
        for (LongType kw = 0; kw < g.kW; ++kw) {
          const int8_t* wKw = wOc + kw * wSKW;
          float* dst = wPack.data() + (oc * g.kW + kw) * g.iC;
          if (wSIn == 1) {
            for (LongType ic = 0; ic < g.iC; ++ic) dst[ic] = static_cast<float>(wKw[ic]);
          } else {
            for (LongType ic = 0; ic < g.iC; ++ic) dst[ic] = static_cast<float>(wKw[ic * wSIn]);
          }
        }
      }
    });
    std::vector<LongType> wShape = {colRows, g.iC};
    NDArray wMat(wPack.data(), 'c', wShape, DataType::FLOAT32, ctx, false);

    // Choose output tile width so col [oC * kW, tw] stays bounded <= 8 MiB (2M floats).
    const LongType kMaxColFloats = 2097152;
    const LongType maxInTileW = std::max<LongType>(1, kMaxColFloats / std::max<LongType>(1, colRows));
    const LongType overlapIn = (g.kW + g.sW - 1) / g.sW + 2;
    LongType outTileW = oW;
    if (g.iW > maxInTileW) {
      const LongType usableIn = std::max<LongType>(1, maxInTileW - overlapIn);
      outTileW = std::max<LongType>(1, usableIn * g.sW);
    }
    const LongType allocTw = std::min<LongType>(g.iW, maxInTileW + overlapIn);
    std::vector<float> xPack(static_cast<size_t>(g.iC * allocTw));
    std::vector<float> colPack(static_cast<size_t>(colRows * allocTw));

    for (LongType b = 0; b < bS; ++b) {
      const X* xBatch = x + b * xSB;
      float* zBatch = z + b * zSB;

      for (LongType ow0 = 0; ow0 < oW; ow0 += outTileW) {
        const LongType ow1 = std::min<LongType>(oW, ow0 + outTileW);
        const LongType owLen = ow1 - ow0;
        const LongType wNumMin = ow0 + g.pW - (g.kW - 1);
        const LongType wNumMax = (ow1 - 1) + g.pW;
        LongType iwLo = (wNumMin >= 0) ? (wNumMin / g.sW) : ((wNumMin - g.sW + 1) / g.sW);
        if (iwLo < 0) iwLo = 0;
        LongType iwHi = (wNumMax < 0) ? 0 : std::min<LongType>(g.iW, wNumMax / g.sW + 1);
        if (iwLo >= iwHi) {
          for (LongType oc = 0; oc < oC; ++oc) {
            float* zRow = zBatch + oc * zSC;
            const float zeroOut = hasBias ? biasPtr[oc] : 0.0f;
            for (LongType ow = ow0; ow < ow1; ++ow) zRow[ow * zSW] = zeroOut;
          }
          continue;
        }
        const LongType tw = iwHi - iwLo;
        if (static_cast<size_t>(g.iC * tw) > xPack.size()) {
          xPack.resize(static_cast<size_t>(g.iC * tw));
        }
        if (static_cast<size_t>(colRows * tw) > colPack.size()) {
          colPack.resize(static_cast<size_t>(colRows * tw));
        }

        qconvRunSpinOrParallel_(g.iC, g.iC * tw, [&](LongType icStart, LongType icStop) {
          for (LongType ic = icStart; ic < icStop; ++ic) {
            const X* xRow = xBatch + ic * xSC + iwLo * xSW;
            float* dst = xPack.data() + ic * tw;
            if (xSW == 1) {
              for (LongType j = 0; j < tw; ++j) dst[j] = static_cast<float>(xRow[j]);
            } else {
              for (LongType j = 0; j < tw; ++j) dst[j] = static_cast<float>(xRow[j * xSW]);
            }
          }
        });

        std::vector<LongType> xShape = {g.iC, tw};
        std::vector<LongType> colShape = {colRows, tw};
        NDArray xMat(xPack.data(), 'c', xShape, DataType::FLOAT32, ctx, false);
        NDArray colMat(colPack.data(), 'c', colShape, DataType::FLOAT32, ctx, false);
        MmulHelper::matmul(&wMat, &xMat, &colMat, false, false, 1.0, 0.0);

        const float* colData = colPack.data();
        const LongType tapsPerOut = std::max<LongType>(1, (g.kW + g.sW - 1) / g.sW);
        auto scatterOwRange = [&](LongType oc, LongType sOw, LongType eOw) {
          const float* colCh = colData + oc * g.kW * tw;
          float* zRow = zBatch + oc * zSC;
          const float biasVal = hasBias ? biasPtr[oc] : 0.0f;
          for (LongType ow = sOw; ow < eOw; ++ow) {
            LongType rem = (ow + g.pW) % g.sW;
            if (rem < 0) rem += g.sW;
            LongType kw = rem;
            LongType iw = (ow + g.pW - kw) / g.sW;
            if (iw >= iwHi) {
              const LongType skip = iw - (iwHi - 1);
              kw += skip * g.sW;
              iw -= skip;
            }
            int32_t acc = 0;
            for (; kw < g.kW && iw >= iwLo; kw += g.sW, --iw) {
              acc += static_cast<int32_t>(colCh[kw * tw + (iw - iwLo)]);
            }
            float value = static_cast<float>(acc);
            if (hasBias) value += biasVal;
            zRow[ow * zSW] = value;
          }
        };

        if (oC >= 8) {
          qconvRunSpinOrParallel_(oC, oC * owLen * tapsPerOut * 2, [&](LongType ocStart, LongType ocStop) {
            for (LongType oc = ocStart; oc < ocStop; ++oc) scatterOwRange(oc, ow0, ow1);
          });
        } else {
          for (LongType oc = 0; oc < oC; ++oc) {
            qconvRunSpinOrParallel_(owLen, owLen * tapsPerOut * 4, [&](LongType offStart, LongType offStop) {
              scatterOwRange(oc, ow0 + offStart, ow0 + offStop);
            });
          }
        }
      }
    }

    if (bias != nullptr)
      NDArray::registerPrimaryUse({output}, {input, weights, bias});
    else
      NDArray::registerPrimaryUse({output}, {input, weights});
    return;
  }

  const bool contiguousCh = (xSC == 1 && wSIn == 1);
  const LongType coH = oC * oH;
  const LongType totalRows = bS * coH;
  const LongType totalOps = length * std::max<LongType>(1, g.kH * g.kW * g.iC);

  qconvRunSpinOrParallel_(totalRows, totalOps, [=](LongType start, LongType stop) {
    std::vector<std::pair<LongType, LongType>> validH;
    validH.reserve(static_cast<size_t>(g.kH));

    for (LongType row = start; row < stop; ++row) {
      const LongType b = row / coH;
      const LongType rem = row % coH;
      const LongType oc = rem / oH;
      const LongType oh = rem % oH;

      validH.clear();
      for (LongType kh = 0; kh < g.kH; ++kh) {
        const LongType hNum = oh + g.pH - kh * g.dH;
        if (hNum < 0 || hNum % g.sH != 0) continue;
        const LongType ih = hNum / g.sH;
        if (ih < g.iH) validH.emplace_back(kh, ih);
      }

      const X* xBase = x + b * xSB;
      const int8_t* wBase = w + oc * wSOut;
      float* zRow = z + b * zSB + oc * zSC + oh * zSH;
      const float biasVal = hasBias ? biasPtr[oc] : 0.0f;

      if (validH.empty()) {
        const float zeroOut = hasBias ? biasVal : 0.0f;
        for (LongType ow = 0; ow < oW; ++ow) zRow[ow * zSW] = zeroOut;
        continue;
      }

      for (LongType ow = 0; ow < oW; ++ow) {
        int32_t acc = 0;
        for (const auto& khIh : validH) {
          const X* xH = xBase + khIh.second * xSH;
          const int8_t* wH = wBase + khIh.first * wSKH;
          for (LongType kw = 0; kw < g.kW; ++kw) {
            const LongType wNum = ow + g.pW - kw * g.dW;
            if (wNum < 0 || wNum % g.sW != 0) continue;
            const LongType iw = wNum / g.sW;
            if (iw >= g.iW) continue;
            const X* px = xH + iw * xSW;
            const int8_t* pw = wH + kw * wSKW;
            if (contiguousCh) {
              for (LongType ic = 0; ic < g.iC; ++ic)
                acc += static_cast<int32_t>(px[ic]) * static_cast<int32_t>(pw[ic]);
            } else {
              for (LongType ic = 0; ic < g.iC; ++ic)
                acc += static_cast<int32_t>(px[ic * xSC]) * static_cast<int32_t>(pw[ic * wSIn]);
            }
          }
        }
        float value = static_cast<float>(acc);
        if (hasBias) value += biasVal;
        zRow[ow * zSW] = value;
      }
    }
  });

  if (bias != nullptr)
    NDArray::registerPrimaryUse({output}, {input, weights, bias});
  else
    NDArray::registerPrimaryUse({output}, {input, weights});
}

void deconv2dQuantized(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                       const QuantizedConvGeometry& geometry) {
#if defined(HAS_INT8) || defined(HAS_UINT8)
  BUILD_SINGLE_SELECTOR(input->dataType(), deconv2dQuantized_, (context, input, weights, bias, output, geometry),
                        SKIP_FIRST_COMMA(TTYPE_INT8 TTYPE_UINT8));
#else
  THROW_EXCEPTION("deconv2d: this build compiles neither INT8 nor UINT8, so no quantized input is admitted");
#endif
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
