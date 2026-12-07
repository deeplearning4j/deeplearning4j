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
static void deconv2dQuantized_(NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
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
  BUILD_SINGLE_SELECTOR(input->dataType(), deconv2dQuantized_, (input, weights, bias, output, geometry),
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
