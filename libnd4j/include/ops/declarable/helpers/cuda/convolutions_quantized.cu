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
// CUDA quantized conv2d / depthwise_conv2d / sconv2d / deconv2d forward (u8/s8 x s8 -> f32, int32 accumulation).
// One thread per output element (grid-stride over the 64-bit output length, "quantized_conv" launch dims), each
// running the shared SD_HOST_DEVICE routine in convolutions_quantized.h that the CPU TU runs too. Launched on the
// context stream; no host synchronization.
//
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_conv2d) || NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_deconv2d) || \
    NOT_EXCLUDED(OP_sconv2d)

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/helpers/convolutions_quantized.h>

namespace sd {
namespace ops {
namespace helpers {

// `output` never aliases the integer inputs (different dtype), but no restrict qualifiers are needed for the
// gather-style reads either.
template <typename X, bool Deconv>
SD_KERNEL void quantizedConvKernel(const X* x, const LongType* xShapeInfo, const int8_t* w,
                                   const LongType* wShapeInfo, const float* bias, const LongType* bShapeInfo, float* z,
                                   const LongType* zShapeInfo, QuantizedConvGeometry g, LongType length) {
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType linearIndex = start; linearIndex < length; linearIndex += step) {
    LongType batch = 0, oc = 0, oh = 0, ow = 0;
    const LongType zOffset = quantizedOutputPosition(zShapeInfo, g.outputNCHW, linearIndex, batch, oc, oh, ow);
    z[zOffset] = Deconv ? deconvQuantizedElement<X>(x, xShapeInfo, w, wShapeInfo, bias, bShapeInfo, g, batch, oc,
                                                    oh, ow)
                        : groupedConvQuantizedElement<X>(x, xShapeInfo, w, wShapeInfo, bias, bShapeInfo, g, batch, oc,
                                                         oh, ow);
  }
}

template <typename X, bool Deconv>
static void quantizedConvLaunch(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias,
                                NDArray* output, const QuantizedConvGeometry& g, const char* op) {
  const LongType length = output->lengthOf();
  if (length == 0) return;
  const dim3 dims = getGridStrideLaunchDims("quantized_conv", length);

  if (bias != nullptr)
    NDArray::prepareSpecialUse({output}, {input, weights, bias});
  else
    NDArray::prepareSpecialUse({output}, {input, weights});

  auto* stream = context->getCudaStream();
  const auto* xShapeInfo = input->specialShapeInfo();
  const auto* wShapeInfo = weights->specialShapeInfo();
  const auto* bShapeInfo = bias != nullptr ? bias->specialShapeInfo() : nullptr;
  const auto* zShapeInfo = output->specialShapeInfo();
  const auto* x = static_cast<const X*>(input->specialBuffer());
  const auto* w = static_cast<const int8_t*>(weights->specialBuffer());
  const auto* b = bias != nullptr ? static_cast<const float*>(bias->specialBuffer()) : nullptr;
  auto* z = static_cast<float*>(output->specialBuffer());

  quantizedConvKernel<X, Deconv><<<dims.x, dims.y, dims.z, *stream>>>(x, xShapeInfo, w, wShapeInfo, b, bShapeInfo, z,
                                                                       zShapeInfo, g, length);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode(op);

  if (bias != nullptr)
    NDArray::registerSpecialUse({output}, {input, weights, bias});
  else
    NDArray::registerSpecialUse({output}, {input, weights});
}

#if NOT_EXCLUDED(OP_conv2d) || NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_sconv2d)
template <typename X>
static void groupedConv2dQuantized_(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias,
                                    NDArray* output, const QuantizedConvGeometry& g) {
  quantizedConvLaunch<X, false>(context, input, weights, bias, output, g, "grouped conv2d quantized kernel failed");
}

void groupedConv2dQuantized(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                            const QuantizedConvGeometry& geometry) {
#if defined(HAS_INT8) || defined(HAS_UINT8)
  BUILD_SINGLE_SELECTOR(input->dataType(), groupedConv2dQuantized_,
                        (context, input, weights, bias, output, geometry), SKIP_FIRST_COMMA(TTYPE_INT8 TTYPE_UINT8));
#else
  THROW_EXCEPTION("conv2d: this build compiles neither INT8 nor UINT8, so no quantized input is admitted");
#endif
}
#endif

#if NOT_EXCLUDED(OP_deconv2d)
template <typename X>
static void deconv2dQuantized_(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* bias,
                               NDArray* output, const QuantizedConvGeometry& g) {
  quantizedConvLaunch<X, true>(context, input, weights, bias, output, g, "deconv2d quantized kernel failed");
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
