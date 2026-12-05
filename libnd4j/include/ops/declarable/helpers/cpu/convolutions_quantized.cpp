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

namespace sd {
namespace ops {
namespace helpers {

namespace {

// One parallel pass over the output's logical elements; `element` computes one value from (b, oc, oh, ow).
template <typename X, typename Element>
void quantizedConvForward(NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                          const QuantizedConvGeometry& g, Element element) {
  const LongType length = output->lengthOf();
  if (length == 0) return;
  if (bias != nullptr)
    NDArray::preparePrimaryUse({output}, {input, weights, bias});
  else
    NDArray::preparePrimaryUse({output}, {input, weights});

  const X* x = input->bufferAsT<X>();
  const LongType* xShapeInfo = input->shapeInfo();
  const int8_t* w = weights->bufferAsT<int8_t>();
  const LongType* wShapeInfo = weights->shapeInfo();
  const float* b = bias != nullptr ? bias->bufferAsT<float>() : nullptr;
  const LongType* bShapeInfo = bias != nullptr ? bias->shapeInfo() : nullptr;
  float* z = output->bufferAsT<float>();
  const LongType* zShapeInfo = output->shapeInfo();

  auto func = PRAGMA_THREADS_FOR {
    for (LongType linearIndex = start; linearIndex < stop; linearIndex += increment) {
      LongType batch = 0, oc = 0, oh = 0, ow = 0;
      const LongType zOffset = quantizedOutputPosition(zShapeInfo, g.outputNCHW, linearIndex, batch, oc, oh, ow);
      z[zOffset] = element(x, xShapeInfo, w, wShapeInfo, b, bShapeInfo, g, batch, oc, oh, ow);
    }
  };
  samediff::Threads::parallel_for(func, 0, length);

  if (bias != nullptr)
    NDArray::registerPrimaryUse({output}, {input, weights, bias});
  else
    NDArray::registerPrimaryUse({output}, {input, weights});
}

}  // namespace

#if NOT_EXCLUDED(OP_conv2d) || NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_sconv2d)
template <typename X>
static void groupedConv2dQuantized_(NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                                    const QuantizedConvGeometry& g) {
  quantizedConvForward<X>(input, weights, bias, output, g, groupedConvQuantizedElement<X>);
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
  quantizedConvForward<X>(input, weights, bias, output, g, deconvQuantizedElement<X>);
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
