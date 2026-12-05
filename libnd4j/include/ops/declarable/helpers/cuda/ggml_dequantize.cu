/* SPDX-License-Identifier: Apache-2.0 */
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/helpers/cuda/elementwise_grad.cuh>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <string>

#if NOT_EXCLUDED(OP_ggml_dequantize)
namespace sd {
namespace ops {
namespace helpers {

template <typename T>
SD_KERNEL void ggmlDecodeKernel(const uint8_t* bytes, LongType stride, T* output, const LongType* zShape,
                                LongType length, int format) {
  namespace ggml = kernelspec::ggml;
  const int elements = ggml::blockElements(format), packed = ggml::blockBytes(format);
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType at = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; at < length; at += step) {
    ggml::ScalarAccess access{bytes + (at / elements) * packed * stride, stride};
    LongType coordinates[SD_MAX_RANK], offset;
    INDEX2COORDS(at, shape::rank(zShape), shape::shapeOf(zShape), coordinates);
    COORDS2INDEX(shape::rank(zShape), shape::stride(zShape), coordinates, offset);
    output[offset] = static_cast<T>(static_cast<float>(ggml::decode(access, format, at % elements)));
  }
}

template <typename T>
static void launchGgmlDecode(LaunchContext* context, NDArray* input, NDArray* output, int format) {
  if (output->lengthOf() == 0) return;
  const auto dims = validatedLaunchDims(context, "ggml_dequantize", "ggml_dequantize");
  auto* stream = context->getCudaStream();
  auto* zShape = output->specialShapeInfo();
  ggmlDecodeKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const uint8_t*>(input->specialBuffer()), input->strideAt(0),
      static_cast<T*>(output->specialBuffer()), zShape, output->lengthOf(), format);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("ggml_dequantize");
}

void ggmlDequantize(LaunchContext* context, NDArray* input, NDArray* output, int quantType) {
  namespace ggml = kernelspec::ggml;
  const int packed = ggml::blockBytes(quantType);
  if (packed < 0) {
    const std::string message = "ggml_dequantize: unknown quantType " + std::to_string(quantType);
    THROW_EXCEPTION(message.c_str());
  }
  if (input->rankOf() != 1 || (input->dataType() != DataType::INT8 && input->dataType() != DataType::UINT8))
    THROW_EXCEPTION("ggml_dequantize: packed input must be a rank-one INT8/UINT8 byte array");
  const LongType elements = ggml::blockElements(quantType);
  const LongType length = output->lengthOf();
  const LongType blocks = length / elements + (length % elements != 0);
  if (blocks > input->lengthOf() / packed) THROW_EXCEPTION("ggml_dequantize: truncated packed block buffer");
  if (ggmlOutputDtypeCode(output->dataType()) < 0)
    THROW_EXCEPTION("ggml_dequantize: output must be FLOAT32/HALF/BFLOAT16/DOUBLE");
  NDArray::prepareSpecialUse({output}, {input});
  BUILD_SINGLE_SELECTOR(output->dataType(), launchGgmlDecode, (context, input, output, quantType), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input});
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
