/* SPDX-License-Identifier: Apache-2.0 */
#include <execution/Threads.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <string>

#if NOT_EXCLUDED(OP_ggml_dequantize)
namespace sd {
namespace ops {
namespace helpers {

// The output storage is independent of the FP32 decode computation.
template <typename T>
static void dequantize(NDArray* input, NDArray* output, int format) {
  namespace ggml = kernelspec::ggml;
  const auto* bytes = reinterpret_cast<const uint8_t*>(input->buffer());
  auto* result = output->bufferAsT<T>();
  const LongType length = output->lengthOf();
  const LongType* zShape = output->shapeInfo();
  const LongType stride = input->strideAt(0);
  const int elements = ggml::blockElements(format), packed = ggml::blockBytes(format);
  const LongType blocks = length / elements + (length % elements != 0);
  auto work = PRAGMA_THREADS_FOR {
    for (LongType b = start; b < stop; b += increment) {
      ggml::ScalarAccess access{bytes + b * packed * stride, stride};
      for (int j = 0; j < elements && b * elements + j < length; ++j) {
        const LongType at = b * elements + j;
        LongType coordinates[SD_MAX_RANK], offset;
        INDEX2COORDS(at, shape::rank(zShape), shape::shapeOf(zShape), coordinates);
        COORDS2INDEX(shape::rank(zShape), shape::stride(zShape), coordinates, offset);
        result[offset] = static_cast<T>(static_cast<float>(ggml::decode(access, format, j)));
      }
    }
  };
  samediff::Threads::parallel_for(work, 0, blocks);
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
  if (blocks > input->lengthOf() / packed)
    THROW_EXCEPTION("ggml_dequantize: truncated packed block buffer");
  if (ggmlOutputDtypeCode(output->dataType()) < 0)
    THROW_EXCEPTION("ggml_dequantize: output must be FLOAT32/HALF/BFLOAT16/DOUBLE");
  NDArray::preparePrimaryUse({output}, {input});
  BUILD_SINGLE_SELECTOR(output->dataType(), dequantize, (input, output, quantType), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output}, {input});
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
