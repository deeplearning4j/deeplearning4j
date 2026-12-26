/* SPDX-License-Identifier: Apache-2.0 */
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <graph/kernelspec/VendorTensorLayout.h>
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

template <typename T, int FixedFormat, int FixedElems, int FixedBytes>
SD_KERNEL void ggmlDecodeContiguousKernel(const uint8_t* __restrict__ bytes,
                                          T* __restrict__ output,
                                          LongType length,
                                          int runtimeFormat,
                                          int runtimeElems,
                                          int runtimeBytes) {
  namespace ggml = kernelspec::ggml;
  const int fmt = (FixedFormat >= 0) ? FixedFormat : runtimeFormat;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType at = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; at < length; at += step) {
    LongType blockIdxFlat;
    int elemInBlock;
    int bpb;
    if constexpr (FixedElems == 32) {
      blockIdxFlat = at >> 5;
      elemInBlock = static_cast<int>(at & 31);
      bpb = FixedBytes;
    } else if constexpr (FixedElems == 256) {
      blockIdxFlat = at >> 8;
      elemInBlock = static_cast<int>(at & 255);
      bpb = FixedBytes;
    } else {
      blockIdxFlat = at / runtimeElems;
      elemInBlock = static_cast<int>(at - blockIdxFlat * runtimeElems);
      bpb = runtimeBytes;
    }
    ggml::ScalarAccess access{bytes + blockIdxFlat * bpb};
    output[at] = static_cast<T>(static_cast<float>(ggml::decode(access, fmt, elemInBlock)));
  }
}

template <typename T>
SD_KERNEL void ggmlDecodeQ4KWarpKernel(const uint8_t* __restrict__ bytes,
                                       T* __restrict__ output,
                                       LongType numBlocks) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  const LongType warpGlobal = (static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const LongType totalWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;

  for (LongType b = warpGlobal; b < numBlocks; b += totalWarps) {
    const uint8_t* blk = bytes + b * 144;
    float myDScale = 0.0f;
    float myDMin = 0.0f;
    if (lane < 8) {
      kernelspec::ggml::ScalarAccess access{blk};
      const int s = lane;
      const int lowScale = static_cast<int>(blk[4 + (s & 3)]);
      const int lowMin = static_cast<int>(blk[8 + (s & 3)]);
      const int packed = static_cast<int>(blk[12 + (s & 3)]);
      const int scale = (s < 4) ? (lowScale & 63) : ((packed & 15) | ((lowScale >> 6) << 4));
      const int minV = (s < 4) ? (lowMin & 63) : ((packed >> 4) | ((lowMin >> 6) << 4));
      myDScale = static_cast<float>(access.half(0) * access.real(scale));
      myDMin = static_cast<float>(access.half(2) * access.real(minV));
    }

    T* dstBlk = output + (b << 8);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const kernelspec::ggml::Float ds0(__shfl_sync(0xffffffffu, myDScale, 2 * p));
      const kernelspec::ggml::Float dm0(__shfl_sync(0xffffffffu, myDMin, 2 * p));
      const kernelspec::ggml::Float ds1(__shfl_sync(0xffffffffu, myDScale, 2 * p + 1));
      const kernelspec::ggml::Float dm1(__shfl_sync(0xffffffffu, myDMin, 2 * p + 1));
      const uint8_t qs = blk[16 + p * 32 + lane];
      const kernelspec::ggml::Float q0(static_cast<float>(qs & 15));
      const kernelspec::ggml::Float q1(static_cast<float>(qs >> 4));
      dstBlk[(2 * p) * 32 + lane] = static_cast<T>(static_cast<float>(ds0 * q0 - dm0));
      dstBlk[(2 * p + 1) * 32 + lane] = static_cast<T>(static_cast<float>(ds1 * q1 - dm1));
    }
  }
}

template <typename T>
static void launchGgmlDecode(LaunchContext* context, NDArray* input, NDArray* output, int format) {
  const LongType length = output->lengthOf();
  if (length == 0) return;
  const auto dims = validatedLaunchDims(context, "ggml_dequantize", "ggml_dequantize");
  auto* stream = context->getCudaStream();
  const auto* inBytes = static_cast<const uint8_t*>(input->specialBuffer());
  auto* outBuf = static_cast<T*>(output->specialBuffer());

  const bool inContig = (input->rankOf() == 1)
                            ? (input->strideAt(0) == 1)
                            : kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC();
  const bool denseContiguous = inContig &&
                               kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC();
  if (denseContiguous) {
    if (format == GGML_QUANT_Q4_K && (length & 255) == 0 && dims.y >= 32 && (dims.y & 31) == 0) {
      ggmlDecodeQ4KWarpKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(inBytes, outBuf, length >> 8);
    } else if (format == GGML_QUANT_Q4_0) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q4_0, 32, 18><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 32, 18);
    } else if (format == GGML_QUANT_Q4_1) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q4_1, 32, 20><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 32, 20);
    } else if (format == GGML_QUANT_Q5_0) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q5_0, 32, 22><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 32, 22);
    } else if (format == GGML_QUANT_Q5_1) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q5_1, 32, 24><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 32, 24);
    } else if (format == GGML_QUANT_Q8_0) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q8_0, 32, 34><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 32, 34);
    } else if (format == GGML_QUANT_Q2_K) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q2_K, 256, 84><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 256, 84);
    } else if (format == GGML_QUANT_Q3_K) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q3_K, 256, 110><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 256, 110);
    } else if (format == GGML_QUANT_Q4_K) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q4_K, 256, 144><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 256, 144);
    } else if (format == GGML_QUANT_Q5_K) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q5_K, 256, 176><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 256, 176);
    } else if (format == GGML_QUANT_Q6_K) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q6_K, 256, 210><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 256, 210);
    } else if (format == GGML_QUANT_Q8_K) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_Q8_K, 256, 292><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 256, 292);
    } else if (format == GGML_QUANT_IQ4_NL) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_IQ4_NL, 32, 18><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 32, 18);
    } else if (format == GGML_QUANT_IQ4_XS) {
      ggmlDecodeContiguousKernel<T, GGML_QUANT_IQ4_XS, 256, 136><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, 256, 136);
    } else {
      const int elems = kernelspec::ggml::blockElements(format);
      const int packed = kernelspec::ggml::blockBytes(format);
      ggmlDecodeContiguousKernel<T, -1, 0, 0><<<dims.x, dims.y, dims.z, *stream>>>(
          inBytes, outBuf, length, format, elems, packed);
    }
  } else {
    auto* zShape = output->specialShapeInfo();
    ggmlDecodeKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        inBytes, input->strideAt(0), outBuf, zShape, length, format);
  }
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("ggml_dequantize");
}

void ggmlDequantize(LaunchContext* context, NDArray* input, NDArray* output, int quantType) {
  namespace ggml = kernelspec::ggml;
  const int packed = ggml::blockBytes(quantType);
  if (packed < 0) {
    const std::string message = "ggml_dequantize: unknown quantType " + std::to_string(quantType);
    THROW_EXCEPTION(message.c_str());
  }
  const bool inDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC();
  if (input->rankOf() < 1 || (input->rankOf() > 1 && !inDenseC) ||
      (input->dataType() != DataType::INT8 && input->dataType() != DataType::UINT8))
    THROW_EXCEPTION("ggml_dequantize: packed input must be a dense C-order INT8/UINT8 byte array");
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
