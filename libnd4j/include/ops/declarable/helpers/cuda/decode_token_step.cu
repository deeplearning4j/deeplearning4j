/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

// CUDA implementation of the per-decode-step bookkeeping declared in
// ops/declarable/helpers/decode_token_step.h. Same contract as
// cpu/ and vulkan/decode_token_step.cpp: exactly one 8-byte device-to-host
// readback per step (readSampledTokenId) and no full-logits-row host sync.
// Everything is enqueued on the context's in-order stream, exactly like the
// scalar path of cuda/autoregressive_decode.cu.

#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <cuda_runtime.h>
#include <execution/LaunchContext.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/helpers/decode_token_step.h>

#include <string>

namespace sd {
namespace ops {
namespace helpers {
namespace {

cudaStream_t resolveStream(LaunchContext* context) {
  auto* launchContext = context == nullptr ? LaunchContext::defaultContext() : context;
  auto* stream = launchContext->getCudaStream();
  if (stream == nullptr) {
    THROW_EXCEPTION("CUDA decode-token-step could not resolve the launch context stream");
  }
  return *stream;
}

void requireCuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    const std::string message = std::string("CUDA decode-token-step ") + what + " failed: " +
                                cudaGetErrorString(status);
    THROW_EXCEPTION(message.c_str());
  }
}

}  // namespace

// CUDA's tokenSamplePolicy already samples on the device from the device-resident
// logits row; no separate per-decode sampler object is needed.
std::unique_ptr<DecodeTokenSampler> createDecodeTokenSampler(
    LaunchContext* /*context*/, const graph::GraphCompilationPolicy& /*compilationPolicy*/) {
  return nullptr;
}

// The CUDA stream is already in-order and the host blocks only at the token
// readback, which is exactly the window the Vulkan scope has to open explicitly.
void* beginDecodeSubmissionScope(LaunchContext* /*context*/) { return nullptr; }

void endDecodeSubmissionScope(void* /*state*/) {}

LongType readSampledTokenId(NDArray* sampledToken, LaunchContext* context) {
  if (sampledToken == nullptr) {
    THROW_EXCEPTION("CUDA decode-token-step received a null sampledToken array");
  }
  if (sampledToken->dataType() != DataType::INT64 || sampledToken->lengthOf() < 1) {
    THROW_EXCEPTION("CUDA decode-token-step requires a non-empty INT64 sampledToken array");
  }
  cudaStream_t stream = resolveStream(context);
  // The host consumes this token id immediately (it drives the next decode step), so the
  // readback cannot be deferred or recorded into a CUDA graph: syncForHostRead is a no-op
  // under capture and the value would be stale. Reject capture explicitly; the decode loop
  // reads the token between (not inside) captured/replayed step plans.
  if (DebugHelper::streamIsBeingCaptured(&stream)) {
    THROW_EXCEPTION("CUDA decode-token-step: sampled token host readback is not capturable in a CUDA graph");
  }

  NDArray::prepareSpecialUse({}, {sampledToken});
  LongType value = 0;
  // Element 0: specialBuffer() is already shifted to the array's base. Pool memory: copy via
  // the readiness-aware pool path on the launch stream, then wait for that stream only.
  requireCuda(sd::memory::CudaMemoryPool::memcpyAsync(&value, sampledToken->specialBuffer(), sizeof(value),
                                                      cudaMemcpyDeviceToHost, stream),
              "sampled token readback");
  DebugHelper::syncForHostRead(&stream, "decode-token-step: sampled token id readback");
  NDArray::registerSpecialUse({}, {sampledToken});
  return value;
}

void writeGeneratedToken(NDArray* generatedTokenIds, LongType step, LongType tokenId,
                         LaunchContext* context) {
  if (generatedTokenIds == nullptr) {
    THROW_EXCEPTION("CUDA decode-token-step received a null generatedTokenIds array");
  }
  if (generatedTokenIds->dataType() != DataType::INT64) {
    THROW_EXCEPTION("CUDA decode-token-step requires an INT64 generatedTokenIds array");
  }
  if (step < 0 || step >= generatedTokenIds->lengthOf()) {
    THROW_EXCEPTION("CUDA decode-token-step write index is outside generatedTokenIds");
  }
  const cudaStream_t stream = resolveStream(context);

  // Same logical element as CPU's generatedTokenIds->p(step, ...): map the linear
  // index through the array's own shape and strides.
  const auto* shapeInfo = generatedTokenIds->shapeInfo();
  const int rank = shape::rank(shapeInfo);
  LongType coords[SD_MAX_RANK];
  LongType elementOffset = 0;
  INDEX2COORDS(step, rank, shape::shapeOf(shapeInfo), coords);
  COORDS2INDEX(rank, shape::stride(shapeInfo), coords, elementOffset);

  NDArray::prepareSpecialUse({generatedTokenIds}, {});
  // A pageable-source H2D cudaMemcpyAsync stages the source before returning,
  // so the stack value may go out of scope; the copy stays stream-ordered. The destination is
  // pool memory, so it goes through the readiness-aware pool copy on the launch stream.
  const LongType value = tokenId;
  requireCuda(sd::memory::CudaMemoryPool::memcpyAsync(
                  static_cast<LongType*>(generatedTokenIds->specialBuffer()) + elementOffset, &value,
                  sizeof(value), cudaMemcpyHostToDevice, stream),
              "generated token write");
  NDArray::registerSpecialUse({generatedTokenIds}, {});
}

void gatherEmbeddingForToken(NDArray* embeddingTable, LongType tokenId,
                             NDArray* destEmbeddingRow, LaunchContext* context) {
  if (embeddingTable == nullptr || destEmbeddingRow == nullptr) {
    THROW_EXCEPTION("CUDA decode-token-step received a null embedding table or destination row");
  }
  if (embeddingTable->rankOf() != 2) {
    THROW_EXCEPTION("CUDA decode-token-step requires a rank-2 embedding table");
  }
  if (tokenId < 0 || tokenId >= embeddingTable->sizeAt(0)) {
    THROW_EXCEPTION("CUDA decode-token-step received an out-of-range token id for embedding gather");
  }
  if (destEmbeddingRow->dataType() != embeddingTable->dataType()) {
    THROW_EXCEPTION("CUDA decode-token-step embedding gather requires matching data types");
  }
  const LongType hidden = embeddingTable->sizeAt(1);
  if (destEmbeddingRow->lengthOf() != hidden) {
    THROW_EXCEPTION("CUDA decode-token-step destination row length does not match the embedding width");
  }
  LongType destDim = 0;
  if (hidden > 1 && !shape::isCommonVector(destEmbeddingRow->shapeInfo(), destDim)) {
    THROW_EXCEPTION("CUDA decode-token-step destination row must be a vector view");
  }
  const cudaStream_t stream = resolveStream(context);

  const size_t elementSize = DataTypeUtils::sizeOfElement(embeddingTable->dataType());
  const LongType srcRowStride = embeddingTable->strideAt(0);
  const LongType srcElementStride = embeddingTable->strideAt(1);
  const LongType dstElementStride = hidden > 1 ? destEmbeddingRow->strideAt(destDim) : 1;

  NDArray::prepareSpecialUse({destEmbeddingRow}, {embeddingTable});
  const auto* src = static_cast<const char*>(embeddingTable->specialBuffer()) +
                    static_cast<size_t>(tokenId * srcRowStride) * elementSize;
  auto* dst = static_cast<char*>(destEmbeddingRow->specialBuffer());
  // Device-to-device and stream-ordered: the next step's plan replay on the same
  // stream reads destEmbeddingRow after it (no host wait).
  // Both buffers are pool memory: copies go through the readiness-aware pool path.
  if (srcElementStride == 1 && dstElementStride == 1) {
    requireCuda(sd::memory::CudaMemoryPool::memcpyAsync(dst, src, static_cast<size_t>(hidden) * elementSize,
                                                        cudaMemcpyDeviceToDevice, stream),
                "embedding gather");
  } else {
    // Strided row or destination view: one element per pitch row. The pool has no 2D copy, so
    // element 0 is copied through CudaMemoryPool::memcpyAsync, which enqueues the src/dst
    // allocation-readiness waits on this stream; the remaining hidden-1 pitch rows then follow
    // in stream order with cudaMemcpy2DAsync (no element is copied twice).
    requireCuda(sd::memory::CudaMemoryPool::memcpyAsync(dst, src, elementSize, cudaMemcpyDeviceToDevice, stream),
                "strided embedding gather (element 0)");
    if (hidden > 1) {
      const size_t dstPitch = static_cast<size_t>(dstElementStride) * elementSize;
      const size_t srcPitch = static_cast<size_t>(srcElementStride) * elementSize;
      requireCuda(cudaMemcpy2DAsync(dst + dstPitch, dstPitch, src + srcPitch, srcPitch, elementSize,
                                    static_cast<size_t>(hidden - 1), cudaMemcpyDeviceToDevice, stream),
                  "strided embedding gather");
    }
  }
  NDArray::registerSpecialUse({destEmbeddingRow}, {embeddingTable});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
