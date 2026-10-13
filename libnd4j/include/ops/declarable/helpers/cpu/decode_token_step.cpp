/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <array/NDArray.h>
#include <ops/declarable/helpers/decode_token_step.h>

namespace sd {
namespace ops {
namespace helpers {

// CPU logits already live in host memory: tokenSamplePolicy is the sampler.
std::unique_ptr<DecodeTokenSampler> createDecodeTokenSampler(
    LaunchContext* /*context*/, const graph::GraphCompilationPolicy& /*compilationPolicy*/) {
  return nullptr;
}

// Host memory needs no submission batching: every step operation is direct.
void* beginDecodeSubmissionScope(LaunchContext* /*context*/) { return nullptr; }

void endDecodeSubmissionScope(void* /*state*/) {}

LongType readSampledTokenId(NDArray* sampledToken, LaunchContext* /*context*/) {
  return sampledToken->e<LongType>(0);
}

void writeGeneratedToken(NDArray* generatedTokenIds, LongType step, LongType tokenId,
                         LaunchContext* /*context*/) {
  generatedTokenIds->p(step, tokenId);
}

namespace {

// Moved verbatim from cpu/autoregressive_decode.cpp, which previously defined this
// as a file-local static template and called it directly from two sites (the
// speculative/MTP embedding-lookup step and the scalar-path embedding-lookup step).
// Both call sites now go through gatherEmbeddingForToken below instead, so the
// backend split lives in which decode_token_step.cpp gets compiled, not in
// #if defined(SD_VULKAN) branches inside the shared decode loop.
template <typename T>
void embedLookupCpu(const void* vEmbTable, void* vOutput, LongType tokenId,
                    LongType hidden, LongType tableRowStride) {
  auto embTable = reinterpret_cast<const T*>(vEmbTable);
  auto output = reinterpret_cast<T*>(vOutput);
  LongType baseOffset = tokenId * tableRowStride;
  for (LongType i = 0; i < hidden; i++) {
    output[i] = embTable[baseOffset + i];
  }
}

}  // namespace

void gatherEmbeddingForToken(NDArray* embeddingTable, LongType tokenId,
                             NDArray* destEmbeddingRow, LaunchContext* /*context*/) {
  if (embeddingTable == nullptr || destEmbeddingRow == nullptr) {
    THROW_EXCEPTION("CPU decode-token-step received a null embedding table or destination row");
  }
  // Same contract as vulkan/decode_token_step.cpp: the row index is checked
  // against the table, so the token_sample no-candidate id V (or any other
  // out-of-range id) can never read past the table.
  if (tokenId < 0 || tokenId >= embeddingTable->sizeAt(0)) {
    THROW_EXCEPTION("CPU decode-token-step received an out-of-range token id for embedding gather");
  }
  const LongType hidden = embeddingTable->sizeAt(1);
  const LongType tableRowStride = embeddingTable->strideAt(0);
  BUILD_SINGLE_SELECTOR(embeddingTable->dataType(), embedLookupCpu,
                        (embeddingTable->buffer(), destEmbeddingRow->buffer(), tokenId,
                         hidden, tableRowStride),
                        SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
