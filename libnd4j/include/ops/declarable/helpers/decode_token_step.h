/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#ifndef LIBND4J_HELPERS_DECODE_TOKEN_STEP_H
#define LIBND4J_HELPERS_DECODE_TOKEN_STEP_H

#include <array/NDArray.h>
#include <graph/GraphBackend.h>
#include <ops/declarable/helpers/token_sample.h>
#include <system/op_boilerplate.h>

#include <memory>

namespace sd {
namespace ops {
namespace helpers {

/**
 * Per-decode device-resident token sampler (approved design: stage once per
 * decode, then each step = runtime-param update + replay + 16-byte result
 * readback). A backend that keeps logits on a device provides one through
 * createDecodeTokenSampler(); autoregressive_decode then calls sample() for
 * every scalar-path step INSTEAD of tokenSamplePolicy + readSampledTokenId.
 * Backends without one (CPU) return nullptr and keep the
 * tokenSamplePolicy path.
 *
 * sample() has exactly tokenSamplePolicy's contract for the scalar
 * GREEDY/SAMPLE policies -- same stage gates, same seed rule (config.seed is
 * the step seed; resolved with resolveTokenSampleSeed), same stop-token
 * suppression -- and returns the selected token id on the host. `history` is
 * exactly the inputIds tokenSamplePolicy would receive for this step (the
 * prompt ids at step 0, generatedTokenIds[0, step) after); the sampler keeps
 * its penalty counts device-resident and reads `history` only when it has to
 * (re)seed them. The caller's logits are never written.
 */
class DecodeTokenSampler {
 public:
  virtual ~DecodeTokenSampler() = default;

  virtual LongType sample(NDArray* logits, NDArray* history,
                          const TokenSampleConfig& config, LongType step,
                          TokenSampleResult* result) = 0;

  /**
   * Tokens reached generatedTokenIds without going through sample() (a
   * speculative / multi-token step): the device-resident penalty counts no
   * longer match the history, so later steps reseed them from `history`.
   */
  virtual void invalidateHistory() = 0;
};

/**
 * nullptr when this backend samples through tokenSamplePolicy. Device samplers
 * inherit the actual decode plan's bundle policy; they must not default to JIT.
 */
SD_LIB_HIDDEN std::unique_ptr<DecodeTokenSampler> createDecodeTokenSampler(
    LaunchContext* context, const graph::GraphCompilationPolicy& compilationPolicy);

/**
 * Decode-loop submission scope. CUDA enqueues a whole decode step -- graph
 * launches, parameter uploads, sampler kernels, the token write and the next
 * embedding gather -- on one in-order stream, and the host blocks once per
 * step, at the token readback. Backends that batch queue submissions open the
 * equivalent window here (Vulkan: every submission of the step joins ONE
 * vkQueueSubmit, flushed by the readback's single wait); work enqueued after a
 * readback joins the next step's submission. Returns an opaque state for
 * endDecodeSubmissionScope (nullptr when nothing was opened; CPU always).
 */
SD_LIB_HIDDEN void* beginDecodeSubmissionScope(LaunchContext* context);
/** Close the scope; pending work goes to the device without a host wait. */
SD_LIB_HIDDEN void endDecodeSubmissionScope(void* state);

class DecodeSubmissionScope {
 public:
  explicit DecodeSubmissionScope(LaunchContext* context)
      : state_(beginDecodeSubmissionScope(context)) {}
  ~DecodeSubmissionScope() { endDecodeSubmissionScope(state_); }
  DecodeSubmissionScope(const DecodeSubmissionScope&) = delete;
  DecodeSubmissionScope& operator=(const DecodeSubmissionScope&) = delete;

 private:
  void* state_ = nullptr;
};

/**
 * Backend-split per-step decode bookkeeping, shared by cpu/autoregressive_decode.cpp
 * (and eventually cuda/cuda autoregressive_decode.cu) for the three small operations
 * every decode step needs after tokenSamplePolicy has written a sampled token:
 *   1. read the sampled token id back to the host (the one documented, unavoidable
 *      host sync per step -- needed for loop control: bounds/stop-token checks,
 *      generatedTokenIds bookkeeping, and the caller's tokenCallback, none of which
 *      can run purely device-side),
 *   2. record it into the generatedTokenIds output array,
 *   3. gather the corresponding embedding-table row into the next step's input
 *      embedding buffer.
 *
 * None of these three touch the full [batch, vocabSize] logits row -- that is the
 * actual elimination target of this change. The CPU implementation
 * (cpu/decode_token_step.cpp) is a direct host-memory operation for all three (CPU
 * arrays already live in host memory, so this is free). The Vulkan implementation
 * (vulkan/decode_token_step.cpp) performs one 8-byte device-to-host readback for (1)
 * and keeps (2)/(3) entirely on-device via small host-to-device / device-to-device
 * copies, using the resolved host-known token id as a copy offset rather than a
 * device-side gather index.
 */

// The one unavoidable host readback per decode step: reads the scalar INT64 token id
// written into `sampledToken` ([1], or [1,1] for the rank-2-only Vulkan catalog path)
// by tokenSample / tokenSampleWithPenalties / tokenSamplePolicy.
SD_LIB_HIDDEN LongType readSampledTokenId(NDArray* sampledToken, LaunchContext* context);

// Store `tokenId` into generatedTokenIds[step] without reading generatedTokenIds back
// to host. `tokenId` is a host LongType -- readSampledTokenId must already have run,
// since loop control (bounds/stop-token checks, the caller's tokenCallback) needs the
// token id on the host before this call anyway, so there is no benefit to a
// device-resident index here.
SD_LIB_HIDDEN void writeGeneratedToken(NDArray* generatedTokenIds, LongType step,
                                       LongType tokenId, LaunchContext* context);

// Copy embeddingTable[tokenId, :] into destEmbeddingRow, in-place, without any
// full-embedding-table host round trip. `tokenId` is a host LongType for the same
// reason as writeGeneratedToken.
SD_LIB_HIDDEN void gatherEmbeddingForToken(NDArray* embeddingTable, LongType tokenId,
                                           NDArray* destEmbeddingRow,
                                           LaunchContext* context);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_DECODE_TOKEN_STEP_H
