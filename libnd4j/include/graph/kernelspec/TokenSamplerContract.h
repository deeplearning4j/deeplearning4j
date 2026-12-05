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

#ifndef LIBND4J_KERNELSPEC_TOKENSAMPLERCONTRACT_H
#define LIBND4J_KERNELSPEC_TOKENSAMPLERCONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

// The DATA_MOVEMENT token_sample row's contract (ADR-0141 extension), decoded
// once from the row (KernelSpec::tokenSamplerExpansion) and the invocation's
// own TArgs/IArgs/wiring -- mirrors RecurrentScanContract.h / AttentionContract.h's
// split of "what a slot reads" from "the value it computes". The native
// algorithm (temperature scale, an exact top-k bit-radix threshold, a top-p
// weight bisection, a Philox uniform draw, and an index-order CDF scan with a
// greedy fallback -- all documented in token_sample_semantics.h) is
// control-flow, not a monoid fold, so it is ONE shared program,
// emitTokenSampleProgram (TokenPrograms.h), that every lane runs from this
// contract's plain fields; a lane supplies only its ExprLaneTable and
// TensorLaneTable statements, and its driver binds the streams. The filter
// rows (sampling_penalties, typical_p_filter, xtc_filter) have their own
// contract (TokenFilterContract.h) and program (emitTokenFilterProgram).
//
// This file intentionally never branches on an op name: a lane reads this
// contract's fields, never the row's name, exactly like every other
// KernelSpec-row-driven contract in this directory.
namespace sd {
namespace kernelspec {

// The fixed prompt-history capacity of a decode session's penalty state (the
// [1, cap] INT64 history buffer; Java: SdxVulkanSamplerCompiler.MAX_SESSION_HISTORY):
// one recorded module covers every history length up to it.
inline constexpr int64_t kDecodeSamplerHistoryCapacity = int64_t{1} << 20;

// TokenSamplerExpansion and tokenSamplerExpansionName() are declared once, in
// KernelSpec.h (KernelSpec::tokenSamplerExpansion's own field type) -- this
// header includes KernelSpec.h above and must not redeclare them here.

// greedy iff (temperature <= 0 && topK <= 0 && topP <= 0) -- tokenSampleLauncher's
// own predicate (helpers/cuda/token_sample.cu, mirrored by the CPU helper):
// GREEDY takes the kept argmax under the shared greedyTakeOther tie rule
// (larger value wins; an exact tie goes to the LOWER index); SAMPLE runs the
// full temperature + top-k + top-p multinomial pipeline.
enum class TokenSamplerMode : uint8_t { GREEDY = 0, SAMPLE };

// Where the Philox root seed for the SAMPLE draw comes from (token_sample_semantics.h
// resolveTokenSampleSeed / tokenSampleContextRoot; ADR 0126):
//   FIXED:        seed > 0. The positive seed is read AS IS through the live
//                 STEP_SEED operand on every invocation; no RandomGenerator lease.
//   CONTEXT_ROOT: seed <= 0. The root is read from the op's own device-resident
//                 RandomGenerator in stream order (so a replayed launch reads the
//                 state its predecessor advanced) and the generator advances by
//                 kTokenSampleContextSteps (token_sample_semantics.h) after the
//                 draw -- never by the row's element count, unlike the generic
//                 random-generation rows RandomGenerationContract.h describes.
enum class TokenSamplerSeedSource : uint8_t { FIXED = 0, CONTEXT_ROOT };

// The contract of the token_sample slot in slots[slotIdx] (or, for the shape-only
// overload, in the ADR-0141 case-4 admission-safe shape array), decoded from the
// row's TokenSamplerExpansion plus the invocation's own TArgs/IArgs/wiring.
// A non-empty `reason` means no lane may contract this slot -- it is reserved
// for a genuine structural error (an unexpected rank, operand count, or dtype),
// never a lane feature gap: a lane that cannot yet build a mode/dtype
// combination this contract accepts must say so itself, not by widening
// `reason` here.
struct TokenSamplerContract {
  std::string reason;
  const KernelSpec* row = nullptr;

  // Row geometry, from the logits operand's own shape (rank 1 [V], rank 2
  // [rows, V], or rank 3 [rows, seqLen, V] -- tokenSampleRowsAndVocab's own
  // rule: the sampled position is always the LAST sequence position).
  int64_t rows = 1;
  int64_t seqLen = 1;
  int64_t vocabSize = 0;

  // The logits' own storage dtype, and the accumulator dtype every
  // probability-mass computation (rowMax, weights, sums, the draw target)
  // folds in -- AccType<T>::type: FLOAT32 for every storage dtype except
  // DOUBLE, which accumulates in DOUBLE itself (helpers/cuda/token_sample.cu
  // AccType; CPU's helper uses the identical rule).
  DataType storageType = DataType::INHERIT;
  DataType accType = DataType::INHERIT;

  TokenSamplerMode mode = TokenSamplerMode::GREEDY;

  // SAMPLE fields; left at their default (inactive) value under GREEDY.
  float invTemperature = 1.0f;  // tokenSampleInverseTemperature(temperature); multiply, never divide.
  int32_t topK = 0;             // IArg(0); active iff 0 < topK < vocabSize.
  float topP = 0.0f;            // TArg(1); active iff 0 < topP < 1 (sumK > 0 is a runtime condition).

  TokenSamplerSeedSource seedSource = TokenSamplerSeedSource::FIXED;
  int64_t fixedRootSeed = 0;  // FIXED seed snapshot for parameter inspection, never a compiled constant.
  // The IArg the seed is read from (IArg(1)); -1 when the call states none. A
  // FIXED SAMPLE reads it at each execution (RowDispatch's STEP_SEED scalar
  // operand): a decode step's seed is a per-call argument, not a plan constant.
  int seedIArg = -1;

  // Stop-suppression tail (TokenSamplePolicyTail, token_sample.h): token ids a
  // lane must treat as masked in addition to any maskSrc column, exactly as
  // suppressStopTokens would have overwritten them in place before sampling.
  // Decoded from the IArg tail following topK/seed (parseTokenSamplePolicyTail's
  // own baseIArgs = 2), gated by its own suppresses() rule (minNewTokens > 0 &&
  // generatedTokenOffset < minNewTokens) for this call's IArgs.
  std::vector<int32_t> suppressedIds;
  // The same tail, independent of this call's generatedOffset: its stop ids
  // (empty when minNewTokens is 0 or the tail names none), minNewTokens, and
  // the IArg holding generatedOffset (-1 without a tail). The central program
  // gates policyStopIds by generatedOffset < minNewTokens at run time, reading
  // generatedOffset as a GENERATED_OFFSET runtime-state operand.
  std::vector<int32_t> policyStopIds;
  int32_t minNewTokens = 0;
  int generatedOffsetIArg = -1;

  // Optional packed allow-bitmask input (token_sample.h TokenSampleMaskLayout):
  // hasMask false means every column is allowed (maskSrc stays -1). This
  // contract validates the mask's rank/word-count/row-count (resolveTokenSampleMask's
  // own format rules) but never its strides -- like every *Src field above, a
  // lane resolves strides itself from its own full tensor representation
  // (e.g. Triton's TritonKernelExprTensor, built from the live shape-info the
  // lane already fetches via its own ShapeResolver), not from this contract.
  bool hasMask = false;
  int maskSrc = -1;  // *Src convention: dispatch-local source; -1 when absent.

  // The block width (threads/lanes) the native CUDA kernel's shared-memory
  // halving-tree reductions fold over for this op (getLaunchDims("token_sample").y,
  // a power of two in [1, 256] -- tokenSampleBlockIsValid). This header stays
  // CUDA-build-neutral and therefore never queries the live launch-dims cache
  // itself; describeTokenSamplerContract fills this with the documented default
  // below, and a CUDA-side lane (TritonTokenProgram.inc) that wants the
  // *live* configured width queries getLaunchDims("token_sample") directly, the
  // same way it already chooses its own blockSize/numWarps/numStages.
  int32_t nativeLaneWidth = 256;

  // Dispatch-local sources (*Src convention: input i is i, output k is
  // numInputs + k).
  int logitsSrc = -1;
  int outSlot = -1;

  // Raw 0-based operand positions in describeTokenSamplerContractFromShapes's
  // own `inputs` array (ADR-0141's convention) -- set only by that
  // function and translated into *Src immediately afterward; a caller of the
  // two describeTokenSamplerContract overloads below never reads these.
  int logitsIdx = -1;
  int maskIdx = -1;

  // ── the stored-rows readers (ADR-0188 decision 3) ──────────────────────────
  // PROBABILITY_ROW_SAMPLE and SPECULATIVE_VERIFY read the family's STORED
  // probability rows instead of logits: no temperature/topK/topP, no mask, no
  // policy tail, no mode. The draw is the index-order inverse CDF over caller
  // weights; the verification is the accept test + residual/bonus draw over
  // the stored target and draft rows. The uniforms come from the row's own
  // ROOT_SEED IArg (a resolved positive step root the caller states per call),
  // never from a RandomGenerator lease.
  //
  // PROBABILITY_ROW_SAMPLE inputs: [0] the probability rows (C-ordered
  // floating weights, rows * vocab elements of any rank; logitsIdx points at
  // it), IArgs [0] rootSeed > 0, [1] firstRow >= 0.
  //
  // SPECULATIVE_VERIFY inputs: [0] targetProbs [1, K+1, V] floating (logitsIdx),
  // [1] draftProbs [1, K, V] of the same dtype WHEN hasDraftProbs (the
  // stochastic three-input form; the deterministic point-mass form omits it
  // and the ids ride logitsIdx + 1), then draftTokenIds [K] INT64. IArgs
  // [0] rootSeed > 0, [1] rowBase >= 1 (default kSpeculativeVerifyRowBase = 1;
  // row 0 is the scalar sampler's own).
  bool storedRows = false;       // true for the two stored-rows expansions.
  bool hasDraftProbs = false;    // SPECULATIVE_VERIFY's stochastic form.
  int draftProbsIdx = -1;        // hasDraftProbs: the draft-rows operand.
  int draftTokenIdsIdx = -1;     // SPECULATIVE_VERIFY: the drafts operand.
  LongType rootSeed = 0;         // the ROOT_SEED IArg's value (> 0, validated).
  LongType rowBase = 0;          // rowBase IArg (verify, >= 1) or firstRow (row sample, >= 0).
  int rootSeedIArg = -1;         // the IArg holding rootSeed; -1 without one.
  int rowBaseIArg = -1;          // the IArg holding rowBase/firstRow; -1 without one.

  bool ok() const { return reason.empty(); }
};

// The shape/dtype of one operand, exactly as much as
// describeTokenSamplerContractFromShapes needs -- mirrors
// RecurrentScanContract.h's RecurrentScanOperandShape: it never reads an
// NDArray, a plan slot, or an MLIR Value directly.
struct TokenSamplerOperandShape {
  int rank = -1;
  DataType dtype = DataType::UNKNOWN;
  LongType dims[SD_MAX_RANK] = {};
  LongType dimAt(int d) const { return (d >= 0 && d < SD_MAX_RANK) ? dims[d] : -1; }
};

// The ONE shared entry point for every shape/arg-driven TokenSamplerContract
// field: rows/seqLen/vocabSize, storageType/accType, mode, invTemperature/
// topK/topP, seedSource/fixedRootSeed, suppressedIds, hasMask/maskRowStride/
// maskWordStride, nativeLaneWidth, and the *Idx operand-position fields.
// Knows nothing about NativeSlot/plan wiring or MLIR -- describeImpl
// (TokenSamplerContract.cpp) and a Triton standalone-slot program each build
// a TokenSamplerOperandShape[] from their own representation, call this
// function, and translate the returned *Idx fields into their own operand
// index space themselves.
//
// numInputs/inputs follow the op's own operand order: input 0 is logits,
// input 1 (when present, numInputs == 2) is the optional packed mask.
// numTArgs/tArgs, numIArgs/iArgs mirror ops/declarable/generic/nn/token_sample.cpp's
// own layout: TArg(0) = temperature, TArg(1) = topP, IArg(0) = topK,
// IArg(1) = seed, and an optional decode-policy tail (parseTokenSamplePolicyTail)
// starting at IArg(2).
// Argument-only projection for runtime-parameter lanes (e.g. Vulkan). It
// decodes the same defaults, mode, seed and suppression policy without
// fabricating operand geometry. Shape/dtype admission still uses the full
// FromShapes contract below.
TokenSamplerContract describeTokenSamplerParameters(TokenSamplerExpansion expansion, int numTArgs,
                                                     const double* tArgs, int numIArgs, const LongType* iArgs);

TokenSamplerContract describeTokenSamplerContractFromShapes(TokenSamplerExpansion expansion,
                                                              const TokenSamplerOperandShape* inputs, int numInputs,
                                                              int numTArgs, const double* tArgs, int numIArgs,
                                                              const LongType* iArgs);

// The contract of the described token_sample slot, identified by its op-table
// row's TokenSamplerExpansion; its operand shapes and args come from the
// descriptor and its sources are dispatch-local.
TokenSamplerContract describeTokenSamplerContract(const SlotDescriptor& slot);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_TOKENSAMPLERCONTRACT_H
