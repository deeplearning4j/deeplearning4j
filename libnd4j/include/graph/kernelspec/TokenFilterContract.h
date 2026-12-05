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

#ifndef LIBND4J_KERNELSPEC_TOKENFILTERCONTRACT_H
#define LIBND4J_KERNELSPEC_TOKENFILTERCONTRACT_H

#include <graph/kernelspec/TokenSamplerContract.h>

#include <cstdint>
#include <string>
#include <vector>

// The contract of the DATA_MOVEMENT token-filter rows (ADR-0141 extension):
// sampling_penalties (TokenSamplerExpansion::PENALTIES: repetition/frequency/
// presence penalties then min-p), typical_p_filter (TYPICAL_P) and xtc_filter
// (XTC). Decoded once from the row's TokenSamplerExpansion plus the
// invocation's own TArgs/IArgs/wiring. The ONE program every lane runs is
// emitTokenFilterProgram (TokenPrograms.h); a lane supplies its token
// statements only, never a filter formula.
//
// Every filter op shares stage 1 with token_sample (token_sample_semantics.h):
// a token-mask-cleared column or a suppressed stop id reads as the dtype mask
// sentinel at the LAST sequence position, leading positions are copied
// unchanged, and each op's own stage then runs over the staged row.
namespace sd {
namespace kernelspec {

struct TokenFilterContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  TokenSamplerExpansion kind = TokenSamplerExpansion::NONE;

  // Logits geometry -- the token_sample rank rule: rank 1 [V], rank 2
  // [rows, V], rank 3 [rows, seqLen, V]; only the last position is filtered.
  int64_t rows = 1;
  int64_t seqLen = 1;
  int64_t vocabSize = 0;
  DataType storageType = DataType::INHERIT;
  DataType accType = DataType::INHERIT;  // AccType<T>: DOUBLE for DOUBLE, else FLOAT32.

  // PENALTIES: TArg(0) repetition (1 = off), TArg(1) frequency, TArg(2)
  // presence, TArg(3) minP. Penalties are active iff any differs from its
  // neutral value (applyLogitPenalties's own gate); min-p iff minP > 0.
  bool penaltiesActive = false;
  double repetitionPenalty = 1.0;
  double frequencyPenalty = 0.0;
  double presencePenalty = 0.0;
  bool minPActive = false;
  double logMinP = 0.0;  // tokenSampleMinPLogThreshold<AccT>(minP), AccT = accType.

  // TYPICAL_P: TArg(0) typicalP, active iff 0 < typicalP < 1.
  bool typicalPActive = false;
  double typicalP = 1.0;

  // XTC: TArg(0) probability (active iff > 0), TArg(1) threshold, IArg(0)
  // seed. The gate draw's root follows TokenSamplerSeedSource: FIXED for
  // seed > 0, CONTEXT_ROOT (the op's own generator, advanced by
  // kTokenSampleContextSteps after the launch) for seed <= 0 -- only while
  // the filter is active, since an inactive XTC never draws.
  bool xtcActive = false;
  double xtcProbability = 0.0;
  double xtcThreshold = 0.1;
  TokenSamplerSeedSource seedSource = TokenSamplerSeedSource::FIXED;
  int64_t fixedRootSeed = 0;
  // XTC: the IArg the seed is read from (IArg(0)); -1 otherwise. An active
  // FIXED XTC reads it at each execution (RowDispatch's STEP_SEED scalar).
  int seedIArg = -1;

  // Stop-suppression tail (parseTokenSamplePolicyTail after the op's own
  // IArgs: base 0, or 1 for xtc_filter's seed), filled only while its gate
  // is open (TokenSamplePolicyTail::suppresses()).
  std::vector<int32_t> suppressedIds;
  // The tail independent of this call's generatedOffset (TokenSamplerContract's
  // policyStopIds / minNewTokens / generatedOffsetIArg).
  std::vector<int32_t> policyStopIds;
  int32_t minNewTokens = 0;
  int generatedOffsetIArg = -1;

  // PENALTIES history: the per-row token counts the program maintains and
  // the penalties read. hasHistory is true when an ids operand is present and
  // the penalties are active; a runtime-parameter lane whose penalty words
  // are device-resident (Vulkan) sets it from its own operand wiring instead.
  bool hasHistory = false;
  DataType historyType = DataType::INT64;  // INT32 or INT64 ids.
  int64_t historyRows = 1;                 // 1: one history row every logits row shares.
  int64_t historyLength = 0;               // ids per history row (rank 0: one id).

  bool hasMask = false;  // optional packed INT32 allow-bitmask (token_sample.h layout).

  // Block width of the native halving-tree reductions (getLaunchDims("token_sample").y).
  int32_t nativeLaneWidth = 256;

  // Dispatch-local sources (*Src convention: input i is i, output k is
  // numInputs + k).
  int logitsSrc = -1;
  int historySrc = -1;
  int maskSrc = -1;
  int outSlot = -1;

  // Raw operand positions in describeTokenFilterContractFromShapes's inputs.
  int logitsIdx = -1;
  int historyIdx = -1;
  int maskIdx = -1;

  bool ok() const { return reason.empty(); }
};

// Argument-only projection (defaults, activity gates, seed and suppression
// policy) for runtime-parameter lanes. Shape admission uses FromShapes.
TokenFilterContract describeTokenFilterParameters(TokenSamplerExpansion expansion, int numTArgs, const double* tArgs,
                                                  int numIArgs, const LongType* iArgs);

// inputs follow the op's own operand order: PENALTIES takes logits, ids and an
// optional mask; TYPICAL_P and XTC take logits and an optional mask.
TokenFilterContract describeTokenFilterContractFromShapes(TokenSamplerExpansion expansion,
                                                          const TokenSamplerOperandShape* inputs, int numInputs,
                                                          int numTArgs, const double* tArgs, int numIArgs,
                                                          const LongType* iArgs);

// The contract of the described token-filter slot (its operand shapes, args
// and dispatch-local sources).
TokenFilterContract describeTokenFilterContract(const SlotDescriptor& slot);

// True for the rows emitTokenFilterProgram owns (PENALTIES, TYPICAL_P, XTC).
inline bool isTokenFilterExpansion(TokenSamplerExpansion expansion) {
  return expansion == TokenSamplerExpansion::PENALTIES || expansion == TokenSamplerExpansion::TYPICAL_P ||
         expansion == TokenSamplerExpansion::XTC;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_TOKENFILTERCONTRACT_H
