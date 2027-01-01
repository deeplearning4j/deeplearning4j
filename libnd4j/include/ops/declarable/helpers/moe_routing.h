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

#ifndef LIBND4J_MOE_ROUTING_H
#define LIBND4J_MOE_ROUTING_H

#include <array/NDArray.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

/**
 * MoE top-K routing with sigmoid gating (DeepSeek V3/R1 style).
 *
 * Unlike softmax routing (normalized), sigmoid routing computes independent
 * per-expert probabilities: score_e = sigmoid(logit_e + bias_e).
 * Then selects top-K experts per token.
 *
 * @param context       launch context
 * @param gatingLogits  [numTokens, numExperts] raw router logits
 * @param expertBias    [numExperts] optional per-expert bias (may be nullptr)
 * @param expertScores  [numTokens, topK] output routing weights
 * @param expertIndices [numTokens, topK] output selected expert indices
 * @param topK          number of experts per token
 * @param renormalize   if true, normalize selected scores to sum to 1
 * @param routingScale  multiplicative scale applied to final routing weights
 */
SD_LIB_HIDDEN void moeTopkSigmoid(LaunchContext* context,
                                    NDArray* gatingLogits,
                                    NDArray* expertBias,
                                    NDArray* expertScores,
                                    NDArray* expertIndices,
                                    int topK,
                                    bool renormalize,
                                    float routingScale);

/**
 * Extended MoE top-K routing with sigmoid gating supporting bias space and norm epsilon.
 *
 * biasMode:
 *   0 = legacy: score_e = sigmoid(logit_e + bias_e) for both selection and output weight
 *   1 = score-space (NemoChonk-Nano / DeepSeek V3): prob_e = sigmoid(logit_e),
 *       sel_e = prob_e + bias_e, select top-K by sel_e, output unbiased prob_e
 *   2 = logit-space (NemoChonk-Flash): prob_e = sigmoid(logit_e),
 *       sel_e = logit_e + bias_e, select top-K by sel_e, output unbiased prob_e
 */
SD_LIB_HIDDEN void moeTopkSigmoid(LaunchContext* context,
                                    NDArray* gatingLogits,
                                    NDArray* expertBias,
                                    NDArray* expertScores,
                                    NDArray* expertIndices,
                                    int topK,
                                    bool renormalize,
                                    float routingScale,
                                    int biasMode,
                                    float normEps);

/**
 * Sparse indexed / token-grouped routed MoE FFN supporting both packed MXFP4 (U8 + UE8M0)
 * and dense floating expert weights without gathering or dequantizing full expert banks.
 *
 * actKind: 0 = clamped squared-ReLU (relu(c*tanh(v/c))^2), 1 = squared-ReLU, 2 = SiLU.
 */
SD_LIB_HIDDEN void moeIndexedFfn(LaunchContext* context,
                                   NDArray* x,
                                   NDArray* wUp,
                                   NDArray* wDown,
                                   NDArray* topkIdx,
                                   NDArray* topkWeights,
                                   NDArray* wUpScale,
                                   NDArray* wDownScale,
                                   NDArray* output,
                                   int actKind,
                                   float clampScale);

/**
 * Sparse indexed / token-grouped routed MoE FFN for ModelOpt split-scale NVFP4 expert banks:
 *   wUp:         UINT8 [E, M_up, D_in/2]  (M_up = 2*H_exp for SwiGLU [gate; up], else H_exp)
 *   wDown:       UINT8 [E, D_in, H_exp/2]
 *   wUpScale:    FLOAT8 (or UINT8 E4M3FN) [E, M_up, D_in/16]
 *   wDownScale:  FLOAT8 (or UINT8 E4M3FN) [E, D_in, H_exp/16]
 *   wUpGlobal:   FLOAT32 [E, 2] for SwiGLU ([e,0]=gate scale_2, [e,1]=up scale_2), or [E] for 1-proj
 *   wDownGlobal: FLOAT32 [E]    ([e]=down scale_2)
 */
SD_LIB_HIDDEN void moeIndexedFfnNvfp4(LaunchContext* context,
                                        NDArray* x,
                                        NDArray* wUp,
                                        NDArray* wDown,
                                        NDArray* topkIdx,
                                        NDArray* topkWeights,
                                        NDArray* wUpScale,
                                        NDArray* wDownScale,
                                        NDArray* wUpGlobal,
                                        NDArray* wDownGlobal,
                                        NDArray* output,
                                        int actKind,
                                        float clampScale);

/**
 * Extended sparse indexed / token-grouped routed MoE FFN supporting:
 * - Dense or GGML-packed (0..22 + 23=GGML MXFP4) 1-projection (actKind 0..2)
 * - Dense or GGML-packed SwiGLU (actKind 3), either separate wGate + wUp or fused wUp [E, 2*hExp, ...].
 * Pass gateQuantType/upQuantType/downQuantType = -1 for dense float weights.
 */
SD_LIB_HIDDEN void moeIndexedFfnExtended(LaunchContext* context,
                                         NDArray* x,
                                         NDArray* wGate,
                                         NDArray* wUp,
                                         NDArray* wDown,
                                         NDArray* topkIdx,
                                         NDArray* topkWeights,
                                         NDArray* output,
                                         int actKind,
                                         float clampScale,
                                         int gateQuantType,
                                         int upQuantType,
                                         int downQuantType,
                                         LongType hExp);

SD_LIB_HIDDEN void clampedSquaredRelu(LaunchContext* context,
                                        NDArray* input,
                                        NDArray* output,
                                        float clampScale);

SD_LIB_HIDDEN void wideStreamReadRmsNorm(LaunchContext* context,
                                           NDArray* streams,
                                           NDArray* readW,
                                           NDArray* normW,
                                           NDArray* output,
                                           float eps);

SD_LIB_HIDDEN void wideStreamMixWrite(LaunchContext* context,
                                        NDArray* streams,
                                        NDArray* mixW,
                                        NDArray* writeW,
                                        NDArray* update,
                                        NDArray* output);

SD_LIB_HIDDEN void dsaLightningIndexer(LaunchContext* context,
                                         NDArray* idxQ,
                                         NDArray* idxK,
                                         NDArray* idxW,
                                         NDArray* pastQsaKCache,
                                         NDArray* causalMask,
                                         NDArray* cachePosition,
                                         NDArray* qsaKCacheOut,
                                         NDArray* effectiveMask,
                                         int topK,
                                         float wScale,
                                         float maskFill);

SD_LIB_HIDDEN void qsaBlockIndexer(LaunchContext* context,
                                     NDArray* idxQ,
                                     NDArray* kRaw,
                                     NDArray* kNormWeight,
                                     NDArray* pastQsaKCache,
                                     NDArray* causalMask,
                                     NDArray* cachePosition,
                                     NDArray* positionOffset,
                                     NDArray* qsaKCacheOut,
                                     NDArray* effectiveMask,
                                     int topKBlocks,
                                     int compressRatio,
                                     int ropeType,
                                     int rotaryDim,
                                     bool hasKNorm,
                                     float scale,
                                     float maskFill,
                                     float ropeFreqBase,
                                     float normEps);

SD_LIB_HIDDEN void gdpPrepareInputs(LaunchContext* context,
                                      NDArray* convOut,
                                      NDArray* betaLin,
                                      NDArray* alphaLin,
                                      NDArray* dtBias,
                                      NDArray* ssmA,
                                      NDArray* qFlat,
                                      NDArray* kFlat,
                                      NDArray* vFlat,
                                      NDArray* betaFlat,
                                      NDArray* gFlat,
                                      int H,
                                      int Dk,
                                      int Dv,
                                      int r,
                                      float l2Eps,
                                      float ssmDecayMin);

SD_LIB_HIDDEN void gdpGatedRmsNorm(LaunchContext* context,
                                     NDArray* gdrOut,
                                     NDArray* gateLin,
                                     NDArray* ssmNormW,
                                     NDArray* output,
                                     int r,
                                     float eps);

SD_LIB_HIDDEN void groupedRmsNorm(LaunchContext* context,
                                    NDArray* x,
                                    NDArray* weight,
                                    NDArray* output,
                                    int hc,
                                    float eps);

SD_LIB_HIDDEN void hcGatedMean(LaunchContext* context,
                                 NDArray* xn,
                                 NDArray* gate,
                                 NDArray* output,
                                 int hc);

SD_LIB_HIDDEN void hcCombine(LaunchContext* context,
                               NDArray* residual,
                               NDArray* blockOut,
                               NDArray* inject,
                               NDArray* output,
                               int hc);

SD_LIB_HIDDEN void dflashGroupedConv(LaunchContext* context,
                                     NDArray* x,
                                     NDArray* delta,
                                     NDArray* base,
                                     NDArray* output,
                                     int blockSize,
                                     int groupSize,
                                     int taps);

SD_LIB_HIDDEN void dflashCandidateSelect(LaunchContext* context,
                                         NDArray* logits,
                                         NDArray* projHidden,
                                         NDArray* predCodebook,
                                         NDArray* succCodebook,
                                         NDArray* anchorIds,
                                         NDArray* selectedIds,
                                         int topK,
                                         float outputMultiplier,
                                         float softcap,
                                         NDArray* mtpLogits = nullptr,
                                         NDArray* vocabShortlist = nullptr,
                                         float mtpWeight = 0.0f,
                                         float mohpSharpness = 1.0f,
                                         int mtpExtraCandidates = 2);

SD_LIB_HIDDEN void casperLmHead(LaunchContext* context,
                                NDArray* activations,
                                NDArray* exactWeights,
                                NDArray* packed2Bit,
                                NDArray* groupMeta,
                                NDArray* rowBounds,
                                NDArray* output,
                                int exactQuantType,
                                LongType V,
                                LongType K,
                                int groupSize,
                                int capacity,
                                int maxScreenRows,
                                float margin);

/**
 * MoE top-K routing with softmax gating.
 *
 * Computes softmax over gating logits, then selects top-K experts.
 * Supports optional tanh softcapping for logit clamping.
 *
 * @param context       launch context
 * @param gatingLogits  [numTokens, numExperts] raw router logits
 * @param expertScores  [numTokens, topK] output routing weights
 * @param expertIndices [numTokens, topK] output selected expert indices
 * @param topK          number of experts per token
 * @param renormalize   if true, renormalize selected top-K scores
 * @param softcapScale  if > 0, apply tanh(logits/scale)*scale before softmax
 */
SD_LIB_HIDDEN void moeTopkSoftmax(LaunchContext* context,
                                    NDArray* gatingLogits,
                                    NDArray* expertScores,
                                    NDArray* expertIndices,
                                    int topK,
                                    bool renormalize,
                                    float softcapScale);

/**
 * MoE align block size: sort and pad tokens per expert for uniform batched GEMM.
 *
 * Takes expert assignments and produces:
 * - sorted_token_ids: token indices sorted by expert, padded to blockSize multiples
 * - expert_ids: which expert each sorted position belongs to
 * - num_tokens_per_expert: count of real (non-padding) tokens per expert
 *
 * @param context              launch context
 * @param expertIndices        [numTokens, topK] selected expert indices
 * @param numExperts           total number of experts
 * @param blockSize            pad each expert's tokens to this multiple
 * @param sortedTokenIds       [totalPaddedTokens] output sorted token indices
 * @param expertIds            [totalPaddedTokens] output expert id per position
 * @param numTokensPerExpert   [numExperts] output token count per expert
 */
SD_LIB_HIDDEN void moeAlignBlockSize(LaunchContext* context,
                                      NDArray* expertIndices,
                                      int numExperts,
                                      int blockSize,
                                      NDArray* sortedTokenIds,
                                      NDArray* expertIds,
                                      NDArray* numTokensPerExpert);

/**
 * MoE output summation: aggregate top-K expert outputs per token.
 *
 * input[numTokens, topK, hiddenDim] -> output[numTokens, hiddenDim]
 * output[t, d] = sum_k(input[t, k, d] * weights[t, k])
 *
 * @param context       launch context
 * @param expertOutputs [numTokens, topK, hiddenDim] per-expert outputs
 * @param routingWeights [numTokens, topK] routing weights
 * @param output        [numTokens, hiddenDim] aggregated output
 * @param topK          number of experts per token
 */
SD_LIB_HIDDEN void moeSumReduce(LaunchContext* context,
                                 NDArray* expertOutputs,
                                 NDArray* routingWeights,
                                 NDArray* output,
                                 int topK);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_MOE_ROUTING_H
