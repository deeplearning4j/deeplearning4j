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
//  @author raver119@gmail.com
//

#ifndef LIBND4J_HEADERS_NN_H
#define LIBND4J_HEADERS_NN_H
#include <ops/declarable/headers/common.h>

namespace sd {
namespace ops {

#if NOT_EXCLUDED(OP_softmax)
DECLARE_CONFIGURABLE_OP(softmax, 1, 1, true, 0, 0);
DECLARE_CONFIGURABLE_OP(softmax_bp, 3, 1, true, 0, 0);
#endif

/**
 * Local response normalization implementation as TF, along the LAST axis (NHWC channels):
 *   y_i = x_i / (bias + alpha * sum_{s = i - depthBefore}^{i + depthAfter} x_s^2)^beta
 * with the window clipped to the axis. alpha is applied as given (not divided by the window size).
 * input: 4D array
 *
 * T args:
 *
 * 0: bias
 * 1: alpha
 * 2: beta
 *
 * Int args:
 * 0: depthBefore - half window before the centre; also the half window after it when Int arg 1 is absent,
 *    which is the symmetric TF depth_radius window of size 2 * depth + 1
 * 1: depthAfter - optional half window after the centre (defaults to Int arg 0). An even ONNX LRN size maps to
 *    depthBefore = floor((size - 1) / 2), depthAfter = ceil((size - 1) / 2). Platform helpers (cuDNN, oneDNN,
 *    ARM Compute) only take the symmetric window.
 *
 * output - 4D array
 */
#if NOT_EXCLUDED(OP_lrn)
DECLARE_CONFIGURABLE_OP(lrn, 1, 1, true, 3, 0);
#endif

/**
 * Local response normalization - backprop variant.
 * input:
 *  0 - 4D array of data
 *  1 - epsilon - 4D array of approximation
 *
 * T args:
 *
 * 0: bias
 * 1: alpha
 * 2: beta
 *
 * Int args: as lrn (0: depthBefore, optional 1: depthAfter). Element j's gradient sums over the mirrored window
 * [j - depthAfter, j + depthBefore], the set of i whose forward window contains j.
 *
 * output - next approximation as 4D array
 */
#if NOT_EXCLUDED(OP_lrn)
DECLARE_CONFIGURABLE_OP(lrn_bp, 2, 1, true, 3, 0);
#endif

/**
 * Batch normalization implementation.
 * Reference: https://arxiv.org/abs/1502.03167v3
 *
 * Expected arguments:
 * input: input array (any number of dimensions)
 * mean:
 * variance:
 * gamma:
 * beta:
 *
 * Int args:
 * 0: apply scale
 * 1: apply offset
 *
 *
 * T args:
 * 0: epsilon
 */
#if NOT_EXCLUDED(OP_batchnorm)
DECLARE_CUSTOM_OP(batchnorm, 3, 1, false, 1, 2);
/**
 * back prop in batch normalization
 *
 * Expected arguments:
 * input: input array (any number of dimensions)
 * mean:
 * variance:
 * gamma: optional
 * beta: optional
 * dLdOut: next epsilon
 *
 * Int args:
 * 0: apply scale
 * 1: apply offset
 *
 * T args:
 * 0: epsilon
 *
 * output arrays:
 * dL/dInput
 * dL/dMean
 * dL/dVariance
 * dL/dGamma, optional
 * dL/dBeta, optional
 */
DECLARE_CUSTOM_OP(batchnorm_bp, 4, 3, false, 1, 2);
#endif

/**
 * This operation updates parameters with provided gradients, wrt learning rate
 * Expected arguments:
 * x: parameters, any shape
 * y: gradients. same shape as x
 * lr: optional, learning rate
 *
 * T args:
 * 0: optional, learning rate
 */
#if NOT_EXCLUDED(OP_apply_sgd)
DECLARE_CONFIGURABLE_OP(apply_sgd, 2, 1, true, -2, 0);
#endif

/**
 * This operation performs batch normalization of layer, it is based on following article
 * https://arxiv.org/abs/1502.03167. Expected arguments: x: input 4D array of shape [bS,iH,iW,iD] (data format = NHWC)
 * or [bS,iD,iH,iW] (data format = NCHW), where bS - batch size iH - input height iW - input width iD - input depth (or
 * number of channels) scale:  1D input array of scale factors, shape [iD] offset: 1D input array of offsets (shifts),
 * shape [iD] mean: 1D input array of population mean used for inference, shape [iD], this array is required only if
 * isTraining = false variance: 1D input array of population mean used for inference, shape [iD], this array is required
 * only if isTraining = false
 *
 * T input arguments:
 * 0: epsilon, it is optional argument, default value is 0.001, this is small number to be added to the variance of x
 *
 * integer input arguments:
 * 0: dataFormat, may have two values: zero -&gt; NHWC, unity -&gt; NCHW
 * 1: isTraining, may have two values: zero -&gt; inference, unity -&gt; training
 */
#if NOT_EXCLUDED(OP_fused_batch_norm)
DECLARE_CUSTOM_OP(fused_batch_norm, 3, 1, false, 0, 2);
#endif

#if NOT_EXCLUDED(OP_log_softmax)
DECLARE_CONFIGURABLE_OP(log_softmax, 1, 1, true, 0, 0);
DECLARE_CONFIGURABLE_OP(log_softmax_bp, 2, 1, true, 0, 0);
#endif

/**
 * relu_layer = relu(x*w + b)
 */
#if NOT_EXCLUDED(OP_relu_layer)
DECLARE_CUSTOM_OP(relu_layer, 3, 1, false, 0, 0);
#endif
/**
 * applies layer normalization to input
 * y = g * standardize(x) + b
 *
 * see sd::ops::standardize
 *
 */
#if NOT_EXCLUDED(OP_layer_norm)
DECLARE_CONFIGURABLE_OP(layer_norm, 3, 1, true, 0, -2);
DECLARE_CUSTOM_OP(layer_norm_bp, 4, 1, false, 0, -2);
#endif

/**
 * This operation performs dot product attention on the given timeseries input with the given queries
 * out = sum(similarity(k_i, q) * v_i)
 *
 * similarity(k, q) = softmax(k * q) where x * q is the dot product of x and q
 *
 * Optionally with normalization step:
 * similarity(k, q) = softmax(k * q / sqrt(size(q))
 *
 * See also "Attention is all you need" (https://arxiv.org/abs/1706.03762, p. 4, eq. 1)
 *
 * Note: This supports multiple queries at once, if only one query is available the queries vector still has to
 * be 3D but can have queryCount = 1
 *
 * Note: keys and values usually is the same array. If you want to use it as the same array, simply pass it for
 * both.
 *
 * Expected arguments:
 * q: input 3D array "queries" of shape [batchSize, featureKeys, queryCount] or 4D array of shape [batchSize, numHeads,
 * featureKeys, queryCount] k: input 3D array "keys" of shape [batchSize, featureKeys, timesteps] or 4D array of shape
 * [batchSize, numHeads, featureKeys, timesteps] v: input 3D array "values" of shape [batchSize, featureValues,
 * timesteps] or 4D array of shape [batchSize, numHeads, featureValues, timesteps] mask: OPTIONAL; array that defines
 * which values should be skipped of shape [batchSize, timesteps]
 *
 * integer input arguments:
 * 0: normalization, may have two values: zero -&gt; do not apply normalization, one -&gt; apply normalization
 * 1: withWeights, may have two values: zero -&gt; do not return weights, one -&gt; return weights
 *
 * Output Arrays:
 * 0: Attention result arrays of shape [batchSize, featureValues, queryCount] or [batchSize, numHeads, featureValues,
 * queryCount] 1: OPTIONAL; Attention weights of shape [batchSize, timesteps, queryCount] or [batchSize, numHeads,
 * timesteps, queryCount]
 */
#if NOT_EXCLUDED(OP_dot_product_attention)
DECLARE_CUSTOM_OP(dot_product_attention, 3, -1, false, 0, 2);
DECLARE_CUSTOM_OP(dot_product_attention_bp, 4, 3, false, 0, 1);
#endif


/**
 * This operation performs dot product attention on the given timeseries input with the given queries
 * out = sum(similarity(k_i, q) * v_i)
 *
 * similarity(k, q) = softmax(k * q) where x * q is the dot product of x and q
 *
 * Optionally with normalization step:
 * similarity(k, q) = softmax(k * q / sqrt(size(q))
 *
 * See also "Attention is all you need" (https://arxiv.org/abs/1706.03762, p. 4, eq. 1)
 *
 * Note: This supports multiple queries at once, if only one query is available the queries vector still has to
 * be 3D but can have queryCount = 1
 *
 * Note: keys and values usually is the same array. If you want to use it as the same array, simply pass it for
 * both.
 *
 * Expected arguments:
 * q: input 3D array "queries" of shape [batchSize, featureKeys, queryCount] or 4D array of shape [batchSize, numHeads,
 * featureKeys, queryCount] k: input 3D array "keys" of shape [batchSize, featureKeys, timesteps] or 4D array of shape
 * [batchSize, numHeads, featureKeys, timesteps] v: input 3D array "values" of shape [batchSize, featureValues,
 * timesteps] or 4D array of shape [batchSize, numHeads, featureValues, timesteps] mask: OPTIONAL; array that defines
 * which values should be skipped of shape [batchSize, timesteps]
 *
 * integer input arguments:
 * 0: normalization, may have two values: zero -&gt; do not apply normalization, one -&gt; apply normalization
 * 1: withWeights, may have two values: zero -&gt; do not return weights, one -&gt; return weights
 *
 * Output Arrays:
 * 0: Attention result arrays of shape [batchSize, featureValues, queryCount] or [batchSize, numHeads, featureValues,
 * queryCount] 1: OPTIONAL; Attention weights of shape [batchSize, timesteps, queryCount] or [batchSize, numHeads,
 * timesteps, queryCount]
 */
#if NOT_EXCLUDED(OP_dot_product_attention_v2)
// Expanded from DECLARE_CUSTOM_OP to override emptyHandling() = EMPTY_EXECUTE.
// dot_product_attention_v2 accepts OPTIONAL inputs (queryMask/valueMask at slots 3/4,
// and KV-cache placeholders) that are routinely passed as EMPTY arrays meaning "absent".
// The op body already treats empty masks as no-mask (sets them to nullptr). But the
// default EMPTY_SKIP makes DeclarableOp early-return Status::OK WITHOUT executing whenever
// ANY input is empty (DeclarableOp.cpp ~1028, added in df8cee5d5f), leaving the output at
// its zero-init allocation — i.e. an all-zero attention output / unwritten KV cache. Since
// the op produces a NON-EMPTY result from non-empty Q/K/V regardless of the empty masks,
// EMPTY_EXECUTE is the correct policy (mirrors onnx_multi_head_attention below).
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT dot_product_attention_v2 : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS

 public:
  dot_product_attention_v2();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(dot_product_attention_v2)

SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT dot_product_attention_v2_bp : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS

 public:
  dot_product_attention_v2_bp();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(dot_product_attention_v2_bp)
#endif


/**
 * This performs multi-headed dot product attention on the given timeseries input
 * out = concat(head_1, head_2, ..., head_n) * Wo
 * head_i = dot_product_attention(Wq_i*q, Wk_i*k, Wv_i*v)
 *
 * Optionally with normalization when calculating the attention for each head.
 *
 * See also "Attention is all you need" (https://arxiv.org/abs/1706.03762, pp. 4,5, "3.2.2 Multi-Head Attention")
 *
 * This makes use of dot_product_attention OP support for rank 4 inputs.
 *
 * Expected arguments:
 * q: input 3D array "queries" of shape [batchSize, featureKeys, queryCount]
 * k: input 3D array "keys" of shape [batchSize, featureKeys, timesteps]
 * v: input 3D array "values" of shape [batchSize, featureValues, timesteps]
 * Wq: input query projection weights of shape [numHeads, projectedKeys, featureKeys]
 * Wk: input key projection weights of shape [numHeads, projectedKeys, featureKeys]
 * Wv: input value projection weights of shape [numHeads, projectedValues, featureValues]
 * Wo: output projection weights of shape [numHeads * projectedValues, outSize]
 * mask: OPTIONAL; array that defines which values should be skipped of shape [batchSize, timesteps]
 *
 * integer input arguments:
 * 0: normalization, may have two values: zero -&gt; do not apply normalization, one -&gt; apply normalization
 * 1: withWeights, may have two values: zero -&gt; do not return weights, one -&gt; return weights
 *
 * Output Arrays:
 * 0: Attention result arrays of shape [batchSize, outSize, queryCount]
 * 1: OPTIONAL; Attention weights of shape [batchSize, numHeads, timesteps, queryCount]
 */
#if NOT_EXCLUDED(OP_multi_head_dot_product_attention)
DECLARE_CUSTOM_OP(multi_head_dot_product_attention, 7, -1, false, 0, 2);
DECLARE_CUSTOM_OP(multi_head_dot_product_attention_bp, 8, 7, false, 0, 1);
#endif

/**
 * ONNX MultiHeadAttention - for pre-projected queries, keys, values
 *
 * Compatible with Microsoft's ONNX MultiHeadAttention operator.
 * Takes already-projected Q, K, V tensors (unlike multi_head_dot_product_attention
 * which takes unprojected inputs and weight matrices).
 *
 * Inputs:
 *   0: query      [batch, seqQ, hidden] - already projected
 *   1: key        [batch, seqKV, hidden] - already projected  
 *   2: value      [batch, seqKV, hidden] - already projected
 *   3: attn_bias  [batch, numHeads, seqQ, seqKV] or broadcastable (optional)
 *   4: past_key   [batch, numHeads, pastSeq, headDim] (optional)
 *   5: past_value [batch, numHeads, pastSeq, headDim] (optional)
 *
 * Int args:
 *   0: numHeads
 *   1: useCausalMask (0 or 1)
 *
 * Float args:
 *   0: scale (0 = auto compute 1/sqrt(headDim))
 *
 * Outputs:
 *   0: output        [batch, seqQ, hidden]
 *   1: present_key   [batch, numHeads, totalSeq, headDim] (optional)
 *   2: present_value [batch, numHeads, totalSeq, headDim] (optional)
 */
#if NOT_EXCLUDED(OP_onnx_multi_head_attention)
// Expanded from DECLARE_CUSTOM_OP to override emptyHandling() = EMPTY_EXECUTE.
// This op produces a NON-EMPTY attention output even when past_key/past_value are EMPTY
// (the first decode step has an empty KV cache → shape [batch,heads,0,headDim]). The
// default EMPTY_SKIP makes DeclarableOp early-return Status::OK WITHOUT executing whenever
// ANY input is empty (DeclarableOp.cpp ~1028), leaving the output at its zero-init
// allocation — i.e. an all-zero attention output. The CUSTOM_OP_IMPL already handles empty
// past correctly (sets it to nullptr, no-past branch), so EMPTY_EXECUTE is the right policy.
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT onnx_multi_head_attention : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS

 public:
  onnx_multi_head_attention();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(onnx_multi_head_attention)
#endif

/**
 * CTC Greedy Decoder - Connectionist Temporal Classification decoding
 *
 * Used in OCR and speech recognition to decode CTC output to text sequences.
 *
 * Inputs:
 *   0: logits [batch, time, num_classes] - log probabilities from CTC output
 *   1: sequence_length [batch] (optional) - actual sequence lengths
 *
 * Integer args:
 *   0: merge_repeated - whether to merge repeated characters (default 1)
 *   1: blank_index - index of blank label (default 0)
 *
 * Outputs:
 *   0: decoded [batch, time] - decoded sequences (padded with blank)
 *   1: log_probability [batch] - log probability of decoded sequences
 */
#if NOT_EXCLUDED(OP_ctc_greedy_decoder)
DECLARE_CUSTOM_OP(ctc_greedy_decoder, 1, 2, false, 0, 2);
#endif

/**
 * Adaptive Average Pooling 2D
 *
 * Automatically computes kernel size and stride to produce output
 * of the specified spatial dimensions. Common in vision models.
 *
 * Inputs:
 *   0: input [batch, channels, height, width] (NCHW) or [batch, height, width, channels] (NHWC)
 *
 * Integer args:
 *   0: output_height - target output height
 *   1: output_width - target output width
 *   2: isNCHW - 1 for NCHW format, 0 for NHWC (default 1)
 *
 * Outputs:
 *   0: output [batch, channels, output_height, output_width] or corresponding NHWC
 */
#if NOT_EXCLUDED(OP_adaptive_avgpool2d)
DECLARE_CUSTOM_OP(adaptive_avgpool2d, 1, 1, false, 0, 3);
DECLARE_CUSTOM_OP(adaptive_avgpool2d_bp, 2, 1, false, 0, 3);
DECLARE_CUSTOM_OP(adaptive_maxpool2d, 1, 1, false, 0, 3);
DECLARE_CUSTOM_OP(adaptive_maxpool2d_bp, 2, 1, false, 0, 3);
DECLARE_CUSTOM_OP(adaptive_maxpool2d_bp_bp, 2, 1, false, 0, 3);
DECLARE_CUSTOM_OP(adaptive_avgpool3d, 1, 1, false, 0, 4);
#endif

/**
 * Mixture of Experts (MoE) layer
 *
 * Implements sparse MoE routing where each token is processed by top-k
 * selected experts. Used in models like DeepSeek, Mixtral, etc.
 *
 * Inputs:
 *   0: input [batch, seq_len, hidden_size] - input embeddings
 *   1: router_weights [hidden_size, num_experts] - router projection
 *   2: expert_weights [num_experts, hidden_size, expert_hidden] - expert weight matrices
 *   3: expert_bias [num_experts, expert_hidden] (optional) - expert biases
 *
 * Integer args:
 *   0: num_experts - total number of experts
 *   1: top_k - number of experts to route to per token
 *   2: normalize_probs - renormalize the selected top-k scores to sum to 1 (default 0: the raw softmax scores, the
 *      gradient-safe choice; the Java MixtureOfExperts op sends its normalizeProbs flag here)
 *
 * T args:
 *   0: capacity_factor - per-expert capacity, exactly as moe_shared_experts takes it (ADR-0186). Absent, or `<= 0`, is
 *      unlimited: every token applies every expert the router selected for it. A positive factor bounds each expert to
 *        capacity = ceil(capacity_factor * tokens * top_k / num_experts)
 *      tokens (tokens = batch * seq_len; computed in double and limited to `tokens`, which can never bind). Tokens are
 *      visited in ascending flat token order (batch-major: b * seq_len + s) and an expert keeps the first `capacity` of
 *      them that selected it; every later token loses that expert. A dropped assignment contributes nothing for that
 *      token and expert: its score is neither redistributed to the token's other experts nor renormalized
 *      (normalize_probs renormalizes the top-k selection as the router made it, before any drop). NaN is rejected.
 *
 * Boolean args:
 *   0: use_softmax_gating - the routing always softmaxes the router logits, so only true (the default) is accepted
 *   1: return_router_logits - also return the router logits, as a fourth output (default false)
 *
 * expert_hidden must equal hidden_size: each expert's result is added into the [batch, seq_len, hidden_size] output
 * element for element.
 *
 * Outputs, in the order of the Java MixtureOfExperts op:
 *   0: output [batch, seq_len, hidden_size] - combined expert outputs
 *   1: router_probs [batch, seq_len, num_experts] - the softmax of the router logits over every expert, before the top-k
 *      selection, any renormalization and any capacity drop
 *   2: expert_indices [batch, seq_len, top_k], INT64 - the selected experts, descending by probability, the lower expert
 *      index first among equal probabilities; an assignment dropped by the capacity is still listed
 *   3: router_logits [batch, seq_len, num_experts] = input @ router_weights (only if return_router_logits)
 *
 * A caller may supply fewer outputs than the shape function lists (a graph that wires only output 0): an output that is
 * not there is not computed. Router logits, the softmax, the top-k scores, the expert dot products and the weighted sum
 * accumulate in the accumulator type (double for DOUBLE, float otherwise) and round to the input's type once, when stored.
 */
#if NOT_EXCLUDED(OP_mixture_of_experts)
DECLARE_CUSTOM_OP(mixture_of_experts, 3, -1, false, 0, 3);
#endif

/**
 * Mixture of Experts with Shared Experts
 *
 * Extends MoE with an always-on shared expert pathway (IBM Granite 4.0 pattern).
 * The shared expert processes every token unconditionally, while routed experts
 * are selected via top-K gating.
 *
 * output = shared_expert(input) + weighted_sum(routed_experts(input))
 *
 * Shared expert uses SwiGLU: down_proj(silu(gate_proj(x)) * up_proj(x))
 *
 * Inputs:
 *   0: input [batch, seq_len, hidden_size]
 *   1: router_weights [hidden_size, num_routed_experts]
 *   2: routed_expert_weights [num_routed_experts, hidden_size, expert_hidden]
 *   3: shared_gate_proj [hidden_size, shared_intermediate_size]
 *   4: shared_up_proj [hidden_size, shared_intermediate_size]
 *   5: shared_down_proj [shared_intermediate_size, hidden_size]
 *   6: routed_expert_bias (optional)
 *
 * Integer args:
 *   0: num_routed_experts - number of routed experts
 *   1: top_k - number of experts to route to per token (default 2)
 *   2: normalize_probs - whether to normalize router probs (default 1)
 *
 * T args:
 *   0: capacity_factor - per-expert capacity. Absent, or `<= 0`, is unlimited: every token applies every expert the
 *      router selected for it. A positive factor bounds each routed expert to
 *        capacity = ceil(capacity_factor * tokens * top_k / num_routed_experts)
 *      tokens (tokens = batch * seq_len; computed in double and limited to `tokens`, which can never bind). Tokens are
 *      visited in ascending flat token order (batch-major: b * seq_len + s) and an expert keeps the first `capacity` of
 *      them that selected it; every later token loses that expert. A dropped assignment contributes nothing for that
 *      token and expert: its score is neither redistributed to the token's other experts nor renormalized
 *      (normalize_probs renormalizes the top-k selection as the router made it, before any drop). The shared expert is
 *      never limited, so a token that lost every routed expert is the shared expert's output alone. NaN is rejected.
 *
 * Outputs:
 *   0: output [batch, seq_len, hidden_size] - combined output
 *   1: router_probs [batch, seq_len, num_routed_experts] - the router's softmax over every routed expert, before the
 *      selection, the renormalization and any capacity drop
 *   2: expert_indices [batch, seq_len, top_k] - the experts the router selected for each token (INT64), descending by
 *      router probability, the lower expert index first among equal probabilities; an assignment dropped by the capacity
 *      is still listed
 *
 * The router logits, the softmax, the top-k scores, the shared and routed dot products and the weighted sum accumulate in
 * the accumulator type (double for DOUBLE, float otherwise) and round to the input's type once, when stored.
 */
#if NOT_EXCLUDED(OP_moe_shared_experts)
DECLARE_CUSTOM_OP(moe_shared_experts, 6, 3, false, -2, 3);
#endif

/**
 * Mixture-of-Experts gating (router) with top-K selection and
 * load-balancing auxiliary loss.
 *
 *   logits        = hiddenStates @ gateWeight                 [tokens, numExperts]
 *   probs         = softmax(logits, axis=-1)
 *   expertIndices = indices of the top-K probs per token      [tokens, topK]
 *   gateWeights   = selected probs renormalized to sum to 1   [tokens, topK]
 *   auxLoss       = auxLossCoeff * numExperts * sum_e(meanProb_e * routedFrac_e)
 *
 * Inputs:
 *   0: hiddenStates [tokens, hidden]
 *   1: gateWeight [hidden, numExperts]
 *
 * Integer args:
 *   0: topK (default 2)
 *   1: numExperts (default = gateWeight.sizeAt(1))
 *
 * T args:
 *   0: auxLossCoeff (default 0.01)
 *
 * Outputs:
 *   0: expertIndices [tokens, topK] (INT64)
 *   1: gateWeights [tokens, topK]
 *   2: auxLoss [1]
 */
#if NOT_EXCLUDED(OP_moe_gate)
DECLARE_CUSTOM_OP(moe_gate, 2, 3, false, -2, -2);
#endif

/**
 * MoE Weighted Sum — fused top-K expert output accumulation
 *
 * Reduces expert outputs into the final hidden state without the caller
 * materialising and holding the large intermediate through subsequent ops.
 *
 *   out[t, d] = Σ_{k}  weights[t, k] · expertOutputs[t, k, d]   (dense)
 *   out[t, d] = Σ_{r: rowIndex[r,0]==t}  weights[t, rowIndex[r,1]] · eo[r, d]  (flat)
 *
 * fp32 accumulation; output type matches expertOutputs type.
 *
 * Inputs:
 *   0: expertOutputs — [T, topK, D] (dense) or [totalRows, D] (flat/segment_gemm)
 *   1: weights       — [T, topK]   (already normalised; NOT re-normalised here)
 *   2: rowIndex (flat mode only) — [totalRows, 2] INT32/INT64 = {token_idx, k_idx}
 *
 * Integer args:
 *   0: mode — 0=dense [T,topK,D], 1=flat [totalRows,D] + rowIndex
 *
 * Output:
 *   0: [T, D]
 */
#if NOT_EXCLUDED(OP_moe_weighted_sum)
DECLARE_CUSTOM_OP(moe_weighted_sum, 2, 1, false, 0, 1);
#endif

/**
 * Deformable Convolution 2D
 *
 * Implements deformable convolution where learned offsets are added to
 * the regular sampling grid, allowing the convolution to adapt to
 * geometric transformations in the input.
 *
 * Reference: "Deformable Convolutional Networks" (Dai et al., 2017)
 *            "Deformable ConvNets v2" (Zhu et al., 2019)
 *
 * Inputs:
 *   0: input [batch, channels, height, width] (NCHW) or NHWC
 *   1: weights [out_channels, in_channels/groups, kernel_h, kernel_w]
 *   2: offset [batch, 2*kernel_h*kernel_w*offset_groups, out_h, out_w]
 *   3: bias [out_channels] (optional)
 *   4: mask [batch, kernel_h*kernel_w*offset_groups, out_h, out_w] (optional, for v2)
 *
 * Integer args:
 *   0: kernel_h
 *   1: kernel_w
 *   2: stride_h
 *   3: stride_w
 *   4: pad_h
 *   5: pad_w
 *   6: dilation_h
 *   7: dilation_w
 *   8: groups
 *   9: offset_groups (deformable groups)
 *   10: isNCHW (1 for NCHW, 0 for NHWC)
 *
 * Outputs:
 *   0: output [batch, out_channels, out_h, out_w] or corresponding NHWC
 */
#if NOT_EXCLUDED(OP_deformable_conv2d)
DECLARE_CUSTOM_OP(deformable_conv2d, 3, 1, false, 0, 11);
#endif

/**
 * Windowed Attention - Local/Sliding Window Attention
 *
 * Implements windowed attention mechanisms used in efficient transformers
 * like Longformer, BigBird, Swin Transformer, and SAM.
 *
 * The query, key and value are rank 4 [batch, seq_len, num_heads, head_dim] and share one shape.
 *
 * Inputs:
 *   0: query [batch, seq_len, num_heads, head_dim]
 *   1: key [batch, seq_len, num_heads, head_dim]
 *   2: value [batch, seq_len, num_heads, head_dim]
 *   3: relative_position_bias [num_heads, window_size, window_size] (optional)
 *   4: attention_mask [batch, seq_len, seq_len] (optional, dense, not per window)
 *
 * Integer args:
 *   0: window_size - size of attention window
 *   1: num_heads - number of attention heads (must equal the query's head extent)
 *   2: shift_size - shift for shifted window attention (0 for no shift)
 *
 * T args:
 *   0: scale - attention scale factor (0 means 1/sqrt(head_dim))
 *
 * Boolean args:
 *   0: return_weights - also return the attention weights (default false)
 *
 * Outputs:
 *   0: output - same shape as query
 *   1: attention_weights (if return_weights) [batch, num_heads, seq_len, seq_len]; fully written, the
 *      entries outside a query's window are zero
 */
#if NOT_EXCLUDED(OP_windowed_attention)
DECLARE_CUSTOM_OP(windowed_attention, 3, -1, false, 1, 3);
#endif

/**
 * Relative Position Bias - Compute relative position bias for attention
 *
 * Supports two modes:
 * 1. Learned bias (Swin/SAM style): looks up bias values from a learned table
 * 2. ALiBi: computes linear position-based bias
 *
 * Inputs (for learned bias):
 *   0: bias_table [num_relative_positions, num_heads] - learned bias values
 *   1: relative_position_index [window_size^2, window_size^2] (optional)
 *
 * Inputs (for ALiBi):
 *   0: sequence_length (scalar) - length of sequence
 *
 * Integer args:
 *   0: num_heads - number of attention heads
 *   1: window_size - window size for 2D position encoding
 *   2: use_alibi - 1 for ALiBi mode, 0 for learned bias mode
 *
 * Outputs:
 *   0: bias [num_heads, window_size^2, window_size^2] or [num_heads, seq_len, seq_len]
 */
#if NOT_EXCLUDED(OP_relative_position_bias)
DECLARE_CUSTOM_OP(relative_position_bias, 1, 1, false, 0, 3);
#endif

/**
 * token_sample - Token sampling for LLM inference
 *
 * Full sampling pipeline in a single native call:
 *   temperature scaling -&gt; top-K -&gt; softmax -&gt; top-P -&gt; sample/argmax
 *
 * Input:
 *   0: logits [batch, vocabSize], [vocabSize], or [batch, seqLen, vocabSize]
 *      For rank 3, samples from the last sequence position (seqLen-1).
 *
 * Output:
 *   0: token indices INT64 [batch] or scalar
 *
 * Float args:
 *   0: temperature (default: 0.0 = greedy/argmax)
 *   1: topP nucleus threshold (default: 0.0 = disabled)
 *
 * Int args:
 *   0: topK (default: 0 = disabled)
 *   1: seed (default: 0 = random)
 */
#if NOT_EXCLUDED(OP_token_sample)
DECLARE_CUSTOM_OP(token_sample, 1, 1, false, 0, 0);
#endif

/**
 * token_sample_probabilities - the processed probability rows of the token_sample pipeline
 *
 * Runs token_sample's own distribution stages (temperature scaling -&gt; top-K with ties kept -&gt;
 * softmax -&gt; top-P with ties kept) and stores, per row, the kept weights renormalized over the
 * kept tokens (a masked column weighs exactly 0). Sampling a token by inverse CDF over this row
 * with a uniform in [0,1) is exactly what token_sample's draw does, which is why
 * speculative_verify's target rows and the stochastic drafter's rows are these rows (ADR-0188).
 * A row that keeps nothing stores all zeros. Greedy parameters (temperature &lt;= 0, topK &lt;= 0 and
 * topP &lt;= 0) store the one-hot of the greedy argmax (lowest index wins ties).
 *
 * Inputs:
 *   0: logits [batch, vocabSize], [vocabSize], or [batch, seqLen, vocabSize] - float
 *      For rank 3, the rows are the last sequence position.
 *   1: optional INT32 packed token allow-bitmask (same layout rule as token_sample input 1)
 *
 * Output:
 *   0: probabilities FLOAT32 [rows, vocabSize], C order
 *
 * Float args:
 *   0: temperature (default: 0.0)
 *   1: topP nucleus threshold (default: 0.0 = disabled)
 *
 * Int args:
 *   0: topK (default: 0 = disabled)
 *   1..: optional decode-policy tail [minNewTokens, generatedOffset, stopCount, stopIds...]
 *        (token_sample.h parseTokenSamplePolicyTail, base 1): while its gate is open the stop
 *        ids are masked before the distribution is computed.
 */
#if NOT_EXCLUDED(OP_token_sample_probabilities)
DECLARE_CUSTOM_OP(token_sample_probabilities, 1, 1, false, 0, 0);
#endif

/**
 * probability_row_sample - one token per probability row, by the index-order inverse CDF
 *
 * Draws one token per row of caller-supplied probability rows (the rows token_sample_probabilities
 * or a stochastic drafter stores, ADR-0188): the first index, in vocabulary order, whose running
 * mass of STRICTLY POSITIVE weights reaches u * totalMass (the draw token_sample makes; a row
 * without positive weight draws 0). The uniforms are the decode sampler's own Philox stream:
 * uniforms[i] = tokenSampleUniform(rootSeed, firstRow + i, the sampler's draw target) — row 0 is
 * the scalar sampler's own, rows [1, K+1] the verification's, rows [64, 64+K) the drafts'.
 *
 * Inputs:
 *   0: probabilities — C-ordered floating weights, rows * vocab elements of any rank
 *      (non-negative; a zero weight is never drawn)
 *
 * Output:
 *   0: tokens INT64 [rows] (0 when a row has no positive weight)
 *
 * Int args:
 *   0: rootSeed  (the resolved step root, &gt; 0)
 *   1: firstRow  (the stream row of element 0)
 */
#if NOT_EXCLUDED(OP_probability_row_sample)
DECLARE_CUSTOM_OP(probability_row_sample, 1, 1, false, 0, 0);
#endif

/**
 * speculative_verify - sampled speculative verification of one drafted window
 *
 * Verifies K drafted tokens d_0..d_{K-1} against the target distributions p_0..p_K of the
 * window's K+1 rows (row r judges d_r, row K is the bonus row): accept d_r iff
 * u_r &lt; min(1, p_r(d_r) / q_r(d_r)), the first rejection ends the window, and the emitted token
 * is the index-order draw over the normalized residual max(0, p_a - q_a) of the rejected row a,
 * or over p_K when every draft was accepted (Leviathan/Chen 2023: the committed sequence is
 * distributed exactly as K+1 non-speculative samples from p, for any q). The uniforms are the
 * decode sampler's Philox stream at rows base + r (accept tests) and base + K (the single
 * residual / bonus draw), drawn inside the op from the root seed operand.
 *
 * Inputs:
 *   0: targetProbs   [1, K+1, vocab] FLOAT — the processed target distributions
 *   1: draftProbs    [1, K, vocab] FLOAT of the same dtype — the draft distributions; ABSENT
 *      (one input) when the drafts are deterministic proposals (q = point mass at d_r, the
 *      n-gram proposer)
 *   2: draftTokenIds [K] INT64 — the drafts; the first negative id ends that element's proposal
 *      early (rows beyond it are not verified and the bonus row is the one at that index)
 *
 * Outputs:
 *   0: tokens INT64 [1, K+1]: accepted drafts at [0, accepted), the residual / bonus token at
 *      index accepted, -1 after that
 *   1: accepted INT64 [1]: the number of accepted DRAFT tokens (excludes the residual / bonus)
 *
 * Int args:
 *   0: rootSeed (the resolved step root, &gt; 0)
 *   1: rowBase  (the accept-test stream row; default 1 = kSpeculativeVerifyRowBase, so the
 *      accept uniforms sit at rows base + r and the draw at base + K)
 */
#if NOT_EXCLUDED(OP_speculative_verify)
DECLARE_CUSTOM_OP(speculative_verify, 2, 2, false, 0, 0);
#endif

/**
 * sampling_penalties - Apply repetition, frequency, presence penalties and min-P filtering
 *
 * Modifies logits before sampling to control repetition and token diversity.
 *
 * Input:
 *   0: logits   [batch, vocabSize] or [vocabSize] — float
 *   1: inputIds [batch, seqLen] or [seqLen] — INT64 prior tokens
 *
 * Output:
 *   0: penalized logits (same shape/type as input 0)
 *
 * Float args:
 *   0: repetitionPenalty (1.0 = off, &gt;1.0 penalizes repetition)
 *   1: frequencyPenalty  (0.0 = off, positive penalizes by count)
 *   2: presencePenalty   (0.0 = off, positive penalizes any presence)
 *   3: minP              (0.0 = off, 0.05-0.1 typical)
 */
#if NOT_EXCLUDED(OP_sampling_penalties)
DECLARE_CUSTOM_OP(sampling_penalties, 2, 1, false, 0, 0);
#endif

/**
 * typical_p_filter - Typical-p (entropy-deviation) logit filter (masks to -inf).
 * Float args: 0: typicalP (1.0 = off)
 */
#if NOT_EXCLUDED(OP_typical_p_filter)
DECLARE_CUSTOM_OP(typical_p_filter, 1, 1, false, 1, 0);
#endif

/**
 * xtc_filter - Exclude Top Choices (XTC) logit filter (stochastic; masks to -inf).
 * Float args: 0: xtcProbability (0.0 = off), 1: xtcThreshold (&lt; 0.5)
 * Int args:   0: seed
 */
#if NOT_EXCLUDED(OP_xtc_filter)
DECLARE_CUSTOM_OP(xtc_filter, 1, 1, false, 2, 1);
#endif

/**
 * fp8_quantize - Quantize a float tensor to real FP8 codes (E4M3 or E5M2) with scale factors.
 *
 * For every row (mode 0 and 1) or group (mode 2) with absolute maximum A:
 *   scale = A / FP8_MAX   (FP8_MAX: E4M3 448, E5M2 57344), 1 for an all-zero row or group
 *   code  = the FP8 encoding of x / scale, rounded to nearest even and saturating to +-FP8_MAX
 * The code is stored as its raw byte in the INT8 output (it is not an integer quantization), and
 * fp8_dequantize reconstructs decode(code) * scale. The CPU and CUDA backends write the same bytes and
 * scales (helpers/per_token_quant.h).
 *
 * Input:  0: [numTokens, hiddenDim] float/half/bf16
 * Output: 0: [numTokens, hiddenDim] INT8 (the raw FP8 bytes)
 *         1: scale factors, float32: [numTokens] for mode 0 and 1, [numTokens, numGroups] for mode 2
 *
 * Int args: 0: mode (0=per-tensor, 1=per-token, 2=per-group, default 1). Mode 0 is the per-token path:
 *              reshape the input to [1, totalElements] to get one scale for the whole tensor
 *           1: groupSize (for mode=2, default 128, must be positive)
 *           2: fp8Format (0=E4M3, 1=E5M2, default 0)
 */
#if NOT_EXCLUDED(OP_fp8_quantize)
DECLARE_CUSTOM_OP(fp8_quantize, 1, 2, false, 0, 0);
#endif

/**
 * fp8_dequantize - Dequantize an FP8 (E4M3 or E5M2) tensor back to float.
 *
 * output = decode(code) * scale, the inverse of fp8_quantize's per-token (mode 0 and 1) codes. The INT8
 * element holds the raw FP8 byte, decoded in the format fp8Format names.
 *
 * Input:  0: [numTokens, hiddenDim] INT8 (the raw FP8 bytes)
 *         1: scale factors, float32: [numTokens], or [1] for one scale of every row
 * Output: 0: [numTokens, hiddenDim] float/half
 *
 * Int args: 0: outputType (0=FLOAT32, 1=FLOAT16, default 0)
 *           1: fp8Format of the codes (0=E4M3, 1=E5M2, default 0)
 */
#if NOT_EXCLUDED(OP_fp8_dequantize)
DECLARE_CUSTOM_OP(fp8_dequantize, 2, 1, false, 0, 0);
#endif

/**
 * silu_and_mul - Fused SiLU (Swish) activation with element-wise multiply.
 * Computes: output = silu(gate) * up = (gate * sigmoid(gate)) * up
 * Core SwiGLU computation used in LLaMA, Qwen, Gemma, Mistral.
 */
#if NOT_EXCLUDED(OP_silu_and_mul)
DECLARE_CUSTOM_OP(silu_and_mul, 2, 1, false, 0, 0);
#endif

/**
 * gelu_and_mul - Fused GELU activation with element-wise multiply.
 * Computes: output = gelu(gate) * up
 * Int args: 0: useTanhApprox (0=exact, 1=tanh approximation)
 */
#if NOT_EXCLUDED(OP_gelu_and_mul)
DECLARE_CUSTOM_OP(gelu_and_mul, 2, 1, false, 0, 0);
#endif

//////////////////////////////////////////////////////////////////////////
/**
 * ema_update - Exponential Moving Average parameter update
 *
 * Used in DINOv2 for updating teacher network parameters:
 *   output = decay * shadow + (1 - decay) * model
 *
 * Input:
 *   0: model parameters (student) - any shape
 *   1: shadow parameters (teacher/EMA) - same shape as model
 *
 * Float args:
 *   0: decay factor (default: 0.999, typically 0.996-0.9999)
 *
 * Output:
 *   0: updated shadow parameters - same shape as inputs
 */
#if NOT_EXCLUDED(OP_ema_update)
DECLARE_CUSTOM_OP(ema_update, 2, 1, false, 0, 0);
DECLARE_CUSTOM_OP(ema_update_bp, 3, 2, false, 0, 0);
#endif

//////////////////////////////////////////////////////////////////////////
/**
 * center_and_sharpen - DINOv2 centering and sharpening
 *
 * Prevents mode collapse in self-supervised learning:
 *   output = softmax((input - center) / temperature)
 *
 * Input:
 *   0: input logits [batch, features] - teacher output
 *   1: center vector [features] - running mean of teacher outputs
 *
 * Float args:
 *   0: temperature (default: 0.07, typically 0.04-0.07)
 *
 * Output:
 *   0: sharpened probabilities [batch, features]
 */
#if NOT_EXCLUDED(OP_center_and_sharpen)
DECLARE_CUSTOM_OP(center_and_sharpen, 2, 1, false, 0, 0);
DECLARE_CUSTOM_OP(center_and_sharpen_bp, 3, 2, false, 0, 0);
#endif

//////////////////////////////////////////////////////////////////////////
/**
 * two_way_cross_attention - SAM-style bidirectional cross-attention
 *
 * Performs two cross-attention operations simultaneously:
 *   1. tokenOutput = softmax(tokenQ @ imageK^T * scale) @ imageV
 *   2. imageOutput = softmax(imageQ @ tokenK^T * scale) @ tokenV
 *
 * Input:
 *   0: tokenQuery  [batch, tokenSeqLen, embedDim]
 *   1: tokenKey    [batch, tokenSeqLen, embedDim]
 *   2: tokenValue  [batch, tokenSeqLen, embedDim]
 *   3: imageQuery  [batch, imageSeqLen, embedDim]
 *   4: imageKey    [batch, imageSeqLen, embedDim]
 *   5: imageValue  [batch, imageSeqLen, embedDim]
 *
 * Float args:
 *   0: scale factor (default: 1/sqrt(embedDim))
 *
 * Output:
 *   0: tokenOutput [batch, tokenSeqLen, embedDim]
 *   1: imageOutput [batch, imageSeqLen, embedDim]
 */
#if NOT_EXCLUDED(OP_two_way_cross_attention)
DECLARE_CUSTOM_OP(two_way_cross_attention, 6, 2, false, 0, 0);
DECLARE_CUSTOM_OP(two_way_cross_attention_bp, 8, 6, false, 0, 0);
#endif

/**
 * kv_scatter - Batch KV cache scatter update
 *
 * Copies a single time-step slice from each present KV tensor into the
 * corresponding static KV buffer at a given cache position.
 * Replaces N individual Java view+assign calls with one native kernel launch.
 *
 * Inputs (2*N tensors):
 *   [0..N-1]:   present_kv tensors [batch, heads, seqLen, dim] (source; last position extracted)
 *   [N..2N-1]:  static_kv  tensors [batch, heads, maxKvLen, dim] (destination; written in-place)
 *
 * Int args:
 *   0: cachePos  — position in static buffer to write to
 *   1: numPairs  — N (number of present/static pairs)
 *
 * Output:
 *   0: scalar INT64 (returns 0 on success; framework requires at least 1 output)
 */
#if NOT_EXCLUDED(OP_kv_scatter)
DECLARE_CUSTOM_OP(kv_scatter, 2, 1, false, 0, 1);
#endif

/**
 * kv_scatter_dynamic - checked KV cache scatter at a device-resident position.
 *
 * Inputs: 3*N tensors, `N >= 1` groups (static_i, present_i, position):
 *   static_i  [batch, heads, maxKvLen, dim] float, written in place
 *   present_i [batch, heads, seqLen, dim]   same dtype as static_i
 *   position  INT64 [1], the SAME array in every group
 *
 * Int arg 0 (mode):
 *   0 = scatter: static_i[b, h, pos, :] = present_i[b, h, seqLen - 1, :] where pos
 *       is read on the execution device. A pos outside [0, maxKvLen) writes
 *       nothing for that group and records the failure in output 0.
 *   1 = advance: exactly one group; position += 1 on the execution device.
 *
 * Output 0: FLOAT32 [5] status record of raw 32-bit words (see
 * helpers/kv_scatter.h KV_SCATTER_STATUS_WORDS). The caller zeroes it; the op
 * only writes it to record the first failure.
 */
#if NOT_EXCLUDED(OP_kv_scatter_dynamic)
DECLARE_CUSTOM_OP(kv_scatter_dynamic, 3, 1, false, 0, 1);
#endif

/**
 * turbo_quant_attention - Asymmetric attention with TurboQuant compressed keys.
 *
 * Computes scaled dot-product attention using compressed key representations
 * from TurboQuant's two-stage quantization (ICLR 2026). The asymmetric inner
 * product estimator combines MSE reconstruction with QJL correction:
 *
 *   score(q, k) ≈ &lt;q, k_mse&gt; + ||r|| * sqrt(π/2)/m * &lt;S@q, signs&gt;
 *
 * Input 0: Q              [B, H, Sq, D] query
 * Input 1: K_mse          [B, H, Sk, D] MSE-reconstructed keys (FLOAT16)
 * Input 2: QJL_signs      [B, H, Sk, D] sign bits (INT8, +1/-1)
 * Input 3: residual_norms [B, H, Sk]    residual L2 norms (FLOAT16)
 * Input 4: QJL_matrix     [D, D]        random Gaussian projection matrix
 * Input 5: V              [B, H, Sk, D] dequantized values
 * Input 6: attention_mask [B, 1, 1, Sk] or compatible broadcastable shape
 *
 * IArgs: 0=numHeads, 1=headDim
 * TArgs: 0=scale (0=auto: 1/sqrt(headDim))
 *
 * Output 0: [B, H, Sq, D]
 */
#if NOT_EXCLUDED(OP_turbo_quant_attention)
DECLARE_CUSTOM_OP(turbo_quant_attention, 7, 1, false, 1, 2);
#endif

#if NOT_EXCLUDED(OP_paged_attention_forward)
DECLARE_CUSTOM_OP(paged_attention_forward, 5, 1, false, 1, 4);
#endif

#if NOT_EXCLUDED(OP_paged_kv_append)
DECLARE_CUSTOM_OP(paged_kv_append, 6, 1, false, 0, 1);
#endif

/**
 * top_k_renorm - Top-K filtering with renormalization.
 *
 * Keeps only the top-K highest-probability tokens, zeros the rest,
 * then renormalizes so the kept probabilities sum to 1.
 *
 * Input:
 *   0: logits [batch, vocabSize] or [vocabSize] — pre-softmax logits
 *
 * Int args:
 *   0: k — number of top tokens to keep
 *
 * Output:
 *   0: renormalized probabilities (same shape as input)
 */
#if NOT_EXCLUDED(OP_top_k_renorm)
DECLARE_CUSTOM_OP(top_k_renorm, 1, 1, false, 0, 1);
#endif

/**
 * top_p_renorm - Top-P (nucleus) filtering with renormalization.
 *
 * Sorts tokens by descending probability, accumulates until cumulative
 * probability &gt;= p, zeros the rest, then renormalizes.
 *
 * Input:
 *   0: logits [batch, vocabSize] or [vocabSize] — pre-softmax logits
 *
 * Float args:
 *   0: p — cumulative probability threshold (0.0-1.0)
 *
 * Output:
 *   0: renormalized probabilities (same shape as input)
 */
#if NOT_EXCLUDED(OP_top_p_renorm)
DECLARE_CUSTOM_OP(top_p_renorm, 1, 1, false, 1, 0);
#endif

/**
 * segment_gemm - Variable-length batched GEMM for MoE expert dispatch.
 *
 * Performs per-expert matrix multiply where each expert processes a
 * variable number of tokens. Core operation for Mixture of Experts.
 *
 * Input:
 *   0: input          [totalTokens, inDim]
 *   1: weights        [numExperts, inDim, outDim]
 *   2: segmentOffsets [numExperts] INT64
 *   3: segmentSizes   [numExperts] INT64
 *
 * Output:
 *   0: output [totalTokens, outDim]
 */
#if NOT_EXCLUDED(OP_segment_gemm)
DECLARE_CUSTOM_OP(segment_gemm, 4, 1, false, 0, 0);
#endif

// dual_rope, shared_kv_attention, squared_relu, and mamba2_ssm are declared in headers/llm.h

}  // namespace ops
}  // namespace sd

#endif
