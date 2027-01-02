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
// @author Adam Gibson
//
// Large Language Model (LLM) operations header
// These operations support modern transformer-based language models.
//

#ifndef LIBND4J_HEADERS_LLM_H
#define LIBND4J_HEADERS_LLM_H

#include <ops/declarable/headers/common.h>

namespace sd {
namespace ops {

/**
 * ModelOpt checkpoint linear projections: X[...,K] @ W[N,K]^T -> Y[...,N].
 * X and (unless floatOutput=1) Y are FLOAT32/HALF/BFLOAT16; floatOutput=1 writes FLOAT32.
 * NVFP4: W=UINT8[N,K/2], scales=FLOAT8 E4M3[N,K/16], global=FLOAT32 scalar.
 * Even k occupies the low E2M1 nibble. FP32 (blockScale * globalScale) is multiplied
 * by E2M1 and rounded to X dtype before FP32 accumulation. X is NOT FP4-quantized.
 * FP8: W=FLOAT8 E4M3[N,K], weightScale and inputScale=FLOAT32 scalars.
 * X/inputScale is saturated to +/-448 and rounded to nearest-even E4M3;
 * scaled quantized operands are accumulated in FLOAT32. No dense weight temporary.
 * Both take exactly one IArg, floatOutput (0 or 1), and prohibit output/input aliasing.
 * Scales must be positive and finite. CUDA validates host-current scales before launch
 * and device-current scales on-stream (including replay); device failures are asynchronous.
 * Arbitrary strides and zero dimensions are supported, including K=0 -> zero-filled Y.
 */
#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear)
// Expanded DECLARE_CUSTOM_OP to execute the K=0 reduction and validate empty cases.
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT modelopt_nvfp4_linear : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  modelopt_nvfp4_linear();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(modelopt_nvfp4_linear)

/**
 * Runtime ModelOpt FP8 (E4M3FN) weight-only to NVFP4 blockwise weight quantizer.
 * Inputs:
 *   0: fp8Weight   FLOAT8 [N, K] (K > 0, K % 16 == 0)
 *   1: weightScale FLOAT32 per-tensor ([], [1], [1, 1]) or per-channel ([N], [N, 1])
 * Outputs:
 *   0: packed      UINT8  [N, K/2] (even k in low E2M1 nibble)
 *   1: blockScales FLOAT8 [N, K/16] (UE4M3/E4M3 per-block scales)
 *   2: globalScale FLOAT32 [] scalar (amax / (6 * 448))
 */
DECLARE_CUSTOM_OP(modelopt_fp8_to_nvfp4, 2, 3, false, 0, 0);
#endif

#if NOT_EXCLUDED(OP_modelopt_fp8_linear)
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT modelopt_fp8_linear : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  modelopt_fp8_linear();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(modelopt_fp8_linear)
#endif

/**
 * MLX affine-quantized linear projection: X[...,K] @ dequant(W, scales, biases)^T -> Y[...,N].
 * W is UINT32[N, K*bits/32] packed little-endian LSB-first; scales and biases are [N, K/groupSize]
 * float tensors; groupSize in {32, 64, 128}, bits in {2, 3, 4, 5, 6, 8}.
 * IArgs: [groupSize, bits, floatOutput (0 or 1)]. Optional DArg overrides output float dtype.
 */
#if NOT_EXCLUDED(OP_mlx_affine_linear)
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT mlx_affine_linear : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  mlx_affine_linear();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(mlx_affine_linear)
#endif

/**
 * rms_norm - Root Mean Square Layer Normalization
 *
 * Implements RMS normalization as used in LLaMA and other modern LLMs.
 * RMSNorm(x) = x * rsqrt(mean(x^2) + eps) * gamma
 *
 * Input:
 *   0: input tensor [batch, ..., features]
 *   1: gamma weights [features] (optional)
 *
 * Output:
 *   0: normalized tensor [batch, ..., features]
 *
 * Float arguments:
 *   0: epsilon (default: 1e-5)
 */
#if NOT_EXCLUDED(OP_rms_norm)
DECLARE_CUSTOM_OP(rms_norm, 1, 1, false, 0, 0);
DECLARE_CUSTOM_OP(rms_norm_bp, 2, 1, false, 0, 0);
#endif

/**
 * skip_rms_norm - Fused Residual Add + RMS Normalization
 *
 * Combines skip-connection add with RMS normalization in a single kernel:
 *   hidden = input + skip [+ bias]
 *   output = hidden * rsqrt(mean(hidden^2) + eps) * gamma
 *
 * This avoids a separate add kernel and the intermediate global memory
 * round-trip, saving one kernel launch per transformer layer.
 *
 * Input:
 *   0: input tensor [batch, ..., features]
 *   1: skip tensor [batch, ..., features] (residual)
 *   2: gamma weights [features]
 *   3: bias [features] (optional)
 *
 * Output:
 *   0: normalized tensor [batch, ..., features]
 *   1: pre-norm hidden states (input + skip [+ bias]) — optional,
 *      only materialized when the graph consumes this output
 *
 * Float arguments:
 *   0: epsilon (default: 1e-5)
 */
#if NOT_EXCLUDED(OP_skip_rms_norm)
DECLARE_CUSTOM_OP(skip_rms_norm, 3, 1, false, 0, 0);
#endif

/**
 * rms_norm_linear - Fused RMSNorm + Linear Projection
 *
 * Computes matmul(rms_norm(x, gamma, eps), W) in a single pass.
 * Eliminates the intermediate normalized tensor from global memory.
 *
 * Input:
 *   0: x [M, K] — input tensor
 *   1: gamma [K] — RMSNorm scale weights
 *   2: W [K, N] — linear projection weights
 *
 * TArgs:
 *   0: epsilon (default: 1e-6)
 *
 * Output:
 *   0: output [M, N]
 */
#if NOT_EXCLUDED(OP_rms_norm_linear)
DECLARE_CUSTOM_OP(rms_norm_linear, 3, 1, false, 0, 0);
/**
 * rms_norm_linear_bp - Backward pass for fused RMSNorm + Linear
 *
 * Recomputes normalized = rms_norm(x, gamma, eps), then:
 *   d_normalized = gradOut @ W^T
 *   d_W = normalized^T @ gradOut
 *   d_x, d_gamma = rms_norm_bp(x, d_normalized, eps)
 *
 * Input:
 *   0: x [M, K], 1: gamma [K], 2: W [K, N], 3: gradOut [M, N]
 * TArgs: 0: epsilon
 * Output: 0: d_x [M, K], 1: d_gamma [K], 2: d_W [K, N]
 */
DECLARE_CUSTOM_OP(rms_norm_linear_bp, 4, 3, false, 0, 0);
#endif

/**
 * rope - Rotary Position Embedding
 *
 * Applies rotary position embeddings to query and key tensors.
 * Used in LLaMA, Mistral, and other modern architectures.
 *
 * Input:
 *   0: input tensor [batch, seq_len, num_heads, head_dim]
 *   1: position indices [batch, seq_len] (optional)
 *
 * Output:
 *   0: tensor with rotary embeddings applied [batch, seq_len, num_heads, head_dim]
 *
 * Integer arguments:
 *   0: mode (0=standard, 1=neox, 2=gpt-j, default: 0)
 *   1: n_past (for KV cache, default: 0)
 *   2: n_dims (dimensions for rotation, default: head_dim)
 *   3: n_ctx (context length, default: 2048)
 *
 * Float arguments:
 *   0: freq_base (default: 10000.0)
 *   1: freq_scale (default: 1.0)
 */
#if NOT_EXCLUDED(OP_rope)
DECLARE_CUSTOM_OP(rope, 1, 1, false, 0, 0);
DECLARE_CUSTOM_OP(rope_bp, 2, 1, false, 0, 0);
#endif

/**
 * silu - SiLU/Swish Activation Function
 *
 * Implements SiLU (Sigmoid Linear Unit): silu(x) = x * sigmoid(x)
 * Also known as Swish activation. Used in LLaMA and other modern LLMs.
 *
 * Input:
 *   0: input tensor
 *
 * Output:
 *   0: output tensor with silu applied
 */
#if NOT_EXCLUDED(OP_silu)
DECLARE_CONFIGURABLE_OP(silu, 1, 1, true, 0, 0);
DECLARE_CONFIGURABLE_OP(silu_bp, 2, 1, true, 0, 0);
#endif

/**
 * quantized_matmul - Quantized Matrix Multiplication
 *
 * Performs matrix multiplication with quantized weights.
 * Supports various quantization formats (Q4_0, Q4_1, Q8_0, etc.)
 *
 * Input:
 *   0: input tensor (float) [batch, ..., in_features]
 *   1: quantized weight tensor [out_features, in_features]
 *
 * Output:
 *   0: output tensor [batch, ..., out_features]
 *
 * Integer arguments:
 *   0: quantization type (0=Q4_0, 1=Q4_1, 2=Q5_0, 3=Q5_1, 4=Q8_0, default: 0)
 *   1: transpose_a (0=no, 1=yes, default: 0)
 *   2: transpose_b (0=no, 1=yes, default: 0)
 */
#if NOT_EXCLUDED(OP_quantized_matmul)
DECLARE_CUSTOM_OP(quantized_matmul, 2, 1, false, 0, 0);
#endif

/**
 * grouped_query_attention - Grouped Query Attention
 *
 * Implements GQA (Grouped Query Attention) as used in LLaMA 2, Mistral, etc.
 * Multiple query heads share the same key-value heads.
 *
 * Input:
 *   0: query tensor [batch, seq_len, num_heads, head_dim]
 *   1: key tensor [batch, kv_seq_len, num_kv_heads, head_dim]
 *   2: value tensor [batch, kv_seq_len, num_kv_heads, head_dim]
 *   3: attention mask (optional) [batch, 1, seq_len, kv_seq_len]
 *
 * Output:
 *   0: attention output [batch, seq_len, num_heads, head_dim]
 *
 * Integer arguments:
 *   0: number of query heads (default: 8)
 *   1: number of key-value heads (default: num_heads for MHA)
 *   2: causal mask (0=no, 1=yes, default: 1)
 *
 * Float arguments:
 *   0: attention scale (default: 1/sqrt(head_dim))
 */
#if NOT_EXCLUDED(OP_grouped_query_attention)
DECLARE_CUSTOM_OP(grouped_query_attention, 3, 1, false, 0, 0);
DECLARE_CUSTOM_OP(grouped_query_attention_bp, 4, 3, false, 0, 0);
#endif

/**
 * flash_attention - Flash Attention
 *
 * Memory-efficient attention implementation that processes attention
 * in blocks to reduce memory usage from O(N^2) to O(N).
 *
 * Input:
 *   0: query tensor [batch, seq_len, num_heads, head_dim]
 *   1: key tensor [batch, kv_seq_len, num_heads, head_dim]
 *   2: value tensor [batch, kv_seq_len, num_heads, head_dim]
 *   3: attention mask (optional)
 *
 * Output:
 *   0: attention output [batch, seq_len, num_heads, head_dim]
 *
 * Integer arguments:
 *   0: causal mask (0=no, 1=yes, default: 1)
 *
 * Float arguments:
 *   0: attention scale (default: 1/sqrt(head_dim))
 */
#if NOT_EXCLUDED(OP_flash_attention)
DECLARE_CUSTOM_OP(flash_attention, 3, 1, false, 0, 0);
DECLARE_CUSTOM_OP(flash_attention_bp, 4, 3, false, 0, 0);
#endif

/**
 * kv_cache_update - Key-Value Cache Update
 *
 * Updates the KV cache for autoregressive generation.
 *
 * Input:
 *   0: existing key cache [batch, max_seq_len, num_kv_heads, head_dim]
 *   1: existing value cache [batch, max_seq_len, num_kv_heads, head_dim]
 *   2: new keys [batch, new_seq_len, num_kv_heads, head_dim]
 *   3: new values [batch, new_seq_len, num_kv_heads, head_dim]
 *
 * Output:
 *   0: updated key cache [batch, max_seq_len, num_kv_heads, head_dim]
 *   1: updated value cache [batch, max_seq_len, num_kv_heads, head_dim]
 *
 * Integer arguments:
 *   0: start position in cache (default: 0)
 */
#if NOT_EXCLUDED(OP_kv_cache_update)
DECLARE_CUSTOM_OP(kv_cache_update, 4, 2, false, 0, 0);
#endif

/**
 * apply_alibi - ALiBi Position Encoding
 *
 * Applies Attention with Linear Biases position encoding.
 * Used in BLOOM and other models.
 *
 * Input:
 *   0: attention scores [batch, num_heads, seq_len, kv_seq_len]
 *
 * Output:
 *   0: attention scores with ALiBi applied
 *
 * Integer arguments:
 *   0: number of heads
 *
 * Float arguments:
 *   0: alibi slope base (default: calculated from num_heads)
 */
#if NOT_EXCLUDED(OP_apply_alibi)
DECLARE_CUSTOM_OP(apply_alibi, 1, 1, false, 0, 0);
#endif

/**
 * sliding_window_attention - Sliding Window Attention
 *
 * Implements sliding window attention as used in Mistral.
 * Each token only attends to a fixed window of previous tokens.
 *
 * Input:
 *   0: query tensor [batch, seq_len, num_heads, head_dim]
 *   1: key tensor [batch, seq_len, num_kv_heads, head_dim]
 *   2: value tensor [batch, seq_len, num_kv_heads, head_dim]
 *
 * Output:
 *   0: attention output [batch, seq_len, num_heads, head_dim]
 *
 * Integer arguments:
 *   0: window size (default: 4096)
 *   1: number of query heads
 *   2: number of kv heads
 *
 * Float arguments:
 *   0: attention scale
 */
#if NOT_EXCLUDED(OP_sliding_window_attention)
DECLARE_CUSTOM_OP(sliding_window_attention, 3, 1, false, 0, 0);
#endif

/**
 * fused_gelu - Fast GELU Approximation
 *
 * Implements the fast GELU approximation: x * sigmoid(1.702 * x)
 * This is faster than standard GELU while maintaining good accuracy.
 * Used in many modern transformers including BERT variants.
 *
 * Input:
 *   0: input tensor
 *
 * Output:
 *   0: output tensor with GELU applied
 */
#if NOT_EXCLUDED(OP_fused_gelu)
DECLARE_CONFIGURABLE_OP(fused_gelu, 1, 1, true, 0, 0);
DECLARE_CONFIGURABLE_OP(fused_gelu_bp, 2, 1, true, 0, 0);
#endif

/**
 * fused_layer_norm - Fused Layer Normalization
 *
 * Computes last-axis layer normalization through the shared layerNorm helper
 * (two-pass mean and centered variance, as layer_norm does):
 * output = (input - mean) / sqrt(variance + epsilon) * gain + bias
 *
 * Input:
 *   0: input tensor [batch, ..., features]
 *   1: gain/gamma [features]
 *   2: bias/beta [features] (optional)
 *
 * Output:
 *   0: normalized tensor [batch, ..., features]
 *
 * Float arguments:
 *   0: epsilon (default: 1e-5)
 */
#if NOT_EXCLUDED(OP_fused_layer_norm)
DECLARE_CUSTOM_OP(fused_layer_norm, 2, 1, false, 0, 0);
DECLARE_CUSTOM_OP(fused_layer_norm_bp, 3, 2, false, 0, 0);
#endif

/**
 * fused_rope - Fused Rotary Position Embedding
 *
 * Applies rotary position embeddings with optimized sin/cos computation.
 * Supports multiple RoPE variants used in modern LLMs.
 *
 * Input:
 *   0: input tensor [batch, seq_len, num_heads, head_dim]
 *
 * Output:
 *   0: tensor with rotary embeddings applied [batch, seq_len, num_heads, head_dim]
 *
 * Integer arguments:
 *   0: rope_type (0=standard/LLaMA, 1=neox, 2=gpt-j, default: 0)
 *   1: position_offset (for KV cache continuation, default: 0)
 *
 * Float arguments:
 *   0: freq_base (default: 10000.0)
 *   1: freq_scale (default: 1.0)
 */
#if NOT_EXCLUDED(OP_fused_rope)
DECLARE_CUSTOM_OP(fused_rope, 1, 1, false, 0, 0);
DECLARE_CUSTOM_OP(fused_rope_bp, 2, 1, false, 0, 0);
#endif

/**
 * fused_qk_norm_rope - per-head RMSNorm + RoPE of the queries and the keys in one pass
 *
 * Each output is fused_rope(rms_norm(input, gamma, epsilon)), bit-identical to running
 * the two ops in turn, without materializing the normalized tensor.
 *
 * Input:
 *   0: query [batch, seq_len, num_q_heads, head_dim]
 *   1: key   [batch, seq_len, num_kv_heads, head_dim]
 *   2: query gamma [head_dim]
 *   3: key gamma   [head_dim]
 *   4: position (optional) - one-element start position, any integer or floating type
 *      (a floating value truncates), read on the device
 *
 * Output:
 *   0: normalized, rotated queries (query shape and dtype)
 *   1: normalized, rotated keys (key shape and dtype)
 *
 * Integer arguments (fused_rope's):
 *   0: rope_type (1 pairs adjacent elements, 0/2 split-half; default: 0)
 *   1: position_offset (start position without input 4; default: 0)
 *   2: rotary_dims (rotated width, even; 0 = head_dim; default: 0)
 *
 * Float arguments:
 *   0: epsilon (rms_norm's; default: 1e-5)
 *   1: freq_base (default: 10000.0)
 *   2: freq_scale (default: 1.0)
 */
#if NOT_EXCLUDED(OP_fused_qk_norm_rope)
DECLARE_CUSTOM_OP(fused_qk_norm_rope, 4, 2, false, 0, 0);
#endif

/**
 * fused_bias_dropout_residual - Fused Bias + Dropout + Residual
 *
 * Computes: dropout(input + bias) + residual in a single kernel
 * to minimize memory bandwidth usage.
 *
 * Input:
 *   0: input tensor
 *   1: bias tensor (broadcastable to input)
 *   2: residual tensor
 *
 * Output:
 *   0: output tensor
 *
 * Integer arguments:
 *   0: seed for dropout RNG
 *
 * Float arguments:
 *   0: dropout probability (default: 0.0 = no dropout)
 *
 * Boolean arguments:
 *   0: training mode (default: false)
 */
#if NOT_EXCLUDED(OP_fused_bias_dropout_residual)
DECLARE_CUSTOM_OP(fused_bias_dropout_residual, 3, 1, false, 0, 0);
#endif

/**
 * fused_rms_norm_swiglu - Fused RMS Norm + SwiGLU
 *
 * Fuses the FFN computation in LLaMA-style models:
 * output = silu(rms_norm(input) @ W_gate) * (rms_norm(input) @ W_up)
 *
 * Composed from rms_norm_linear and silu_and_mul, so it matches the
 * unfused graph; the input may have any rank >= 2.
 *
 * Input:
 *   0: input tensor [batch, seq_len, hidden_dim]
 *   1: gamma weights for RMS norm [hidden_dim]
 *   2: W_gate projection [hidden_dim, intermediate_dim]
 *   3: W_up projection [hidden_dim, intermediate_dim]
 *
 * Output:
 *   0: output tensor [batch, seq_len, intermediate_dim]
 *
 * Float arguments:
 *   0: epsilon for RMS norm (default: 1e-5)
 */
#if NOT_EXCLUDED(OP_fused_rms_norm_swiglu)
DECLARE_CUSTOM_OP(fused_rms_norm_swiglu, 4, 1, false, 0, 0);
DECLARE_CUSTOM_OP(fused_rms_norm_swiglu_bp, 5, 4, false, 0, 0);
#endif

/**
 * swish_mul - SwiGLU Component: swish(x) * y
 *
 * Computes the SwiGLU activation component: silu(x) * y
 * where silu(x) = x * sigmoid(x).
 *
 * This is used in LLaMA, Mistral, and other modern LLMs for their
 * feed-forward network's gated activation.
 *
 * Input:
 *   0: x tensor - the input to apply swish activation
 *   1: y tensor - the gate tensor to multiply with
 *
 * Output:
 *   0: output tensor = silu(x) * y
 */
#if NOT_EXCLUDED(OP_swish_mul)
DECLARE_CONFIGURABLE_OP(swish_mul, 2, 1, true, 0, 0);
DECLARE_CONFIGURABLE_OP(swish_mul_bp, 3, 2, true, 0, 0);
#endif

/**
 * mean_square - Mean of Squared Values
 *
 * Computes mean(x * x) along the last dimension.
 * This is a building block for RMSNorm and other normalization ops.
 *
 * Input:
 *   0: input tensor [batch, ..., features]
 *
 * Output:
 *   0: output tensor [batch, ..., 1] - mean of squared values along last dim
 *
 * Integer arguments:
 *   0: keepDims (0=no, 1=yes, default: 1)
 */
#if NOT_EXCLUDED(OP_mean_square)
DECLARE_CUSTOM_OP(mean_square, 1, 1, false, 0, 0);
DECLARE_CUSTOM_OP(mean_square_bp, 2, 1, false, 0, 0);
#endif

/**
 * Fused element-wise chain: executes a sequence of element-wise ops in a single kernel.
 *
 * The result equals running the members one by one: each member applies its eager op in the
 * input's storage type and rounds to it, with the chain value as the member's first operand.
 *
 * Input 0: primary input tensor (HALF, BFLOAT16, FLOAT32 or DOUBLE)
 * Inputs 1..N: secondary inputs, exactly one per binary op in chain order; same dtype as input 0,
 *   a single element or a right-aligned broadcast into input 0's shape
 * iArgs: 1..8 op codes from the FusedElemOp enum (helpers/fusedElementwiseChain.h)
 *   binary: 0=add, 1=sub, 2=mul, 3=div, 31=leaky_relu (the secondary is alpha), 50=min, 51=max,
 *     52=mod (x - floor(x / y) * y), 53=atan2, 54=floordiv, 55=reverse div, 56=reverse sub,
 *     57=squared sub, 58=multiply_no_nan, 59=pow
 *   unary: 10=relu, 11=sigmoid, 12=tanh, 13=gelu, 14=exp, 15=log, 16=abs, 17=neg, 18=square,
 *     19=sqrt, 20=swish, 21=silu, 22=mish, 23=rsqrt, 24=reciprocal, 25=sign, 26=erf, 27=erfc,
 *     28=log1p, 29=ceil, 30=clip, 32=floor, 33=round, 34=sin, 35=cos, 36=elu (alpha 1),
 *     37=selu, 38=softplus, 39=softsign, 40=hard_sigmoid, 41=hardtanh, 42=relu6
 * tArgs[0]: clipMin (required when the chain has FUSED_CLIP=30)
 * tArgs[1]: clipMax (required when the chain has FUSED_CLIP=30)
 *
 * Output shape = input 0 shape. An empty input 0 gives an empty output; an empty secondary on a
 * non-empty input 0 fails, since it has no value for any output element.
 */
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
// Expanded from DECLARE_CUSTOM_OP to override emptyHandling() = EMPTY_EXECUTE: the default
// EMPTY_SKIP returns OK for any empty input without running the op, which would leave a
// non-empty output unwritten when only a secondary is empty. The op validates its operands and
// returns early for an empty output.
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT fused_elementwise_chain : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS

 public:
  fused_elementwise_chain();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(fused_elementwise_chain)
#endif

/**
 * column_parallel_linear - Column-Parallel Linear Layer
 *
 * Tensor parallelism op: each GPU holds W[:, shard].
 * Output is gathered (AllGather) across TP ranks.
 *
 * Y_local = X @ W_shard  (each rank computes partial output)
 * Y = AllGather(Y_local)  (if gather_output=true)
 *
 * Input:
 *   0: X [batch, in_features]
 *   1: W_shard [in_features, out_features/tp_size] (this rank's column shard)
 *   2: bias_shard (optional) [out_features/tp_size]
 *
 * Output:
 *   0: Y [batch, out_features] (if gather) or [batch, out_features/tp_size] (if no gather)
 *
 * Integer arguments:
 *   0: tp_size (tensor parallel world size, default: 1)
 *   1: tp_rank (this rank, default: 0)
 *   2: gather_output (0=no, 1=yes, default: 1)
 */
#if NOT_EXCLUDED(OP_column_parallel_linear)
DECLARE_CUSTOM_OP(column_parallel_linear, 2, 1, false, 0, 0);
#endif

/**
 * row_parallel_linear - Row-Parallel Linear Layer
 *
 * Tensor parallelism op: each GPU holds W[shard, :].
 * Input is assumed to be split across ranks.
 * Output is reduced (AllReduce) across TP ranks.
 *
 * Y_partial = X_shard @ W_shard  (each rank computes partial sum)
 * Y = AllReduce(Y_partial)  (if reduce_output=true)
 *
 * Input:
 *   0: X_shard [batch, in_features/tp_size] (this rank's input shard)
 *   1: W_shard [in_features/tp_size, out_features] (this rank's row shard)
 *   2: bias (optional, only added on rank 0) [out_features]
 *
 * Output:
 *   0: Y [batch, out_features]
 *
 * Integer arguments:
 *   0: tp_size (tensor parallel world size, default: 1)
 *   1: tp_rank (this rank, default: 0)
 *   2: reduce_output (0=no, 1=yes, default: 1)
 */
#if NOT_EXCLUDED(OP_row_parallel_linear)
DECLARE_CUSTOM_OP(row_parallel_linear, 2, 1, false, 0, 0);
#endif


/**
 * fused_gemm_swiglu - Fused GEMM + SiLU + Element-wise Multiply
 *
 * Fuses the MLP computation in LLaMA-style models using CUTLASS EVT:
 * output = silu(X @ W_gate) * (X @ W_up)
 *
 * Input:
 *   0: X [batch, seq_len, hidden_dim]
 *   1: W_gate [hidden_dim, intermediate_dim]
 *   2: W_up [hidden_dim, intermediate_dim]
 *
 * Output:
 *   0: output [batch, seq_len, intermediate_dim]
 */
#if NOT_EXCLUDED(OP_fused_gemm_swiglu)
DECLARE_CUSTOM_OP(fused_gemm_swiglu, 3, 1, false, 0, 0);
/**
 * fused_gemm_swiglu_bp - Backward pass for fused GatedMLP
 *
 * Recomputes gate = x@W_gate, up = x@W_up, silu(gate), then:
 *   d_up = gradOut * silu(gate)
 *   d_gate = gradOut * up * silu'(gate)
 *   d_x = d_gate @ W_gate^T + d_up @ W_up^T
 *   d_W_gate = x^T @ d_gate
 *   d_W_up = x^T @ d_up
 *
 * Input: 0: x [M,K], 1: W_gate [K,N], 2: W_up [K,N], 3: gradOut [M,N]
 * Output: 0: d_x [M,K], 1: d_W_gate [K,N], 2: d_W_up [K,N]
 */
DECLARE_CUSTOM_OP(fused_gemm_swiglu_bp, 4, 3, false, 0, 0);
#endif


/**
 * selective_scan - Mamba/SSM Selective Scan
 *
 * Implements the selective scan operation for state space models (Mamba).
 * h_t = A_t * h_{t-1} + B_t * x_t
 * y_t = C_t * h_t + D * x_t
 *
 * Input:
 *   0: x [batch, seq_len, d_inner]
 *   1: delta [batch, seq_len, d_inner] (discretization step)
 *   2: A [d_inner, d_state] (state matrix)
 *   3: B [batch, seq_len, d_state] (input-dependent B)
 *   4: C [batch, seq_len, d_state] (input-dependent C)
 *   5: D [d_inner] (skip connection, optional)
 *
 * Output:
 *   0: y [batch, seq_len, d_inner]
 *   1: last_state [batch, d_inner, d_state] (for recurrent inference)
 *
 * Integer arguments:
 *   0: d_state (state dimension, default: 16)
 */
#if NOT_EXCLUDED(OP_selective_scan)
DECLARE_CUSTOM_OP(selective_scan, 5, 1, false, 0, 0);
#endif

/**
 * multi_lora_matmul - Batched LoRA GEMM with per-row adapter selection
 *
 * Computes Y = X @ W + X @ A[adapter_id] @ B[adapter_id] * scaling
 * where different rows of the batch can use different adapters.
 *
 * Input:
 *   0: X [batch, in_features]
 *   1: W [in_features, out_features] (base weights)
 *   2: adapter_ids [batch] (INT32, adapter index per row)
 *   3..3+N: LoRA A matrices [rank, in_features] (one per adapter)
 *   3+N..3+2N: LoRA B matrices [out_features, rank] (one per adapter)
 *
 * Output:
 *   0: Y [batch, out_features]
 *
 * Integer arguments:
 *   0: num_adapters
 *   1: lora_rank
 *
 * Float arguments:
 *   0: lora_scaling (alpha/rank)
 */
#if NOT_EXCLUDED(OP_multi_lora_matmul)
DECLARE_CUSTOM_OP(multi_lora_matmul, 5, 1, false, 0, 0);
#endif

/*
 * The quantized GEMM, normalization, sampling and attention ops below execute
 * on empty inputs: an empty optional input stands for an absent one, and empty
 * extents produce empty (or zero-filled) outputs instead of unwritten ones.
 */

/**
 * smooth_quant - SmoothQuant quantized matmul (W8A8 with integer or FP8 codes)
 *
 * Implements the SmoothQuant technique: Y = (X * diag(s)^-1) @ (diag(s) * W)
 * where s is a per-channel smoothing scale computed offline via calibration
 * and folded into the weight codes. The smoothed activation quantizes onto the
 * grid of the weight's data type and the product dequantizes by both scales:
 *   Xq = q(X / (s * actScale))
 *   Y = ((Xq * actScale) @ op(W)) * weightScale + bias
 * With two inputs the op only smooths: Y = X / s.
 *
 * Input:
 *   0: X [..., K] floating activations
 *   1: W [N, K] ([K, N] when transposeWeight) signed integer or floating codes,
 *      INT8 or FP8; with two inputs, the smoothing scale s [K]
 *   2: s [K] per-channel smoothing scale
 *   3: actScale, one value or one per channel [K]
 *   4: weightScale, one value or one per output channel [N]
 *   5: bias [N] (optional)
 *
 * Output:
 *   0: Y [..., N] in X's data type ([..., K] with two inputs)
 *
 * Integer arguments:
 *   0: transposeWeight (default 0: W is [N, K])
 */
#if NOT_EXCLUDED(OP_smooth_quant)
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT smooth_quant : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  smooth_quant();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(smooth_quant)
#endif

/**
 * fp8_matmul - scaled GEMM over FP8 operands
 *
 * C = (op(A) @ op(B)) * scaleA * scaleB + bias. A and B keep their storage
 * types, FLOAT8 (E4M3) or FLOAT8_E5M2 or a wider floating type: the storage
 * type carries the format. The product accumulates in the aggregate type of C.
 *
 * Input:
 *   0: A [M, K] ([K, M] when transposeA), floating storage
 *   1: B [K, N] ([N, K] when transposeB), floating storage
 *   2: scaleA, one value or one per row of C [M]
 *   3: scaleB, one value or one per column of C [N]
 *   4: bias [N] (optional)
 *
 * Output:
 *   0: C [M, N], in the data type argument when given, else scaleA's data type
 *
 * Integer arguments:
 *   0: transposeA (default 0)
 *   1: transposeB (default 0)
 */
#if NOT_EXCLUDED(OP_fp8_matmul)
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT fp8_matmul : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  fp8_matmul();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(fp8_matmul)
#endif

/**
 * awq_matmul - matmul with AWQ group-quantized weights
 *
 * Y = X @ W + bias for a weight W [K, N] stored as numBits-wide unsigned codes in
 * one of two packed layouts, selected by the data type of the packed weights:
 *  - one-byte integer codes, packed along K: byte (c, n) of the packed weights
 *    holds the codes of rows c * (8 / numBits) + j in bits [j * numBits,
 *    (j + 1) * numBits).
 *  - 4-byte integer words (INT32 or UINT32), the AutoAWQ GEMM layout, numBits = 4:
 *    word (k, c) of the packed weights holds the codes of the eight output
 *    channels 8 * c .. 8 * c + 7 of row k, packed along N in AutoAWQ's nibble
 *    order: output channel 8 * c + j is in bits [4 * p, 4 * p + 4) of the word
 *    with p = {0, 4, 1, 5, 2, 6, 3, 7}[j] (AutoAWQ's pack_awq stores channel
 *    {0, 2, 4, 6, 1, 3, 5, 7}[i] in nibble i). A checkpoint's qweight feeds in as
 *    stored.
 * The rows group by groupSize, and each group dequantizes per output channel:
 *   W[k, n] = (code(k, n) - zeros[k / groupSize, n]) * scales[k / groupSize, n]
 * Without zeros the zero point is the middle of the code range, 2^(numBits - 1).
 *
 * Input:
 *   0: X [..., K] floating activations
 *   1: packed weights: one-byte integer codes [ceil(K * numBits / 8), N], or INT32/UINT32
 *      AutoAWQ words [K, N / 8] (N a multiple of 8)
 *   2: scales [ceil(K / groupSize), N], floating
 *   3: zeros (optional): [ceil(K / groupSize), N] of any floating type (converted to the
 *      scales' type, in which the dequantization reads them), or, beside INT32/UINT32
 *      packed weights, AutoAWQ's qzeros: INT32/UINT32 words [ceil(K / groupSize), N / 8]
 *      packed like the weights, in the same nibble order
 *   4: bias [N] (optional)
 *
 * Output:
 *   0: Y [..., N] in X's data type
 *
 * Integer arguments:
 *   0: groupSize (default 128)
 *   1: numBits, 1, 2, 4 or 8 (default 4; 4 for INT32 words)
 */
#if NOT_EXCLUDED(OP_awq_matmul)
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT awq_matmul : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  awq_matmul();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(awq_matmul)
#endif

/**
 * marlin_matmul - matmul with row-major nibble-packed INT4 weights
 *
 * Z = X @ W for a weight W [K, N] stored as one unsigned 4-bit code per element, row-major
 * along (k, n): the byte at flat (k * N + n) / 2 of the packed weights [K, N / 2] holds the
 * code of element (k, n) in its low nibble when k * N + n is even and its high nibble when
 * odd (N even). Each group of groupSize input channels dequantizes by its per-output-channel
 * scale, the zero point being the middle of the code range, 8:
 *   W[k, n] = (code(k, n) - 8) * scales[k / groupSize, n]
 * groupSize <= 0 means one per-channel group. The scales hold the input's data type. On CUDA
 * the GEMM accumulates in FP32 (CUBLAS_COMPUTE_32F); the CPU reference computes in FLOAT32.
 * X, the packed weights, the scales and the output must be dense row-major. The Marlin
 * kernel's own pre-permuted tile format is a different layout, served by ADR-0123's
 * tensor-core mainloop instead of this op.
 *
 * Input:
 *   0: X [M, K] floating activations (FLOAT32 or HALF)
 *   1: packed weights [K, N / 2], one-byte integer codes
 *   2: scales [ceil(K / groupSize), N] of the input's data type (one group when groupSize <= 0)
 *
 * Output:
 *   0: Z [M, N] in the input's data type
 *
 * Integer arguments:
 *   0: groupSize (default -1: one per-channel group)
 */
#if NOT_EXCLUDED(OP_marlin_matmul)
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT marlin_matmul : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  marlin_matmul();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(marlin_matmul)
#endif

/**
 * fused_norm_quantize - normalization followed by per-row symmetric quantization
 *
 * The rows of the last axis normalize, by RMSNorm (normType 0) or LayerNorm
 * (normType 1), scale by gamma and shift by the optional beta. Each normalized
 * row then quantizes symmetrically onto the grid of the codes' data type:
 *   scale = max|row| / qmax,  code = snap(clamp(row / scale, -qmax, qmax))
 * so code * scale reconstructs the row.
 *
 * Input:
 *   0: X [..., F] floating
 *   1: gamma [F]
 *   2: beta [F] (optional)
 *
 * Output:
 *   0: codes [..., F], INT8 unless the data type argument chooses another
 *      signed integer or floating type (FP8 included)
 *   1: scales [...] (the input's shape without its last axis), X's data type
 *
 * Integer arguments:
 *   0: normType (0 = RMSNorm, default; 1 = LayerNorm)
 *
 * Float arguments:
 *   0: epsilon (default 1e-5)
 */
#if NOT_EXCLUDED(OP_fused_norm_quantize)
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT fused_norm_quantize : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  fused_norm_quantize();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(fused_norm_quantize)
#endif

/**
 * gpu_top_k_sample - top-k token sampling
 *
 * Draws one token per row from the softmax of the logits scaled by
 * 1 / temperature, truncated to the k most likely tokens, and reports the
 * probability of each drawn token under the kept distribution. The draws come
 * from the given uniforms, else from the generator of the seed (a positive
 * seed fixes them). Temperature <= 0 with k <= 0 selects the argmax.
 *
 * Input:
 *   0: logits [vocab], [batch, vocab] or [batch, seqLen, vocab] (the last
 *      position is sampled)
 *   1: uniforms [batch] in [0, 1) (optional)
 *
 * Output:
 *   0: token ids [batch] (a scalar for rank-1 logits), INT64
 *   1: probabilities, the token ids' shape, in the logits' data type
 *
 * Integer arguments:
 *   0: k (default 50)
 *   1: seed (default 0: fresh entropy)
 *
 * Float arguments:
 *   0: temperature (default 1.0)
 */
#if NOT_EXCLUDED(OP_gpu_top_k_sample)
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT gpu_top_k_sample : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  gpu_top_k_sample();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(gpu_top_k_sample)
#endif

/**
 * gpu_top_p_sample - nucleus (top-p) token sampling
 *
 * Draws one token per row from the smallest set of the most likely tokens that
 * holds p of the softmax of the logits scaled by 1 / temperature, and reports
 * the probability of each drawn token under the kept distribution. Given the
 * token history, the repetition, frequency and presence penalties first
 * rewrite a copy of the sampled position's logits. Temperature <= 0 with
 * p <= 0 selects the argmax.
 *
 * Input:
 *   0: logits [vocab], [batch, vocab] or [batch, seqLen, vocab] (the last
 *      position is sampled)
 *   1: uniforms [batch] in [0, 1) (optional)
 *   2: token history [seqLen], shared by every row, or [batch, seqLen],
 *      integer ids (optional)
 *
 * Output:
 *   0: token ids [batch] (a scalar for rank-1 logits), INT64
 *   1: probabilities, the token ids' shape, in the logits' data type
 *
 * Integer arguments:
 *   0: seed (default 0: fresh entropy)
 *
 * Float arguments:
 *   0: p (default 0.9)
 *   1: temperature (default 1.0)
 *   2: repetition penalty (default 1.0: off)
 *   3: frequency penalty (default 0.0)
 *   4: presence penalty (default 0.0)
 */
#if NOT_EXCLUDED(OP_gpu_top_p_sample)
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT gpu_top_p_sample : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  gpu_top_p_sample();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(gpu_top_p_sample)
#endif

/**
 * decoder_masked_mha - masked multi-head attention for autoregressive decoders
 *
 * Five inputs: the hidden states project through the fused [q | k | v] weight,
 * the queries and keys rotate by their absolute positions (past + s), the
 * current keys and values append to the past into the present cache, and the
 * queries attend causally over the present cache before the output projection.
 *
 * Three inputs: the queries attend over the keys and values (causally when
 * requested), and the keys and values return per head as the present cache.
 *
 * Masked scores are biased by the mask filter value, saturated into the finite
 * range of the attention type.
 *
 * Input (five-input form):
 *   0: hidden [B, S, H] floating
 *   1: fused QKV weight [H, (heads + 2 * kvHeads) * headDim]
 *   2: output weight [heads * headDim, outputHidden]
 *   3: past keys [B, kvHeads, past, headDim]
 *   4: past values [B, kvHeads, past, headDim]
 * Input (three-input form):
 *   0: queries [B, S, heads * headDim] floating
 *   1: keys [B, Skv, kvHeads * headDim]
 *   2: values [B, Skv, kvHeads * headDim]
 * Inputs 1-4 take any floating storage type, FP8 included.
 *
 * Output (in input 0's data type):
 *   0: attention output [B, S, outputHidden] ([B, S, heads * headDim] for three inputs)
 *   1: present keys [B, kvHeads, total, headDim] (total = past + S, or Skv)
 *   2: present values [B, kvHeads, total, headDim]
 *
 * Integer arguments:
 *   0: heads (required)
 *   1: kvHeads (default 0: derived from the past keys for five inputs, from
 *      the keys for three)
 *   2: headDim (default 0: derived from the weights or queries)
 *   3: three inputs: causal (default 0); five inputs: useRoPE (default 1;
 *      0 = none, 1 = rotate halves, 2 = rotate interleaved pairs)
 *   4: five inputs: RoPE base (default 10000)
 *
 * Float arguments:
 *   0: mask filter value (default -FLT_MAX)
 */
#if NOT_EXCLUDED(OP_decoder_masked_mha)
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
class SD_LIB_EXPORT decoder_masked_mha : public sd::ops::DeclarableCustomOp {
 protected:
  void registerTypes();
  SD_DECLARABLE_OP_EXECUTION_METHODS
 public:
  decoder_masked_mha();
  sd::ShapeList* calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block);
  samediff::EmptyHandling emptyHandling() override { return samediff::EmptyHandling::EMPTY_EXECUTE; }
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
REGISTER_H(decoder_masked_mha)
#endif

/**
 * kv_cache_quantize - KV Cache Quantization
 *
 * Quantizes floating-point KV cache data using per-row symmetric quantization.
 * Each row (last dimension) gets its own scale factor: scale = max(abs(row)) / 127 (INT8; INT4 uses / 7 and the FP8
 * formats the largest finite value of the format).
 *
 * Input:
 *   0: input tensor [..., rowLen] (float KV data)
 *
 * Output (separate scales, the default):
 *   0: quantized tensor [..., codeBytes] (INT8-typed), codeBytes = rowLen for INT8/FP8 and the compact
 *      ceil(rowLen / 2) packed bytes for INT4 (two 4-bit codes per byte, the first element in the low nibble; an
 *      odd rowLen leaves the last byte's high nibble as the zero code)
 *   1: scales tensor [...] (FLOAT32, one scale per row)
 * Output (row-inline scales, I_ARG(1) != 0):
 *   0: quantized tensor [..., codeBytes + 4] (INT8-typed); each row is its code bytes followed by that row's FLOAT32
 *      scale, so the scale travels with the row through any staging or copy
 *   1: unused dummy scalar
 *
 * Integer arguments:
 *   0: quantization format (0=INT8, 1=FP8_E4M3, 2=FP8_E5M2, 3=INT4)
 *   1: row-inline scales flag (optional, default 0)
 */
#if NOT_EXCLUDED(OP_kv_cache_quantize)
DECLARE_CUSTOM_OP(kv_cache_quantize, 1, 2, false, 0, 1);
#endif

/**
 * kv_cache_dequantize - KV Cache Dequantization
 *
 * Reverses kv_cache_quantize (separate-scales form): reconstructs floating-point KV data
 * from quantized representation and per-row scales.
 * output = decode(quantized) * scale (per row)
 *
 * Input:
 *   0: quantized tensor [..., codeBytes] (INT8-typed), codeBytes = rowLen for INT8/FP8 and the compact
 *      ceil(rowLen / 2) packed bytes for INT4
 *   1: scales tensor [...] (FLOAT32, one scale per row)
 *
 * Output:
 *   0: dequantized tensor [..., rowLen] (FLOAT32)
 *
 * Integer arguments:
 *   0: quantization format (0=INT8, 1=FP8_E4M3, 2=FP8_E5M2, 3=INT4)
 *   1: rowLen, the elements per output row (optional for INT8/FP8, where it is the quantized last dimension;
 *      required for INT4, whose ceil(rowLen / 2) bytes hold both 2k - 1 and 2k elements). It must satisfy
 *      codeBytes == ceil(rowLen / 2) for INT4 and codeBytes == rowLen otherwise.
 */
#if NOT_EXCLUDED(OP_kv_cache_dequantize)
DECLARE_CUSTOM_OP(kv_cache_dequantize, 2, 1, false, 0, 1);
#endif

/**
 * gated_delta_rule - Gated Delta Network recurrent state update
 *
 * Implements the gated delta rule from arXiv:2412.06464 (ICLR 2025, NVIDIA Research):
 *   S_t = exp(g_t) * S_{t-1} + beta_t * k_t (x) (v_t - exp(g_t) * S_{t-1}^T * k_t)
 *   output_t = S_t^T * q_t
 *
 * Input:
 *   0: Q [B, L, H_qk, D_k] - query
 *   1: K [B, L, H_qk, D_k] - key (L2-normalized)
 *   2: V [B, L, H, D_v] - value. H must be a multiple of H_qk: value head h reads
 *      Q/K head h / (H / H_qk) (grouped heads, as repeat_interleave of Q/K).
 *   3: beta [B, L, H] - per-step learning rate
 *   4: gate [B, L, H] - decay gate (pre-exp)
 *   5: state_in [B, H, D_k, D_v] - previous recurrent state (optional, zeros if absent)
 *
 * Output:
 *   0: output [B, L, H, D_v] - attention output
 *   1: state_out [B, H, D_k, D_v] - final recurrent state
 */
#if NOT_EXCLUDED(OP_gated_delta_rule)
DECLARE_CUSTOM_OP(gated_delta_rule, 5, 2, false, 0, 0);
#endif

/**
 * gated_delta_rule_with_prefix - gated_delta_rule plus per-timestep state checkpoints
 *
 * Same recurrence and inputs as gated_delta_rule (actualLen REQUIRED - capture rides
 * the sequential path).
 *
 * Outputs:
 *   0: output [B, L, H, D_v] - attention output (identical to gated_delta_rule)
 *   1: state_out [B, H, D_k, D_v] - final recurrent state (identical)
 *   2: prefix [L, B, H, D_k, D_v] - time-leading C-order; slot t is the state AFTER
 *      consuming input rows 0..t, written for t < actualLen - 1. The state after the
 *      last consumed row is state_out; its slot and inactive slots are not written.
 */
#if NOT_EXCLUDED(OP_gated_delta_rule_with_prefix)
DECLARE_CUSTOM_OP(gated_delta_rule_with_prefix, 5, 3, false, 0, 0);
#endif

/**
 * causal_conv1d - Depthwise causal 1D convolution with state
 *
 * Performs a causal (left-padded) depthwise 1D convolution, used in GDN and Mamba.
 *
 * Input:
 *   0: x [B, L, D] - input sequence
 *   1: weight [D, K] - depthwise conv weights (K = kernel size, typically 4)
 *   2: bias [D] (optional)
 *   3: state_in [B, D, K-1] (optional - conv state for autoregressive decode)
 *
 * Output:
 *   0: output [B, L, D] - convolved output
 *   1: state_out [B, D, K-1] - updated conv state
 *
 * Integer arguments:
 *   0: activation (0=none, 1=silu)
 *   1: wFormat (0=[D,K] PyTorch/ONNX default, 1=[K,D] TensorFlow)
 */
#if NOT_EXCLUDED(OP_causal_conv1d)
DECLARE_CUSTOM_OP(causal_conv1d, 2, 2, false, 0, 0);
#endif

/**
 * causal_conv1d_with_prefix - causal_conv1d plus per-prefix history checkpoints
 *
 * Same convolution and inputs as causal_conv1d (actualLen REQUIRED).
 *
 * Outputs:
 *   0: output [B, L, D] (identical to causal_conv1d)
 *   1: state_out [B, D, K-1] (identical)
 *   2: prefix [L, B, D, K-1] time-leading C-order; slot t holds the retained
 *      raw-input history after consuming input rows 0..t (last K-1 elements of
 *      concat(stateIn, x[0:t+1]); t < actualLen written; inactive slots untouched)
 *
 * Because inactive prefix slots are untouched the op does not declare OP_TRAIT_FULLY_WRITING (causal_conv1d
 * does): the DSP plan pre-zeroes the outputs of a non-fully-writing op, so inactive slots read as zero there.
 */
#if NOT_EXCLUDED(OP_causal_conv1d_with_prefix)
DECLARE_CUSTOM_OP(causal_conv1d_with_prefix, 2, 3, false, 0, 0);
#endif

/**
 * gated_delta_net_block - Full Gated Delta Network layer
 *
 * Fuses: linear projection -&gt; causal_conv1d + SiLU -&gt; gated_delta_rule -&gt; RMSNorm + Swish gate -&gt; output projection
 *
 * Input:
 *   0: x [B, L, D] - input
 *   1: Wqkv [D, (H*D_k*3 + H*D_v)] - QKV projection weights
 *   2: Wbeta [D, H] - beta projection weights
 *   3: Wgate [D, H] - gate projection weights
 *   4: Wout [H*D_v, D] - output projection weights
 *   5: conv_weight [D, K] - causal conv1d weights
 *   6: conv_bias [D] - causal conv1d bias
 *   7: state_in [B, H, D_k, D_v] - recurrent state (optional)
 *
 * Output:
 *   0: output [B, L, D]
 *   1: recurrent_state_out [B, H, D_k, D_v]
 *   2: conv_state_out [B, D, K-1]
 *
 * Integer arguments:
 *   0: num_heads (H)
 *   1: head_dim_k (D_k)
 *   2: head_dim_v (D_v)
 *
 * Float arguments:
 *   0: rms_norm_epsilon (default: 1e-5)
 */
#if NOT_EXCLUDED(OP_gated_delta_net_block)
DECLARE_CUSTOM_OP(gated_delta_net_block, 7, 3, false, 0, 3);
#endif

/**
 * ggml_dequantize - Dequantize raw GGML quantized bytes to float
 *
 * Decodes raw quantized tensor bytes (Q4_0, Q4_K, Q5_K, Q6_K, etc.) directly to
 * the target floating-point type, without intermediate allocations. Every
 * floating storage the decode kernels are instantiated for has an output code.
 *
 * Input:
 *   0: raw quantized bytes as an INT8 or UINT8 NDArray (flat 1D)
 *
 * Output:
 *   0: dequantized NDArray with shape and type specified by iArgs
 *
 * Integer arguments:
 *   0: GGML quant type (0=Q4_0, 1=Q4_1, 2=Q5_0, 3=Q5_1, 4=Q8_0, 5=Q8_1,
 *      6=Q2_K, 7=Q3_K, 8=Q4_K, 9=Q5_K, 10=Q6_K)
 *   1: output data type, a GgmlDequantOutputType code (0=FLOAT32, 1=HALF,
 *      2=BFLOAT16, 3=DOUBLE)
 *   2..N: output shape dimensions
 */
#if NOT_EXCLUDED(OP_ggml_dequantize)
DECLARE_CUSTOM_OP(ggml_dequantize, 1, 1, false, 0, 1);
#endif

/**
 * per_layer_embedding - Per-Layer Embedding (Gemma 4)
 *
 * Adds a per-layer residual from a second embedding table to the hidden states.
 * Each decoder layer gets a small additive signal from a dedicated embedding table
 * indexed by the original token IDs. This is computed once before multimodal
 * features merge into the embedding sequence.
 *
 * output = hidden_states + ple_weight[token_ids] * scale
 *
 * Input:
 *   0: hidden_states [batch, seq_len, hidden_dim]
 *   1: ple_weight [vocab_size, hidden_dim] - per-layer embedding table
 *   2: token_ids [batch, seq_len] (INT64 or INT32)
 *
 * Output:
 *   0: output [batch, seq_len, hidden_dim]
 *
 * Float arguments:
 *   0: scale (default: 1.0)
 */
#if NOT_EXCLUDED(OP_per_layer_embedding)
DECLARE_CUSTOM_OP(per_layer_embedding, 3, 1, false, 0, 0);
#endif

/**
 * shared_kv_attention - Attention with Shared KV from Earlier Layer (Gemma 4)
 *
 * The last N layers do not compute their own K and V projections. Instead they
 * reuse K/V tensors produced by an earlier layer (the last non-shared layer of
 * the same attention type). This reduces memory and compute cost with minimal
 * quality impact.
 *
 * Computes standard scaled dot-product attention but takes pre-computed K/V
 * from a donor layer rather than projecting from the current hidden state.
 *
 * Input:
 *   0: query [batch, seq_len, num_heads, head_dim] - projected from current layer
 *   1: shared_key [batch, kv_seq_len, num_kv_heads, head_dim] - from donor layer
 *   2: shared_value [batch, kv_seq_len, num_kv_heads, head_dim] - from donor layer
 *   3: attention_mask [batch, 1, seq_len, kv_seq_len] (optional)
 *
 * Output:
 *   0: attention_output [batch, seq_len, num_heads, head_dim]
 *
 * Integer arguments:
 *   0: num_heads (query heads)
 *   1: num_kv_heads
 *   2: causal (0=bidirectional, 1=causal, default: 1)
 *   3: sliding_window_size (0=full context, &gt;0=local window, default: 0)
 *
 * Float arguments:
 *   0: attention_scale (default: 1/sqrt(head_dim))
 */
#if NOT_EXCLUDED(OP_shared_kv_attention)
DECLARE_CUSTOM_OP(shared_kv_attention, 3, 1, false, 0, 0);
#endif

/**
 * squared_relu - Squared ReLU Activation Function
 *
 * Implements Squared ReLU: squared_relu(x) = max(0, x)^2
 * Used in Nemotron and other NVIDIA model architectures as an alternative
 * to SiLU/GELU in FFN layers.
 *
 * Input:
 *   0: input tensor
 *
 * Output:
 *   0: output tensor with squared ReLU applied
 */
#if NOT_EXCLUDED(OP_squared_relu)
DECLARE_CUSTOM_OP(squared_relu, 1, 1, true, 0, 0);
DECLARE_CUSTOM_OP(squared_relu_bp, 2, 1, true, 0, 0);
#endif

/**
 * mamba2_ssm - Mamba-2 State Space Model (SSD)
 *
 * Implements the Mamba-2 SSD (State Space Duality) recurrence.
 * Unlike Mamba-1 selective_scan which uses per-element diagonal state,
 * Mamba-2 uses head-structured state with scalar per-head decay:
 *
 *   A_bar = exp(A * dt)           (per-head scalar decay)
 *   h_t = A_bar * h_{t-1} + (B_t * dt) outer x_t
 *   y_t = C_t * h_t + D * x_t    (skip connection)
 *
 * Input:
 *   0: x [B, L, D] - input after conv+activation
 *   1: A [H] - per-head scalar decay (log-space)
 *   2: B [B, L, N] - input-dependent state expansion
 *   3: C [B, L, N] - input-dependent state contraction
 *   4: dt [B, L, H] - discretization timestep (post-softplus)
 *   5: D [H] - skip connection (optional)
 *   6: state_in [B, H, N, P] - previous state (optional)
 *
 * Output:
 *   0: y [B, L, D] - output
 *   1: state_out [B, H, N, P] - final state
 *
 * Integer arguments:
 *   0: num_heads (H)
 *   1: head_dim (P = D/H)
 *   2: state_dim (N)
 */
#if NOT_EXCLUDED(OP_mamba2_ssm)
DECLARE_CUSTOM_OP(mamba2_ssm, 5, 2, false, 0, 3);
#endif

/**
 * dual_rope - Dual Rotary Position Embedding (Gemma 4)
 *
 * Applies two different RoPE configurations depending on attention type:
 * - Standard RoPE for sliding-window (local) attention layers
 * - Proportional RoPE with a different freq_base for global full-context layers
 *
 * This enables longer context windows by using different position encoding
 * frequencies for local vs global attention.
 *
 * Input:
 *   0: input tensor [batch, seq_len, num_heads, head_dim]
 *   1: (optional) INT64 position tensor, scalar or single-element. When present,
 *      the base position is read from this tensor (device-resident, decode-safe);
 *      the position_offset iArg is ignored in this form. When absent, the base
 *      position is the position_offset iArg (legacy form).
 *
 * Call forms:
 *   dual_rope(input, attention_type, position_offset, ...)             - legacy host-side offset
 *   dual_rope(input, position_tensor, attention_type, ...)             - in-graph dynamic position
 *
 * Output:
 *   0: tensor with rotary embeddings applied [batch, seq_len, num_heads, head_dim]
 *
 * Integer arguments:
 *   0: attention_type (0=sliding/local, 1=global/full-context)
 *   1: position_offset (for KV cache continuation, default: 0; ignored when the
 *      optional position tensor input is supplied)
 *
 * Float arguments:
 *   0: local_freq_base (for sliding window layers, default: 10000.0)
 *   1: global_freq_base (for full-context layers, default: 1000000.0)
 *   2: local_freq_scale (default: 1.0)
 *   3: global_freq_scale (default: 1.0)
 */
#if NOT_EXCLUDED(OP_dual_rope)
DECLARE_CUSTOM_OP(dual_rope, 1, 1, false, 0, 0);
#endif

/**
 * simpo_loss - Simple Preference Optimization Loss (arXiv:2405.14734)
 *
 * Computes the SimPO loss over a batch of preference pairs using
 * length-normalized log probabilities and a target reward margin:
 *
 *   diff = beta * (avg_chosen_lp - avg_rejected_lp - gamma)
 *   loss = mean(-log(sigmoid(diff)))
 *
 * No reference model is needed. Length normalization is applied externally
 * by the caller (inputs are already averaged log probabilities).
 *
 * Inputs:
 *   0: chosen_log_probs  [batch] — length-normalized log probs of chosen sequences
 *   1: rejected_log_probs [batch] — length-normalized log probs of rejected sequences
 *
 * Float arguments:
 *   0: beta  — sharpness parameter (default: 2.5)
 *   1: gamma — target reward margin (default: 1.0)
 *
 * Output:
 *   0: loss [scalar] — mean SimPO loss over the batch
 */
#if NOT_EXCLUDED(OP_simpo_loss)
DECLARE_CUSTOM_OP(simpo_loss, 2, 1, false, 2, 0);
/**
 * simpo_loss_bp - Backward pass for SimPO loss
 *
 * Computes gradients of the SimPO loss with respect to chosen and rejected
 * length-normalized log probabilities.
 *
 * The gradient through -log(sigmoid(x)) is: d/dx = sigmoid(-x) = 1 - sigmoid(x)
 *
 * Inputs:
 *   0: chosen_log_probs  [batch]
 *   1: rejected_log_probs [batch]
 *   2: grad_output [scalar] — upstream gradient
 *
 * Float arguments:
 *   0: beta  — sharpness parameter
 *   1: gamma — target reward margin
 *
 * Outputs:
 *   0: d_chosen_lp  [batch] — gradient w.r.t. chosen log probs
 *   1: d_rejected_lp [batch] — gradient w.r.t. rejected log probs
 */
DECLARE_CUSTOM_OP(simpo_loss_bp, 3, 2, false, 2, 0);
#endif

/**
 * unpad_input - Remove padding tokens using attention mask (padding-free batching)
 *
 * Scans the attention_mask and extracts only real (non-padding) tokens from the
 * padded batch, producing a compact representation and the metadata needed to
 * reverse the operation with pad_input.
 *
 * Input:
 *   0: hidden_states [batch, max_seq_len, hidden_dim] — padded input (any float)
 *   1: attention_mask [batch, max_seq_len] — 1=real token, 0=padding (INT32 or BOOL)
 *
 * Output:
 *   0: unpadded [total_tokens, hidden_dim] — concatenated real tokens
 *   1: indices [total_tokens] INT64 — flat index into padded batch for each real token
 *   2: cu_seqlens [batch+1] INT64 — cumulative sequence lengths (starts with 0)
 *   3: max_seqlen_in_batch [1] INT64 scalar — maximum actual sequence length
 */
#if NOT_EXCLUDED(OP_unpad_input)
DECLARE_CUSTOM_OP(unpad_input, 2, 4, false, 0, 0);
#endif

/**
 * pad_input - Scatter unpadded tokens back to padded positions (reverse of unpad_input)
 *
 * Input:
 *   0: unpadded [total_tokens, hidden_dim]
 *   1: indices [total_tokens] INT64 — from unpad_input output 1
 *   2: batch_size INT64 scalar
 *   3: max_seq_len INT64 scalar
 *
 * Output:
 *   0: padded [batch, max_seq_len, hidden_dim] — zero-filled, real tokens placed back
 */
#if NOT_EXCLUDED(OP_pad_input)
DECLARE_CUSTOM_OP(pad_input, 4, 1, false, 0, 0);

/**
 * pad_input_bp - Backward pass for pad_input
 *
 * Gathers gradients from padded positions back to unpadded positions.
 *
 * Input:
 *   0: grad_padded [batch, max_seq_len, hidden_dim]
 *   1: indices [total_tokens] INT64
 *
 * Output:
 *   0: grad_unpadded [total_tokens, hidden_dim]
 */
DECLARE_CUSTOM_OP(pad_input_bp, 2, 1, false, 0, 0);
#endif

/**
 * loftq_init - LoftQ LoRA Initialization via Quantization Residual SVD
 *
 * Initializes LoRA A and B matrices using the LoftQ algorithm (arXiv:2310.08659).
 * Computes B and A such that W ≈ Q + B @ A where Q is the quantized weight.
 * This provides better initialization than random/Kaiming for quantized models.
 *
 * Algorithm per iteration:
 *   1. Q = quantize(W - B@A, quantBits, blockSize)  (first iter: quantize(W))
 *   2. R = W - Q
 *   3. [U, S, Vt] = SVD(R, economy)
 *   4. sqrtS = sqrt(S[:rank])
 *   5. B = U[:, :rank] @ diag(sqrtS)   → [outDim, rank]
 *   6. A = diag(sqrtS) @ Vt[:rank, :] → [rank, inDim]
 *
 * Input:
 *   0: weight [outDim, inDim] — pretrained weight matrix (FLOAT32)
 *
 * Output:
 *   0: loraB [outDim, rank]
 *   1: loraA  [rank, inDim]
 *
 * Integer arguments:
 *   0: rank          — LoRA rank r
 *   1: numIterations — number of alternating iterations (default 1)
 *   2: quantBits     — quantization bits: 4 or 8 (default 4)
 *   3: blockSize     — quantization block size (default 64)
 *   4: quantType     — 0 = NF4, 1 = FP4 (default 0 = NF4)
 */
#if NOT_EXCLUDED(OP_loftq_init)
DECLARE_CUSTOM_OP(loftq_init, 1, 2, false, 0, 5);
#endif

/**
 * checkpoint_offload_d2h - Async device-to-host copy for gradient checkpoint offload.
 *
 * During the forward pass of activation checkpointing with async offload, this op
 * issues a non-blocking D2H DMA transfer on the execution stream so the GPU can
 * overlap host transfers with subsequent layer compute.
 *
 * On CPU backends the copy is a simple synchronous memcpy (no async semantics needed).
 *
 * Input:
 *   0: device_tensor [any shape, any numeric type]
 *
 * Output:
 *   0: host_tensor [same shape and dtype] — resides in CPU RAM
 *
 * Integer arguments:
 *   0: use_pinned_memory (1=pinned/page-locked, 0=pageable; default: 1)
 *   1: stream_id (CUDA stream index, 0=default execution stream; default: 0)
 */
#if NOT_EXCLUDED(OP_checkpoint_offload_d2h)
DECLARE_CUSTOM_OP_NATIVE_HOST_LOOP(checkpoint_offload_d2h, 1, 1, false, 0, 2);
#endif

/**
 * checkpoint_prefetch_h2d - Async host-to-device copy for gradient checkpoint prefetch.
 *
 * During the backward pass of activation checkpointing with async offload, this op
 * issues a non-blocking H2D DMA transfer on the execution stream to bring a
 * checkpointed activation back to device memory before it is needed.
 *
 * On CPU backends the copy is a simple synchronous memcpy.
 *
 * Input:
 *   0: host_tensor [any shape, any numeric type] — resides in CPU RAM
 *
 * Output:
 *   0: device_tensor [same shape and dtype] — resides in GPU VRAM
 *
 * Integer arguments:
 *   0: target_device_id (0=current device; default: 0)
 */
#if NOT_EXCLUDED(OP_checkpoint_prefetch_h2d)
DECLARE_CUSTOM_OP_NATIVE_HOST_LOOP(checkpoint_prefetch_h2d, 1, 1, false, 0, 1);
#endif

/**
 * kl_divergence_per_layer - Per-Layer KL Divergence for Adaptive Quantization
 *
 * Measures quantization sensitivity by computing the mean KL divergence between
 * full-precision and quantized-then-dequantized logit outputs on a calibration dataset.
 *
 * KL(P||Q) = sum_i P_i * log(P_i / Q_i)
 * where P = softmax(referenceLogits  / temperature)
 *       Q = softmax(quantizedLogits / temperature)
 *
 * Inputs:
 *   0: reference_logits [batch, seq, dim] or [batch, dim] — full-precision logits
 *   1: quantized_logits [batch, seq, dim] or [batch, dim] — quantized logits
 *
 * Float arguments:
 *   0: temperature (default: 1.0) — softmax temperature; higher values produce
 *      softer distributions and emphasise broad output differences
 *
 * Outputs:
 *   0: kl_div [scalar] — mean KL divergence over all rows (batch * seq positions)
 *
 * Notes:
 * - Identical inputs produce KL = 0; divergent inputs produce KL &gt; 0.
 * - KL(P||Q) != KL(Q||P) in general (not symmetric).
 */
#if NOT_EXCLUDED(OP_kl_divergence_per_layer)
DECLARE_CUSTOM_OP(kl_divergence_per_layer, 2, 1, false, 1, 0);
#endif

/**
 * autoregressive_decode - Full autoregressive decode loop in C++
 *
 * Runs the complete autoregressive decode loop natively, eliminating
 * per-step Java↔C++ round-trips. Given a compiled NativeDynamicShapePlan,
 * prefill embeddings, embedding table, and configuration, executes:
 *   plan.execute → kv_scatter → token_sample → embed lookup → advance → repeat
 *
 * The plan must be compiled and frozen before calling this op. The op does
 * NOT compile plans — it only executes them.
 *
 * Input:
 *   0: prefillEmbeddings [1, seqLen, hidden] — merged embeddings for step 0
 *   1: embeddingTable [vocabSize, hidden] — for token→embedding lookup between steps
 *   2: inputIds [1, seqLen] INT64 — prompt token IDs for step 0
 *   3: attentionMask [1, 1, seqLen, maxKvLen] FLOAT — initial attention mask
 *   4: positionIds [1, seqLen] INT64 — initial position IDs
 *   5..5+2N-1: staticKvBuffers — N key + N value static KV cache tensors
 *
 * Integer arguments:
 *   0: maxNewTokens — maximum decode steps
 *   1: eosTokenId — end-of-sequence token
 *   2: numKvPairs — number of KV layer pairs (N)
 *   3: prefillSeqLen — length of the prefill sequence
 *   4...: additional stop token IDs (variable length)
 *
 * Float arguments:
 *   0: temperature (0.0 = greedy/argmax)
 *   1: topP nucleus threshold (0.0 = disabled)
 *   2: topK as float (cast to int internally, 0 = disabled)
 *
 * Output:
 *   0: generatedTokenIds [maxNewTokens] INT64 — produced token sequence
 *   1: tokenCount [1] INT64 scalar — actual number of tokens generated
 *   2: timingInfo [10] FLOAT — timing/speculative metrics; negative index 6 means repetition finish
 */
#if NOT_EXCLUDED(OP_autoregressive_decode)
// NATIVE_HOST_LOOP op: see DECLARE_CUSTOM_OP_NATIVE_HOST_LOOP in op_boilerplate.h.
DECLARE_CUSTOM_OP_NATIVE_HOST_LOOP(autoregressive_decode, 3, 3, false, 3, 5);
#endif

/**
 * fused_attention_projection - Fused attention output projection
 *
 * Fuses the attention output with its subsequent linear (O-projection) matmul:
 *   output = attention_output @ Wo + bias  (bias optional)
 *
 * The "fusion" value is at the graph level: the optimizer can eliminate the
 * intermediate variable between attention and projection, reducing memory peak.
 * On CUDA, MmulHelper routes to cuBLAS for the matmul, so no custom GEMM kernel
 * is needed.
 *
 * Input:
 *   0: attention_output — [batch, seq_len, num_heads, head_dim] or
 *                          [batch, seq_len, hidden_dim]
 *   1: Wo (output projection weight) — [hidden_dim, out_dim] or
 *                                       [num_heads * head_dim, out_dim]
 *   2: bias (optional) — [out_dim]
 *
 * Output:
 *   0: projected — [batch, seq_len, out_dim]
 */
#if NOT_EXCLUDED(OP_fused_attention_projection)
DECLARE_CUSTOM_OP(fused_attention_projection, 2, 1, false, 0, 0);
#endif

/**
 * lightning_attention - O(N) linear attention with per-head exponential decay
 * via intra/inter-chunk decomposition.
 *
 * Based on the algorithmic patterns from cuLA (inclusionAI/cuLA).
 * Reference: https://arxiv.org/abs/2405.17381 (Lightning Attention-2)
 *
 * The algorithm decomposes each chunk into:
 *   - Inter-chunk: O_inter = Q_i @ S_{i-1}           (recurrent state contribution)
 *   - Intra-chunk: A = tril(Q_i @ K_i^T) * decay_mask
 *                  O_intra = A @ V_i                  (local chunk attention)
 *   - State update: S_i = decay^C * S_{i-1} + K_i^T @ V_i
 *   - Combined:     O_i = O_inter + O_intra
 *
 * Input:
 *   0: query      [batch, seqLen, numHeads, headDim]
 *   1: key        [batch, seqLen, numHeads, headDim]
 *   2: value      [batch, seqLen, numHeads, headDim]
 *   3: decayRates [numHeads] float32 — per-head scalar decay rate
 *   4: state      [batch, numHeads, headDim, headDim] float32 — recurrent state (in-place)
 *
 * Int args:
 *   0: isCausal (0 or 1, default 1)
 *
 * Output:
 *   0: attention output [batch, seqLen, numHeads, headDim]
 */
#if NOT_EXCLUDED(OP_lightning_attention)
DECLARE_CUSTOM_OP(lightning_attention, 5, 1, false, 0, 1);
#endif

/**
 * linear_attention_decode - Single-token decode step for linear attention.
 *
 * Implements the recurrent form of linear attention:
 *   state_new = exp(-decay[h]) * state_old + k ⊗ v   (rank-1 outer-product update)
 *   output    = q @ state_new                          (matrix-vector product)
 *
 * query, key, value and output share one floating dtype; the state and the decay
 * rates keep their own floating dtypes. The arithmetic runs in the
 * DOUBLE_OR_FLOAT32 accumulator over all of them; a state element is rounded to
 * the state's dtype when stored, the output to its own.
 *
 * Input:
 *   0: query      [batch, 1, numHeads, headDimK]
 *   1: key        [batch, 1, numHeads, headDimK]
 *   2: value      [batch, 1, numHeads, headDimV]
 *   3: decayRates [numHeads] floating — per-head log-decay magnitude
 *   4: state      [batch, numHeads, headDimV, headDimK] floating — in-place update
 *
 * Output:
 *   0: output [batch, 1, numHeads, headDimV]
 */
#if NOT_EXCLUDED(OP_linear_attention_decode)
DECLARE_CUSTOM_OP(linear_attention_decode, 5, 1, false, 0, 0);
#endif

/**
 * cascade_attention - Chunked attention for long-context KV cache.
 *
 * Splits the KV cache into chunks, computes attention per chunk,
 * then merges results using log-sum-exp for numerical stability.
 * Enables attending over very long sequences without materializing
 * the full attention matrix at once.
 *
 * Input:
 *   0: query  [batch, heads, queryLen, headDim]
 *   1: key    [batch, heads, kvLen, headDim]
 *   2: value  [batch, heads, kvLen, headDim]
 *
 * Int args:
 *   0: chunkSize — KV chunk size (default: 512)
 *
 * Float args:
 *   0: scale; absent or 0 means 1/sqrt(headDim) (as two_way_cross_attention and the sibling attention ops)
 *
 * Output:
 *   0: attention output [batch, heads, queryLen, headDim]
 *
 * Empty inputs: the op owns its empty contract (EMPTY_EXECUTE). An empty KV cache (kvLen == 0) attends
 * to nothing, so every output row is written as zero (FULLY_WRITING); an empty query (a zero batch,
 * head, queryLen or headDim extent) has an empty output and nothing to write.
 */
#if NOT_EXCLUDED(OP_cascade_attention)
DECLARE_CUSTOM_OP_EMPTY_EXECUTE(cascade_attention, 3, 1, false, 0, 0);
#endif

/**
 * fused_mrope - Multimodal Rotary Position Embedding (M-RoPE)
 *
 * Applies RoPE with separate temporal/height/width position encodings
 * for multimodal models (Qwen3-VL, Qwen2.5-VL).
 *
 * Input:
 *   0: input tensor [batch, seq_len, num_heads, head_dim]
 *   1: position_t [batch, seq_len] - temporal positions
 *   2: position_h [batch, seq_len] - height positions
 *   3: position_w [batch, seq_len] - width positions
 *
 * Output:
 *   0: tensor with M-RoPE applied [batch, seq_len, num_heads, head_dim]
 *
 * Integer arguments:
 *   0: section_t - size of temporal frequency band
 *   1: section_h - size of height frequency band
 *   2: section_w - size of width frequency band
 *   3: interleaved (0 or 1, default 0)
 *
 * Float arguments:
 *   0: freq_base (default: 10000.0)
 */
#if NOT_EXCLUDED(OP_fused_mrope)
DECLARE_CUSTOM_OP(fused_mrope, 4, 1, false, 0, 0);
#endif

/**
 * vision_embedding_merge - Scatter vision embeddings into text embeddings at target token positions.
 *
 * Replaces positions in text embeddings where tokenIds == targetTokenId with sequential
 * vision embeddings. Runs entirely on device (no host round-trips on CUDA).
 *
 * Input:
 *   0: textEmbeddings  [batch, seqLen, hiddenDim] - text token embeddings
 *   1: visionEmbeddings [batch, visionTokens, hiddenDim] - vision token embeddings
 *   2: tokenIds [batch, seqLen] - token ID array (INT32 or INT64)
 *
 * Output:
 *   0: merged embeddings [batch, seqLen, hiddenDim] - text with vision scattered in
 *
 * Integer arguments:
 *   0: targetTokenId - the token ID to replace with vision embeddings
 */
#if NOT_EXCLUDED(OP_vision_embedding_merge)
DECLARE_CUSTOM_OP(vision_embedding_merge, 3, 1, false, 0, 1);
#endif

/**
 * ggml_qmatmul — Runtime quantized matmul against GGML-packed weights.
 *
 * Performs: out[m,n] = sum_k A[m,k] * dequant(W[n,k])
 * directly on packed GGML quantized weight bytes, avoiding import-time
 * dequantization. Each product is formed and summed in the DOUBLE_OR_FLOAT32
 * accumulator of the activation and output storages (DOUBLE when either is
 * DOUBLE, FLOAT32 otherwise) and the sum converts once into the output type.
 *
 * Inputs:
 *   0: activations    [M,K] or [B,S,K]  FLOAT32, HALF, BFLOAT16 or DOUBLE
 *   1: packedWeights  [N*(K/blockSize)*bytesPerBlock]  INT8 raw GGML block bytes
 *
 * Integer args:
 *   0: ggmlType    — GgmlQuantType enum (4=Q8_0, 8=Q4_K, 10=Q6_K)
 *   1: N           — number of weight rows (output columns)
 *   2: K           — inner dimension
 *   3: outputDtype — a GgmlDequantOutputType code
 *                    (0=FLOAT32, 1=HALF, 2=BFLOAT16, 3=DOUBLE)
 *
 * Output:
 *   0: [M,N] or [B,S,N] in the type outputDtype names
 */
#if NOT_EXCLUDED(OP_ggml_qmatmul)
DECLARE_CUSTOM_OP(ggml_qmatmul, 2, 1, false, 0, 4);
#endif

/**
 * ggml_qmatmul_bp — Gradient of ggml_qmatmul w.r.t. activations.
 *
 * Packed weight is frozen; only the activation gradient is produced.
 * dA = gradOut @ dequant(W)   (no transpose needed; W stored [N,K])
 *
 * Inputs:
 *   0: activations    [M,K] or [B,S,K]  (shape/dtype reference only)
 *   1: packedWeights  INT8 rank-1
 *   2: gradOut        [M,N] or [B,S,N]
 *
 * Integer args:
 *   0: quantType   (4=Q8_0, 8=Q4_K, 10=Q6_K)
 *   1: N           (weight rows / output columns)
 *   2: K           (inner dimension)
 *
 * Output:
 *   0: gradActivations  same shape as activations; FLOAT32, or DOUBLE when
 *                       activations or gradOut are DOUBLE
 */
#if NOT_EXCLUDED(OP_ggml_qmatmul_bp)
DECLARE_CUSTOM_OP(ggml_qmatmul_bp, 3, 1, false, 0, 3);
#endif

/**
 * ggml_qmatmul_lora — Fused quantized base matmul + LoRA delta.
 *
 * out = ggml_qmatmul(A, W) + scaling * ((A @ loraAᵀ) @ loraBᵀ)
 *
 * Inputs:
 *   0: activations   [M,K] or [B,S,K]  FLOAT32, HALF, BFLOAT16 or DOUBLE
 *   1: packedWeights INT8 rank-1
 *   2: loraA         [rank, K]   trainable
 *   3: loraB         [N, rank]   trainable
 *
 * Float args:
 *   0: scaling
 *
 * Integer args:
 *   0: quantType   (4=Q8_0, 8=Q4_K, 10=Q6_K)
 *   1: N
 *   2: K
 *   3: outputDtype — a GgmlDequantOutputType code
 *                    (0=FLOAT32, 1=HALF, 2=BFLOAT16, 3=DOUBLE)
 *
 * Output:
 *   0: [M,N] or [B,S,N] in the type outputDtype names; the LoRA delta is
 *      stored in the activations' dtype and added into it
 */
#if NOT_EXCLUDED(OP_ggml_qmatmul_lora)
DECLARE_CUSTOM_OP(ggml_qmatmul_lora, 4, 1, false, 1, 4);
#endif

/**
 * ggml_qmatmul_lora_bp — Backward for ggml_qmatmul_lora.
 *
 * Inputs:
 *   0: activations   [M,K] or [B,S,K]
 *   1: packedWeights INT8 frozen
 *   2: loraA         [rank, K]
 *   3: loraB         [N, rank]
 *   4: gradOut       [M,N] or [B,S,N]
 *
 * Float args:
 *   0: scaling
 *
 * Integer args:
 *   0: quantType
 *   1: N
 *   2: K
 *
 * Outputs (3):
 *   0: dActivations  same shape as activations
 *   1: dLoraA        [rank, K]
 *   2: dLoraB        [N, rank]
 */
#if NOT_EXCLUDED(OP_ggml_qmatmul_lora_bp)
DECLARE_CUSTOM_OP(ggml_qmatmul_lora_bp, 5, 3, false, 1, 3);
#endif

/**
 * multi_lora_matmul_bp — Backward for multi_lora_matmul.
 *
 * Inputs (6):
 *   0: input          [batch, in_features]
 *   1: baseWeight     [in_features, out_features]  (frozen)
 *   2: loraAWeights   [num_adapters, in_features, rank]
 *   3: loraBWeights   [num_adapters, rank, out_features]
 *   4: adapterIds     [batch]  INT32/INT64
 *   5: gradOut        [batch, out_features]
 *
 * Float args:
 *   0: alpha (LoRA scaling, default 1.0)
 *
 * Outputs (3):
 *   0: dInput         [batch, in_features]
 *   1: dLoraAWeights  [num_adapters, in_features, rank]
 *   2: dLoraBWeights  [num_adapters, rank, out_features]
 */
#if NOT_EXCLUDED(OP_multi_lora_matmul_bp)
DECLARE_CUSTOM_OP(multi_lora_matmul_bp, 6, 3, false, 0, 0);
#endif

// ───────────────────────────────────────────────────────────────────────────
// llama.cpp-compat op-name surface (native adapters replacing the removed
// platform/llamacpp helpers; see also DECLARE_SYN registrations for
// get_rows, get_rows-style pure renames). Implementations: generic/nn/llm_compat_ops.cpp
// ───────────────────────────────────────────────────────────────────────────

/**
 * scale — multiply a tensor by a scalar.
 * Input 0: x. T arg 0: scale (default 1.0). Output 0: x * scale.
 */
#if NOT_EXCLUDED(OP_scale)
DECLARE_CUSTOM_OP(scale, 1, 1, false, -2, 0);
#endif

/**
 * add_inplace — accumulator addition: output = accumulator + input.
 * Inputs: 0 accumulator, 1 input (same shape). Output 0 may alias input 0.
 */
#if NOT_EXCLUDED(OP_add_inplace)
DECLARE_CUSTOM_OP(add_inplace, 2, 1, true, 0, 0);
#endif

/**
 * get_rows_bp — backward of get_rows/gather(axis=0): scatter-add rows of the
 * gradient back into a zeroed [numRows, D] table.
 * Inputs: 0 gradOutput [N, D], 1 indices [N] (int).
 * I arg 0: numRows (required — not derivable from the inputs).
 * Output 0: gradWeights [numRows, D].
 */
#if NOT_EXCLUDED(OP_get_rows_bp)
DECLARE_CUSTOM_OP(get_rows_bp, 2, 1, false, 0, 1);
#endif

/**
 * paged_attention — llama.cpp-compat wrapper over paged_attention_forward.
 * Inputs: 0 query [B,1,H,Dh], 1 keyBlockPool, 2 valueBlockPool,
 *         3 pageTables [B,maxBlocks] int32, 4 contextLens [B] int32.
 * I arg 0: blockSize (default = keyBlockPool.sizeAt(1)); head counts and
 * headDim derive from the input shapes. T arg 0: scale (0 = auto).
 * Output 0: [B,1,H,Dh].
 */
#if NOT_EXCLUDED(OP_paged_attention)
DECLARE_CUSTOM_OP(paged_attention, 5, 1, false, -2, -2);
#endif

/**
 * moe_expert_ffn — apply routed experts given precomputed routing.
 * output[t] = sum_k routingWeights[t,k] * (input[t] @ expertWeights[expertIndices[t,k]])
 * Inputs: 0 input [T,H], 1 expertWeights [E,H,D], 2 routingWeights [T,K],
 *         3 expertIndices [T,K] (int). I arg 0: numExperts (default E).
 * Output 0: [T,D]. Computed via a dense-over-experts contraction
 * (routing matrix ⊗ input, tensordot with the expert bank) — correct for all
 * inputs; K-sparsity is honored mathematically, not exploited for speed.
 */
#if NOT_EXCLUDED(OP_moe_expert_ffn)
DECLARE_CUSTOM_OP(moe_expert_ffn, 4, 1, false, 0, -2);
#endif

/**
 * moe_topk_sigmoid — fused sigmoid top-K MoE router.
 * Inputs: 0 gatingLogits [..., E], optional 1 expertBias [E].
 * Outputs: 0 expertScores [..., topK], 1 expertIndices [..., topK] (INT32).
 * I args: 0=topK, 1=renormalize (0/1, default 1), 2=biasMode (0=legacy sigmoid(logit+bias),
 *         1=score-space select sigmoid(logit)+bias with unbiased weights,
 *         2=logit-space select logit+bias with unbiased weights).
 * T args: 0=routingScale (default 1.0), 1=normEps (default 0.0).
 */
#if NOT_EXCLUDED(OP_moe_topk_sigmoid)
DECLARE_CUSTOM_OP(moe_topk_sigmoid, 1, 2, false, -2, -2);
#endif

/**
 * moe_indexed_ffn — sparse indexed / token-grouped routed MoE FFN with native packed MXFP4 or dense weights.
 * Computes output[t] = sum_{k=0}^{K-1} topkWeights[t,k] * (act(x[t] @ W_up[e]^T) @ W_down[e]^T), e = topkIdx[t,k].
 * Inputs: 0 x [..., D_in], 1 wUp [E, H_exp, D_in (dense) or D_in/2 (UINT8 MXFP4)],
 *         2 wDown [E, D_in, H_exp (dense) or H_exp/2 (UINT8 MXFP4)],
 *         3 topkIdx [..., K] (INT32/INT64), 4 topkWeights [..., K],
 *         optional 5 wUpScale [E, H_exp, D_in/32] (UINT8 UE8M0),
 *         optional 6 wDownScale [E, D_in, H_exp/32] (UINT8 UE8M0).
 * Output: 0 [..., D_in].
 * I args: 0=actKind (0=clampedSqRelu, 1=sqRelu, 2=silu), 1=floatOutput (0/1, default 0).
 * T args: 0=clampScale (default 0.0).
 */
#if NOT_EXCLUDED(OP_moe_indexed_ffn)
DECLARE_CUSTOM_OP(moe_indexed_ffn, 5, 1, false, -2, -2);
#endif

#if NOT_EXCLUDED(OP_moe_stream_ffn)
DECLARE_CUSTOM_OP(moe_stream_ffn, 3, 1, false, -2, 2);
#endif

/**
 * clamped_squared_relu — fused relu(clamp * tanh(x / clamp))^2 elementwise activation.
 * Input: 0 x (floating, any rank). Output: 0 (same shape & dtype as x).
 * T arg 0: clampScale (default 16.0; <= 0 reduces to relu(x)^2).
 */
#if NOT_EXCLUDED(OP_clamped_squared_relu)
DECLARE_CUSTOM_OP(clamped_squared_relu, 1, 1, true, -2, 0);
#endif

/**
 * wide_stream_read_rms_norm — fused N-stream wide-residual weighted read + RMSNorm.
 * Inputs: 0 streams [..., S, H], 1 readW [S], 2 normW [H].
 * Output: 0 [..., H] with dtype from iArg 0 (0=same as streams, 1=FLOAT32, 2=HALF, 3=BFLOAT16).
 * T arg 0: eps (default 1e-5).
 */
#if NOT_EXCLUDED(OP_wide_stream_read_rms_norm)
DECLARE_CUSTOM_OP(wide_stream_read_rms_norm, 3, 1, false, -2, -2);
#endif

/**
 * wide_stream_mix_write — fused N-stream wide-residual channel mix + update write.
 * Computes out[..., s_out, h] = sum_{s_in} mixW[s_out, s_in] * streams[..., s_in, h] + writeW[s_out] * update[..., h].
 * Inputs: 0 streams [..., S, H], 1 mixW [S, S], 2 writeW [S], 3 update [..., H].
 * Output: 0 [..., S, H] (same dtype as streams).
 */
#if NOT_EXCLUDED(OP_wide_stream_mix_write)
DECLARE_CUSTOM_OP(wide_stream_mix_write, 4, 1, false, 0, 0);
#endif

/**
 * dsa_lightning_indexer — fused QSA key cache update + DSA Lightning Indexer ReLU(Q@K^T)*w + causal top-K mask.
 * Inputs: 0 idxQ [B, Tq, H_idx, D_idx], 1 idxK [B, Tq, D_idx], 2 idxW [B, Tq, H_idx],
 *         3 pastQsaKCache [B, Tk, D_idx], 4 causalMask [1 or B, 1, Tq, Tk], 5 cachePosition [] (INT32/INT64 scalar).
 * Outputs: 0 qsaKCacheOut [B, Tk, D_idx], 1 effectiveMask [B, 1, Tq, Tk] (FLOAT32).
 * I arg 0: topK (<=0 passes causalMask through). T arg 0: wScale (default 1.0), T arg 1: maskFill (default -1e9).
 */
#if NOT_EXCLUDED(OP_dsa_lightning_indexer)
DECLARE_CUSTOM_OP(dsa_lightning_indexer, 6, 2, false, -2, -2);
#endif

/**
 * qsa_block_indexer — fused Qwen4 QSA compressed-key block indexer (raw K-cache update +
 * active-prefix block mean pooling + optional RMSNorm + group-start RoPE + ReLU(Q@K_pooled^T)/sqrt(D) +
 * exact causal top-K block selection + direct token-level mask expansion with unfinished tail).
 * Inputs: 0 idxQ [B, Tq, H_idx, D_idx], 1 kRaw [B, Tq, D_idx], 2 kNormWeight [D_idx or 1],
 *         3 pastQsaKCache [B, Tk, D_idx], 4 causalMask [1 or B, 1, Tq, Tk],
 *         5 cachePosition [] (INT32/INT64), 6 positionOffset [] (INT32/INT64).
 * Outputs: 0 qsaKCacheOut ([B, Tk, D_idx] or [1] when inPlaceCache=1), 1 effectiveMask [B, 1, Tq, Tk] (FLOAT32).
 * I args: 0 topKBlocks, 1 inPlaceCache (0|1), 2 compressRatio (>=1), 3 ropeType (0=NEOX,1=NORM,-1=off),
 *         4 rotaryDim, 5 hasKNorm (0|1).
 * T args: 0 scale (1/sqrt(D_idx)), 1 maskFill (-1e9), 2 ropeFreqBase, 3 normEps.
 */
#if NOT_EXCLUDED(OP_qsa_block_indexer)
DECLARE_CUSTOM_OP(qsa_block_indexer, 7, 2, false, -2, -2);
#endif

/**
 * gdp_prepare_inputs - Fused NemoChonk Gated Delta Product (GDP) pre-recurrence preparation
 *
 * Slices causalConv1d output [B, L, H*D_k + r*H*D_k + r*H*D_v], L2-normalizes Q and K,
 * computes beta = sigmoid(betaLin) and g = clamp(softplus(alphaLin + dtBias) * ssmA, decayMin, 0),
 * and expands to flattened Householder step layout [B, L*r, H, ...] in a single kernel.
 *
 * Inputs: 0 convOut [B, L, channels], 1 betaLin [B, L, r*H], 2 alphaLin [B, L, H],
 *         3 dtBias [H], 4 ssmA [H].
 * Outputs: 0 qFlat [B, L*r, H, D_k], 1 kFlat [B, L*r, H, D_k], 2 vFlat [B, L*r, H, D_v],
 *          3 betaFlat [B, L*r, H], 4 gFlat [B, L*r, H] (all FLOAT32).
 * I args: 0 H, 1 D_k, 2 D_v, 3 r (numHouseholder).
 * T args: 0 l2Eps (default 1e-6), 1 ssmDecayMin (<0 enables clamp to [decayMin, 0], default 0).
 */
#if NOT_EXCLUDED(OP_gdp_prepare_inputs)
DECLARE_CUSTOM_OP(gdp_prepare_inputs, 5, 5, false, -2, -2);
#endif

/**
 * gdp_gated_rms_norm - Fused NemoChonk GDP post-recurrence step-(r-1) extract + norm_before_gate=false
 *                      gated RMSNorm + per-channel ssm_norm scale + output cast (+ NVFP4 amax).
 *
 * Inputs: 0 gdrOut [B, L*r, H, D_v], 1 gateLin [B, L, H*D_v], 2 ssmNormW [H*D_v].
 * Output: 0 out [B, L, H*D_v] in outDtype (0=gateLin dtype, 1=HALF, 2=BFLOAT16, 3=FLOAT32).
 * I args: 0 r (numHouseholder, default 1), 1 outDtypeCode (default 0).
 * T args: 0 eps (default 1e-5).
 */
#if NOT_EXCLUDED(OP_gdp_gated_rms_norm)
DECLARE_CUSTOM_OP(gdp_gated_rms_norm, 3, 1, false, -2, -2);
#endif

/**
 * grouped_rms_norm - Fused per-stream grouped RMSNorm over [..., hc * D] with per-stream weight [hc * D].
 * Normalizes each contiguous D-element slice in FP32 and scales by weight[s*D + d], writing in outDtype.
 * Inputs: 0 x [..., hc * D], 1 weight (hc * D elements).
 * Output: 0 out [..., hc * D] in outDtype (iArg 1: 0=x dtype, 1=FLOAT32, 2=HALF, 3=BFLOAT16).
 * I args: 0 hc (>= 1), 1 outDtypeCode (default 0).
 * T args: 0 eps (default 1e-5).
 */
#if NOT_EXCLUDED(OP_grouped_rms_norm)
DECLARE_CUSTOM_OP(grouped_rms_norm, 2, 1, false, -2, -2);
#endif

/**
 * hc_gated_mean - Fused Qwen4 Gated Hyper-Connections sigmoid-gated stream mean.
 * Computes out[..., d] = (1 / hc) * sum_{s=0..hc-1} xn[..., s*D + d] * sigmoid(gate[..., s*D + d]) in FP32.
 * Inputs: 0 xn [..., hc * D], 1 gate [..., hc * D].
 * Output: 0 out [..., D] in outDtype (iArg 1: 0=xn dtype, 1=FLOAT32, 2=HALF, 3=BFLOAT16).
 * I args: 0 hc (>= 1), 1 outDtypeCode (default 0).
 */
#if NOT_EXCLUDED(OP_hc_gated_mean)
DECLARE_CUSTOM_OP(hc_gated_mean, 2, 1, false, 0, -2);
#endif

/**
 * hc_combine - Fused Qwen4 Gated Hyper-Connections residual stream combine.
 * Computes out[..., s*D + d] = residual[..., s*D + d] + w_s * blockOut[..., d] in FP32,
 * where w_s = 2 * sigmoid(inject[..., s]) when optional input 2 (inject [..., hc]) is present, else 1.
 * Inputs: 0 residual [..., hc * D], 1 blockOut [..., D], optional 2 inject [..., hc].
 * Output: 0 out [..., hc * D] in outDtype (iArg 1: 0=residual dtype, 1=FLOAT32, 2=HALF, 3=BFLOAT16).
 * I args: 0 hc (>= 1), 1 outDtypeCode (default 0).
 */
#if NOT_EXCLUDED(OP_hc_combine)
DECLARE_CUSTOM_OP(hc_combine, 2, 1, false, 0, -2);
#endif

/**
 * dflash_grouped_conv - DFlash2 grouped dynamic depthwise K-tap causal convolution across a block.
 * Computes out[b, s, d] = sum_{t=0..taps-1, t <= (s % blockSize)} (base[t, d] + delta[b, s, t, d / groupSize]) * x[b, s - t, d]
 * in FP32 accumulation and writes [B, S, D] in x's dtype.
 * Inputs: 0 x [B, S, D], 1 delta [B, S, taps, numGroups], 2 base [taps, D].
 * Output: 0 out [B, S, D].
 * I args: 0 blockSize (> 0), 1 groupSize (> 0), 2 taps (> 0).
 */
#if NOT_EXCLUDED(OP_dflash_grouped_conv)
DECLARE_CUSTOM_OP(dflash_grouped_conv, 3, 1, false, 0, 3);
#endif

/**
 * dflash_candidate_select - DFlash2 fused top-K unary candidate extraction + rank-R greedy lattice walk,
 * with optional MoHP token-1 MTP fusion and optional draft vocabulary shortlist mapping.
 * Inputs:
 *   0 logits          [B, E, V_logits] FLOAT32/HALF/BFLOAT16
 *   1 projHidden      [B, E, R]        FLOAT32/HALF/BFLOAT16
 *   2 predCodebook    [V_full, R]      FLOAT32/HALF/BFLOAT16
 *   3 succCodebook    [V_full, R]      FLOAT32/HALF/BFLOAT16
 *   4 anchorIds       [B]              INT64 (or INT32)
 *   5/6 (optional) mtpLogits [B, 1, V_mtp] or [B, V_mtp] (float) — MTP logits for MoHP token-1 fusion
 *   5/6 (optional) vocabShortlist [V_logits] (INT64/INT32) — maps shortlist col s -> full vocab ID
 * Output:
 *   0 selectedIds     [B, E]           INT64 (full vocab token IDs)
 * I args: 0 topK (> 0, e.g. 16), 1 (optional) mtpExtraCandidates (default 2).
 * T args (optional): 0 outputMultiplier (default 1.0), 1 softcap (default 0.0),
 *                    2 mtpWeight (default 0.0 = off), 3 mohpSharpness (default 1.0).
 */
#if NOT_EXCLUDED(OP_dflash_candidate_select)
DECLARE_CUSTOM_OP(dflash_candidate_select, 5, 1, false, -2, 1);
#endif

/**
 * casper_lm_head - CASPEeR two-stage calibrated 2-bit LM-head pre-screening + exact sparse rescoring.
 * Screens all V vocab rows using a Lloyd-Max 2-bit copy with per-row shrinkage rescue, selects up to
 * `capacity` candidates per activation row, and rescores only those candidates against exactWeights
 * (dense [V, K] when exactQuantType == -1, or GGML-packed 1D INT8 when exactQuantType >= 0).
 * Falls back transparently to exact full projection on overflow or when M > maxScreenRows.
 * Inputs:
 *   0 activations   [M, K] or [B, S, K]  FLOAT32/HALF/BFLOAT16
 *   1 exactWeights  [V, K] (float) or 1D INT8 (GGML packed)
 *   2 packed2Bit    1D INT8/UINT8 [V * (K / 4)] (4 2-bit codes per byte)
 *   3 groupMeta     [V, K / groupSize, 2] FLOAT32/HALF/BFLOAT16 (scale*raise, zero*raise)
 *   4 (optional) rowBounds [V] FLOAT32/HALF/BFLOAT16 (calibrated per-token upper-bound shift)
 * Output:
 *   0 logits        [M, V] or [B, S, V]
 * I args: 0 exactQuantType (-1 dense or GGML quantType 0..22), 1 V, 2 K, 3 groupSize (64|128),
 *         4 capacity (1..8192), 5 (optional) outputDtype (-1 = activations dtype, else 0..3),
 *         6 (optional) maxScreenRows (default 32).
 * T args (optional): 0 margin (default 0.0).
 */
#if NOT_EXCLUDED(OP_casper_lm_head)
DECLARE_CUSTOM_OP(casper_lm_head, 4, 1, false, -2, 5);
#endif

// ── GLU-family gated activations: out = act(x[...,:D/2]) * x[...,D/2:] ──
// (implementations in generic/nn/llm_composed_ops.cpp)
#if NOT_EXCLUDED(OP_swiglu)
DECLARE_CUSTOM_OP(swiglu, 1, 1, false, 0, 0);  // SiLU gate
#endif
#if NOT_EXCLUDED(OP_geglu)
DECLARE_CUSTOM_OP(geglu, 1, 1, false, 0, 0);  // tanh-GELU gate
#endif
#if NOT_EXCLUDED(OP_reglu)
DECLARE_CUSTOM_OP(reglu, 1, 1, false, 0, 0);  // ReLU gate
#endif

/**
 * win_part — Swin window partition. Input [N,H,W,C] (NHWC), I arg 0 = windowSize
 * w (H,W must be divisible by w). Output [N*(H/w)*(W/w), w, w, C].
 */
#if NOT_EXCLUDED(OP_win_part)
DECLARE_CUSTOM_OP(win_part, 1, 1, false, 0, 1);
#endif

/**
 * win_unpart — inverse of win_part. Input [numWin, w, w, C], I args: 0=windowSize,
 * 1=H, 2=W. Output [N, H, W, C] with N = numWin / ((H/w)*(W/w)).
 */
#if NOT_EXCLUDED(OP_win_unpart)
DECLARE_CUSTOM_OP(win_unpart, 1, 1, false, 0, 3);
#endif

/**
 * timestep_embedding — DDPM diffusion timestep embedding. Input timesteps [T],
 * I args: 0=dim (default 128), 1=maxPeriod (default 10000). Output [T, dim] =
 * concat(cos(args), sin(args)); trailing zero column when dim is odd.
 */
#if NOT_EXCLUDED(OP_timestep_embedding)
DECLARE_CUSTOM_OP(timestep_embedding, 1, 1, false, 0, -2);
#endif

/**
 * sinusoidal_position_encoding — transformer sinusoidal PE (sin||cos half-split,
 * base 10000). Input positions [T], I arg 0 = embedDim (required). Output [T, embedDim].
 */
#if NOT_EXCLUDED(OP_sinusoidal_position_encoding)
DECLARE_CUSTOM_OP(sinusoidal_position_encoding, 1, 1, false, 0, -2);
#endif

// ── normalization / MoE / attention compat ops (generic/nn/llm_norm_moe_ops.cpp) ──

/**
 * group_norm — GroupNorm over (C/G channels + spatial) per (N, group), no affine.
 * Input [N, C, *spatial] (rank 2-4). I arg 0 = numGroups (default 32,
 * must divide C). T arg 0 = eps (default 1e-5). Output = same shape.
 */
#if NOT_EXCLUDED(OP_group_norm)
DECLARE_CUSTOM_OP(group_norm, 1, 1, false, 0, 0);
#endif

/**
 * l2_normalize — x / sqrt(sum(x^2) + eps) along the last dim.
 * Input [*], T arg 0 = eps (default 1e-12). Output = same shape.
 */
#if NOT_EXCLUDED(OP_l2_normalize)
DECLARE_CUSTOM_OP(l2_normalize, 1, 1, false, 0, 0);
#endif

/**
 * load_balance_loss — Switch-Transformer MoE aux loss:
 *   E * sum_e( mean_batch(probs[:,e]) * mean_batch(mask[:,e]) ).
 * Inputs: 0 routingProbs [B,E], 1 expertMask [B,E]. Output [1].
 */
#if NOT_EXCLUDED(OP_load_balance_loss)
DECLARE_CUSTOM_OP(load_balance_loss, 2, 1, false, 0, 0);
#endif

/**
 * sparse_mul_mat — per-token expert matmul:
 *   out[t,d] = sum_h input[t,h] * sparseWeights[indices[t], h, d].
 * Inputs: 0 input [T,H], 1 sparseWeights [E,H,D], 2 indices [T] (int).
 * Output [T,D].
 */
#if NOT_EXCLUDED(OP_sparse_mul_mat)
DECLARE_CUSTOM_OP(sparse_mul_mat, 3, 1, false, 0, 0);
#endif

/**
 * kv_cache_attention — non-causal scaled dot-product attention over a KV cache;
 * thin adapter over grouped_query_attention. Inputs: 0 query [B,S,H,Dh],
 * 1 keyCache, 2 valueCache. T arg 0 = scale (0 = auto). Output = query shape.
 */
#if NOT_EXCLUDED(OP_kv_cache_attention)
DECLARE_CUSTOM_OP(kv_cache_attention, 3, 1, false, -2, -2);
#endif

/**
 * quantize_q4_0 / quantize_q8_0 — pack a float tensor into raw GGML block bytes
 * (the exact inverse of ggml_dequantize; Q4_0 uses this codebase's adjacent-pair
 * nibble packing). Input [*] float, element count must be a multiple of 32.
 * Output: flat UINT8 [numBlocks * blockBytes] (Q4_0: 18B, Q8_0: 34B per 32 elems).
 * Implementations: generic/nn/ggml_quantize_ops.cpp + helpers/{cpu,cuda}/ggml_quantize.
 */
#if NOT_EXCLUDED(OP_quantize_q4_0)
DECLARE_CUSTOM_OP(quantize_q4_0, 1, 1, false, 0, 0);
#endif
#if NOT_EXCLUDED(OP_quantize_q8_0)
DECLARE_CUSTOM_OP(quantize_q8_0, 1, 1, false, 0, 0);
#endif

/**
 * ssm_conv — Mamba depthwise causal 1D conv; adapter over causal_conv1d
 * (standard [B,L,D] / [D,K] layout). Inputs: 0 input [B,L,D], 1 conv [D,K].
 * Output [B,L,D].
 */
#if NOT_EXCLUDED(OP_ssm_conv)
DECLARE_CUSTOM_OP(ssm_conv, 2, 1, false, 0, 0);
#endif

/**
 * ssm_scan — Mamba selective scan with inline ZOH discretization, delegating to
 * selective_scan. Inputs: 0 x [B,L,dim], 1 dt [B,L,state], 2 A [B,L,state]
 * (continuous), 3 B [B,L,state], 4 C [B,L,state], 5 s [B,dim,state] init state
 * (optional). Output y [B,L,dim].
 */
#if NOT_EXCLUDED(OP_ssm_scan)
DECLARE_CUSTOM_OP(ssm_scan, 5, 1, false, 0, 0);
#endif

/**
 * rwkv_wkv6 — RWKV-6 WKV recurrence. Inputs: 0 k, 1 v, 2 r, 4-D [B,T,H,S];
 * 3 tf [H,S] (time-first); 4 td [B,T,H,S] (time-decay); 5 state [B,H,S,S]
 * (mandatory). Outputs: 0 y [B,T,H,S], 1 stateOut [B,H,S,S] (the final state
 * after the whole sequence). Standard RWKV6 WKV (helpers/{cpu,cuda}/rwkv_wkv).
 */
#if NOT_EXCLUDED(OP_rwkv_wkv6)
DECLARE_CUSTOM_OP(rwkv_wkv6, 6, 2, false, 0, 0);
#endif

/**
 * rwkv_wkv7 — RWKV-7 WKV (generalized delta rule). Inputs: 0 r, 1 w, 2 k, 3 v,
 * 4 a, 5 b, all [B,T,H,S]; 6 state [B,H,S,S] (mandatory). Outputs: 0 y
 * [B,T,H,S], 1 stateOut [B,H,S,S].
 */
#if NOT_EXCLUDED(OP_rwkv_wkv7)
DECLARE_CUSTOM_OP(rwkv_wkv7, 7, 2, false, 0, 0);
#endif

/**
 * gated_linear_attn — Gated Linear Attention. Inputs: 0 q, 1 k, 2 v [B,T,H,S];
 * 3 gate [B,T,H,S] (optional; absent → no decay). T arg 0 = scale
 * (default 1/sqrt(S)). Starts from zero state. Output [B,T,H,S].
 */
#if NOT_EXCLUDED(OP_gated_linear_attn)
DECLARE_CUSTOM_OP(gated_linear_attn, 3, 1, false, -2, 0);
#endif

/**
 * dynamic_quantize_linear — ONNX DynamicQuantizeLinear (1 input -> 3 outputs:
 * y [UINT8], y_scale [scalar FP], y_zero_point [scalar UINT8]).
 */
#if NOT_EXCLUDED(OP_dynamic_quantize_linear)
DECLARE_CUSTOM_OP(dynamic_quantize_linear, 1, 3, false, 0, 0);
#endif

/**
 * matmul_integer — ONNX MatMulInteger with optional fused FP32 dequantize + bias epilogue.
 * Inputs: 0 A [UINT8/INT8], 1 B [INT8/UINT8], optional 2 a_zp, 3 b_zp,
 *         optional fused epilogue 4 a_scale, 5 b_scale, 6 bias.
 */
#if NOT_EXCLUDED(OP_matmul_integer)
DECLARE_CUSTOM_OP(matmul_integer, 2, 1, false, 0, 0);
#endif

/**
 * conv_integer — ONNX ConvInteger (1D NCW / 2D NCHW, ONNX OIHW/OIW weights)
 * with optional fused FP32 dequantize + bias epilogue.
 * Inputs: 0 X [UINT8/INT8], 1 W [INT8/UINT8], optional 2 x_zp, 3 w_zp,
 *         optional fused epilogue 4 x_scale, 5 w_scale, 6 bias.
 */
#if NOT_EXCLUDED(OP_conv_integer)
DECLARE_CUSTOM_OP(conv_integer, 2, 1, false, 0, 5);
#endif

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HEADERS_LLM_H
