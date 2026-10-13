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

#ifndef LIBND4J_OP_CATEGORY_TABLE_H
#define LIBND4J_OP_CATEGORY_TABLE_H

#include <config.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <system/common.h>
#include <graph/DspDiagnostics.h>

namespace sd {
namespace graph {

/**
 * Classification of how a libnd4j op maps to GPU IR (shared by Triton and NVRTC paths).
 */
enum class TritonOpCategory {
  BINARY_ELEMENTWISE,     // add, subtract, multiply, divide, minimum, maximum
  UNARY_ELEMENTWISE,      // relu, sigmoid, tanh, exp, log, sqrt, etc.
  COMPARISON,             // greater, less, equals, etc. -> per-element bool
  LOGICAL,                // boolean_and, boolean_or, etc. -> per-element bool
  TERNARY,                // Where, select -> 3-input per-element
  IDENTITY,               // identity, assign -> SSA value forwarding
  MATMUL,                 // matmul, batched_gemm -> tt.dot (2D tiled kernel)
  REDUCTION,              // reduce_sum, reduce_max, etc. -> tree reduction
  NORMALIZATION,          // softmax, layer_norm -> multi-op fused pattern
  CAST,                   // type cast -> arith cast ops
  FUSED_ATTENTION,        // onnx_multi_head_attention -> Flash Attention kernel
  SHAPE_MANIPULATION,     // reshape, permute, expand_dims, squeeze, flatten -> view/stride ops
  DATA_MOVEMENT,          // gather, concat, split, stack, slice, tile, scatter -> data copy
  CONSTANT_GENERATION,    // shape_of, create, set_scalar, ones_as, zeros_like, range -> constant fill
  CONVOLUTION,            // conv2d, conv3dnew -> spatial convolution kernel
  ROPE,                   // rope, fused_rope -> rotary position embedding
  FUSED_LLM,              // fused_rms_norm_swiglu, fused_bias_dropout_residual -> mega-fused LLM kernels
  UNSUPPORTED             // cannot be mapped
};

/**
 * Lightweight op-name -> category mapping.
 * Does NOT depend on MLIR/Triton -- usable from both NVRTC and Triton paths.
 *
 * Keys are matched exactly against NativeSlot::ident.opName, the FlatNode op
 * name: a declared custom-op name, one of its DECLARE_SYN spellings, or a
 * legacy op's Java opName. Every key is one of those spellings. A spelling
 * that is none of them can never reach a slot, so it has no row (no CamelCase
 * or case-folded variants: lookup is case-sensitive and a variant would only
 * hide a mismatch between this table and the emitters).
 *
 * Not here on purpose:
 *  - "Equals"/"NotEquals" (and "GreaterOrEquals", ...) are the DECLARE_SYNs of
 *    the BOOLEAN_OPs eq_scalar/neq_scalar/...: they test element 0 and return a
 *    status, not a per-element comparison, so they are not COMPARISON ops.
 *  - "clamp", "clip_by_value": not libnd4j op names; clipping is clipbyvalue
 *    and its synonym ClipByValue (also the legacy TRANSFORM_SAME op 19).
 */
inline const std::unordered_map<std::string, TritonOpCategory>& getOpCategoryTable() {
  // -fno-threadsafe-statics (CompilerFlags.cmake): a function-local static with a
  // dynamic initializer is not thread-safe, so build the table under call_once.
  static std::once_flag once;
  static std::unordered_map<std::string, TritonOpCategory>* table = nullptr;
  std::call_once(once, [] {
    table = new std::unordered_map<std::string, TritonOpCategory>{
    // ── Binary element-wise ──
    {"add",               TritonOpCategory::BINARY_ELEMENTWISE},
    {"subtract",          TritonOpCategory::BINARY_ELEMENTWISE},
    {"Sub",               TritonOpCategory::BINARY_ELEMENTWISE},
    {"multiply",          TritonOpCategory::BINARY_ELEMENTWISE},
    {"Mul",               TritonOpCategory::BINARY_ELEMENTWISE},
    {"divide",            TritonOpCategory::BINARY_ELEMENTWISE},
    {"Div",               TritonOpCategory::BINARY_ELEMENTWISE},
    {"RealDiv",           TritonOpCategory::BINARY_ELEMENTWISE},
    {"minimum",           TritonOpCategory::BINARY_ELEMENTWISE},
    {"maximum",           TritonOpCategory::BINARY_ELEMENTWISE},
    {"mod",               TritonOpCategory::BINARY_ELEMENTWISE},
    {"floormod",          TritonOpCategory::BINARY_ELEMENTWISE},
    {"floordiv",          TritonOpCategory::BINARY_ELEMENTWISE},
    {"reversedivide",     TritonOpCategory::BINARY_ELEMENTWISE},
    {"reversesubtract",   TritonOpCategory::BINARY_ELEMENTWISE},
    {"squaredsubtract",   TritonOpCategory::BINARY_ELEMENTWISE},
    {"min_pairwise",      TritonOpCategory::BINARY_ELEMENTWISE},
    {"max_pairwise",      TritonOpCategory::BINARY_ELEMENTWISE},
    // Two-input broadcastable custom Pow. The legacy scalar "pow" (exponent in
    // tArg 0, one input) is a separate op and sits in the unary block.
    {"Pow",               TritonOpCategory::BINARY_ELEMENTWISE},
    // SwiGLU: swish_mul(x, y) = x * sigmoid(x) * y
    {"swish_mul",         TritonOpCategory::BINARY_ELEMENTWISE},

    // ── Unary element-wise ──
    {"relu",              TritonOpCategory::UNARY_ELEMENTWISE},
    {"sigmoid",           TritonOpCategory::UNARY_ELEMENTWISE},
    {"tanh",              TritonOpCategory::UNARY_ELEMENTWISE},
    {"gelu",              TritonOpCategory::UNARY_ELEMENTWISE},
    {"exp",               TritonOpCategory::UNARY_ELEMENTWISE},
    {"log",               TritonOpCategory::UNARY_ELEMENTWISE},
    {"abs",               TritonOpCategory::UNARY_ELEMENTWISE},
    {"sqrt",              TritonOpCategory::UNARY_ELEMENTWISE},
    {"square",            TritonOpCategory::UNARY_ELEMENTWISE},
    {"pow",               TritonOpCategory::UNARY_ELEMENTWISE},  // legacy scalar Pow
    {"neg",               TritonOpCategory::UNARY_ELEMENTWISE},
    {"Reciprocal",        TritonOpCategory::UNARY_ELEMENTWISE},
    {"rsqrt",             TritonOpCategory::UNARY_ELEMENTWISE},
    {"sign",              TritonOpCategory::UNARY_ELEMENTWISE},
    {"erf",               TritonOpCategory::UNARY_ELEMENTWISE},
    {"erfc",              TritonOpCategory::UNARY_ELEMENTWISE},
    {"log1p",             TritonOpCategory::UNARY_ELEMENTWISE},
    {"Log1p",             TritonOpCategory::UNARY_ELEMENTWISE},
    {"expm1",             TritonOpCategory::UNARY_ELEMENTWISE},
    {"logsigmoid",        TritonOpCategory::UNARY_ELEMENTWISE},
    {"ceil",              TritonOpCategory::UNARY_ELEMENTWISE},
    {"floor",             TritonOpCategory::UNARY_ELEMENTWISE},
    {"Floor",             TritonOpCategory::UNARY_ELEMENTWISE},
    {"round",             TritonOpCategory::UNARY_ELEMENTWISE},
    {"sin",               TritonOpCategory::UNARY_ELEMENTWISE},
    {"cos",               TritonOpCategory::UNARY_ELEMENTWISE},
    {"leakyrelu",         TritonOpCategory::UNARY_ELEMENTWISE},
    {"silu",              TritonOpCategory::UNARY_ELEMENTWISE},
    {"swish",             TritonOpCategory::UNARY_ELEMENTWISE},
    {"mish",              TritonOpCategory::UNARY_ELEMENTWISE},
    {"elu",               TritonOpCategory::UNARY_ELEMENTWISE},
    {"selu",              TritonOpCategory::UNARY_ELEMENTWISE},
    {"softplus",          TritonOpCategory::UNARY_ELEMENTWISE},
    {"softsign",          TritonOpCategory::UNARY_ELEMENTWISE},
    {"hard_sigmoid",      TritonOpCategory::UNARY_ELEMENTWISE},
    {"hardtanh",          TritonOpCategory::UNARY_ELEMENTWISE},
    {"relu6",             TritonOpCategory::UNARY_ELEMENTWISE},
    {"ClipByValue",       TritonOpCategory::UNARY_ELEMENTWISE},
    {"clipbyvalue",       TritonOpCategory::UNARY_ELEMENTWISE},
    // Scalar ops (second operand from tArgs[0])
    {"add_scalar",        TritonOpCategory::UNARY_ELEMENTWISE},
    {"mul_scalar",        TritonOpCategory::UNARY_ELEMENTWISE},
    {"div_scalar",        TritonOpCategory::UNARY_ELEMENTWISE},
    {"sub_scalar",        TritonOpCategory::UNARY_ELEMENTWISE},
    {"rsub_scalar",       TritonOpCategory::UNARY_ELEMENTWISE},
    {"rdiv_scalar",       TritonOpCategory::UNARY_ELEMENTWISE},

    // ── Comparison ──
    {"greater",           TritonOpCategory::COMPARISON},
    {"greater_equal",     TritonOpCategory::COMPARISON},
    {"less",              TritonOpCategory::COMPARISON},
    {"less_equal",        TritonOpCategory::COMPARISON},
    {"equals",            TritonOpCategory::COMPARISON},
    {"not_equals",        TritonOpCategory::COMPARISON},
    // Scalar comparison ops
    {"greaterthan_scalar",        TritonOpCategory::COMPARISON},
    {"greaterthanorequal_scalar", TritonOpCategory::COMPARISON},
    {"lessthan_scalar",           TritonOpCategory::COMPARISON},
    {"lessthanorequal_scalar",    TritonOpCategory::COMPARISON},
    {"equals_scalar",             TritonOpCategory::COMPARISON},
    {"notequals_scalar",          TritonOpCategory::COMPARISON},

    // ── Logical ──
    {"boolean_and",       TritonOpCategory::LOGICAL},
    {"boolean_or",        TritonOpCategory::LOGICAL},
    {"boolean_not",       TritonOpCategory::LOGICAL},
    {"boolean_xor",       TritonOpCategory::LOGICAL},

    // ── Ternary (3 inputs) ──
    {"Where",             TritonOpCategory::TERNARY},
    {"select",            TritonOpCategory::TERNARY},

    // ── Identity ──
    {"identity",          TritonOpCategory::IDENTITY},
    {"assign",            TritonOpCategory::IDENTITY},

    // ── Cast ──
    {"cast",              TritonOpCategory::CAST},
    {"Cast",              TritonOpCategory::CAST},

    // ── Matmul ──
    {"matmul",            TritonOpCategory::MATMUL},
    {"mmul",              TritonOpCategory::MATMUL},
    {"tensormmul",        TritonOpCategory::MATMUL},
    {"batched_gemm",      TritonOpCategory::MATMUL},
    {"xw_plus_b",         TritonOpCategory::MATMUL},

    // ── Reduction ──
    {"reduce_sum",        TritonOpCategory::REDUCTION},
    {"reduce_max",        TritonOpCategory::REDUCTION},
    {"reduce_min",        TritonOpCategory::REDUCTION},
    {"reduce_mean",       TritonOpCategory::REDUCTION},
    {"reduce_prod",       TritonOpCategory::REDUCTION},
    {"reduce_norm1",      TritonOpCategory::REDUCTION},
    {"reduce_norm2",      TritonOpCategory::REDUCTION},
    {"reduce_logsumexp",  TritonOpCategory::REDUCTION},
    {"reduce_variance",   TritonOpCategory::REDUCTION},
    {"reduce_stdev",      TritonOpCategory::REDUCTION},
    // argmax/argmin require index-aware reduction — no Triton emitter, fall back to native
    {"argmax",            TritonOpCategory::UNSUPPORTED},
    {"argmin",            TritonOpCategory::UNSUPPORTED},

    // ── Normalization ──
    {"softmax",           TritonOpCategory::NORMALIZATION},
    {"log_softmax",       TritonOpCategory::NORMALIZATION},
    {"layer_norm",        TritonOpCategory::NORMALIZATION},
    {"rms_norm",          TritonOpCategory::NORMALIZATION},
    {"skip_rms_norm",     TritonOpCategory::NORMALIZATION},
    // batchnorm has no Triton emitter (its applyScale/applyOffset iArgs and
    // mean/variance/gamma/beta inputs are not modeled); the category only
    // keeps it out of elementwise sections. It is not in buildOpTable().
    {"batchnorm",         TritonOpCategory::NORMALIZATION},
    // Backward normalization ops — produce multiple outputs (dx, dgamma, dbeta).
    // Like batchnorm, the category only keeps them out of elementwise sections;
    // they have no buildOpTable() row (no bit-exact emitter) and run natively.
    {"rms_norm_bp",         TritonOpCategory::NORMALIZATION},
    {"layer_norm_bp",       TritonOpCategory::NORMALIZATION},
    {"fused_layer_norm_bp", TritonOpCategory::NORMALIZATION},
    // rms_norm_linear is a fused norm+matmul — handled as MATMUL category so it gets
    // routed through the Triton compilation path where emitRmsNormLinearKernel provides
    // the single-pass dual-accumulator mega-kernel.
    {"rms_norm_linear",   TritonOpCategory::MATMUL},
    // fused_gemm_swiglu: GatedMLP — handled as MATMUL category so it gets proper
    // segment treatment (cuBLAS fallback for the two internal GEMMs).
    {"fused_gemm_swiglu", TritonOpCategory::MATMUL},
    // normalize_moments has two outputs — unsupported in single-output Triton emission
    {"normalize_moments", TritonOpCategory::UNSUPPORTED},

    // ── Fused attention ──
    {"onnx_multi_head_attention",  TritonOpCategory::FUSED_ATTENTION},
    {"dot_product_attention",      TritonOpCategory::FUSED_ATTENTION},
    {"dot_product_attention_v2",   TritonOpCategory::FUSED_ATTENTION},

    // ── Shape manipulation ──
    {"reshape",           TritonOpCategory::SHAPE_MANIPULATION},
    {"permute",           TritonOpCategory::SHAPE_MANIPULATION},
    {"transpose",         TritonOpCategory::SHAPE_MANIPULATION},
    {"expand_dims",       TritonOpCategory::SHAPE_MANIPULATION},
    {"squeeze",           TritonOpCategory::SHAPE_MANIPULATION},
    {"flatten_2d",        TritonOpCategory::SHAPE_MANIPULATION},
    {"flatten",           TritonOpCategory::SHAPE_MANIPULATION},
    {"reshape_no_copy",   TritonOpCategory::SHAPE_MANIPULATION},
    {"triu",              TritonOpCategory::SHAPE_MANIPULATION},
    {"broadcast_to",      TritonOpCategory::SHAPE_MANIPULATION},
    {"reshapeas",         TritonOpCategory::SHAPE_MANIPULATION},

    // ── Data movement ──
    {"gather",            TritonOpCategory::DATA_MOVEMENT},
    {"gather_nd",         TritonOpCategory::DATA_MOVEMENT},
    {"concat",            TritonOpCategory::DATA_MOVEMENT},
    {"split",             TritonOpCategory::DATA_MOVEMENT},
    {"split_v",           TritonOpCategory::DATA_MOVEMENT},
    {"stack",             TritonOpCategory::DATA_MOVEMENT},
    {"strided_slice",     TritonOpCategory::DATA_MOVEMENT},
    {"slice",             TritonOpCategory::DATA_MOVEMENT},
    {"tile",              TritonOpCategory::DATA_MOVEMENT},
    {"repeat",            TritonOpCategory::DATA_MOVEMENT},
    {"pad",               TritonOpCategory::DATA_MOVEMENT},
    {"mirror_pad",        TritonOpCategory::DATA_MOVEMENT},
    {"scatter_nd_update", TritonOpCategory::DATA_MOVEMENT},
    {"scatter_nd",        TritonOpCategory::DATA_MOVEMENT},
    {"unstack",           TritonOpCategory::DATA_MOVEMENT},
    {"reverse",           TritonOpCategory::DATA_MOVEMENT},
    {"reverse_v2",        TritonOpCategory::DATA_MOVEMENT},

    // ── Constant generation ──
    {"shape_of",          TritonOpCategory::CONSTANT_GENERATION},
    {"create",            TritonOpCategory::CONSTANT_GENERATION},
    {"set_scalar",        TritonOpCategory::CONSTANT_GENERATION},
    {"ones_as",           TritonOpCategory::CONSTANT_GENERATION},
    {"zeros_like",        TritonOpCategory::CONSTANT_GENERATION},
    {"zeroslike",         TritonOpCategory::CONSTANT_GENERATION},
    {"zeros_as",          TritonOpCategory::CONSTANT_GENERATION},
    {"range",             TritonOpCategory::CONSTANT_GENERATION},
    {"min_max_datatype",  TritonOpCategory::CONSTANT_GENERATION},
    {"onehot",            TritonOpCategory::CONSTANT_GENERATION},
    {"eye",               TritonOpCategory::CONSTANT_GENERATION},
    {"lin_space",         TritonOpCategory::CONSTANT_GENERATION},
    {"fill",              TritonOpCategory::CONSTANT_GENERATION},
    {"size_at",           TritonOpCategory::CONSTANT_GENERATION},
    {"size",              TritonOpCategory::CONSTANT_GENERATION},
    {"rank",              TritonOpCategory::CONSTANT_GENERATION},
    {"sequence_mask",     TritonOpCategory::CONSTANT_GENERATION},

    // ── Convolution ──
    {"conv1d",            TritonOpCategory::CONVOLUTION},
    {"conv2d",            TritonOpCategory::CONVOLUTION},
    {"conv3dnew",         TritonOpCategory::CONVOLUTION},
    {"depthwise_conv2d",  TritonOpCategory::CONVOLUTION},
    {"sconv2d",           TritonOpCategory::CONVOLUTION},
    {"deconv2d",          TritonOpCategory::CONVOLUTION},
    {"deconv3d",          TritonOpCategory::CONVOLUTION},

    // ── im2col / col2im (convolution helpers) ──
    {"im2col",            TritonOpCategory::CONVOLUTION},
    {"im2col_bp",         TritonOpCategory::CONVOLUTION},
    {"col2im",            TritonOpCategory::CONVOLUTION},

    // ── Pooling (convolution category) ──
    {"maxpool2d",         TritonOpCategory::CONVOLUTION},
    {"avgpool2d",         TritonOpCategory::CONVOLUTION},

    // ── Loss ops — no Triton emitter, fall back to native ──
    {"softmax_cross_entropy_loss_with_logits", TritonOpCategory::UNSUPPORTED},
    {"sparse_softmax_cross_entropy_loss_with_logits", TritonOpCategory::UNSUPPORTED},
    {"sigm_cross_entropy_loss",               TritonOpCategory::UNSUPPORTED},
    {"mean_sqerr_loss",                       TritonOpCategory::UNSUPPORTED},
    {"mean_pairwssqerr_loss",                 TritonOpCategory::UNSUPPORTED},
    {"huber_loss",                            TritonOpCategory::UNSUPPORTED},
    {"hinge_loss",                            TritonOpCategory::UNSUPPORTED},
    {"log_loss",                              TritonOpCategory::UNSUPPORTED},
    {"cosine_distance_loss",                  TritonOpCategory::UNSUPPORTED},
    {"ctc_loss",                              TritonOpCategory::UNSUPPORTED},

    // ── Embedding / segment ops ──
    {"embedding_lookup",  TritonOpCategory::DATA_MOVEMENT},
    // Segment ops have no Triton emitter — fall back to native
    {"segment_sum",       TritonOpCategory::UNSUPPORTED},
    {"segment_mean",      TritonOpCategory::UNSUPPORTED},
    {"segment_max",       TritonOpCategory::UNSUPPORTED},
    {"segment_min",       TritonOpCategory::UNSUPPORTED},
    {"unsorted_segment_sum", TritonOpCategory::UNSUPPORTED},
    {"unique",            TritonOpCategory::DATA_MOVEMENT},
    {"top_k",             TritonOpCategory::DATA_MOVEMENT},
    {"in_top_k",          TritonOpCategory::DATA_MOVEMENT},

    // ── RNN ops — multi-step decomposed, not simple matmul. Fall back to native. ──
    {"lstmLayer",         TritonOpCategory::UNSUPPORTED},
    {"gruCell",           TritonOpCategory::UNSUPPORTED},
    {"gru",               TritonOpCategory::UNSUPPORTED},
    {"lstmCell",          TritonOpCategory::UNSUPPORTED},

    // ── SSM/GDN ops — stateful recurrent, not elementwise. Fall back to native. ──
    {"gated_delta_rule",      TritonOpCategory::UNSUPPORTED},
    {"gated_delta_net_block", TritonOpCategory::UNSUPPORTED},
    {"causal_conv1d",         TritonOpCategory::UNSUPPORTED},
    {"selective_scan",        TritonOpCategory::UNSUPPORTED},
    {"mamba2_ssm",            TritonOpCategory::UNSUPPORTED},

    // ── Image ops (data movement category) ──
    {"resize_bilinear",        TritonOpCategory::DATA_MOVEMENT},
    {"resize_nearest_neighbor", TritonOpCategory::DATA_MOVEMENT},
    {"resize_bicubic",         TritonOpCategory::DATA_MOVEMENT},
    {"crop_and_resize",        TritonOpCategory::DATA_MOVEMENT},
    // Color space conversions operate across channels, not per-element — NOT elementwise
    {"rgb_to_hsv",             TritonOpCategory::DATA_MOVEMENT},
    {"hsv_to_rgb",             TritonOpCategory::DATA_MOVEMENT},
    {"rgb_to_grs",             TritonOpCategory::DATA_MOVEMENT},
    {"adjust_contrast",        TritonOpCategory::DATA_MOVEMENT},
    {"adjust_hue",             TritonOpCategory::DATA_MOVEMENT},
    {"adjust_saturation",      TritonOpCategory::DATA_MOVEMENT},
    {"image_resize",           TritonOpCategory::DATA_MOVEMENT},

    // ── Extended activations ──
    {"hardsigmoid",       TritonOpCategory::UNARY_ELEMENTWISE},
    {"thresholdedrelu",   TritonOpCategory::UNARY_ELEMENTWISE},
    {"prelu",             TritonOpCategory::BINARY_ELEMENTWISE},

    // ── LLM: Rotary Position Embedding ──
    {"rope",              TritonOpCategory::ROPE},
    {"rope_bp",           TritonOpCategory::ROPE},
    {"fused_rope",        TritonOpCategory::ROPE},
    {"fused_rope_bp",     TritonOpCategory::ROPE},

    // ── LLM: Attention variants ──
    {"flash_attention",            TritonOpCategory::FUSED_ATTENTION},
    {"grouped_query_attention",    TritonOpCategory::FUSED_ATTENTION},
    {"sliding_window_attention",   TritonOpCategory::FUSED_ATTENTION},
    {"apply_alibi",                TritonOpCategory::FUSED_ATTENTION},

    // ── Attention backward ops ──
    // These use Flash Attention 2 backward: softmax recomputation from log-sum-exp (LSE)
    // avoids O(N^2) storage. Produces dQ, dK, dV as outputs.
    // Input convention (BHSD): (dO, Q, K, V, O, L) → (dQ, dK, dV)
    {"flash_attention_bp",                   TritonOpCategory::FUSED_ATTENTION},
    {"dot_product_attention_bp",             TritonOpCategory::FUSED_ATTENTION},
    {"dot_product_attention_v2_bp",          TritonOpCategory::FUSED_ATTENTION},
    {"multi_head_dot_product_attention_bp",  TritonOpCategory::FUSED_ATTENTION},
    {"grouped_query_attention_bp",           TritonOpCategory::FUSED_ATTENTION},

    // ── LLM: KV cache management ──
    {"kv_cache_update",   TritonOpCategory::DATA_MOVEMENT},
    {"kv_scatter",        TritonOpCategory::DATA_MOVEMENT},

    // ── LLM: Fused mega-kernels ──
    {"fused_rms_norm_swiglu",      TritonOpCategory::FUSED_LLM},
    {"fused_bias_dropout_residual", TritonOpCategory::FUSED_LLM},
    {"fused_elementwise_chain",    TritonOpCategory::FUSED_LLM},

    // ── LLM: Fused activations/normalization ──
    {"fused_gelu",        TritonOpCategory::UNARY_ELEMENTWISE},
    {"fused_layer_norm",  TritonOpCategory::NORMALIZATION},

    // ── LLM: Quantized matmul ──
    {"quantized_matmul",  TritonOpCategory::MATMUL},

    // ── LLM: Mean square (RMS norm building block) — no standalone Triton emitter ──
    {"mean_square",       TritonOpCategory::UNSUPPORTED},

    // ── Prefix-sum ops — not tree reductions, no Triton emitter ──
    {"cumsum",            TritonOpCategory::UNSUPPORTED},
    {"cumprod",           TritonOpCategory::UNSUPPORTED},

    // Ternary
    {"where_np",          TritonOpCategory::TERNARY},

    // Binary elementwise
    {"biasadd",           TritonOpCategory::BINARY_ELEMENTWISE},

    // Bitwise ops
    {"bitwise_and",       TritonOpCategory::BINARY_ELEMENTWISE},
    {"bitwise_or",        TritonOpCategory::BINARY_ELEMENTWISE},
    {"bitwise_xor",       TritonOpCategory::BINARY_ELEMENTWISE},
    {"shift_bits",        TritonOpCategory::BINARY_ELEMENTWISE},
    {"rshift_bits",       TritonOpCategory::BINARY_ELEMENTWISE},
    {"toggle_bits",       TritonOpCategory::UNARY_ELEMENTWISE},

    // Inference/sampling
    {"token_sample",      TritonOpCategory::DATA_MOVEMENT},

    // ── Activation backward ops (binary: input[0]=x, input[1]=dy, output=dx) ──
    // Only ops with matching emitters in emitBinaryElementwise are listed here.
    // Ops listed here without opTable entries would cause isTritonMappable=true
    // but no IR emission — DO NOT add ops without corresponding emitters.
    {"relu_bp",               TritonOpCategory::BINARY_ELEMENTWISE},
    {"relu6_bp",              TritonOpCategory::BINARY_ELEMENTWISE},
    {"thresholdedrelu_bp",    TritonOpCategory::BINARY_ELEMENTWISE},
    {"sigmoid_bp",            TritonOpCategory::BINARY_ELEMENTWISE},
    {"tanh_bp",               TritonOpCategory::BINARY_ELEMENTWISE},
    {"elu_bp",                TritonOpCategory::BINARY_ELEMENTWISE},
    {"selu_bp",               TritonOpCategory::BINARY_ELEMENTWISE},
    {"lrelu_bp",              TritonOpCategory::BINARY_ELEMENTWISE},
    {"softplus_bp",           TritonOpCategory::BINARY_ELEMENTWISE},
    {"softsign_bp",           TritonOpCategory::BINARY_ELEMENTWISE},
    {"hardsigmoid_bp",        TritonOpCategory::BINARY_ELEMENTWISE},
    {"hardtanh_bp",           TritonOpCategory::BINARY_ELEMENTWISE},
    {"silu_bp",               TritonOpCategory::BINARY_ELEMENTWISE},
    {"fused_gelu_bp",         TritonOpCategory::BINARY_ELEMENTWISE},
    {"squared_relu_bp",       TritonOpCategory::BINARY_ELEMENTWISE},
    {"rectifiedtanh_bp",      TritonOpCategory::BINARY_ELEMENTWISE},
    {"swish_mul_bp",          TritonOpCategory::BINARY_ELEMENTWISE},
    };
  });
  return *table;
}

/**
 * Look up the op category for a libnd4j op name.
 * Returns UNSUPPORTED for ops not in the table — they will fall back to native execution.
 * Logs a warning so missing ops can be detected and added to the table.
 */
inline TritonOpCategory getOpCategoryFromName(const std::string& opName) {
  const auto& table = getOpCategoryTable();
  auto it = table.find(opName);
  if (it != table.end()) return it->second;
  // Return UNSUPPORTED instead of throwing — allows graceful fallback to native execution.
  // The op will be executed via the standard native path rather than crashing.
  DSP_DIAG(FALLBACK, "getOpCategoryFromName: op '%s' is missing from OpCategoryTable. "
            "Falling back to native execution. Add it to OpCategoryTable.h for proper categorization.",
            opName.c_str());
  return TritonOpCategory::UNSUPPORTED;
}

/**
 * Check if an op category can be JIT-compiled by NVRTC into CUDA C.
 * Accepts all per-element categories. Rejects MATMUL, FUSED_ATTENTION,
 * SHAPE_MANIPULATION, DATA_MOVEMENT, CONSTANT_GENERATION, UNSUPPORTED.
 */
inline bool isNvrtcJittable(TritonOpCategory cat) {
  switch (cat) {
    case TritonOpCategory::BINARY_ELEMENTWISE:
    case TritonOpCategory::UNARY_ELEMENTWISE:
    case TritonOpCategory::COMPARISON:
    case TritonOpCategory::LOGICAL:
    case TritonOpCategory::TERNARY:
    case TritonOpCategory::IDENTITY:
    case TritonOpCategory::CAST:
      return true;
    default:
      return false;
  }
}

/**
 * Check if an op category can be fused into a 1D element-wise Triton kernel.
 * Includes categories that have actual IR emission support in buildModule():
 * - Per-element ops (binary, unary, comparison, logical, ternary, identity, cast)
 * - Reduction and normalization (emitReductionOp/emitNormalizationOp)
 * - Shape manipulation (SSA forwarding — views don't change data in 1D)
 * - Constant generation (splat constants)
 *
 * Does NOT include categories that need their own kernel structure:
 * - MATMUL (needs 2D tiled kernel with K-loop via buildMatmulModule)
 * - FUSED_ATTENTION (needs Flash Attention kernel via emitFusedAttentionKernel)
 * - DATA_MOVEMENT (gather/concat/split need indexed access patterns)
 * - CONVOLUTION (needs spatial tiling)
 */
inline bool isElementwiseCompatible(TritonOpCategory cat) {
  switch (cat) {
    case TritonOpCategory::BINARY_ELEMENTWISE:
    case TritonOpCategory::UNARY_ELEMENTWISE:
    case TritonOpCategory::COMPARISON:
    case TritonOpCategory::LOGICAL:
    case TritonOpCategory::TERNARY:
    case TritonOpCategory::IDENTITY:
    case TritonOpCategory::CAST:
    case TritonOpCategory::REDUCTION:
    case TritonOpCategory::NORMALIZATION:
    case TritonOpCategory::SHAPE_MANIPULATION:
    case TritonOpCategory::CONSTANT_GENERATION:
      return true;
    default:
      return false;
  }
}

/**
 * Determine number of tensor inputs for an op category.
 * Scalar ops (add_scalar, etc.) are UNARY_ELEMENTWISE with scalar from tArgs.
 */
inline int categoryInputCount(TritonOpCategory cat) {
  switch (cat) {
    case TritonOpCategory::UNARY_ELEMENTWISE:
    case TritonOpCategory::CAST:
      return 1;
    case TritonOpCategory::BINARY_ELEMENTWISE:
    case TritonOpCategory::COMPARISON:
    case TritonOpCategory::LOGICAL:
      return 2;
    case TritonOpCategory::TERNARY:
      return 3;
    case TritonOpCategory::IDENTITY:
      return 1;
    default:
      return -1;
  }
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_OP_CATEGORY_TABLE_H
