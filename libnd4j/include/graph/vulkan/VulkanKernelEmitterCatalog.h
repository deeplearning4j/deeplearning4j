/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_VULKAN_KERNEL_EMITTER_CATALOG_H
#define LIBND4J_VULKAN_KERNEL_EMITTER_CATALOG_H

#include <config.h>
#include <system/common.h>
#include <graph/vulkan/VulkanLegacyOpCatalog.h>
#include <ops/declarable/OpDescriptor.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

namespace sd {
namespace graph {

/**
 * Arithmetic or indexing recipe implemented by a Vulkan kernel emitter.
 *
 * A recipe may only select emitted math or index equations. Intrinsic family
 * comes from the concrete op's own addTraits; Vulkan argument validation and
 * lowering shape use the reusable contracts below. Values are selected only by
 * canonical descriptor hashes, never operation names.
 */
enum class VulkanKernelRecipe : uint16_t {
  MATMUL,
  TRIANGULAR_SOLVE,
  RMS_NORM,
  RMS_NORM_BP,
  FUSED_LAYER_NORM_BP,
  FUSED_ROPE,
  ROPE,
  ROPE_BP,
  SKIP_RMS_NORM,
  RMS_NORM_LINEAR,
  FUSED_GEMM_SWIGLU,
  FUSED_RMS_NORM_SWIGLU,
  DOT_PRODUCT_ATTENTION,
  DOT_PRODUCT_ATTENTION_V2_DECODE,
  ONNX_MULTI_HEAD_ATTENTION,
  KV_SCATTER,
  KV_SCATTER_DYNAMIC,
  FLASH_ATTENTION,
  GROUPED_QUERY_ATTENTION,
  SLIDING_WINDOW_ATTENTION,
  FLASH_ATTENTION_BP,
  GROUPED_QUERY_ATTENTION_BP,
  DOT_PRODUCT_ATTENTION_BP,
  KV_CACHE_UPDATE,
  QUANTIZED_MATMUL,
  APPLY_ALIBI,
  FUSED_ATTENTION_PROJECTION,
  FUSED_ELEMENTWISE_CHAIN,
  FUSED_BIAS_DROPOUT_RESIDUAL,
  SWISH_MUL_BP,
  FUSED_MROPE,
  VISION_EMBEDDING_MERGE,
  SWIGLU,
  GEGLU,
  REGLU,

  ADD,
  SUBTRACT,
  MULTIPLY,
  DIVIDE,
  MINIMUM,
  MAXIMUM,
  ABS_MINIMUM,
  ABS_MAXIMUM,
  FLOOR_MOD,
  MOD,
  FLOOR_DIVIDE,
  REVERSE_DIVIDE,
  REVERSE_SUBTRACT,
  SQUARED_SUBTRACT,
  POWER,
  ATAN2,
  REVERSE_MOD,
  TRUNCATE_DIV,
  SAFE_DIVIDE,
  DIVIDE_NO_NAN,
  REPLACE_NANS,
  XDIVY,
  XLOGY,
  XLOG1PY,
  POW_DERIVATIVE,
  FMOD,
  SHIFT_LEFT,
  SHIFT_RIGHT,
  CYCLIC_SHIFT_LEFT,
  CYCLIC_SHIFT_RIGHT,
  SWISH_MUL,
  ASSIGN,
  BIAS_ADD,

  SILU,
  ABS,
  NEGATE,
  SQRT,
  TANH,
  SIGMOID,
  RELU,
  GELU,
  FAST_GELU,
  SQUARE,
  SQUARED_RELU,
  HARD_SIGMOID,
  HARD_TANH,
  RELU6,
  LEAKY_RELU,
  ELU,
  ELU_SCALAR,
  ELU_DERIVATIVE,
  RELU_DERIVATIVE,
  LEAKY_RELU_DERIVATIVE,
  SIGMOID_CROSS_ENTROPY_SMOOTHER,
  LOG_X,
  STEP,
  LSTM_CLIP,
  SQUARED_REVERSE_SUBTRACT,
  REVERSE_POWER,
  LOGICAL_NOT_BINARY,
  RELATIVE_ERROR,
  BINARY_RELATIVE_ERROR,
  BINARY_MINIMUM_ABSOLUTE_RELATIVE_ERROR,
  AXPY,
  LOG_POISSON_LOSS,
  LOG_POISSON_LOSS_FULL,
  SELU,
  SOFTPLUS,
  SOFTSIGN,
  CUBE,
  RECTIFIED_TANH,
  RATIONAL_TANH,
  TANH_DERIVATIVE,
  HARD_TANH_DERIVATIVE,
  SIGMOID_DERIVATIVE,
  SOFTSIGN_DERIVATIVE,
  TAN_DERIVATIVE,
  SELU_DERIVATIVE,
  HARD_SIGMOID_DERIVATIVE,
  RATIONAL_TANH_DERIVATIVE,
  RECTIFIED_TANH_DERIVATIVE,
  SWISH_DERIVATIVE,
  ACOSH_DERIVATIVE,
  ASINH_DERIVATIVE,
  SINH_DERIVATIVE,
  LOG_SIGMOID_DERIVATIVE,
  SPECIAL_DERIVATIVE,
  CUBE_DERIVATIVE,
  GELU_DERIVATIVE,
  PRECISE_GELU_DERIVATIVE,
  MISH_DERIVATIVE,
  STABILIZE,
  STABILIZE_FP16,
  SCALED_TANH,
  AFFINE,
  SET_RANGE,
  FLOOR,
  LOG1P,
  RINT,
  SCALE,
  PRELU,
  CLIP_BY_VALUE,
  THRESHOLDED_RELU,

  RELU_BP,
  RELU6_BP,
  THRESHOLDED_RELU_BP,
  SIGMOID_BP,
  TANH_BP,
  ELU_BP,
  SELU_BP,
  LEAKY_RELU_BP,
  SOFTPLUS_BP,
  SOFTSIGN_BP,
  HARD_SIGMOID_BP,
  HARD_TANH_BP,
  SILU_BP,
  FUSED_GELU_BP,
  SQUARED_RELU_BP,
  RECTIFIED_TANH_BP,

  EQUAL,
  NOT_EQUAL,
  LESS,
  LESS_EQUAL,
  GREATER,
  GREATER_EQUAL,
  BOOLEAN_AND,
  BOOLEAN_OR,
  BOOLEAN_XOR,
  BOOLEAN_NOT,
  EPSILON_COMPARE,
  MATCH_CONDITION,
  MATCH_CONDITION_UNARY,
  // ops.h CompareAndSet (pairwise 12 / scalar 33), CompareAndReplace
  // (pairwise 13) and CompareAndSetTransform (transform-same 13): a frozen
  // {compare, [set,] eps, mode} condition selects d2 (or `set`) over d1.
  COMPARE_AND_SET,
  COMPARE_AND_REPLACE,
  COMPARE_AND_SET_TRANSFORM,
  IGAMMA,
  IGAMMAC,
  IS_INF,
  IS_NAN,
  IS_FINITE,
  IS_INF_OR_NAN,
  IS_POSITIVE,
  IS_NEGATIVE,
  SIGN,
  ONES,
  ROUND,
  ONE_MINUS,
  TIMES_ONE_MINUS,
  RECIPROCAL,
  CEIL,
  COS,
  SIN,
  EXP,
  LOG,
  ACOS,
  ASIN,
  ATAN,
  SINH,
  COSH,
  TAN,
  ERF,
  ERFC,
  EXPM1,
  ACOSH,
  ASINH,
  ATANH,
  LOG_SIGMOID,
  MISH,
  RSQRT,
  SELECT,
  CAST,

  SOFTMAX,
  LOG_SOFTMAX,
  // Softmax backward along one axis from the forward softmax output. Shares
  // VulkanLoweringContract::SOFTMAX's row schedule.
  SOFTMAX_BP,
  LAYER_NORM,
  NORMALIZE_MOMENTS,
  BATCH_NORM,
  // Last-dimension top-k selection: rank-2 [rows, n] input to [rows, k]
  // values + [rows, k] INT64 indices. See VulkanLoweringContract::TOP_K.
  TOP_K,
  // Additive prefix scan over a frozen axis set. See
  // VulkanLoweringContract::PREFIX_SCAN.
  CUMSUM,
  // Sum of products over contracted labels of a frozen equation. See
  // VulkanLoweringContract::EINSUM.
  EINSUM,
  // Weighted squared-error loss. See VulkanLoweringContract::WEIGHTED_LOSS.
  MEAN_SQERR_LOSS,
  // Broadcastable binary backprop (x, y, eps) -> (dL/dx, dL/dy). See
  // VulkanLoweringContract::BROADCAST_BINARY_BP.
  ADD_BP,
  SUBTRACT_BP,
  MULTIPLY_BP,
  // matmul backprop (x, y, eps) -> (dL/dx, dL/dy) with frozen transposes and
  // alpha. See VulkanLoweringContract::MATMUL_BP.
  MATMUL_BP,
  // Weighted squared-error loss gradient (predictions, weights, labels) ->
  // (dL/dp, dL/dw, dL/dl). See VulkanLoweringContract::WEIGHTED_LOSS_GRAD.
  MEAN_SQERR_LOSS_GRAD,
  // Element-wise optimizer state updates with host-frozen coefficients. See
  // VulkanLoweringContract::OPTIMIZER_UPDATER.
  SGD_UPDATER,
  ADA_DELTA_UPDATER,
  ADA_GRAD_UPDATER,
  ADAM_UPDATER,
  ADA_MAX_UPDATER,
  AMS_GRAD_UPDATER,
  NADAM_UPDATER,
  NESTEROVS_UPDATER,
  RMS_PROP_UPDATER,
  ADABELIEF_UPDATER,

  // Shared value equation for layout/rank transforms and partitioning. The
  // lowering contract, not this recipe, owns operand arity and index schedule.
  COPY,
  GATHER,
  EMBEDDING_LOOKUP,
  CONCAT,
  TRANSPOSE,
  PERMUTE,
  GATHER_ND,
  TILE,
  REPEAT,
  REVERSE,
  ROLL,
  SLICE,
  STRIDED_SLICE,
  STACK,
  SPLIT,
  UNSTACK,
  TRIU,
  TRIU_BP,
  WINDOW_PARTITION,
  WINDOW_UNPARTITION,
  PULL_INDEXED_TADS,
  // Indexed accumulation onto a copy of input 0: scatter_nd_add (+=) /
  // scatter_nd_sub (-=) over ins(input, indices, updates). General stages
  // (VulkanLoweringContract::GENERAL_STAGES) sharing scatter_nd's
  // deterministic key / bitonic sort / row-ordered AccT fold schedule.
  SCATTER_ND_ADD,
  SCATTER_ND_SUB,

  FILL_AS,
  ZEROS_AS,
  ONES_AS,
  SHAPE_OF,
  ONE_HOT,
  EYE,
  LIN_SPACE,
  RANGE,
  RANK_OF,
  SIZE_OF,
  SIZE_AT,
  MIN_MAX_DATATYPE,
  UNIFORM_RANDOM,
  RANDOM_GENERIC,

  REDUCE_SUM,
  REDUCE_LOGSUMEXP,
  REDUCE_VARIANCE,
  REDUCE_STDEV,
  REDUCE_MAX,
  REDUCE_MIN,
  REDUCE_PRODUCT,
  REDUCE_COUNT_NONZERO,
  REDUCE_COUNT_ZERO,
  REDUCE_COUNT_MATCH,
  REDUCE_ENTROPY,
  REDUCE_LOG_ENTROPY,
  REDUCE_SHANNON_ENTROPY,
  REDUCE3,

  // Device-side autoregressive-decode token sampler stages (ADR token-sample
  // Vulkan Phase 1). Each is one real Vulkan invocation per row that reads
  // and writes the row's logits in device memory; no stage ever copies a
  // full logits row to the host. Stage order and math mirror
  // token_sample_semantics.h bit-for-bit (see TokenSamplerToSpirv family in
  // VulkanOpLowerings.cpp).
  TOKEN_SAMPLE_PENALTIES,   // sampling_penalties: rep/freq/presence penalty + min-p filter
  TOKEN_SAMPLE_TYPICAL_P,   // typical_p_filter: entropy-deviation filter
  TOKEN_SAMPLE_XTC,         // xtc_filter: exclude-top-choices stochastic filter
  TOKEN_SAMPLE_SELECT,      // token_sample: temperature -> top-k -> softmax -> top-p -> sample/greedy

  // legacy_sort family: in-place device sort of the array (CUDA
  // bitonicArbitraryStep) or of every TAD row (CUDA oesTad) --
  // see VulkanLoweringContract::SORT. The TAD variants carry
  // VulkanArgumentSchema::AXES_IARGS (IArgs = TAD dimensions).
  LEGACY_SORT,               // legacy_sort / legacy_sort_tad: one array
  LEGACY_SORT_BY_KEY,        // sort output 0, permute output 1 with it
  LEGACY_SORT_BY_VALUE,      // sort output 1, permute output 0 with it

  // ── General multi-stage ops (VulkanLoweringContract::GENERAL_STAGES) ──
  // Recorded by VulkanSegmentRecorder::recordGeneralOpStages as a fixed,
  // shape-determined sequence of multi-invocation dispatches and lowered by
  // GeneralOpToSpirv; each mirrors the named CUDA helper.
  GENERAL_WHERE,             // Where: select (3 inputs) / index compaction (1 input)
  GENERAL_WHERE_NP,          // where_np: TAD select (3 inputs) / per-dimension compaction
  GENERAL_LAYER_NORM_BP,     // layer_norm_bp: row statistics + per-channel gain/bias grads
  GENERAL_SCATTER_ND,        // scatter_nd: zero base + key sort + row-ordered AccT fold (scatter.cu scatterND)
  GENERAL_SCATTER_ND_UPDATE, // scatter_nd_update: copy + key sort + last-row-wins write
  // scatter_add / _sub / _mul / _div / _max / _min / _upd (scatter.cu
  // scatterCuda): scatter_nd's key sort over dimension 0, then the per-row
  // pairwise chain of each target group in ascending row order.
  GENERAL_SCATTER_ADD,
  GENERAL_SCATTER_SUB,
  GENERAL_SCATTER_MUL,
  GENERAL_SCATTER_DIV,
  GENERAL_SCATTER_MAX,
  GENERAL_SCATTER_MIN,
  GENERAL_SCATTER_UPD,
  GENERAL_SCATTER_UPDATE,    // scatter_update (IArg TAD rows; scatter_update.cu)
  GENERAL_PAD,               // pad: CONSTANT / REFLECT / SYMMETRIC (pad.cu padCuda)
  GENERAL_MIRROR_PAD,        // mirror_pad (pad.cu mirrorPadKernel)
  GENERAL_FILL,              // fill: value from input 1, T_ARG(0) or I_ARG(0)
  GENERAL_SEQUENCE_MASK,     // sequence_mask (sequence_mask.cu)
  GENERAL_IN_TOP_K,          // in_top_k (top_k.cu inTopKCuda)
  GENERAL_TOGGLE_BITS,       // toggle_bits: ~x per input/output pair
  GENERAL_UNIQUE,            // unique: first-occurrence flags + scan + scatter
  GENERAL_UNIQUE_WITH_COUNTS,// unique_with_counts: unique + per-value counts
  GENERAL_LISTDIFF,          // listdiff: membership flags + scan + scatter
  GENERAL_TENSORMMUL,        // tensormmul: permute/reshape + tiled GEMM
  GENERAL_XW_PLUS_B,         // xw_plus_b: tiled GEMM + bias row broadcast
  GENERAL_LINEAR_COPY,       // linear_copy: raw buffer copy from offset 0 (DataBuffer::memcpy)
  GENERAL_SHUFFLE,           // legacy_shuffle: host-composed slot moves, then parallel
                             // slot pack/unpack (CUDA shuffleKernel.cu pack/unpackShuffleSlots)
  GENERAL_REDUCE_NORM1_BP,   // reduce_norm1_bp: gradI = sign(x) * gradO broadcast over the
                             // reduced dims (generic/reduce/reduce_norm1.cpp)
  GENERAL_DISTILLATION_KL_LOSS,      // distillation_kl_loss: per-row temperature log-softmax
                                     // statistics, then the batch-mean KL (+ hard-label CE)
  GENERAL_DISTILLATION_KL_LOSS_GRAD, // distillation_kl_loss_grad: row statistics, then the
                                     // elementwise dLdStudent / dLdTeacher (helpers/cpu)
  GENERAL_DOT_PRODUCT_ATTENTION_V2_BP, // dot_product_attention_v2_bp (FlashAttentionHelper::backward):
                                       // general stages 26 DPA2_ROWS (softmax rows + dLogits),
                                       // 27 DPA2_DQ, 28 DPA2_DKV, 29 DPA2_DBIAS. Ids 26-29 are
                                       // claimed by this recipe; new stages start at 30.

  // ── Convolution / pooling / resize (VulkanLoweringContract::CONVOLUTION) ──
  // Recorded by VulkanSegmentRecorder::recordConvolutionStages as the CUDA
  // ConvolutionUtils stage sequence (vol2col + block matmul + bias, col2vol,
  // pooling kernels, image_resize kernels) and lowered by ConvolutionToSpirv.
  CONV_CONV1D,
  CONV_CONV1D_BP,
  CONV_CONV2D,
  CONV_CONV2D_BP,
  CONV_CONV3D,
  CONV_CONV3D_BP,
  CONV_DEPTHWISE2D,
  CONV_DEPTHWISE2D_BP,
  CONV_SCONV2D,
  CONV_SCONV2D_BP,
  CONV_DECONV2D,
  CONV_DECONV2D_BP,
  CONV_IM2COL,
  CONV_IM2COL_BP,
  CONV_COL2IM,
  CONV_MAXPOOL2D,
  CONV_MAXPOOL2D_BP,
  CONV_AVGPOOL2D,
  CONV_AVGPOOL2D_BP,
  CONV_RESIZE_BILINEAR,
  CONV_RESIZE_NEAREST,

  // Canonical legacy identity whose family/op-number selects the shared
  // elementwise/reduction lowering at record time.
  LEGACY_GENERIC,
  // The canonical identity is registered, but no device equation has been
  // supplied yet. Lowerers reject this value instead of silently materializing
  // an identity or using a host implementation.
  UNSUPPORTED,
  // Append recipes: existing persistent recipe numbers must not change.
  MATRIX_BAND_PART,
  MERGE_MAX,
  GENERAL_REDUCE_SUM_BP,
  GENERAL_REDUCE_MEAN_BP,
  NORMAL_RANDOM,
  EXPONENTIAL_RANDOM,
  BERNOULLI_RANDOM,
  CUSTOM_UNIFORM_RANDOM,
  GENERAL_POLYGAMMA
};

enum class VulkanKernelFamily : uint8_t {
  UNKNOWN,
  MATMUL,
  TRIANGULAR_SOLVE,
  ATTENTION,
  ELEMENTWISE_BINARY,
  ELEMENTWISE_UNARY,
  COMPARISON,
  LOGICAL,
  TERNARY,
  CAST,
  NORMALIZATION,
  REDUCTION,
  DATA_MOVEMENT,
  CONSTANT_GENERATION
};

/**
 * Reusable Vulkan kernel shapes. This is deliberately not an operation enum:
 * descriptors with different recipes share a contract whenever their MLIR and
 * SPIR-V scheduling structure is the same.
 */
enum class VulkanLoweringContract : uint8_t {
  DEFAULT,
  // Shared by the registered fused LLM descriptors; individual arithmetic is
  // still selected by VulkanKernelRecipe.
  FUSED_LLM,
  // Shared row-reduction schedule for softmax and log-softmax.
  SOFTMAX,
  // Shared row-statistics schedule for layer_norm and fused_layer_norm.
  LAYER_NORM,
  // Row-wise top-k selection (last axis only, rank-2 [rows, n] operands).
  // One real Vulkan invocation per row scans the row once, maintaining a
  // k-sized running-best list via a sequential compare-exchange insertion
  // (see TopKToSpirv).
  TOP_K,
  // Prefix scan over a frozen set of scanned axes (inclusive/exclusive,
  // forward/reverse). One workgroup segment per combination of the
  // non-scanned dimensions scans the flattened scanned dimensions in C order
  // with a chunked workgroup scan and an AccT carry (see PrefixScanToSpirv).
  PREFIX_SCAN,
  // Einstein summation with the equation frozen at record time. One real
  // Vulkan invocation per output element sums, in AccT, the product of
  // every input over all contracted labels (see EinsumToSpirv).
  EINSUM,
  // Weighted per-element loss over (predictions, weights, labels) with the
  // reduction mode frozen at record time. Mode 0 runs one invocation per
  // element; the scalar modes run one workgroup that block-reduces the
  // weighted loss, weight sum, and non-zero weight count in AccT (see
  // WeightedLossToSpirv).
  WEIGHTED_LOSS,
  // Broadcastable binary backprop over (x, y, eps) -> (dL/dx, dL/dy) where
  // eps has the broadcast shape of x and y. One real Vulkan invocation per
  // element of the larger gradient sums, in AccT, every eps element that
  // broadcasts onto it (see BroadcastBinaryBpToSpirv).
  BROADCAST_BINARY_BP,
  // matmul backprop with tX/tY/tZ and alpha frozen at record time. One real
  // Vulkan invocation per element of the larger gradient computes one dot
  // product in AccT for dL/dx and/or dL/dy (see MatmulBpToSpirv).
  MATMUL_BP,
  // Weighted per-element loss gradient over (predictions, weights, labels)
  // -> (dL/dp, dL/dw, dL/dl) with the reduction mode frozen at record time.
  // One workgroup runs the block-reduced sum pass and the lane-strided
  // gradient and per-weight passes in AccT (see WeightedLossGradToSpirv).
  WEIGHTED_LOSS_GRAD,
  // Element-wise optimizer updaters (sgd, adam, ...) whose scalar
  // coefficients are computed on the host at record time with the CPU
  // expressions and frozen into the carrier. One real Vulkan invocation per
  // gradient element loads every input before storing any output, so
  // in-place updates (outputs exactly aliasing inputs) are exact
  // (see OptimizerUpdaterToSpirv).
  OPTIMIZER_UPDATER,
  // Shared flattened copy traversal for same-shape, reshape, and structural
  // copy descriptors; per-descriptor legality is derived from addTraits.
  LINEAR_COPY,
  // Descriptor-driven indexed TAD gather (legacy_pull_rows). legacy_shuffle is
  // a GENERAL_STAGES op (GENERAL_SHUFFLE): its slot moves are composed on the
  // host and packed/unpacked by parallel grid-stride stages.
  INDEXED_TAD_MOVEMENT,
  // Forward/back substitution over a square matrix and one or more RHS columns.
  TRIANGULAR_SOLVE,
  // Row-wise autoregressive-decode token-sampler stage (rank-2 [rows, vocab]
  // operands only). One real Vulkan invocation per row scans the row once
  // (or, for TOKEN_SAMPLE_SELECT, several sequential scf.for sweeps inside
  // one gpu.launch — temperature, radix-select top-k, softmax, top-p,
  // sample — mirroring SoftmaxToSpirv's multi-pass-in-one-launch shape).
  // VulkanKernelRecipe selects which stage's math runs; see
  // TokenSamplerToSpirv in VulkanOpLowerings.cpp.
  TOKEN_SAMPLER,
  // legacy_sort family, the CUDA sort design: whole-array variants record one
  // bitonicArbitraryStep dispatch per (n, reverse) pass of the CUDA host loop,
  // the pass passed as the dispatch's push constant (one shared pipeline);
  // TAD variants record ONE oesTad dispatch (one workgroup per row, odd-even
  // phases between barriers, workgroup-memory row cache when it fits). The
  // sort direction is the slot-backed runtime-parameter word. See
  // VulkanSegmentRecorder::recordLegacySortStages and LegacySortToSpirv in
  // VulkanOpLowerings.cpp.
  SORT,
  // General ops whose CUDA implementation is a short, shape-determined
  // sequence of kernels (select, pad, index compaction, row statistics,
  // scatter, GEMM composition). Every stage is one multi-invocation
  // workgroup dispatch (vulkanWorkgroupSize) over a grid-stride range; the
  // recipe and the baked nd4j.general_stage select the stage math. See
  // VulkanSegmentRecorder::recordGeneralOpStages and GeneralOpToSpirv.
  GENERAL_STAGES,
  // Convolution, pooling and image-resize ops, the CUDA ConvolutionUtils
  // design: vol2col/im2col into op-owned scratch composed with the shared
  // block matmul, col2vol gathers, direct pooling and resize kernels. See
  // VulkanSegmentRecorder::recordConvolutionStages and ConvolutionToSpirv.
  CONVOLUTION
};

/** Frozen descriptor-argument encodings shared across emitter recipes. */
enum class VulkanArgumentSchema : uint8_t {
  NONE,
  OPTIONAL_SCALAR,
  OPTIONAL_SCALAR_PAIR,
  OPTIONAL_FINITE_SCALAR,
  REDUCTION_KEEPDIMS,
  STATISTICAL_REDUCTION,
  INDEX_REDUCTION,
  EPSILON,
  AXES_IARGS,
  SINGLE_IARG,
  WINDOW_GEOMETRY_IARGS,
  PERMUTATION_AXES
};

/**
 * Generic frozen-argument arity. A maximum of -1 means unbounded. These ranges
 * describe descriptor ABI, not operation identity, and allow multiple accepted
 * forms without adding a schema enum for one operation.
 */
struct VulkanArgumentCountRange {
  int16_t minimum = 0;
  int16_t maximum = -1;
};

struct VulkanArgumentSignature {
  VulkanArgumentCountRange inputs;
  VulkanArgumentCountRange outputs;
  VulkanArgumentCountRange tArgs;
  VulkanArgumentCountRange iArgs;
  VulkanArgumentCountRange bArgs;
  VulkanArgumentCountRange dArgs;
  VulkanArgumentCountRange sArgs;
};

enum VulkanArgumentValueTraits : uint8_t {
  VULKAN_ARGUMENT_VALUES_NONE = 0,
  VULKAN_ARGUMENT_VALUES_FINITE_TARGS = 1u << 0,
  VULKAN_ARGUMENT_VALUES_ORDERED_TARG_PAIR = 1u << 1,
  // If present, TArg zero must be finite and strictly positive.
  VULKAN_ARGUMENT_VALUES_POSITIVE_TARG_ZERO = 1u << 2,
  // If present, TArg zero is a probability in [0, 1).
  VULKAN_ARGUMENT_VALUES_PROBABILITY_TARG_ZERO = 1u << 3,
  // A true first BArg is legal only when TArg zero is absent or zero. This
  // captures deterministic replay for stochastic training-mode contracts.
  VULKAN_ARGUMENT_VALUES_NONZERO_TARG_REQUIRES_FALSE_BARG = 1u << 4,
  // If present, an explicitly supplied first BArg must be true. This is used
  // by fully-writing contracts whose false form intentionally leaves output
  // storage uninitialized and therefore cannot participate in replay.
  VULKAN_ARGUMENT_VALUES_PRESENT_BARG_ZERO_TRUE = 1u << 5
};

struct VulkanArgumentContract {
  VulkanArgumentSignature alternatives[2];
  uint8_t alternativeCount = 0;
  uint8_t valueTraits = VULKAN_ARGUMENT_VALUES_NONE;
};

/**
 * Generic per-input storage roles. Inputs absent from all masks use the
 * schedule's ordinary payload type. Scalar-32 operands may be floating or
 * 32-bit integer; integer-32 and integer-64 operands must use the corresponding
 * integer storage width. Loaded integer-index operands may use either width,
 * with 64-bit storage admitted only when the physical device exposes
 * shaderInt64. Structural-index operands remain real descriptor bindings but
 * are never loaded, so framework-wide index tensors can use an inert i32 MemRef
 * without requiring shaderInt64.
 */
struct VulkanOperandTypeContract {
  uint16_t scalar32InputMask = 0;
  uint16_t integer32InputMask = 0;
  uint16_t integer64InputMask = 0;
  bool requireUniformSpecialInputs = false;
  uint16_t structuralIndexInputMask = 0;
  uint16_t integerIndexInputMask = 0;
  // Optional inputs the op treats as absent when they arrive as EMPTY arrays
  // (e.g. dot_product_attention_v2's mask/bias/scale-cache placeholders).
  // Admission accepts an empty array only at these indices; the recorder binds
  // a recorder-owned placeholder buffer for it, which the kernel never reads.
  uint16_t absentPlaceholderInputMask = 0;
  // Inputs the kernel writes in place (dot_product_attention_v2's decode KV
  // caches, mirroring helpers::kvInPlaceWriteBSHD). The recorder marks their
  // bindings written by the segment, so replay publishes the device bytes as
  // authoritative exactly like an output's.
  uint16_t inPlaceWrittenInputMask = 0;
  // Non-zero when the descriptor's inputs are a sequence of independent groups
  // of this many operands that share the frozen arguments (kv_scatter's
  // interleaved (static, present) pairs). The role masks then describe ONE
  // group and repeat for every group (vulkanOperandRolePosition), so a single
  // dispatch binds any number of groups. Only when a slot's bindings exceed
  // the device's storage-buffer descriptor limit
  // (vulkanMaxStorageBuffersPerDispatch) does an eager slot record as
  // consecutive balanced whole-group sub-slots against the same outputs.
  uint8_t independentInputGroupSize = 0;
  // Inputs the kernel loads through convertScalar into its accumulator (or an
  // index), so any integer or float storage is admitted, matching the CUDA
  // kernels templated over that operand's type: dot_product_attention_v2's
  // cache_position (any integer/float dtype) and its K/V caches (the query
  // dtype or INT8 with row scales), quantized_matmul's integer weights. The
  // carrier records each such input's signedness in nd4j.unsigned_input_mask.
  uint16_t convertedInputMask = 0;
};

enum VulkanKernelDTypeSupport : uint32_t {
  VULKAN_DTYPE_NONE = 0,
  VULKAN_DTYPE_FLOAT = 1u << 0,
  VULKAN_DTYPE_SIGNED_INT32 = 1u << 1,
  VULKAN_DTYPE_UNSIGNED_INT32 = 1u << 2,
  VULKAN_DTYPE_BOOL = 1u << 3,
  VULKAN_DTYPE_INDEX = 1u << 4,
  // 8/16-bit integers: narrow storage, i32 compute (the BOOL storage ABI).
  // Never set in a catalog entry; the recorder derives it per recipe.
  VULKAN_DTYPE_NARROW_INT = 1u << 5,
  // sd::DataType::FLOAT8 (OCP E4M3FN) / FLOAT8_E5M2: byte-packed minifloat
  // storage, decoded/encoded in-shader. Deliberately distinct from
  // VULKAN_DTYPE_FLOAT so ordinary float-only emitters (sigmoid, relu, ...)
  // do not silently admit raw FLOAT8 bytes as if they were IEEE floats.
  // Only emitters that implement the float8 bit codec may OR this in.
  VULKAN_DTYPE_FLOAT8 = 1u << 6
};

enum VulkanKernelLayoutSupport : uint32_t {
  VULKAN_LAYOUT_DENSE_C = 1u << 0,
  VULKAN_LAYOUT_DENSE_F = 1u << 1,
  VULKAN_LAYOUT_STRIDED_VIEW = 1u << 2,
  VULKAN_LAYOUT_BROADCAST = 1u << 3
};

/**
 * Vulkan-specific emitter properties that are not intrinsic ND4J OpTraits.
 *
 * Structural family selection still comes from each descriptor's addTraits.
 * These flags describe backend contracts shared by multiple descriptors; they
 * must not grow into an operation-name or one-bit-per-op table.
 */
enum VulkanKernelEmitterTraits : uint32_t {
  VULKAN_EMITTER_TRAIT_NONE = 0,
  VULKAN_EMITTER_TRAIT_FLOAT_RESULT = 1u << 2,
  VULKAN_EMITTER_TRAIT_INDEX_RESULT = 1u << 3,
  // Unary legacy predicates write BOOL while computing in the input domain.
  VULKAN_EMITTER_TRAIT_BOOLEAN_RESULT = 1u << 4,
  // Reduction axes are intrinsically the last dimension; an optional iArg is
  // keepDims rather than an axis list.
  VULKAN_EMITTER_TRAIT_IMPLICIT_LAST_AXIS = 1u << 7,
  // Statistical reduction accepts the framework bias-correction argument.
  VULKAN_EMITTER_TRAIT_BIAS_CORRECTION_ARGUMENT = 1u << 8,
  // Dispatch one invocation for each row selected by output dimension zero.
  VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM = 1u << 9,
  // Dispatch one invocation for every product of dimensions before the last.
  VULKAN_EMITTER_TRAIT_DISPATCH_OUTER_ROWS = 1u << 10,
  // Dispatch exactly one invocation for a whole-kernel copy/reduction schedule.
  VULKAN_EMITTER_TRAIT_DISPATCH_SINGLE = 1u << 11,
  // Dispatch rotary pairs, heads, and flattened batch/sequence as x/y/z.
  VULKAN_EMITTER_TRAIT_DISPATCH_ROTARY_GRID = 1u << 12,
  // Dispatch one invocation for each flattened batch/sequence row.
  VULKAN_EMITTER_TRAIT_DISPATCH_BATCH_SEQUENCE = 1u << 13,
  // Dispatch one invocation for each leading batch/head/query coordinate.
  VULKAN_EMITTER_TRAIT_DISPATCH_ATTENTION_QUERY = 1u << 14,
  // The replay-safe form has no tensor inputs; frozen descriptor arguments
  // fully determine the generated values and output shape.
  VULKAN_EMITTER_TRAIT_ARGUMENT_GENERATED = 1u << 15,
  // Accepts frozen boolean arguments that affect the emitted kernel contract.
  VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS = 1u << 16,
  // Accepts a positive floating epsilon used by numerical stabilization.
  VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER = 1u << 17,
  // Apply |x| before combining a reduction element.
  VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT = 1u << 18,
  // Apply x*x before combining a reduction element.
  VULKAN_EMITTER_TRAIT_SQUARE_INPUT = 1u << 19,
  // Divide a reduction accumulator by the selected element count.
  VULKAN_EMITTER_TRAIT_MEAN_FINALIZE = 1u << 20,
  // Apply sqrt to a completed reduction accumulator.
  VULKAN_EMITTER_TRAIT_SQRT_FINALIZE = 1u << 21,
  // NativeOpExecutioner reductions carry CUDA's full-rank TAD permutation:
  // non-reduced dimensions first, reduced dimensions as the trailing suffix.
  VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION = 1u << 22,
  // The emitted kernel consumes caller-owned RNG state through a replay-time
  // storage-buffer binding. State is refreshed before each submission and the
  // owning generator advances only after successful replay completion.
  VULKAN_EMITTER_TRAIT_RANDOM_STATE = 1u << 23,
  // Count reductions accumulate in the backend integer domain but always
  // materialize the NativeOpExecutioner INT64 result contract.
  VULKAN_EMITTER_TRAIT_COUNT_RESULT = 1u << 24,
  // Index reductions select the first matching element in logical traversal
  // order, independent of its value.
  VULKAN_EMITTER_TRAIT_INDEX_FIRST = 1u << 25,
  // Index reductions select the last matching element in logical traversal
  // order, independent of its value.
  VULKAN_EMITTER_TRAIT_INDEX_LAST = 1u << 26,
  // Raise |x| to the caller-supplied p before a norm reduction and apply 1/p
  // to the completed accumulator.
  VULKAN_EMITTER_TRAIT_P_NORM = 1u << 27,
  // The op descriptor declares boolean arguments the declarable
  // implementation never reads (keepDims arrives as a TArg); a FlatBuffers
  // round trip restores them as BArgs, so any count is accepted and ignored.
  VULKAN_EMITTER_TRAIT_UNREAD_BOOLEAN_ARGUMENTS = 1u << 28,
  // The emitted kernel(s) consume a small runtime parameter buffer instead
  // of baking scalars into kernel source text, so a parameter change (e.g.
  // a decode step's new seed/temperature, or an optimizer step's new Adam
  // bias-correction coefficients) never forces a pipeline recompile.
  // VulkanSegmentRecorder owns ONE generic mechanism for this (modeled on
  // VULKAN_EMITTER_TRAIT_RANDOM_STATE's RandomStateBinding): a
  // RuntimeParamsBinding device buffer is allocated once per recorded op in
  // recordOp()/recordTokenSamplerStages(), packed by the loweringContract's
  // own small packer function (vulkanPackRuntimeParamWords in
  // VulkanSegmentRecorder.cpp -- add one case per new contract there,
  // nothing else), and uploaded asynchronously on the replay stream by
  // prepareReplayInputs() before EVERY eager execute and replay: slot-backed
  // bindings (eager executor, captured plans) are repacked from the slot's
  // CURRENT args there; slot-less replay drivers (VulkanTokenSamplerSession)
  // stage new words through VulkanSegmentRecorder::updateRuntimeParamsWords()
  // first. Consumers: TOKEN_SAMPLER (VulkanTokenSampleParamWords) and
  // OPTIMIZER_UPDATER (per-iteration scalar coefficients: one f32 word or a
  // lo/hi f64 word pair each).
  VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS = 1u << 29
};

/**
 * Portable storage-buffer ABI for the framework's 128-bit RandomGenerator.
 * CUDA copies the complete object to device memory. Vulkan preserves the same
 * state while spelling it as four fixed-width words so shaders do not require
 * the optional Int64 capability and the byte order is platform independent.
 */
struct VulkanRandomStateWords {
  uint32_t rootLow;
  uint32_t rootHigh;
  uint32_t nodeLow;
  uint32_t nodeHigh;
};

inline constexpr size_t kVulkanRandomStateWordCount =
    sizeof(VulkanRandomStateWords) / sizeof(uint32_t);
inline constexpr size_t kVulkanRandomRootLowWord =
    offsetof(VulkanRandomStateWords, rootLow) / sizeof(uint32_t);
inline constexpr size_t kVulkanRandomNodeLowWord =
    offsetof(VulkanRandomStateWords, nodeLow) / sizeof(uint32_t);

static_assert(sizeof(VulkanRandomStateWords) == 2 * sizeof(uint64_t),
              "Vulkan RNG state ABI must preserve both 64-bit generator states");

/**
 * Runtime parameter buffer for the device-side token-sampler stages
 * (VulkanLoweringContract::TOKEN_SAMPLER / TokenSamplerToSpirv).
 *
 * Every scalar that can change between decode steps WITHOUT forcing a
 * pipeline recompile lives here: strategy, temperature, top-k/top-p/min-p,
 * penalties, typical-p, XTC, stop suppression, and the step RNG seed.
 * Kernel source depends only on (dtype, vocabSize, rows, historyCapacity,
 * workgroup size, grid), which are baked in at stage/record time. These
 * values are NOT push constants: a decode session pre-records its command
 * buffer once and replays it every step, and push-constant values are frozen
 * into the recorded command buffer, so per-step values must live in a buffer
 * the host rewrites between submits -- a seed or sampling
 * config change updates only this buffer and never recompiles a kernel
 * (approved design: vulkan_sampler_design.md section 3.2, "Parameters live
 * in a device buffer, not in the kernel source").
 *
 * The step RNG root is carried as two 32-bit words (seedLow/seedHigh) for
 * the same reason VulkanRandomStateWords splits its 64-bit states: shaders
 * need no shaderInt64 capability. tokenSampleUniform (token_sample_semantics.h)
 * only ever mixes the low 32 bits of its root seed, so seedLow alone is
 * bit-exact with the host/CPU/CUDA draw for any seed value truncated to
 * 32 bits; seedHigh is carried for ABI symmetry with VulkanRandomStateWords
 * and is not read by the current shaders.
 *
 * Every field is a 4-byte scalar (uint32_t or float) with no vector/struct
 * members, so std430 storage-buffer layout has zero inter-member padding and
 * this struct's byte layout can be memcpy'd directly into the bound buffer.
 */
struct VulkanTokenSampleParamWords {
  uint32_t seedLow;
  uint32_t seedHigh;

  uint32_t strategy;             // TokenSampleStrategy; only GREEDY/SAMPLE ever reach the device
  uint32_t temperatureIsGreedy;  // 1 when temperature<=0: bypass penalties/filters/top-k/top-p,
                                  // matching cpu/token_sample.cpp's tokenSamplePolicy GREEDY branch
  float invTemp;                  // tokenSampleInverseTemperature(temperature)

  uint32_t topK;                 // 0 = off
  float topP;                     // <=0 or >=1 = off

  uint32_t minPEnabled;
  float logMinP;                  // tokenSampleMinPLogThreshold(minP)

  uint32_t penaltiesEnabled;
  float repPenalty;
  float freqPenalty;
  float presPenalty;

  uint32_t typicalPEnabled;
  float typicalP;

  uint32_t xtcEnabled;
  float xtcProbability;
  float xtcThreshold;

  uint32_t minNewTokens;
  uint32_t generatedOffset;       // config.generatedTokenOffset for this step
  uint32_t countsReset;           // kPenalties: rebuild the counts histogram from ids this step
  uint32_t historyLength;         // kPenalties: ids read on a countsReset step, clamped to the
                                  // ids memref's static length (kVulkanTokenSampleWholeHistory
                                  // = every id). The decode session binds ONE fixed-capacity
                                  // prompt buffer and passes the live length here, so a longer
                                  // history never changes the recorded kernels.

  uint32_t stopCount;            // live ids in the trailing stop-id block
};

// historyLength value that reads the whole ids operand (eager sampling_penalties,
// whose ids array is exactly the history).
inline constexpr uint32_t kVulkanTokenSampleWholeHistory = 0xFFFFFFFFu;

// Fixed prompt-history capacity (ids) of the decode-session penalty kernel. It
// is part of the recorded module (the ids memref shape), so generation and
// runtime agree on it for every history length; the live length is the
// runtime historyLength word. 2^20 INT64 ids = 8 MiB, allocated only by a
// session whose policy enables penalties, and above every shipped model
// context. A longer history is rejected with an explicit error.
inline constexpr int64_t kVulkanDecodeSamplerHistoryCapacity = int64_t{1} << 20;

// Words of the fixed VulkanTokenSampleParamWords header. The runtime params
// buffer is this header FOLLOWED by the device-resident stop-id block, so the
// buffer is kVulkanTokenSampleParamWordCount + capacity words long.
inline constexpr size_t kVulkanTokenSampleParamWordCount =
    sizeof(VulkanTokenSampleParamWords) / sizeof(uint32_t);

static_assert(sizeof(VulkanTokenSampleParamWords) % sizeof(uint32_t) == 0,
              "Vulkan token-sampler parameter buffer must be whole 32-bit words");

// First word of the stop-id block (directly after the header).
inline constexpr size_t kVulkanTokenSampleStopIdsWord = kVulkanTokenSampleParamWordCount;

// Smallest stop-id block. Like CUDA (which takes any number of stop ids)
// there is NO upper bound on the id count: the block grows to the next power
// of two, so the kernel source -- which bakes only the block size, through
// the params memref shape -- changes once per doubling, never per id count.
// Ids are stored ascending and distinct (vulkanPackTokenSampleParamWords) so
// the stages test a column with a log2(capacity)-step binary search
// (VulkanOpLowerings.cpp samplerIsStop) instead of a linear scan.
inline constexpr uint64_t kVulkanTokenSampleMinStopIdCapacity = 64;

inline uint64_t vulkanTokenSampleStopIdCapacity(uint64_t stopIdCount) {
  uint64_t capacity = kVulkanTokenSampleMinStopIdCapacity;
  while (capacity < stopIdCount) capacity <<= 1;
  return capacity;
}

// True for a params buffer of header + a power-of-two stop-id block of at
// least kVulkanTokenSampleMinStopIdCapacity words.
inline bool vulkanTokenSampleParamWordCountValid(uint64_t wordCount) {
  if (wordCount < kVulkanTokenSampleParamWordCount + kVulkanTokenSampleMinStopIdCapacity) {
    return false;
  }
  const uint64_t capacity = wordCount - kVulkanTokenSampleParamWordCount;
  return (capacity & (capacity - 1)) == 0;
}

// The one packer of the token-sampler runtime params buffer (the eager /
// plan packer in VulkanSegmentRecorder.cpp and the decode session in
// helpers/vulkan/token_sample.cpp both call it): `header` followed by
// `stopIds` sorted ascending and de-duplicated (a repeated id masks its column
// once on CPU/CUDA too) in a block sized for max(capacityHint, ids). The
// caller passes only ids that can name a column (CPU/CUDA skip the others);
// header.stopCount is overwritten with the distinct id count. Unused block
// words are zero and never read (the search is bounded by stopCount).
//
// In-place form: sorts/de-duplicates `stopIds` in place and writes the packed
// buffer into `out`, reusing both vectors' storage. The decode session packs
// every step through this so a step allocates nothing once the buffers have
// reached their (fixed per decode) size.
inline void vulkanPackTokenSampleParamWordsInto(VulkanTokenSampleParamWords header,
                                                std::vector<uint32_t>& stopIds,
                                                uint64_t capacityHint,
                                                std::vector<uint32_t>& out) {
  std::sort(stopIds.begin(), stopIds.end());
  stopIds.erase(std::unique(stopIds.begin(), stopIds.end()), stopIds.end());
  header.stopCount = static_cast<uint32_t>(stopIds.size());
  const uint64_t capacity = vulkanTokenSampleStopIdCapacity(
      std::max<uint64_t>(capacityHint, static_cast<uint64_t>(stopIds.size())));
  out.assign(kVulkanTokenSampleParamWordCount + static_cast<size_t>(capacity), 0u);
  std::memcpy(out.data(), &header, sizeof(header));
  std::copy(stopIds.begin(), stopIds.end(), out.begin() + kVulkanTokenSampleStopIdsWord);
}

inline std::vector<uint32_t> vulkanPackTokenSampleParamWords(VulkanTokenSampleParamWords header,
                                                             std::vector<uint32_t> stopIds,
                                                             uint64_t capacityHint) {
  std::vector<uint32_t> words;
  vulkanPackTokenSampleParamWordsInto(header, stopIds, capacityHint, words);
  return words;
}

/**
 * Stage kinds for the device-side token sampler, shaped like the CUDA
 * sampler kernels (helpers/cuda/token_sample.cu, sampling_penalties.cu):
 * ONE multi-invocation workgroup per row, a vocab-strided per-invocation
 * loop, and workgroup-memory block reductions -- no partial/finalize
 * kernel pairs, no global scratch for intermediate row statistics.
 *
 * Every stage is its own linalg.generic carrier op lowered by
 * VulkanOpLowerings.cpp's TokenSamplerToSpirv to exactly one gpu.launch and
 * recorded by VulkanSegmentRecorder.cpp through the ordinary
 * one-pipeline/one-dispatch machinery (VulkanReplayHandle::acquirePipeline,
 * a pinned VulkanPipelineCache::acquire, + recordDispatch). The carrier bakes:
 *   nd4j.workgroup_size  invocations per workgroup, from
 *                        vulkanWorkgroupSize(caps, 256, bytesPerInvocation)
 *                        clamped so the stage's workgroup memory fits
 *                        maxComputeSharedMemorySize (never hardcoded)
 *   nd4j.sampler_grid    workgroups dispatched; = min(rows, 65535,
 *                        maxComputeWorkGroupCount[0]); every workgroup
 *                        grid-strides over rows (row += grid) so any row
 *                        count is covered by one dispatch
 * Every numeric knob a decode step can retune (seed, temperature, topK, topP,
 * minP, penalties, typicalP, xtc, stop ids, counts reset, history length) is read from the
 * runtime VulkanTokenSampleParamWords buffer, so retuning never changes which
 * stages are recorded and never recompiles a kernel.
 *
 * Dispatch counts per logical op (CUDA launch structure):
 *   greedy token_sample            1 (kGreedy)
 *   sampling token_sample          1 (kSampleSelect: temperature, top-k,
 *                                    softmax, top-p, CDF pick in one kernel)
 *   sampling_penalties             1 (kPenalties: history histogram and
 *                                    min-p folded in)
 *   typical_p_filter               1 (kTypicalP)
 *   xtc_filter                     1 (kXtc)
 * The decode session records the configured filters (kPenalties, or kMinP
 * when min-p is configured without penalties; kTypicalP; kXtc) followed by
 * kGreedy or kSampleSelect; stop-id suppression is folded into the first stage that
 * reads the logits, and the session's resident token-history counts are
 * appended by the selecting stage's leader invocation.
 */
enum class VulkanTokenSamplerStage : int32_t {
  // ins [logits, params], outs [result]. Block argmax with the
  // greedyTakeOther tie/absent-candidate contract (ties keep the lowest
  // index). Optional stop-id suppression and counts append.
  kGreedy = 0,
  // ins [logits, params], outs [result]. One kernel per row mirroring CUDA
  // tempTopKTopPSampleKernel (cuda/token_sample.cu) phase by phase in CUDA's
  // AccType<T> (f64 for f64 logits, f32 otherwise): stop suppression (a stop
  // column reads as -infOrMax<T>), tv = saturate(logit * invTemp), block rowMax, exact
  // top-k as an MSB-first bitwise threshold over the order-preserving key
  // (32-bit, or 64-bit for f64; ties kept), sumK of sd_exp(tv - rowMax) over
  // the survivors, top-p as a 32-step weight-threshold bisection on [0, 1],
  // the kept mass, then the index-order CDF pick against
  // target = tokenSampleUniform(root,row,1) * keptMass with the
  // greedyTakeOther kept-argmax fallback (V when nothing is kept). Every block
  // sum is CUDA's shared-memory tree. Optional counts append.
  kSampleSelect = 1,
  // ins [logits, ids, params], outs [logits', counts]. Owner-computes token
  // history histogram in workgroup-local ownership (column c belongs to
  // invocation c mod workgroup_size, so no atomics and no global barrier),
  // then (CUDA order) stop suppression, repetition/frequency/presence
  // penalties, followed by the min-p filter in the same dispatch whenever the
  // runtime minPEnabled word is set.
  kPenalties = 2,
  // ins [logits, params], outs [logits']. AccType<T> block max, keep iff
  // (float)(v - max) >= logMinP. Decode session only (min-p without
  // penalties).
  kMinP = 3,
  // ins [logits, params], outs [logits']. CUDA typicalPFilterKernel: AccType<T>
  // block max, sumExp, entropy, 48-step bisection of the deviation threshold,
  // mask dev > thr + 1e-6.
  kTypicalP = 4,
  // ins [logits, params], outs [logits']. CUDA xtcFilterKernel: per-row gate
  // draw, AccType<T> block max, sumExp, qualifying count and the (p, column)
  // argmin under tokenSampleXtcTakeOther (equal p keeps the LOWEST column, in
  // lanes and tree alike), mask.
  kXtc = 5,
};

/**
 * One canonical descriptor-hash registration.
 *
 * traits is copied from the concrete op's own addTraits/registerTypes result;
 * this catalogue never consults or populates OpTraitsTable.cpp.
 */
struct SD_LIB_EXPORT VulkanKernelEmitterInfo {
  sd::LongType descriptorHash;
  uint32_t traits;
  VulkanKernelRecipe recipe;
  // Derived from descriptor traits and an explicit reusable lowering contract.
  VulkanKernelFamily family;
  VulkanLoweringContract loweringContract;
  VulkanArgumentSchema argumentSchema;
  uint32_t emitterTraits;
  uint32_t dtypeSupport;
  uint32_t layoutSupport;
  // Descriptor-declared minimum arities are copied from the concrete op and
  // used wherever the native descriptor already expresses the ABI.
  int16_t descriptorMinimumInputs;
  int16_t descriptorMinimumOutputs;
  int16_t descriptorMinimumTArgs;
  int16_t descriptorMinimumIArgs;
  // Optional generic alternatives for ABIs the native descriptor cannot
  // express (for example, tensor operands versus frozen scalar operands).
  VulkanArgumentContract argumentContract;
  // Generic per-input storage roles used by validation, textual MLIR selection,
  // and dialect lowering. Empty masks mean the schedule's ordinary payload role.
  VulkanOperandTypeContract operandTypeContract;
  // Primary-input rank, except for zero-input constant generators where these
  // bounds describe the output rank.
  int16_t minimumRank;
  int16_t maximumRank;  // -1 means framework maximum rank
};

/** Classify a registered emitter from the op's own descriptor traits. */
SD_LIB_EXPORT VulkanKernelFamily vulkanKernelFamily(
    const VulkanKernelEmitterInfo& emitter);

inline bool hasVulkanEmitterTrait(const VulkanKernelEmitterInfo& emitter,
                                  uint32_t trait) {
  return (emitter.emitterTraits & trait) == trait;
}

inline bool hasVulkanOpTrait(const VulkanKernelEmitterInfo& emitter,
                             uint32_t trait) {
  return (emitter.traits & trait) == trait;
}

inline bool vulkanArgumentCountMatches(
    const VulkanArgumentCountRange& range, int count) {
  return count >= range.minimum &&
         (range.maximum < 0 || count <= range.maximum);
}

inline bool vulkanArgumentSignatureMatches(
    const VulkanArgumentSignature& signature, int numInputs, int numOutputs,
    int numTArgs, int numIArgs, int numBArgs, int numDArgs, int numSArgs) {
  return vulkanArgumentCountMatches(signature.inputs, numInputs) &&
         vulkanArgumentCountMatches(signature.outputs, numOutputs) &&
         vulkanArgumentCountMatches(signature.tArgs, numTArgs) &&
         vulkanArgumentCountMatches(signature.iArgs, numIArgs) &&
         vulkanArgumentCountMatches(signature.bArgs, numBArgs) &&
         vulkanArgumentCountMatches(signature.dArgs, numDArgs) &&
         vulkanArgumentCountMatches(signature.sArgs, numSArgs);
}

inline bool vulkanArgumentContractMatches(
    const VulkanKernelEmitterInfo& emitter, int numInputs, int numOutputs,
    int numTArgs, int numIArgs, int numBArgs, int numDArgs, int numSArgs) {
  if (emitter.argumentContract.alternativeCount == 0) return true;
  for (uint8_t i = 0; i < emitter.argumentContract.alternativeCount; ++i) {
    if (vulkanArgumentSignatureMatches(
            emitter.argumentContract.alternatives[i], numInputs, numOutputs,
            numTArgs, numIArgs, numBArgs, numDArgs, numSArgs)) {
      return true;
    }
  }
  return false;
}

inline bool vulkanArgumentContractAcceptsInputCount(
    const VulkanKernelEmitterInfo& emitter, int numInputs) {
  for (uint8_t i = 0; i < emitter.argumentContract.alternativeCount; ++i) {
    if (vulkanArgumentCountMatches(
            emitter.argumentContract.alternatives[i].inputs, numInputs)) {
      return true;
    }
  }
  return false;
}

inline bool vulkanArgumentContractAcceptsTensorCounts(
    const VulkanKernelEmitterInfo& emitter, int numInputs, int numOutputs) {
  if (emitter.argumentContract.alternativeCount == 0) return true;
  for (uint8_t i = 0; i < emitter.argumentContract.alternativeCount; ++i) {
    const auto& signature = emitter.argumentContract.alternatives[i];
    if (vulkanArgumentCountMatches(signature.inputs, numInputs) &&
        vulkanArgumentCountMatches(signature.outputs, numOutputs)) {
      return true;
    }
  }
  return false;
}

inline bool vulkanArgumentContractAcceptsBooleanArguments(
    const VulkanKernelEmitterInfo& emitter) {
  for (uint8_t i = 0; i < emitter.argumentContract.alternativeCount; ++i) {
    const auto& range = emitter.argumentContract.alternatives[i].bArgs;
    if (range.maximum < 0 || range.maximum > 0) return true;
  }
  return false;
}

inline bool hasVulkanMixedOperandTypeContract(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.operandTypeContract.scalar32InputMask != 0 ||
         emitter.operandTypeContract.integer32InputMask != 0 ||
         emitter.operandTypeContract.integer64InputMask != 0 ||
         emitter.operandTypeContract.integerIndexInputMask != 0 ||
         emitter.operandTypeContract.convertedInputMask != 0;
}

/**
 * Width of every VulkanOperandTypeContract role mask. This bounds only the
 * input POSITIONS a role can name, never the number of inputs a recorded
 * kernel binds: inputs at or past this position carry no special role (they
 * use the payload type), and grouped emitters address roles per group
 * position. The bindings one dispatch may carry are bounded by the device's
 * queried storage-buffer descriptor limits (vulkanMaxStorageBuffersPerDispatch).
 */
constexpr unsigned kVulkanOperandRoleMaskBits = 16;

/**
 * Role-mask position of a descriptor input: the input index itself, or its
 * position within its group for an emitter whose inputs are independent
 * groups sharing one role layout (independentInputGroupSize).
 */
inline unsigned vulkanOperandRolePosition(
    const VulkanKernelEmitterInfo& emitter, unsigned inputIndex) {
  const unsigned group = emitter.operandTypeContract.independentInputGroupSize;
  return group > 0 ? inputIndex % group : inputIndex;
}

/** Whether a role mask names the given descriptor input. */
inline bool vulkanInputHasRole(const VulkanKernelEmitterInfo& emitter,
                               uint16_t roleMask, unsigned inputIndex) {
  const unsigned position = vulkanOperandRolePosition(emitter, inputIndex);
  return position < kVulkanOperandRoleMaskBits &&
         (roleMask & (uint16_t{1} << position)) != 0;
}

inline bool vulkanInputUsesConvertedStorage(
    const VulkanKernelEmitterInfo& emitter, unsigned inputIndex) {
  return vulkanInputHasRole(
      emitter, emitter.operandTypeContract.convertedInputMask, inputIndex);
}

inline bool hasVulkanStructuralIndexOperands(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.operandTypeContract.structuralIndexInputMask != 0;
}

inline bool vulkanInputUsesScalar32Storage(
    const VulkanKernelEmitterInfo& emitter, unsigned inputIndex) {
  return vulkanInputHasRole(
      emitter, emitter.operandTypeContract.scalar32InputMask, inputIndex);
}

inline bool vulkanInputUsesInteger32Storage(
    const VulkanKernelEmitterInfo& emitter, unsigned inputIndex) {
  return vulkanInputHasRole(
      emitter, emitter.operandTypeContract.integer32InputMask, inputIndex);
}

inline bool vulkanInputUsesInteger64Storage(
    const VulkanKernelEmitterInfo& emitter, unsigned inputIndex) {
  return vulkanInputHasRole(
      emitter, emitter.operandTypeContract.integer64InputMask, inputIndex);
}

inline bool vulkanInputUsesIntegerIndexStorage(
    const VulkanKernelEmitterInfo& emitter, unsigned inputIndex) {
  return vulkanInputHasRole(
      emitter, emitter.operandTypeContract.integerIndexInputMask, inputIndex);
}

inline bool vulkanInputIsStructuralIndex(
    const VulkanKernelEmitterInfo& emitter, unsigned inputIndex) {
  return vulkanInputHasRole(
      emitter, emitter.operandTypeContract.structuralIndexInputMask,
      inputIndex);
}

inline bool vulkanInputIsWrittenInPlace(
    const VulkanKernelEmitterInfo& emitter, unsigned inputIndex) {
  return vulkanInputHasRole(
      emitter, emitter.operandTypeContract.inPlaceWrittenInputMask,
      inputIndex);
}

inline bool vulkanInputIsAbsentPlaceholder(
    const VulkanKernelEmitterInfo& emitter, unsigned inputIndex) {
  return vulkanInputHasRole(
      emitter, emitter.operandTypeContract.absentPlaceholderInputMask,
      inputIndex);
}

/**
 * Trait/schema-derived schedules used by validation, textual MLIR, and SPIR-V
 * lowering. These deliberately encode no descriptor hash or operation name.
 */
inline bool usesBatchedMatrixListSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::MATMUL &&
         emitter.descriptorMinimumInputs < 0 &&
         emitter.descriptorMinimumOutputs < 0 &&
         emitter.descriptorMinimumIArgs == 2 &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_MATMUL |
                          sd::ops::OP_TRAIT_EXTERNAL_WORKSPACE |
                          sd::ops::OP_TRAIT_FULLY_WRITING) &&
         emitter.loweringContract == VulkanLoweringContract::DEFAULT;
}

inline bool usesDenseMatrixProductSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::MATMUL &&
         hasVulkanOpTrait(emitter, sd::ops::OP_TRAIT_MATMUL) &&
         emitter.loweringContract == VulkanLoweringContract::DEFAULT &&
         !usesBatchedMatrixListSchedule(emitter);
}

inline bool usesIndexedTadMovementSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_DATA_DEPENDENT) &&
         hasVulkanEmitterTrait(
             emitter, VULKAN_EMITTER_TRAIT_DISPATCH_SINGLE) &&
         emitter.loweringContract ==
             VulkanLoweringContract::INDEXED_TAD_MOVEMENT &&
         emitter.argumentSchema == VulkanArgumentSchema::NONE;
}

inline bool usesLinearConcatSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_CONCAT |
                          sd::ops::OP_TRAIT_FULLY_WRITING) &&
         emitter.argumentSchema == VulkanArgumentSchema::SINGLE_IARG;
}

inline bool usesVariadicAxisConcatSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(emitter, sd::ops::OP_TRAIT_CONCAT) &&
         emitter.argumentSchema == VulkanArgumentSchema::AXES_IARGS;
}

inline bool usesAxisIndexedLookupSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_FULLY_WRITING |
                          sd::ops::OP_TRAIT_GATHER) &&
         emitter.argumentSchema == VulkanArgumentSchema::AXES_IARGS;
}

inline bool usesModeIndexedLookupSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_FULLY_WRITING |
                          sd::ops::OP_TRAIT_GATHER) &&
         emitter.argumentSchema == VulkanArgumentSchema::SINGLE_IARG;
}

inline bool usesIndexedLookupSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return usesAxisIndexedLookupSchedule(emitter) ||
         usesModeIndexedLookupSchedule(emitter);
}

inline bool usesMultiOutputPartitionSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_FULLY_WRITING |
                          sd::ops::OP_TRAIT_SPLIT) &&
         emitter.argumentSchema == VulkanArgumentSchema::AXES_IARGS;
}

inline bool usesOutputShapeBroadcastSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_TILE |
                          sd::ops::OP_TRAIT_FULLY_WRITING |
                          sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) &&
         emitter.loweringContract == VulkanLoweringContract::DEFAULT &&
         emitter.argumentSchema == VulkanArgumentSchema::NONE &&
         vulkanInputIsStructuralIndex(emitter, 1);
}

inline bool usesAxisPartitionSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(emitter, sd::ops::OP_TRAIT_SPLIT_V) &&
         emitter.argumentSchema == VulkanArgumentSchema::SINGLE_IARG;
}

inline bool usesRowwiseEpsilonNormalizationSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::NORMALIZATION &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_NORMALIZATION |
                          sd::ops::OP_TRAIT_FULLY_WRITING) &&
         emitter.loweringContract == VulkanLoweringContract::DEFAULT &&
         hasVulkanEmitterTrait(
             emitter, VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM |
                          VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER) &&
         emitter.argumentSchema == VulkanArgumentSchema::EPSILON;
}

inline bool usesMultiOutputNormalizationSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::NORMALIZATION &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_NORMALIZATION |
                          sd::ops::OP_TRAIT_FULLY_WRITING) &&
         emitter.loweringContract == VulkanLoweringContract::DEFAULT &&
         emitter.argumentSchema ==
             VulkanArgumentSchema::OPTIONAL_FINITE_SCALAR;
}

inline bool usesNormalizationGradientSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  const bool supportedDispatch =
      hasVulkanEmitterTrait(
          emitter, VULKAN_EMITTER_TRAIT_DISPATCH_OUTER_ROWS) ||
      hasVulkanEmitterTrait(emitter, VULKAN_EMITTER_TRAIT_DISPATCH_SINGLE);
  return emitter.family == VulkanKernelFamily::NORMALIZATION &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_NORMALIZATION |
                          sd::ops::OP_TRAIT_FULLY_WRITING |
                          sd::ops::OP_TRAIT_BACKWARD) &&
         emitter.loweringContract == VulkanLoweringContract::DEFAULT &&
         hasVulkanEmitterTrait(
             emitter, VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER) &&
         emitter.argumentSchema == VulkanArgumentSchema::EPSILON &&
         supportedDispatch;
}

inline bool usesBatchwiseNormalizationSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::NORMALIZATION &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_NORMALIZATION |
                          sd::ops::OP_TRAIT_FULLY_WRITING) &&
         !hasVulkanOpTrait(emitter, sd::ops::OP_TRAIT_BACKWARD) &&
         emitter.loweringContract == VulkanLoweringContract::DEFAULT &&
         hasVulkanEmitterTrait(
             emitter, VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER) &&
         !hasVulkanEmitterTrait(
             emitter, VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM) &&
         emitter.argumentSchema == VulkanArgumentSchema::EPSILON;
}

inline bool usesBroadcastBinarySchedule(
    const VulkanKernelEmitterInfo& emitter) {
  const bool intrinsicBroadcastSemantics =
      hasVulkanOpTrait(emitter, sd::ops::OP_TRAIT_ACTIVATION) ||
      vulkanArgumentContractAcceptsBooleanArguments(emitter);
  return emitter.family == VulkanKernelFamily::ELEMENTWISE_BINARY &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_BINARY_ELEMENTWISE |
                          sd::ops::OP_TRAIT_FULLY_WRITING) &&
         !hasVulkanOpTrait(emitter, sd::ops::OP_TRAIT_BACKWARD) &&
         emitter.loweringContract == VulkanLoweringContract::DEFAULT &&
         intrinsicBroadcastSemantics;
}

inline bool usesWindowTransformSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_FULLY_WRITING) &&
         emitter.loweringContract == VulkanLoweringContract::DEFAULT &&
         emitter.argumentSchema ==
             VulkanArgumentSchema::WINDOW_GEOMETRY_IARGS;
}

inline bool usesCachedRotarySchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_FULLY_WRITING) &&
         emitter.loweringContract == VulkanLoweringContract::DEFAULT &&
         hasVulkanEmitterTrait(
             emitter, VULKAN_EMITTER_TRAIT_DISPATCH_ROTARY_GRID);
}

inline bool usesRankPermutationSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         emitter.argumentSchema == VulkanArgumentSchema::PERMUTATION_AXES;
}

inline bool usesDefaultReversePermutationSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return usesRankPermutationSchedule(emitter) &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_FULLY_WRITING) &&
         !hasVulkanOpTrait(emitter, sd::ops::OP_TRAIT_VIEW_PRODUCING);
}

inline bool usesExplicitPermutationSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return usesRankPermutationSchedule(emitter) &&
         hasVulkanOpTrait(emitter, sd::ops::OP_TRAIT_VIEW_PRODUCING);
}

inline bool usesReshapeCopySchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_VIEW_PRODUCING |
                          sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_FULLY_WRITING |
                          sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE |
                          sd::ops::OP_TRAIT_DATA_DEPENDENT) &&
         emitter.loweringContract == VulkanLoweringContract::LINEAR_COPY &&
         emitter.argumentSchema == VulkanArgumentSchema::NONE;
}

inline bool usesStructuralShapeCopySchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.family == VulkanKernelFamily::DATA_MOVEMENT &&
         hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                          sd::ops::OP_TRAIT_FULLY_WRITING |
                          sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) &&
         !usesReshapeCopySchedule(emitter) &&
         emitter.loweringContract == VulkanLoweringContract::LINEAR_COPY &&
         emitter.argumentSchema == VulkanArgumentSchema::NONE;
}

inline bool usesSameShapeCopySchedule(
    const VulkanKernelEmitterInfo& emitter) {
  const bool copySemantic =
      hasVulkanOpTrait(
          emitter, sd::ops::OP_TRAIT_DATA_MOVEMENT |
                       sd::ops::OP_TRAIT_FULLY_WRITING) ||
      hasVulkanOpTrait(
          emitter, sd::ops::OP_TRAIT_IDENTITY |
                       sd::ops::OP_TRAIT_FULLY_WRITING);
  return emitter.loweringContract == VulkanLoweringContract::LINEAR_COPY &&
         emitter.argumentSchema == VulkanArgumentSchema::NONE &&
         !hasVulkanOpTrait(
             emitter, sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) &&
         copySemantic;
}

inline bool usesTrailingPayloadCopySchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return usesSameShapeCopySchedule(emitter) &&
         hasVulkanOpTrait(emitter, sd::ops::OP_TRAIT_BACKWARD);
}

inline bool usesStructuredComputeSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.loweringContract == VulkanLoweringContract::FUSED_LLM ||
         emitter.loweringContract == VulkanLoweringContract::TRIANGULAR_SOLVE ||
         usesNormalizationGradientSchedule(emitter) ||
         usesBatchwiseNormalizationSchedule(emitter) ||
         usesBroadcastBinarySchedule(emitter) ||
         usesWindowTransformSchedule(emitter);
}

inline bool usesContractMovementSchedule(
    const VulkanKernelEmitterInfo& emitter) {
  return emitter.loweringContract == VulkanLoweringContract::LINEAR_COPY ||
         usesLinearConcatSchedule(emitter) ||
         usesOutputShapeBroadcastSchedule(emitter) ||
         usesAxisPartitionSchedule(emitter);
}

/** True when the descriptor freezes scalar values into the emitted kernel. */
inline bool hasVulkanScalarArgumentSchema(
    const VulkanKernelEmitterInfo& emitter) {
  if (emitter.argumentSchema == VulkanArgumentSchema::OPTIONAL_SCALAR ||
      emitter.argumentSchema == VulkanArgumentSchema::OPTIONAL_SCALAR_PAIR ||
      emitter.argumentSchema == VulkanArgumentSchema::OPTIONAL_FINITE_SCALAR) {
    return true;
  }
  for (uint8_t i = 0; i < emitter.argumentContract.alternativeCount; ++i) {
    const auto& range = emitter.argumentContract.alternatives[i].tArgs;
    if (range.minimum > 0 || range.maximum < 0 || range.maximum > 0) {
      return true;
    }
  }
  return false;
}

/** Find the canonical emitter registration for a descriptor hash. */
SD_LIB_EXPORT const VulkanKernelEmitterInfo* findVulkanKernelEmitter(
    sd::LongType descriptorHash);

/** Stable catalogue used by coverage tests and diagnostics. */
SD_LIB_EXPORT const std::vector<VulkanKernelEmitterInfo>&
getVulkanKernelEmitterCatalog();

/** Find emitter metadata for a canonical typed NativeOpExecutioner identity. */
SD_LIB_EXPORT const VulkanKernelEmitterInfo*
findVulkanLegacyKernelEmitter(VulkanLegacyOpFamily family, int opNum);

/** Stable typed-legacy emitter catalogue used by coverage tests. */
SD_LIB_EXPORT const std::vector<VulkanKernelEmitterInfo>&
getVulkanLegacyKernelEmitterCatalog();

/**
 * Equation recipe for a canonical legacy identity. Legacy descriptors are
 * catalogued as LEGACY_GENERIC, so the recorder (which freezes the equation's
 * scalar parameters) and the lowering (which emits the equation) must both
 * resolve the concrete recipe here rather than from the emitter entry.
 */
SD_LIB_HIDDEN VulkanKernelRecipe vulkanLegacySemanticRecipe(
    VulkanLegacyOpFamily family, int opNum);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
#endif  // LIBND4J_VULKAN_KERNEL_EMITTER_CATALOG_H
