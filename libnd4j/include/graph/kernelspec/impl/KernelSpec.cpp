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

#include <graph/kernelspec/ContractTemplates.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/IntegralFloatBodySignature.h>
#include <graph/kernelspec/IntegralRangeFold.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelDTypeBits.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelSpecFusedMembers.h>
#include <graph/kernelspec/KernelSpecSideLoader.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/LossReductionContract.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/PromotedValueOutputSignature.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RecurrentScanContract.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/StagedFloatOutputSignature.h>
#include <graph/kernelspec/WidenedScalarSignature.h>
#include <graph/reference/ReferenceLaneHarness.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <loops/legacy_ops.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace sd {
namespace kernelspec {

const char* kernelCategoryName(KernelCategory c) {
  switch (c) {
    case KernelCategory::UNARY_ELEMENTWISE: return "UNARY_ELEMENTWISE";
    case KernelCategory::BINARY_ELEMENTWISE: return "BINARY_ELEMENTWISE";
    case KernelCategory::TERNARY_ELEMENTWISE: return "TERNARY_ELEMENTWISE";
    case KernelCategory::COMPARISON: return "COMPARISON";
    case KernelCategory::LOGICAL: return "LOGICAL";
    case KernelCategory::REDUCTION: return "REDUCTION";
    case KernelCategory::SCAN: return "SCAN";
    case KernelCategory::IDENTITY: return "IDENTITY";
    case KernelCategory::MATMUL: return "MATMUL";
    case KernelCategory::NORMALIZATION: return "NORMALIZATION";
    case KernelCategory::CAST: return "CAST";
    case KernelCategory::FUSED_ATTENTION: return "FUSED_ATTENTION";
    case KernelCategory::SHAPE_MANIPULATION: return "SHAPE_MANIPULATION";
    case KernelCategory::DATA_MOVEMENT: return "DATA_MOVEMENT";
    case KernelCategory::ORDER: return "ORDER";
    case KernelCategory::CONSTANT_GENERATION: return "CONSTANT_GENERATION";
    case KernelCategory::CONVOLUTION: return "CONVOLUTION";
    case KernelCategory::ROPE: return "ROPE";
    case KernelCategory::LINEAR_SOLVE: return "LINEAR_SOLVE";
    case KernelCategory::FUSED_LLM: return "FUSED_LLM";
    case KernelCategory::CONTROL: return "CONTROL";
    case KernelCategory::LIST: return "LIST";
    case KernelCategory::HOST_EFFECT: return "HOST_EFFECT";
    case KernelCategory::SHAPE_MAPPED_ELEMENTWISE: return "SHAPE_MAPPED_ELEMENTWISE";
    case KernelCategory::SPECTRAL: return "SPECTRAL";
    case KernelCategory::UNSUPPORTED: return "UNSUPPORTED";
  }
  return "?";
}

uint64_t kernelCategoryTrait(KernelCategory c) {
  switch (c) {
    case KernelCategory::UNARY_ELEMENTWISE: return ops::OP_TRAIT_UNARY_ELEMENTWISE;
    case KernelCategory::BINARY_ELEMENTWISE: return ops::OP_TRAIT_BINARY_ELEMENTWISE;
    case KernelCategory::TERNARY_ELEMENTWISE: return ops::OP_TRAIT_TERNARY_ELEMENTWISE;
    case KernelCategory::COMPARISON: return ops::OP_TRAIT_COMPARISON;
    case KernelCategory::LOGICAL: return ops::OP_TRAIT_LOGICAL;
    case KernelCategory::REDUCTION: return ops::OP_TRAIT_REDUCTION;
    // cumsum/cumprod/cumsum_bp already declare OP_TRAIT_REDUCTION (the fold
    // is still a monoid combine, just shape-preserving instead of
    // collapsing to one value), so SCAN shares REDUCTION's trait bit.
    case KernelCategory::SCAN: return ops::OP_TRAIT_REDUCTION;
    case KernelCategory::MATMUL: return ops::OP_TRAIT_MATMUL;
    case KernelCategory::NORMALIZATION: return ops::OP_TRAIT_NORMALIZATION;
    case KernelCategory::CAST: return ops::OP_TRAIT_CAST;
    case KernelCategory::FUSED_ATTENTION: return ops::OP_TRAIT_ATTENTION;
    case KernelCategory::DATA_MOVEMENT: return ops::OP_TRAIT_DATA_MOVEMENT;
    // legacy_sort's registerSortTraits() already declares OP_TRAIT_DATA_MOVEMENT
    // (a permutation of positions is a data movement), so ORDER shares
    // DATA_MOVEMENT's trait bit.
    case KernelCategory::ORDER: return ops::OP_TRAIT_DATA_MOVEMENT;
    case KernelCategory::CONSTANT_GENERATION: return ops::OP_TRAIT_CONSTANT_GENERATION;
    case KernelCategory::SPECTRAL: return ops::OP_TRAIT_SPECTRAL;
    // OP_TRAIT_IDENTITY is narrower than the category: it states that the
    // output aliases the input. assign, stop_gradient and broadcast_to
    // forward a value without aliasing it, so the category names no trait.
    case KernelCategory::IDENTITY:
    case KernelCategory::SHAPE_MANIPULATION:
    case KernelCategory::CONVOLUTION:
    case KernelCategory::ROPE:
    // LINEAR_SOLVE (triangular_solve): no OP_TRAIT_LINEAR_SOLVE bit exists, nor is one
    // needed -- see the KernelCategory::LINEAR_SOLVE doc comment in KernelSpec.h.
    case KernelCategory::LINEAR_SOLVE:
    case KernelCategory::FUSED_LLM:
    // CONTROL / LIST / HOST_EFFECT (ADR-0169): plan-level categories; no
    // OP_TRAIT_* bit names them, so the CATEGORY_TRAIT_MISSING gate has nothing
    // to require of the op-local descriptor (same as LINEAR_SOLVE/FUSED_LLM).
    case KernelCategory::CONTROL:
    case KernelCategory::LIST:
    case KernelCategory::HOST_EFFECT:
    // SHAPE_MAPPED_ELEMENTWISE: no OP_TRAIT_* bit states "elementwise over a shape the op maps"; the
    // same-position UNARY / BINARY_ELEMENTWISE bits are exactly what it is NOT (KernelSpec.h).
    case KernelCategory::SHAPE_MAPPED_ELEMENTWISE:
    case KernelCategory::UNSUPPORTED: return 0;
  }
  return 0;
}

bool isNativeDeferredCategory(KernelCategory c) {
  return c == KernelCategory::CONTROL || c == KernelCategory::LIST || c == KernelCategory::HOST_EFFECT;
}

bool isPerElementCategory(KernelCategory c) {
  switch (c) {
    case KernelCategory::UNARY_ELEMENTWISE:
    case KernelCategory::BINARY_ELEMENTWISE:
    case KernelCategory::TERNARY_ELEMENTWISE:
    case KernelCategory::COMPARISON:
    case KernelCategory::LOGICAL:
    case KernelCategory::IDENTITY:
    case KernelCategory::CAST: return true;
    default: return false;
  }
}

std::string kernelDTypeMaskName(uint32_t mask) {
  static const std::pair<uint32_t, const char*> kNames[] = {
      {KDT_F16, "F16"}, {KDT_BF16, "BF16"}, {KDT_F32, "F32"}, {KDT_F64, "F64"},
      {KDT_BOOL, "BOOL"}, {KDT_I8, "I8"}, {KDT_I16, "I16"}, {KDT_I32, "I32"},
      {KDT_I64, "I64"}, {KDT_U8, "U8"}, {KDT_U16, "U16"}, {KDT_U32, "U32"},
      {KDT_U64, "U64"}, {KDT_F8, "F8"}, {KDT_F8_E5M2, "F8_E5M2"}};
  std::string result;
  uint32_t named = 0;
  for (const auto& entry : kNames) {
    if ((mask & entry.first) == 0) continue;
    if (!result.empty()) result += '|';
    result += entry.second;
    named |= entry.first;
  }
  if ((mask & ~named) != 0) {
    if (!result.empty()) result += '|';
    result += "UNKNOWN";
  }
  return result.empty() ? "0" : result;
}

const char* kernelIdentityKindName(KernelIdentityKind k) {
  switch (k) {
    case KernelIdentityKind::CANONICAL: return "CANONICAL";
    case KernelIdentityKind::LEGACY: return "LEGACY";
    case KernelIdentityKind::NATIVE_FUSED: return "NATIVE_FUSED";
  }
  return "?";
}

const char* kernelOutputRuleName(KernelOutputRule r) {
  switch (r) {
    case KernelOutputRule::SAME_AS_INPUT0: return "SAME_AS_INPUT0";
    case KernelOutputRule::ANY_IN_MASK: return "ANY_IN_MASK";
  }
  return "?";
}

const char* kernelComputeTypeName(KernelComputeType c) {
  switch (c) {
    case KernelComputeType::NATIVE_FLOAT: return "NATIVE_FLOAT";
    case KernelComputeType::DOUBLE: return "DOUBLE";
    case KernelComputeType::INTEGRAL: return "INTEGRAL";
    case KernelComputeType::OUTPUT: return "OUTPUT";
    case KernelComputeType::PROMOTED: return "PROMOTED";
    case KernelComputeType::OUTPUT_AGGREGATE: return "OUTPUT_AGGREGATE";
    case KernelComputeType::INTEGRAL_ACCUMULATE: return "INTEGRAL_ACCUMULATE";
    case KernelComputeType::STORAGE: return "STORAGE";
    case KernelComputeType::INTEGRAL_AGGREGATE: return "INTEGRAL_AGGREGATE";
  }
  return "?";
}

const char* reduceExpansionName(ReduceExpansion e) {
  switch (e) {
    case ReduceExpansion::NONE: return "NONE";
    case ReduceExpansion::VARIANCE: return "VARIANCE";
    case ReduceExpansion::STANDARD_DEVIATION: return "STANDARD_DEVIATION";
    case ReduceExpansion::LOG_SUM_EXP: return "LOG_SUM_EXP";
    case ReduceExpansion::ARGMAX: return "ARGMAX";
    case ReduceExpansion::ARGMIN: return "ARGMIN";
    case ReduceExpansion::FIRST_MATCH: return "FIRST_MATCH";
    case ReduceExpansion::LAST_MATCH: return "LAST_MATCH";
  }
  return "?";
}

bool reduceExpansionIsIndex(ReduceExpansion e) {
  switch (e) {
    case ReduceExpansion::ARGMAX:
    case ReduceExpansion::ARGMIN:
    case ReduceExpansion::FIRST_MATCH:
    case ReduceExpansion::LAST_MATCH:
      return true;
    default:
      return false;
  }
}

const char* reduceAxesArgName(ReduceAxesArg a) {
  switch (a) {
    case ReduceAxesArg::INPUT_THEN_IARGS: return "INPUT_THEN_IARGS";
    case ReduceAxesArg::IARGS_THEN_INPUT: return "IARGS_THEN_INPUT";
    case ReduceAxesArg::LAST_AXIS: return "LAST_AXIS";
    case ReduceAxesArg::ALL_AXES: return "ALL_AXES";
  }
  return "?";
}

const char* reduceKeepDimsArgName(ReduceKeepDimsArg k) {
  switch (k) {
    case ReduceKeepDimsArg::BARG_THEN_TARG: return "BARG_THEN_TARG";
    case ReduceKeepDimsArg::TARG: return "TARG";
    case ReduceKeepDimsArg::BARG: return "BARG";
    case ReduceKeepDimsArg::IARG_DEFAULT_TRUE: return "IARG_DEFAULT_TRUE";
  }
  return "?";
}

const char* normExpansionName(NormExpansion e) {
  switch (e) {
    case NormExpansion::NONE: return "NONE";
    case NormExpansion::SOFTMAX: return "SOFTMAX";
    case NormExpansion::LOG_SOFTMAX: return "LOG_SOFTMAX";
    case NormExpansion::LAYER_NORM: return "LAYER_NORM";
    case NormExpansion::FUSED_LAYER_NORM: return "FUSED_LAYER_NORM";
    case NormExpansion::RMS_NORM: return "RMS_NORM";
    case NormExpansion::SKIP_RMS_NORM: return "SKIP_RMS_NORM";
    case NormExpansion::LAYER_NORM_BP: return "LAYER_NORM_BP";
    case NormExpansion::FUSED_LAYER_NORM_BP: return "FUSED_LAYER_NORM_BP";
    case NormExpansion::L2_NORMALIZE: return "L2_NORMALIZE";
    case NormExpansion::LRN: return "LRN";
    case NormExpansion::LRN_BP: return "LRN_BP";
    case NormExpansion::ADJUST_CONTRAST: return "ADJUST_CONTRAST";
    case NormExpansion::ADJUST_CONTRAST_V2: return "ADJUST_CONTRAST_V2";
    case NormExpansion::DISTILLATION_KL: return "DISTILLATION_KL";
    case NormExpansion::DISTILLATION_KL_BP: return "DISTILLATION_KL_BP";
  }
  return "?";
}

const char* matmulExpansionName(MatmulExpansion e) {
  switch (e) {
    case MatmulExpansion::NONE: return "NONE";
    case MatmulExpansion::GEMM: return "GEMM";
    case MatmulExpansion::RMS_NORM_LINEAR: return "RMS_NORM_LINEAR";
    case MatmulExpansion::FUSED_GEMM_SWIGLU: return "FUSED_GEMM_SWIGLU";
  }
  return "?";
}

const char* convolutionExpansionName(ConvolutionExpansion e) {
  switch (e) {
    case ConvolutionExpansion::NONE: return "NONE";
    case ConvolutionExpansion::CONV_IM2COL_GEMM: return "CONV_IM2COL_GEMM";
    case ConvolutionExpansion::CONV_IM2COL_GEMM_BP: return "CONV_IM2COL_GEMM_BP";
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM: return "DEPTHWISE_IM2COL_GEMM";
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP: return "DEPTHWISE_IM2COL_GEMM_BP";
    case ConvolutionExpansion::SEPARABLE_IM2COL_GEMM: return "SEPARABLE_IM2COL_GEMM";
    case ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP: return "SEPARABLE_IM2COL_GEMM_BP";
    case ConvolutionExpansion::DECONV_GEMM_COL2IM: return "DECONV_GEMM_COL2IM";
    case ConvolutionExpansion::DECONV_GEMM_COL2IM_BP: return "DECONV_GEMM_COL2IM_BP";
    case ConvolutionExpansion::MAX_POOL: return "MAX_POOL";
    case ConvolutionExpansion::MAX_POOL_BP: return "MAX_POOL_BP";
    case ConvolutionExpansion::AVG_POOL: return "AVG_POOL";
    case ConvolutionExpansion::AVG_POOL_BP: return "AVG_POOL_BP";
    case ConvolutionExpansion::PNORM_POOL: return "PNORM_POOL";
    case ConvolutionExpansion::PNORM_POOL_BP: return "PNORM_POOL_BP";
    case ConvolutionExpansion::IM2COL: return "IM2COL";
    case ConvolutionExpansion::COL2IM: return "COL2IM";
  }
  return "?";
}

const char* recurrentScanExpansionName(RecurrentScanExpansion e) {
  switch (e) {
    case RecurrentScanExpansion::NONE: return "NONE";
    case RecurrentScanExpansion::MAMBA2_SSM: return "MAMBA2_SSM";
    case RecurrentScanExpansion::GATED_DELTA_RULE: return "GATED_DELTA_RULE";
    case RecurrentScanExpansion::GATED_DELTA_RULE_WITH_PREFIX: return "GATED_DELTA_RULE_WITH_PREFIX";
    case RecurrentScanExpansion::RWKV_WKV6: return "RWKV_WKV6";
    case RecurrentScanExpansion::RWKV_WKV7: return "RWKV_WKV7";
  }
  return "?";
}

const char* denseRecurrenceExpansionName(DenseRecurrenceExpansion e) {
  switch (e) {
    case DenseRecurrenceExpansion::NONE: return "NONE";
    case DenseRecurrenceExpansion::LSTM_LAYER: return "LSTM_LAYER";
    case DenseRecurrenceExpansion::GRU: return "GRU";
    case DenseRecurrenceExpansion::SRU: return "SRU";
    case DenseRecurrenceExpansion::ELMAN_RNN: return "ELMAN_RNN";
  }
  return "?";
}

const char* tokenSamplerExpansionName(TokenSamplerExpansion e) {
  switch (e) {
    case TokenSamplerExpansion::NONE: return "NONE";
    case TokenSamplerExpansion::TOKEN_SAMPLE: return "TOKEN_SAMPLE";
    case TokenSamplerExpansion::PENALTIES: return "PENALTIES";
    case TokenSamplerExpansion::TYPICAL_P: return "TYPICAL_P";
    case TokenSamplerExpansion::XTC: return "XTC";
    case TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES: return "TOKEN_SAMPLE_PROBABILITIES";
    case TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE: return "PROBABILITY_ROW_SAMPLE";
    case TokenSamplerExpansion::SPECULATIVE_VERIFY: return "SPECULATIVE_VERIFY";
  }
  return "?";
}

const char* kvCacheExpansionName(KvCacheExpansion e) {
  switch (e) {
    case KvCacheExpansion::NONE: return "NONE";
    case KvCacheExpansion::CACHE_UPDATE: return "CACHE_UPDATE";
    case KvCacheExpansion::SCATTER: return "SCATTER";
    case KvCacheExpansion::PAGED_APPEND: return "PAGED_APPEND";
  }
  return "?";
}

const char* resizeExpansionName(ResizeExpansion e) {
  switch (e) {
    case ResizeExpansion::NONE: return "NONE";
    case ResizeExpansion::BILINEAR: return "BILINEAR";
    case ResizeExpansion::NEAREST: return "NEAREST";
    case ResizeExpansion::BICUBIC: return "BICUBIC";
    case ResizeExpansion::AREA: return "AREA";
  }
  return "?";
}

const char* blockRearrangeExpansionName(BlockRearrangeExpansion e) {
  switch (e) {
    case BlockRearrangeExpansion::NONE: return "NONE";
    case BlockRearrangeExpansion::BATCH_TO_SPACE: return "BATCH_TO_SPACE";
    case BlockRearrangeExpansion::SPACE_TO_BATCH: return "SPACE_TO_BATCH";
    case BlockRearrangeExpansion::DEPTH_TO_SPACE: return "DEPTH_TO_SPACE";
    case BlockRearrangeExpansion::SPACE_TO_DEPTH: return "SPACE_TO_DEPTH";
  }
  return "?";
}

const char* colorSpaceExpansionName(ColorSpaceExpansion e) {
  switch (e) {
    case ColorSpaceExpansion::NONE: return "NONE";
    case ColorSpaceExpansion::RGB_TO_YUV: return "RGB_TO_YUV";
    case ColorSpaceExpansion::YUV_TO_RGB: return "YUV_TO_RGB";
    case ColorSpaceExpansion::RGB_TO_YIQ: return "RGB_TO_YIQ";
    case ColorSpaceExpansion::YIQ_TO_RGB: return "YIQ_TO_RGB";
    case ColorSpaceExpansion::RGB_TO_GRS: return "RGB_TO_GRS";
    case ColorSpaceExpansion::RGB_TO_HSV: return "RGB_TO_HSV";
    case ColorSpaceExpansion::HSV_TO_RGB: return "HSV_TO_RGB";
    case ColorSpaceExpansion::ADJUST_HUE: return "ADJUST_HUE";
    case ColorSpaceExpansion::ADJUST_SATURATION: return "ADJUST_SATURATION";
  }
  return "?";
}

const char* optimizerUpdaterKindName(OptimizerUpdaterKind k) {
  using K = OptimizerUpdaterKind;
  switch (k) {
    case K::NONE: return "NONE";
    case K::SGD: return "SGD";
    case K::ADA_DELTA: return "ADA_DELTA";
    case K::ADA_GRAD: return "ADA_GRAD";
    case K::ADA_MAX: return "ADA_MAX";
    case K::ADABELIEF: return "ADABELIEF";
    case K::ADAM: return "ADAM";
    case K::AMS_GRAD: return "AMS_GRAD";
    case K::NADAM: return "NADAM";
    case K::NESTEROVS: return "NESTEROVS";
    case K::RMS_PROP: return "RMS_PROP";
  }
  return "?";
}

const char* layoutExpansionName(LayoutExpansion e) {
  switch (e) {
    case LayoutExpansion::NONE: return "NONE";
    case LayoutExpansion::PERMUTE: return "PERMUTE";
    case LayoutExpansion::TRANSPOSE: return "TRANSPOSE";
    case LayoutExpansion::RESHAPE: return "RESHAPE";
    case LayoutExpansion::BROADCAST: return "BROADCAST";
    case LayoutExpansion::SLICE: return "SLICE";
    case LayoutExpansion::REVERSE: return "REVERSE";
    case LayoutExpansion::ROLL: return "ROLL";
    case LayoutExpansion::TILE: return "TILE";
    case LayoutExpansion::PAD: return "PAD";
    case LayoutExpansion::CONCAT: return "CONCAT";
    case LayoutExpansion::SPLIT: return "SPLIT";
    case LayoutExpansion::BAND_MASK: return "BAND_MASK";
    case LayoutExpansion::WINDOW: return "WINDOW";
    case LayoutExpansion::STACK: return "STACK";
    case LayoutExpansion::SPLIT_V: return "SPLIT_V";
    case LayoutExpansion::UNSTACK: return "UNSTACK";
    case LayoutExpansion::REPEAT: return "REPEAT";
  }
  return "?";
}

const char* layoutBoundaryRuleName(LayoutBoundaryRule r) {
  switch (r) {
    case LayoutBoundaryRule::CONSTANT: return "CONSTANT";
    case LayoutBoundaryRule::REFLECT: return "REFLECT";
    case LayoutBoundaryRule::SYMMETRIC: return "SYMMETRIC";
  }
  return "?";
}

const char* sourceCoordKindName(SourceCoordKind k) {
  switch (k) {
    case SourceCoordKind::AFFINE: return "AFFINE";
    case SourceCoordKind::INDIRECT: return "INDIRECT";
  }
  return "?";
}

const char* constantGenExpansionName(ConstantGenExpansion e) {
  switch (e) {
    case ConstantGenExpansion::NONE: return "NONE";
    case ConstantGenExpansion::FILL: return "FILL";
    case ConstantGenExpansion::IOTA: return "IOTA";
    case ConstantGenExpansion::RNG: return "RNG";
  }
  return "?";
}

const char* constantGenIotaKindName(ConstantGenIotaKind k) {
  switch (k) {
    case ConstantGenIotaKind::ARITHMETIC_SEQUENCE: return "ARITHMETIC_SEQUENCE";
    case ConstantGenIotaKind::SHAPE_OF: return "SHAPE_OF";
    case ConstantGenIotaKind::DTYPE_LIMIT: return "DTYPE_LIMIT";
    case ConstantGenIotaKind::LINSPACE_LERP: return "LINSPACE_LERP";
    case ConstantGenIotaKind::ONE_HOT: return "ONE_HOT";
    case ConstantGenIotaKind::EYE: return "EYE";
    case ConstantGenIotaKind::SEQUENCE_MASK: return "SEQUENCE_MASK";
    case ConstantGenIotaKind::RANK_OF: return "RANK_OF";
    case ConstantGenIotaKind::SIZE_OF: return "SIZE_OF";
    case ConstantGenIotaKind::SIZE_AT_OF: return "SIZE_AT_OF";
    case ConstantGenIotaKind::BROADCAST_SHAPE: return "BROADCAST_SHAPE";
    case ConstantGenIotaKind::REDUCTION_SHAPE: return "REDUCTION_SHAPE";
    case ConstantGenIotaKind::UNRESOLVED: return "UNRESOLVED";
  }
  return "?";
}

const char* constantGenRngKindName(ConstantGenRngKind k) {
  switch (k) {
    case ConstantGenRngKind::UNIFORM: return "UNIFORM";
    case ConstantGenRngKind::GAUSSIAN: return "GAUSSIAN";
    case ConstantGenRngKind::BERNOULLI: return "BERNOULLI";
    case ConstantGenRngKind::EXPONENTIAL: return "EXPONENTIAL";
    case ConstantGenRngKind::LOG_NORMAL: return "LOG_NORMAL";
    case ConstantGenRngKind::BINOMIAL: return "BINOMIAL";
    case ConstantGenRngKind::TRUNCATED_NORMAL: return "TRUNCATED_NORMAL";
    case ConstantGenRngKind::POISSON: return "POISSON";
    case ConstantGenRngKind::GAMMA: return "GAMMA";
    case ConstantGenRngKind::ALPHA_DROPOUT: return "ALPHA_DROPOUT";
    case ConstantGenRngKind::DROPOUT: return "DROPOUT";
    case ConstantGenRngKind::PROBABLISTIC_MERGE: return "PROBABLISTIC_MERGE";
    case ConstantGenRngKind::CHOICE: return "CHOICE";
    case ConstantGenRngKind::PERMUTATION: return "PERMUTATION";
    case ConstantGenRngKind::UNRESOLVED: return "UNRESOLVED";
  }
  return "?";
}

const char* kernelOperandAlignmentName(KernelOperandAlignment a) {
  switch (a) {
    case KernelOperandAlignment::TRAILING: return "TRAILING";
    case KernelOperandAlignment::LEADING: return "LEADING";
    case KernelOperandAlignment::TRAILING_ELSE_LEADING: return "TRAILING_ELSE_LEADING";
    case KernelOperandAlignment::CHANNEL: return "CHANNEL";
    case KernelOperandAlignment::SHARED_AXES: return "SHARED_AXES";
    case KernelOperandAlignment::SAME_SHAPE: return "SAME_SHAPE";
    case KernelOperandAlignment::REDUCED_AXES: return "REDUCED_AXES";
    case KernelOperandAlignment::GATHERED: return "GATHERED";
    case KernelOperandAlignment::FIRST_ELEMENT: return "FIRST_ELEMENT";
    case KernelOperandAlignment::SCALAR_OR_SAME_SHAPE: return "SCALAR_OR_SAME_SHAPE";
    case KernelOperandAlignment::SCALAR_OR_LENGTH: return "SCALAR_OR_LENGTH";
    case KernelOperandAlignment::AXIS_TAD: return "AXIS_TAD";
    case KernelOperandAlignment::GATHERED_FLAT: return "GATHERED_FLAT";
    case KernelOperandAlignment::PER_ROW: return "PER_ROW";
  }
  return "?";
}

const char* fusedOperandRoleName(FusedOperandRole r) {
  switch (r) {
    case FusedOperandRole::CHAIN_VALUE: return "CHAIN_VALUE";
    case FusedOperandRole::SECONDARY: return "SECONDARY";
    case FusedOperandRole::CLIP_MIN: return "CLIP_MIN";
    case FusedOperandRole::CLIP_MAX: return "CLIP_MAX";
    case FusedOperandRole::FIXED: return "FIXED";
  }
  return "?";
}

// An explicit-domain gradient MAP: a REDUCTION-category row whose body runs
// over input indexSpaceInput's full shape (maximum_bp/biasadd_bp with one
// output spec per gradient, reduce_sum_bp/reduce_norm1_bp with a single
// implicit output). A REDUCTION fold never sets an index-space input. This is
// the predicate the lanes already apply (MetaOpTable.cpp,
// KernelSpecFusedMembers.cpp, TritonIRBuilder_sections.cpp:
// hasBody && indexSpaceInput >= 0); the output count is the body's business.
// External linkage (declared in KernelSpecFusedMembers.h): every lane that
// admits this row shape (CPU-MLIR, Triton, NVRTC/PTX, Vulkan) calls this
// function directly instead of re-deriving hasBody/indexSpaceInput or
// matching on an op name.
bool isGradientMap(const KernelSpec& spec) {
  return spec.category == KernelCategory::REDUCTION && spec.hasBody && spec.indexSpaceInput >= 0;
}

namespace {
// UNSUPPORTED is a lookup result for an op without a row; no row carries it.
bool rowCategory(KernelCategory c) {
  return static_cast<int>(c) < static_cast<int>(KernelCategory::UNSUPPORTED);
}

bool knownIdentityKind(KernelIdentityKind k) {
  return k == KernelIdentityKind::CANONICAL || k == KernelIdentityKind::LEGACY ||
         k == KernelIdentityKind::NATIVE_FUSED;
}

bool knownOutputRule(KernelOutputRule r) {
  return r == KernelOutputRule::SAME_AS_INPUT0 || r == KernelOutputRule::ANY_IN_MASK;
}

bool knownComputeType(KernelComputeType c) {
  return c == KernelComputeType::NATIVE_FLOAT || c == KernelComputeType::DOUBLE ||
         c == KernelComputeType::INTEGRAL || c == KernelComputeType::OUTPUT || c == KernelComputeType::PROMOTED ||
         c == KernelComputeType::OUTPUT_AGGREGATE || c == KernelComputeType::INTEGRAL_ACCUMULATE ||
         c == KernelComputeType::STORAGE || c == KernelComputeType::INTEGRAL_AGGREGATE;
}

// An expansion value is known iff its exhaustive name switch names it. That
// switch is the one list a new enumerator must join (-Wswitch flags a missed
// case), so validation cannot fall behind the enum the way a hand-kept
// last-member bound did when STACK/SPLIT_V/UNSTACK/REPEAT followed WINDOW.
bool namedEnumerator(const char* name) { return name[0] != '?'; }

bool knownAlignment(KernelOperandAlignment a) {
  switch (a) {
    case KernelOperandAlignment::TRAILING:
    case KernelOperandAlignment::LEADING:
    case KernelOperandAlignment::TRAILING_ELSE_LEADING:
    case KernelOperandAlignment::CHANNEL:
    case KernelOperandAlignment::SHARED_AXES:
    case KernelOperandAlignment::SAME_SHAPE:
    case KernelOperandAlignment::REDUCED_AXES:
    case KernelOperandAlignment::GATHERED:
    case KernelOperandAlignment::FIRST_ELEMENT:
    case KernelOperandAlignment::SCALAR_OR_SAME_SHAPE:
    case KernelOperandAlignment::SCALAR_OR_LENGTH:
    case KernelOperandAlignment::AXIS_TAD:
    case KernelOperandAlignment::GATHERED_FLAT:
    case KernelOperandAlignment::PER_ROW:
      return true;
  }
  return false;
}

bool isMaskWithin(uint32_t mask, uint32_t allowed) { return mask != 0 && (mask & ~allowed) == 0; }

bool isSingleType(uint32_t mask) { return mask != 0 && (mask & (mask - 1)) == 0; }

// A node's INTEGRAL-class meaning, direct (exprOpHasIntegralMeaning,
// KernelExpr.cpp -- the op computes the same way in any shared integer or
// bool storage type) or composed (exprIntegralComposition, KernelExprMath.h
// -- the op means something else at that storage type, e.g. POW/ATAN2/EXP's
// float32-promoted-then-narrowed native fallback, composed into a fresh
// node composeExprGraph substitutes at emission time). Both the hand-set
// claim validateSignature checks and the computed claim
// resolveComputedIntegralDescription derives (below) use this one function,
// so they can never disagree about which primitives an INTEGRAL body may
// reach.
bool nodeHasIntegralMeaning(ExprOp op) { return exprOpHasIntegralMeaning(op) || exprIntegralComposition(op) != nullptr; }

// The same meaning over the storage types `storage` (KDT bits) names. A
// quotient -- DIV, and FMOD / REMAINDER, which expand over it -- has a
// well-defined meaning at BOOL like any other narrow integral storage: under
// the promoted INTEGRAL compute (IntegralPromotedComputeType.h's
// integralPromotedComputeType, composeIntegralPromotionGraph) it is native's own
// integer quotient, x / 0 = 0 per sd_quotient (templatemath.h), narrowed back
// through != 0 (composeTruth's own rule). divide / divide_no_nan / floordiv /
// floormod / reverse_divide each still enforce their own non-bool-divisor
// REQUIRE_TRUE(!y->isB()) at the op's own validation layer, independently of
// and unaffected by this DSL-level admission; mod / reverse_mod (pairwise::
// Mod, no such guard) are free to describe a BOOL quotient body the same way
// they already describe one at every other narrow integral storage, so this
// no longer excludes it artificially. `storage` is unused now that no
// ExprOp's integral meaning depends on it; kept for its callers' existing
// per-storage call shape (KernelSpec.cpp's validate() / resolveComputedIntegralDescription).
bool nodeHasIntegralMeaningAt(ExprOp op, uint32_t storage) {
  (void)storage;
  return nodeHasIntegralMeaning(op);
}

// A TERNARY_ELEMENTWISE row's input 1 keys a signature: a selection reads
// (condition, x, y) and x's dtype is its value type.
size_t variantKeyInput(const KernelSpec& spec) {
  return spec.category == KernelCategory::TERNARY_ELEMENTWISE ? 1 : 0;
}

// A selection signature declares its condition (input 0) a predicate
// (KernelTypeSignature::predicateInputs, set by every selection signature
// constructor): the body reads it only through truthy(), so its dtype is
// independent of x, y and z. The declaration decides, not the category and
// arity: a ternary row whose three inputs are all values of its equation
// (normalize_moments' counts beside its sums, fused_bias_dropout_residual) has
// no selection signature, whatever input types a signature of it admits.
bool isSelectionSignature(const KernelSpec& spec, const KernelTypeSignature& sig) {
  return spec.category == KernelCategory::TERNARY_ELEMENTWISE && !sig.sameInputTypes &&
         (sig.predicateInputs & 1u) != 0;
}

// A row with a selection signature: its per-position masks (a condition of
// any type beside one value type) are authored, never derived by a uniform rule.
bool isSelectionRow(const KernelSpec& spec) {
  for (const KernelTypeSignature& sig : spec.signatures)
    if (isSelectionSignature(spec, sig)) return true;
  return false;
}

// The key-input dtypes (variantKeyInput) that signatures `a` and `b` both cover
// for one and the same operand tuple; 0 when no tuple is covered by both. Two
// signatures over the same key dtype are still disjoint when another input
// position tells them apart -- a widened scalar operand's DOUBLE beside the
// same-dtype scalar (WidenedScalarSignature.h). A signature that shares one
// dtype across its inputs covers only the tuples (t, ..., t), so the pair
// overlaps only where some t lies in every position's intersection. Signatures
// of different arity share nothing but the key dtype, which is what they are
// reported on. A native instantiation is its operand tuple AND its output type:
// two signatures whose outputs on the shared tuples are disjoint describe
// different instantiations (conv2d's UINT8|INT8 x INT8 pair writes FLOAT32
// through the quantized contract or an integer output through the
// one-integer-type GEMM, conv2d.cpp), so they do not overlap. A SAME_AS_INPUT0
// output is the tuple's input 0, over-approximated here by the shared key
// dtypes, so a real overlap is never missed.
uint32_t signaturesOverlap(const KernelTypeSignature& a, const KernelTypeSignature& b, size_t keyInput) {
  // A zero-input row's variants (validateGeneratedSignature) have no operand tuple: output 0's dtype keys each one,
  // so two of them overlap exactly where their output masks do.
  if (a.inputs.empty() && b.inputs.empty()) return a.output & b.output;
  if (keyInput >= a.inputs.size() || keyInput >= b.inputs.size()) return 0;
  const uint32_t key = a.inputs[keyInput] & b.inputs[keyInput];
  if (key == 0) return 0;
  if (a.inputs.size() != b.inputs.size()) return key;
  uint32_t common = ~0u;
  for (size_t i = 0; i < a.inputs.size(); ++i) {
    const uint32_t position = a.inputs[i] & b.inputs[i];
    if (position == 0) return 0;
    common &= position;
  }
  const bool sameTypes = a.sameInputTypes || b.sameInputTypes;
  if (sameTypes && common == 0) return 0;
  const uint32_t sharedKey = sameTypes ? (key & common) : key;
  const auto outputsOn = [sharedKey](const KernelTypeSignature& s) {
    return s.outputRule == KernelOutputRule::SAME_AS_INPUT0 ? sharedKey : s.output;
  };
  if ((outputsOn(a) & outputsOn(b)) == 0) return 0;
  return key;
}

// An index row folds positions, not values: its root is the winning element's
// index, stored in an integer type chosen independently of X.
bool isIndexReduction(const KernelSpec& spec) {
  return spec.category == KernelCategory::REDUCTION && reduceExpansionIsIndex(spec.reduceArgs.expansion);
}

// A same-mode REDUCTION over bool storage: X and Z are both BOOL and the
// accumulator is AggregateType<bool> = bool, so native's SUM/PROD fold as
// OR/AND. reduceProgramOf(const ReduceContract&) resolves that monoid; the
// signature is a uniform BOOL instantiation, never a predicate (a predicate's
// BOOL output is independent of its inputs, ANY_IN_MASK).
bool isBoolSameModeReduction(const KernelSpec& spec, const KernelTypeSignature& sig) {
  return spec.category == KernelCategory::REDUCTION && !isIndexReduction(spec) && sig.inputs.size() == 1 &&
         sig.inputs[0] == KDT_BOOL && sig.output == KDT_BOOL && sig.outputRule == KernelOutputRule::SAME_AS_INPUT0 &&
         sig.compute == KernelComputeType::INTEGRAL;
}

// A per-element body over uniform bool storage that only compares, selects and
// combines its 0/1 values -- never arithmetic -- so every value it produces is
// again 0 or 1 and is stored back unchanged. Every lane computes BOOL as an
// unsigned integer (CPU-MLIR i1, PTX/NVRTC u8, Triton and Vulkan unsigned), so
// its comparisons order false < true exactly as native's C++ bool
// instantiation does (mergemax's SD_COMMON_TYPES fold, merge.cpp mergeMax_).
bool isBoolOrderFold(const KernelSpec& spec, const KernelTypeSignature& sig) {
  if (!isPerElementCategory(spec.category) || isSelectionSignature(spec, sig)) return false;
  if (sig.compute != KernelComputeType::INTEGRAL || sig.output != KDT_BOOL || sig.independentOutputType ||
      sig.outputRule != KernelOutputRule::SAME_AS_INPUT0 || !sig.sameInputTypes || sig.inputs.empty())
    return false;
  for (uint32_t mask : sig.inputs)
    if (mask != KDT_BOOL) return false;
  for (const ExprNode& node : spec.body.nodes()) {
    switch (node.op) {
      case ExprOp::INPUT:
      case ExprOp::NOT:
      case ExprOp::CMP_LT:
      case ExprOp::CMP_LE:
      case ExprOp::CMP_GT:
      case ExprOp::CMP_GE:
      case ExprOp::CMP_EQ:
      case ExprOp::CMP_NE:
      case ExprOp::TRUTH:
      case ExprOp::AND:
      case ExprOp::OR:
      case ExprOp::SELECT:
        break;
      default:
        return false;
    }
  }
  return true;
}

// A LEGACY_REDUCE_LONG-style count (countSignature, KernelSpecOpTable.cpp):
// one input, an independent integer output (CountNonZero/CountZero/
// MatchCondition's I64 tally) fixed regardless of the input's own storage
// type -- never the input's own type back (unlike a same-mode reduction,
// which is SAME_AS_INPUT0) and never a position (an index reduction is
// already resolved above by isIndexReduction, so this never overlaps it).
bool isCountReduction(const KernelSpec& spec, const KernelTypeSignature& sig) {
  return spec.category == KernelCategory::REDUCTION && !isIndexReduction(spec) && sig.inputs.size() == 1 &&
         sig.outputRule == KernelOutputRule::ANY_IN_MASK && sig.output != KDT_BOOL &&
         isMaskWithin(sig.output, KDT_INTEGER_TYPES);
}

// The storage types a signature's body computes over: input 0's mask (the one every other position shares under
// INTEGRAL), or, for a zero-input row's variant, its output's -- the value storage admitKernelExpr resolves for a
// call with no tensor operand.
// OUTPUT compute over an integral output (integer or bool): every input converts to the output type first (sd_cast,
// native's Assign / NDArray::cast) and the body runs under that type's INTEGRAL contract -- the broadcastable
// arithmetic rows' x->cast(z->dataType()) beside an integer z. The output mask is the body's storage.
static bool isIntegralOutputSignature(const KernelTypeSignature& sig) {
  return sig.compute == KernelComputeType::OUTPUT && !sig.inputs.empty() && sig.output != 0 &&
         isMaskWithin(sig.output, KDT_INTEGER_TYPES | KDT_BOOL);
}

static uint32_t signatureStorageTypes(const KernelTypeSignature& sig) {
  if (isIntegralOutputSignature(sig)) return sig.output;
  return sig.inputs.empty() ? sig.output : sig.inputs[0];
}

// KernelSpec::validate's integer-only rule for a described signature that computes in float: the node's own type
// decides, as it does where every lane is checked (checkComposedExprLane, KernelExprEmitter.h), through the same two
// walks every program goes through rather than a copy of either. planExprWalk's nodeType is the type emission reads
// there (BOOL for a boolean, INT64 for a position, a node's own computeType scope; the lane's float compute where the
// graph decides none). typeExprWalk is the held-type walk every lane types its program with, asked under each float
// compute such a signature binds: doubleOrFloat32Accumulator's codomain, FLOAT32 and DOUBLE, and for a STORAGE
// signature each of its float storage types. Empty when every walk holds node `n` in a decided integer type (a
// position the body scopes INT64, BlockDecodeCompositions.cpp's low | high << 32 idiom); otherwise why not. Fail closed:
// a walk that cannot type the body, or that leaves the node's type undecided, refuses -- an unknown is not admission.
static std::string floatSignatureIntegerOnlyDefect(const ExprGraph& body, const ExprWalkPlan& plan, size_t n,
                                                   const KernelTypeSignature& sig) {
  const ExprNode& node = body.nodes()[n];
  const std::string what = std::string(" computes in float, but the body reaches integer-only ") + exprOpName(node.op) +
                           " at node " + std::to_string(n);
  const auto integerType = [](DataType type) {
    return type != DataType::UNKNOWN && type != DataType::BOOL && DataTypeUtils::isZ(type);
  };
  const DataType graphType = n < plan.nodeType.size() ? plan.nodeType[n] : DataType::UNKNOWN;
  if (!integerType(graphType))
    return what + ", which the graph types " +
           (graphType == DataType::UNKNOWN ? std::string("in the lane's float compute")
                                           : std::string("as ") + DataTypeUtils::asString(graphType)) +
           " (a position a float signature reaches is a node scoped INT64)";
  std::vector<DataType> computes = {DataType::FLOAT32, DataType::DOUBLE};
  if (sig.compute == KernelComputeType::STORAGE)
    for (const auto& entry : kernelDTypeBitNames()) {
      if ((signatureStorageTypes(sig) & entry.first) == 0) continue;
      const DataType storage = kernelDTypeBitToDataType(entry.first);
      if (DataTypeUtils::isR(storage) && std::find(computes.begin(), computes.end(), storage) == computes.end())
        computes.push_back(storage);
    }
  const int32_t index = static_cast<int32_t>(n);
  for (const DataType compute : computes) {
    ExprTypeBinding binding;
    binding.compute = compute;
    ExprWalkPlan typed = plan;
    typeExprWalk(body, typed, binding);
    const std::string under = std::string(" the typed walk at ") + DataTypeUtils::asString(compute);
    if (!typed.ok()) return what + ", and" + under + " does not type the body: " + typed.error;
    const DataType held = typed.heldTypeOf(index);
    if (!typed.heldIsDecided(index))
      return what + ", whose type" + under + " leaves undecided";
    if (!integerType(held)) return what + ", which" + under + " holds as " + DataTypeUtils::asString(held);
  }
  return "";
}

// A zero-input row's variant (numInputs == 0: tri): no operand tuple, so output 0's dtype alone keys it
// (signaturesOverlap) and is the value storage its body computes over (admitKernelExpr). It states that output
// independently (ANY_IN_MASK: there is no input 0 to follow) and computes in the output's own storage class:
// NATIVE_FLOAT over float outputs, INTEGRAL over integral ones.
static std::string validateGeneratedSignature(const KernelSpec& spec, const KernelTypeSignature& sig,
                                              const std::string& where) {
  if (!spec.hasBody) return where + " types a zero-input row that has no body";
  if (!isMaskWithin(sig.output, KDT_COMMON_TYPES)) return where + " has an empty or unknown output dtype mask";
  if (sig.outputRule != KernelOutputRule::ANY_IN_MASK)
    return where + " follows input 0, but a zero-input row has no input: it states its output mask (ANY_IN_MASK)";
  if (sig.predicateInputs != 0 || sig.indexInputs != 0) return where + " marks an input of a zero-input row";
  if (sig.independentOutputType)
    return where + " pins its output apart from a value type, but a zero-input row's values live in its output";
  if (sig.compute == KernelComputeType::NATIVE_FLOAT) {
    if (!isMaskWithin(sig.output, KDT_FLOAT_TYPES)) return where + " computes NATIVE_FLOAT over a non-float output";
  } else if (sig.compute == KernelComputeType::INTEGRAL) {
    if (!isMaskWithin(sig.output, KDT_INTEGER_TYPES | KDT_BOOL))
      return where + " is INTEGRAL over a non-integral output";
  } else {
    return where + " computes in neither its float output's type (NATIVE_FLOAT) nor its integral output's (INTEGRAL)";
  }
  return "";
}

std::string validateSignature(const KernelSpec& spec, const KernelTypeSignature& sig, size_t index) {
  const std::string where = spec.name + ": signature " + std::to_string(index);
  // A REDUCTION fold's signature types one input per bound data stream:
  // spec.reduction.dataStreams is 1 for every row except REDUCE3 (x, y
  // coequal streams), so a fold's expected input count is 2 there and 1
  // everywhere else -- unchanged for every pre-existing row. An
  // explicit-domain gradient MAP (isGradientMap) reads every declared input
  // elementwise, so its signature types all of them.
  const bool gradientMap = isGradientMap(spec);
  const size_t expectedInputs = spec.category == KernelCategory::REDUCTION && !gradientMap
                                    ? static_cast<size_t>(spec.reduction.dataStreams)
                                    : static_cast<size_t>(spec.numInputs);
  if (sig.inputs.empty())
    return expectedInputs == 0 ? validateGeneratedSignature(spec, sig, where) : where + " has no inputs";
  if (sig.inputs.size() != expectedInputs)
    return where + " declares " + std::to_string(sig.inputs.size()) + " inputs but the spec has " +
           std::to_string(expectedInputs);
  // Every KDT bit names a dtype (KernelDTypeBits.h), the FP8 storage types included: a row whose native op lists
  // FLOAT8 / FLOAT8_E5M2 itself (cast_and_scale, assign) states them like any other dtype it takes.
  for (uint32_t mask : sig.inputs)
    if (!isMaskWithin(mask, KDT_ALL_TYPES)) return where + " has an empty or unknown input dtype mask";
  if (!isMaskWithin(sig.output, KDT_ALL_TYPES)) return where + " has an empty or unknown output dtype mask";
  if (!knownOutputRule(sig.outputRule)) return where + " has an unknown output rule";
  if (!knownComputeType(sig.compute)) return where + " has an unknown compute type";
  if (sig.sameInputTypes)
    for (uint32_t mask : sig.inputs)
      if (mask != sig.inputs[0]) return where + " shares one input dtype across different masks";
  if (sig.outputRule == KernelOutputRule::SAME_AS_INPUT0 && sig.output != sig.inputs[0])
    return where + " output mask differs from input 0 under SAME_AS_INPUT0";
  if (sig.compute == KernelComputeType::OUTPUT && sig.outputRule != KernelOutputRule::ANY_IN_MASK)
    return where + " computes in the output type without an independent output";
  if ((sig.indexInputs & sig.predicateInputs) != 0)
    return where + " marks the same input both an index and a predicate";
  if (sig.indexInputs != 0 && sig.compute != KernelComputeType::PROMOTED)
    return where + " declares an index input outside PROMOTED compute";
  for (size_t i = 0; i < sig.inputs.size(); ++i) {
    if ((sig.indexInputs & (1u << i)) == 0) continue;
    if (!isMaskWithin(sig.inputs[i], KDT_INTEGER_TYPES)) return where + " marks a non-integer input an index";
  }
  if (sig.compute == KernelComputeType::PROMOTED) {
    // Each non-index input widens from its own float type to the one shared
    // compute type, and the output stores input 0's type. An indexInputs
    // position (crop_and_resize's box/batch index) is excluded here: it still
    // WIDENs like any other tensor input (see KernelSpec.h's doc comment),
    // but it is never itself a float operand, so it never participates in
    // choosing the shared compute type or the sameInputTypes grouping.
    for (size_t i = 0; i < sig.inputs.size(); ++i) {
      if ((sig.indexInputs & (1u << i)) != 0) continue;
      if (!isMaskWithin(sig.inputs[i], KDT_FLOAT_TYPES)) return where + " promotes a non-float input";
    }
    // The one other output a PROMOTED signature may state is an independent
    // float output (PromotedValueOutputSignature.h): the compute type then
    // also widens over the output's type, and input 0's STORAGE_ROUND rounds
    // to input 0's own type, never to the output's.
    if (sig.outputRule != KernelOutputRule::SAME_AS_INPUT0 && !isPromotedValueOutputSignature(sig))
      return where + " promotes without storing input 0's type or an independent float output";
    if (isSelectionSignature(spec, sig)) return where + " promotes a selection's condition";
  }
  if (sig.compute == KernelComputeType::INTEGRAL_ACCUMULATE) {
    // An int32-accumulated contraction (QuantizedConvolutionContract.h):
    // integer operands, a float output written from the accumulator once, and
    // no KernelExpr body to describe it; restricted to CONVOLUTION rows, the
    // only category that declares this compute type.
    if (spec.category != KernelCategory::CONVOLUTION)
      return where + " accumulates in int32 outside a CONVOLUTION row";
    if (sig.bodyDescribes) return where + " claims a body for an int32-accumulated contraction";
    for (uint32_t mask : sig.inputs)
      if (!isMaskWithin(mask, KDT_INTEGER_TYPES)) return where + " accumulates a non-integer input in int32";
    if (sig.outputRule != KernelOutputRule::ANY_IN_MASK || !isMaskWithin(sig.output, KDT_FLOAT_TYPES))
      return where + " accumulates in int32 without an independent float output";
  }
  if (sig.compute == KernelComputeType::INTEGRAL || sig.compute == KernelComputeType::INTEGRAL_AGGREGATE) {
    // A selection's condition only steers; its values are not computed on.
    for (size_t i = isSelectionSignature(spec, sig) ? 1 : 0; i < sig.inputs.size(); ++i)
      if (!isMaskWithin(sig.inputs[i], KDT_INTEGER_TYPES | KDT_BOOL))
        return where + " is INTEGRAL over a non-integral input";
    if (!isMaskWithin(sig.output, KDT_INTEGER_TYPES | KDT_BOOL)) return where + " is INTEGRAL over a non-integral output";
  }
  if (sig.bodyDescribes && sig.predicateInputs != 0) {
    // A declared predicate input (KernelTypeSignature::predicateInputs) is
    // read in its own storage type and may only feed truthy() -- one
    // ExprOp::TRUTH node, the one primitive every lane tests a raw (unwidened)
    // value with. It is never computed on numerically and never compared:
    // a lane's comparisons only ever see operands in the compute type, so no
    // lane keeps a raw-operand form of CMP_*.
    const auto& nodes = spec.body.nodes();
    for (size_t i = 0; i < sig.inputs.size(); ++i) {
      if ((sig.predicateInputs & (1u << i)) == 0) continue;
      int32_t inputNode = -1;
      for (size_t n = 0; n < nodes.size(); ++n)
        if (nodes[n].op == ExprOp::INPUT && nodes[n].index == static_cast<int32_t>(i)) {
          inputNode = static_cast<int32_t>(n);
          break;
        }
      if (inputNode < 0) continue;  // the body never reads this input
      for (const ExprNode& consumer : nodes) {
        if (consumer.a != inputNode && consumer.b != inputNode && consumer.c != inputNode) continue;
        if (consumer.op != ExprOp::TRUTH)
          return where + " declares input " + std::to_string(i) + " a predicate, but the body feeds it to " +
                 exprOpName(consumer.op) + " instead of truthy()";
      }
    }
  }
  if (sig.bodyDescribes) {
    // The body is evaluated in the signature's compute type with STORAGE_ROUND
    // as its only dtype-aware node: floating arithmetic over float storage.
    // OUTPUT converts every input to the output type first, so only there may
    // input and output types differ. INTEGRAL computes in the inputs' one
    // shared integer type, which is also the output, or the BOOL of a predicate.
    if (isWidenedScalarSignature(spec, sig)) {
      // A legacy scalar op's bool/integer x against a DOUBLE scalar operand
      // (WidenedScalarSignature.h): x and the scalar convert to the widened
      // DOUBLE compute type, the body runs there, and the result narrows to z
      // once -- x's type for a scalar op, BOOL for a comparison. The functor's
      // own storage type T is DOUBLE there (LegacyScalarOp.cpp
      // execScalarInType), so the body's STORAGE_ROUND -- rounding to T -- is
      // the identity, which describeMap states by eliding it
      // (KernelExprMath.h's elideStorageRounds). An integer-only op has no
      // meaning in DOUBLE, except a bitwise op native defines on float
      // operands (exprOpHasFloatBitwiseMeaning), which describeMap composes at
      // DOUBLE storage (composeFloatBitwiseOperandGraph).
      const bool comparison = spec.legacyFamily == graph::LEGACY_SCALAR_BOOL;
      if (comparison != sig.independentOutputType ||
          (comparison ? (sig.output != KDT_BOOL || sig.outputRule != KernelOutputRule::ANY_IN_MASK)
                      : sig.outputRule != KernelOutputRule::SAME_AS_INPUT0))
        return where + " widens a scalar operand without the family's output type (x's type, or BOOL for a "
                       "comparison)";
      const ExprWalkPlan walk = planExprWalk(spec.body);
      if (!walk.ok()) return "";  // validate() reports the real body error
      for (size_t n = 0; n < spec.body.nodes().size(); ++n) {
        if (!walk.reachable[n]) continue;
        const ExprOp op = spec.body.nodes()[n].op;
        if (exprOpIsIntegralOnly(op) && !exprOpHasFloatBitwiseMeaning(op))
          return where + " computes in DOUBLE, but the body reaches integer-only " + exprOpName(op);
      }
      return "";
    }
    if (isIntegralFloatBodySignature(sig)) {
      // A float kernel over integral storage (IntegralFloatBodySignature.h):
      // the inputs convert to the signature's float type (FLOAT32, or DOUBLE
      // for DOUBLE compute) at the read, the body runs there, and the root
      // converts to the inputs' type once. The body is that kernel only where
      // it has no storage type of its own to round to (a STORAGE_ROUND
      // narrows to the invocation's integral storage, not to the float type)
      // and no integer-only op.
      const std::string floatType = DataTypeUtils::asString(integralFloatBodyValueType(sig.compute));
      const ExprWalkPlan walk = planExprWalk(spec.body);
      if (!walk.ok()) return "";  // validate() reports the real body error
      for (size_t n = 0; n < spec.body.nodes().size(); ++n) {
        if (!walk.reachable[n]) continue;
        const ExprOp op = spec.body.nodes()[n].op;
        if (op == ExprOp::STORAGE_ROUND)
          return where + " claims a body that rounds to a storage type, but a float kernel over integral storage "
                         "computes in " + floatType;
        if (exprOpIsIntegralOnly(op))
          return where + " computes in " + floatType + ", but the body reaches integer-only " + exprOpName(op);
      }
      return "";
    }
    if (isIndexReduction(spec)) {
      // An index reduction compares values in X's own compute -- NATIVE_FLOAT
      // over float storage, INTEGRAL over integer storage, both exact -- and
      // stores the winning position in an independent integer output
      // (argmax.cpp DECLARE_SHAPE_FN: dArg 0, INT64 by default).
      const uint32_t value = sig.inputs[0];
      if (sig.outputRule != KernelOutputRule::ANY_IN_MASK || !isMaskWithin(sig.output, KDT_INTEGER_TYPES))
        return where + " claims the body for an index reduction without an independent integer position output";
      const bool ownCompute = sig.compute == KernelComputeType::NATIVE_FLOAT
                                  ? isMaskWithin(value, KDT_FLOAT_TYPES)
                                  : sig.compute == KernelComputeType::INTEGRAL && isMaskWithin(value, KDT_INTEGER_TYPES);
      if (!ownCompute) return where + " claims the body for an index reduction compared outside X's own type";
      return "";
    }
    if (sig.compute == KernelComputeType::INTEGRAL || sig.compute == KernelComputeType::INTEGRAL_AGGREGATE) {
      if (isSelectionSignature(spec, sig)) {
        // x, y and z share one integer or bool type T, the compute type. Any
        // condition type is legal here: native dispatches `cond != (C)0` in
        // the condition's own type C, never in T
        // (ops/declarable/generic/boolean/where.cpp: DECLARE_TYPES(Where)
        // sets input 0 to ANY; helpers/cpu/where.cpp: conditionAt<C> /
        // _whereElementWise's `cond[condOffset] != static_cast<C>(0)`). A
        // lane's own WIDEN token is responsible for resolving that test in
        // the condition's own type -- preserving -0.0/NaN for a float
        // condition and nonzero-ness for an integer condition wider than T --
        // before the operand ever enters T; CpuKernelExprLane.cpp's
        // kexprWiden does this generically instead of truncating/casting the
        // raw condition value into T.
        const uint32_t value = sig.inputs[1];
        if (sig.outputRule != KernelOutputRule::ANY_IN_MASK || !isSingleType(value) ||
            !isMaskWithin(value, KDT_INTEGER_TYPES | KDT_BOOL) || sig.output != value)
          return where + " claims the body for a selection without one integer or bool value type";
        for (size_t i = 2; i < sig.inputs.size(); ++i)
          if (sig.inputs[i] != value) return where + " claims the body for a selection between two value types";
        return "";
      }
      if (isBoolSameModeReduction(spec, sig) || isBoolOrderFold(spec, sig)) return "";
      if (isCountReduction(spec, sig)) {
        // countSignature's integer-input variant: compute == INTEGRAL because
        // the input is integer, but the output is still the independent I64
        // tally, never the input's own type -- the generic SAME_AS_INPUT0
        // check two lines below does not apply to it.
        if (!isMaskWithin(sig.inputs[0], KDT_INTEGER_TYPES | KDT_BOOL))
          return where + " claims the body for a count over a non-integral input";
        return "";
      }
      // BOOL is disjoint from KDT_INTEGER_TYPES (its own bit, KernelSpec.h),
      // but ADD/SUB/MUL/DIV/MIN/MAX/... keep native's per-op bool meaning
      // over {0,1} (OR / != / AND / AND / AND / OR, exprIntegralCompositionFor)
      // the same way nodeHasIntegralMeaning already admits them over any
      // integer storage -- isBoolOrderFold above only covers the
      // narrower compare/select-only fold, not this general arithmetic case.
      if (!sig.sameInputTypes || !isMaskWithin(sig.inputs[0], KDT_INTEGER_TYPES | KDT_BOOL))
        return where + " claims the body for integral arithmetic without one shared integer or bool input type";
      // independentOutputType covers a predicate's BOOL result (output ==
      // BOOL, predicateSignature) and an index-producing fold's independent
      // index output (mergemaxindex's mergeMaxIndexIntegerSignature) alike --
      // one flag, not a per-op output-mask special case.
      if (sig.independentOutputType ? sig.outputRule != KernelOutputRule::ANY_IN_MASK
                                     : sig.outputRule != KernelOutputRule::SAME_AS_INPUT0)
        return where + " claims the body for integral arithmetic with an implicit dtype conversion";
      return "";
    }
    if (sig.output == KDT_BOOL) {
      // A predicate: its inputs share one float or bool type, read in that
      // type's NATIVE_FLOAT compute (a bool reads 0 or 1 exactly), and the
      // boolean root is the BOOL output. STORAGE is the same claim without
      // the NATIVE_FLOAT promotion step (Family 5: Epsilon/MatchCondition
      // evaluate their comparison, including the comparison constant, in
      // the storage type itself -- see KernelSpec.h's STORAGE doc comment).
      if ((sig.compute != KernelComputeType::NATIVE_FLOAT && sig.compute != KernelComputeType::STORAGE) ||
          !sig.sameInputTypes || sig.outputRule != KernelOutputRule::ANY_IN_MASK)
        return where + " claims the body for a predicate without one shared input type";
      if (!isMaskWithin(sig.inputs[0], KDT_FLOAT_TYPES | KDT_BOOL))
        return where + " claims the body for a predicate over integer input";
      return "";
    }
    if (isCountReduction(spec, sig)) {
      // countSignature's float/bool-input variant: read in NATIVE_FLOAT
      // compute exactly like a predicate (a bool reads 0 or 1 exactly), but
      // tallied into an independent I64 output instead of a fixed BOOL one
      // -- this is the twin of the sig.output == KDT_BOOL predicate branch
      // just above, never reaching the float-only catch-all below (which
      // has no independent-integer-output admission of its own).
      if (sig.compute != KernelComputeType::NATIVE_FLOAT || !sig.sameInputTypes ||
          sig.outputRule != KernelOutputRule::ANY_IN_MASK)
        return where + " claims the body for a count without one shared input type";
      if (!isMaskWithin(sig.inputs[0], KDT_FLOAT_TYPES | KDT_BOOL))
        return where + " claims the body for a count over integer input";
      return "";
    }
    if (isSelectionSignature(spec, sig)) {
      // x, y and z share one float type T, computed in T's NATIVE_FLOAT
      // compute. The condition is a declared predicate (isSelectionSignature
      // requires predicateInputs bit 0, and the predicate rule above lets it
      // feed ExprOp::TRUTH only), so every lane tests it in its own storage
      // type and it is never converted to that compute: a DOUBLE condition
      // below FLOAT32's range beside FLOAT32 values is true, as in native.
      const uint32_t value = sig.inputs[1];
      if (sig.compute != KernelComputeType::NATIVE_FLOAT || sig.outputRule != KernelOutputRule::ANY_IN_MASK ||
          !isSingleType(value) || !isMaskWithin(value, KDT_FLOAT_TYPES) || sig.output != value)
        return where + " claims the body for a selection without one float value type";
      for (size_t i = 2; i < sig.inputs.size(); ++i)
        if (sig.inputs[i] != value) return where + " claims the body for a selection between two value types";
      return "";
    }
    if (isStagedFloatOutputSignature(sig)) {
      // A staged float output (StagedFloatOutputSignature.h): the inputs share
      // one float type T, the body runs in T's NATIVE_FLOAT compute with its
      // STORAGE_ROUNDs rounding to T, and the result is staged in T before
      // the store converts it into the caller's float output type
      // (describeMap's stagedFloatOutputGraph). isStagedFloatOutputSignature
      // already pins every one of those masks and rules.
      return "";
    }
    if (isPromotedValueOutputSignature(sig)) {
      // A PROMOTED value output (PromotedValueOutputSignature.h): independently
      // typed float inputs and a float output, the body's STORAGE_ROUNDs
      // rounding to input 0's type with the nodes under them evaluating in
      // that type's own accumulation type, the rest in the promoted type of
      // every operand and the output (describeMap's promotedValueRoundGraph).
      // isPromotedValueOutputSignature already pins every mask and rule. Those
      // two precisions are per-element: a loop's carried slots and a gather's
      // coordinates have no single value round to put under either.
      for (const ExprNode& node : spec.body.nodes())
        if (node.op == ExprOp::BOUNDED_LOOP || node.op == ExprOp::INPUT_GATHER)
          return where + " claims a PROMOTED value output for a body that reaches " + exprOpName(node.op);
      return "";
    }
    if (sig.independentOutputType) {
      // Twin of the sig.output == KDT_BOOL predicate branch above and
      // isCountReduction's twin just above it, for a non-reduction,
      // non-selection fold: mergemaxindex's float-input variant
      // (mergeMaxIndexFloatSignature, KernelSpecOpTable.cpp) compares values
      // in NATIVE_FLOAT compute but stores the result into an independently
      // declared, non-float ALL_INDICES output at the store -- the same
      // declared-independent-output-type relationship a predicate's BOOL
      // output has to its compared value's type, generalized to a non-BOOL
      // output mask. Reached only when output != BOOL (the branch above
      // always returns once entered) and this is neither a count reduction
      // nor a selection (both already returned above too). STORAGE is
      // admitted here for the same reason as the BOOL-output predicate
      // branch above (transform_bool/MatchConditionBool's described
      // integer signature reaches this branch too).
      if ((sig.compute != KernelComputeType::NATIVE_FLOAT && sig.compute != KernelComputeType::STORAGE) ||
          !sig.sameInputTypes || sig.outputRule != KernelOutputRule::ANY_IN_MASK)
        return where + " claims the body for an independent output without one shared input type";
      return "";
    }
    // OUTPUT compute over an integral output: the inputs convert to it and the body is INTEGRAL there; validate()'s
    // body check (signatureStorageTypes) requires the body's integral meaning at the output's storage types.
    if (isIntegralOutputSignature(sig)) return "";
    if (!isMaskWithin(sig.output, KDT_FLOAT_TYPES)) return where + " claims the body for a non-float output";
    if (sig.compute == KernelComputeType::PROMOTED) return "";
    // Mixed admission: an integer/bool/float input reduces into an
    // independently typed float output under DOUBLE compute (e.g.
    // SummaryStatsData's own n/mean/M2 accumulator casts X to double exactly
    // the way native's static_cast<double> does, then the caller's own
    // chosen float output type Z stores the final result; zero_fraction's
    // LongType count divided in double, for every input type). DOUBLE
    // compute resolves to DOUBLE whatever the input (KernelExprEmitter.cpp
    // NATIVE_FLOAT/DOUBLE switch, NativeTypePolicy.cpp), and every
    // KDT_FLOAT_TYPES storage converts to double exactly, so a float input
    // is the same claim as an integer one. This is a distinct, explicit
    // input-admission claim -- not the uniform same-T claim
    // describedUniformTypes tracks -- so describedMixedInputTypes below
    // counts it separately, over the same input mask.
    if (sig.compute == KernelComputeType::DOUBLE && sig.outputRule == KernelOutputRule::ANY_IN_MASK &&
        sig.sameInputTypes && isMaskWithin(sig.inputs[0], KDT_INTEGER_TYPES | KDT_BOOL | KDT_FLOAT_TYPES))
      return "";
    // OUTPUT_AGGREGATE is the same mixed claim computed in AggregateType<Z>
    // (FLOAT32, or DOUBLE for a DOUBLE Z) rather than always in DOUBLE. A
    // float input is the same claim: native's REDUCE_FLOAT selector
    // instantiates a float X against every float Z and converts it straight
    // to AggregateType<Z>, as it does an integer X; Z == X is the uniform
    // NATIVE_FLOAT instantiation, whose compute is that same accumulator
    // (reduceFloatFamilyFloatInputSignature, KernelSpecBuiltinRegistration.h).
    if (sig.compute == KernelComputeType::OUTPUT_AGGREGATE) {
      if (sig.outputRule != KernelOutputRule::ANY_IN_MASK || !sig.sameInputTypes ||
          !isMaskWithin(sig.inputs[0], KDT_INTEGER_TYPES | KDT_BOOL | KDT_FLOAT_TYPES))
        return where + " computes in the output's aggregate type without integer, bool or float inputs and an "
                       "independent float output";
      return "";
    }
    if (sig.compute != KernelComputeType::OUTPUT) {
      if (!sig.sameInputTypes || sig.outputRule != KernelOutputRule::SAME_AS_INPUT0)
        return where + " claims the body for an implicit dtype conversion";
      if (!isMaskWithin(sig.inputs[0], KDT_FLOAT_TYPES)) return where + " claims the body for a non-float dtype";
    }
  }
  return "";
}

// Storage types t for which some body-described signature covers the
// all-t instantiation (every input t, output t); a selection's condition may
// have any type it admits. A genuine predicate (output BOOL, inputs some
// other shared type T) is not counted here -- describedPredicateTypes below
// counts T for those. A selection whose value type T is itself BOOL (select/
// Where's BOOL-value signature, KernelSpecOpTable.cpp) is not a predicate --
// x, y and z all really are BOOL -- so it is counted here like any other
// uniform value type, gated by isSelectionSignature rather than by output
// alone.
uint32_t describedUniformTypes(const KernelSpec& spec) {
  // An index reduction's output is a position, never X; describedIndexInputTypes counts it.
  if (isIndexReduction(spec)) return 0;
  uint32_t described = 0;
  for (const auto& sig : spec.signatures) {
    if (!sig.bodyDescribes) continue;
    // A zero-input row's variant describes its output storage: it has no operand tuple to be uniform with.
    if (sig.inputs.empty()) {
      described |= sig.output;
      continue;
    }
    // independentOutputType generalizes the output==BOOL predicate exclusion:
    // mergemaxindex's fold (output I32|I64, independentOutputType) is no more
    // a uniform T->T equation than a predicate's output==BOOL is -- neither
    // belongs here, both are picked up by describedPredicateTypes below.
    // A staged float output's (T, ..., T) -> Z square includes the uniform
    // T -> T diagonal (StagedFloatOutputSignature.h), so it is counted here;
    // so does a PROMOTED value output's (X, Y, ...) -> Z cube
    // (PromotedValueOutputSignature.h).
    if ((sig.output == KDT_BOOL || sig.independentOutputType) && !isSelectionSignature(spec, sig) &&
        !isBoolSameModeReduction(spec, sig) && !isBoolOrderFold(spec, sig) && !isStagedFloatOutputSignature(sig) &&
        !isPromotedValueOutputSignature(sig))
      continue;
    const size_t first = isSelectionSignature(spec, sig) ? 1 : 0;
    uint32_t uniform = 0;
    bool hasValueInput = false;
    for (size_t i = first; i < sig.inputs.size(); ++i) {
      if (i < 32 && (sig.indexInputs & (1u << i)) != 0) continue;
      uniform = hasValueInput ? (uniform & sig.inputs[i]) : sig.inputs[i];
      hasValueInput = true;
    }
    if (!hasValueInput) continue;
    if (sig.outputRule != KernelOutputRule::SAME_AS_INPUT0) uniform &= sig.output;
    described |= uniform;
  }
  return described;
}

// Input storage types t for which some body-described predicate covers
// (t, ..., t) -> BOOL.
uint32_t describedPredicateTypes(const KernelSpec& spec) {
  uint32_t described = 0;
  for (const auto& sig : spec.signatures) {
    // output==BOOL keeps every existing predicate and plain BOOL-to-BOOL
    // logical row (builtinBoolSignature; AND/OR/XOR/NOT) matched exactly as
    // before. independentOutputType is OR'd in, not substituted, so it only
    // ever adds coverage: mergemaxindex's fold declares an independent I32|I64
    // output over a uniform (float or integer) input type, the same
    // input-type-independent-of-output relationship a predicate's BOOL output
    // already has to its compared value's type -- described the same way,
    // by AND-ing the signature's own uniform input mask together.
    if (sig.inputs.empty() || !sig.bodyDescribes || (sig.output != KDT_BOOL && !sig.independentOutputType) ||
        isBoolSameModeReduction(spec, sig) || isBoolOrderFold(spec, sig) || isStagedFloatOutputSignature(sig) ||
        isPromotedValueOutputSignature(sig))
      continue;
    uint32_t uniform = 0;
    bool hasValueInput = false;
    for (size_t i = 0; i < sig.inputs.size(); ++i) {
      if (i < 32 && (sig.indexInputs & (1u << i)) != 0) continue;
      uniform = hasValueInput ? (uniform & sig.inputs[i]) : sig.inputs[i];
      hasValueInput = true;
    }
    if (!hasValueInput) continue;
    described |= uniform;
  }
  return described;
}

// Input storage types t for which some body-described signature covers a
// *mixed* instantiation: input t, output in an independently typed float
// mask, under DOUBLE or OUTPUT_AGGREGATE compute (integer/bool/float t) --
// ADR-0141's explicit input-admission claim; the
// masks match the branches in validateSignature exactly. Unlike
// describedUniformTypes, t need not also be a valid output storage type --
// that is the point of this mask.
uint32_t describedMixedInputTypes(const KernelSpec& spec) {
  uint32_t described = 0;
  for (const auto& sig : spec.signatures) {
    if (!sig.bodyDescribes || sig.inputs.empty()) continue;
    if (sig.compute != KernelComputeType::DOUBLE && sig.compute != KernelComputeType::OUTPUT_AGGREGATE) continue;
    if (sig.outputRule != KernelOutputRule::ANY_IN_MASK) continue;
    if (!sig.sameInputTypes) continue;
    if (!isMaskWithin(sig.inputs[0], KDT_INTEGER_TYPES | KDT_BOOL | KDT_FLOAT_TYPES)) continue;
    if (!isMaskWithin(sig.output, KDT_FLOAT_TYPES)) continue;
    described |= sig.inputs[0];
  }
  return described;
}

// Input storage types t for which a body-described index reduction covers
// t -> its integer position output (the validateSignature branch above).
uint32_t describedIndexInputTypes(const KernelSpec& spec) {
  if (!isIndexReduction(spec)) return 0;
  uint32_t described = 0;
  for (const auto& sig : spec.signatures)
    if (sig.bodyDescribes && !sig.inputs.empty()) described |= sig.inputs[0];
  return described;
}

// Input storage types t for which a body-described count reduction covers
// t -> its independent integer tally (isCountReduction; the two count
// branches of validateSignature above). Like an index reduction, t need not
// be the output's storage type.
uint32_t describedCountInputTypes(const KernelSpec& spec) {
  uint32_t described = 0;
  for (const auto& sig : spec.signatures)
    if (!sig.inputs.empty() && sig.bodyDescribes && isCountReduction(spec, sig)) described |= sig.inputs[0];
  return described;
}

bool integerStorageHolds(uint32_t mask, double value);

// Whether every integer type in `mask` holds `value` exactly, as the type an
// INTEGRAL body computes in: C++ integral promotion computes I8 / U8 / I16 /
// U16 at INT32 (IntegralPromotedComputeType.h's integralPromotedComputeType), so a
// constant of those bodies is an INT32 one. BOOL has no range entry: every
// constant holds, as its truth.
bool integerTypesHold(uint32_t mask, double value) {
  constexpr uint32_t promoted = KDT_I8 | KDT_U8 | KDT_I16 | KDT_U16;
  if ((mask & promoted) != 0) mask = (mask & ~promoted) | KDT_I32;
  return integerStorageHolds(mask, value);
}

// Whether native's static_cast<T>(value) -- a storage-typed constant,
// STORAGE_ROUND(CONST_F) in the body (KernelExprMath.h's
// foldStorageCastConstants) -- is defined for every integer/bool type in
// `mask` itself, not its promoted compute type: a finite value whose
// truncation each type represents. BOOL holds every finite value, as its truth.
bool storageCastHolds(uint32_t mask, double value) {
  if (!std::isfinite(value)) return false;
  return integerStorageHolds(mask & ~KDT_BOOL, std::trunc(value) + 0.0);
}

// The reachable CONST_F nodes of `body` whose value at integer/bool storage is a
// cast (storageCastHolds), never the raw constant: storage-typed constants (every
// reachable consumer is STORAGE_ROUND) and compute-typed ones
// (ExprNode::computeCastConst, static_cast<ComputeT>). An integral compute type
// is at least as wide as its storage (integralPromotedComputeType), so a cast the
// storage holds the compute type holds too; foldStorageCastConstants and
// foldComputeCastConstants emit those values.
std::vector<uint8_t> storageCastConstants(const ExprGraph& body, const std::vector<uint8_t>& reachable) {
  const auto& nodes = body.nodes();
  std::vector<uint8_t> consumed(nodes.size(), 0), onlyCast(nodes.size(), 1);
  for (size_t n = 0; n < nodes.size(); ++n) {
    if (!reachable[n]) continue;
    const ExprNode& node = nodes[n];
    for (const int32_t k : {node.a, node.b, node.c}) {
      if (k < 0) continue;
      consumed[static_cast<size_t>(k)] = 1;
      if (node.op != ExprOp::STORAGE_ROUND) onlyCast[static_cast<size_t>(k)] = 0;
    }
  }
  for (int32_t k = 0; k < body.outputCount(); ++k) onlyCast[static_cast<size_t>(body.outputIndex(k))] = 0;
  std::vector<uint8_t> result(nodes.size(), 0);
  for (size_t n = 0; n < nodes.size(); ++n)
    result[n] = nodes[n].op == ExprOp::CONST_F && reachable[n] &&
                        ((consumed[n] && onlyCast[n]) || nodes[n].computeCastConst)
                    ? 1
                    : 0;
  return result;
}

// Whether every integer type in `mask` holds `value` exactly at its own width.
bool integerStorageHolds(uint32_t mask, double value) {
  if (value != std::trunc(value)) return false;  // a fraction, or NaN
  struct Range {
    uint32_t bit;
    double lo;
    double hiExclusive;
  };
  static const Range ranges[] = {
      {KDT_I8, -std::ldexp(1.0, 7), std::ldexp(1.0, 7)},    {KDT_I16, -std::ldexp(1.0, 15), std::ldexp(1.0, 15)},
      {KDT_I32, -std::ldexp(1.0, 31), std::ldexp(1.0, 31)}, {KDT_I64, -std::ldexp(1.0, 63), std::ldexp(1.0, 63)},
      {KDT_U8, 0.0, std::ldexp(1.0, 8)},                    {KDT_U16, 0.0, std::ldexp(1.0, 16)},
      {KDT_U32, 0.0, std::ldexp(1.0, 32)},                  {KDT_U64, 0.0, std::ldexp(1.0, 64)}};
  for (const Range& range : ranges)
    if ((mask & range.bit) != 0 && (value < range.lo || value >= range.hiExclusive)) return false;
  return true;
}

bool knownLegacyFamily(int family) {
  return (family >= graph::LEGACY_TRANSFORM_SAME && family <= graph::LEGACY_TRANSFORM_ANY) ||
         family == graph::LEGACY_BROADCAST_INT || family == graph::LEGACY_PAIRWISE_INT ||
         family == graph::LEGACY_SCALAR_INT;
}

// Tuple numbers, not contiguous ranges or generated OpType values, are the
// native legacy identity authority. In particular the private integer families
// must not accept an op number from the ordinary scalar/pairwise/broadcast list.
#define SD_KERNELSPEC_LEGACY_NUMBER(tuple) SD_KERNELSPEC_LEGACY_NUMBER_IMPL tuple
#define SD_KERNELSPEC_LEGACY_NUMBER_IMPL(number, token) number
#define SD_KERNELSPEC_LEGACY_CASE(unused, tuple) case SD_KERNELSPEC_LEGACY_NUMBER(tuple): return true;
#define SD_KERNELSPEC_LEGACY_NUMBERS(list) \
  switch (opNum) { FOR_EACH_DIRECT(SD_KERNELSPEC_LEGACY_CASE, unused, OPS_A(list)) default: return false; }

bool knownLegacyOpNum(int family, int opNum) {
  switch (family) {
    case graph::LEGACY_TRANSFORM_SAME: SD_KERNELSPEC_LEGACY_NUMBERS(TRANSFORM_SAME_OPS)
    case graph::LEGACY_TRANSFORM_STRICT: SD_KERNELSPEC_LEGACY_NUMBERS(TRANSFORM_STRICT_OPS)
    case graph::LEGACY_TRANSFORM_FLOAT: SD_KERNELSPEC_LEGACY_NUMBERS(TRANSFORM_FLOAT_OPS)
    case graph::LEGACY_TRANSFORM_BOOL: SD_KERNELSPEC_LEGACY_NUMBERS(TRANSFORM_BOOL_OPS)
    case graph::LEGACY_TRANSFORM_ANY: SD_KERNELSPEC_LEGACY_NUMBERS(TRANSFORM_ANY_OPS)
    case graph::LEGACY_SCALAR: SD_KERNELSPEC_LEGACY_NUMBERS(SCALAR_OPS)
    case graph::LEGACY_PAIRWISE_TRANSFORM: SD_KERNELSPEC_LEGACY_NUMBERS(PAIRWISE_TRANSFORM_OPS)
    case graph::LEGACY_SCALAR_BOOL: SD_KERNELSPEC_LEGACY_NUMBERS(SCALAR_BOOL_OPS)
    case graph::LEGACY_PAIRWISE_BOOL: SD_KERNELSPEC_LEGACY_NUMBERS(PAIRWISE_BOOL_OPS)
    case graph::LEGACY_REDUCE_FLOAT: SD_KERNELSPEC_LEGACY_NUMBERS(REDUCE_FLOAT_OPS)
    case graph::LEGACY_REDUCE_SAME: SD_KERNELSPEC_LEGACY_NUMBERS(REDUCE_SAME_OPS)
    case graph::LEGACY_REDUCE_BOOL: SD_KERNELSPEC_LEGACY_NUMBERS(REDUCE_BOOL_OPS)
    case graph::LEGACY_REDUCE_LONG: SD_KERNELSPEC_LEGACY_NUMBERS(REDUCE_LONG_OPS)
    case graph::LEGACY_REDUCE3: SD_KERNELSPEC_LEGACY_NUMBERS(REDUCE3_OPS)
    case graph::LEGACY_STATS: SD_KERNELSPEC_LEGACY_NUMBERS(SUMMARY_STATS_OPS)
    case graph::LEGACY_INDEX_REDUCE: SD_KERNELSPEC_LEGACY_NUMBERS(INDEX_REDUCE_OPS)
    case graph::LEGACY_BROADCAST: SD_KERNELSPEC_LEGACY_NUMBERS(BROADCAST_OPS)
    case graph::LEGACY_BROADCAST_BOOL: SD_KERNELSPEC_LEGACY_NUMBERS(BROADCAST_BOOL_OPS)
    case graph::LEGACY_RANDOM: SD_KERNELSPEC_LEGACY_NUMBERS(RANDOM_OPS)
    case graph::LEGACY_BROADCAST_INT: SD_KERNELSPEC_LEGACY_NUMBERS(BROADCAST_INT_OPS)
    case graph::LEGACY_PAIRWISE_INT: SD_KERNELSPEC_LEGACY_NUMBERS(PAIRWISE_INT_OPS)
    case graph::LEGACY_SCALAR_INT: SD_KERNELSPEC_LEGACY_NUMBERS(SCALAR_INT_OPS)
    default: return false;
  }
}

#undef SD_KERNELSPEC_LEGACY_NUMBERS
#undef SD_KERNELSPEC_LEGACY_CASE
#undef SD_KERNELSPEC_LEGACY_NUMBER_IMPL
#undef SD_KERNELSPEC_LEGACY_NUMBER

// The real wrapper's traits, including its per-op-number addTraits() policy: the legacyWrapperTraits runtime oracle
// (RuntimeOracles.h), which constructs the wrapper.
uint64_t legacyDescriptorTraits(int family, int opNum) { return legacyWrapperTraits(family, opNum); }

// The operand placement a native entry's own validation enforces, from its
// descriptor's *_OPERANDS traits (OpDescriptor.h): input 0 sets the output's
// shape, every later input takes the declared rule. Empty when the entry
// declares none (it broadcasts, or its row states its own placement).
std::vector<KernelOperandAlignment> nativeOperandPlacement(uint64_t traits, int numInputs) {
  KernelOperandAlignment later = KernelOperandAlignment::TRAILING;
  if ((traits & ops::OP_TRAIT_SAME_SHAPE_OPERANDS) != 0)
    later = KernelOperandAlignment::SAME_SHAPE;
  else if ((traits & ops::OP_TRAIT_SCALAR_OR_SAME_SHAPE_OPERANDS) != 0)
    later = KernelOperandAlignment::SCALAR_OR_SAME_SHAPE;
  else if ((traits & ops::OP_TRAIT_SCALAR_OR_LENGTH_OPERANDS) != 0)
    later = KernelOperandAlignment::SCALAR_OR_LENGTH;
  else if ((traits & ops::OP_TRAIT_AXIS_TAD_OPERANDS) != 0)
    later = KernelOperandAlignment::AXIS_TAD;
  else if ((traits & ops::OP_TRAIT_FIRST_ELEMENT_OPERANDS) != 0)
    later = KernelOperandAlignment::FIRST_ELEMENT;
  if (later == KernelOperandAlignment::TRAILING || numInputs < 2) return {};
  std::vector<KernelOperandAlignment> placement(static_cast<size_t>(numInputs), later);
  placement[0] = KernelOperandAlignment::SAME_SHAPE;
  return placement;
}

std::string reportQuote(const std::string& value) {
  std::string result = "\"";
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char c : value) {
    if (c == '\\' || c == '"') {
      result += '\\';
      result += static_cast<char>(c);
    } else if (c < 0x20) {
      result += "\\u00";
      result += hex[c >> 4];
      result += hex[c & 0xf];
    } else {
      result += static_cast<char>(c);
    }
  }
  return result + '"';
}
}  // namespace

uint32_t kernelSpecBodyDescribedDtypes(const KernelSpec& spec) {
  return describedUniformTypes(spec) | describedPredicateTypes(spec) | describedMixedInputTypes(spec) |
         describedIndexInputTypes(spec) | describedCountInputTypes(spec);
}

namespace {

// A floating storage type's lattice, from its element record: the smallest normal exponent is
// 2 - 2^(exponentBits - 1), and mantissaBits explicit fraction bits sit below each exponent.
int storageMinNormalExponent(const ElementTypeInfo& info) { return 2 - (1 << (info.exponentBits - 1)); }

bool exactInStorage(double value, DataType storage) {
  const ElementTypeInfo& info = elementTypeInfo(storage);
  if (std::isnan(value)) return true;
  if (std::isinf(value)) return info.hasInfinity;
  if (value == 0.0) return true;
  const double magnitude = std::fabs(value);
  if (magnitude > DataTypeUtils::max(storage)) return false;
  const int exponent = std::max(std::ilogb(magnitude), storageMinNormalExponent(info));
  return std::fmod(magnitude, std::ldexp(1.0, exponent - info.mantissaBits)) == 0.0;
}

// The storage neighbour of a finite value exact in `storage`, toward +infinity.
double storageNextUp(double value, DataType storage) {
  const ElementTypeInfo& info = elementTypeInfo(storage);
  const int minExponent = storageMinNormalExponent(info);
  if (value == 0.0) return std::ldexp(1.0, minExponent - info.mantissaBits);
  const double magnitude = std::fabs(value);
  const int exponent = std::ilogb(magnitude);
  const double place = std::ldexp(1.0, std::max(exponent, minExponent) - info.mantissaBits);
  if (value > 0.0) {
    const double next = value + place;
    if (next <= DataTypeUtils::max(storage)) return next;
    if (!info.hasInfinity)
      throw std::invalid_argument(std::string("the storage neighbour above the largest finite ") +
                                  DataTypeUtils::asString(storage) + " does not exist: the type has no infinity");
    return std::numeric_limits<double>::infinity();
  }
  // Toward zero: a normal power of two has its lower neighbour half a place away.
  const bool normalPowerOfTwo = magnitude == std::ldexp(1.0, exponent) && exponent > minExponent;
  const double next = value + (normalPowerOfTwo ? place / 2.0 : place);
  return next == 0.0 ? -0.0 : next;
}

std::string edgeValueText(double value) {
  std::ostringstream text;
  text.precision(17);
  text << value;
  return text.str();
}

// The storage types `row` admits at input `operand`: the union of its typed signatures' masks there, else its v1
// dtype mask.
std::vector<DataType> operandSampleStorages(const KernelSpec& row, int operand) {
  uint32_t mask = 0;
  for (const KernelTypeSignature& sig : row.signatures)
    if (operand >= 0 && static_cast<size_t>(operand) < sig.inputs.size()) mask |= sig.inputs[static_cast<size_t>(operand)];
  if (mask == 0) mask = row.dtypes;
  std::vector<DataType> types;
  for (const auto& entry : kernelDTypeBitNames()) {
    if ((mask & entry.first) == 0) continue;
    const DataType type = kernelDTypeBitToDataType(entry.first);
    if (type != DataType::UNKNOWN) types.push_back(type);
  }
  return types;
}

// Whether `value`, as `storage` holds it, lies in `domain` with the bounds held in that same storage.
bool insideOperandDomain(double value, const OperandDomain& domain, DataType storage) {
  if (std::isnan(value)) return false;
  const double lower = roundToStorage(domain.lower, storage);
  const double upper = roundToStorage(domain.upper, storage);
  if (domain.lowerInclusive ? value < lower : value <= lower) return false;
  if (domain.upperInclusive ? value > upper : value >= upper) return false;
  return true;
}

std::string operandDomainText(const OperandDomain& domain) {
  return std::string(domain.lowerInclusive ? "[" : "(") + edgeValueText(domain.lower) + ", " +
         edgeValueText(domain.upper) + (domain.upperInclusive ? "]" : ")");
}

}  // namespace

// A VALUE edge at integer or BOOL storage: a finite integral value inside the type's range; BOOL holds its two truth
// values, 0 and 1.
static bool exactInIntegerOrBoolStorage(double value, const ElementTypeInfo& info) {
  if (!std::isfinite(value) || std::trunc(value) != value) return false;
  if (info.isBool()) return value == 0.0 || value == 1.0;
  const int bits = static_cast<int>(info.storageBits);
  if (info.elementClass == ElementClass::UNSIGNED_INTEGER) return value >= 0.0 && value < std::ldexp(1.0, bits);
  return value >= -std::ldexp(1.0, bits - 1) && value < std::ldexp(1.0, bits - 1);
}

double resolveOperandEdge(const OperandEdge& edge, DataType storage) {
  const ElementTypeInfo& info = elementTypeInfo(storage);
  if (info.isInteger() || info.isBool()) {
    // Integer and BOOL storage hold exact values only: the lattice-named kinds are floating notions.
    if (edge.kind != OperandEdgeKind::VALUE)
      throw std::invalid_argument(std::string("a smallest-subnormal, smallest-normal or storage-neighbour edge names a "
                                              "floating lattice point; storage ") +
                                  DataTypeUtils::asString(storage) + " takes VALUE edges only");
    if (!exactInIntegerOrBoolStorage(edge.value, info))
      throw std::invalid_argument("edge value " + edgeValueText(edge.value) + " is not exact in " +
                                  DataTypeUtils::asString(storage));
    return edge.value;
  }
  if (!info.isFloat())
    throw std::invalid_argument(std::string("an operand edge is a floating, integer or BOOL value; storage ") +
                                DataTypeUtils::asString(storage) + " is none of them");
  const int minExponent = storageMinNormalExponent(info);
  const double sign = std::signbit(edge.value) ? -1.0 : 1.0;
  switch (edge.kind) {
    case OperandEdgeKind::SMALLEST_SUBNORMAL:
      return sign * std::ldexp(1.0, minExponent - info.mantissaBits);
    case OperandEdgeKind::SMALLEST_NORMAL:
      return sign * std::ldexp(1.0, minExponent);
    case OperandEdgeKind::VALUE:
    case OperandEdgeKind::NEXT_UP:
    case OperandEdgeKind::NEXT_DOWN:
      break;
  }
  if (!exactInStorage(edge.value, storage))
    throw std::invalid_argument("edge value " + edgeValueText(edge.value) + " is not exact in " +
                                DataTypeUtils::asString(storage));
  if (edge.kind == OperandEdgeKind::VALUE) return edge.value;
  if (!std::isfinite(edge.value))
    throw std::invalid_argument("a storage-neighbour edge needs a finite anchor, not " + edgeValueText(edge.value));
  return edge.kind == OperandEdgeKind::NEXT_UP ? storageNextUp(edge.value, storage)
                                               : -storageNextUp(-edge.value, storage);
}

const std::vector<OperandEdge>& transcendentalCompositionEdges() {
  static const std::vector<OperandEdge> edges = {
      edgeAt(0.0), edgeAt(-0.0), edgeSmallestSubnormal(1.0), edgeSmallestSubnormal(-1.0),
      edgeSmallestNormal(1.0), edgeSmallestNormal(-1.0),
      edgeAt(-1.0), edgeNextDown(-1.0), edgeNextUp(-1.0),
      edgeAt(1.0), edgeNextDown(1.0), edgeNextUp(1.0),
      edgeAt(-0.5), edgeAt(0.5),
      edgeAt(-89.0), edgeAt(-88.0), edgeNextUp(-88.0), edgeNextDown(88.0), edgeAt(88.0), edgeAt(89.0),
      edgeAt(-std::numeric_limits<double>::infinity()), edgeAt(std::numeric_limits<double>::infinity()),
      edgeAt(std::numeric_limits<double>::quiet_NaN()),
      edgeAt(-2.0), edgeAt(2.0), edgeAt(-268435456.0), edgeAt(268435456.0),
      edgeAt(-1.0 / 268435456.0), edgeAt(1.0 / 268435456.0)};
  return edges;
}

std::vector<double> kernelSpecOperandEdgeValues(const KernelSpec& row, int operand, DataType storage, int& phase) {
  phase = 0;
  const ElementTypeInfo& storageInfo = elementTypeInfo(storage);
  if (!storageInfo.isFloat() && !storageInfo.isInteger() && !storageInfo.isBool()) return {};
  const bool declaredValues = operand >= 0 && static_cast<size_t>(operand) < row.sampleInputValues.size() &&
                              !row.sampleInputValues[static_cast<size_t>(operand)].empty();
  const OperandEdges* chosen = nullptr;
  for (const OperandEdges& edges : row.operandEdges) {
    if (edges.operand != operand && edges.operand != -1) continue;
    // A -1 list covers the operands whose data is the generic fill; declared values take only an explicit list,
    // which validate() holds inside the operand's declared domain.
    if (edges.operand == -1 && declaredValues) continue;
    bool atStorage = false;
    for (DataType type : edges.dtypes)
      if (type == storage) atStorage = true;
    if (!atStorage) continue;
    if (chosen == nullptr || (chosen->operand == -1 && edges.operand == operand)) chosen = &edges;
  }
  if (chosen == nullptr) return {};
  phase = chosen->operand == -1 ? 11 * operand : 0;
  std::vector<double> values;
  values.reserve(chosen->values.size());
  for (const OperandEdge& edge : chosen->values) values.push_back(resolveOperandEdge(edge, storage));
  return values;
}

std::string KernelSpec::validate() const {
  if (name.empty()) return "spec has no name";
  if (!argumentBody.empty()) {
    if (hasBody || !stochasticBiasSum) return name + ": argument body has no conditional argument contract";
    KernelSpec resolved = *this;
    resolved.body = argumentBody;
    resolved.argumentBody = ExprGraph{};
    resolved.hasBody = true;
    return resolved.validate();
  }
  std::set<std::string> aliasNames;
  for (const auto& a : aliases) {
    if (a.empty()) return name + ": empty alias";
    if (a == name) return name + ": alias is the primary name";
    if (!aliasNames.insert(a).second) return name + ": duplicate alias '" + a + "'";
  }
  if (!rowCategory(category)) return name + ": unknown category";
  // ADR-0169: a CONTROL / LIST / HOST_EFFECT row is the op's identity only; its
  // execution is a DSP plan mechanism (ADR-0152 list slots, ADR-0153 control
  // slots, host effects), so it can never carry a primitive program -- a fake
  // elementwise body here would make a lane claim to lower a plan op.
  if (isNativeDeferredCategory(category) && (hasBody || reduction.present))
    return name + ": a " + kernelCategoryName(category) +
           " row is body-less; its mechanism is a DSP plan slot, not a kernel program";
  if (!knownIdentityKind(identity)) return name + ": unknown identity kind";
  if (tArgBoundsAscending && scalarBoundInputs.size() < 2)
    return name + ": ascending tArg bounds need two or more scalar-bound inputs";
  if (scalarBoundInputDefaults.size() != scalarBoundInputs.size())
    return name + ": scalarBoundInputDefaults must parallel scalarBoundInputs (NaN = required)";
  // A defaulted bound is optional; every bound after it must be optional too, or a call that
  // omits the earlier one cannot reach the later one's tArg position.
  for (size_t k = 1; k < scalarBoundInputDefaults.size(); ++k)
    if (!std::isnan(scalarBoundInputDefaults[k - 1]) && std::isnan(scalarBoundInputDefaults[k]))
      return name + ": a required scalar-bound input follows a defaulted one";
  // Compare words (clip_bound_words.h) are stated for a low and a high bound: bound 0 compares "x < c_lo", bound 1
  // "x > c_hi", and both come from an ascending tArg pair when the call binds them from tArgs.
  if (!scalarBoundCompareInputs.empty()) {
    if (scalarBoundInputs.size() != 2 || scalarBoundCompareInputs.size() != 2 || !tArgBoundsAscending)
      return name + ": compare words need exactly two ascending scalar-bound inputs, one compare each";
    for (size_t k = 0; k < scalarBoundCompareInputs.size(); ++k)
      if (scalarBoundCompareInputs[k] != numInputs + static_cast<int>(k))
        return name + ": compare word " + std::to_string(k) + " must be body input " +
               std::to_string(numInputs + static_cast<int>(k)) + ", after the wired inputs";
    for (double fallback : scalarBoundInputDefaults)
      if (!std::isnan(fallback)) return name + ": a compared scalar bound has no default";
  }
  // ADR-0159 Section 3p: the two delegation regions are stated by body-less category rows only.
  if (linalgOp != LinalgOpKind::NONE && category != KernelCategory::LINEAR_SOLVE)
    return name + ": only a LINEAR_SOLVE row states a LINALG op";
  if (ctcOp != CtcOpKind::NONE && category != KernelCategory::REDUCTION)
    return name + ": only a REDUCTION row states a CTC op";
  if (spatialTransformOp != SpatialTransformerKind::NONE && category != KernelCategory::DATA_MOVEMENT)
    return name + ": only a DATA_MOVEMENT row states a spatial-transform op";
  if ((linalgOp != LinalgOpKind::NONE) + (ctcOp != CtcOpKind::NONE) +
          (spatialTransformOp != SpatialTransformerKind::NONE) > 1)
    return name + ": a row states at most one of a LINALG, a CTC and a spatial-transform op";
  if (spatialTransformOp != SpatialTransformerKind::NONE && (hasBody || resizeExpansion != ResizeExpansion::NONE))
    return name + ": a spatial-transform row is body-less, with no resize window program of its own";
  if (!sampleInputShapes.empty()) {
    // One shape per operand ordinal; a literalIntInputs operand carries its
    // own shape, so the list may stop short of operands that are literals.
    const int operands = variadicFold ? minVariadicInputs : numInputs;
    const int declared = static_cast<int>(sampleInputShapes.size());
    if (declared > operands)
      return name + ": sampleInputShapes declares " + std::to_string(declared) + " operand shapes for " +
             std::to_string(operands) + " inputs";
    for (int operand = declared; operand < operands; ++operand) {
      bool literal = false;
      for (const auto& lit : literalIntInputs) literal = literal || lit.operandIndex == operand;
      if (!literal)
        return name + ": sampleInputShapes declares no shape for input " + std::to_string(operand) +
               ", which is not a literalIntInputs operand";
    }
    for (const auto& shape : sampleInputShapes)
      for (const int64_t extent : shape)
        if (extent <= 0) return name + ": sampleInputShapes extents must be positive";
    // A literal without its own shape is built at its sample shape, which must
    // then hold exactly its values (a rank-0 sample holds one).
    for (const auto& lit : literalIntInputs) {
      if (!lit.shape.empty() || lit.operandIndex < 0 || lit.operandIndex >= declared) continue;
      int64_t elements = 1;
      for (const int64_t extent : sampleInputShapes[static_cast<size_t>(lit.operandIndex)]) elements *= extent;
      if (elements != static_cast<int64_t>(lit.values.size()))
        return name + ": literal input " + std::to_string(lit.operandIndex) + " holds " +
               std::to_string(lit.values.size()) + " values but its sample shape holds " + std::to_string(elements);
    }
  }
  // ADR-0194 alternative sample sets: each is this row's own call at other extents, or (section 6e) a longer call of
  // the same op that passes optional operands the row's sample leaves out (a convolution's bias, sconv2d's pointwise
  // weights), each at native's position for it (a _bp row's bias sits before gradO). So a set states at least the
  // row's own operands (sampleInputShapes's arity, never fewer) at positive extents, differs from the row's sample and
  // from every other set, and keeps the element count of an operand whose contents the row fixes. A longer set is
  // refused on a row whose per-operand declarations are sized by its own arity (alignments, operandReads) or whose
  // arity is a variadic fold's. Its ranks and its arity are native's to accept: no row states a rank domain, and a set
  // may change rank on purpose (dot_product_attention_v2's rank-3 beside rank-4), so crossCheckAlternativeSamples
  // (KernelSpecConsistency.cpp) runs native's shape function on each and names the set native refuses.
  // A set may instead state no shapes (or repeat sampleInputShapes) under its own call arguments (TArgs, IArgs, BArgs,
  // literals, or SArgs), so the repeat checks compare a set's shapes and call arguments together.
  static const std::vector<double> kNoSetTArgs;
  static const std::vector<int64_t> kNoSetIArgs;
  static const std::vector<bool> kNoSetBArgs;
  static const std::vector<LiteralIntInputSpec> kNoSetLiterals;
  static const std::vector<std::string> kNoSetSArgs;
  const auto setTArgsOf = [this](size_t set) -> const std::vector<double>& {
    return set < alternativeSampleTArgs.size() ? alternativeSampleTArgs[set] : kNoSetTArgs;
  };
  const auto setIArgsOf = [this](size_t set) -> const std::vector<int64_t>& {
    return set < alternativeSampleIArgs.size() ? alternativeSampleIArgs[set] : kNoSetIArgs;
  };
  const auto setBArgsOf = [this](size_t set) -> const std::vector<bool>& {
    return set < alternativeSampleBArgs.size() ? alternativeSampleBArgs[set] : kNoSetBArgs;
  };
  const auto setLiteralsOf = [this](size_t set) -> const std::vector<LiteralIntInputSpec>& {
    return set < alternativeSampleLiterals.size() ? alternativeSampleLiterals[set] : kNoSetLiterals;
  };
  const auto setSArgsOf = [this](size_t set) -> const std::vector<std::string>& {
    return set < alternativeSampleSArgs.size() ? alternativeSampleSArgs[set] : kNoSetSArgs;
  };
  const auto literalsEqual = [](const std::vector<LiteralIntInputSpec>& lhs,
                                const std::vector<LiteralIntInputSpec>& rhs) -> bool {
    if (lhs.size() != rhs.size()) return false;
    for (size_t i = 0; i < lhs.size(); ++i) {
      if (lhs[i].operandIndex != rhs[i].operandIndex || lhs[i].values != rhs[i].values ||
          lhs[i].dtype != rhs[i].dtype || lhs[i].shape != rhs[i].shape ||
          lhs[i].atProbeDType != rhs[i].atProbeDType)
        return false;
    }
    return true;
  };
  const auto setHasDistinctArgs = [&](size_t set) -> bool {
    return !setTArgsOf(set).empty() || !setIArgsOf(set).empty() || !setBArgsOf(set).empty() ||
           !setLiteralsOf(set).empty() || !setSArgsOf(set).empty();
  };
  const auto setArgsEqual = [&](size_t lhs, size_t rhs) -> bool {
    return setTArgsOf(lhs) == setTArgsOf(rhs) && setIArgsOf(lhs) == setIArgsOf(rhs) &&
           setBArgsOf(lhs) == setBArgsOf(rhs) && setSArgsOf(lhs) == setSArgsOf(rhs) &&
           literalsEqual(setLiteralsOf(lhs), setLiteralsOf(rhs));
  };
  for (size_t a = 0; a < alternativeSampleInputShapes.size(); ++a) {
    const std::vector<std::vector<int64_t>>& alternative = alternativeSampleInputShapes[a];
    const std::string which = name + ": alternativeSampleInputShapes[" + std::to_string(a) + "]";
    if (alternative.empty()) {
      if (!setHasDistinctArgs(a))
        return which + " states no operand shapes and no alternative sample arguments: a set at the row's own shapes is a "
                       "second call only under its own arguments";
      for (size_t b = 0; b < a; ++b)
        if (alternativeSampleInputShapes[b].empty() && setArgsEqual(b, a))
          return which + " repeats alternativeSampleInputShapes[" + std::to_string(b) + "] and its arguments";
      continue;
    }
    if (sampleInputShapes.empty())
      return which + " has no sampleInputShapes to stand beside: an alternative is a second set of the row's "
                     "declared operand shapes";
    if (alternative.size() < sampleInputShapes.size())
      return which + " declares " + std::to_string(alternative.size()) + " operand shapes, fewer than sampleInputShapes' " +
             std::to_string(sampleInputShapes.size()) + ": a set may state a longer call's optional operands, never drop one";
    if (alternative.size() > sampleInputShapes.size() && (!alignments.empty() || !operandReads.empty() || variadicFold))
      return which + " states a longer call (" + std::to_string(alternative.size()) +
             " operands) on a row whose alignments, operand reads or variadic fold fix its arity";
    if (alternative == sampleInputShapes && !setHasDistinctArgs(a)) return which + " repeats sampleInputShapes";
    for (size_t b = 0; b < a; ++b)
      if (alternativeSampleInputShapes[b] == alternative && setArgsEqual(b, a))
        return which + " repeats alternativeSampleInputShapes[" + std::to_string(b) + "]";
    // ADR-0194 6f: a set that states its own literal operands is checked against them, each naming one of its operands.
    const std::vector<LiteralIntInputSpec>& setLiterals =
        a < alternativeSampleLiterals.size() && !alternativeSampleLiterals[a].empty() ? alternativeSampleLiterals[a]
                                                                                      : literalIntInputs;
    for (const auto& lit : setLiterals)
      if (lit.operandIndex < 0 || static_cast<size_t>(lit.operandIndex) >= alternative.size())
        return which + ": literal input " + std::to_string(lit.operandIndex) + " names no operand of this set";
    for (size_t operand = 0; operand < alternative.size(); ++operand) {
      int64_t elements = 1;
      for (const int64_t extent : alternative[operand]) {
        if (extent <= 0) return which + ": operand " + std::to_string(operand) + " has a non-positive extent";
        elements *= extent;
      }
      for (const auto& lit : setLiterals)
        if (lit.shape.empty() && lit.operandIndex == static_cast<int>(operand) &&
            elements != static_cast<int64_t>(lit.values.size()))
          return which + ": literal input " + std::to_string(operand) + " holds " + std::to_string(lit.values.size()) +
                 " values but this shape holds " + std::to_string(elements);
      if (operand < sampleInputValues.size() && !sampleInputValues[operand].empty() &&
          elements != static_cast<int64_t>(sampleInputValues[operand].size()))
        return which + ": operand " + std::to_string(operand) + " holds " +
               std::to_string(sampleInputValues[operand].size()) + " declared sample values but this shape holds " +
               std::to_string(elements);
    }
  }
  // ADR-0194 6f: a set's call arguments belong to a set, and override only arguments the row declares.
  if (alternativeSampleIArgs.size() > alternativeSampleInputShapes.size() ||
      alternativeSampleBArgs.size() > alternativeSampleInputShapes.size() ||
      alternativeSampleLiterals.size() > alternativeSampleInputShapes.size() ||
      alternativeSampleSArgs.size() > alternativeSampleInputShapes.size() ||
      alternativeSampleTArgs.size() > alternativeSampleInputShapes.size())
    return name + ": alternative call arguments name more sets than alternativeSampleInputShapes holds";
  for (size_t a = 0; a < alternativeSampleIArgs.size(); ++a) {
    for (size_t k = 0; k < alternativeSampleIArgs[a].size(); ++k) {
      bool declared = false;
      for (const IArgParamSpec& spec : iArgDefaults) declared = declared || static_cast<size_t>(spec.iArgIndex) == k;
      if (!declared)
        return name + ": alternativeSampleIArgs[" + std::to_string(a) + "] sets iArg " + std::to_string(k) +
               ", which the row declares no iArgDefault for";
    }
  }
  // A set's TArgs are a whole sample list, as sampleTArgs is: they bind every tArg-reading scalar, and a set at the
  // row's own shapes passes TArgs other than the row's own sample's (sampleTArgs, else its scalars' defaults at their
  // ordinals, the list buildKernelCoverageProbeSlot seeds), or it is that sample again.
  for (size_t a = 0; a < alternativeSampleTArgs.size(); ++a) {
    const std::vector<double>& setTArgs = alternativeSampleTArgs[a];
    if (setTArgs.empty()) continue;
    const std::string which = name + ": alternativeSampleTArgs[" + std::to_string(a) + "]";
    std::vector<double> own = sampleTArgs;
    for (const auto& s : scalars) {
      if (!scalarReadsTArg(s)) continue;
      if (s.tArgIndex < 0 || static_cast<size_t>(s.tArgIndex) >= setTArgs.size())
        return which + " (" + std::to_string(setTArgs.size()) + " values) does not bind scalar " + s.name +
               " (tArg " + std::to_string(s.tArgIndex) + ")";
      if (sampleTArgs.empty()) {
        if (own.size() <= static_cast<size_t>(s.tArgIndex)) own.resize(static_cast<size_t>(s.tArgIndex) + 1, 0.0);
        own[static_cast<size_t>(s.tArgIndex)] = s.defaultValue;
      }
    }
    if (alternativeSampleInputShapes[a].empty() && setTArgs == own)
      return which + " is the row's own sample TArgs at its own shapes";
  }
  // KernelSpec::sampleOperandRelations: each relates two distinct operands of the row's fixed arity, writing a
  // runtime-data operand (a literal's content is the row's own) that no relation reads, at a period of at least two
  // with its phase inside it, so some units stay drawn independently; the relations on one operand share the period
  // and the unit at distinct phases, so no unit is written twice. An `of` operand of another length is refused here
  // when the row declares its sample shapes, and otherwise by the same rule where the sample is built
  // (buildNativeSampleCall; the Java builders).
  for (size_t r = 0; r < sampleOperandRelations.size(); ++r) {
    const SampleOperandRelation& relation = sampleOperandRelations[r];
    const std::string which = name + ": sampleOperandRelations[" + std::to_string(r) + "]";
    if (numInputs <= 0) return which + " on a row with no fixed operand count";
    if (relation.operand < 0 || relation.operand >= numInputs)
      return which + " writes operand " + std::to_string(relation.operand) + ", outside the row's " +
             std::to_string(numInputs) + " inputs";
    if (relation.of < 0 || relation.of >= numInputs)
      return which + " reads operand " + std::to_string(relation.of) + ", outside the row's " +
             std::to_string(numInputs) + " inputs";
    if (relation.operand == relation.of)
      return which + " relates operand " + std::to_string(relation.operand) + " to itself";
    if (relation.period < 2 || relation.phase < 0 || relation.phase >= relation.period)
      return which + " has period " + std::to_string(relation.period) + " and phase " + std::to_string(relation.phase) +
             ": the period must be at least 2 and the phase inside it";
    if (!std::isfinite(relation.offset)) return which + " has a non-finite offset";
    for (const auto& lit : literalIntInputs)
      if (lit.operandIndex == relation.operand)
        return which + " writes literal input " + std::to_string(relation.operand);
    // A declared sampleInputValues list is the operand's whole fixed content (RowDispatchDescribe, the Java
    // declaredOperand): a relation over it would contradict the declared values.
    if (static_cast<size_t>(relation.operand) < sampleInputValues.size() &&
        !sampleInputValues[static_cast<size_t>(relation.operand)].empty())
      return which + " writes operand " + std::to_string(relation.operand) +
             ", whose sample values the row declares (sampleInputValues)";
    for (size_t o = 0; o < sampleOperandRelations.size(); ++o) {
      const SampleOperandRelation& other = sampleOperandRelations[o];
      if (other.operand == relation.of)
        return which + " reads operand " + std::to_string(relation.of) + ", which sampleOperandRelations[" +
               std::to_string(o) + "] writes";
      if (o < r && other.operand == relation.operand &&
          (other.period != relation.period || other.wholeSlices != relation.wholeSlices ||
           other.phase == relation.phase))
        return which + " and sampleOperandRelations[" + std::to_string(o) + "] both write operand " +
               std::to_string(relation.operand) + " at another period, another unit or one phase";
    }
    if (sampleInputShapes.empty()) continue;
    if (static_cast<size_t>(relation.operand) >= sampleInputShapes.size() ||
        static_cast<size_t>(relation.of) >= sampleInputShapes.size())
      return which + " names an operand sampleInputShapes does not shape";
    const std::vector<int64_t>& target = sampleInputShapes[static_cast<size_t>(relation.operand)];
    int64_t targetLength = 1;
    for (const int64_t extent : target) targetLength *= extent;
    int64_t sourceLength = 1;
    for (const int64_t extent : sampleInputShapes[static_cast<size_t>(relation.of)]) sourceLength *= extent;
    if (relation.wholeSlices && (target.empty() || target[0] <= 0))
      return which + " relates whole slices of operand " + std::to_string(relation.operand) +
             ", whose sample shape has no leading axis";
    const int64_t sliceLength = relation.wholeSlices ? targetLength / target[0] : 1;
    const bool firstElement = static_cast<size_t>(relation.of) < alignments.size() &&
                              alignments[static_cast<size_t>(relation.of)] == KernelOperandAlignment::FIRST_ELEMENT;
    const bool mapped = firstElement ? sourceLength >= 1
                                     : sourceLength == targetLength || (relation.wholeSlices && sourceLength == sliceLength);
    if (!mapped)
      return which + ": operand " + std::to_string(relation.of) + " holds " + std::to_string(sourceLength) +
             " elements, not operand " + std::to_string(relation.operand) + "'s " + std::to_string(targetLength) +
             (relation.wholeSlices ? " nor one slice's " + std::to_string(sliceLength) : std::string()) +
             ", and is not read at its first element";
  }
  // ADR-0156 Decision 1: compositeAlternatives is only ever tried AFTER
  // `composite` declines (RowDispatchSelect.cpp's selectCompositeGraph), and
  // each alternative is deliberately admitted at a DIFFERENT real-input
  // rank/shape than this row's own sampleInputShapes (which drive
  // `composite`) -- so every alternative must carry its OWN sampleInputShapes
  // (RowGraph::sampleInputShapes) or KernelSpecConsistency.cpp's
  // crossCheckRowGraphs and the reference harness's REFERENCE_GRAPH probe
  // have no sample to materialize it at and would silently check only the
  // primary graph forever.
  if (!compositeAlternatives.empty()) {
    if (composite == nullptr)
      return name + ": compositeAlternatives requires a primary composite RowGraph to try first";
    for (size_t i = 0; i < compositeAlternatives.size(); ++i) {
      const RowGraph* alt = compositeAlternatives[i];
      if (alt == nullptr) return name + ": compositeAlternatives[" + std::to_string(i) + "] is null";
      if (alt == composite)
        return name + ": compositeAlternatives[" + std::to_string(i) + "] duplicates the primary composite graph";
      if (alt->sampleInputShapes.empty())
        return name + ": compositeAlternatives[" + std::to_string(i) +
               "] declares no sampleInputShapes of its own, so it is never dynamically checked against native";
    }
  }
  if (sampleDTypeArgumentCount < 0)
    return name + ": the sample dtype-argument count must be nonnegative";
  if (sampleInputValues.size() > sampleInputShapes.size())
    return name + ": runtime sample values require an explicit operand sample shape";
  for (size_t operand = 0; operand < sampleInputValues.size(); ++operand) {
    if (sampleInputValues[operand].empty()) continue;
    int64_t elements = 1;
    for (int64_t extent : sampleInputShapes[operand]) elements *= extent;
    if (elements != static_cast<int64_t>(sampleInputValues[operand].size()))
      return name + ": runtime sample value count differs from its operand shape";
    for (const auto& literal : literalIntInputs)
      if (literal.operandIndex == static_cast<int>(operand))
        return name + ": an operand cannot have both runtime sample values and a literal control";
  }
  for (size_t i = 0; i < operandEdges.size(); ++i) {
    const OperandEdges& edges = operandEdges[i];
    const std::string where = name + ": operandEdges[" + std::to_string(i) + "]";
    if (edges.operand < -1 || (numInputs > 0 && edges.operand >= numInputs))
      return where + " names operand " + std::to_string(edges.operand) +
             "; an input ordinal or -1 (every runtime operand at a listed storage) is required";
    if (edges.values.empty()) return where + " declares no values";
    if (edges.dtypes.empty()) return where + " lists no storage dtype";
    if (edges.operand >= 0) {
      for (const auto& literal : literalIntInputs)
        if (literal.operandIndex == edges.operand) return where + ": the operand is a literal control";
    }
    for (const OperandEdge& edge : edges.values)
      if ((edge.kind == OperandEdgeKind::SMALLEST_SUBNORMAL || edge.kind == OperandEdgeKind::SMALLEST_NORMAL) &&
          std::fabs(edge.value) != 1.0)
        return where + ": a smallest-subnormal or smallest-normal edge carries its sign as +1 or -1";
    for (DataType type : edges.dtypes) {
      const ElementTypeInfo& typeInfo = elementTypeInfo(type);
      if (!typeInfo.isFloat() && !typeInfo.isInteger() && !typeInfo.isBool())
        return where + " lists " + DataTypeUtils::asString(type) +
               ", which is not a floating, integer or BOOL storage type";
      for (size_t j = 0; j < i; ++j) {
        if (operandEdges[j].operand != edges.operand) continue;
        for (DataType earlier : operandEdges[j].dtypes)
          if (earlier == type)
            return where + " repeats operand " + std::to_string(edges.operand) + " at " + DataTypeUtils::asString(type);
      }
      for (const OperandEdge& edge : edges.values) {
        try {
          resolveOperandEdge(edge, type);
        } catch (const std::invalid_argument& e) {
          return where + " at " + DataTypeUtils::asString(type) + ": " + e.what();
        }
      }
    }
  }
  // ADR-0141 sample domains (OperandDomain): an explicit edge list overlays an operand's declared values for its
  // EDGES sample, and every value the operand is sampled at -- declared or edge -- stays inside the domain the row
  // names for it, compared in each storage type the operand takes. A value outside fails here by name; none is clamped.
  const auto declaredValuesAt = [&](int operand) {
    return operand >= 0 && static_cast<size_t>(operand) < sampleInputValues.size() &&
           !sampleInputValues[static_cast<size_t>(operand)].empty();
  };
  for (size_t i = 0; i < operandEdges.size(); ++i) {
    const int operand = operandEdges[i].operand;
    if (!declaredValuesAt(operand)) continue;
    bool bounded = false;
    for (const OperandDomain& domain : operandDomains) bounded = bounded || domain.operand == operand;
    if (!bounded)
      return name + ": operandEdges[" + std::to_string(i) + "] overlays operand " + std::to_string(operand) +
             "'s declared sampleInputValues, which needs that operand's declared domain (operandDomain) to keep "
             "every edge inside it";
  }
  for (size_t i = 0; i < operandDomains.size(); ++i) {
    const OperandDomain& domain = operandDomains[i];
    const std::string where = name + ": operandDomains[" + std::to_string(i) + "]";
    if (domain.operand < 0 || (numInputs > 0 && domain.operand >= numInputs))
      return where + " names operand " + std::to_string(domain.operand) + "; an input ordinal is required";
    if (std::isnan(domain.lower) || std::isnan(domain.upper)) return where + " has a NaN bound";
    if (domain.lower > domain.upper ||
        (domain.lower == domain.upper && !(domain.lowerInclusive && domain.upperInclusive)))
      return where + " " + operandDomainText(domain) + " holds no value";
    for (size_t j = 0; j < i; ++j)
      if (operandDomains[j].operand == domain.operand)
        return where + " repeats operand " + std::to_string(domain.operand);
    for (const auto& literal : literalIntInputs)
      if (literal.operandIndex == domain.operand) return where + ": the operand is a literal control";
    if (sourceCoordKind == SourceCoordKind::INDIRECT &&
        (indexMovement.indexOperand == domain.operand || indexMovement.shapeOperand == domain.operand))
      return where + ": the operand is an index or shape control, not runtime data";
    const std::string operandName = "operand " + std::to_string(domain.operand);
    if (!declaredValuesAt(domain.operand))
      return where + ": " + operandName +
             " holds no declared sampleInputValues, so its VALUES sample is the generic fill, which no domain bounds";
    const std::vector<DataType> storages = operandSampleStorages(*this, domain.operand);
    if (storages.empty()) return where + ": " + operandName + " admits no storage type";
    for (DataType type : storages) {
      const std::string at = " at " + DataTypeUtils::asString(type);
      for (double declared : sampleInputValues[static_cast<size_t>(domain.operand)]) {
        const double held = roundToStorage(declared, type);
        if (!insideOperandDomain(held, domain, type))
          return where + at + ": declared sample value " + edgeValueText(declared) + " is held as " +
                 edgeValueText(held) + ", outside " + operandName + "'s declared domain " +
                 operandDomainText(domain);
      }
      // Each edge is resolved in this storage (resolveOperandEdge), so a per-storage neighbour of an open bound
      // lies inside it; an edge that does not is a resolution or declaration defect, reported here.
      int phase = 0;
      for (double edge : kernelSpecOperandEdgeValues(*this, domain.operand, type, phase))
        if (!insideOperandDomain(edge, domain, type))
          return where + at + ": edge " + edgeValueText(edge) + " lies outside " + operandName +
                 "'s declared domain " + operandDomainText(domain);
    }
  }
  for (const auto& arg : sampleStringArgs)
    if (arg.empty()) return name + ": sampleStringArgs entries must be non-empty";
  // A row with scalar params samples their defaults, unless it declares sampleTArgs: the sample's whole tArg
  // list, for a row whose optional scalar's default is the op's own no-tArg meaning (scale's factor 1, a plain
  // copy). The list binds every tArg-reading scalar, and a row whose scalars are all required has its sample in
  // their defaults already (an unbound required scalar is rejected, so those defaults are never semantics).
  if (!sampleTArgs.empty() && !scalars.empty()) {
    bool anyOptional = false;
    for (const auto& s : scalars) {
      if (!scalarReadsTArg(s)) continue;
      if (s.tArgIndex < 0 || static_cast<size_t>(s.tArgIndex) >= sampleTArgs.size())
        return name + ": sampleTArgs (" + std::to_string(sampleTArgs.size()) + " values) does not bind scalar " +
               s.name + " (tArg " + std::to_string(s.tArgIndex) + ")";
      anyOptional = anyOptional || !s.required;
    }
    if (!anyOptional)
      return name + ": every scalar param is required, so their defaults are the sample; sampleTArgs would be a "
                    "second one";
  }
  if (integerOverflow != IntegerOverflow::UNDECLARED && (dtypes & KDT_INTEGER_TYPES) == 0)
    return name + ": declares an integer-overflow contract but admits no integer dtype";
  for (const auto& divergence : ladderDivergences) {
    if (divergence.ruling.empty() || divergence.ruling.find_first_of(" \t\r\n") != std::string::npos)
      return name + ": a ladder divergence must name its ruling as one non-empty token";
    if (divergence.input < 0 || divergence.input >= numInputs)
      return name + ": a ladder divergence names an input outside the row's arity";
    if (divergence.dtypes == 0 || (divergence.dtypes & ~dtypes) != 0)
      return name + ": a ladder divergence's dtypes must be a non-empty subset of the row's dtypes";
  }
  if ((identity == KernelIdentityKind::LEGACY) != (legacyFamily != graph::LEGACY_NOT_SET))
    return name + ": a legacy family is required by, and only allowed for, LEGACY identity";
  // An expression row states the op's math; a category row only places the op
  // in the shared table, and its lowering is still a backend recipe. A
  // reduction's math is its triple or its shared expansion.
  const bool expansion = reduceArgs.expansion != ReduceExpansion::NONE;
  // A normalization's math is its shared expansion (kernelspec/NormContract.h)
  // or, for a backward/variant op the closed expansions don't cover, its own
  // authored NormProgram (NormAuthoredSpec) -- the two are mutually exclusive.
  const bool normalization = normExpansion != NormExpansion::NONE;
  const bool normalizationAuthored = normAuthored.present();
  // A loss reduction row's math is its own authored LossElementProgram
  // (LossReductionAuthoredSpec) plus the shared reductionMode-driven
  // reduce/finalize/weights-broadcast machinery every such row shares
  // (kernelspec/LossReductionContract.h) -- never a closed expansion enum,
  // mirroring normAuthored's split above.
  const bool lossReductionIsAuthored = lossReductionAuthored.present();
  const bool expression =
      hasBody || reduction.present || expansion || normalization || normalizationAuthored || lossReductionIsAuthored;
  if (normalization) {
    // The row-statistics expansions are the only norm expansions a row outside NORMALIZATION states: the loss
    // (DISTILLATION_KL) is a REDUCTION row -- a loss folded to a scalar whose per-row statistics are a norm
    // program -- and its gradient (DISTILLATION_KL_BP) a FUSED_LLM one, whose two outputs are full-shape.
    const bool rowStatistics = normExpansionIsRowStatistics(normExpansion);
    const KernelCategory rowStatisticsCategory =
        normExpansion == NormExpansion::DISTILLATION_KL_BP ? KernelCategory::FUSED_LLM : KernelCategory::REDUCTION;
    if (rowStatistics ? category != rowStatisticsCategory : category != KernelCategory::NORMALIZATION)
      return name + (rowStatistics ? ": the row-statistics norm expansion " + std::string(normExpansionName(normExpansion)) +
                                         " is a " + kernelCategoryName(rowStatisticsCategory) + " row's"
                                   : ": only a NORMALIZATION row has a norm expansion");
    if (!namedEnumerator(normExpansionName(normExpansion))) return name + ": unknown norm expansion";
    if (hasBody || reduction.present) return name + ": a normalization is its expansion, not a body or a triple";
    if (normalizationAuthored) return name + ": a norm expansion and an authored program are mutually exclusive";
    // The contract decodes a declarable op's axes, parameters and epsilon.
    if (legacyFamily != graph::LEGACY_NOT_SET) return name + ": a norm expansion is a declarable op's";
  }
  if (normalizationAuthored) {
    if (category != KernelCategory::NORMALIZATION)
      return name + ": only a NORMALIZATION row has an authored norm program";
    if (hasBody || reduction.present)
      return name + ": an authored normalization is its program, not a body or a triple";
    if (legacyFamily != graph::LEGACY_NOT_SET) return name + ": an authored norm program is a declarable op's";
    if (normAuthored.dataInput < 0) return name + ": an authored norm program's dataInput must be nonnegative";
    if (normAuthored.numParams < 0) return name + ": an authored norm program's numParams must be nonnegative";
    if (normAuthored.dataInput + 1 + normAuthored.numParams > numInputs)
      return name + ": an authored norm program's dataInput/numParams exceed numInputs";
    const NormProgram program = (normAuthored.build == &sideLoadedNormProgramSentinel)
                                    ? resolveSideLoadedNormProgram(*this, normAuthored.numParams)
                                    : normAuthored.build(normAuthored.numParams);
    if (!program.ok()) return name + ": " + program.error;
    if (program.streams < 1 || program.streams > 1 + normAuthored.numParams)
      return name + ": an authored norm program folds " + std::to_string(program.streams) +
             " streams, beyond the element and its parameters";
    if (normAuthored.axisIArg < -1) return name + ": an authored norm program's axisIArg is -1 or an iArg index";
    if (normAuthored.readsEpsilon && !(std::isfinite(normAuthored.epsilonDefault) && normAuthored.epsilonDefault >= 0))
      return name + ": an authored norm program's default epsilon is not finite and nonnegative";
  }
  if (lossReductionIsAuthored) {
    if (category != KernelCategory::REDUCTION)
      return name + ": only a REDUCTION row has an authored loss reduction program";
    if (hasBody || reduction.present || expansion)
      return name + ": an authored loss reduction is its program, not a body or a triple";
    if (legacyFamily != graph::LEGACY_NOT_SET)
      return name + ": an authored loss reduction program is a declarable op's";
    if (lossReductionAuthored.predictionsInput < 0 || lossReductionAuthored.predictionsInput >= numInputs)
      return name + ": an authored loss reduction program's predictionsInput is out of range";
    if (lossReductionAuthored.weightsInput < 0 || lossReductionAuthored.weightsInput >= numInputs)
      return name + ": an authored loss reduction program's weightsInput is out of range";
    if (lossReductionAuthored.labelsInput < 0 || lossReductionAuthored.labelsInput >= numInputs)
      return name + ": an authored loss reduction program's labelsInput is out of range";
    const LossElementProgram elementProgram = (lossReductionAuthored.build == &sideLoadedLossElementProgramSentinel)
                                                  ? resolveSideLoadedLossElementProgram(*this)
                                                  : lossReductionAuthored.build();
    if (!elementProgram.ok()) return name + ": " + elementProgram.error;
    // Mirrors normalization/normalizationAuthored below: the row's dtype mask
    // legitimately admits native's full input set, including integer/bool
    // predictions/weights/labels storage (meanSqErr.cpp/absoluteDifference.cpp
    // etc. read any numeric input type and always write an ALL_FLOATS output;
    // see each native op's DECLARE_TYPES). What input types are valid and what
    // the accumulator/output type is for each is decided per-invocation by
    // describeLossReductionContractCore (predictionsType/weightsType/
    // labelsType/accumulatorType), not by a static per-row signatures/body
    // description -- so this row has no body for the generic
    // described-signature coverage check below to compare against, and must
    // return here rather than fall into it (the same reason an authored or
    // closed-expansion NORMALIZATION row returns early instead of reaching
    // that check or the reduction-triple fallthrough).
    if (!scalars.empty())
      return name + ": an authored loss reduction reads its scalar params through LossReductionContract::scalars, not the row's own scalars";
    // Inlined rather than reading the `described` local below: that variable's
    // declaration comes later in this function and is unavailable at this
    // point, so this block must return before reaching it (see the comment
    // above).
    const uint32_t lossDescribed = describedUniformTypes(*this) | describedPredicateTypes(*this) |
                                   describedMixedInputTypes(*this) | describedIndexInputTypes(*this) |
                                   describedCountInputTypes(*this);
    if (lossDescribed != 0) return name + ": an authored loss reduction has no body for a signature to describe";
    return "";
  }
  // A MATMUL row's composite expansion is the shared ContractTemplates decode
  // path's to run, never a backend's own name check (ADR-0141 M4): every lane
  // sees the same leftPrologue/passes/epilogue this row's matmulProgramOf
  // builds, or it is not registered at all.
  if (matmulExpansion != MatmulExpansion::NONE) {
    if (category != KernelCategory::MATMUL) return name + ": only a MATMUL row has a matmul expansion";
    if (!namedEnumerator(matmulExpansionName(matmulExpansion))) return name + ": unknown matmul expansion";
    const MatmulProgram program = matmulProgramOf(*this);
    if (!program.ok()) return name + ": " + program.error;
  }
  // A FUSED_LLM row's recurrent-scan expansion: the same structural gate as
  // matmulExpansion above, so a lane cannot register a RECURRENT_SCAN row
  // under a category whose section emitters never read this field, and so
  // every lane that does consult it sees the identical, already-validated
  // RecurrentScanProgram recurrentScanProgramOf builds.
  if (recurrentScanExpansion != RecurrentScanExpansion::NONE) {
    if (category != KernelCategory::FUSED_LLM)
      return name + ": only a FUSED_LLM row has a recurrent-scan expansion";
    if (!namedEnumerator(recurrentScanExpansionName(recurrentScanExpansion)))
      return name + ": unknown recurrent-scan expansion";
    const RecurrentScanProgram program = recurrentScanProgramOf(*this);
    if (!program.ok()) return name + ": " + program.error;
  }
  // A last-axis-halves row reads one tensor as two operands; a per-element
  // category would let a MAP lane bind them as two tensors instead.
  if (!lastAxisHalves.empty()) {
    if (category != KernelCategory::FUSED_LLM) return name + ": only a FUSED_LLM row reads last-axis halves";
    if (hasBody || reduction.present) return name + ": a last-axis-halves row is its graph, not a body or a triple";
    if (numInputs != 1) return name + ": a last-axis-halves row reads exactly one tensor input";
    const std::string defect = lastAxisHalves.validate();
    if (!defect.empty()) return name + ": last-axis halves: " + defect;
    if (lastAxisHalves.inputArity() != 2 || lastAxisHalves.scalarArity() != 0)
      return name + ": last-axis halves read exactly INPUT(0)=first half and INPUT(1)=second half";
  }
  // A position-bias row derives its head and distance operands from the score
  // coordinate; a per-element category would bind them as tensors instead.
  if (!positionBias.empty()) {
    if (category != KernelCategory::FUSED_ATTENTION) return name + ": only a FUSED_ATTENTION row has a position bias";
    if (hasBody || reduction.present) return name + ": a position-bias row is its graph, not a body or a triple";
    if (numInputs != 1) return name + ": a position-bias row reads exactly one score tensor";
    const std::string defect = positionBias.validate();
    if (!defect.empty()) return name + ": position bias: " + defect;
    if (positionBias.inputArity() != 3 || positionBias.scalarArity() != 1)
      return name + ": a position bias reads INPUT(0)=score, INPUT(1)=head, INPUT(2)=distance, SCALAR(0)=heads";
  }
  // A FUSED_LLM row's optimizer-updater kind (OptimizerUpdaterContract.h):
  // like tokenSamplerExpansion below, this field names no ExprGraph program
  // to validate here -- an updater's arity, scalar hyperparameter count,
  // iteration flag and formula are decoded directly from
  // describeOptimizerUpdater/computeOptimizerUpdaterCoefficients, not folded
  // from a shared KernelExpr body. Only the structural gate (the category
  // and the enumerator itself) belongs in this generic validate().
  if (updaterKind != OptimizerUpdaterKind::NONE) {
    if (category != KernelCategory::FUSED_LLM)
      return name + ": only a FUSED_LLM row has an optimizer-updater kind";
    if (!namedEnumerator(optimizerUpdaterKindName(updaterKind)))
      return name + ": unknown optimizer-updater kind";
  }
  // A DATA_MOVEMENT row's token-sampler expansion (TokenSamplerContract.h for
  // TOKEN_SAMPLE, TokenFilterContract.h for the filter kinds): unlike
  // recurrentScanExpansion above, this field names no ExprGraph program to
  // validate here -- the sampler/filter algorithms are control flow, decoded
  // from the row's TArgs/IArgs by their contracts and emitted once by
  // emitTokenSampleProgram / emitTokenFilterProgram. Only the structural gate
  // (the category and the enumerator itself) belongs in this generic validate().
  if (tokenSamplerExpansion != TokenSamplerExpansion::NONE) {
    if (category != KernelCategory::DATA_MOVEMENT)
      return name + ": only a DATA_MOVEMENT row has a token-sampler expansion";
    if (!namedEnumerator(tokenSamplerExpansionName(tokenSamplerExpansion)))
      return name + ": unknown token-sampler expansion";
  }
  // A DATA_MOVEMENT row's image-resize window program (ResizeTemplates.h): the
  // same category gate as the token-sampler expansion above, so a lane cannot
  // register a RESAMPLE row under a category whose section emitters never read
  // resizeExpansion.
  if (resizeExpansion != ResizeExpansion::NONE) {
    if (category != KernelCategory::DATA_MOVEMENT)
      return name + ": only a DATA_MOVEMENT row has a resize expansion";
    if (!namedEnumerator(resizeExpansionName(resizeExpansion)))
      return name + ": unknown resize expansion";
  }
  // A DATA_MOVEMENT row's block-rearrangement program (RowDispatchSelect.cpp):
  // the same category gate as the resize expansion above.
  if (blockRearrangeExpansion != BlockRearrangeExpansion::NONE) {
    if (category != KernelCategory::DATA_MOVEMENT)
      return name + ": only a DATA_MOVEMENT row has a block-rearrange expansion";
    if (!namedEnumerator(blockRearrangeExpansionName(blockRearrangeExpansion)))
      return name + ": unknown block-rearrange expansion";
  }
  // A DATA_MOVEMENT row's color-space conversion program (RowDispatchSelect.cpp):
  // the same category gate as the resize expansion above.
  if (colorSpaceExpansion != ColorSpaceExpansion::NONE) {
    if (category != KernelCategory::DATA_MOVEMENT)
      return name + ": only a DATA_MOVEMENT row has a color-space expansion";
    if (!namedEnumerator(colorSpaceExpansionName(colorSpaceExpansion)))
      return name + ": unknown color-space expansion";
  }
  // A DATA_MOVEMENT row's variadic N:N passthrough (RowDispatchSelect.cpp):
  // the same category gate as the resize expansion above.
  if (variadicPassthrough && category != KernelCategory::DATA_MOVEMENT)
    return name + ": only a DATA_MOVEMENT row is a variadic passthrough";
  if (tadSlotMoves && category != KernelCategory::DATA_MOVEMENT)
    return name + ": only a DATA_MOVEMENT row has a paired TAD-slot move program";
  if (cropAndResize && category != KernelCategory::DATA_MOVEMENT)
    return name + ": only a DATA_MOVEMENT row is crop_and_resize";
  // A DATA_MOVEMENT row's runtime-selected resize method (describeWindowInvocation):
  // the same category gate as the resize expansion above, and mutually exclusive with
  // it -- a row's ResizeProgramKind comes from exactly one of the two.
  if (resizeMethodIArgIndex >= 0) {
    if (category != KernelCategory::DATA_MOVEMENT)
      return name + ": only a DATA_MOVEMENT row reads its resize method from iArgs";
    if (resizeExpansion != ResizeExpansion::NONE)
      return name + ": resizeMethodIArgIndex and a static resizeExpansion are mutually exclusive";
  } else if (resizeArgConvention != ResizeArgConvention::RESIZE_IMAGES) {
    return name + ": a resize argument convention needs a per-call resize method (resizeMethodIArgIndex)";
  }
  // A traversal-order source is read only by the RESHAPE program's view/copy branch (LayoutContract): flatten states
  // its order through layoutFlattenOrder and a raw byte copy has none.
  if (layoutOrderSource != LayoutOrderSource::C_ORDER &&
      (layoutExpansion != LayoutExpansion::RESHAPE || layoutFlattenOrder || layoutRawBytes))
    return name + ": only a RESHAPE row that is neither flatten nor a raw byte copy declares a traversal-order source";
  // A SHAPE_MANIPULATION or DATA_MOVEMENT row's coordinate-remap expansion
  // (ADR-0141 M5): the same structural gate as matmulExpansion above, so a
  // lane cannot register a LAYOUT row under a category whose section
  // emitters never read layoutExpansion. An IDENTITY row's forward is the
  // BROADCAST program of its data input, so IDENTITY may state BROADCAST
  // (broadcast_to), and nothing else: its section emitters forward that input.
  if (layoutExpansion != LayoutExpansion::NONE) {
    const bool identityBroadcast = category == KernelCategory::IDENTITY && layoutExpansion == LayoutExpansion::BROADCAST;
    if (category != KernelCategory::SHAPE_MANIPULATION && category != KernelCategory::DATA_MOVEMENT &&
        !identityBroadcast)
      return name + ": only a SHAPE_MANIPULATION or DATA_MOVEMENT row (or an IDENTITY row's BROADCAST) has a "
                    "layout expansion";
    if (!namedEnumerator(layoutExpansionName(layoutExpansion))) return name + ": unknown layout expansion";
  }
  // layoutBoundary only means anything on a PAD row.
  if (layoutBoundary != LayoutBoundaryRule::CONSTANT && layoutExpansion != LayoutExpansion::PAD)
    return name + ": only a PAD layout expansion has a non-default boundary rule";
  if (!namedEnumerator(layoutBoundaryRuleName(layoutBoundary))) return name + ": unknown layout boundary rule";
  // sourceCoordKind only means anything on a DATA_MOVEMENT row; INDIRECT rows
  // are m5-index-order's (their own recipe gates their own fields).
  if (sourceCoordKind != SourceCoordKind::AFFINE && category != KernelCategory::DATA_MOVEMENT)
    return name + ": only a DATA_MOVEMENT row has a non-default source coordinate kind";
  // A CONSTANT_GENERATION row's value-generation family (ADR-0141 M5).
  if (constantGenExpansion != ConstantGenExpansion::NONE) {
    if (category != KernelCategory::CONSTANT_GENERATION)
      return name + ": only a CONSTANT_GENERATION row has a constant-generation expansion";
    if (!namedEnumerator(constantGenExpansionName(constantGenExpansion)))
      return name + ": unknown constant-generation expansion";
  }
  {
    const std::string defect = reduceBlockDefect(reduceBlock);
    if (!defect.empty()) return name + ": " + defect;
    // A MATMUL row folds a reduction when its program has passes: rms_norm_linear and
    // fused_rms_norm_swiglu reduce each row's sum of squares before the GEMM, and
    // nativeOrderOf folds that pass in the block this row states (crossCheckReduceBlockRows
    // requires it of exactly those rows).
    const bool foldsPasses = category == KernelCategory::MATMUL && [this]() {
      const MatmulProgram program = matmulProgramOf(*this);
      return program.ok() && !program.passes.empty();
    }();
    // A row-statistics normalization (the loss and its gradient, NormExpansion::DISTILLATION_KL / _BP) folds each
    // row's passes in the block it states whatever its category.
    if (!reduceBlock.tiers.empty() && category != KernelCategory::REDUCTION &&
        category != KernelCategory::NORMALIZATION && !foldsPasses && !normExpansionIsRowStatistics(normExpansion))
      return name + ": only a REDUCTION, NORMALIZATION, row-statistics or pass-folding MATMUL row has a reduction block";
  }
  {
    const ReduceArgSpec plain;
    const bool argConvention = reduceArgs.axes != plain.axes || reduceArgs.keepDims != plain.keepDims ||
                               reduceArgs.emptyAxesIsIdentity || reduceArgs.biasCorrectedArg;
    if (category != KernelCategory::REDUCTION && (argConvention || expansion))
      return name + ": only a REDUCTION row has a reduce arg convention or expansion";
    if (!namedEnumerator(reduceAxesArgName(reduceArgs.axes)) ||
        !namedEnumerator(reduceKeepDimsArgName(reduceArgs.keepDims)) ||
        !namedEnumerator(reduceExpansionName(reduceArgs.expansion)))
      return name + ": unknown reduce arg convention";
    // A legacy invocation reads its axes and flags the way its wrapper does.
    if (legacyFamily != graph::LEGACY_NOT_SET && argConvention)
      return name + ": a legacy row's arg convention is its wrapper's";
    if (expansion && reduction.present) return name + ": a reduction is a triple or an expansion, not both";
    const bool variance = reduceArgs.expansion == ReduceExpansion::VARIANCE ||
                          reduceArgs.expansion == ReduceExpansion::STANDARD_DEVIATION;
    if (reduceArgs.biasCorrectedArg && !variance) return name + ": only a variance reads a bias correction";
    if (!reduceArgs.indexMap.empty()) {
      if (!reduceExpansionIsIndex(reduceArgs.expansion)) return name + ": only an index expansion has an index map";
      const std::string mapDefect = reduceArgs.indexMap.validate();
      if (!mapDefect.empty()) return name + ": index map: " + mapDefect;
      if (reduceArgs.indexMap.inputArity() != 1) return name + ": an index map reads exactly INPUT(0)=element";
      if (reduceArgs.indexMap.scalarArity() != static_cast<int32_t>(scalars.size()))
        return name + ": an index map reads exactly the row's scalar params";
    }
  }
  const uint64_t categoryBit = kernelCategoryTrait(category);
  if (identity == KernelIdentityKind::NATIVE_FUSED) {
    // Name-only identity: no declarable op, legacy tuple, hash row or spelling
    // other than the primary name; the native source is the authority instead.
    if (sourceAuthority.empty()) return name + ": NATIVE_FUSED spec requires a source authority";
    if (!aliases.empty()) return name + ": NATIVE_FUSED spec must not declare aliases";
    if (descriptorHash != 0) return name + ": NATIVE_FUSED spec must not claim a descriptor hash";
    if (!hasBody) return name + ": NATIVE_FUSED spec requires a body";
    if (categoryBit == 0 || (traits & categoryBit) == 0)
      return name + ": NATIVE_FUSED traits must include the category trait";
  }
  if (identity != KernelIdentityKind::CANONICAL && expression && signatures.empty())
    return name + ": " + kernelIdentityKindName(identity) + " spec requires typed signatures";
  if (legacyFamily == graph::LEGACY_NOT_SET) {
    if (legacyOpNum != -1) return name + ": legacy op number requires a family";
  } else {
    if (!knownLegacyFamily(legacyFamily)) return name + ": unknown legacy family";
    if (legacyOpNum < 0) return name + ": legacy family requires a nonnegative op number";
    if (!knownLegacyOpNum(legacyFamily, legacyOpNum)) return name + ": unknown op number for legacy family";
    if (descriptorHash != 0) return name + ": explicit legacy spec must not claim a descriptor hash";
    const uint64_t descriptorTraits = legacyDescriptorTraits(legacyFamily, legacyOpNum);
    if (categoryBit != 0 && (descriptorTraits & categoryBit) == 0)
      return name + ": category is not supported by the op-local legacy wrapper descriptor";
    if ((descriptorTraits & traits) != traits)
      return name + ": KernelSpec traits are not an op-local legacy descriptor subset";
  }
  if (reduction.accType != KernelAccType::IMPLICIT) return name + ": unknown accumulator policy";
  if (numInputs < 0) return name + ": negative numInputs";
  // A per-element row's input count is the read count of every per-element
  // lowering; structural lowerings read their inputs per recipe.
  if (isPerElementCategory(category) && numInputs < 1)
    return name + ": a per-element row reads at least one input";
  if (dtypes == 0) return name + ": empty dtype mask";
  if ((dtypes & ~KDT_ALL_TYPES) != 0) return name + ": unknown dtype bit";

  const size_t keyInput = variantKeyInput(*this);
  for (size_t i = 0; i < signatures.size(); ++i) {
    auto err = validateSignature(*this, signatures[i], i);
    if (!err.empty()) return err;
    // A zero-input row's variant (validateGeneratedSignature admits an empty input list only there) is keyed on
    // output 0's dtype instead (signaturesOverlap).
    const bool generated = signatures[i].inputs.empty();
    if (!generated && keyInput >= signatures[i].inputs.size())
      return name + ": signature " + std::to_string(i) + " has no input " + std::to_string(keyInput) +
             " to key its variant";
    // Each native instantiation has exactly one description: no operand tuple
    // is covered by two signatures. Two signatures share a key dtype only when
    // another input position tells them apart (a widened scalar operand's
    // DOUBLE beside the same-dtype scalar, WidenedScalarSignature.h).
    for (size_t j = 0; j < i; ++j) {
      const uint32_t shared = signaturesOverlap(signatures[j], signatures[i], keyInput);
      if (shared != 0)
        return name + ": signature " + std::to_string(i) + " overlaps an earlier signature on " +
               (generated ? std::string("output 0") : "input " + std::to_string(keyInput)) + " (" +
               kernelDTypeMaskName(shared) + ")";
    }
  }
  // The v1 consumer mask admits same-dtype storage only, so each of an
  // expression row's dtypes needs a body-described all-T equation. A
  // predicate's dtypes are its input types; its output is BOOL. A mixed
  // signature's dtypes are its input types (integer/bool/float under DOUBLE); its output is an
  // independently typed float mask (describedMixedInputTypes above). An index
  // reduction's dtypes are its input types; its output is a position. A count
  // reduction's dtypes are its input types; its output is the integer tally.
  const uint32_t described = describedUniformTypes(*this) | describedPredicateTypes(*this) |
                             describedMixedInputTypes(*this) | describedIndexInputTypes(*this) |
                             describedCountInputTypes(*this);
  // A last-axis-halves or position-bias graph (validated above) is the row's
  // equation, so its signatures describe that graph like any body's.
  const bool graphRow = !lastAxisHalves.empty() || !positionBias.empty();
  if ((expression || graphRow) && !signatures.empty() && (dtypes & ~described) != 0)
    return name + ": dtype mask admits " + kernelDTypeMaskName(dtypes & ~described) +
           " without a body-described signature";
  // The converse: `dtypes` is the coverage registry's swept set, so a type the
  // body describes but the mask omits is a cell no lane is ever asked about.
  const uint32_t describedStorage = describedUniformTypes(*this) | describedPredicateTypes(*this) |
                                    describedIndexInputTypes(*this) | describedCountInputTypes(*this);
  if ((expression || graphRow) && (describedStorage & ~dtypes) != 0)
    return name + ": body-described signatures cover " + kernelDTypeMaskName(describedStorage & ~dtypes) +
           " outside the dtype mask";
  // A REDUCTION row's integer/bool admission is never free-riding on a
  // float-shaped reduceBlock: the accumulator/compute character typically
  // differs between float and integer/bool inputs (e.g. SummaryStatsData's
  // double accumulator), so it needs its own body-described (mixed or
  // uniform) signature even when the row has no other signatures at all.
  // A norm expansion on a REDUCTION row (the row-statistics loss, NormExpansion::DISTILLATION_KL) states no
  // body or triple for a signature to describe: its dtype admission is the native op's (DECLARE_TYPES), as for
  // every NORMALIZATION row, so this body-described check is for the reduction triples it guards.
  if (expression && !normalization && category == KernelCategory::REDUCTION) {
    const uint32_t integralBits = dtypes & (KDT_INTEGER_TYPES | KDT_BOOL);
    if (integralBits != 0 && (integralBits & ~described) != 0)
      return name + ": dtype mask admits " + kernelDTypeMaskName(integralBits & ~described) +
             " without a body-described signature for integer/bool reduction input";
  }

  std::set<int> tArgIndices;
  for (const auto& s : scalars) {
    if (s.name.empty()) return name + ": scalar param with empty name";
    // A tArg-group presence scalar names the group's first tArg, which the
    // group's own value scalars also bind.
    if (s.boundGroupSize > 0) {
      if (s.lengthRatioNumeratorInput >= 0 || s.lengthRatioDenominatorInput >= 0)
        return name + ": scalar param '" + s.name + "' is both a tArg-group presence and a length ratio";
      if (s.tArgIndex < 0) return name + ": scalar param '" + s.name + "' has negative tArg group start";
      continue;
    }
    if (s.lengthRatioNumeratorInput < 0 && s.lengthRatioDenominatorInput >= 0)
      return name + ": scalar param '" + s.name + "' names a length-ratio denominator but no numerator";
    if (s.lengthRatioNumeratorInput >= 0 && s.lengthRatioDenominatorInput < -1)
      return name + ": scalar param '" + s.name + "' has a length-ratio denominator below -1 (one element)";
    // A length-ratio scalar (ScalarParamSpec::lengthRatioNumeratorInput >= 0)
    // is not tArgs-backed at all -- its tArgIndex field is unused and must
    // not be checked for a negative value or collide with a real scalar's
    // tArgIndex (KernelExprEmitter.cpp::planKernelExprMap overrides its
    // value from real input shapes once they are known).
    if (!scalarReadsTArg(s)) continue;
    if (s.tArgIndex < 0) return name + ": scalar param '" + s.name + "' has negative tArg index";
    if (!tArgIndices.insert(s.tArgIndex).second)
      return name + ": duplicate tArg index " + std::to_string(s.tArgIndex);
  }
  for (const auto& group : scalars) {
    if (group.boundGroupSize <= 0) continue;
    for (const auto& s : scalars)
      if (scalarReadsTArg(s) && s.required && s.tArgIndex >= group.tArgIndex &&
          s.tArgIndex < group.tArgIndex + group.boundGroupSize)
        return name + ": scalar param '" + s.name + "' is required inside the tArg group '" + group.name +
               "' gates, so the group can never be absent";
  }
  const auto numScalars = static_cast<int32_t>(scalars.size());

  if (!alignments.empty()) {
    if (!hasBody) return name + ": only a body aligns its operands";
    if (alignments.size() != static_cast<size_t>(numInputs))
      return name + ": " + std::to_string(alignments.size()) + " alignment rules for " + std::to_string(numInputs) +
             " inputs";
    for (const auto rule : alignments)
      if (!knownAlignment(rule)) return name + ": unknown operand alignment";
    // These rules place an input along input 0's dimensions.
    if (alignments[0] == KernelOperandAlignment::CHANNEL || alignments[0] == KernelOperandAlignment::SHARED_AXES ||
        alignments[0] == KernelOperandAlignment::REDUCED_AXES)
      return name + ": input 0 cannot be " + kernelOperandAlignmentName(alignments[0]);
  }
  // How the native op reads a GATHERED_FLAT operand (KernelOperandRead): a declaration about a placed, flat operand.
  if (!operandReads.empty()) {
    if (alignments.empty()) return name + ": operand reads state how a placed operand is read, the row places none";
    if (operandReads.size() != static_cast<size_t>(numInputs))
      return name + ": " + std::to_string(operandReads.size()) + " operand reads for " + std::to_string(numInputs) +
             " inputs";
    for (size_t i = 0; i < operandReads.size(); ++i) {
      const KernelOperandRead& read = operandReads[i];
      const std::string input = name + ": input " + std::to_string(i);
      if (read.mode == KernelOperandReadMode::OWN_BUFFER) continue;
      if (read.mode != KernelOperandReadMode::LOGICAL_STREAM) return input + " has an unknown operand read mode";
      if (alignments[i] != KernelOperandAlignment::GATHERED_FLAT)
        return input + " declares how a flat buffer is read but is " + kernelOperandAlignmentName(alignments[i]) +
               ", not GATHERED_FLAT";
    }
  }
  if (!outputs.empty() && !hasBody) return name + ": only a body has several outputs";
  // Every lane generates a per-element op from its body (ADR-0141); no lane has
  // a recipe of its own for one. Only a forwarded value (IDENTITY) or a storage
  // conversion (CAST) may be a category row.
  if (isPerElementCategory(category) && category != KernelCategory::IDENTITY && category != KernelCategory::CAST &&
      !hasBody)
    return name + ": a " + std::string(kernelCategoryName(category)) + " row states its math as a body";
  // SHAPE_MAPPED_ELEMENTWISE exists to carry a body whose reads are not same-position (KernelSpec.h): a row of it
  // without one is a category chosen to satisfy a predicate.
  if (category == KernelCategory::SHAPE_MAPPED_ELEMENTWISE && !hasBody)
    return name + ": a SHAPE_MAPPED_ELEMENTWISE row states its math as a body";

  // A variadic same-position fold (structuralStencilVariadic / ADR-0141 Sec.1):
  // a true per-element MAP whose fixed-arity body/signatures stay empty on the
  // template row -- admitKernelExpr resolves them per wired arity instead.
  if (variadicFold) {
    if (!isPerElementCategory(category))
      return name + ": a variadic fold is a per-element row, not " + std::string(kernelCategoryName(category));
    if (!hasBody) return name + ": a variadic fold row must set hasBody (via variadicFold())";
    if (!variadicBody) return name + ": a variadic fold row requires a variadicBody builder";
    if (minVariadicInputs < 1) return name + ": a variadic fold needs at least one input";
    if (variadicSignatures.empty()) return name + ": a variadic fold row requires at least one variadicSignature";
    if (!signatures.empty()) return name + ": a variadic fold row describes types via variadicSignatures, not signatures";
    if (reduction.present) return name + ": a variadic fold is a per-element body, not a reduction triple";
    // The template row's own body/signatures stay empty (resolveVariadicKernelSpec
    // in KernelExprEmitter.cpp builds them per wired arity), so what is validated
    // is what the fold builds: each signature family at the minimum arity, its body
    // built for every compute type that family resolves to (its integer/bool
    // storage types under INTEGRAL compute, FLOAT32 and DOUBLE otherwise), checked
    // as the ordinary fixed-arity row the resolver produces. Together the families
    // must describe exactly the row's dtype mask.
    uint32_t familyTypes = 0;
    for (size_t f = 0; f < variadicSignatures.size(); ++f) {
      const KernelTypeSignature family = variadicSignatures[f](minVariadicInputs);
      std::vector<DataType> computeTypes;
      if (family.compute == KernelComputeType::INTEGRAL) {
        for (DataType t : {BOOL, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64})
          if (!family.inputs.empty() && (kernelDTypeBit(t) & family.inputs[0]) != 0) computeTypes.push_back(t);
      } else {
        computeTypes = {FLOAT32, DOUBLE};
      }
      for (DataType computeType : computeTypes) {
        KernelSpec probe(*this);
        probe.variadicFold = false;
        probe.variadicSignatures.clear();
        probe.variadicBody = nullptr;
        probe.numInputs = minVariadicInputs;
        probe.signatures = {family};
        probe.body = ExprGraph();
        probe.body.setRoot(variadicBody(probe.body, minVariadicInputs, computeType));
        probe.dtypes = describedUniformTypes(probe) | describedPredicateTypes(probe) |
                       describedMixedInputTypes(probe) | describedIndexInputTypes(probe) |
                       describedCountInputTypes(probe);
        // The variadic template row already validated row-wide integerOverflow and ladderDivergences against the full
        // row dtype mask before entering this per-signature-family probe loop; a float-only signature family (e.g.
        // mergeadd's float family) legitimately has no integer bits of its own.
        if ((probe.dtypes & KDT_INTEGER_TYPES) == 0) probe.integerOverflow = IntegerOverflow::UNDECLARED;
        probe.ladderDivergences.clear();
        const std::string why = probe.validate();
        if (!why.empty())
          return name + ": variadic signature " + std::to_string(f) + " at arity " +
                 std::to_string(minVariadicInputs) + " with " + kernelDTypeMaskName(kernelDTypeBit(computeType)) +
                 " compute: " + why;
        familyTypes |= probe.dtypes;
      }
    }
    if ((dtypes & ~familyTypes) != 0)
      return name + ": dtype mask admits " + kernelDTypeMaskName(dtypes & ~familyTypes) +
             " without a body-described variadic signature";
    if ((familyTypes & ~dtypes) != 0)
      return name + ": variadic signatures cover " + kernelDTypeMaskName(familyTypes & ~dtypes) +
             " outside the dtype mask";
    return "";
  } else if (!variadicSignatures.empty() || variadicBody) {
    return name + ": variadicSignatures/variadicBody are only meaningful on a variadicFold() row";
  }

  // An axis-offset read (structuralStencilVariadic / ADR-0141 Sec.1): still a
  // true per-element MAP (one output element per output coordinate), just one
  // whose body reads off the output's own position along an axis (cross). It
  // must still state its math as a body/variadic fold like any other
  // per-element row -- usesOffsetRead only changes fusion/in-place-alias
  // eligibility, never admission.
  if (usesOffsetRead && !isPerElementCategory(category))
    return name + ": usesOffsetRead is only meaningful on a per-element row";

  if (!expression) {
    // A multi-output REDUCTION row (moments-style) is a category row that
    // legitimately carries dtypes + typed signatures describing the shared
    // input/output dtype contract across every member output, even though
    // this row has no body/triple/expansion of its own -- the axes/keepDims
    // decode for every output comes from THIS row's own reduceArgs, while
    // each output's value/program/accumulator/dtype comes from its own
    // member row (ReduceContract.h: describeReduceOutputContract,
    // reduceOutputCount). Member-count-vs-declared-output-count is checked
    // in KernelSpecRegistry::add, where the live op descriptor is available.
    if (!reduceOutputRows.empty()) {
      if (category != KernelCategory::REDUCTION)
        return name + ": reduceOutputRows is only valid on a REDUCTION row";
      if (!scalars.empty()) return name + ": a multi-output reduction row has no body to read scalar params";
      if (reduceOutputRows.size() < 2)
        return name + ": reduceOutputRows needs at least two members (otherwise it is an ordinary reduction row)";
      for (const auto& member : reduceOutputRows) {
        if (member.empty()) return name + ": reduceOutputRows has an empty member name";
        if (member == name) return name + ": reduceOutputRows cannot name itself";
        const auto* memberRow = KernelSpecRegistry::getInstance().find(member);
        if (memberRow == nullptr) return name + ": reduceOutputRows member '" + member + "' is not registered";
        if (memberRow->category != KernelCategory::REDUCTION)
          return name + ": reduceOutputRows member '" + member + "' is not a REDUCTION row";
        const ReduceProgram program = reduceProgramOf(*memberRow);
        if (!program.ok())
          return name + ": reduceOutputRows member '" + member + "' has no buildable reduce program: " + program.error;
      }
      return "";
    }
    // A category row describes no equation, so nothing may claim one.
    if (described != 0 && !graphRow) return name + ": a category row has no body for a signature to describe";
    if (!scalars.empty()) return name + ": a category row has no body to read scalar params";
    return "";
  }
  // A norm expansion's passes and epilogue are built by kernelspec::normProgramOf;
  // its epsilon is the contract's, not a scalar param of the row. An authored
  // norm program (normalizationAuthored, e.g. softmax_bp's softmaxBpProgram)
  // is validated the same way here: its own invariants (category, body/triple
  // exclusivity, dataInput/numParams range, program.ok()) are already checked
  // above at the normalizationAuthored block, so all that remains is the same
  // two checks a closed expansion makes -- no scalars of its own (every
  // authored program today reads only its wired data/parameter inputs) and no
  // body/signatures to describe a dtype against -- then return before the
  // generic described-signature coverage check or the reduction-triple
  // fallthrough below (REDUCTION-only) incorrectly rejects a NORMALIZATION row.
  if (normalization || normalizationAuthored) {
    if (!scalars.empty())
      return name + ": a norm expansion/authored program reads no scalar params of its own";
    if (described != 0)
      return name + ": a norm expansion/authored program has no body for a signature to describe";
    return "";
  }

  if (hasBody) {
    // A constant fill over its input's shape (ones_as, zeros_as) is one output
    // element per position too; the category names the op-local trait.
    if (!isPerElementCategory(category) && category != KernelCategory::CONSTANT_GENERATION &&
        category != KernelCategory::SHAPE_MAPPED_ELEMENTWISE && !isGradientMap(*this))
      return name + ": category " + kernelCategoryName(category) + " has no elementwise body";
    if (indexSpaceInput < -1 || indexSpaceInput >= numInputs)
      return name + ": MAP index-space input is outside the input list";
    if (reduction.present) return name + ": non-reduction spec must not carry a reduction triple";
    auto err = body.validate();
    if (!err.empty()) return name + ": body: " + err;
    // An input the body never reads still fixes the output shape: every lane
    // fills the root over the shape the tensor inputs broadcast to (Ones).
    // A row's compare words (scalarBoundCompareInputs) are body inputs past the wired arity.
    const int bodyInputs = numInputs + static_cast<int>(scalarBoundCompareInputs.size());
    if (body.inputArity() > bodyInputs)
      return name + ": body references " + std::to_string(body.inputArity()) +
             " inputs but numInputs is " + std::to_string(numInputs) +
             (scalarBoundCompareInputs.empty() ? std::string()
                                               : " plus " + std::to_string(scalarBoundCompareInputs.size()) +
                                                     " compare words");
    if (body.scalarArity() > numScalars)
      return name + ": body references scalar param " + std::to_string(body.scalarArity() - 1) +
             " but only " + std::to_string(numScalars) + " scalar params are declared";
    // A boolean root is a predicate: every signature it describes outputs
    // BOOL, and it has no storage type to round to.
    const ExprWalkPlan plan = planExprWalk(body);
    if (!plan.ok()) return name + ": body: " + plan.error;
    const bool predicate = plan.booleanValue[static_cast<size_t>(body.rootIndex())] != 0;
    if (predicate && describedPredicateTypes(*this) == 0)
      return name + ": a boolean body requires a body-described BOOL-output signature";
    if (outputs.empty()) {
      if (body.outputCount() != 1)
        return name + ": body has " + std::to_string(body.outputCount()) + " outputs, but the spec declares none";
    } else {
      // Output 0 is the index space in input 0's shape; every output's SHAPE
      // (never its storage type) follows its own likeInput, checked below.
      // Storage type is a separate question the signature loop after this
      // block settles: under SAME_AS_INPUT0, every input already shares one
      // type (sameInputTypes), so likeInput's type trivially equals output
      // 0's and "every signature's output follows input 0" holds as before.
      // Under ANY_IN_MASK + OUTPUT compute (the independent multi-output
      // capability), every input first converts to one shared, independently
      // chosen output type, so every output -- not just output 0 -- stores
      // that same type instead (admitKernelExpr's independentMultiOutputType,
      // KernelExprEmitter.cpp; e.g. add_bp/subtract_bp/multiply_bp's HALF/
      // BFLOAT16 signature, whose native gradients both force-promote to
      // FLOAT32 regardless of which input each is "like" -- add.cpp's
      // addBpGradientType and its subtract/multiply twins).
      if (outputs.size() < 2) return name + ": a single-output body declares no output specs";
      if (static_cast<int32_t>(outputs.size()) != body.outputCount())
        return name + ": " + std::to_string(outputs.size()) + " output specs for a body of " +
               std::to_string(body.outputCount()) + " outputs";
      if (outputs[0].likeInput != 0 || (outputs[0].sumsBroadcastAxes && indexSpaceInput < 0))
        return name + ": output 0 must use input 0's type and have an explicit domain when reduced";
      for (size_t k = 0; k < outputs.size(); ++k) {
        if (outputs[k].likeInput < 0 || outputs[k].likeInput >= numInputs)
          return name + ": output " + std::to_string(k) + " is like input " + std::to_string(outputs[k].likeInput) +
                 ", which the spec does not have";
        if (plan.booleanValue[static_cast<size_t>(body.outputIndex(static_cast<int32_t>(k)))] != 0)
          return name + ": output " + std::to_string(k) + " is boolean, but a multi-output body is numeric";
        const auto& epilogue = outputs[k].epilogue;
        if (epilogue.outputCount() != 0) {
          const auto why = epilogue.validate();
          if (!why.empty() || epilogue.outputCount() != 1 || epilogue.inputArity() != 1 ||
              epilogue.scalarArity() != 0)
            return name + ": output epilogue must be a valid one-input, one-output scalar MAP: " + why;
        }
      }
      for (size_t i = 0; i < signatures.size(); ++i) {
        const KernelTypeSignature& sig = signatures[i];
        if (sig.outputRule == KernelOutputRule::SAME_AS_INPUT0) continue;
        // The only other multi-output shape this registry proves correct:
        // every input converts to one shared, independent output type before
        // the body runs (compute == OUTPUT; validateSignature already
        // requires OUTPUT compute to pair with ANY_IN_MASK, so checking
        // compute here is sufficient). admitKernelExpr then stores that same
        // resolved type into every output, not just output 0.
        if (sig.compute == KernelComputeType::OUTPUT) continue;
        return name + ": signature " + std::to_string(i) + " has an independent output type, but a "
               "multi-output body's outputs must either all take their likeInput's type (SAME_AS_INPUT0) or "
               "all take one shared independent type (ANY_IN_MASK with OUTPUT compute)";
      }
    }
    // A boolean body (predicate) can only ever produce BOOL: every signature
    // it describes must say so. A numeric body has no such constraint in the
    // other direction -- one of its described signatures binding
    // output==BOOL is a value route (e.g. selectionSignature's x/y/z all
    // BOOL: the body routes x's or y's storage unchanged, it does not
    // compute a boolean), exactly like that same numeric body binding
    // output==KDT_INTEGER_TYPES or KDT_FLOAT_TYPES for its other described
    // signatures. isSelectionSignature's own per-signature shape check
    // above already requires validateSignature to agree the body is a
    // selection before admitting such a signature at all.
    for (size_t i = 0; i < signatures.size(); ++i)
      if (signatures[i].bodyDescribes && predicate && signatures[i].output != KDT_BOOL)
        return name + ": signature " + std::to_string(i) + " describes a numeric output for a boolean body";
    if (predicate)
      for (size_t i = 0; i < body.nodes().size(); ++i)
        if (plan.reachable[i] && body.nodes()[i].op == ExprOp::STORAGE_ROUND)
          return name + ": a boolean body has no storage type to round to";
    // A described signature's compute type bounds the ops the body reaches:
    // integer-only ops need INTEGRAL compute, and INTEGRAL compute reaches only
    // ops with an integer meaning and constants every input type holds.
    for (size_t i = 0; i < signatures.size(); ++i) {
      const KernelTypeSignature& sig = signatures[i];
      if (!sig.bodyDescribes) continue;
      const bool integral = sig.compute == KernelComputeType::INTEGRAL ||
                            sig.compute == KernelComputeType::INTEGRAL_AGGREGATE || isIntegralOutputSignature(sig);
      const std::string where = name + ": signature " + std::to_string(i);
      // A constant must fit every storage type at which the body still
      // reaches it: a storage whose own range decides a SELECT's condition
      // (IntegralRangeFold.h -- an unsigned value is never < 0) never takes
      // the dead arm, the same fold emission applies before any lane walks
      // the body and resolveComputedIntegralDescription used to describe
      // the bit in the first place.
      std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rangeReachable;
      if (integral) {
        for (const auto& entry : kernelDTypeBitNames()) {
          if ((signatureStorageTypes(sig) & entry.first) == 0) continue;
          double lo = 0.0, hiExclusive = 0.0;
          if (storageRangeDecidesComparisons(kernelDTypeBitToDataType(entry.first), lo, hiExclusive))
            rangeReachable.emplace_back(entry.first, rangeFoldedReachability(body, plan.reachable, lo, hiExclusive));
        }
      }
      const auto reachableAt = [&](uint32_t bit, size_t n) {
        for (const auto& folded : rangeReachable)
          if (folded.first == bit) return folded.second[n] != 0;
        return plan.reachable[n] != 0;
      };
      // A storage-typed constant is the storage's own static_cast of it
      // (foldStorageCastConstants, applied before any lane walks the body).
      const std::vector<uint8_t> castConstants =
          integral ? storageCastConstants(body, plan.reachable) : std::vector<uint8_t>();
      for (size_t n = 0; n < body.nodes().size(); ++n) {
        if (!plan.reachable[n]) continue;
        const ExprNode& node = body.nodes()[n];
        // A bitwise op native defines on float storage (exprOpHasFloatBitwiseMeaning)
        // has that meaning under NATIVE_FLOAT compute: describeMap hands every
        // lane the body composeFloatBitwiseOperandGraph rewrote for the float
        // storage, whose compute type is exactly NATIVE_FLOAT's. A legacy
        // scalar row's widened signature (WidenedScalarSignature.h) holds its
        // values in DOUBLE, where describeMap composes the same meaning at
        // DOUBLE storage.
        const bool floatBitwise =
            (sig.compute == KernelComputeType::NATIVE_FLOAT || isWidenedScalarSignature(*this, sig)) &&
            exprOpHasFloatBitwiseMeaning(node.op);
        // An integer-only op under a float signature: the node's own typed type decides
        // (floatSignatureIntegerOnlyDefect), the rule every lane is held to.
        if (!integral && exprOpIsIntegralOnly(node.op) && !floatBitwise) {
          const std::string defect = floatSignatureIntegerOnlyDefect(body, plan, n, sig);
          if (!defect.empty()) return where + defect;
        }
        if (!integral) continue;
        if (!nodeHasIntegralMeaningAt(node.op, signatureStorageTypes(sig)))
          return where + " is INTEGRAL, but the body reaches " + exprOpName(node.op) +
                 ", which has no meaning at its storage types";
        if (node.op != ExprOp::CONST_F) continue;
        for (const auto& entry : kernelDTypeBitNames()) {
          if ((signatureStorageTypes(sig) & entry.first) == 0) continue;
          if (!reachableAt(entry.first, n)) continue;
          if (castConstants[n] != 0 ? !storageCastHolds(entry.first, node.f) : !integerTypesHold(entry.first, node.f))
            return where + " is INTEGRAL, but an input type cannot hold the constant " + std::to_string(node.f);
        }
      }
    }
    return "";
  }

  // Reduction triple.
  if (category != KernelCategory::REDUCTION)
    return name + ": category " + kernelCategoryName(category) + " has no reduction triple";
  // An expansion's passes are built by kernelspec::reduceProgramOf; the row
  // reads no scalar params of its own but through its index map.
  if (expansion) {
    if (!scalars.empty() && reduceArgs.indexMap.empty())
      return name + ": a reduction expansion reads no scalar params but through its index map";
    return "";
  }

  auto err = reduction.init.validate();
  if (!err.empty()) return name + ": reduction init: " + err;
  if (reduction.init.inputArity() != 0)
    return name + ": reduction init must not reference inputs";

  err = reduction.combine.validate();
  if (!err.empty()) return name + ": reduction combine: " + err;
  // dataStreams is 1 for every row but REDUCE3 (x, y coequal streams), so the
  // combine's expected arity is accumulator + one element per stream, not a
  // row-independent 2 (reduce3Pair, ADR-0141 extension).
  if (reduction.combine.inputArity() != 1 + reduction.dataStreams)
    return name + ": reduction combine must reference exactly INPUT(0)=accumulator and " +
           (reduction.dataStreams == 1
                ? std::string("INPUT(1)=element")
                : "INPUT(1.." + std::to_string(reduction.dataStreams) + ")=one element per bound data stream");

  err = reduction.finalize.validate();
  if (!err.empty()) return name + ": reduction finalize: " + err;
  // INPUT(0)=accumulator, INPUT(1)=element count, INPUT(2+e)=extras[e]'s own
  // accumulator (ReduceContract.h's finalize convention) -- a row with no
  // extras keeps the original bound of 2; reduce3Pair's CosineSimilarity/
  // CosineDistance/JaccardDistance-style extras widen it by extras.size().
  const int32_t maxFinalizeArity = 2 + static_cast<int32_t>(reduction.extras.size());
  if (reduction.finalize.inputArity() < 1 || reduction.finalize.inputArity() > maxFinalizeArity)
    return name + ": reduction finalize must reference INPUT(0)=accumulator" +
           (reduction.extras.empty()
                ? std::string(" (and optionally INPUT(1)=count)")
                : " (and optionally INPUT(1)=count, INPUT(2.." + std::to_string(maxFinalizeArity - 1) +
                      ")=each extra's accumulator)");

  for (const ExprGraph* g : {&reduction.init, &reduction.combine, &reduction.finalize})
    if (g->scalarArity() > numScalars)
      return name + ": reduction triple references an undeclared scalar param";

  // Every lane lowers the triple as one REDUCE pass (ADR-0141 §3); a combine the
  // token cannot express would be a row no backend runs.
  const ReduceProgram program = reduceProgramOfTriple(reduction);
  if (!program.ok()) return name + ": " + program.error;
  return "";
}

// ── registry ────────────────────────────────────────────────────────────────

namespace {

struct OverlayBundleEntry {
  const KernelSpec* spec = nullptr;
  bool isLegacyOverride = false;
  int legacyFamily = graph::LEGACY_NOT_SET;
  int legacyOpNum = -1;
};

struct OverlayBundleRecord {
  std::string bundleId;
  std::vector<OverlayBundleEntry> entries;
};

struct RegistryCore {
  mutable std::mutex mutex;
  std::atomic<uint64_t> generation{1};
  std::map<std::string, KernelSpec> specs;          // built-in primary name -> spec
  std::map<std::string, std::string> aliasToName;   // built-in alias -> primary name
  std::map<LongType, std::string> hashToName;       // built-in canonical or legacy-alias hash -> primary name
  std::map<std::pair<int, int>, std::string> legacyToName;
  // A legacy-tuple alias whose wrapper places its operands differently from
  // the target row (nativeOperandPlacement): the target's copy carrying the
  // tuple's own placement, which findLegacy() returns in its place.
  std::map<std::pair<int, int>, KernelSpec> legacyPlaced;
  std::map<int, FusedBindingProfile> fusedByCode;  // target holds the primary name

  // Side-loaded overlay layer (KernelSpecSideLoader.h).
  // `sideLoadedArena` is append-only so every returned `const KernelSpec*` stays
  // valid after unlocking, unloading, or resetting.
  std::deque<KernelSpec> sideLoadedArena;
  std::map<std::string, const KernelSpec*> overlaySpecs;
  std::map<std::string, std::string> overlayAliasToName;
  std::map<LongType, std::string> overlayHashToName;
  std::map<std::pair<int, int>, std::string> overlayLegacyToName;
  std::vector<OverlayBundleRecord> overlayBundles;

  const KernelSpec* specByPrimaryName(const std::string& primaryName) const {
    auto ov = overlaySpecs.find(primaryName);
    if (ov != overlaySpecs.end()) return ov->second;
    auto base = specs.find(primaryName);
    return base == specs.end() ? nullptr : &base->second;
  }

  const KernelSpec* builtinByName(const std::string& nameOrAlias) const {
    auto primary = specs.find(nameOrAlias);
    if (primary != specs.end()) return &primary->second;
    auto alias = aliasToName.find(nameOrAlias);
    if (alias == aliasToName.end()) return nullptr;
    primary = specs.find(alias->second);
    return primary == specs.end() ? nullptr : &primary->second;
  }

  const KernelSpec* builtinByHash(LongType hash) const {
    auto entry = hashToName.find(hash);
    if (entry == hashToName.end()) return nullptr;
    auto primary = specs.find(entry->second);
    return primary == specs.end() ? nullptr : &primary->second;
  }

  const KernelSpec* builtinLegacySpec(const std::pair<int, int>& key) const {
    auto placed = legacyPlaced.find(key);
    if (placed != legacyPlaced.end()) return &placed->second;
    auto entry = legacyToName.find(key);
    if (entry == legacyToName.end()) return nullptr;
    auto primary = specs.find(entry->second);
    return primary == specs.end() ? nullptr : &primary->second;
  }

  // Call only while holding mutex. Built-in std::map nodes and sideLoadedArena
  // deque elements are insertion-only, so every pointer returned by the public
  // lookups remains stable after unlocking.
  const KernelSpec* byName(const std::string& nameOrAlias) const {
    auto ovPrimary = overlaySpecs.find(nameOrAlias);
    if (ovPrimary != overlaySpecs.end()) return ovPrimary->second;
    auto ovAlias = overlayAliasToName.find(nameOrAlias);
    if (ovAlias != overlayAliasToName.end()) return specByPrimaryName(ovAlias->second);
    auto primary = specs.find(nameOrAlias);
    if (primary != specs.end()) return &primary->second;
    auto alias = aliasToName.find(nameOrAlias);
    if (alias == aliasToName.end()) return nullptr;
    return specByPrimaryName(alias->second);
  }

  template <typename Key>
  const KernelSpec* byKey(const std::map<Key, std::string>& index, const Key& key) const {
    auto entry = index.find(key);
    if (entry == index.end()) return nullptr;
    return specByPrimaryName(entry->second);
  }

  const KernelSpec* byHash(LongType hash) const {
    auto ov = overlayHashToName.find(hash);
    if (ov != overlayHashToName.end()) return specByPrimaryName(ov->second);
    return byKey(hashToName, hash);
  }

  // The spec a legacy tuple executes: an active legacy overlay first, else its
  // placed alias copy (unless its target primary is overlaid), else its row or
  // alias target.
  const KernelSpec* legacySpec(const std::pair<int, int>& key) const {
    auto ov = overlayLegacyToName.find(key);
    if (ov != overlayLegacyToName.end()) return specByPrimaryName(ov->second);
    auto placed = legacyPlaced.find(key);
    if (placed != legacyPlaced.end()) {
      auto ovTarget = overlaySpecs.find(placed->second.name);
      if (ovTarget != overlaySpecs.end()) return ovTarget->second;
      return &placed->second;
    }
    return byKey(legacyToName, key);
  }

  std::map<std::string, const KernelSpec*> activeSpecs() const {
    std::map<std::string, const KernelSpec*> merged;
    for (const auto& entry : specs) merged.emplace(entry.first, &entry.second);
    for (const auto& entry : overlaySpecs) merged[entry.first] = entry.second;
    return merged;
  }

  size_t canonicalHashCount() const {
    std::set<LongType> counted;
    for (const auto& entry : hashToName) {
      const auto* spec = byHash(entry.first);
      if (spec != nullptr && spec->identity == KernelIdentityKind::CANONICAL &&
          spec->descriptorHash == entry.first) {
        counted.insert(entry.first);
      }
    }
    for (const auto& entry : overlayHashToName) {
      const auto* spec = byHash(entry.first);
      if (spec != nullptr && spec->identity == KernelIdentityKind::CANONICAL &&
          spec->descriptorHash == entry.first) {
        counted.insert(entry.first);
      }
    }
    return counted.size();
  }

  const KernelSpec* fusedTarget(int code) const {
    auto entry = fusedByCode.find(code);
    if (entry == fusedByCode.end()) return nullptr;
    return specByPrimaryName(entry->second.target);
  }

  void rebuildOverlayIndices() {
    overlaySpecs.clear();
    overlayAliasToName.clear();
    overlayHashToName.clear();
    overlayLegacyToName.clear();
    for (const auto& bundle : overlayBundles) {
      for (const auto& item : bundle.entries) {
        if (item.spec == nullptr) continue;
        const KernelSpec& spec = *item.spec;
        overlaySpecs[spec.name] = item.spec;
        for (const auto& alias : spec.aliases) overlayAliasToName[alias] = spec.name;
        if (spec.identity == KernelIdentityKind::CANONICAL && spec.descriptorHash != 0) {
          overlayHashToName[spec.descriptorHash] = spec.name;
        }
        if (item.isLegacyOverride || spec.identity == KernelIdentityKind::LEGACY) {
          const int fam = item.isLegacyOverride ? item.legacyFamily : spec.legacyFamily;
          const int num = item.isLegacyOverride ? item.legacyOpNum : spec.legacyOpNum;
          if (fam != graph::LEGACY_NOT_SET && num >= 0) {
            overlayLegacyToName[std::make_pair(fam, num)] = spec.name;
          }
        }
      }
    }
  }
};

RegistryCore* gRegistryCorePtr = nullptr;

}  // namespace

struct KernelSpecRegistry::Impl : RegistryCore {
  Impl() { gRegistryCorePtr = this; }
};

namespace {
bool isElementwiseFusedTarget(KernelCategory c) {
  return c == KernelCategory::UNARY_ELEMENTWISE || c == KernelCategory::BINARY_ELEMENTWISE;
}

// Role and storage checks that need only the target spec. Native member facts
// (binary-ness, clip use, storage gates) are cross-checked by KernelSpecConsistency.
//
// exactInputScalarSplit (default true) requires the target's own numInputs and
// scalars.size() to match profile.inputs/profile.scalars exactly slot for
// slot, which is the right check for the target the chain's native executor
// actually wires (fusedElementwiseChainMath.h dispatches on profile.code, not
// on the target's name, so that wiring is sized once, for the primary target).
// An extraTarget (FusedBindingProfile::extraTargets) is never wired by the
// native executor -- it exists only so a caller resolving its name also
// reaches this code -- so it is checked with false: the same total operand
// count (inputs+scalars together) may be split differently, e.g. the legacy
// scalar/RELU6 row models its threshold as input 1 (BINARY_ELEMENTWISE: 2
// inputs, 0 scalars) where the modern relu6 row models the identical value as
// a scalar param (UNARY_ELEMENTWISE: 1 input, 1 scalar) -- same math, same
// FIXED-0 value, different operand-list bookkeeping.
std::string validateFusedProfile(const FusedBindingProfile& profile, const KernelSpec& target,
                                 bool exactInputScalarSplit = true) {
  const std::string where = "FUSED code " + std::to_string(profile.code) + " (" + profile.member + ")";
  if (!isElementwiseFusedTarget(target.category))
    return where + ": target " + target.name + " is not a unary or binary elementwise spec";
  if (!target.hasBody) return where + ": target " + target.name + " has no body";
  // A chain member writes the one chain value, with its secondary broadcast
  // into the output.
  if (!target.outputs.empty()) return where + ": target " + target.name + " has several outputs";
  for (size_t i = 0; i < target.alignments.size(); ++i) {
    const KernelOperandAlignment rule = target.alignments[i];
    if (rule == KernelOperandAlignment::TRAILING) continue;
    // Row operand i is profile position i: the profile's inputs, then its
    // scalars (an extraTarget may split them differently, so scalar/RELU's
    // threshold input is FUSED_RELU's FIXED scalar).
    // - FIRST_ELEMENT (LegacyScalarOp's y) is a non-chain one-value operand
    //   (FUSED_SECONDARY_SCALAR, FIXED constant, or clip tArg).
    // - SAME_SHAPE is the chain value's own shape (describeFusedElementwiseChain
    //   aligns input 0 SAME_SHAPE) or a same-shape secondary tensor
    //   (FUSED_SECONDARY_SAME_SHAPE, a subset of TRAILING broadcast).
    // - SCALAR_OR_SAME_SHAPE (LegacyPairwiseTransformOp's y, e.g. pairwise/Pow)
    //   is a scalar or same-shape secondary, both subsets of TRAILING broadcast.
    if (i < profile.inputs.size() + profile.scalars.size()) {
      const FusedOperandRole role = i < profile.inputs.size() ? profile.inputs[i].role
                                                              : profile.scalars[i - profile.inputs.size()].role;
      if (rule == KernelOperandAlignment::FIRST_ELEMENT && role != FusedOperandRole::CHAIN_VALUE) continue;
      if (rule == KernelOperandAlignment::SAME_SHAPE &&
          (role == FusedOperandRole::CHAIN_VALUE || role == FusedOperandRole::SECONDARY))
        continue;
      if (rule == KernelOperandAlignment::SCALAR_OR_SAME_SHAPE && role == FusedOperandRole::SECONDARY) continue;
    }
    return where + ": target " + target.name + " aligns an operand " + kernelOperandAlignmentName(rule);
  }
  if (exactInputScalarSplit) {
    if (profile.inputs.size() != static_cast<size_t>(target.numInputs))
      return where + ": binds " + std::to_string(profile.inputs.size()) + " inputs but " + target.name +
             " has " + std::to_string(target.numInputs);
    if (profile.scalars.size() != target.scalars.size())
      return where + ": binds " + std::to_string(profile.scalars.size()) + " scalars but " + target.name +
             " has " + std::to_string(target.scalars.size());
  } else {
    const size_t profileArity = profile.inputs.size() + profile.scalars.size();
    const size_t targetArity = static_cast<size_t>(target.numInputs) + target.scalars.size();
    if (profileArity != targetArity)
      return where + ": binds " + std::to_string(profileArity) + " total operands but " + target.name +
             " has " + std::to_string(targetArity);
  }
  if (profile.inputs.empty() || profile.inputs[0].role != FusedOperandRole::CHAIN_VALUE)
    return where + ": the chain value must be the target's input 0";
  int secondary = 0, clipMin = 0, clipMax = 0;
  auto count = [&](const FusedOperandBinding& b, bool isInput, size_t index) -> std::string {
    switch (b.role) {
      case FusedOperandRole::CHAIN_VALUE:
        if (!isInput || index != 0) return where + ": the chain value binds only input 0";
        break;
      case FusedOperandRole::SECONDARY:
        if (!isInput) return where + ": a scalar parameter cannot take the secondary input";
        ++secondary;
        break;
      case FusedOperandRole::CLIP_MIN: ++clipMin; break;
      case FusedOperandRole::CLIP_MAX: ++clipMax; break;
      case FusedOperandRole::FIXED:
        if (!std::isfinite(b.value)) return where + ": FIXED operand value is not finite";
        return "";
      default:
        return where + ": unknown operand role";
    }
    // Only FIXED carries a value, so every other row has one rendering.
    if (b.value != 0.0 || std::signbit(b.value)) return where + ": only a FIXED operand carries a value";
    return "";
  };
  for (size_t i = 0; i < profile.inputs.size(); ++i) {
    auto err = count(profile.inputs[i], true, i);
    if (!err.empty()) return err;
  }
  for (size_t i = 0; i < profile.scalars.size(); ++i) {
    auto err = count(profile.scalars[i], false, i);
    if (!err.empty()) return err;
  }
  if (secondary > 1) return where + ": binds the secondary input more than once";
  if (clipMin > 1 || clipMax > 1 || clipMin != clipMax)
    return where + ": clip bounds must bind CLIP_MIN and CLIP_MAX exactly once together";
  if (!isMaskWithin(profile.storage, KDT_COMMON_TYPES)) return where + ": empty or unknown storage mask";
  // Every chain operand and result is the chain dtype, so the target must state
  // the all-T equation for every storage type T the member runs in.
  const uint32_t described = describedUniformTypes(target);
  if ((profile.storage & ~described) != 0)
    return where + ": target " + target.name + " body does not describe storage " +
           kernelDTypeMaskName(profile.storage & ~described);
  return "";
}

// A report number in the spelling its readers parse back (Double.parseDouble): a stream writes
// non-finite values as inf / nan, which they reject.
std::string reportNumber(double value) {
  if (std::isnan(value)) return "NaN";
  if (std::isinf(value)) return value < 0 ? "-Infinity" : "Infinity";
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return out.str();
}

std::string formatFusedOperands(const std::vector<FusedOperandBinding>& operands) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << '[';
  for (size_t i = 0; i < operands.size(); ++i) {
    if (i != 0) out << ',';
    out << fusedOperandRoleName(operands[i].role);
    if (operands[i].role == FusedOperandRole::FIXED) out << '(' << reportNumber(operands[i].value) << ')';
  }
  out << ']';
  return out.str();
}

// A reduction row's REDUCE program (ADR-0141 §3): the arg convention its
// declarable reads (a legacy row's wrapper decodes its own), its expansion and
// each pass as monoid@start, map and finalize. An index monoid has no start.
std::string formatReduceProgram(const KernelSpec& spec) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  const ReduceArgSpec& args = spec.reduceArgs;
  out << '{';
  if (spec.identity == KernelIdentityKind::LEGACY)
    out << "args=WRAPPER";
  else
    out << "axes=" << reduceAxesArgName(args.axes) << " keep=" << reduceKeepDimsArgName(args.keepDims)
        << " emptyIdentity=" << (args.emptyAxesIsIdentity ? 1 : 0) << " bias=" << (args.biasCorrectedArg ? 1 : 0);
  out << " expansion=" << reduceExpansionName(args.expansion);
  if (!spec.reduceOutputRows.empty()) {
    // Multi-output REDUCTION row (ADR-0141 moments extension): this row has no program of its
    // own -- reduceProgramOf(spec) always errors for it -- each output's program instead comes
    // from its own member row (ReduceContract.h: describeReduceOutputContract). List the members
    // by name rather than calling reduceProgramOf(spec) and printing its error, which would read
    // as a real defect instead of the documented, validated shape of this row kind.
    out << " members=[";
    for (size_t m = 0; m < spec.reduceOutputRows.size(); ++m)
      out << (m != 0 ? "," : "") << reportQuote(spec.reduceOutputRows[m]);
    out << "]}";
    return out.str();
  }
  out << " passes=[";
  const ReduceProgram program = reduceProgramOf(spec);
  if (!program.ok()) out << "error=" << reportQuote(program.error);
  for (size_t p = 0; p < program.passes.size(); ++p) {
    const ReducePass& pass = program.passes[p];
    if (p != 0) out << "; ";
    out << reduceMonoidName(pass.monoid);
    if (!reduceMonoidIsIndex(pass.monoid)) out << '@' << reportNumber(pass.start);
    out << " map=" << pass.map.toString() << " fin=" << pass.finalize.toString();
  }
  out << "]}";
  return out.str();
}

// A normalization row's program at its declared authored arity, or with
// every parameter of a closed expansion wired: the
// prologue when it has one, each pass as monoid@start, map and finalize, then
// the epilogue.
std::string formatNormProgram(const KernelSpec& spec) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  const int params = spec.normAuthored.present() ? spec.normAuthored.numParams : normExpansionMaxParams(spec.normExpansion);
  out << "{expansion=" << normExpansionName(spec.normExpansion) << " params=" << params;
  const NormProgram program = normProgramOf(spec, params);
  if (program.ok() && program.hasPrologue()) out << " prologue=" << program.prologue.toString();
  out << " passes=[";
  if (!program.ok()) out << "error=" << reportQuote(program.error);
  for (size_t p = 0; p < program.passes.size(); ++p) {
    const ReducePass& pass = program.passes[p];
    if (p != 0) out << "; ";
    out << reduceMonoidName(pass.monoid) << '@' << reportNumber(pass.start) << " map=" << pass.map.toString()
        << " fin=" << pass.finalize.toString();
  }
  out << "] epilogue=" << (program.ok() ? program.epilogue.toString() : std::string("n/a")) << '}';
  return out.str();
}

// A row's reduction block: each tier as fromLength:threads[@env], the cap,
// whether a short row fits, and the merge group.
std::string formatReduceBlock(const ReduceBlockSpec& block) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "{tiers=";
  for (size_t i = 0; i < block.tiers.size(); ++i) {
    out << (i != 0 ? "," : "") << block.tiers[i].fromLength << ':' << block.tiers[i].threads;
    if (!block.tiers[i].env.empty()) out << '@' << block.tiers[i].env;
  }
  if (block.maxThreads != 0) out << " max=" << block.maxThreads;
  if (block.fitRow) out << " fit";
  if (!block.maxBlocksEnv.empty()) out << " grid=" << block.maxBlocks << '@' << block.maxBlocksEnv;
  if (block.gridWhenSingleOutput) out << " single-output-grid";
  out << " group=" << block.group << '}';
  return out.str();
}
}  // namespace

KernelSpecRegistry& KernelSpecRegistry::getInstance() {
  static KernelSpecRegistry instance;
  return instance;
}

KernelSpecRegistry::Impl& KernelSpecRegistry::impl() const {
  static Impl instance;
  return instance;
}

// kernelDTypeBitToDataType/kernelDTypeBitNames: KernelDTypeBits.h.
// nativeAcceptsRowSample and nativeRowSampleOutputType are runtime oracles
// (RuntimeOracles.h): catalog initialisation records their answers.

// A row whose native mask admits a same-storage integer or bool
// instantiation but which never authored a placeholder signature for it
// stays silently declined (e.g. rint at I32/BOOL; subtract/multiply/divide/
// minimum at BOOL -- any binaryExpressionRow/unaryExpressionRow-built row
// that happens to have no builtinBoolSignature/builtinIntegralSignature
// call). Synthesized centrally instead of per row: for every KDT bit in
// KDT_INTEGER_TYPES | KDT_BOOL not already covered by an existing
// sameInputTypes signature's inputs[0], probe nativeAcceptsRowSample (the
// uncached primitive behind kernelCoverageNativeDtypeMask -- that function's
// own cache is keyed by the KernelSpec*'s address, unsafe here since
// `spec` is the registry's own live row being built, not yet at a stable
// final address callers should cache against) one dtype at a time, and
// combine every accepted bit into one new INTEGRAL, undescribed
// (bodyDescribes left false) placeholder signature -- exactly the same
// "native accepts it, no proof yet" record builtinNonFloatSignature /
// builtinBoolSignature already leave by hand, just derived instead of
// hand-authored. resolveComputedIntegralDescription (below) then decides,
// from the row's own body, whether that placeholder is actually provable.
//
// Scoped to UNARY_ELEMENTWISE/BINARY_ELEMENTWISE and to a TERNARY_ELEMENTWISE
// row that is not a selection (isSelectionRow: normalize_moments' three
// statistics are all values): each is the uniform "every input shares
// output's type" shape every builtinXxxSignature helper already assumes, so
// output == nativeMask, SAME_AS_INPUT0 is always the correct shape to
// synthesize; COMPARISON/LOGICAL/CAST rows and a selection have output or
// input shapes (independent output dtype, a selection's per-input-position
// mask) a single generic rule should not guess at.
//
// The type native's accepted call writes decides which instantiation it is
// (nativeRowSampleOutputType): the input's own type is the same-storage one
// above; a float type is a descriptor admitting any input against a
// float-only output (rint, tanh, Log1p: NDArray::applyTransform(StrictOps) /
// ValueInputDtypeGuard convert x to z's type before the body runs), which is
// the row's float body at the output's type -- an OUTPUT-compute signature,
// described by the float signatures that already prove that body.
void synthesizeNativeIntegralSignatures(KernelSpec& spec) {
  // An explicit LEGACY row has no descriptor hash by construction: its native op is the (family, opNum) wrapper.
  // It takes only the converted branch below. nativeRowSampleOutputType resolves a legacy sample's output through
  // the wrapper's VALUE-input conversion (KernelLaneCoverage.cpp legacyConvertedOutputType). A legacy sample states
  // no native admission of its own for a same-storage call, so the same-storage placeholder stays unsynthesized for
  // it, exactly as before.
  const bool legacy = spec.identity == KernelIdentityKind::LEGACY;
  if (!spec.hasBody || (spec.descriptorHash == 0 && !legacy) || spec.numInputs <= 0) return;
  // A variadic fold states its types per arity through variadicSignatures
  // families (validate()'s variadic branch); a fixed-arity signature on it
  // would be read as the row's own, so it is never synthesized there.
  if (spec.variadicFold) return;
  const bool uniformTernary = spec.category == KernelCategory::TERNARY_ELEMENTWISE && !isSelectionRow(spec);
  if (spec.category != KernelCategory::UNARY_ELEMENTWISE && spec.category != KernelCategory::BINARY_ELEMENTWISE &&
      !uniformTernary)
    return;
  // A variant is keyed on variantKeyInput's dtype across EVERY signature --
  // validate()'s own overlap rule -- so a mixed-input signature (e.g. an
  // integer x beside a float dL/dz) already claims its key dtypes too.
  const size_t keyInput = variantKeyInput(spec);
  uint32_t covered = 0;
  for (const KernelTypeSignature& sig : spec.signatures)
    if (keyInput < sig.inputs.size()) covered |= sig.inputs[keyInput];
  const uint32_t candidate = (KDT_INTEGER_TYPES | KDT_BOOL) & ~covered;
  if (candidate == 0) return;

  uint32_t nativeMask = 0;
  uint32_t convertedMask = 0;
  for (const auto& entry : kernelDTypeBitNames()) {
    const uint32_t bit = entry.first;
    if (!(candidate & bit)) continue;
    const DataType dtype = kernelDTypeBitToDataType(bit);
    const DataType written = nativeRowSampleOutputType(spec, dtype);
    if (written == dtype) {
      if (!legacy) nativeMask |= bit;
    } else if (written != DataType::UNKNOWN && DataTypeUtils::isR(written))
      convertedMask |= bit;
  }
  const uint32_t floatBody = spec.dtypes & KDT_FLOAT_TYPES;
  if (convertedMask != 0 && floatBody != 0) {
    KernelTypeSignature converted;
    converted.inputs.assign(static_cast<size_t>(spec.numInputs), convertedMask);
    converted.sameInputTypes = true;
    converted.output = floatBody;
    converted.outputRule = KernelOutputRule::ANY_IN_MASK;
    converted.compute = KernelComputeType::OUTPUT;
    converted.bodyDescribes = true;
    converted.note = "native converts the input to its float output before the body (synthesized)";
    spec.signatures.push_back(converted);
  }
  if (nativeMask == 0) return;

  KernelTypeSignature sig;
  sig.inputs.assign(static_cast<size_t>(spec.numInputs), nativeMask);
  sig.sameInputTypes = true;
  sig.output = nativeMask;
  sig.outputRule = KernelOutputRule::SAME_AS_INPUT0;
  sig.compute = KernelComputeType::INTEGRAL;
  sig.bodyDescribes = false;
  sig.note = "native-accepted dtype synthesized from kernelDTypeBitNames; no authored placeholder covered it";
  spec.signatures.push_back(sig);
}

// Computes KernelTypeSignature::bodyDescribes for a signature a row's author
// left hand-set to false (builtinNonFloatSignature / builtinBoolSignature /
// builtinIntegralSignature's default, KernelSpecBuiltinRegistration.h)
// instead of authoring it per row -- the "undescribed native instantiation"
// pattern every builtin elementwise row uses to record that native accepts a
// dtype (kernelCoverageNativeDtypeMask, KernelLaneCoverage.cpp, derives that
// independently from native's own DataType support, never from this flag)
// its one shared body was never individually proven to also compute.
//
// The body is already proven for every OTHER described signature on the
// same row (its float and/or plain-integer instantiation), so the only
// question left is whether the row's exact equation, evaluated under
// INTEGRAL compute the same way, computes that dtype's native contract too.
// That is true exactly when every node the body reaches has a proven
// INTEGRAL meaning (nodeHasIntegralMeaning above -- the same authority the
// validateSignature loop below uses to check an already-true claim: direct
// for ADD/SUB/MUL/NEG/ABS/DIV/FMOD/REMAINDER/MIN/MAX/compare/select, which
// compute exactly in any shared integer or bool storage type under the
// promoted INTEGRAL compute integralPromotedComputeType gives it
// (IntegralPromotedComputeType.h, composeIntegralPromotionGraph) -- judged per
// storage type, and FLOOR/CEIL/ROUND/RINT/TRUNC/STORAGE_ROUND, which are its
// identity;
// composed for POW/ATAN2/EXP/LOG/... (exprIntegralComposition,
// KernelExprMath.cpp), whose real native contract at a non-float storage
// type promotes through FLOAT32 -- platformmath.h's generic
// p_pow/p_atan2/p_exp/p_log<T> fallback:
// static_cast<T>(powf/atan2f/expf/logf(static_cast<float>(...))) -- composed
// as that same node tagged to compute at that width instead of claimed
// identical to the float body) and every constant the body reaches fits the
// signature's own input type (integerTypesHold) -- the identical two
// conditions validateSignature enforces for a hand-set true claim, computed
// here instead of merely checked.
void resolveComputedIntegralDescription(KernelSpec& spec) {
  if (!spec.hasBody) return;
  const ExprWalkPlan plan = planExprWalk(spec.body);
  if (!plan.ok()) return;  // KernelSpec::validate() below reports the real body error
  std::vector<KernelTypeSignature> undescribed;
  for (KernelTypeSignature& sig : spec.signatures) {
    // INTEGRAL_AGGREGATE shares INTEGRAL's own existence check here (both
    // resolve to the identical DataType via integralPromotedComputeType, and
    // nodeHasIntegralMeaningAt only asks whether SOME composition exists for
    // this op/storage, not which of the two function-boundary tables a lane
    // will actually use) -- they differ only at the composition RowDispatchSelect.cpp
    // picks (composeIntegralAggregatePromotionGraph vs. composeIntegralPromotionGraph).
    if (sig.bodyDescribes ||
        (sig.compute != KernelComputeType::INTEGRAL && sig.compute != KernelComputeType::INTEGRAL_AGGREGATE) ||
        sig.inputs.empty())
      continue;
    bool uniform = sig.output == sig.inputs[0];
    for (uint32_t input : sig.inputs) uniform = uniform && input == sig.inputs[0];
    if (!uniform) continue;
    // The storage types at which every reachable node has a meaning and every
    // constant fits; the rest stay the undescribed native record they were.
    uint32_t meaningful = sig.inputs[0];
    // A storage whose own range decides a SELECT's condition (an unsigned
    // value is never < 0, IntegralRangeFold.h) never reaches the dead arm, so
    // a row like Sign describes it despite that arm's constant (-1).
    std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rangeReachable;
    for (const auto& entry : kernelDTypeBitNames()) {
      if ((meaningful & entry.first) == 0) continue;
      double lo = 0.0, hiExclusive = 0.0;
      if (storageRangeDecidesComparisons(kernelDTypeBitToDataType(entry.first), lo, hiExclusive))
        rangeReachable.emplace_back(entry.first, rangeFoldedReachability(spec.body, plan.reachable, lo, hiExclusive));
    }
    const auto reachableAt = [&](uint32_t bit, size_t n) {
      for (const auto& folded : rangeReachable)
        if (folded.first == bit) return folded.second[n] != 0;
      return plan.reachable[n] != 0;
    };
    // A storage-typed constant holds where its static_cast does (validate()'s
    // own rule, foldStorageCastConstants's emission).
    const std::vector<uint8_t> castConstants = storageCastConstants(spec.body, plan.reachable);
    for (size_t n = 0; n < spec.body.nodes().size() && meaningful != 0; ++n) {
      const ExprNode& node = spec.body.nodes()[n];
      for (const auto& entry : kernelDTypeBitNames()) {
        if ((meaningful & entry.first) == 0) continue;
        if (!reachableAt(entry.first, n)) continue;
        const bool constantHolds = node.op != ExprOp::CONST_F ||
                                   (castConstants[n] != 0 ? storageCastHolds(entry.first, node.f)
                                                          : integerTypesHold(entry.first, node.f));
        if (!nodeHasIntegralMeaningAt(node.op, entry.first) || !constantHolds)
          meaningful &= ~entry.first;
      }
    }
    if (meaningful == 0) continue;
    if (meaningful != sig.inputs[0]) {
      KernelTypeSignature rest = sig;
      for (uint32_t& input : rest.inputs) input = sig.inputs[0] & ~meaningful;
      rest.output = sig.inputs[0] & ~meaningful;
      undescribed.push_back(std::move(rest));
    }
    // A described signature claims its storage for the row, so it joins the
    // swept dtype set (validate()'s converse check) the way an authored one
    // does -- computed, not hand-listed in .dtypes(). A canonical row's claim
    // is limited to the storage native accepts for the row's own sample call;
    // a legacy row's placeholder already states native's family instantiation.
    // The call must write its result in that same storage: one native types
    // float is the converted instantiation, never this same-storage one.
    uint32_t storage = meaningful;
    if (spec.descriptorHash != 0) {
      uint32_t accepted = 0;
      for (const auto& entry : kernelDTypeBitNames()) {
        if ((storage & entry.first) == 0) continue;
        const DataType dtype = kernelDTypeBitToDataType(entry.first);
        if (nativeRowSampleOutputType(spec, dtype) == dtype) accepted |= entry.first;
      }
      storage = accepted;
    }
    if (storage == 0) continue;
    for (uint32_t& input : sig.inputs) input = storage;
    sig.output = storage;
    sig.bodyDescribes = true;
    spec.dtypes |= storage;
  }
  for (KernelTypeSignature& rest : undescribed) spec.signatures.push_back(std::move(rest));
}

// Computes bodyDescribes for a legacy scalar row's widened signature
// (WidenedScalarSignature.h), which its builder leaves false.
//
// The widened tuple runs the row's functor in DOUBLE, the compute type ADR-0140
// gives a bool/integer x against a DOUBLE scalar -- the equation the row's
// float signature already proves at DOUBLE storage, with x and z the only
// types that differ (x widens to DOUBLE on read, the root narrows to z once).
// The functor's own storage type T is DOUBLE there (LegacyScalarOp.cpp
// execScalarInType runs it over x converted to DOUBLE and assigns z once), so
// the body's STORAGE_ROUND -- rounding to T -- is the identity:
// describeMap hands every lane the body with each one elided
// (KernelExprMath.h's elideStorageRounds), the DOUBLE-storage equation the
// float signature proves. An integer-only op has no meaning in DOUBLE, except a
// bitwise op native defines on float operands (exprOpHasFloatBitwiseMeaning: the
// legacy LogicalAnd / LogicalOr / LogicalXor functors' bitwiseOperand, which
// saturates each double to int), whose meaning describeMap composes at DOUBLE
// storage (composeFloatBitwiseOperandGraph).
void resolveWidenedScalarDescription(KernelSpec& spec) {
  if (!spec.hasBody) return;
  const ExprWalkPlan plan = planExprWalk(spec.body);
  if (!plan.ok()) return;  // KernelSpec::validate() below reports the real body error
  for (KernelTypeSignature& sig : spec.signatures) {
    if (sig.bodyDescribes || !isWidenedScalarSignature(spec, sig)) continue;
    const char* blocked = nullptr;
    for (size_t n = 0; n < spec.body.nodes().size() && blocked == nullptr; ++n) {
      if (!plan.reachable[n]) continue;
      const ExprOp op = spec.body.nodes()[n].op;
      if (exprOpIsIntegralOnly(op) && !exprOpHasFloatBitwiseMeaning(op))
        blocked = "the body reaches an integer-only op, which has no meaning in the widened DOUBLE compute type";
    }
    if (blocked == nullptr) {
      sig.bodyDescribes = true;
    } else {
      sig.note = std::string(kWidenedScalarNote) + "; undescribed: " + blocked;
    }
  }
}

// ADR-0166 "Input roles": the operand positions a canonical row names mirror the op's own role declaration
// (OpDescriptor::inputRole, read through the opInputRole oracle) at the row's arity. An IndexMovement's index operand
// is INDEX; its data, updates, gradient and forward operands, and every signature's predicate inputs, are DATA; its
// shape operand is DATA or SHAPE (gather_bp reads input 0's shape, scatter_nd input 2's values). A signature's
// indexInputs is not mirrored: it relaxes the compute-type checks only (KernelSpec.h), and fp8_dequantize sets it on
// its DATA code operand. Empty when the row and the op agree, else the first disagreement, naming op and operand.
static std::string inputRoleMirrorError(const KernelSpec& spec, LongType hash) {
  const int numInputs = spec.numInputs;
  if (numInputs <= 0) return std::string();
  const std::vector<uint8_t> noBArgs;
  auto drift = [&](const char* what, int operand, ::sd::ops::InputRole actual, const char* expected) {
    return spec.name + ": the row's " + what + " (input " + std::to_string(operand) + " of " +
           std::to_string(numInputs) + ") is " + expected + ", but the op declares it " +
           ::sd::ops::inputRoleName(actual) +
           " (ADR-0166 \"Input roles\": the op declares it with addInputRole in its DECLARE_TYPES)";
  };
  auto roleOf = [&](int operand) { return opInputRole(hash, operand, numInputs, 0, noBArgs); };
  auto inRange = [&](int operand) { return operand >= 0 && operand < numInputs; };
  const IndexMovement& m = spec.indexMovement;
  if (inRange(m.indexOperand)) {
    const ::sd::ops::InputRole role = roleOf(m.indexOperand);
    if (role != ::sd::ops::InputRole::INDEX) return drift("index operand", m.indexOperand, role, "INDEX");
  }
  const std::pair<const char*, int> dataOperands[] = {{"data operand", m.dataOperand},
                                                      {"updates operand", m.updatesOperand},
                                                      {"gradient operand", m.gradientOperand},
                                                      {"forward operand", m.forwardOperand}};
  for (const auto& named : dataOperands) {
    if (!inRange(named.second)) continue;
    const ::sd::ops::InputRole role = roleOf(named.second);
    if (!::sd::ops::isDataRole(role)) return drift(named.first, named.second, role, "DATA");
  }
  if (inRange(m.shapeOperand)) {
    const ::sd::ops::InputRole role = roleOf(m.shapeOperand);
    if (role != ::sd::ops::InputRole::DATA && role != ::sd::ops::InputRole::SHAPE)
      return drift("shape operand", m.shapeOperand, role, "DATA or SHAPE");
  }
  for (const auto& signature : spec.signatures) {
    for (int operand = 0; operand < numInputs && operand < 32; ++operand) {
      if ((signature.predicateInputs & (1u << operand)) == 0) continue;
      const ::sd::ops::InputRole role = roleOf(operand);
      if (!::sd::ops::isDataRole(role)) return drift("predicate input", operand, role, "DATA");
    }
  }
  return std::string();
}

bool KernelSpecRegistry::add(const KernelSpec& spec, std::string* error) {
  // Every native-definition answer a row resolves from is recorded on the catalog-initialisation tape
  // (RuntimeOracles.h): a cached artifact records that tape's digest.
  EmissionOracleScope catalogTape(&catalogEmissionOracleTape());
  KernelSpec resolved = spec;
  const bool explicitLegacy = spec.identity == KernelIdentityKind::LEGACY;
  const bool canonical = spec.identity == KernelIdentityKind::CANONICAL;
  // The native descriptor's own traits: the canonical op's, or the explicit
  // legacy family's wrapper (validate() checks the same descriptor).
  uint64_t nativeTraits = 0;
  if (explicitLegacy && knownLegacyFamily(spec.legacyFamily) && knownLegacyOpNum(spec.legacyFamily, spec.legacyOpNum))
    nativeTraits = legacyDescriptorTraits(spec.legacyFamily, spec.legacyOpNum);
  if (canonical) {
    const OpDefinitionFacts op = opDefinitionFacts(spec.name);
    if (!op.found) {
      if (error) *error = spec.name + ": no canonical registered operation";
      return false;
    }
    resolved.descriptorHash = op.hash;
    const uint64_t descriptorTraits = op.traits;
    nativeTraits = descriptorTraits;
    if ((descriptorTraits & resolved.traits) != resolved.traits) {
      if (error) *error = spec.name + ": KernelSpec traits are not an op-local descriptor subset";
      return false;
    }
    // The row's operand positions mirror the op's own input roles (ADR-0166 "Input roles").
    const std::string roleDrift = inputRoleMirrorError(resolved, op.hash);
    if (!roleDrift.empty()) {
      if (error) *error = roleDrift;
      return false;
    }
    if (!resolved.reduceOutputRows.empty()) {
      const int declaredOutputs = op.numOutputs;
      if (declaredOutputs != static_cast<int>(resolved.reduceOutputRows.size())) {
        if (error)
          *error = spec.name + ": reduceOutputRows has " + std::to_string(resolved.reduceOutputRows.size()) +
                   " member(s) but the op declares " + std::to_string(declaredOutputs) + " output(s)";
        return false;
      }
    }
  }
  // Name lookups resolve a registered operation's name first, so an alias that
  // names a different operation would never reach this row. A DECLARE_SYN of
  // the canonical op itself resolves to the same descriptor and is allowed.
  for (const auto& a : spec.aliases) {
    const OpDefinitionFacts aliasOp = opDefinitionFacts(a);
    if (!aliasOp.found) continue;
    if (!canonical || aliasOp.hash != resolved.descriptorHash) {
      if (error) *error = spec.name + ": alias '" + a + "' names a different registered operation";
      return false;
    }
  }
  // Operand placement comes from the native op's own validation contract
  // (nativeOperandPlacement). A row that states its own alignments keeps them;
  // one that states none and carries no placement trait broadcasts
  // (TRAILING), as the op does.
  if (resolved.alignments.empty()) resolved.alignments = nativeOperandPlacement(nativeTraits, resolved.numInputs);
  // Fills in any native-accepted integer/bool instantiation the row's author
  // never placed a placeholder signature for (see the function's doc
  // comment), before resolveComputedIntegralDescription decides which of the
  // row's INTEGRAL signatures -- authored or just synthesized -- its body
  // actually proves.
  synthesizeNativeIntegralSignatures(resolved);
  // Resolves every INTEGRAL signature's bodyDescribes from the body's own
  // primitives before validate() reads it, so a row's undescribed-by-default
  // non-float instantiation (see the function's doc comment) is described
  // exactly when the shared body proves it, computed rather than authored.
  resolveComputedIntegralDescription(resolved);
  // A legacy scalar row's widened (bool/integer x, DOUBLE scalar) signature is
  // described exactly when the body is the equation in DOUBLE compute.
  resolveWidenedScalarDescription(resolved);
  // Legacy names are diagnostic only (e.g. Mish has no declarable operation).
  // validate() checks the explicit family's real wrapper descriptor instead.
  // NATIVE_FUSED names are the only key and their source authority the proof.
  auto err = resolved.validate();
  if (!err.empty()) {
    if (error) *error = err;
    return false;
  }
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (state.specs.count(resolved.name) || state.aliasToName.count(resolved.name)) {
    if (error) *error = spec.name + ": name already registered";
    return false;
  }
  const auto legacyKey = std::make_pair(resolved.legacyFamily, resolved.legacyOpNum);
  if (explicitLegacy) {
    if (state.legacyToName.count(legacyKey)) {
      if (error) *error = resolved.name + ": legacy key already registered";
      return false;
    }
    // The tuple already resolves through a descriptor alias to the spec of the
    // op that runs the same kernel; a second row would be a duplicate definition.
    auto aliased = state.hashToName.find(graph::legacyOpIdentityHash(resolved.legacyFamily, resolved.legacyOpNum));
    if (aliased != state.hashToName.end()) {
      if (error) *error = resolved.name + ": legacy key already resolves to " + aliased->second;
      return false;
    }
  } else if (canonical && state.hashToName.count(resolved.descriptorHash)) {
    if (error) *error = resolved.name + ": descriptor hash already registered";
    return false;
  }
  for (const auto& a : spec.aliases) {
    if (state.specs.count(a) || state.aliasToName.count(a)) {
      if (error) *error = spec.name + ": alias '" + a + "' already registered";
      return false;
    }
  }
  // All semantic and collision checks precede the first index mutation.
  // Each incoming key was absent under this same lock. If allocation fails,
  // remove only this registration's keys so a retry sees a consistent registry.
  try {
    state.specs.emplace(resolved.name, resolved);
    for (const auto& a : resolved.aliases) state.aliasToName.emplace(a, resolved.name);
    if (explicitLegacy) state.legacyToName.emplace(legacyKey, resolved.name);
    else if (canonical) state.hashToName.emplace(resolved.descriptorHash, resolved.name);
  } catch (...) {
    for (const auto& a : resolved.aliases) state.aliasToName.erase(a);
    if (explicitLegacy) state.legacyToName.erase(legacyKey);
    else if (canonical) state.hashToName.erase(resolved.descriptorHash);
    state.specs.erase(resolved.name);
    throw;
  }
  state.generation.fetch_add(1, std::memory_order_release);
  return true;
}

bool KernelSpecRegistry::addDescriptorAlias(LongType descriptorHash, const std::string& specName,
                                            std::string* error) {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  auto target = state.specs.find(specName);
  if (target == state.specs.end()) {
    if (error) *error = specName + ": descriptor alias targets an unregistered spec";
    return false;
  }
  if (target->second.identity != KernelIdentityKind::CANONICAL || descriptorHash == 0) {
    if (error) *error = specName + ": descriptor alias requires a canonical spec and nonzero hash";
    return false;
  }
  if (state.hashToName.count(descriptorHash)) {
    if (error) *error = specName + ": descriptor alias hash already registered";
    return false;
  }
  for (const auto& entry : state.legacyToName) {
    if (graph::legacyOpIdentityHash(entry.first.first, entry.first.second) == descriptorHash) {
      if (error) *error = specName + ": descriptor alias hash is legacy tuple " + entry.second + ", which has its own row";
      return false;
    }
  }
  state.hashToName.emplace(descriptorHash, specName);
  state.generation.fetch_add(1, std::memory_order_release);
  return true;
}

bool KernelSpecRegistry::addLegacyAlias(int legacyFamily, int legacyOpNum, const std::string& specName,
                                        std::string* error) {
  EmissionOracleScope catalogTape(&catalogEmissionOracleTape());
  if (!knownLegacyFamily(legacyFamily) || !knownLegacyOpNum(legacyFamily, legacyOpNum)) {
    if (error) *error = specName + ": legacy alias is not a native legacy tuple";
    return false;
  }
  // The tuple runs its own wrapper, so its operands take the wrapper's
  // placement, not the target row's (legacy Add/BROADCAST reads y along the
  // iArg dimensions, the "add" row broadcasts trailing).
  const uint64_t wrapperTraits = legacyDescriptorTraits(legacyFamily, legacyOpNum);
  auto& state = impl();
  const KernelSpec* placedProgram = nullptr;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    auto target = state.specs.find(specName);
    if (target == state.specs.end()) {
      if (error) *error = specName + ": legacy alias targets an unregistered spec";
      return false;
    }
    if (target->second.identity != KernelIdentityKind::CANONICAL) {
      if (error) *error = specName + ": legacy alias requires a canonical spec";
      return false;
    }
    const auto legacyKey = std::make_pair(legacyFamily, legacyOpNum);
    if (state.legacyToName.count(legacyKey)) {
      if (error) *error = specName + ": legacy tuple already registered";
      return false;
    }
    const std::vector<KernelOperandAlignment> placement =
        nativeOperandPlacement(wrapperTraits, target->second.numInputs);
    if (!placement.empty() && placement != target->second.alignments) {
      KernelSpec placed = target->second;
      placed.alignments = placement;
      const std::string invalid = placed.validate();
      if (!invalid.empty()) {
        if (error) *error = specName + ": legacy alias " + std::to_string(legacyFamily) + "/" +
                            std::to_string(legacyOpNum) + " placement: " + invalid;
        return false;
      }
      placedProgram = &state.legacyPlaced.emplace(legacyKey, std::move(placed)).first->second;
    }
    state.legacyToName.emplace(legacyKey, specName);
    state.generation.fetch_add(1, std::memory_order_release);
  }
  // The placed copy is its own program (the target's body under the wrapper's operand placement) and keeps the
  // target's name, so it is named by its owner here, as every other program that is not a registered or transient
  // row is (ADR-0194 section 6d R-1, EmissionIdentity.h): findLegacy hands it to central dispatch and to the coverage
  // census's legacy identities, whose restatements (spellKey) and artifact identities name it through
  // programIdentityName, which THROWs for an unnamed program. legacyPlaced is insertion-only, so the copy lives at
  // this address for the process. Named after state.mutex is released: registerProgramIdentity resolves the name
  // through resolvedRowByName, which reads this registry under that mutex.
  if (placedProgram != nullptr)
    registerProgramIdentity(placedProgram, specName + "|legacyPlacement:" + std::to_string(legacyFamily) + "/" +
                                               std::to_string(legacyOpNum));
  return true;
}

bool addLegacyDescriptorAlias(int legacyFamily, int legacyOpNum, const std::string& specName,
                              std::string* error) {
  EmissionOracleScope catalogTape(&catalogEmissionOracleTape());
  const std::string tuple = std::to_string(legacyFamily) + "/" + std::to_string(legacyOpNum);
  if (!knownLegacyFamily(legacyFamily) || !knownLegacyOpNum(legacyFamily, legacyOpNum)) {
    if (error) *error = specName + ": legacy alias " + tuple + " is not a native legacy tuple";
    return false;
  }
  const KernelSpec* target = KernelSpecRegistry::getInstance().find(specName);
  if (target == nullptr) {
    if (error) *error = specName + ": legacy alias " + tuple + " targets an unregistered spec";
    return false;
  }
  // The alias hands the tuple the target's category, so the legacy wrapper must
  // state that category itself, exactly as an explicit legacy row must.
  const uint64_t categoryBit = kernelCategoryTrait(target->category);
  if (categoryBit != 0 && (legacyDescriptorTraits(legacyFamily, legacyOpNum) & categoryBit) == 0) {
    if (error)
      *error = specName + ": legacy alias " + tuple + " wrapper descriptor lacks the " +
               kernelCategoryName(target->category) + " trait";
    return false;
  }
  return KernelSpecRegistry::getInstance().addLegacyAlias(legacyFamily, legacyOpNum, specName, error);
}

const KernelSpec* KernelSpecRegistry::find(const std::string& nameOrAlias) const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.byName(nameOrAlias);
}

const KernelSpec* KernelSpecRegistry::find(LongType descriptorHash) const {
  auto& state = impl();
  struct HashLookupCache {
    const Impl* owner = nullptr;
    uint64_t gen = 0;
    std::unordered_map<LongType, const KernelSpec*> map;
  };
  thread_local HashLookupCache cache;
  const uint64_t curGen = state.generation.load(std::memory_order_acquire);
  if (cache.owner == &state && cache.gen == curGen) {
    auto it = cache.map.find(descriptorHash);
    if (it != cache.map.end()) return it->second;
  } else {
    cache.owner = &state;
    cache.gen = curGen;
    cache.map.clear();
  }
  const KernelSpec* spec = nullptr;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    spec = state.byHash(descriptorHash);
  }
  if (state.generation.load(std::memory_order_acquire) == curGen) {
    cache.map.emplace(descriptorHash, spec);
  }
  return spec;
}

const KernelSpec* KernelSpecRegistry::findLegacy(int legacyFamily, int legacyOpNum) const {
  if (!knownLegacyFamily(legacyFamily) || legacyOpNum < 0 ||
      !knownLegacyOpNum(legacyFamily, legacyOpNum)) return nullptr;
  auto& state = impl();
  struct LegacyLookupCache {
    const Impl* owner = nullptr;
    uint64_t gen = 0;
    std::unordered_map<uint64_t, const KernelSpec*> map;
  };
  thread_local LegacyLookupCache cache;
  const uint64_t packedKey = (static_cast<uint64_t>(static_cast<uint32_t>(legacyFamily)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(legacyOpNum));
  const uint64_t curGen = state.generation.load(std::memory_order_acquire);
  if (cache.owner == &state && cache.gen == curGen) {
    auto it = cache.map.find(packedKey);
    if (it != cache.map.end()) return it->second;
  } else {
    cache.owner = &state;
    cache.gen = curGen;
    cache.map.clear();
  }
  const KernelSpec* spec = nullptr;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    spec = state.legacySpec(std::make_pair(legacyFamily, legacyOpNum));
  }
  if (state.generation.load(std::memory_order_acquire) == curGen) {
    cache.map.emplace(packedKey, spec);
  }
  return spec;
}

std::string KernelSpecRegistry::findLegacyRejectionReason(int legacyFamily, int legacyOpNum) const {
  if (legacyFamily == graph::LEGACY_NOT_SET) return "";
  const std::string tuple = std::to_string(legacyFamily) + "/" + std::to_string(legacyOpNum);
  if (!knownLegacyFamily(legacyFamily)) {
    return "legacy family " + std::to_string(legacyFamily) + " is not a recognized legacy op family";
  }
  if (legacyOpNum < 0 || !knownLegacyOpNum(legacyFamily, legacyOpNum)) {
    return "legacy op " + tuple + " is not a known opNum in its family";
  }
  if (findLegacy(legacyFamily, legacyOpNum) != nullptr) return "";
  return "legacy op " + tuple + " has no KernelSpec row or alias registered";
}

const KernelSpec* KernelSpecRegistry::findFused(int code) const {
  if (code < 0) return nullptr;
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.fusedTarget(code);
}

// Whether name is already claimed as the target or an extraTarget of some
// FUSED code's bound profile ("target"/"extraTarget" is returned for the
// error message), or nullptr if it is free. Shared by bindFusedCode and
// bindFusedExtraTarget so a name can only ever resolve to the one profile
// that declared it.
static const char* fusedNameAlreadyBound(const std::map<int, FusedBindingProfile>& fusedByCode,
                                         const std::string& name) {
  for (const auto& entry : fusedByCode) {
    if (entry.second.target == name) return "target";
    for (const auto& extra : entry.second.extraTargets)
      if (extra == name) return "extraTarget";
  }
  return nullptr;
}

bool KernelSpecRegistry::bindFusedCode(const FusedBindingProfile& profile, std::string* error) {
  if (profile.code < 0) {
    if (error) *error = "FUSED code must be nonnegative";
    return false;
  }
  if (profile.member.empty() || profile.authority.empty()) {
    if (error) *error = "FUSED code " + std::to_string(profile.code) + " requires a member name and authority";
    return false;
  }
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  const auto* spec = state.byName(profile.target);
  if (spec == nullptr) {
    if (error) *error = profile.target + ": FUSED target is not registered";
    return false;
  }
  auto err = validateFusedProfile(profile, *spec);
  if (!err.empty()) {
    if (error) *error = err;
    return false;
  }
  if (state.fusedByCode.count(profile.code)) {
    if (error) *error = "FUSED code " + std::to_string(profile.code) + " already registered";
    return false;
  }
  for (const auto& entry : state.fusedByCode) {
    if (entry.second.member == profile.member) {
      if (error) *error = profile.member + ": FUSED member already bound to code " + std::to_string(entry.first);
      return false;
    }
  }
  // Every extra target must resolve and pass the same structural check as the
  // primary target (same shape of inputs/scalars/roles), and no name -- target
  // or extra -- may already be claimed by a different code's binding. This is
  // the one check that keeps "declared equivalent targets" from becoming "two
  // different members silently sharing a code": a name can only ever resolve
  // to the single profile that declared it.
  std::vector<std::string> normalizedExtras;
  normalizedExtras.reserve(profile.extraTargets.size());
  for (const auto& extraName : profile.extraTargets) {
    const auto* extraSpec = state.byName(extraName);
    if (extraSpec == nullptr) {
      if (error) *error = extraName + ": FUSED extraTarget is not registered";
      return false;
    }
    auto extraErr = validateFusedProfile(profile, *extraSpec, /*exactInputScalarSplit=*/false);
    if (!extraErr.empty()) {
      if (error) *error = extraErr;
      return false;
    }
    if (extraSpec->name == spec->name) continue;  // already the primary target
    const std::string bodyErr = fusedExtraTargetBodyMismatch(*spec, *extraSpec);
    if (!bodyErr.empty()) {
      if (error) *error = "FUSED code " + std::to_string(profile.code) + " (" + profile.member + "): " + bodyErr;
      return false;
    }
    if (const char* claimedAs = fusedNameAlreadyBound(state.fusedByCode, extraSpec->name)) {
      if (error)
        *error = extraSpec->name + ": already bound as a " + std::string(claimedAs) +
                 " of a different FUSED code";
      return false;
    }
    normalizedExtras.push_back(extraSpec->name);
  }
  FusedBindingProfile bound = profile;
  bound.target = spec->name;
  bound.extraTargets = std::move(normalizedExtras);
  state.fusedByCode.emplace(bound.code, std::move(bound));
  state.generation.fetch_add(1, std::memory_order_release);
  return true;
}

bool KernelSpecRegistry::bindFusedExtraTarget(int code, const std::string& extraName, std::string* error) {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  auto it = state.fusedByCode.find(code);
  if (it == state.fusedByCode.end()) {
    if (error) *error = "FUSED code " + std::to_string(code) + " is not bound; bind its primary target first";
    return false;
  }
  const auto* extraSpec = state.byName(extraName);
  if (extraSpec == nullptr) {
    if (error) *error = extraName + ": FUSED extraTarget is not registered";
    return false;
  }
  if (extraSpec->name == it->second.target) return true;  // already the primary target
  for (const auto& existing : it->second.extraTargets)
    if (existing == extraSpec->name) return true;  // already declared
  auto extraErr = validateFusedProfile(it->second, *extraSpec, /*exactInputScalarSplit=*/false);
  if (!extraErr.empty()) {
    if (error) *error = extraErr;
    return false;
  }
  const auto* targetSpec = state.byName(it->second.target);
  if (targetSpec == nullptr) {
    if (error) *error = it->second.target + ": FUSED target is not registered";
    return false;
  }
  const std::string bodyErr = fusedExtraTargetBodyMismatch(*targetSpec, *extraSpec);
  if (!bodyErr.empty()) {
    if (error) *error = "FUSED code " + std::to_string(code) + " (" + it->second.member + "): " + bodyErr;
    return false;
  }
  if (const char* claimedAs = fusedNameAlreadyBound(state.fusedByCode, extraSpec->name)) {
    if (error)
      *error = extraSpec->name + ": already bound as a " + std::string(claimedAs) + " of a different FUSED code";
    return false;
  }
  it->second.extraTargets.push_back(extraSpec->name);
  state.generation.fetch_add(1, std::memory_order_release);
  return true;
}

std::vector<FusedBindingProfile> KernelSpecRegistry::fusedBindings() const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  std::vector<FusedBindingProfile> result;
  result.reserve(state.fusedByCode.size());
  for (const auto& entry : state.fusedByCode) result.push_back(entry.second);
  return result;
}

std::vector<const KernelSpec*> KernelSpecRegistry::all() const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  const auto active = state.activeSpecs();
  std::vector<const KernelSpec*> result;
  result.reserve(active.size());
  for (const auto& entry : active) result.push_back(entry.second);
  return result;
}

size_t KernelSpecRegistry::size() const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (state.overlaySpecs.empty()) return state.specs.size();
  return state.activeSpecs().size();
}

namespace {
// Lane-neutral structural fact for CONTRACT_ROW's own fmaSum= field (ADR-0141, bounded-numerics
// admission): does a row's authored body, at any ADD/SUB node not itself
// tagged noContraction (materializedSum's own explicit rounding boundary -- e.g. the "cross" row's
// a1*b2 - a2*b1 and rmsNormBpProgram's dx epilogue, KernelSpecOpTable.cpp / NormContract.cpp),
// resolve at least one operand to a product via FmaSumContraction.h's own walkFmaSumProduct? Uses
// an always-in-scope, always-storage-transparent probe policy deliberately: this reports the row's
// AUTHORED SHAPE, not one lane's own width/storage-gated admission, so every VENDOR_DECIDES lane
// (whose own admission, FmaSumContraction.cpp's admitFmaSum, now admits every shape unconditionally)
// and every CONTRACT_ONE_PRODUCT lane (which still hard-declines TWO_PRODUCT) reads the SAME
// row-level fact through one native catalog report, instead of a second, Java-side table
// (KernelCatalogComparison.assertOutputMatches).
enum class FmaSumShape : uint8_t { NONE, SINGLE_PRODUCT, TWO_PRODUCT };

FmaSumShape rowFmaSumShape(const ExprGraph& g) {
  if (g.empty()) return FmaSumShape::NONE;
  FmaSumWalkPolicy shapeProbe;
  shapeProbe.inScope = [](int32_t, const ExprNode&) { return true; };
  shapeProbe.storageRoundTransparent = [] { return true; };
  bool anyProduct = false;
  bool twoProduct = false;
  for (const auto& node : g.nodes()) {
    if (node.noContraction) continue;
    if (node.op != ExprOp::ADD && node.op != ExprOp::SUB) continue;
    const bool left = walkFmaSumProduct(g, node.a, shapeProbe).mul >= 0;
    const bool right = walkFmaSumProduct(g, node.b, shapeProbe).mul >= 0;
    if (left || right) anyProduct = true;
    if (left && right) twoProduct = true;
  }
  if (twoProduct) return FmaSumShape::TWO_PRODUCT;
  if (anyProduct) return FmaSumShape::SINGLE_PRODUCT;
  return FmaSumShape::NONE;
}

const char* fmaSumShapeName(FmaSumShape s) {
  switch (s) {
    case FmaSumShape::SINGLE_PRODUCT: return "SINGLE_PRODUCT";
    case FmaSumShape::TWO_PRODUCT: return "TWO_PRODUCT";
    default: return "NONE";
  }
}

// indexReport's row grammar, stated once because indexReport reads it twice: a row with math to
// report is a "spec" row (dtypes=/signatures=/reduce=/...), a body-less op-table row an "opRow".
//
// A multi-output REDUCTION row (reduceOutputRows non-empty, e.g. moments) has no
// triple/expansion of its own -- validate()'s `expression` deliberately stays false for it
// so the category-row "no body for a signature to describe" check is skipped -- but it DOES
// carry a real axes/keepDims contract (this row's own reduceArgs) plus dtypes/signatures, so
// the report must still emit it as a "spec" row (dtypes=/signatures=/reduce=/acc=), not a
// bare identity-only "opRow" that would silently drop all of that.
bool reportedRowReduces(const KernelSpec& spec) {
  return spec.reduction.present || spec.reduceArgs.expansion != ReduceExpansion::NONE ||
         !spec.reduceOutputRows.empty();
}

bool reportedRowNormalizes(const KernelSpec& spec) {
  return spec.normExpansion != NormExpansion::NONE || spec.normAuthored.present();
}

// A LEGACY_RANDOM row whose constant-generation kind is LINSPACE_LERP carries the exact same
// documented arithmetic/lerp formula as the canonical lin_space row (ConstantGenIotaKind::
// LINSPACE_LERP's own comment, KernelSpec.h) -- real, single-sourced math every admitting
// lane already reads through constantGenIotaKind, never a second copy of the formula via an
// ExprGraph body (CONSTANT_GENERATION is not a per-element category, so the generic
// KernelExpr body walker never admits this row either way -- isKexprCoveredRow,
// MetaOpTable.cpp). Report it as a body-bearing spec, the same way a REDUCTION triple or a
// NORMALIZATION expansion is above, even though neither of those has an ExprGraph body.
bool reportedRowHasConstantGenFormula(const KernelSpec& spec) {
  return spec.legacyFamily == graph::LEGACY_RANDOM && spec.constantGenIotaKind == ConstantGenIotaKind::LINSPACE_LERP;
}

bool reportsAsSpecRow(const KernelSpec& spec) {
  return spec.hasBody || reportedRowReduces(spec) || reportedRowNormalizes(spec) ||
         reportedRowHasConstantGenFormula(spec);
}
}  // namespace

size_t KernelSpecRegistry::hashIndexedSize() const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.canonicalHashCount();
}

std::string KernelSpecRegistry::indexReport(size_t* specCount) const {
  auto& state = impl();
  // A spec row reports effectiveKernelSpecDtypes(row). Deriving that builds the row's sample and
  // looks rows up in this registry (kernelCoverageNativeDtypeMask -> nativeCoverageIdentities ->
  // find), so it cannot run under the registry mutex: the mutex is not recursive and the lookup
  // would wait on this thread forever. It only ever worked under the lock when an earlier
  // caller had already filled the caches behind it (the catalog cross-check does; a report that
  // starts here does not). Every spec row's dtypes are therefore derived before the lock is
  // taken, and derived again for any row registered in between.
  std::map<const KernelSpec*, uint32_t> specRowDtypes;
  // The same holds for the CONTRACT_ROW vendorOrderedContraction field: rowIsVendorOrderedContraction walks a
  // composite row's graph and finds each node's row through the public find(). Its answer depends on every row
  // registered so far (a node row registered later changes it), so it is derived afresh for every row on each pass
  // and accepted only when the locked registry holds exactly the rows it was derived over.
  std::map<const KernelSpec*, bool> vendorOrdered;
  // The CONTRACT_ROW compositeEnvelope field walks the same graphs through the same find(), so it is derived in the
  // same pass and accepted under the same check.
  std::map<const KernelSpec*, bool> compositeEnvelope;
  // The CONTRACT_ROW selectorInputs field (rowSelectorInputs) walks the same graphs through the same find() too.
  std::map<const KernelSpec*, std::vector<int>> selectorInputs;
  // The NATIVE_DTYPE_SOURCE line (ADR-0192 census): a CANONICAL row's live native dtype mask (nativeDtypeMask, the
  // source effectiveKernelSpecDtypes() derives admission from) and whether its descriptor hash names a registered op.
  // nativeDtypeMask looks rows up through the public find() too, so it is derived in the same pre-lock pass.
  struct NativeDtypeSource {
    bool registered;
    uint32_t native;
  };
  std::map<const KernelSpec*, NativeDtypeSource> nativeSources;
  std::unique_lock<std::mutex> lock(state.mutex, std::defer_lock);
  for (;;) {
    vendorOrdered.clear();
    compositeEnvelope.clear();
    selectorInputs.clear();
    nativeSources.clear();
    for (const KernelSpec* spec : all()) {
      if (reportsAsSpecRow(*spec) && specRowDtypes.count(spec) == 0)
        specRowDtypes.emplace(spec, effectiveKernelSpecDtypes(spec));
      vendorOrdered.emplace(spec, sd::kernelspec::reference::rowIsVendorOrderedContraction(*spec));
      compositeEnvelope.emplace(spec, sd::kernelspec::reference::rowUsesCompositeEnvelope(*spec));
      selectorInputs.emplace(spec, sd::kernelspec::reference::rowSelectorInputs(*spec));
      if (spec->identity == KernelIdentityKind::CANONICAL)
        nativeSources.emplace(
            spec, NativeDtypeSource{spec->descriptorHash != 0 && opDefinitionFactsByHash(spec->descriptorHash).found,
                                    nativeDtypeMask(*spec)});
    }
    lock.lock();
    const auto active = state.activeSpecs();
    bool everySpecRowDerived = vendorOrdered.size() == active.size();
    for (const auto& entry : active) {
      if (reportsAsSpecRow(*entry.second) && specRowDtypes.count(entry.second) == 0) everySpecRowDerived = false;
      if (vendorOrdered.count(entry.second) == 0) everySpecRowDerived = false;
    }
    if (everySpecRowDerived) break;
    lock.unlock();
  }
  const auto active = state.activeSpecs();
  std::ostringstream rows;
  rows.imbue(std::locale::classic());
  rows << std::setprecision(std::numeric_limits<double>::max_digits10);
  size_t lookupFailures = 0;
  auto checked = [&lookupFailures](bool resolved) {
    if (!resolved) ++lookupFailures;
    return resolved ? 1 : 0;
  };
  // Use the same unlocked lookup helpers as find/findLegacy/findFused. Calling
  // the public methods here would recursively lock the registry mutex.
  size_t nativeFused = 0;
  size_t expressionRows = 0;
  size_t opRows = 0;
  for (const auto& entry : active) {
    const auto* spec = entry.second;
    const bool legacy = spec->identity == KernelIdentityKind::LEGACY;
    const bool canonical = spec->identity == KernelIdentityKind::CANONICAL;
    if (spec->identity == KernelIdentityKind::NATIVE_FUSED) ++nativeFused;
    const int nameResolved = checked(state.byName(spec->name) == spec);
    bool aliasesResolved = true;
    for (const auto& alias : spec->aliases)
      if (!checked(state.byName(alias) == spec)) aliasesResolved = false;
    const auto hashResolved = [&]() -> std::string {
      if (!canonical) return "n/a";
      return std::to_string(checked(state.byHash(spec->descriptorHash) == spec));
    };
    const auto legacyResolved = [&]() -> std::string {
      if (!legacy) return "n/a";
      return std::to_string(checked(knownLegacyFamily(spec->legacyFamily) && spec->legacyOpNum >= 0 &&
                                    knownLegacyOpNum(spec->legacyFamily, spec->legacyOpNum) &&
                                    state.legacySpec(std::make_pair(spec->legacyFamily, spec->legacyOpNum)) == spec));
    };
    const bool reduces = reportedRowReduces(*spec);
    const bool normalizes = reportedRowNormalizes(*spec);
    // ADR-0141, bounded-numerics admission: the row's own authored product-fed-sum
    // shape, lane-independent (rowFmaSumShape above) -- KernelCatalogComparison.java's
    // isNotSignificantFmaCell reads this exact field, never a second hand-maintained list.
    const FmaSumShape fmaSum = spec->hasBody ? rowFmaSumShape(spec->body) : FmaSumShape::NONE;
    // The row's selector inputs, comma-joined ascending, "-" for none.
    std::string selectors;
    for (const int operand : selectorInputs.at(spec))
      selectors += (selectors.empty() ? "" : ",") + std::to_string(operand);
    if (selectors.empty()) selectors = "-";
    // Independent semantic inventory: adding fields here does not change the
    // stable spec/opRow grammar or require a lane to inspect row identities.
    // composite: the row's program is a RowGraph of row calls (lora_matmul, dora_matmul, ...), so
    // its result is not one product of operands 0 and 1 -- the fact a comparison needs before it
    // applies the plain-GEMM bound (KernelCatalogComparison.java's MATMUL branch).
    rows << "CONTRACT_ROW " << reportQuote(spec->name)
         << " matmul=" << matmulExpansionName(spec->matmulExpansion)
         << " composite=" << (spec->composite != nullptr || !spec->compositeAlternatives.empty())
         // The reference harness's own vendor-ordered-contraction predicate (ReferenceLaneHarness.cpp): the
         // category test plus a walk of the composite and every compositeAlternatives entry for a node naming a
         // MATMUL (or non-pool CONVOLUTION) row. KernelCatalogComparison.java's isContractionCategory reads this
         // exact field -- one reading of the predicate, never a second copy.
         << " vendorOrderedContraction=" << vendorOrdered.at(spec)
         // The reference harness's composite-error-envelope predicate (ReferenceLaneHarness.cpp's
         // rowUsesCompositeEnvelope: a composite that contracts through a node outside the one linear-node set).
         // KernelCatalogComparison.java's isCompositeEnvelopeRow reads this exact field.
         << " compositeEnvelope=" << compositeEnvelope.at(spec)
         // The reference harness's selector inputs (ReferenceLaneHarness.cpp's rowSelectorInputs): indices a
         // contraction's magnitude run passes unchanged. ContractionSelectorOperandTest reads this exact field.
         << " selectorInputs=" << selectors
         << " bias=" << spec->matmulArgs.biasInput
         << " axes=" << spec->matmulArgs.axesFromIArgs
         << " operandLists=" << spec->matmulArgs.operandLists
         << " packedWeightIArg=" << spec->matmulArgs.packedWeightFormatIArg
         << " rmsNormContractions=" << spec->matmulArgs.rmsNormContractions
         << " leftRowDims=" << spec->matmulArgs.leftRowDims
         << " stochasticBiasSum=" << spec->stochasticBiasSum
         << " lastAxisHalves=" << !spec->lastAxisHalves.empty()
         << " rotationData=" << spec->rotaryArgs.dataInput
         << " rotationBackward=" << spec->rotaryArgs.backward
         << " rotationSelectedFrequencies=" << spec->rotaryArgs.selectedFrequencies
         << " positionBias=" << !spec->positionBias.empty()
         << " layout=" << layoutExpansionName(spec->layoutExpansion)
         << " maskedSlice=" << (spec->layoutSliceArgs == LayoutSliceArgs::MASKED_BEGIN_END_STRIDE)
         << " indirect=" << (spec->sourceCoordKind == SourceCoordKind::INDIRECT)
         << " stackedData=" << spec->indexMovement.stackedDataInputs
         << " clampOutOfRange=" << spec->indexMovement.clampOutOfRange
         << " tadDimensionIArg=" << spec->indexMovement.tadDimensionIArg
         << " countIArg=" << spec->indexMovement.countIArg
         << " coordinateCompaction=" << spec->coordinateCompaction
         << " convolution=" << convolutionExpansionName(spec->convolutionExpansion)
         << " spatialRank=" << spec->convolutionSpatialRank
         << " temporalHistory=" << spec->convolutionCausal
         << " prefixSnapshot=" << spec->convolutionPrefix
         << " suppliedMoments=" << spec->normAuthored.suppliedMoments
         << " attention=" << spec->attentionArgs.present
         << " qkv=" << spec->attentionArgs.queryInput << ',' << spec->attentionArgs.keyInput
         << ',' << spec->attentionArgs.valueInput
         << " fmaSum=" << fmaSumShapeName(fmaSum)
         // ADR-0194: the row's alternative extent set count (alternativeSampleInputShapes), the census row tokens
         // "<row>@alt<i>" a case filter can name (KernelSpecLaneRowParityTest#rowsSelectedByFilters).
         << " extentSets=" << spec->alternativeSampleInputShapes.size() << '\n';
    if (canonical) {
      // hash=0: the row names no native descriptor. registered=0: its op is not in this build. registered=1 with
      // native=0: native refuses every sample call the row builds.
      const NativeDtypeSource& source = nativeSources.at(spec);
      rows << "NATIVE_DTYPE_SOURCE " << reportQuote(spec->name) << " hash=" << spec->descriptorHash
           << " registered=" << (source.registered ? 1 : 0) << " native=" << kernelDTypeMaskName(source.native)
           << '\n';
    }
    if (!reportsAsSpecRow(*spec)) {
      // A body-less op-table row: identity and category, no math to report.
      ++opRows;
      rows << "opRow name=" << reportQuote(spec->name) << " hash=" << spec->descriptorHash
           << " category=" << kernelCategoryName(spec->category)
           << " legacy=" << spec->legacyFamily << ':' << spec->legacyOpNum
           << " inputs=" << spec->numInputs << " nameResolved=" << nameResolved
           << " hashResolved=" << hashResolved() << " legacyResolved=" << legacyResolved()
           << " aliasesResolved=" << (aliasesResolved ? 1 : 0)
           << " identity=" << kernelIdentityKindName(spec->identity) << " aliases=[";
      for (size_t i = 0; i < spec->aliases.size(); ++i) rows << (i != 0 ? "," : "") << reportQuote(spec->aliases[i]);
      rows << "]\n";
      continue;
    }
    ++expressionRows;
    rows << "spec name=" << reportQuote(spec->name) << " hash=" << spec->descriptorHash
         << " category=" << kernelCategoryName(spec->category)
         << " legacy=" << spec->legacyFamily << ':' << spec->legacyOpNum << " scalars=[";
    for (size_t i = 0; i < spec->scalars.size(); ++i) {
      if (i != 0) rows << ',';
      const auto& scalar = spec->scalars[i];
      rows << "{\"name\":" << reportQuote(scalar.name) << ",\"tArgIndex\":" << scalar.tArgIndex
           << ",\"default\":" << reportNumber(scalar.defaultValue)
           << ",\"required\":" << (scalar.required ? "true" : "false");
      if (scalar.boundGroupSize > 0) rows << ",\"boundGroup\":" << scalar.boundGroupSize;
      rows << '}';
    }
    rows << "] acc=" << (reduces ? (spec->reduction.accType == KernelAccType::IMPLICIT ? "IMPLICIT" : "?") : "n/a")
         << " nameResolved=" << nameResolved << " hashResolved=" << hashResolved()
         << " legacyResolved=" << legacyResolved() << " aliasesResolved=" << (aliasesResolved ? 1 : 0)
         << " identity=" << kernelIdentityKindName(spec->identity)
         << " authority=" << reportQuote(spec->sourceAuthority)
         << " dtypes=" << kernelDTypeMaskName(specRowDtypes.at(spec)) << " signatures=[";
    for (size_t i = 0; i < spec->signatures.size(); ++i) {
      const auto& sig = spec->signatures[i];
      if (i != 0) rows << ',';
      rows << "{in=[";
      for (size_t j = 0; j < sig.inputs.size(); ++j) rows << (j != 0 ? ";" : "") << kernelDTypeMaskName(sig.inputs[j]);
      rows << "] sameInputs=" << (sig.sameInputTypes ? 1 : 0) << " out=" << kernelDTypeMaskName(sig.output)
           << " rule=" << kernelOutputRuleName(sig.outputRule) << " compute=" << kernelComputeTypeName(sig.compute)
           << " body=" << (sig.bodyDescribes ? 1 : 0) << " note=" << reportQuote(sig.note) << '}';
    }
    rows << "] alignments=[";
    for (size_t i = 0; i < spec->alignments.size(); ++i)
      rows << (i != 0 ? ";" : "") << kernelOperandAlignmentName(spec->alignments[i]);
    rows << "] outputs=[";
    for (size_t k = 0; k < spec->outputs.size(); ++k)
      rows << (k != 0 ? ";" : "") << "{like=" << spec->outputs[k].likeInput
           << " sum=" << (spec->outputs[k].sumsBroadcastAxes ? 1 : 0) << '}';
    rows << "] reduce=" << (reduces ? formatReduceProgram(*spec) : std::string("n/a"))
         << " norm=" << (normalizes ? formatNormProgram(*spec) : std::string("n/a")) << " order="
         << (!spec->reduceBlock.tiers.empty() ? formatReduceBlock(spec->reduceBlock) : std::string("n/a"))
         << " scalarBoundInputs=[";
    // Real INPUT ordinals this row reads as a single element-0 scalar (e.g.
    // clipbyvalue's dynamic min/max, KernelSpecPilots.cpp scalarBoundInput(1)/
    // (2)) rather than a ScalarParamSpec/tArg entry -- appended as its own
    // trailing field (not spliced into scalars=[...] above) so every existing
    // group index in KernelSpecCatalogConsistencyTest's SPEC_ROW regex stays
    // unshifted.
    for (size_t i = 0; i < spec->scalarBoundInputs.size(); ++i)
      rows << (i != 0 ? "," : "") << spec->scalarBoundInputs[i];
    rows << "] tArgBoundsAscending=" << (spec->tArgBoundsAscending ? 1 : 0)
         << " indexSpaceInput=" << spec->indexSpaceInput << " outputEpilogues=[";
    for (size_t k = 0; k < spec->outputs.size(); ++k)
      rows << (k != 0 ? ";" : "") << spec->outputs[k].epilogue.toString();
    rows << "]\n";
  }
  // Audit both directions: every index row must resolve to its owned primary
  // node, and every named alias must actually belong to that spec.
  for (const auto& entry : state.aliasToName) {
    const auto* spec = state.byName(entry.second);
    bool declared = false;
    if (spec != nullptr)
      for (const auto& alias : spec->aliases) if (alias == entry.first) declared = true;
    const bool overlaidPrimary = state.overlaySpecs.count(entry.second) > 0;
    checked(spec != nullptr && entry.second == spec->name && (declared || overlaidPrimary) &&
            state.byName(entry.first) == spec);
  }
  size_t descriptorAliases = 0;
  for (const auto& entry : state.hashToName) {
    const auto* spec = state.byName(entry.second);
    const int resolved = checked(spec != nullptr && entry.second == spec->name &&
                                 spec->identity == KernelIdentityKind::CANONICAL &&
                                 state.byKey(state.hashToName, entry.first) == spec);
    if (spec == nullptr || entry.first != spec->descriptorHash) {
      ++descriptorAliases;
      rows << "descriptorAlias hash=" << entry.first << " target=" << reportQuote(entry.second)
           << " resolved=" << resolved << '\n';
    }
  }
  for (const auto& entry : state.legacyToName) {
    const auto* spec = state.byName(entry.second);
    // legacyToName now holds two kinds of entries: an explicit owned legacy
    // row (identity == LEGACY, its own legacyFamily/legacyOpNum/zero hash),
    // and a legacy-tuple alias registered by addLegacyAlias() that points at
    // a canonical spec running the same legacy kernel (e.g. legacy Sum's
    // (LEGACY_REDUCE_SAME, reduce::Sum) tuple aliasing "reduce_sum"). Both
    // are valid resident forms of the tuple's one identity; only one of the
    // two sets of fields applies to a given entry, so check whichever kind
    // this spec actually is rather than requiring the LEGACY-row shape from
    // every entry (mirrors hashToName's own tolerance for alias entries just
    // above).
    const bool ownRow = spec != nullptr && spec->identity == KernelIdentityKind::LEGACY &&
                        spec->legacyFamily == entry.first.first && spec->legacyOpNum == entry.first.second &&
                        spec->descriptorHash == 0;
    const bool validAlias = spec != nullptr && spec->identity == KernelIdentityKind::CANONICAL;
    const int resolved = checked(spec != nullptr && entry.second == spec->name &&
                                 knownLegacyFamily(entry.first.first) && entry.first.second >= 0 &&
                                 knownLegacyOpNum(entry.first.first, entry.first.second) &&
                                 (ownRow || validAlias) && state.byKey(state.legacyToName, entry.first) == spec);
    // Owned legacy rows are reported with their spec row; a tuple alias has no
    // row of its own, so report its mapping here for the catalog test to audit.
    if (ownRow) continue;
    rows << "legacyAlias family=" << entry.first.first << " opNum=" << entry.first.second
         << " target=" << reportQuote(entry.second) << " resolved=" << resolved;
    // A placed alias reports the wrapper's placement it runs with in place of
    // the target's.
    auto placed = state.legacyPlaced.find(entry.first);
    if (placed != state.legacyPlaced.end()) {
      const auto ovTarget = state.overlaySpecs.find(placed->second.name);
      const KernelSpec* expectedPlaced =
          (state.overlayLegacyToName.count(entry.first) > 0)
              ? state.legacySpec(entry.first)
              : (ovTarget != state.overlaySpecs.end() ? ovTarget->second : &placed->second);
      checked(placed->second.name == entry.second && state.legacySpec(entry.first) == expectedPlaced);
      rows << " placement=[";
      for (size_t i = 0; i < placed->second.alignments.size(); ++i)
        rows << (i != 0 ? ";" : "") << kernelOperandAlignmentName(placed->second.alignments[i]);
      rows << ']';
    }
    rows << '\n';
  }
  for (const auto& entry : state.fusedByCode) {
    const auto& profile = entry.second;
    const auto* spec = state.byName(profile.target);
    const int resolved = checked(entry.first >= 0 && entry.first == profile.code && spec != nullptr &&
                                 profile.target == spec->name && state.fusedTarget(entry.first) == spec &&
                                 validateFusedProfile(profile, *spec).empty());
    rows << "fused code=" << entry.first << " member=" << reportQuote(profile.member)
         << " target=" << reportQuote(profile.target) << " resolved=" << resolved
         << " inputs=" << formatFusedOperands(profile.inputs) << " scalars=" << formatFusedOperands(profile.scalars)
         << " storage=" << kernelDTypeMaskName(profile.storage) << " authority=" << reportQuote(profile.authority)
         << '\n';
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "indexes hash=" << state.canonicalHashCount() << " legacy=" << state.legacyToName.size()
      << " fused=" << state.fusedByCode.size() << " descriptorAliases=" << descriptorAliases
      << " hashEntries=" << state.hashToName.size() << " lookupFailures=" << lookupFailures
      << " nativeFused=" << nativeFused << " opRows=" << opRows << '\n';
  if (specCount != nullptr) *specCount = expressionRows;
  out << rows.str();
  return out.str();
}

// ── builder ─────────────────────────────────────────────────────────────────

namespace {
int defaultInputsFor(KernelCategory c) {
  switch (c) {
    case KernelCategory::UNARY_ELEMENTWISE:
    case KernelCategory::IDENTITY:
    case KernelCategory::REDUCTION:
      return 1;
    case KernelCategory::BINARY_ELEMENTWISE:
    case KernelCategory::COMPARISON:
    case KernelCategory::LOGICAL:
      return 2;
    case KernelCategory::TERNARY_ELEMENTWISE:
      return 3;
    default:
      // CAST reads one input; structural recipes read theirs per recipe.
      return 1;
  }
}
}  // namespace

KernelSpecBuilder::KernelSpecBuilder(std::string name) { spec_.name = std::move(name); }

KernelSpecBuilder& KernelSpecBuilder::alias(std::string a) {
  spec_.aliases.push_back(std::move(a));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::legacy(int family, int opNum) {
  spec_.identity = KernelIdentityKind::LEGACY;
  spec_.legacyFamily = family;
  spec_.legacyOpNum = opNum;
  // The legacy family's operand ABI, stated once for every row factory: LegacyScalarOp /
  // LegacyScalarBoolOp take (x, y) and execScalar reads y's element 0 whatever y's shape
  // (the tArg form binds y the same way).
  if (family == graph::LEGACY_SCALAR || family == graph::LEGACY_SCALAR_BOOL) {
    spec_.numInputs = 2;
    spec_.alignments = {KernelOperandAlignment::TRAILING, KernelOperandAlignment::FIRST_ELEMENT};
  }
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::nativeFused(std::string authority) {
  spec_.identity = KernelIdentityKind::NATIVE_FUSED;
  spec_.sourceAuthority = std::move(authority);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::authority(std::string source) {
  spec_.sourceAuthority = std::move(source);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::nativeDivergence(std::string reason) {
  spec_.nativeDivergenceReason = std::move(reason);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::signature(KernelTypeSignature s) {
  spec_.signatures.push_back(std::move(s));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::category(KernelCategory c) {
  spec_.category = c;
  spec_.numInputs = defaultInputsFor(c);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::traits(uint64_t traitMask) {
  spec_.traits = traitMask;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::dtypes(uint32_t dtypeMask) {
  spec_.dtypes = dtypeMask;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::composite(const RowGraph* graph) {
  spec_.composite = graph;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::compositeAlternatives(std::vector<const RowGraph*> graphs) {
  spec_.compositeAlternatives = std::move(graphs);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::inputs(int n) {
  spec_.numInputs = n;
  return *this;
}

bool scalarReadsTArg(const ScalarParamSpec& scalar) {
  // A length ratio is named by its numerator; its denominator is an input or -1 (one element).
  return scalar.boundGroupSize <= 0 && scalar.lengthRatioNumeratorInput < 0;
}

bool resolveScalarParam(const ScalarParamSpec& scalar, const double* tArgs, int numTArgs, double& value,
                        std::string& reason) {
  const int available = tArgs != nullptr ? numTArgs : 0;
  if (scalar.boundGroupSize > 0) {
    int bound = available - scalar.tArgIndex;
    if (bound < 0) bound = 0;
    if (bound > scalar.boundGroupSize) bound = scalar.boundGroupSize;
    if (bound != 0 && bound != scalar.boundGroupSize) {
      reason = "binds " + std::to_string(bound) + " of the " + std::to_string(scalar.boundGroupSize) +
               " tArgs from " + std::to_string(scalar.tArgIndex) + " that " + scalar.name + " reads as one group";
      return false;
    }
    value = bound == 0 ? 0.0 : 1.0;
    return true;
  }
  if (!scalarReadsTArg(scalar)) {
    value = scalar.defaultValue;
    return true;
  }
  const bool bound = scalar.tArgIndex >= 0 && scalar.tArgIndex < available;
  if (!bound && scalar.required) {
    reason = "requires scalar " + scalar.name + " (tArg " + std::to_string(scalar.tArgIndex) + ")";
    return false;
  }
  value = bound ? tArgs[scalar.tArgIndex] : scalar.defaultValue;
  return true;
}

KernelSpecBuilder& KernelSpecBuilder::scalar(std::string name, int tArgIndex, double defaultValue) {
  return scalar(std::move(name), tArgIndex, defaultValue, false);
}

KernelSpecBuilder& KernelSpecBuilder::scalar(std::string name, int tArgIndex, double defaultValue,
                                            bool required) {
  return scalar(std::move(name), tArgIndex, defaultValue, required, false);
}

KernelSpecBuilder& KernelSpecBuilder::scalar(std::string name, int tArgIndex, double defaultValue,
                                            bool required, bool exactCompare) {
  ScalarParamSpec s;
  s.name = std::move(name);
  s.tArgIndex = tArgIndex;
  s.defaultValue = defaultValue;
  s.required = required;
  s.exactCompare = exactCompare;
  spec_.scalars.push_back(std::move(s));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::scalarLengthRatio(std::string name, int numeratorInput,
                                                         int denominatorInput) {
  ScalarParamSpec s;
  s.name = std::move(name);
  s.tArgIndex = 0;
  s.defaultValue = 1.0;
  s.required = false;
  s.lengthRatioNumeratorInput = numeratorInput;
  s.lengthRatioDenominatorInput = denominatorInput;
  spec_.scalars.push_back(std::move(s));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::scalarTArgGroupBound(std::string name, int firstTArg, int count) {
  ScalarParamSpec s;
  s.name = std::move(name);
  s.tArgIndex = firstTArg;
  s.defaultValue = 0.0;
  s.required = false;
  s.boundGroupSize = count;
  spec_.scalars.push_back(std::move(s));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::body(const std::function<Expr(ExprGraph&)>& build) {
  spec_.body = ExprGraph();
  Expr root = build(spec_.body);
  spec_.body.setRoot(root);
  spec_.hasBody = true;
  spec_.outputs.clear();
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::bodyOutputs(const std::function<std::vector<Expr>(ExprGraph&)>& build,
                                                  std::vector<KernelOutputSpec> outputs) {
  spec_.body = ExprGraph();
  const std::vector<Expr> roots = build(spec_.body);
  if (roots.empty()) {
    const std::string message = "kernelspec: " + spec_.name + " body has no outputs";
    THROW_EXCEPTION(message.c_str());
    return *this;
  }
  spec_.body.setRoot(roots[0]);
  for (size_t k = 1; k < roots.size(); ++k) spec_.body.addOutput(roots[k]);
  spec_.hasBody = true;
  spec_.outputs = std::move(outputs);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::alignments(std::vector<KernelOperandAlignment> rules) {
  spec_.alignments = std::move(rules);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::operandReads(std::vector<KernelOperandRead> reads) {
  spec_.operandReads = std::move(reads);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::reduction(const std::function<Expr(ExprGraph&)>& init,
                                                const std::function<Expr(ExprGraph&)>& combine,
                                                const std::function<Expr(ExprGraph&)>& finalize) {
  spec_.reduction = ReductionTripleSpec();
  spec_.reduction.init.setRoot(init(spec_.reduction.init));
  spec_.reduction.combine.setRoot(combine(spec_.reduction.combine));
  spec_.reduction.finalize.setRoot(finalize(spec_.reduction.finalize));
  spec_.reduction.present = true;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::reduction3(const std::function<Expr(ExprGraph&)>& init,
                                                 const std::function<Expr(ExprGraph&)>& combine,
                                                 const std::function<Expr(ExprGraph&)>& finalize) {
  spec_.reduction = ReductionTripleSpec();
  spec_.reduction.init.setRoot(init(spec_.reduction.init));
  spec_.reduction.combine.setRoot(combine(spec_.reduction.combine));
  spec_.reduction.finalize.setRoot(finalize(spec_.reduction.finalize));
  spec_.reduction.present = true;
  spec_.reduction.dataStreams = 2;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::reductionExtra(const std::function<Expr(ExprGraph&)>& init,
                                                     const std::function<Expr(ExprGraph&)>& combine) {
  ReductionExtraTripleSpec extra;
  extra.init.setRoot(init(extra.init));
  extra.combine.setRoot(combine(extra.combine));
  extra.present = true;
  spec_.reduction.extras.push_back(std::move(extra));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::normExpansion(NormExpansion e) {
  spec_.normExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::normAuthored(NormAuthoredSpec spec) {
  spec_.normAuthored = spec;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::normArgConvention(NormArgConvention convention) {
  spec_.normArgConvention = convention;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::variadicArityRule(VariadicArityRule rule) {
  spec_.variadicArityRule = rule;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::lossReductionAuthored(LossReductionAuthoredSpec spec) {
  spec_.lossReductionAuthored = spec;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::reduceBlock(const ReduceBlockSpec& block) {
  spec_.reduceBlock = block;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::reduceArgs(ReduceArgSpec args) {
  spec_.reduceArgs = args;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::reduceOutputs(std::vector<std::string> members) {
  spec_.reduceOutputRows = std::move(members);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::indexSpaceInput(int input) {
  spec_.indexSpaceInput = input;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::scanArgs(ScanArgSpec args) {
  spec_.scanArgs = args;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::matmulExpansion(MatmulExpansion e) {
  spec_.matmulExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::einsumContraction() {
  spec_.einsumContraction = true;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::matmulBackwardPair() {
  spec_.matmulBackwardPair = true;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::matmulComposedReducePair() {
  spec_.matmulComposedReducePair = true;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::convolutionExpansion(ConvolutionExpansion e) {
  spec_.convolutionExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::variadicFold(
    int32_t minInputs, const std::function<Expr(ExprGraph&, int32_t, DataType)>& build) {
  spec_.variadicFold = true;
  spec_.minVariadicInputs = minInputs;
  spec_.variadicBody = build;
  // The template row never runs this body directly (arity is unknown until a
  // call site wires one); admitKernelExpr resolves/caches a concrete
  // fixed-arity KernelSpec per wired arity instead. hasBody=true here only so
  // isKexprCoveredRow/isPerElementCategory-style admission checks that gate
  // on "does this row have a program at all" see this row as covered; the
  // fixed-arity spec_.body itself stays the default-constructed empty graph.
  spec_.hasBody = true;
  spec_.outputs.clear();
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::variadicSignature(
    const std::function<KernelTypeSignature(int32_t)>& sig) {
  spec_.variadicSignatures.push_back(sig);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::usesOffsetRead(bool v) {
  spec_.usesOffsetRead = v;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::offsetReadAxis(int32_t axis) {
  spec_.offsetReadAxis = axis;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::requiredOutputRank(int32_t rank) {
  spec_.requiredOutputRank = rank;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::requiredIArg(int32_t ordinal, int64_t value) {
  spec_.requiredIArgs.emplace_back(ordinal, value);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::operandExtent(OperandExtentCheck check) {
  spec_.operandExtent = check;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::recurrentScanExpansion(RecurrentScanExpansion e) {
  spec_.recurrentScanExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::denseRecurrenceExpansion(DenseRecurrenceExpansion e) {
  spec_.denseRecurrenceExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::linalgProgram(LinalgOpKind op) {
  spec_.linalgOp = op;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::ctcProgram(CtcOpKind op) {
  spec_.ctcOp = op;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::spatialTransformProgram(SpatialTransformerKind op) {
  spec_.spatialTransformOp = op;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::elmanRnnKind(ElmanRnnKind kind) {
  spec_.elmanRnnKind = kind;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::tokenSamplerExpansion(TokenSamplerExpansion e) {
  spec_.tokenSamplerExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::kvCacheExpansion(KvCacheExpansion e) {
  spec_.kvCacheExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::kvScatterDynamicProgram() {
  spec_.kvScatterDynamic = true;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::visionEmbeddingMergeProgram() {
  spec_.visionEmbeddingMerge = true;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::resizeExpansion(ResizeExpansion e) {
  spec_.resizeExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::blockRearrangeExpansion(BlockRearrangeExpansion e) {
  spec_.blockRearrangeExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::colorSpaceExpansion(ColorSpaceExpansion e) {
  spec_.colorSpaceExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::variadicPassthrough(bool v) {
  spec_.variadicPassthrough = v;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::cropAndResize(bool v) {
  spec_.cropAndResize = v;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::resizeMethodIArgIndex(int index) {
  spec_.resizeMethodIArgIndex = index;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::resizeArgConvention(ResizeArgConvention c) {
  spec_.resizeArgConvention = c;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::layoutExpansion(LayoutExpansion e) {
  spec_.layoutExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::layoutBoundary(LayoutBoundaryRule r) {
  spec_.layoutBoundary = r;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::sourceCoordKind(SourceCoordKind k) {
  spec_.sourceCoordKind = k;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::indexMovement(IndexMovement m) {
  spec_.indexMovement = m;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::orderArgs(OrderArgSpec args) {
  spec_.orderArgs = args;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::constantGenExpansion(ConstantGenExpansion e) {
  spec_.constantGenExpansion = e;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::constantGenIotaKind(ConstantGenIotaKind k) {
  spec_.constantGenIotaKind = k;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::constantGenRngKind(ConstantGenRngKind k) {
  spec_.constantGenRngKind = k;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::constantGenReadsInitBArg0(bool v) {
  spec_.constantGenReadsInitBArg0 = v;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::scalarBoundInput(int inputIndex) {
  return scalarBoundInput(inputIndex, std::numeric_limits<double>::quiet_NaN());
}

KernelSpecBuilder& KernelSpecBuilder::scalarBoundInput(int inputIndex, double defaultValue) {
  spec_.scalarBoundInputs.push_back(inputIndex);
  spec_.scalarBoundInputDefaults.push_back(defaultValue);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::tArgBoundsAscending() {
  spec_.tArgBoundsAscending = true;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::scalarBoundCompare(int inputIndex) {
  spec_.scalarBoundCompareInputs.push_back(inputIndex);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::notes(std::string text) {
  spec_.notes = std::move(text);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::randomSeedArgument(int ordinal) {
  spec_.randomSeedArgument = static_cast<int16_t>(ordinal);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::randomLocalRootSeedStream(int64_t rootSeed, int seedArgOrdinal) {
  spec_.randomStreamRootSeed = rootSeed;
  spec_.randomLocalStreamSeedArgument = static_cast<int16_t>(seedArgOrdinal);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::iArgDefault(std::string name, int iArgIndex, int64_t defaultValue, bool isLayoutArg) {
  IArgParamSpec a;
  a.name = std::move(name);
  a.iArgIndex = iArgIndex;
  a.defaultValue = defaultValue;
  a.isLayoutArg = isLayoutArg;
  spec_.iArgDefaults.push_back(std::move(a));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::iArgOutputTypeCodec(DataType (*typeOfCode)(LongType),
                                                         LongType (*codeOfType)(DataType)) {
  if (spec_.iArgDefaults.empty() || typeOfCode == nullptr || codeOfType == nullptr)
    THROW_EXCEPTION("KernelSpecBuilder::iArgOutputTypeCodec needs a preceding iArgDefault and both codec functions");
  IArgParamSpec& argument = spec_.iArgDefaults.back();
  argument.typeOfCode = typeOfCode;
  argument.codeOfType = codeOfType;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::literalIntInput(int operandIndex, std::vector<int64_t> values, DataType dtype,
                                                       std::vector<int64_t> shape, bool atProbeDType) {
  LiteralIntInputSpec lit;
  lit.operandIndex = operandIndex;
  lit.values = std::move(values);
  lit.dtype = dtype;
  lit.shape = std::move(shape);
  lit.atProbeDType = atProbeDType;
  spec_.literalIntInputs.push_back(std::move(lit));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::sampleInputShapes(std::vector<std::vector<int64_t>> shapes) {
  spec_.sampleInputShapes = std::move(shapes);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::alternativeSampleInputShapes(std::vector<std::vector<int64_t>> shapes) {
  spec_.alternativeSampleInputShapes.push_back(std::move(shapes));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::alternativeSampleCall(std::vector<std::vector<int64_t>> shapes,
                                                           std::vector<int64_t> iArgs, std::vector<bool> bArgs) {
  spec_.alternativeSampleInputShapes.push_back(std::move(shapes));
  const size_t set = spec_.alternativeSampleInputShapes.size();
  spec_.alternativeSampleIArgs.resize(set);
  spec_.alternativeSampleBArgs.resize(set);
  spec_.alternativeSampleIArgs[set - 1] = std::move(iArgs);
  spec_.alternativeSampleBArgs[set - 1] = std::move(bArgs);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::alternativeSampleCall(std::vector<std::vector<int64_t>> shapes,
                                                           std::vector<int64_t> iArgs, std::vector<bool> bArgs,
                                                           std::vector<LiteralIntInputSpec> literals,
                                                           std::vector<std::string> sArgs) {
  alternativeSampleCall(std::move(shapes), std::move(iArgs), std::move(bArgs));
  const size_t set = spec_.alternativeSampleInputShapes.size();
  spec_.alternativeSampleLiterals.resize(set);
  spec_.alternativeSampleSArgs.resize(set);
  spec_.alternativeSampleLiterals[set - 1] = std::move(literals);
  spec_.alternativeSampleSArgs[set - 1] = std::move(sArgs);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::sampleOperandRelation(SampleOperandRelation relation) {
  spec_.sampleOperandRelations.push_back(relation);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::alternativeSampleTArgs(std::vector<double> tArgs) {
  spec_.alternativeSampleInputShapes.emplace_back();
  spec_.alternativeSampleTArgs.resize(spec_.alternativeSampleInputShapes.size());
  spec_.alternativeSampleTArgs.back() = std::move(tArgs);
  return *this;
}

KernelSpec alternativeSampleRow(const KernelSpec& row, size_t alternative) {
  KernelSpec sample = row;
  // A set with no shapes of its own is the row's call at the row's own shapes (validate: it states its TArgs).
  if (!row.alternativeSampleInputShapes.at(alternative).empty())
    sample.sampleInputShapes = row.alternativeSampleInputShapes[alternative];
  sample.alternativeSampleInputShapes.clear();
  // The set's TArgs replace the row's sample TArgs (validate: they bind every tArg-reading scalar), so the probe slot
  // (buildKernelCoverageProbeSlot) passes them.
  if (alternative < row.alternativeSampleTArgs.size() && !row.alternativeSampleTArgs[alternative].empty())
    sample.sampleTArgs = row.alternativeSampleTArgs[alternative];
  sample.alternativeSampleTArgs.clear();
  // ADR-0194 6f: the set's call arguments (validate: only declared iArg ordinals).
  if (alternative < row.alternativeSampleIArgs.size()) {
    const std::vector<int64_t>& iArgs = row.alternativeSampleIArgs[alternative];
    for (IArgParamSpec& spec : sample.iArgDefaults)
      if (spec.iArgIndex >= 0 && static_cast<size_t>(spec.iArgIndex) < iArgs.size())
        spec.defaultValue = iArgs[static_cast<size_t>(spec.iArgIndex)];
  }
  if (alternative < row.alternativeSampleBArgs.size() && !row.alternativeSampleBArgs[alternative].empty())
    sample.sampleBArgs = row.alternativeSampleBArgs[alternative];
  // ADR-0194 6f: the set's own literal operands and SArgs (a moved INT64 actualLen, an equation of its arity).
  if (alternative < row.alternativeSampleLiterals.size() && !row.alternativeSampleLiterals[alternative].empty())
    sample.literalIntInputs = row.alternativeSampleLiterals[alternative];
  if (alternative < row.alternativeSampleSArgs.size() && !row.alternativeSampleSArgs[alternative].empty())
    sample.sampleStringArgs = row.alternativeSampleSArgs[alternative];
  sample.alternativeSampleIArgs.clear();
  sample.alternativeSampleBArgs.clear();
  sample.alternativeSampleLiterals.clear();
  sample.alternativeSampleSArgs.clear();
  // ADR-0194 6e: a set that states a longer call (validate: never fewer operands) is that call, so the probe wires
  // its operand count (kernelCoverageProbeArity reads numInputs) and every operand it states is an input of the call.
  if (sample.sampleInputShapes.size() > static_cast<size_t>(sample.numInputs))
    sample.numInputs = static_cast<int>(sample.sampleInputShapes.size());
  return sample;
}

KernelSpecBuilder& KernelSpecBuilder::sampleInputValues(std::vector<std::vector<double>> values) {
  spec_.sampleInputValues = std::move(values);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::sampleDTypeArguments(int count) {
  spec_.sampleDTypeArgumentCount = count;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::sampleStringArgs(std::vector<std::string> args) {
  spec_.sampleStringArgs = std::move(args);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::sampleTArgs(std::vector<double> args) {
  spec_.sampleTArgs = std::move(args);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::integerOverflow(IntegerOverflow policy) {
  spec_.integerOverflow = policy;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::ladderDivergence(int input, double pole, uint32_t dtypes, std::string ruling) {
  LadderDivergence divergence;
  divergence.input = input;
  divergence.pole = pole;
  divergence.dtypes = dtypes;
  divergence.ruling = std::move(ruling);
  spec_.ladderDivergences.push_back(std::move(divergence));
  return *this;
}

const char* integerOverflowName(IntegerOverflow policy) {
  switch (policy) {
    case IntegerOverflow::SATURATE: return "SATURATE";
    case IntegerOverflow::WRAP: return "WRAP";
    case IntegerOverflow::MODULAR: return "MODULAR";
    case IntegerOverflow::UNDECLARED: return "UNDECLARED";
  }
  return "UNDECLARED";
}

KernelSpecBuilder& KernelSpecBuilder::sampleBArgs(std::vector<bool> args) {
  spec_.sampleBArgs = std::move(args);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::operandEdges(int operand, std::vector<OperandEdge> values,
                                                   std::vector<DataType> dtypes) {
  OperandEdges edges;
  edges.operand = operand;
  edges.dtypes = std::move(dtypes);
  edges.values = std::move(values);
  spec_.operandEdges.push_back(std::move(edges));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::operandDomain(int operand, double lower, double upper, bool lowerInclusive,
                                                    bool upperInclusive) {
  OperandDomain domain;
  domain.operand = operand;
  domain.lower = lower;
  domain.upper = upper;
  domain.lowerInclusive = lowerInclusive;
  domain.upperInclusive = upperInclusive;
  spec_.operandDomains.push_back(domain);
  return *this;
}

bool KernelSpecBuilder::registerSpec(std::string* error) {
  return KernelSpecRegistry::getInstance().add(spec_, error);
}

KernelSpec KernelSpecBuilder::build() const { return spec_; }

// ADR-0141: the one place every lane derives a CAST row's lowering from
// (KernelTemplates.h). WIDEN never qualifies: every lane's own WIDEN
// statement promotes an elementwise operand up to that lane's *compute*
// type, not to an arbitrary destination (CpuKernelExprLane::kexprWiden,
// OpenVinoKernelExprLane::tokenWiden), so it cannot stand in for a
// general-purpose storage cast. NARROW already can: every lane's NARROW
// statement converts its operand (TensorTokenArgs::from) to an arbitrary
// target (TensorTokenArgs::type) in either direction -- narrowing or
// widening the stored width, float<->int, signed<->unsigned -- which is the
// entire "program" a pure storage conversion needs. A same-type cast has no
// conversion to make at all, so it is IDENTITY, never a NARROW to its own
// type.
CastProgram castProgram(DataType srcType, DataType dstType) {
  CastProgram program;
  program.from = srcType;
  program.to = dstType;
  program.step = (srcType == dstType) ? CastStep::IDENTITY : CastStep::NARROW;
  return program;
}

namespace sideload_detail {

namespace {
RegistryCore& registryCoreRef() {
  // Ensures KernelSpecRegistry::impl() has constructed the singleton and set gRegistryCorePtr.
  (void)KernelSpecRegistry::getInstance().size();
  return *gRegistryCorePtr;
}
}  // namespace

const KernelSpec* findBuiltinSpecByName(const std::string& nameOrAlias) {
  auto& core = registryCoreRef();
  std::lock_guard<std::mutex> lock(core.mutex);
  return core.builtinByName(nameOrAlias);
}

const KernelSpec* findBuiltinSpecByHash(LongType descriptorHash) {
  auto& core = registryCoreRef();
  std::lock_guard<std::mutex> lock(core.mutex);
  return core.builtinByHash(descriptorHash);
}

const KernelSpec* findBuiltinSpecByLegacy(int legacyFamily, int legacyOpNum) {
  auto& core = registryCoreRef();
  std::lock_guard<std::mutex> lock(core.mutex);
  return core.builtinLegacySpec(std::make_pair(legacyFamily, legacyOpNum));
}

bool validateAndPrepareSideLoadedSpec(const KernelSpec& spec, bool isOverride, KernelSpec* outResolved,
                                      std::string* error) {
  if (outResolved == nullptr) {
    if (error) *error = "internal error: outResolved is null";
    return false;
  }
  EmissionOracleScope quiet(nullptr);
  KernelSpec resolved = spec;
  const bool explicitLegacy = spec.identity == KernelIdentityKind::LEGACY;
  const bool canonical = spec.identity == KernelIdentityKind::CANONICAL;
  uint64_t nativeTraits = 0;
  if (explicitLegacy && knownLegacyFamily(spec.legacyFamily) && knownLegacyOpNum(spec.legacyFamily, spec.legacyOpNum)) {
    nativeTraits = legacyDescriptorTraits(spec.legacyFamily, spec.legacyOpNum);
  }
  if (canonical) {
    const OpDefinitionFacts op = opDefinitionFacts(spec.name);
    if (!op.found) {
      if (error) *error = spec.name + ": no canonical registered operation";
      return false;
    }
    resolved.descriptorHash = op.hash;
    const uint64_t descriptorTraits = op.traits;
    nativeTraits = descriptorTraits;
    if ((descriptorTraits & resolved.traits) != resolved.traits) {
      if (error) *error = spec.name + ": KernelSpec traits are not an op-local descriptor subset";
      return false;
    }
    const std::string roleDrift = inputRoleMirrorError(resolved, op.hash);
    if (!roleDrift.empty()) {
      if (error) *error = roleDrift;
      return false;
    }
    if (!resolved.reduceOutputRows.empty()) {
      const int declaredOutputs = op.numOutputs;
      if (declaredOutputs != static_cast<int>(resolved.reduceOutputRows.size())) {
        if (error) {
          *error = spec.name + ": reduceOutputRows has " + std::to_string(resolved.reduceOutputRows.size()) +
                   " member(s) but the op declares " + std::to_string(declaredOutputs) + " output(s)";
        }
        return false;
      }
    }
  }
  for (const auto& a : spec.aliases) {
    const OpDefinitionFacts aliasOp = opDefinitionFacts(a);
    if (!aliasOp.found) continue;
    if (!canonical || aliasOp.hash != resolved.descriptorHash) {
      if (error) *error = spec.name + ": alias '" + a + "' names a different registered operation";
      return false;
    }
  }
  if (resolved.alignments.empty()) resolved.alignments = nativeOperandPlacement(nativeTraits, resolved.numInputs);
  // Synthesize/resolve integral & widened-scalar descriptions identically to KernelSpecRegistry::add().
  synthesizeNativeIntegralSignatures(resolved);
  resolveComputedIntegralDescription(resolved);
  resolveWidenedScalarDescription(resolved);

  const std::string err = resolved.validate();
  if (!err.empty()) {
    if (error) *error = err;
    return false;
  }

  // Collision check against existing registry entries when not an explicit override.
  if (!isOverride) {
    auto& core = registryCoreRef();
    std::lock_guard<std::mutex> lock(core.mutex);
    if (core.byName(resolved.name) != nullptr) {
      if (error) *error = resolved.name + ": already registered (set override to replace an existing spec)";
      return false;
    }
    for (const auto& a : resolved.aliases) {
      if (core.byName(a) != nullptr) {
        if (error) *error = resolved.name + ": alias '" + a + "' is already registered";
        return false;
      }
    }
    if (canonical && core.byHash(resolved.descriptorHash) != nullptr) {
      if (error) *error = resolved.name + ": descriptor hash already registered";
      return false;
    }
    if (explicitLegacy && core.legacySpec(std::make_pair(resolved.legacyFamily, resolved.legacyOpNum)) != nullptr) {
      if (error) *error = resolved.name + ": legacy key already registered";
      return false;
    }
  }

  *outResolved = std::move(resolved);
  return true;
}

bool installSideLoadedBundleInRegistry(const std::string& bundleId,
                                       const std::vector<PreparedSideLoadedSpec>& entries,
                                       std::string* error) {
  auto& core = registryCoreRef();
  std::lock_guard<std::mutex> lock(core.mutex);
  for (const auto& existing : core.overlayBundles) {
    if (existing.bundleId == bundleId) {
      if (error) *error = "side-loaded bundle '" + bundleId + "' is already loaded (unload it first)";
      return false;
    }
  }
  OverlayBundleRecord record;
  record.bundleId = bundleId;
  record.entries.reserve(entries.size());
  const size_t arenaCheckpoint = core.sideLoadedArena.size();
  try {
    for (const auto& item : entries) {
      core.sideLoadedArena.push_back(item.spec);
      const KernelSpec* ptr = &core.sideLoadedArena.back();
      OverlayBundleEntry entry;
      entry.spec = ptr;
      entry.isLegacyOverride = item.isLegacyOverride;
      entry.legacyFamily = item.legacyFamily;
      entry.legacyOpNum = item.legacyOpNum;
      record.entries.push_back(entry);
    }
    core.overlayBundles.push_back(std::move(record));
    core.rebuildOverlayIndices();
  } catch (...) {
    core.sideLoadedArena.resize(arenaCheckpoint);
    if (!core.overlayBundles.empty() && core.overlayBundles.back().bundleId == bundleId) {
      core.overlayBundles.pop_back();
    }
    core.rebuildOverlayIndices();
    throw;
  }
  core.generation.fetch_add(1, std::memory_order_release);
  return true;
}

bool removeSideLoadedBundleFromRegistry(const std::string& bundleId, std::string* error) {
  auto& core = registryCoreRef();
  std::lock_guard<std::mutex> lock(core.mutex);
  auto it = std::find_if(core.overlayBundles.begin(), core.overlayBundles.end(),
                         [&](const OverlayBundleRecord& r) { return r.bundleId == bundleId; });
  if (it == core.overlayBundles.end()) {
    if (error) *error = "side-loaded bundle '" + bundleId + "' is not loaded";
    return false;
  }
  core.overlayBundles.erase(it);
  core.rebuildOverlayIndices();
  core.generation.fetch_add(1, std::memory_order_release);
  return true;
}

void resetSideLoadedBundlesInRegistry() {
  auto& core = registryCoreRef();
  std::lock_guard<std::mutex> lock(core.mutex);
  if (core.overlayBundles.empty()) return;
  core.overlayBundles.clear();
  core.rebuildOverlayIndices();
  core.generation.fetch_add(1, std::memory_order_release);
}

}  // namespace sideload_detail

}  // namespace kernelspec
}  // namespace sd
