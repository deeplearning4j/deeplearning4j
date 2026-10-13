/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <graph/vulkan/VulkanKernelEmitterCatalog.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN

#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/LegacyBroadcastBoolOp.h>
#include <ops/declarable/LegacyBroadcastOp.h>
#include <ops/declarable/LegacyPairwiseTransformBoolOp.h>
#include <ops/declarable/LegacyPairwiseTransformOp.h>
#include <ops/declarable/LegacyRandomOp.h>
#include <ops/declarable/LegacyReduce3Op.h>
#include <ops/declarable/LegacyReduceBoolOp.h>
#include <ops/declarable/LegacyReduceFloatOp.h>
#include <ops/declarable/LegacyReduceLongOp.h>
#include <ops/declarable/LegacyReduceSameOp.h>
#include <ops/declarable/LegacyIndexReduceOp.h>
#include <ops/declarable/LegacyScalarBoolOp.h>
#include <ops/declarable/LegacyScalarOp.h>
#include <ops/declarable/LegacyStatsOp.h>
#include <ops/declarable/LegacyTransformAnyOp.h>
#include <ops/declarable/LegacyTransformBoolOp.h>
#include <ops/declarable/LegacyTransformFloatOp.h>
#include <ops/declarable/LegacyTransformSameOp.h>
#include <ops/declarable/LegacyTransformStrictOp.h>
#include <ops/declarable/headers/legacy_indexing.h>
#include <ops/declarable/headers/legacy_sort.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/headers/nn.h>
#include <system/op_boilerplate.h>
#include <system/op_enums.h>

#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace sd {
namespace graph {
namespace {

constexpr uint32_t kFloat =
    VULKAN_DTYPE_FLOAT;
constexpr uint32_t kNumeric32 =
    VULKAN_DTYPE_FLOAT | VULKAN_DTYPE_SIGNED_INT32 |
    VULKAN_DTYPE_UNSIGNED_INT32;
constexpr uint32_t kNumeric32WithBool =
    kNumeric32 | VULKAN_DTYPE_BOOL;
// cast is the only emitter whose lowering implements the FLOAT8/FLOAT8_E5M2
// byte codec (see ElementwiseUnaryToSpirv's isCast branch); the only other op
// that opts into VULKAN_DTYPE_FLOAT8 is linear_copy, whose GENERAL_STAGES
// lowering moves raw buffer words and never interprets a float8 value.
constexpr uint32_t kNumeric32WithFloat8 =
    kNumeric32 | VULKAN_DTYPE_FLOAT8;
// cast is also the framework's only bridge in/out of the 64-bit integer
// index storage class (DataType.INT64/UINT64, e.g. SameDiff's idiomatic
// gather-index placeholder dtype or any arange(...).castTo(INT64) helper).
// VULKAN_DTYPE_INDEX is admitted on both the input and output side here
// (see vulkanInputDtypeSupport/vulkanOutputDtypeSupport, which both derive
// from this same emitter.dtypeSupport mask for CAST); the actual storage
// type selection in VulkanSegmentRecorder.cpp's selectMlirIntegerTypes<I>
// still gates 64-bit storage on the physical device exposing shaderInt64
// (VulkanDeviceCaps::int64), so this is a capability-safe widening, not an
// unconditional one.
constexpr uint32_t kNumeric32WithFloat8AndIndex =
    kNumeric32WithFloat8 | VULKAN_DTYPE_INDEX;
constexpr uint32_t kNumericWithIndex =
    kNumeric32 | VULKAN_DTYPE_INDEX;
// Comparisons over INT64/UINT64 operands (e.g. equals against an INT64 label or
// index array): ElementwiseBinaryToSpirv compares integers with the width-
// agnostic arith::CmpIOp at the recorder-selected AccT, and 64-bit storage is
// still gated on caps.int64 by selectMlirIntegerTypes<I>, exactly as for add.
constexpr uint32_t kNumericWithBoolAndIndex =
    kNumeric32WithBool | VULKAN_DTYPE_INDEX;
// Structural shape/sizes operands may use the framework's wider integer dtype.
// Contract lowerings bind but never load them, while payload/output storage is
// still checked separately against actual Vulkan scalar support.
constexpr uint32_t kNumeric32WithStructuralIndex = kNumericWithIndex;
constexpr uint32_t kDenseLayout =
    VULKAN_LAYOUT_DENSE_C | VULKAN_LAYOUT_DENSE_F;
constexpr uint32_t kGeneralLayout =
    VULKAN_LAYOUT_DENSE_C | VULKAN_LAYOUT_DENSE_F |
    VULKAN_LAYOUT_STRIDED_VIEW | VULKAN_LAYOUT_BROADCAST;
constexpr uint32_t kStridedLayout =
    VULKAN_LAYOUT_DENSE_C | VULKAN_LAYOUT_DENSE_F |
    VULKAN_LAYOUT_STRIDED_VIEW;

constexpr VulkanArgumentCountRange exactCount(int16_t count) {
  return VulkanArgumentCountRange{count, count};
}

constexpr VulkanArgumentCountRange countRange(
    int16_t minimum, int16_t maximum) {
  return VulkanArgumentCountRange{minimum, maximum};
}

constexpr VulkanArgumentSignature exactArguments(
    int16_t inputs, int16_t outputs, int16_t tArgs, int16_t iArgs,
    int16_t bArgs, int16_t dArgs = 0, int16_t sArgs = 0) {
  return VulkanArgumentSignature{
      exactCount(inputs), exactCount(outputs), exactCount(tArgs),
      exactCount(iArgs), exactCount(bArgs), exactCount(dArgs),
      exactCount(sArgs)};
}

constexpr VulkanArgumentSignature rangedArguments(
    int16_t minimumInputs, int16_t maximumInputs,
    int16_t minimumOutputs, int16_t maximumOutputs,
    int16_t minimumTArgs, int16_t maximumTArgs,
    int16_t minimumIArgs, int16_t maximumIArgs,
    int16_t minimumBArgs, int16_t maximumBArgs,
    int16_t minimumDArgs = 0, int16_t maximumDArgs = 0,
    int16_t minimumSArgs = 0, int16_t maximumSArgs = 0) {
  return VulkanArgumentSignature{
      countRange(minimumInputs, maximumInputs),
      countRange(minimumOutputs, maximumOutputs),
      countRange(minimumTArgs, maximumTArgs),
      countRange(minimumIArgs, maximumIArgs),
      countRange(minimumBArgs, maximumBArgs),
      countRange(minimumDArgs, maximumDArgs),
      countRange(minimumSArgs, maximumSArgs)};
}

constexpr VulkanArgumentContract singleArguments(
    const VulkanArgumentSignature& signature,
    uint8_t valueTraits = VULKAN_ARGUMENT_VALUES_NONE) {
  return VulkanArgumentContract{{signature, {}}, 1, valueTraits};
}

constexpr VulkanArgumentContract eitherArguments(
    const VulkanArgumentSignature& first,
    const VulkanArgumentSignature& second,
    uint8_t valueTraits = VULKAN_ARGUMENT_VALUES_NONE) {
  return VulkanArgumentContract{{first, second}, 2, valueTraits};
}

constexpr VulkanArgumentContract movementArguments(
    int16_t inputs, int16_t minimumIArgs, int16_t maximumIArgs,
    int16_t minimumBArgs = 0, int16_t maximumBArgs = 0) {
  return singleArguments(rangedArguments(
      inputs, inputs, 1, 1, 0, 0, minimumIArgs, maximumIArgs,
      minimumBArgs, maximumBArgs));
}

constexpr VulkanOperandTypeContract mixedOperandTypes(
    uint16_t scalar32InputMask, uint16_t integer32InputMask,
    bool requireUniformSpecialInputs = false) {
  return VulkanOperandTypeContract{
      scalar32InputMask, integer32InputMask, 0,
      requireUniformSpecialInputs, 0};
}

constexpr VulkanOperandTypeContract structuralIndexInputs(
    uint16_t structuralIndexInputMask) {
  return VulkanOperandTypeContract{
      0, 0, 0, false, structuralIndexInputMask};
}

constexpr VulkanOperandTypeContract loadedOperandTypes(
    uint16_t scalar32InputMask, uint16_t integer32InputMask,
    uint16_t integer64InputMask) {
  return VulkanOperandTypeContract{
      scalar32InputMask, integer32InputMask, integer64InputMask, false, 0, 0};
}

constexpr VulkanOperandTypeContract loadedIndexOperandTypes(
    uint16_t integerIndexInputMask) {
  return VulkanOperandTypeContract{
      0, 0, 0, false, 0, integerIndexInputMask};
}

constexpr VulkanOperandTypeContract withInPlaceWrittenInputs(
    VulkanOperandTypeContract contract, uint16_t inPlaceWrittenInputMask) {
  contract.inPlaceWrittenInputMask = inPlaceWrittenInputMask;
  return contract;
}

constexpr VulkanOperandTypeContract withIndependentInputGroups(
    VulkanOperandTypeContract contract, uint8_t independentInputGroupSize) {
  contract.independentInputGroupSize = independentInputGroupSize;
  return contract;
}

constexpr VulkanOperandTypeContract withAbsentPlaceholderInputs(
    VulkanOperandTypeContract contract, uint16_t absentPlaceholderInputMask) {
  contract.absentPlaceholderInputMask = absentPlaceholderInputMask;
  return contract;
}

constexpr VulkanOperandTypeContract withConvertedInputs(
    VulkanOperandTypeContract contract, uint16_t convertedInputMask) {
  contract.convertedInputMask = convertedInputMask;
  return contract;
}

template <typename Op>
void registerEmitter(
    std::vector<VulkanKernelEmitterInfo>& result,
    VulkanKernelRecipe recipe,
    uint32_t dtypeSupport,
    uint32_t layoutSupport,
    int16_t minimumRank = 0,
    int16_t maximumRank = -1,
    uint32_t emitterTraits = VULKAN_EMITTER_TRAIT_NONE,
    VulkanArgumentSchema argumentSchema = VulkanArgumentSchema::NONE,
    VulkanLoweringContract loweringContract = VulkanLoweringContract::DEFAULT,
    VulkanArgumentContract argumentContract = {},
    VulkanOperandTypeContract operandTypeContract = {}) {
  static Op op;
  op.initializeDescriptor();
  auto* descriptor = op.getOpDescriptor();
  VulkanKernelEmitterInfo info{
      descriptor->getHash(), descriptor->getTraits(), recipe,
      VulkanKernelFamily::UNKNOWN, loweringContract, argumentSchema,
      emitterTraits, dtypeSupport, layoutSupport,
      static_cast<int16_t>(descriptor->getNumberOfInputs()),
      static_cast<int16_t>(descriptor->getNumberOfOutputs()),
      static_cast<int16_t>(descriptor->getNumberOfTArgs()),
      static_cast<int16_t>(descriptor->getNumberOfIArgs()),
      argumentContract, operandTypeContract, minimumRank, maximumRank};
  info.family = vulkanKernelFamily(info);
  result.push_back(info);
}

template <typename Op>
void registerFusedEmitter(
    std::vector<VulkanKernelEmitterInfo>& result,
    VulkanKernelRecipe recipe,
    uint32_t dtypeSupport,
    uint32_t layoutSupport,
    int16_t minimumRank = 0,
    int16_t maximumRank = -1,
    uint32_t emitterTraits = VULKAN_EMITTER_TRAIT_NONE,
    VulkanArgumentSchema argumentSchema = VulkanArgumentSchema::NONE,
    VulkanArgumentContract argumentContract = {},
    VulkanOperandTypeContract operandTypeContract = {}) {
  registerEmitter<Op>(
      result, recipe, dtypeSupport, layoutSupport, minimumRank, maximumRank,
      emitterTraits, argumentSchema, VulkanLoweringContract::FUSED_LLM,
      argumentContract, operandTypeContract);
}

struct LegacyEmitterCatalogData {
  std::vector<VulkanKernelEmitterInfo> entries;
  std::unordered_map<VulkanLegacyOpKey, size_t, VulkanLegacyOpKeyHash> indices;
};

template <typename LegacyOp>
void registerLegacyEmitter(
    LegacyEmitterCatalogData& catalog, VulkanLegacyOpFamily family, int opNum,
    VulkanKernelRecipe recipe, uint32_t dtypeSupport, uint32_t layoutSupport,
    int16_t minimumRank = 0, int16_t maximumRank = -1,
    uint32_t emitterTraits = VULKAN_EMITTER_TRAIT_NONE,
    VulkanArgumentSchema argumentSchema = VulkanArgumentSchema::NONE,
    VulkanLoweringContract loweringContract = VulkanLoweringContract::DEFAULT,
    VulkanArgumentContract argumentContract = {}) {
  if (VulkanLegacyOpCatalog::lookup(family, opNum) == nullptr) {
    throw std::logic_error(
        "typed Vulkan emitter does not name a canonical legacy operation");
  }

  LegacyOp op(opNum);
  auto* descriptor = op.getOpDescriptor();
  VulkanKernelEmitterInfo info{
      0, descriptor->getTraits(), recipe, VulkanKernelFamily::UNKNOWN,
      loweringContract, argumentSchema, emitterTraits,
      dtypeSupport, layoutSupport,
      static_cast<int16_t>(descriptor->getNumberOfInputs()),
      static_cast<int16_t>(descriptor->getNumberOfOutputs()),
      static_cast<int16_t>(descriptor->getNumberOfTArgs()),
      static_cast<int16_t>(descriptor->getNumberOfIArgs()),
      argumentContract, {}, minimumRank, maximumRank};
  info.family = vulkanKernelFamily(info);

  const VulkanLegacyOpKey key(family, opNum);
  const size_t index = catalog.entries.size();
  if (!catalog.indices.emplace(key, index).second) {
    throw std::logic_error(
        "duplicate canonical typed identity in Vulkan emitter catalog");
  }
  catalog.entries.emplace_back(std::move(info));
}

template <typename LegacyOp>
void registerLegacyEmitterIfMissing(
    LegacyEmitterCatalogData& catalog, VulkanLegacyOpFamily family, int opNum,
    uint32_t dtypeSupport, uint32_t layoutSupport,
    uint32_t emitterTraits = VULKAN_EMITTER_TRAIT_NONE) {
  if (catalog.indices.find(VulkanLegacyOpKey(family, opNum)) !=
      catalog.indices.end()) {
    return;
  }
  // The canonical reduction families all share the NativeOpExecutioner TAD
  // ABI.  Preserve that ABI on generated descriptors so recordability does not
  // depend on whether a specialized recipe happened to be registered above.
  VulkanArgumentSchema argumentSchema = VulkanArgumentSchema::NONE;
  VulkanArgumentContract argumentContract = {};
  uint32_t traits = emitterTraits;
  switch (family) {
    case VulkanLegacyOpFamily::BROADCAST_BOOL:
    case VulkanLegacyOpFamily::PAIRWISE_BOOL:
    case VulkanLegacyOpFamily::SCALAR_BOOL:
      if (opNum == static_cast<int>(sd::broadcast::Epsilon) ||
          opNum == static_cast<int>(sd::pairwise::Epsilon) ||
          opNum == static_cast<int>(sd::scalar::Epsilon) ||
          opNum == static_cast<int>(sd::broadcast::MatchCondition) ||
          opNum == static_cast<int>(sd::pairwise::MatchCondition) ||
          opNum == static_cast<int>(sd::scalar::MatchCondition)) {
        argumentSchema = VulkanArgumentSchema::OPTIONAL_SCALAR_PAIR;
      } else if (opNum == static_cast<int>(sd::broadcast::And) ||
                 opNum == static_cast<int>(sd::pairwise::And) ||
                 opNum == static_cast<int>(sd::scalar::And) ||
                 opNum == static_cast<int>(sd::broadcast::Or) ||
                 opNum == static_cast<int>(sd::pairwise::Or) ||
                 opNum == static_cast<int>(sd::scalar::Or) ||
                 opNum == static_cast<int>(sd::broadcast::Xor) ||
                 opNum == static_cast<int>(sd::pairwise::Xor) ||
                 opNum == static_cast<int>(sd::scalar::Xor)) {
        // And/Or/Xor read a single optional `comp` value from extraParams
        // (ops.h DECLARE_MULTI_OP_SIMD_SAFE/DECLARE_XOR_SIMD_SAFE); when
        // absent, CPU's null-extraParams truthy-AND/OR/XOR formula applies,
        // which is also what comp == 0 reduces to.
        argumentSchema = VulkanArgumentSchema::OPTIONAL_SCALAR;
      }
      break;
    case VulkanLegacyOpFamily::PAIRWISE: {
      using namespace sd::pairwise;
      if (opNum == static_cast<int>(Axpy) ||
          opNum == static_cast<int>(BinaryRelativeError)) {
        argumentSchema = VulkanArgumentSchema::OPTIONAL_SCALAR;
      } else if (opNum == static_cast<int>(BinaryMinimumAbsoluteRelativeError)) {
        argumentSchema = VulkanArgumentSchema::OPTIONAL_SCALAR_PAIR;
      } else if (opNum == static_cast<int>(CompareAndSet) ||
                 opNum == static_cast<int>(CompareAndReplace)) {
        // ops.h CompareAndSet/CompareAndReplace dereference
        // {compare, _, eps, mode} unconditionally: all four, always.
        argumentContract = singleArguments(exactArguments(2, 1, 4, 0, 0));
      }
      break;
    }
    case VulkanLegacyOpFamily::SCALAR:
      if (opNum == static_cast<int>(sd::scalar::CompareAndSet)) {
        // The scalar operand is input 1; extraParams as for pairwise.
        argumentContract = singleArguments(exactArguments(2, 1, 4, 0, 0));
      }
      break;
    case VulkanLegacyOpFamily::TRANSFORM_SAME: {
      using namespace sd::transform;
      if (opNum == static_cast<int>(CompareAndSetTransform)) {
        // ops.h CompareAndSetTransform reads {compare, set, eps, mode}.
        argumentContract = singleArguments(exactArguments(1, 1, 4, 0, 0));
      } else if (opNum == static_cast<int>(ClipByValue)) {
        // ops.h ClipByValue reads {min, max}; the lowering applies CPU's
        // upper-then-lower test, so no ordering is required.
        argumentContract = singleArguments(exactArguments(1, 1, 2, 0, 0),
                                           VULKAN_ARGUMENT_VALUES_FINITE_TARGS);
      }
      break;
    }
    case VulkanLegacyOpFamily::TRANSFORM_STRICT: {
      using namespace sd::transform;
      if (opNum == static_cast<int>(ScaledTanh) ||
          opNum == static_cast<int>(Affine) ||
          opNum == static_cast<int>(SetRange)) {
        argumentSchema = VulkanArgumentSchema::OPTIONAL_SCALAR_PAIR;
      } else if (opNum == static_cast<int>(Stabilize)) {
        argumentSchema = VulkanArgumentSchema::OPTIONAL_SCALAR;
      }
      break;
    }
    case VulkanLegacyOpFamily::TRANSFORM_BOOL:
      if (opNum == static_cast<int>(sd::transform::MatchConditionBool)) {
        // ops.h MatchConditionBool reads {compare, eps, mode} together, or
        // yields false when extraParams is absent; there is no partial form.
        argumentContract = eitherArguments(exactArguments(1, 1, 0, 0, 0),
                                           exactArguments(1, 1, 3, 0, 0),
                                           VULKAN_ARGUMENT_VALUES_FINITE_TARGS);
      }
      break;
    case VulkanLegacyOpFamily::REDUCE_SAME: {
      using namespace sd::reduce;
      traits |= VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS |
                VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION;
      if (opNum == static_cast<int>(ASum) ||
          opNum == static_cast<int>(AMax) ||
          opNum == static_cast<int>(AMin)) {
        traits |= VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT;
      }
      argumentSchema = VulkanArgumentSchema::REDUCTION_KEEPDIMS;
      break;
    }
    case VulkanLegacyOpFamily::REDUCE_FLOAT: {
      using namespace sd::reduce;
      traits |= VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS |
                VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION |
                VULKAN_EMITTER_TRAIT_FLOAT_RESULT;
      if (opNum == static_cast<int>(Mean) ||
          opNum == static_cast<int>(AMean)) {
        traits |= VULKAN_EMITTER_TRAIT_MEAN_FINALIZE;
      } else if (opNum == static_cast<int>(Norm1) ||
                 opNum == static_cast<int>(NormMax)) {
        traits |= VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT;
      } else if (opNum == static_cast<int>(Norm2) ||
                 opNum == static_cast<int>(NormFrobenius)) {
        traits |= VULKAN_EMITTER_TRAIT_SQUARE_INPUT |
                  VULKAN_EMITTER_TRAIT_SQRT_FINALIZE;
      } else if (opNum == static_cast<int>(SquaredNorm)) {
        traits |= VULKAN_EMITTER_TRAIT_SQUARE_INPUT;
      }
      if (opNum == static_cast<int>(AMean)) {
        traits |= VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT;
      }
      argumentSchema = VulkanArgumentSchema::REDUCTION_KEEPDIMS;
      break;
    }
    case VulkanLegacyOpFamily::REDUCE_BOOL:
      traits |= VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS |
                VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION |
                VULKAN_EMITTER_TRAIT_BOOLEAN_RESULT;
      argumentSchema = VulkanArgumentSchema::REDUCTION_KEEPDIMS;
      break;
    case VulkanLegacyOpFamily::REDUCE_LONG:
      traits |= VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS |
                VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION |
                VULKAN_EMITTER_TRAIT_COUNT_RESULT;
      argumentSchema = VulkanArgumentSchema::REDUCTION_KEEPDIMS;
      break;
    case VulkanLegacyOpFamily::REDUCE3:
      traits |= VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS |
                VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION;
      argumentSchema = VulkanArgumentSchema::REDUCTION_KEEPDIMS;
      break;
    case VulkanLegacyOpFamily::INDEX_REDUCE:
      traits |= VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS |
                VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION |
                VULKAN_EMITTER_TRAIT_INDEX_RESULT;
      if (opNum == static_cast<int>(sd::indexreduce::IndexAbsoluteMax) ||
          opNum == static_cast<int>(sd::indexreduce::IndexAbsoluteMin)) {
        traits |= VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT;
      }
      if (opNum == static_cast<int>(sd::indexreduce::FirstIndex)) {
        traits |= VULKAN_EMITTER_TRAIT_INDEX_FIRST;
      } else if (opNum == static_cast<int>(sd::indexreduce::LastIndex)) {
        traits |= VULKAN_EMITTER_TRAIT_INDEX_LAST;
      }
      argumentSchema = VulkanArgumentSchema::INDEX_REDUCTION;
      break;
    case VulkanLegacyOpFamily::SUMMARY_STATS:
      traits |= VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS |
                VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION |
                VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
                VULKAN_EMITTER_TRAIT_BIAS_CORRECTION_ARGUMENT;
      argumentSchema = VulkanArgumentSchema::STATISTICAL_REDUCTION;
      break;
    case VulkanLegacyOpFamily::RANDOM:
      // All random descriptors consume caller-owned state. Uniform distribution
      // has a specialized equation; the generic recipe covers the remaining
      // distributions through the same replay-safe state contract.
      traits |= VULKAN_EMITTER_TRAIT_RANDOM_STATE;
      break;
    default:
      break;
  }
  registerLegacyEmitter<LegacyOp>(
      catalog, family, opNum,
      family == VulkanLegacyOpFamily::RANDOM
          ? VulkanKernelRecipe::RANDOM_GENERIC
          : (family == VulkanLegacyOpFamily::REDUCE3
                 ? VulkanKernelRecipe::REDUCE3
                 : VulkanKernelRecipe::LEGACY_GENERIC),
      dtypeSupport, layoutSupport, 0, -1, traits, argumentSchema,
      VulkanLoweringContract::DEFAULT, argumentContract);
}

const std::vector<VulkanKernelEmitterInfo>& buildCatalog() {
  static const std::vector<VulkanKernelEmitterInfo> catalog = [] {
    std::vector<VulkanKernelEmitterInfo> result;

#if NOT_EXCLUDED(OP_matmul)
    // maximumRank is intentionally unbounded (-1): MatmulPolicy's own
    // recordability check (opIsRecordableTyped<MatmulPolicy>,
    // VulkanSegmentRecorder.cpp), dispatch-geometry computation
    // (vulkanDispatchGeometry<MatmulPolicy>, which flattens every leading
    // batch dimension into a single z block-id), and MLIR emission
    // (emitVulkanOp<MatmulPolicy>'s linalg.generic fallback) all already
    // genuinely support any same-dtype, same-rank batched matmul of rank
    // >= 2 (e.g. attention-scores' [batch, heads, seq, headDim], rank 4).
    // A maximumRank of 3 here was an earlier, stricter catalog-level gate
    // that rejected those rank-4 calls before they ever reached the
    // already-rank-generic policy checks below -- VALIDATION(20) at the
    // catalog gate, not a real limitation of the matmul recipe itself.
    // minimumRank 1: the dot / vector x matrix / matrix x vector forms of
    // the CPU contract lower through the same block GEMV.
    registerEmitter<sd::ops::matmul>(
        result, VulkanKernelRecipe::MATMUL,
        kFloat, kStridedLayout, 1, -1);
#endif
#if NOT_EXCLUDED(OP_triangular_solve)
    registerEmitter<sd::ops::triangular_solve>(
        result, VulkanKernelRecipe::TRIANGULAR_SOLVE,
        kFloat, kStridedLayout, 2, -1,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::NONE,
        VulkanLoweringContract::TRIANGULAR_SOLVE,
        singleArguments(rangedArguments(2, 2, 1, 1, 0, 0, 0, 0, 0, 2)));
#endif
#if NOT_EXCLUDED(OP_batched_gemm)
    registerEmitter<sd::ops::batched_gemm>(
        result, VulkanKernelRecipe::MATMUL,
        kFloat, kStridedLayout, 0, 1,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS);
#endif
#if NOT_EXCLUDED(OP_rms_norm)
    registerEmitter<sd::ops::rms_norm>(
        result, VulkanKernelRecipe::RMS_NORM,
         kFloat, kStridedLayout, 1, -1,
         VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM |
                   VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER,
        VulkanArgumentSchema::EPSILON);
#endif
#if NOT_EXCLUDED(OP_rms_norm)
    registerEmitter<sd::ops::rms_norm_bp>(
        result, VulkanKernelRecipe::RMS_NORM_BP,
        kFloat, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_DISPATCH_OUTER_ROWS |
            VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER,
        VulkanArgumentSchema::EPSILON, VulkanLoweringContract::DEFAULT,
        singleArguments(
            rangedArguments(2, 2, 1, 1, 0, 1, 0, 0, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_fused_rope)
    registerEmitter<sd::ops::fused_rope>(
        result, VulkanKernelRecipe::FUSED_ROPE,
        kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_DISPATCH_ROTARY_GRID,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::DEFAULT, {},
        // CUDA's cached RoPE has independent payload/table storage types.
        withConvertedInputs({}, (1u << 1) | (1u << 2)));
    registerFusedEmitter<sd::ops::fused_rope_bp>(
        result, VulkanKernelRecipe::ROPE_BP,
        kFloat, kStridedLayout, 3, 4, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(2, 2, 1, 1, 0, 2, 0, 3, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS |
                VULKAN_ARGUMENT_VALUES_POSITIVE_TARG_ZERO));
#endif
#if NOT_EXCLUDED(OP_rope)
    registerFusedEmitter<sd::ops::rope>(
        result, VulkanKernelRecipe::ROPE,
        kFloat, kStridedLayout, 3, 4, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(1, 1, 1, 1, 0, 2, 0, 3, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS |
                VULKAN_ARGUMENT_VALUES_POSITIVE_TARG_ZERO));
    registerFusedEmitter<sd::ops::rope_bp>(
        result, VulkanKernelRecipe::ROPE_BP,
        kFloat, kStridedLayout, 3, 4, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(2, 2, 1, 1, 0, 2, 0, 3, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS |
                VULKAN_ARGUMENT_VALUES_POSITIVE_TARG_ZERO));
#endif
#if NOT_EXCLUDED(OP_skip_rms_norm)
    registerFusedEmitter<sd::ops::skip_rms_norm>(
        result, VulkanKernelRecipe::SKIP_RMS_NORM,
        kFloat, kStridedLayout, 2, 2,
        VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM |
            VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER,
        VulkanArgumentSchema::NONE,
        // B_ARG(0), when present, requests output 1 (the pre-norm hidden row).
        singleArguments(
            rangedArguments(3, 4, 1, 2, 0, 1, 0, 0, 0, 1),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_rms_norm_linear)
    registerFusedEmitter<sd::ops::rms_norm_linear>(
        // Rank >= 2 x like the CPU op (leading dims flatten into the block
        // GEMV/GEMM's M); the recorder checks the full operand contract.
        result, VulkanKernelRecipe::RMS_NORM_LINEAR,
        kFloat, kStridedLayout, 2, -1,
        VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM |
            VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(3, 3, 1, 1, 0, 1, 0, 0, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_fused_gemm_swiglu)
    registerFusedEmitter<sd::ops::fused_gemm_swiglu>(
        result, VulkanKernelRecipe::FUSED_GEMM_SWIGLU,
        kFloat, kStridedLayout, 2, -1,
        VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM,
        VulkanArgumentSchema::NONE,
        singleArguments(exactArguments(3, 1, 0, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_fused_rms_norm_swiglu)
    registerFusedEmitter<sd::ops::fused_rms_norm_swiglu>(
        result, VulkanKernelRecipe::FUSED_RMS_NORM_SWIGLU,
        kFloat, kStridedLayout, 3, 3,
        VULKAN_EMITTER_TRAIT_DISPATCH_BATCH_SEQUENCE |
            VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(4, 4, 1, 1, 0, 1, 0, 0, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_dot_product_attention)
    registerFusedEmitter<sd::ops::dot_product_attention>(
        result, VulkanKernelRecipe::DOT_PRODUCT_ATTENTION,
        kFloat, kStridedLayout, 3, 4,
        VULKAN_EMITTER_TRAIT_DISPATCH_ATTENTION_QUERY,
        VulkanArgumentSchema::NONE,
        singleArguments(rangedArguments(3, 4, 1, 2, 0, 0, 2, 2, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_dot_product_attention_v2)
    // dot_product_attention_v2 (dot_product_attention_v2.cpp ->
    // FlashAttentionHelper forward / forwardMasked / forwardMaskedQuantised,
    // kvInPlaceWriteBSHD / kvInPlaceWriteQuantisedBSHD): rank-2/3/4 queries
    // (rank 2 is the op's batch-1 lift), with or without float or INT8 KV
    // caches, any cache_position dtype, query/value masks, an additive bias
    // (input 5 without caches, or input 8), training dropout with its keep
    // mask, GQA, Sq >= 1. The exact contract is the admission case in
    // VulkanSegmentRecorder.cpp.
    // numIn 3..11: DotProductAttentionV2 pads unused optional slots
    // (masks 3/4, caches 5/6, position 7, bias 8, INT8 scale caches 9/10)
    // with empty arrays. numOut 1..4: result plus the optional post-softmax
    // weights / pre-softmax logits / dropout keep mask (the op declares a
    // fourth output whenever p > 0). tArgs (scale, dropout); iArgs are
    // declared (-2) and ignored by the op (the KV-cache constructor passes
    // one); bArgs (useCausalMask, training, useFlashAttention).
    registerFusedEmitter<sd::ops::dot_product_attention_v2>(
        result, VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_V2_DECODE,
        kFloat, kStridedLayout, 2, 4,
        VULKAN_EMITTER_TRAIT_DISPATCH_OUTER_ROWS,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(3, 11, 1, 4, 0, 2, 0, -1, 0, 3),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS),
        // Masks (3, 4: any dtype, cast to the query dtype like the op),
        // caches (5, 6: the query dtype or INT8; input 5 is the bias when
        // input 6 is absent), cache_position (7: any integer or float) and
        // the bias (8: any dtype, cast like the op) load through
        // convertScalar. Which inputs a call writes in place is per call,
        // not a static mask: the caches (5, 6) and the INT8 row scales
        // (9, 10) only when a cache_position makes the write in place, and
        // the dropout draw binds the call's RandomGenerator only under
        // training dropout (VulkanSegmentRecorder.cpp vulkanDispatchRoles).
        withAbsentPlaceholderInputs(
            withConvertedInputs(
                VulkanOperandTypeContract{},
                static_cast<uint16_t>((1u << 3) | (1u << 4) | (1u << 5) |
                                      (1u << 6) | (1u << 7) | (1u << 8))),
            static_cast<uint16_t>((1u << 3) | (1u << 4) | (1u << 5) |
                                  (1u << 6) | (1u << 7) | (1u << 8) |
                                  (1u << 9) | (1u << 10))));
#endif
#if NOT_EXCLUDED(OP_onnx_multi_head_attention)
    // ONNX MultiHeadAttention over rank-3 [batch, seq, hidden] Q/K/V with
    // optional additive bias (in[3]) and BHSD past K/V (in[4], in[5]) that
    // are concatenated ahead of the current K/V. cache_position (in[6]) is
    // INT64 and therefore never admitted here. iArgs are (numHeads,
    // useCausalMask); the optional tArg is the scale. Outputs are the
    // attention result plus optional present_key/present_value. The exact
    // contract is the admission case in VulkanSegmentRecorder.cpp.
    registerFusedEmitter<sd::ops::onnx_multi_head_attention>(
        result, VulkanKernelRecipe::ONNX_MULTI_HEAD_ATTENTION,
        kFloat, kStridedLayout, 3, 3,
        VULKAN_EMITTER_TRAIT_DISPATCH_ATTENTION_QUERY,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(3, 7, 1, 3, 0, 1, 2, 2, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS),
        // bias (3), past K/V (4, 5) and cache_position (6) are optional and
        // may arrive as empty arrays.
        withAbsentPlaceholderInputs(
            VulkanOperandTypeContract{},
            static_cast<uint16_t>((1u << 3) | (1u << 4) | (1u << 5) |
                                  (1u << 6))));
#endif
#if NOT_EXCLUDED(OP_kv_scatter)
    // KV-cache row scatter over rank-4 [batch, heads, seq, dim] operands:
    // dst[b, h, cachePos, :] = present[b, h, presentSeq - 1, :]. Two inputs
    // write output 0 (single-pair mode); an even count >= 4 is interleaved
    // (static, present) pairs written in place into every static input
    // (batched mode). The IArg is the cache position, frozen into the kernel.
    // The exact contract is the admission case in VulkanSegmentRecorder.cpp.
    // Any number of pairs: one dispatch binds them all whenever they fit the
    // device's storage-buffer descriptor limit (vulkanRecordedInputChunks
    // splits whole pairs only beyond it). The in-place mask describes ONE
    // (static, present) group -- the static at group position 0 -- and
    // repeats for every pair (vulkanOperandRolePosition).
    registerFusedEmitter<sd::ops::kv_scatter>(
        result, VulkanKernelRecipe::KV_SCATTER,
        kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(rangedArguments(2, -1, 1, 1, 0, 0, 1, 1, 0, 0)),
        withIndependentInputGroups(
            withInPlaceWrittenInputs(VulkanOperandTypeContract{},
                                     static_cast<uint16_t>(0x1u)),
            2));
#endif
#if NOT_EXCLUDED(OP_kv_scatter_dynamic)
    // kv_scatter_dynamic: (static, present, position) groups sharing ONE
    // device INT64 [1] position that only the device reads (mode 0 = checked
    // scatter, mode 1 = position advance; IArg 0). Output 0 is the FLOAT32
    // [5] status record the kernel writes on an out-of-range position. The
    // position is an int64 storage operand (shaderInt64); the static at group
    // position 0 and the position at group position 2 are the possible in-place
    // writes -- the call's actual roles come from its mode
    // (vulkanDispatchRoles). Admission: VulkanSegmentRecorder.cpp.
    {
      VulkanOperandTypeContract kvDynamicContract =
          loadedOperandTypes(0, 0, static_cast<uint16_t>(1u << 2));
      registerFusedEmitter<sd::ops::kv_scatter_dynamic>(
          result, VulkanKernelRecipe::KV_SCATTER_DYNAMIC,
          kFloat, kStridedLayout, 4, 4,
          VULKAN_EMITTER_TRAIT_NONE,
          VulkanArgumentSchema::NONE,
          singleArguments(rangedArguments(3, -1, 1, 1, 0, 0, 1, 1, 0, 0)),
          withIndependentInputGroups(
              withInPlaceWrittenInputs(
                  kvDynamicContract,
                  static_cast<uint16_t>((1u << 0) | (1u << 2))),
              3));
    }
#endif
#if NOT_EXCLUDED(OP_flash_attention)
    registerFusedEmitter<sd::ops::flash_attention>(
        result, VulkanKernelRecipe::FLASH_ATTENTION,
        kFloat, kStridedLayout, 3, 4,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(3, 3, 1, 1, 0, 1, 0, 2, 0, 1),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_grouped_query_attention)
    registerFusedEmitter<sd::ops::grouped_query_attention>(
        result, VulkanKernelRecipe::GROUPED_QUERY_ATTENTION,
        kFloat, kStridedLayout, 3, 4,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(3, 3, 1, 1, 0, 1, 0, 2, 0, 1),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_sliding_window_attention)
    // FlashAttentionHelper::forward with isCausal = true; iArgs are
    // (windowSize, numHeads, numKvHeads), tArg0 the scale.
    registerFusedEmitter<sd::ops::sliding_window_attention>(
        result, VulkanKernelRecipe::SLIDING_WINDOW_ATTENTION,
        kFloat, kStridedLayout, 3, 4,
        VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(3, 3, 1, 1, 0, 1, 0, 3, 0, 1),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_flash_attention)
    // FlashAttentionHelper::backward: inputs (q, k, v, dO[, out, lse]),
    // outputs (dQ, dK, dV); one workgroup per (batch, kv head) recomputes P.
    registerFusedEmitter<sd::ops::flash_attention_bp>(
        result, VulkanKernelRecipe::FLASH_ATTENTION_BP,
        kFloat, kStridedLayout, 3, 4,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(4, 6, 3, 3, 0, 1, 0, 2, 0, 1),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_grouped_query_attention)
    registerFusedEmitter<sd::ops::grouped_query_attention_bp>(
        result, VulkanKernelRecipe::GROUPED_QUERY_ATTENTION_BP,
        kFloat, kStridedLayout, 3, 4,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(4, 4, 3, 3, 0, 1, 0, 2, 0, 1),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_dot_product_attention)
    // dot_product_attention_bp: inputs (q, k, v, eps[, mask]), iArg0 =
    // normalization; outputs (dQ, dK, dV).
    registerFusedEmitter<sd::ops::dot_product_attention_bp>(
        result, VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_BP,
        kFloat, kStridedLayout, 3, 4,
        VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(rangedArguments(4, 5, 3, 3, 0, 0, 1, 1, 0, 0)),
        withAbsentPlaceholderInputs(VulkanOperandTypeContract{},
                                    static_cast<uint16_t>(1u << 4)));
#endif
#if NOT_EXCLUDED(OP_kv_cache_update)
    // kv_cache_update: rank-4 [B, cap, H, D] caches with the new
    // [B, S, H, D] rows copied in at iArg0 (startPos, default 0).
    registerFusedEmitter<sd::ops::kv_cache_update>(
        result, VulkanKernelRecipe::KV_CACHE_UPDATE,
        kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(rangedArguments(4, 4, 2, 2, 0, 0, 0, 1, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_quantized_matmul)
    // quantized_matmul = MmulHelper::mmul([M, K] x [K, N]); both operands
    // may be float or integer (converted loads), the output is float. Runs
    // on the block GEMV / tiled GEMM schedule (planSlotMatmul).
    registerFusedEmitter<sd::ops::quantized_matmul>(
        result, VulkanKernelRecipe::QUANTIZED_MATMUL,
        kFloat, kStridedLayout, 2, 2,
        VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(rangedArguments(2, 2, 1, 1, 0, 0, 0, 0, 0, 0)),
        withConvertedInputs(VulkanOperandTypeContract{},
                            static_cast<uint16_t>((1u << 0) | (1u << 1))));
#endif
#if NOT_EXCLUDED(OP_apply_alibi)
    registerFusedEmitter<sd::ops::apply_alibi>(
        result, VulkanKernelRecipe::APPLY_ALIBI,
        kFloat, kStridedLayout, 4, 4, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(rangedArguments(1, 1, 1, 1, 0, 0, 0, 1, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_fused_attention_projection)
    registerFusedEmitter<sd::ops::fused_attention_projection>(
        result, VulkanKernelRecipe::FUSED_ATTENTION_PROJECTION,
        kFloat, kStridedLayout, 3, 4, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(rangedArguments(2, 3, 1, 1, 0, 0, 0, 0, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
    registerFusedEmitter<sd::ops::fused_elementwise_chain>(
        result, VulkanKernelRecipe::FUSED_ELEMENTWISE_CHAIN,
        kFloat, kStridedLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(1, 9, 1, 1, 0, 2, 1, 8, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_fused_bias_dropout_residual)
    registerFusedEmitter<sd::ops::fused_bias_dropout_residual>(
        result, VulkanKernelRecipe::FUSED_BIAS_DROPOUT_RESIDUAL,
        kFloat, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(3, 3, 1, 1, 0, 1, 0, 1, 0, 1),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS |
                VULKAN_ARGUMENT_VALUES_PROBABILITY_TARG_ZERO |
                VULKAN_ARGUMENT_VALUES_NONZERO_TARG_REQUIRES_FALSE_BARG));
#endif
#if NOT_EXCLUDED(OP_swish_mul)
    registerFusedEmitter<sd::ops::swish_mul_bp>(
        result, VulkanKernelRecipe::SWISH_MUL_BP,
        kFloat, kStridedLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(exactArguments(3, 2, 0, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_fused_mrope)
    registerFusedEmitter<sd::ops::fused_mrope>(
        result, VulkanKernelRecipe::FUSED_MROPE,
        kNumeric32, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_DISPATCH_ROTARY_GRID,
        VulkanArgumentSchema::NONE,
        singleArguments(
            rangedArguments(4, 4, 1, 1, 0, 1, 0, 4, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS),
        mixedOperandTypes(0x0Eu, 0, true));
#endif
#if NOT_EXCLUDED(OP_vision_embedding_merge)
    registerFusedEmitter<sd::ops::vision_embedding_merge>(
        result, VulkanKernelRecipe::VISION_EMBEDDING_MERGE,
        kNumeric32, kStridedLayout, 3, 3,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        singleArguments(exactArguments(3, 1, 0, 1, 0)),
        mixedOperandTypes(0, 0x04u));
#endif
#if NOT_EXCLUDED(OP_swiglu)
    registerFusedEmitter<sd::ops::swiglu>(
        result, VulkanKernelRecipe::SWIGLU,
        kFloat, kStridedLayout, 1, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(exactArguments(1, 1, 0, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_geglu)
    registerFusedEmitter<sd::ops::geglu>(
        result, VulkanKernelRecipe::GEGLU,
        kFloat, kStridedLayout, 1, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(exactArguments(1, 1, 0, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_reglu)
    registerFusedEmitter<sd::ops::reglu>(
        result, VulkanKernelRecipe::REGLU,
        kFloat, kStridedLayout, 1, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE,
        singleArguments(exactArguments(1, 1, 0, 0, 0)));
#endif

#if NOT_EXCLUDED(OP_add)
    // kNumericWithIndex (kNumeric32 | VULKAN_DTYPE_INDEX): bounded-control
    // materialization uses scalar-legacy add (legacyType=5/SCALAR, numIn==1)
    // for genuine INT64 index arithmetic, e.g. incrementing a shape_of-derived
    // INT64 count/offset by a constant during shape-prepass slot resolution.
    // This is real arithmetic, not a passthrough, so it reuses the same
    // computational-index mask as gather/REDUCE_SUM/REDUCE_MAX rather than
    // the structural-only alias: ElementwiseBinaryToSpirv's scalar path
    // (VulkanOpLowerings.cpp) dispatches to emitIntegerBinary for integer
    // compute types, which emits width-agnostic arith::AddIOp from an
    // IntegerAttr materialized at the operand's own width (loadScalarAttribute),
    // so admitting INT64 here is a capability-safe widening (still gated on
    // caps.int64 by selectMlirIntegerTypes<I>), not a new lowering.
    registerEmitter<sd::ops::add>(
        result, VulkanKernelRecipe::ADD,
         kNumericWithIndex, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_add_inplace)
    registerEmitter<sd::ops::add_inplace>(
        result, VulkanKernelRecipe::ADD,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_subtract)
    registerEmitter<sd::ops::subtract>(
        result, VulkanKernelRecipe::SUBTRACT,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_multiply)
    registerEmitter<sd::ops::multiply>(
        result, VulkanKernelRecipe::MULTIPLY,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_divide)
    registerEmitter<sd::ops::divide>(
        result, VulkanKernelRecipe::DIVIDE,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_realdiv)
    registerEmitter<sd::ops::realdiv>(
        result, VulkanKernelRecipe::DIVIDE,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_minimum)
    registerEmitter<sd::ops::minimum>(
        result, VulkanKernelRecipe::MINIMUM,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_maximum)
    registerEmitter<sd::ops::maximum>(
        result, VulkanKernelRecipe::MAXIMUM,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_floormod)
    registerEmitter<sd::ops::floormod>(
        result, VulkanKernelRecipe::FLOOR_MOD,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_mod)
    registerEmitter<sd::ops::mod>(
        result, VulkanKernelRecipe::MOD,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_floordiv)
    registerEmitter<sd::ops::floordiv>(
        result, VulkanKernelRecipe::FLOOR_DIVIDE,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_reversedivide)
    registerEmitter<sd::ops::reversedivide>(
        result, VulkanKernelRecipe::REVERSE_DIVIDE,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_reversesubtract)
    registerEmitter<sd::ops::reversesubtract>(
        result, VulkanKernelRecipe::REVERSE_SUBTRACT,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_squaredsubtract)
    registerEmitter<sd::ops::squaredsubtract>(
        result, VulkanKernelRecipe::SQUARED_SUBTRACT,
         kNumeric32, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_Pow)
    registerEmitter<sd::ops::Pow>(
        result, VulkanKernelRecipe::POWER,
         kFloat, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_tf_atan2)
    registerEmitter<sd::ops::tf_atan2>(
        result, VulkanKernelRecipe::ATAN2,
         kFloat, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_swish_mul)
    registerEmitter<sd::ops::swish_mul>(
        result, VulkanKernelRecipe::SWISH_MUL,
         kFloat, kStridedLayout,
        0, -1);
#endif
#if NOT_EXCLUDED(OP_silu_and_mul)
    registerEmitter<sd::ops::silu_and_mul>(
        result, VulkanKernelRecipe::SWISH_MUL,
         kFloat, kStridedLayout,
        0, -1);
#endif
#if NOT_EXCLUDED(OP_biasadd)
    registerEmitter<sd::ops::biasadd>(
        result, VulkanKernelRecipe::BIAS_ADD,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::DEFAULT,
        singleArguments(rangedArguments(2, 2, 1, 1, 0, 0, 0, 0, 0, 1)));
#endif
#if NOT_EXCLUDED(OP_assign)
    registerEmitter<sd::ops::assign>(
        result, VulkanKernelRecipe::ASSIGN,
        kNumericWithIndex, kGeneralLayout);
#endif

#if NOT_EXCLUDED(OP_silu)
    registerEmitter<sd::ops::silu>(
        result, VulkanKernelRecipe::SILU,
         kFloat, kStridedLayout);
    registerEmitter<sd::ops::silu_bp>(
        result, VulkanKernelRecipe::SILU_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_fused_gelu)
    registerEmitter<sd::ops::fused_gelu>(
        result, VulkanKernelRecipe::FAST_GELU,
         kFloat, kStridedLayout,
        0, -1);
    registerEmitter<sd::ops::fused_gelu_bp>(
        result, VulkanKernelRecipe::FUSED_GELU_BP,
         kFloat, kStridedLayout,
        0, -1);
#endif
#if NOT_EXCLUDED(OP_tanh)
    registerEmitter<sd::ops::tanh>(
        result, VulkanKernelRecipe::TANH,
         kFloat, kStridedLayout);
    registerEmitter<sd::ops::tanh_bp>(
        result, VulkanKernelRecipe::TANH_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_sigmoid)
    registerEmitter<sd::ops::sigmoid>(
        result, VulkanKernelRecipe::SIGMOID,
         kFloat, kStridedLayout);
    registerEmitter<sd::ops::sigmoid_bp>(
        result, VulkanKernelRecipe::SIGMOID_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_relu)
    registerEmitter<sd::ops::relu>(
        result, VulkanKernelRecipe::RELU,
         kNumeric32, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::OPTIONAL_SCALAR);
    registerEmitter<sd::ops::relu_bp>(
        result, VulkanKernelRecipe::RELU_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_square)
    registerEmitter<sd::ops::square>(
        result, VulkanKernelRecipe::SQUARE,
         kNumeric32, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_squared_relu)
    registerEmitter<sd::ops::squared_relu>(
        result, VulkanKernelRecipe::SQUARED_RELU,
         kFloat, kStridedLayout);
    registerEmitter<sd::ops::squared_relu_bp>(
        result, VulkanKernelRecipe::SQUARED_RELU_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_hardsigmoid)
    registerEmitter<sd::ops::hardsigmoid>(
        result, VulkanKernelRecipe::HARD_SIGMOID,
         kFloat, kStridedLayout);
    registerEmitter<sd::ops::hardsigmoid_bp>(
        result, VulkanKernelRecipe::HARD_SIGMOID_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_hardtanh)
    registerEmitter<sd::ops::hardtanh>(
        result, VulkanKernelRecipe::HARD_TANH,
         kFloat, kStridedLayout);
    registerEmitter<sd::ops::hardtanh_bp>(
        result, VulkanKernelRecipe::HARD_TANH_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_relu6)
    registerEmitter<sd::ops::relu6>(
        result, VulkanKernelRecipe::RELU6,
         kNumeric32, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::OPTIONAL_SCALAR);
    registerEmitter<sd::ops::relu6_bp>(
        result, VulkanKernelRecipe::RELU6_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_lrelu)
    registerEmitter<sd::ops::lrelu>(
        result, VulkanKernelRecipe::LEAKY_RELU,
         kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::OPTIONAL_SCALAR);
    registerEmitter<sd::ops::lrelu_bp>(
        result, VulkanKernelRecipe::LEAKY_RELU_BP,
         kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::OPTIONAL_SCALAR);
#endif
#if NOT_EXCLUDED(OP_elu)
    registerEmitter<sd::ops::elu>(
        result, VulkanKernelRecipe::ELU,
         kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::OPTIONAL_SCALAR);
    registerEmitter<sd::ops::elu_bp>(
        result, VulkanKernelRecipe::ELU_BP,
         kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::OPTIONAL_SCALAR);
#endif
#if NOT_EXCLUDED(OP_selu)
    registerEmitter<sd::ops::selu>(
        result, VulkanKernelRecipe::SELU,
         kFloat, kStridedLayout);
    registerEmitter<sd::ops::selu_bp>(
        result, VulkanKernelRecipe::SELU_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_softplus)
    registerEmitter<sd::ops::softplus>(
        result, VulkanKernelRecipe::SOFTPLUS,
         kFloat, kStridedLayout);
    registerEmitter<sd::ops::softplus_bp>(
        result, VulkanKernelRecipe::SOFTPLUS_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_softsign)
    registerEmitter<sd::ops::softsign>(
        result, VulkanKernelRecipe::SOFTSIGN,
         kFloat, kStridedLayout);
    registerEmitter<sd::ops::softsign_bp>(
        result, VulkanKernelRecipe::SOFTSIGN_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_identity)
    registerEmitter<sd::ops::identity>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::LINEAR_COPY);
    registerEmitter<sd::ops::identity_bp>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::LINEAR_COPY);
#endif
#if NOT_EXCLUDED(OP_identity_n)
    registerEmitter<sd::ops::identity_n>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::LINEAR_COPY);
#endif
#if NOT_EXCLUDED(OP_cube)
    registerEmitter<sd::ops::cube>(
        result, VulkanKernelRecipe::CUBE,
         kNumeric32, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_rectifiedtanh)
    registerEmitter<sd::ops::rectifiedtanh>(
        result, VulkanKernelRecipe::RECTIFIED_TANH,
         kNumeric32, kStridedLayout,
        0, -1,  VULKAN_EMITTER_TRAIT_FLOAT_RESULT);
    registerEmitter<sd::ops::rectifiedtanh_bp>(
        result, VulkanKernelRecipe::RECTIFIED_TANH_BP,
         kFloat, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_rationaltanh)
    registerEmitter<sd::ops::rationaltanh>(
        result, VulkanKernelRecipe::RATIONAL_TANH,
         kNumeric32, kStridedLayout,
        0, -1,  VULKAN_EMITTER_TRAIT_FLOAT_RESULT);
#endif
#if NOT_EXCLUDED(OP_Floor)
    registerEmitter<sd::ops::Floor>(
        result, VulkanKernelRecipe::FLOOR,
         kNumeric32, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_Log1p)
    registerEmitter<sd::ops::Log1p>(
        result, VulkanKernelRecipe::LOG1P,
         kNumeric32, kStridedLayout,
        0, -1,  VULKAN_EMITTER_TRAIT_FLOAT_RESULT);
#endif
#if NOT_EXCLUDED(OP_rint)
    registerEmitter<sd::ops::rint>(
        result, VulkanKernelRecipe::RINT,
         kNumeric32, kStridedLayout,
        0, -1,  VULKAN_EMITTER_TRAIT_FLOAT_RESULT);
#endif
#if NOT_EXCLUDED(OP_scale)
    registerEmitter<sd::ops::scale>(
        result, VulkanKernelRecipe::SCALE,
         kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::OPTIONAL_FINITE_SCALAR);
#endif
#if NOT_EXCLUDED(OP_prelu)
    registerEmitter<sd::ops::prelu>(
        result, VulkanKernelRecipe::PRELU,
        kNumeric32, kStridedLayout, 2, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(rangedArguments(2, 2, 1, 1, 0, 0, 0, -1, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_clipbyvalue)
    registerEmitter<sd::ops::clipbyvalue>(
        result, VulkanKernelRecipe::CLIP_BY_VALUE,
         kNumeric32, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::DEFAULT,
        eitherArguments(
            exactArguments(1, 1, 2, 0, 0),
            exactArguments(3, 1, 0, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS |
                VULKAN_ARGUMENT_VALUES_ORDERED_TARG_PAIR));
#endif
#if NOT_EXCLUDED(OP_thresholdedrelu)
    registerEmitter<sd::ops::thresholdedrelu>(
        result, VulkanKernelRecipe::THRESHOLDED_RELU,
         kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::OPTIONAL_SCALAR);
    registerEmitter<sd::ops::thresholdedrelu_bp>(
        result, VulkanKernelRecipe::THRESHOLDED_RELU_BP,
         kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::OPTIONAL_SCALAR);
#endif

    // BOOL descriptors are admitted here; the recorder validates the real
    // storageBuffer8BitAccess feature before claiming a dispatch.
#if NOT_EXCLUDED(OP_equals)
    registerEmitter<sd::ops::equals>(
        result, VulkanKernelRecipe::EQUAL,
        kNumericWithBoolAndIndex, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_not_equals)
    registerEmitter<sd::ops::not_equals>(
        result, VulkanKernelRecipe::NOT_EQUAL,
        kNumericWithBoolAndIndex, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_less)
    registerEmitter<sd::ops::less>(
        result, VulkanKernelRecipe::LESS,
        kNumericWithBoolAndIndex, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_less_equal)
    registerEmitter<sd::ops::less_equal>(
        result, VulkanKernelRecipe::LESS_EQUAL,
        kNumericWithBoolAndIndex, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_greater)
    registerEmitter<sd::ops::greater>(
        result, VulkanKernelRecipe::GREATER,
        kNumericWithBoolAndIndex, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_greater_equal)
    registerEmitter<sd::ops::greater_equal>(
        result, VulkanKernelRecipe::GREATER_EQUAL,
        kNumericWithBoolAndIndex, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_boolean_and)
    registerEmitter<sd::ops::boolean_and>(
        result, VulkanKernelRecipe::BOOLEAN_AND,
        kNumeric32WithBool, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_boolean_or)
    registerEmitter<sd::ops::boolean_or>(
        result, VulkanKernelRecipe::BOOLEAN_OR,
        kNumeric32WithBool, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_boolean_xor)
    registerEmitter<sd::ops::boolean_xor>(
        result, VulkanKernelRecipe::BOOLEAN_XOR,
        kNumeric32WithBool, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_boolean_not)
    registerEmitter<sd::ops::boolean_not>(
        result, VulkanKernelRecipe::BOOLEAN_NOT,
        kNumeric32WithBool, kStridedLayout);
#endif
#if NOT_EXCLUDED(OP_select)
    registerEmitter<sd::ops::select>(
        result, VulkanKernelRecipe::SELECT,
        kNumeric32WithBool, kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_cast)
    registerEmitter<sd::ops::cast>(
        result, VulkanKernelRecipe::CAST,
        kNumeric32WithFloat8AndIndex, kStridedLayout);
#endif

#if NOT_EXCLUDED(OP_softmax)
    // Single-axis softmax, rank >= 1, axis from the optional IArg (default
    // last). VULKAN_EMITTER_TRAIT_DISPATCH_OUTER_ROWS flattens every
    // non-axis dimension into one dispatch row count (1 for a rank-1
    // vector), matching SoftmaxToSpirv, which decomposes the row back into
    // MemRef coordinates.
    registerEmitter<sd::ops::softmax>(
        result, VulkanKernelRecipe::SOFTMAX,
         kFloat, kStridedLayout, 1, -1,
         VULKAN_EMITTER_TRAIT_DISPATCH_OUTER_ROWS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::SOFTMAX);
#endif
#if NOT_EXCLUDED(OP_log_softmax)
    registerEmitter<sd::ops::log_softmax>(
        result, VulkanKernelRecipe::LOG_SOFTMAX,
         kFloat, kStridedLayout, 1, -1,
         VULKAN_EMITTER_TRAIT_DISPATCH_OUTER_ROWS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::SOFTMAX);
#endif
#if NOT_EXCLUDED(OP_softmax)
    // softmax_bp(x, gradO, softmaxOut): gradI = s * (g - sum_axis(s * g))
    // along the IArg axis (default last). gradO is either the output shape or
    // a single broadcast element, as the CPU broadcast product allows. Same
    // outer-row schedule as softmax.
    registerEmitter<sd::ops::softmax_bp>(
        result, VulkanKernelRecipe::SOFTMAX_BP,
         kFloat, kStridedLayout, 1, -1,
         VULKAN_EMITTER_TRAIT_DISPATCH_OUTER_ROWS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::SOFTMAX);
#endif
#if NOT_EXCLUDED(OP_layer_norm)
    registerEmitter<sd::ops::layer_norm>(
        result, VulkanKernelRecipe::LAYER_NORM,
         kFloat, kStridedLayout, 1, -1,
         VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::LAYER_NORM);
#endif
#if NOT_EXCLUDED(OP_top_k)
    // Last-dimension-only top-k (matches SDNN.topK's documented contract:
    // "largest k entries along the last dimension"). Restricted to rank-2
    // [rows, n] operands, mirroring the softmax/layer_norm row-wise
    // restriction above -- TopKPolicy's own validation (VulkanSegmentRecorder.cpp)
    // and TopKToSpirv's lowering (VulkanOpLowerings.cpp) both assume exactly
    // this shape. k is frozen from the IArg at record time (the Java
    // BaseDynamicCustomIndexReduction-style "k as a second tensor input"
    // variant is intentionally not recordable: a data-dependent k is
    // incompatible with record-once/replay-many).
    //
    // VULKAN_EMITTER_TRAIT_INDEX_RESULT is required here even though top_k
    // does not go through Policy::reduction's index-reduction branch: it is
    // also the ONLY thing that makes vulkanOutputDtypeSupport() OR in
    // VULKAN_DTYPE_INDEX for this emitter's outputs. Without it, the
    // catalog-level generic output-dtype gate in opIsRecordable (which runs
    // for every emitter before any Policy-specific validation) checks every
    // output's dtype bit against dtypeSupport (kFloat) alone and rejects the
    // INT64 Indices output outright -- every top_k call failed VALIDATION(20)
    // before ever reaching TopKPolicy's own validation.
    registerEmitter<sd::ops::top_k>(
        result, VulkanKernelRecipe::TOP_K,
         kFloat, kStridedLayout, 2, 2,
         VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM |
             VULKAN_EMITTER_TRAIT_INDEX_RESULT,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::TOP_K);
#endif
#if NOT_EXCLUDED(OP_sampling_penalties)
    // sampling_penalties(logits, inputIds) -> penalized logits, same shape and
    // dtype as input 0. Logits rank 1 [V], 2 [B,V] or 3 [B,S,V] (rank 3
    // penalizes the last sequence position, other positions copy through,
    // exactly like cpu/sampling_penalties.cpp); every SD_FLOAT_TYPES dtype
    // including bf16. All TOKEN_SAMPLER ops record on the CUDA kernel shape
    // (VulkanSegmentRecorder::recordTokenSamplerStages, lowered by
    // TokenSamplerToSpirv): one workgroup per row, one dispatch per op; every
    // numeric knob lives in the RUNTIME_PARAMS word buffer, so a new value
    // never recompiles. Here: ONE kPenalties dispatch (history histogram,
    // token_sample_semantics.h tokenSamplePenalize, optional fused min-p).
    //
    // Input 1 (prior token ids, used to count repeats per row) is a LOADED
    // integer-index operand, not a merely-structural one like gather's index
    // vector: the penalties stage reads every element. 64-bit storage is
    // still gated on caps.int64 like every other VULKAN_DTYPE_INDEX user
    // (selectMlirIntegerTypes<I>).
    //
    // Optional input 2 (and input 1 of the three ops below) is the per-step
    // INT32 packed token allow-bitmask (helpers/token_sample.h
    // resolveTokenSampleMask), a LOADED i32 operand of the op's single
    // dispatch (TokenSamplerToSpirv nd4j.token_mask).
    registerEmitter<sd::ops::sampling_penalties>(
        result, VulkanKernelRecipe::TOKEN_SAMPLE_PENALTIES,
        kFloat, kStridedLayout, 1, 3,
        VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM |
            VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::TOKEN_SAMPLER,
        VulkanArgumentContract{},
        VulkanOperandTypeContract{0, uint16_t{1} << 2, 0, false, 0, uint16_t{1} << 1});
#endif
#if NOT_EXCLUDED(OP_typical_p_filter)
    // typical_p_filter(logits) -> filtered logits, non-kept entries masked to
    // -infOrMax<T> (CUDA typicalPFilterKernel). ONE kTypicalP dispatch per
    // call: AccType<T> block max, sumExp and entropy reductions, the 48-step
    // deviation-threshold bisection and the mask, all in the row's workgroup;
    // typicalP is a runtime param word, never baked.
    // Logits rank 1/2/3 (rank 3 = last position), every float dtype.
    registerEmitter<sd::ops::typical_p_filter>(
        result, VulkanKernelRecipe::TOKEN_SAMPLE_TYPICAL_P,
        kFloat, kStridedLayout, 1, 3,
        VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM |
            VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::TOKEN_SAMPLER,
        VulkanArgumentContract{}, loadedOperandTypes(0, uint16_t{1} << 1, 0));
#endif
#if NOT_EXCLUDED(OP_xtc_filter)
    // xtc_filter(logits) -> filtered logits. Stochastic: one uniform draw per
    // row (token_sample_semantics.h tokenSampleUniform, draw index
    // kTokenSampleDrawXtcGate) gates whether XTC fires for that row at all.
    //
    // NOTE: this does NOT use VULKAN_EMITTER_TRAIT_RANDOM_STATE. That trait's
    // live storage-buffer binding is only threaded through by the LEGACY
    // op-family VulkanEagerExecutor::execute(VulkanLegacyOpFamily, opNum, ...,
    // RandomGenerator*, ...) overload (see NativeDynamicShapePlan.cpp). The
    // DECLARE_CUSTOM_OP descriptor-hash overload this op actually dispatches
    // through -- VulkanEagerExecutor::execute(LongType descriptorHash, ...)
    // -- hardcodes randomState = nullptr on every call, and
    // VulkanSegmentRecorder::recordOp unconditionally rejects
    // ("runtime random-state contract is incomplete") any slot whose emitter
    // has VULKAN_EMITTER_TRAIT_RANDOM_STATE when randomState == nullptr.
    // Registering xtc_filter with that trait would make every dispatch fail.
    // Instead the seed is IArg 0 and travels (resolved via
    // resolveTokenSampleSeed, exactly like the CPU helper) in the
    // RUNTIME_PARAMS word buffer, so a per-step seed never changes the kernel
    // source or recompiles. tokenSampleUniform(rootSeed, row, draw) is a pure
    // function of its three arguments, not a stream that needs live mutation.
    // ONE kXtc dispatch: gate draw, block max/sumExp/argmin/count, mask.
    registerEmitter<sd::ops::xtc_filter>(
        result, VulkanKernelRecipe::TOKEN_SAMPLE_XTC,
        kFloat, kStridedLayout, 1, 3,
        VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM |
            VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::TOKEN_SAMPLER,
        VulkanArgumentContract{}, loadedOperandTypes(0, uint16_t{1} << 1, 0));
#endif
#if NOT_EXCLUDED(OP_token_sample)
    // token_sample(logits) -> INT64 token ids [rows] (scalar for rank-1
    // logits), written directly by the kernel -- no record buffer or publish
    // pass on the eager path. Logits rank 1 [V], 2 [B,V] or 3 [B,S,V] (rank 3
    // samples the last sequence position, like the CPU/CUDA helpers), every
    // float dtype including bf16. CUDA launch structure: GREEDY (temperature,
    // topK, topP all <= 0) is ONE kGreedy dispatch (block argmax with the
    // greedyTakeOther contract); SAMPLE is ONE kSampleSelect dispatch
    // (temperature by multiplying tokenSampleInverseTemperature, exact
    // MSB-first key-threshold top-k with ties kept, softmax, 32-step top-p
    // bisection, and
    // the index-order CDF pick with tokenSampleUniform(draw =
    // kTokenSampleDrawTarget)).
    //
    // VULKAN_EMITTER_TRAIT_INDEX_RESULT is required here even though this
    // does not go through Policy::reduction's index-reduction branch: same
    // reason as top_k above -- it is the only thing that ORs
    // VULKAN_DTYPE_INDEX into vulkanOutputDtypeSupport() for this emitter,
    // without which the generic output-dtype gate in opIsRecordable rejects
    // the INT64 output before TokenSamplerPolicy-equivalent validation ever
    // runs.
    //
    // NOT using VULKAN_EMITTER_TRAIT_RANDOM_STATE: same reason as xtc_filter
    // immediately above (descriptor-hash dispatch path always passes
    // randomState = nullptr; see that comment). The seed (IArg 1) is a
    // runtime param word here too.
    registerEmitter<sd::ops::token_sample>(
        result, VulkanKernelRecipe::TOKEN_SAMPLE_SELECT,
        kFloat, kStridedLayout, 1, 3,
        VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM |
            VULKAN_EMITTER_TRAIT_INDEX_RESULT |
            VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::TOKEN_SAMPLER,
        VulkanArgumentContract{}, loadedOperandTypes(0, uint16_t{1} << 1, 0));
#endif
    // legacy_sort family (generic/transforms/legacy_sort.cpp; Nd4j.sort*,
    // SamplerUtils.topPFilter). One shared SORT contract recorded with the
    // CUDA sort design (legacy/cuda/NativeOps_sort.cu): the whole-array
    // variants run one bitonicArbitraryStep dispatch per (n, reverse) pass
    // of the CUDA host loop, the pass carried as the dispatch's push
    // constant so every pass shares one pipeline; the TAD variants run ONE
    // oesTad dispatch (one workgroup per row over the IArg dimensions,
    // odd-even phases between workgroup barriers, the row cached in
    // workgroup memory when it fits). The pair variants permute their
    // companion array with the sort key (by_key: key = output 0, by_value:
    // key = output 1). The B_ARG(0) direction is the RUNTIME_PARAMS word, so
    // ascending and descending share one pipeline. Admission (dtype, view,
    // IArg dimensions, alias rules) is SortPolicy in VulkanSegmentRecorder.
    // Payloads: every SD_NUMERIC_TYPES dtype the CUDA sort instantiates plus
    // BOOL, as keys and as values, on the shared storage ABI
    // (selectMlirScalarTypes): keys compare widened (f16/bf16 in f32, BOOL
    // and 8/16-bit integers in i32, signed or unsigned per dtype) with NaN
    // ordered greatest, and every element moves as its raw storage value.
    // Recipe = which output is the sort key; AXES_IARGS = the IArgs are the
    // TAD dimensions (the non-TAD variants ignore IArgs exactly like the
    // CPU op does).
#if NOT_EXCLUDED(OP_legacy_sort)
    registerEmitter<sd::ops::legacy_sort>(
        result, VulkanKernelRecipe::LEGACY_SORT, kNumericWithBoolAndIndex,
        kStridedLayout, 0, -1, VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::SORT);
#endif
#if NOT_EXCLUDED(OP_legacy_sort_tad)
    registerEmitter<sd::ops::legacy_sort_tad>(
        result, VulkanKernelRecipe::LEGACY_SORT, kNumericWithBoolAndIndex,
        kStridedLayout, 1, -1, VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
        VulkanArgumentSchema::AXES_IARGS, VulkanLoweringContract::SORT);
#endif
#if NOT_EXCLUDED(OP_legacy_sort_by_key)
    registerEmitter<sd::ops::legacy_sort_by_key>(
        result, VulkanKernelRecipe::LEGACY_SORT_BY_KEY, kNumericWithBoolAndIndex,
        kStridedLayout, 0, -1, VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::SORT);
#endif
#if NOT_EXCLUDED(OP_legacy_sort_by_value)
    registerEmitter<sd::ops::legacy_sort_by_value>(
        result, VulkanKernelRecipe::LEGACY_SORT_BY_VALUE, kNumericWithBoolAndIndex,
        kStridedLayout, 0, -1, VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::SORT);
#endif
#if NOT_EXCLUDED(OP_legacy_sort_tad_by_key)
    registerEmitter<sd::ops::legacy_sort_tad_by_key>(
        result, VulkanKernelRecipe::LEGACY_SORT_BY_KEY, kNumericWithBoolAndIndex,
        kStridedLayout, 1, -1, VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
        VulkanArgumentSchema::AXES_IARGS, VulkanLoweringContract::SORT);
#endif
#if NOT_EXCLUDED(OP_legacy_sort_tad_by_value)
    registerEmitter<sd::ops::legacy_sort_tad_by_value>(
        result, VulkanKernelRecipe::LEGACY_SORT_BY_VALUE, kNumericWithBoolAndIndex,
        kStridedLayout, 1, -1, VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
        VulkanArgumentSchema::AXES_IARGS, VulkanLoweringContract::SORT);
#endif
    // ── General multi-stage ops (VulkanLoweringContract::GENERAL_STAGES) ──
    // Recorded by VulkanSegmentRecorder::recordGeneralOpStages as the CUDA
    // helper's kernel sequence (copy / select / pad / compaction scan /
    // scatter key sort + fold / layer-norm statistics / block-matmul GEMM stages) and
    // lowered only by GeneralOpToSpirv. The recorder's planner is the full
    // admission check (vulkanGeneralOpAdmitted); the masks here are the CUDA
    // dispatch lists, with 8/16-bit integers widened through
    // narrowIntegerRecipe and bf16/f16 admitted wherever the device stores them.
#if NOT_EXCLUDED(OP_Where)
    registerEmitter<sd::ops::Where>(
        result, VulkanKernelRecipe::GENERAL_WHERE, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_where_np)
    registerEmitter<sd::ops::where_np>(
        result, VulkanKernelRecipe::GENERAL_WHERE_NP, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_layer_norm_bp)
    registerEmitter<sd::ops::layer_norm_bp>(
        result, VulkanKernelRecipe::GENERAL_LAYER_NORM_BP, kFloat,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
    // BP reads gradO and the live axes; x supplies shape only.
#if NOT_EXCLUDED(OP_reduce_sum)
    registerEmitter<sd::ops::reduce_sum_bp>(
        result, VulkanKernelRecipe::GENERAL_REDUCE_SUM_BP, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_reduce_mean)
    registerEmitter<sd::ops::reduce_mean_bp>(
        result, VulkanKernelRecipe::GENERAL_REDUCE_MEAN_BP, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_polygamma)
    registerEmitter<sd::ops::polygamma>(
        result, VulkanKernelRecipe::GENERAL_POLYGAMMA, kFloat,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_random_normal)
    registerEmitter<sd::ops::random_normal>(
        result, VulkanKernelRecipe::NORMAL_RANDOM, kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_RANDOM_STATE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, {}, structuralIndexInputs(1));
#endif
#if NOT_EXCLUDED(OP_random_exponential)
    registerEmitter<sd::ops::random_exponential>(
        result, VulkanKernelRecipe::EXPONENTIAL_RANDOM, kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_RANDOM_STATE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, {}, structuralIndexInputs(1));
#endif
#if NOT_EXCLUDED(OP_random_bernoulli)
    registerEmitter<sd::ops::random_bernoulli>(
        result, VulkanKernelRecipe::BERNOULLI_RANDOM, kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_RANDOM_STATE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, {}, structuralIndexInputs(1));
#endif
#if NOT_EXCLUDED(OP_randomuniform)
    registerEmitter<sd::ops::randomuniform>(
        result, VulkanKernelRecipe::CUSTOM_UNIFORM_RANDOM, kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_RANDOM_STATE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, {}, structuralIndexInputs(1));
#endif
#if NOT_EXCLUDED(OP_reduce_norm1) && NOT_EXCLUDED(OP_reduce_norm1_bp)
    // reduce_norm1_bp: x is ANY numeric (Sign of the widened value), gradI is
    // a float (the planner rejects other results), and the optional runtime
    // axes tensor (input 2) is structural -- bound, never loaded; the planner
    // admits it only where gradO's shape alone fixes the reduced dimensions.
    registerEmitter<sd::ops::reduce_norm1_bp>(
        result, VulkanKernelRecipe::GENERAL_REDUCE_NORM1_BP, kNumeric32,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES, {},
        structuralIndexInputs(uint16_t{1} << 2));
#endif
#if NOT_EXCLUDED(OP_distillation_kl_loss)
    // distillation_kl_loss / _grad (helpers/cpu/distillation_kl_loss.cpp):
    // rank 2 [batch, classes] or rank 3 [batch, seq, classes]; every input,
    // the optional hard labels included, is a float (DECLARE_TYPES ALL_FLOATS).
    registerEmitter<sd::ops::distillation_kl_loss>(
        result, VulkanKernelRecipe::GENERAL_DISTILLATION_KL_LOSS, kFloat,
        kGeneralLayout, 2, 3, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
    registerEmitter<sd::ops::distillation_kl_loss_grad>(
        result, VulkanKernelRecipe::GENERAL_DISTILLATION_KL_LOSS_GRAD, kFloat,
        kGeneralLayout, 2, 3, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_dot_product_attention_v2_bp)
    // dot_product_attention_v2_bp (dot_product_attention_v2.cpp ->
    // FlashAttentionHelper::backward / backward4D): rank-2/3/4 q/k/v/eps (rank
    // 2 is the batch-1 lift, rank-3 K/V in a rank-4 call the flat [B, S, F]
    // form), GQA, Dv != D, the forward's logits (5) or the recomputed scores
    // with value mask (9), additive bias (10, either ONNX orientation, wider
    // key extents sliced) and causal mask, training dropout replaying the
    // forward's keep mask (7), and dBias (output 3). The exact contract is
    // the admission case in VulkanSegmentRecorder.cpp
    // (buildDotProductAttentionV2Bp); general stages 26-29 lower it.
    // numIn 7..11: DotProductAttentionV2Bp pads the unused optional slots
    // (forward output / weights 3, 4, logits 5, keep mask 7, query mask 8,
    // value mask 9, bias 10) with empty arrays; the forward output, weights
    // and query mask are never read (as on CPU). numOut 3..4: dq, dv, dk and
    // the optional dBias. tArgs (scale, dropout); iArgs are not read; bArgs
    // (useCausalMask, training).
    registerEmitter<sd::ops::dot_product_attention_v2_bp>(
        result, VulkanKernelRecipe::GENERAL_DOT_PRODUCT_ATTENTION_V2_BP, kFloat,
        kGeneralLayout, 2, 4, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES,
        singleArguments(
            rangedArguments(7, 11, 3, 4, 0, 2, 0, -1, 0, 2),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS),
        // Logits (5: any float) and the keep / query / value masks and bias
        // (7-10: any dtype) pass through the query dtype like backward4D's
        // workspace assigns.
        withAbsentPlaceholderInputs(
            withConvertedInputs(
                VulkanOperandTypeContract{},
                static_cast<uint16_t>((1u << 5) | (1u << 7) | (1u << 8) |
                                      (1u << 9) | (1u << 10))),
            static_cast<uint16_t>((1u << 3) | (1u << 4) | (1u << 5) |
                                  (1u << 7) | (1u << 8) | (1u << 9) |
                                  (1u << 10))));
#endif
    // scatter_nd_update declares {ALL_INTS, ALL_FLOATS} (generic
    // scatter_nd_update.cpp), so BOOL is not admitted -- the CPU and CUDA ops
    // reject it at their dtype check, and Vulkan must not accept more.
#if NOT_EXCLUDED(OP_scatter_nd_update)
    registerEmitter<sd::ops::scatter_nd_update>(
        result, VulkanKernelRecipe::GENERAL_SCATTER_ND_UPDATE,
        kNumericWithIndex, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::GENERAL_STAGES);
#endif
    // The non-ND scatter ops (VulkanGeneralPlanner::buildScatter): scatter_nd's
    // key sort with one coordinate (dimension 0), then each target group
    // applies its rows' pairwise op in ascending row order -- the CPU helper's
    // stable grouping and CUDA scatter.cu's ordered per-target chain. Their
    // descriptors declare {ALL_INTS, ALL_FLOATS}: no BOOL.
#if NOT_EXCLUDED(OP_scatter_add)
    registerEmitter<sd::ops::scatter_add>(
        result, VulkanKernelRecipe::GENERAL_SCATTER_ADD, kNumericWithIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_scatter_sub)
    registerEmitter<sd::ops::scatter_sub>(
        result, VulkanKernelRecipe::GENERAL_SCATTER_SUB, kNumericWithIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_scatter_mul)
    registerEmitter<sd::ops::scatter_mul>(
        result, VulkanKernelRecipe::GENERAL_SCATTER_MUL, kNumericWithIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_scatter_div)
    registerEmitter<sd::ops::scatter_div>(
        result, VulkanKernelRecipe::GENERAL_SCATTER_DIV, kNumericWithIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_scatter_max)
    registerEmitter<sd::ops::scatter_max>(
        result, VulkanKernelRecipe::GENERAL_SCATTER_MAX, kNumericWithIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_scatter_min)
    registerEmitter<sd::ops::scatter_min>(
        result, VulkanKernelRecipe::GENERAL_SCATTER_MIN, kNumericWithIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_scatter_upd)
    registerEmitter<sd::ops::scatter_upd>(
        result, VulkanKernelRecipe::GENERAL_SCATTER_UPD, kNumericWithIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
    // scatter_update (deprecated; IArgs carry the op code, TAD dimensions and
    // indices): one TAD stage per 256 entries, entries grouped by target in
    // row order (VulkanGeneralPlanner::buildScatterUpdate). Its descriptor
    // admits ANY same-mode dtype, so BOOL folds on truth values in i32.
#if NOT_EXCLUDED(OP_scatter_update)
    registerEmitter<sd::ops::scatter_update>(
        result, VulkanKernelRecipe::GENERAL_SCATTER_UPDATE,
        kNumericWithBoolAndIndex, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::GENERAL_STAGES);
#endif
    // scatter_nd / scatter_nd_add / scatter_nd_sub share scatter_nd_update's
    // stages (VulkanGeneralPlanner::buildScatterNd, CUDA scatter.cu
    // scatterND): seed z (zeros, or a copy of input 0), one (target, row) key
    // per index row, a bitonic key sort, then one fold per (group, slice
    // element) summing the group's rows in ascending row order in AccT and
    // storing (Y)(seed + acc) once -- bit-identical to the CPU and CUDA paths
    // and to every replay, with no atomics. Accumulating into BOOL is rejected
    // by the planner, so the dtype masks admit numerics plus the index storage
    // class (64-bit storage still gated on caps.int64). scatter_nd's input 2
    // (the output shape) is structural: never bound or loaded.
#if NOT_EXCLUDED(OP_scatter_nd)
    registerEmitter<sd::ops::scatter_nd>(
        result, VulkanKernelRecipe::GENERAL_SCATTER_ND,
        kNumeric32WithStructuralIndex, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::GENERAL_STAGES, {},
        structuralIndexInputs(uint16_t{1} << 2));
#endif
#if NOT_EXCLUDED(OP_scatter_nd_add)
    registerEmitter<sd::ops::scatter_nd_add>(
        result, VulkanKernelRecipe::SCATTER_ND_ADD,
        kNumericWithIndex, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_scatter_nd_sub)
    registerEmitter<sd::ops::scatter_nd_sub>(
        result, VulkanKernelRecipe::SCATTER_ND_SUB,
        kNumericWithIndex, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_pad)
    registerEmitter<sd::ops::pad>(
        result, VulkanKernelRecipe::GENERAL_PAD, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_mirror_pad)
    registerEmitter<sd::ops::mirror_pad>(
        result, VulkanKernelRecipe::GENERAL_MIRROR_PAD, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_fill)
    registerEmitter<sd::ops::fill>(
        result, VulkanKernelRecipe::GENERAL_FILL, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_sequence_mask)
    registerEmitter<sd::ops::sequence_mask>(
        result, VulkanKernelRecipe::GENERAL_SEQUENCE_MASK, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_in_top_k)
    registerEmitter<sd::ops::in_top_k>(
        result, VulkanKernelRecipe::GENERAL_IN_TOP_K, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_toggle_bits)
    // CUDA toggle_bits: SD_INTEGER_TYPES (no floats, no BOOL).
    registerEmitter<sd::ops::toggle_bits>(
        result, VulkanKernelRecipe::GENERAL_TOGGLE_BITS,
        VULKAN_DTYPE_SIGNED_INT32 | VULKAN_DTYPE_UNSIGNED_INT32 | VULKAN_DTYPE_INDEX,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_unique)
    registerEmitter<sd::ops::unique>(
        result, VulkanKernelRecipe::GENERAL_UNIQUE, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_unique_with_counts)
    registerEmitter<sd::ops::unique_with_counts>(
        result, VulkanKernelRecipe::GENERAL_UNIQUE_WITH_COUNTS,
        kNumericWithBoolAndIndex, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_listdiff)
    registerEmitter<sd::ops::listdiff>(
        result, VulkanKernelRecipe::GENERAL_LISTDIFF, kNumericWithBoolAndIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_tensormmul)
    registerEmitter<sd::ops::tensormmul>(
        result, VulkanKernelRecipe::GENERAL_TENSORMMUL, kFloat,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
#if NOT_EXCLUDED(OP_xw_plus_b)
    // Integer x/w pack into the float accumulator; the output must be float
    // (the planner checks the output storage).
    registerEmitter<sd::ops::xw_plus_b>(
        result, VulkanKernelRecipe::GENERAL_XW_PLUS_B, kNumericWithIndex,
        kGeneralLayout, 0, -1, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::GENERAL_STAGES);
#endif
    // ── Integer bitwise broadcastable ops (generic/bitwise/*.cpp) ──
    // The binary elementwise lowering the legacy *_INT pairwise/broadcast
    // shift/bitwise opNums already use (VulkanOpLowerings integer recipes:
    // AndI/OrI/XOrI, ShLI, ShRSI/ShRUI by signedness, rotate by the storage
    // width); CUDA dispatches these over SD_INTEGER_TYPES.
#if NOT_EXCLUDED(OP_shift_bits)
    registerEmitter<sd::ops::shift_bits>(
        result, VulkanKernelRecipe::SHIFT_LEFT,
        VULKAN_DTYPE_SIGNED_INT32 | VULKAN_DTYPE_UNSIGNED_INT32 | VULKAN_DTYPE_INDEX,
        kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_rshift_bits)
    registerEmitter<sd::ops::rshift_bits>(
        result, VulkanKernelRecipe::SHIFT_RIGHT,
        VULKAN_DTYPE_SIGNED_INT32 | VULKAN_DTYPE_UNSIGNED_INT32 | VULKAN_DTYPE_INDEX,
        kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_cyclic_shift_bits)
    registerEmitter<sd::ops::cyclic_shift_bits>(
        result, VulkanKernelRecipe::CYCLIC_SHIFT_LEFT,
        VULKAN_DTYPE_SIGNED_INT32 | VULKAN_DTYPE_UNSIGNED_INT32 | VULKAN_DTYPE_INDEX,
        kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_cyclic_rshift_bits)
    registerEmitter<sd::ops::cyclic_rshift_bits>(
        result, VulkanKernelRecipe::CYCLIC_SHIFT_RIGHT,
        VULKAN_DTYPE_SIGNED_INT32 | VULKAN_DTYPE_UNSIGNED_INT32 | VULKAN_DTYPE_INDEX,
        kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_bitwise_and)
    registerEmitter<sd::ops::bitwise_and>(
        result, VulkanKernelRecipe::BOOLEAN_AND,
        VULKAN_DTYPE_SIGNED_INT32 | VULKAN_DTYPE_UNSIGNED_INT32 | VULKAN_DTYPE_INDEX,
        kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_bitwise_or)
    registerEmitter<sd::ops::bitwise_or>(
        result, VulkanKernelRecipe::BOOLEAN_OR,
        VULKAN_DTYPE_SIGNED_INT32 | VULKAN_DTYPE_UNSIGNED_INT32 | VULKAN_DTYPE_INDEX,
        kGeneralLayout);
#endif
#if NOT_EXCLUDED(OP_bitwise_xor)
    registerEmitter<sd::ops::bitwise_xor>(
        result, VulkanKernelRecipe::BOOLEAN_XOR,
        VULKAN_DTYPE_SIGNED_INT32 | VULKAN_DTYPE_UNSIGNED_INT32 | VULKAN_DTYPE_INDEX,
        kGeneralLayout);
#endif
    // ── Convolution / pooling / resize (VulkanLoweringContract::CONVOLUTION) ──
    // The CUDA ConvolutionUtils design (helpers/cuda/convolutions_*.cu,
    // im2col.cu, col2im.cu, image_resize.cu): convolutions are vol2col/im2col
    // into op-owned scratch composed with the shared block matmul plus a bias
    // stage, their backprops add col2vol gathers and per-channel sums, pooling
    // and resize run direct grid-stride kernels. Recorded by
    // VulkanSegmentRecorder::recordConvolutionStages (geometry from the
    // IArgs, frozen per capture) and lowered only by ConvolutionToSpirv.
    // Dtypes are the CUDA dispatch lists: convolutions SD_FLOAT_TYPES,
    // max/avg pooling SD_NUMERIC_TYPES (integer pools compute in the storage
    // integer domain like the CUDA templates), pooling backprop numeric x
    // (CUDA pooling2dBP's SD_NUMERIC_TYPES selector) with float gradients,
    // resize_bilinear numeric in / float out, resize_nearest every numeric
    // type copied bit-exactly. 8/16-bit integers ride on the 32-bit bits via
    // narrowIntegerRecipe in the recorder.
#if NOT_EXCLUDED(OP_conv1d)
    registerEmitter<sd::ops::conv1d>(
        result, VulkanKernelRecipe::CONV_CONV1D, kFloat, kStridedLayout, 3, 3,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
    registerEmitter<sd::ops::conv1d_bp>(
        result, VulkanKernelRecipe::CONV_CONV1D_BP, kFloat, kStridedLayout, 3, 3,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_conv2d)
    registerEmitter<sd::ops::conv2d>(
        result, VulkanKernelRecipe::CONV_CONV2D, kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
    registerEmitter<sd::ops::conv2d_bp>(
        result, VulkanKernelRecipe::CONV_CONV2D_BP, kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_conv3dnew)
    registerEmitter<sd::ops::conv3dnew>(
        result, VulkanKernelRecipe::CONV_CONV3D, kFloat, kStridedLayout, 5, 5,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
    registerEmitter<sd::ops::conv3dnew_bp>(
        result, VulkanKernelRecipe::CONV_CONV3D_BP, kFloat, kStridedLayout, 5, 5,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_depthwise_conv2d)
    registerEmitter<sd::ops::depthwise_conv2d>(
        result, VulkanKernelRecipe::CONV_DEPTHWISE2D, kFloat, kStridedLayout,
        4, 4, VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
    registerEmitter<sd::ops::depthwise_conv2d_bp>(
        result, VulkanKernelRecipe::CONV_DEPTHWISE2D_BP, kFloat, kStridedLayout,
        4, 4, VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_sconv2d)
    registerEmitter<sd::ops::sconv2d>(
        result, VulkanKernelRecipe::CONV_SCONV2D, kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
    registerEmitter<sd::ops::sconv2d_bp>(
        result, VulkanKernelRecipe::CONV_SCONV2D_BP, kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_deconv2d)
    registerEmitter<sd::ops::deconv2d>(
        result, VulkanKernelRecipe::CONV_DECONV2D, kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
    registerEmitter<sd::ops::deconv2d_bp>(
        result, VulkanKernelRecipe::CONV_DECONV2D_BP, kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_im2col)
    registerEmitter<sd::ops::im2col>(
        result, VulkanKernelRecipe::CONV_IM2COL, kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
    registerEmitter<sd::ops::im2col_bp>(
        result, VulkanKernelRecipe::CONV_IM2COL_BP, kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_col2im)
    registerEmitter<sd::ops::col2im>(
        result, VulkanKernelRecipe::CONV_COL2IM, kFloat, kStridedLayout, 6, 6,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_maxpool2d)
    registerEmitter<sd::ops::maxpool2d>(
        result, VulkanKernelRecipe::CONV_MAXPOOL2D, kNumericWithIndex,
        kStridedLayout, 4, 4, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::CONVOLUTION);
    registerEmitter<sd::ops::maxpool2d_bp>(
        result, VulkanKernelRecipe::CONV_MAXPOOL2D_BP, kNumericWithIndex,
        kStridedLayout, 4, 4, VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_avgpool2d)
    registerEmitter<sd::ops::avgpool2d>(
        result, VulkanKernelRecipe::CONV_AVGPOOL2D, kNumericWithIndex,
        kStridedLayout, 4, 4, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::CONVOLUTION);
    registerEmitter<sd::ops::avgpool2d_bp>(
        result, VulkanKernelRecipe::CONV_AVGPOOL2D_BP, kNumericWithIndex,
        kStridedLayout, 4, 4, VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_resize_bilinear)
    registerEmitter<sd::ops::resize_bilinear>(
        result, VulkanKernelRecipe::CONV_RESIZE_BILINEAR, kNumericWithIndex,
        kStridedLayout, 3, 4, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_resize_nearest_neighbor)
    registerEmitter<sd::ops::resize_nearest_neighbor>(
        result, VulkanKernelRecipe::CONV_RESIZE_NEAREST, kNumericWithIndex,
        kStridedLayout, 3, 4, VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::CONVOLUTION);
#endif
#if NOT_EXCLUDED(OP_cumsum)
    // Additive prefix scan. The scanned axis set (iArgs[2..], or every axis
    // when only exclusive/reverse are given) is frozen at record time; the
    // "axes as a second tensor input" variant is data-dependent and is
    // rejected by PrefixScanPolicy's validation, like top_k's tensor k.
    // cumsum's output is floating and must equal the input dtype.
    registerEmitter<sd::ops::cumsum>(
        result, VulkanKernelRecipe::CUMSUM,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_NONE,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::PREFIX_SCAN);
#endif
#if NOT_EXCLUDED(OP_einsum)
    // Explicit or implicit (NumPy-ordered) einsum equations without
    // ellipsis; the equation string is frozen into the kernel. Every input
    // and the output share one floating dtype (validated by EinsumPolicy).
    registerEmitter<sd::ops::einsum>(
        result, VulkanKernelRecipe::EINSUM,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_NONE,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::EINSUM);
#endif
#if NOT_EXCLUDED(OP_mean_sqerr_loss)
    // (predictions, weights, labels) -> weighted squared error under the
    // frozen IArg reduction mode. Weights are a single element or share the
    // labels' rank with every extent equal or 1 (validated by
    // WeightedLossPolicy); every operand shares one floating dtype.
    registerEmitter<sd::ops::mean_sqerr_loss>(
        result, VulkanKernelRecipe::MEAN_SQERR_LOSS,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_NONE,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::WEIGHTED_LOSS);
    // (predictions, weights, labels) -> (dL/dp, dL/dw, dL/dl) under the
    // frozen IArg reduction mode (meanSqErr.cpp's mean_sqerr_loss_grad).
    // Same weight-shape rule as the forward op; every operand shares one
    // floating dtype (validated by WeightedLossGradPolicy).
    registerEmitter<sd::ops::mean_sqerr_loss_grad>(
        result, VulkanKernelRecipe::MEAN_SQERR_LOSS_GRAD,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_NONE,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::WEIGHTED_LOSS_GRAD);
#endif
    // Broadcastable binary backprop: (x, y, eps) -> (dL/dx, dL/dy), eps
    // shaped like broadcast(x, y); one floating dtype across all five
    // operands (validated by BroadcastBinaryBpPolicy).
#if NOT_EXCLUDED(OP_add)
    registerEmitter<sd::ops::add_bp>(
        result, VulkanKernelRecipe::ADD_BP,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_NONE,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::BROADCAST_BINARY_BP);
#endif
#if NOT_EXCLUDED(OP_subtract)
    registerEmitter<sd::ops::subtract_bp>(
        result, VulkanKernelRecipe::SUBTRACT_BP,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_NONE,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::BROADCAST_BINARY_BP);
#endif
#if NOT_EXCLUDED(OP_multiply)
    registerEmitter<sd::ops::multiply_bp>(
        result, VulkanKernelRecipe::MULTIPLY_BP,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_NONE,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::BROADCAST_BINARY_BP);
#endif
#if NOT_EXCLUDED(OP_matmul)
    // (x, y, eps) -> (dL/dx, dL/dy) with tX/tY/tZ IArgs and the optional
    // alpha TArg frozen at record time (matmul.cpp's matmul_bp). Equal-rank
    // operands (rank >= 2) with identical batch extents only; validated by
    // MatmulBpPolicy.
    registerEmitter<sd::ops::matmul_bp>(
        result, VulkanKernelRecipe::MATMUL_BP,
         kFloat, kStridedLayout, 2, -1,
         VULKAN_EMITTER_TRAIT_NONE,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::MATMUL_BP);
#endif
    // Optimizer updaters (updaters/*.cpp). Scalar hyper-parameters come only
    // from TArgs/IArgs (the optional per-call input-array forms are rejected
    // by OptimizerUpdaterPolicy); outputs either exactly alias an input view
    // (the in-place training path) or are disjoint from every input. The
    // per-step scalar coefficients (lr, betas, bias-corrected epsilon, ...)
    // travel in the RUNTIME_PARAMS word buffer (one f32 word or a lo/hi f64
    // word pair each), repacked from the slot before every execute/replay, so
    // a new iteration never changes the kernel source or recompiles.
#if NOT_EXCLUDED(OP_sgd_updater)
    registerEmitter<sd::ops::sgd_updater>(
        result, VulkanKernelRecipe::SGD_UPDATER,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::OPTIMIZER_UPDATER);
#endif
#if NOT_EXCLUDED(OP_ada_delta_updater)
    registerEmitter<sd::ops::ada_delta_updater>(
        result, VulkanKernelRecipe::ADA_DELTA_UPDATER,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::OPTIMIZER_UPDATER);
#endif
#if NOT_EXCLUDED(OP_ada_grad_updater)
    registerEmitter<sd::ops::ada_grad_updater>(
        result, VulkanKernelRecipe::ADA_GRAD_UPDATER,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::OPTIMIZER_UPDATER);
#endif
#if NOT_EXCLUDED(OP_adam_updater)
    registerEmitter<sd::ops::adam_updater>(
        result, VulkanKernelRecipe::ADAM_UPDATER,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::OPTIMIZER_UPDATER);
#endif
#if NOT_EXCLUDED(OP_ada_max_updater)
    registerEmitter<sd::ops::ada_max_updater>(
        result, VulkanKernelRecipe::ADA_MAX_UPDATER,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::OPTIMIZER_UPDATER);
#endif
#if NOT_EXCLUDED(OP_ams_grad_updater)
    registerEmitter<sd::ops::ams_grad_updater>(
        result, VulkanKernelRecipe::AMS_GRAD_UPDATER,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::OPTIMIZER_UPDATER);
#endif
#if NOT_EXCLUDED(OP_nadam_updater)
    registerEmitter<sd::ops::nadam_updater>(
        result, VulkanKernelRecipe::NADAM_UPDATER,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::OPTIMIZER_UPDATER);
#endif
#if NOT_EXCLUDED(OP_nesterovs_updater)
    registerEmitter<sd::ops::nesterovs_updater>(
        result, VulkanKernelRecipe::NESTEROVS_UPDATER,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::OPTIMIZER_UPDATER);
#endif
#if NOT_EXCLUDED(OP_rms_prop_updater)
    registerEmitter<sd::ops::rms_prop_updater>(
        result, VulkanKernelRecipe::RMS_PROP_UPDATER,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::OPTIMIZER_UPDATER);
#endif
#if NOT_EXCLUDED(OP_adabelief_updater)
    registerEmitter<sd::ops::adabelief_updater>(
        result, VulkanKernelRecipe::ADABELIEF_UPDATER,
         kFloat, kStridedLayout, 0, -1,
         VULKAN_EMITTER_TRAIT_RUNTIME_PARAMS,
         VulkanArgumentSchema::NONE, VulkanLoweringContract::OPTIMIZER_UPDATER);
#endif
#if NOT_EXCLUDED(OP_normalize_moments)
    registerEmitter<sd::ops::normalize_moments>(
        result, VulkanKernelRecipe::NORMALIZE_MOMENTS,
        kNumeric32, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::OPTIONAL_FINITE_SCALAR);
#endif
#if NOT_EXCLUDED(OP_batchnorm)
    registerEmitter<sd::ops::batchnorm>(
        result, VulkanKernelRecipe::BATCH_NORM,
        kFloat, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER,
        VulkanArgumentSchema::EPSILON, VulkanLoweringContract::DEFAULT,
        singleArguments(
            rangedArguments(3, 5, 1, 1, 1, 1, 2, -1, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_fused_layer_norm)
    registerEmitter<sd::ops::fused_layer_norm>(
        result, VulkanKernelRecipe::LAYER_NORM,
         kFloat, kStridedLayout, 1, -1,
         VULKAN_EMITTER_TRAIT_DISPATCH_FIRST_DIM |
                  VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER,
         VulkanArgumentSchema::EPSILON, VulkanLoweringContract::LAYER_NORM);
#endif
#if NOT_EXCLUDED(OP_fused_layer_norm)
    // Parameter gradients require a cross-row reduction.  The rank-one form
    // has exactly one normalization row, so one portable Vulkan invocation
    // can write dX and dGamma without floating atomics.
    registerEmitter<sd::ops::fused_layer_norm_bp>(
        result, VulkanKernelRecipe::FUSED_LAYER_NORM_BP,
        kFloat, kStridedLayout, 1, 1,
        VULKAN_EMITTER_TRAIT_DISPATCH_SINGLE |
            VULKAN_EMITTER_TRAIT_EPSILON_PARAMETER,
        VulkanArgumentSchema::EPSILON, VulkanLoweringContract::DEFAULT,
        singleArguments(
            rangedArguments(3, 3, 2, 2, 0, 1, 0, 0, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_legacy_pull_rows)
    registerEmitter<sd::ops::legacy_pull_rows>(
        result, VulkanKernelRecipe::PULL_INDEXED_TADS,
        kNumeric32 | VULKAN_DTYPE_INDEX, kStridedLayout, 1, 2,
        VULKAN_EMITTER_TRAIT_DISPATCH_SINGLE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::INDEXED_TAD_MOVEMENT,
        singleArguments(exactArguments(2, 1, 0, 2, 0)),
        loadedOperandTypes(uint16_t{1} << 0, 0, uint16_t{1} << 1));
#endif
#if NOT_EXCLUDED(OP_legacy_shuffle)
    // NativeOps::shuffle composes the ordered swaps on the host into per-array
    // INT32 slot moves [sources..., destinations...] over [x slots...,
    // z slots...] (helpers/ShuffleSlotPlan.h). Inputs x [0,N), z [N,2N),
    // moves [2N,3N); outputs x [0,N), z [N,2N) (headers/legacy_indexing.h).
    // The general stages pack every moved slot into scratch and unpack it,
    // both grid-stride over all moved TAD elements (CUDA shuffleKernel.cu), so
    // overlapping/chained maps and the two-array swap are exact and nothing
    // runs as a single invocation.
    registerEmitter<sd::ops::legacy_shuffle>(
        result, VulkanKernelRecipe::GENERAL_SHUFFLE,
        kNumericWithBoolAndIndex, kGeneralLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::GENERAL_STAGES,
        singleArguments(rangedArguments(
            3, -1, 2, -1, 0, 0, 3, -1, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_gather)
    // Input 1 (the index vector) is marked a structural index so the generic
    // dtype prefilter in validateCatalogOp (VulkanSegmentRecorder.cpp) skips
    // the strict payload-dtype check for it and instead validates its
    // framework type role (any non-bool integer type). Without this, an
    // INT64/UINT64 index array -- SameDiff's idiomatic gather-index dtype,
    // e.g. Nd4j.createFromArray(long[]) or arange(...).castTo(INT64) -- is
    // rejected before GatherPolicy's own opIsRecordableTyped check (which
    // admits every integer id dtype CUDA accepts, INT8..UINT64, through
    // selectVulkanIndexStorage) ever runs.
    //
    // Input 0 (the table being gathered FROM) and the output are the actual
    // payload and must widen separately: kNumericWithIndex (kNumeric32 |
    // VULKAN_DTYPE_INDEX) admits an INT64/UINT64 table/output, e.g. gathering
    // specific dims out of shape_of's own INT64 shape vector during bounded
    // control materialization. GatherToSpirv's lowering (VulkanOpLowerings.cpp)
    // accepts an 8/16/32/64-bit index operand and copies the table
    // element via a plain, width-agnostic memref load/store -- validateCopyTypes
    // just requires input0's element type to equal the output's, with no width
    // restriction -- so this is a capability-safe catalog widening, not a new
    // lowering; 64-bit storage is still gated on caps.int64 by
    // selectMlirIntegerTypes<I> as for every other VULKAN_DTYPE_INDEX user.
    registerEmitter<sd::ops::gather>(
        result, VulkanKernelRecipe::GATHER,
        kNumericWithIndex, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::AXES_IARGS,
        VulkanLoweringContract::DEFAULT, VulkanArgumentContract{},
        structuralIndexInputs(uint16_t{1} << 1));
#endif
#if NOT_EXCLUDED(OP_embedding_lookup)
    // Same structural-index exemption as gather above, for the same reason:
    // input 1 is embedding_lookup's index vector.
    registerEmitter<sd::ops::embedding_lookup>(
        result, VulkanKernelRecipe::EMBEDDING_LOOKUP,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::SINGLE_IARG,
        VulkanLoweringContract::DEFAULT, VulkanArgumentContract{},
        structuralIndexInputs(uint16_t{1} << 1));
#endif
#if NOT_EXCLUDED(OP_concat)
    registerEmitter<sd::ops::concat>(
        result, VulkanKernelRecipe::CONCAT,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::AXES_IARGS);
#endif
#if NOT_EXCLUDED(OP_squeeze)
    registerEmitter<sd::ops::squeeze>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::AXES_IARGS,
        VulkanLoweringContract::LINEAR_COPY);
#endif
#if NOT_EXCLUDED(OP_expand_dims)
    registerEmitter<sd::ops::expand_dims>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::SINGLE_IARG,
        VulkanLoweringContract::LINEAR_COPY);
#endif
#if NOT_EXCLUDED(OP_stop_gradient)
    registerEmitter<sd::ops::stop_gradient>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::LINEAR_COPY);
#endif
#if NOT_EXCLUDED(OP_reshape)
    registerEmitter<sd::ops::reshape>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32WithStructuralIndex, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::LINEAR_COPY, {},
        structuralIndexInputs(uint16_t{1} << 1));
#endif
#if NOT_EXCLUDED(OP_reshape_no_copy)
    // Java INDArray.reshape() runs reshape_no_copy. It aliases when the layout
    // allows; otherwise it copies in the reshape's logical order, the same
    // schedule as reshape (order marker trailing instead of leading).
    registerEmitter<sd::ops::reshape_no_copy>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32WithStructuralIndex, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::LINEAR_COPY, {},
        structuralIndexInputs(uint16_t{1} << 1));
#endif
#if NOT_EXCLUDED(OP_linear_copy)
    // DataBuffer::memcpy(out, in, 0, 0): a raw byte copy from offset 0 of
    // each buffer, independent of either array's view, so views/strided
    // arrays and every dtype (FLOAT8 bytes included) are admitted; recorded
    // by recordGeneralOpStages as one raw-word COPY stage.
    registerEmitter<sd::ops::linear_copy>(
        result, VulkanKernelRecipe::GENERAL_LINEAR_COPY,
        kNumericWithBoolAndIndex | VULKAN_DTYPE_FLOAT8, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::GENERAL_STAGES, {},
        structuralIndexInputs(uint16_t{1} << 1));
#endif
#if NOT_EXCLUDED(OP_flatten)
    registerEmitter<sd::ops::flatten>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::SINGLE_IARG);
#endif
#if NOT_EXCLUDED(OP_broadcast_to)
    registerEmitter<sd::ops::broadcast_to>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32WithStructuralIndex, kGeneralLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, {},
        structuralIndexInputs(uint16_t{1} << 1));
#endif
#if NOT_EXCLUDED(OP_transpose)
    registerEmitter<sd::ops::transpose>(
        result, VulkanKernelRecipe::TRANSPOSE,
        kNumeric32, kStridedLayout, 2, 4,
        VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::PERMUTATION_AXES);
#endif
#if NOT_EXCLUDED(OP_permute)
    registerEmitter<sd::ops::permute>(
        result, VulkanKernelRecipe::PERMUTE,
        kNumeric32, kStridedLayout, 2, 4,
        VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::PERMUTATION_AXES);
#endif
#if NOT_EXCLUDED(OP_gather_nd)
    // Input 1 (the coordinate tensor) is a structural index like gather's: it
    // admits every integer dtype gather_nd.cu accepts (INT8..UINT64) and the
    // recorder picks its storage with selectVulkanIndexStorage (narrow ids are
    // widened in-shader, word-emulated when 8/16-bit storage is unavailable).
    registerEmitter<sd::ops::gather_nd>(
        result, VulkanKernelRecipe::GATHER_ND,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        movementArguments(2, 0, 0, 0, 1),
        structuralIndexInputs(uint16_t{1} << 1));
#endif
#if NOT_EXCLUDED(OP_tile)
    registerEmitter<sd::ops::tile>(
        result, VulkanKernelRecipe::TILE,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, movementArguments(1, 1, -1));
#endif
#if NOT_EXCLUDED(OP_repeat)
    registerEmitter<sd::ops::repeat>(
        result, VulkanKernelRecipe::REPEAT,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, movementArguments(1, 2, -1));
#endif
#if NOT_EXCLUDED(OP_reverse)
    registerEmitter<sd::ops::reverse>(
        result, VulkanKernelRecipe::REVERSE,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, movementArguments(1, 0, -1));
#endif
#if NOT_EXCLUDED(OP_roll)
    registerEmitter<sd::ops::roll>(
        result, VulkanKernelRecipe::ROLL,
        kNumericWithIndex, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        eitherArguments(
            rangedArguments(1, 1, 1, 1, 0, 0, 1, -1, 0, 0),
            rangedArguments(2, 3, 1, 1, 0, 0, 0, 0, 0, 0)),
        loadedIndexOperandTypes((uint16_t{1} << 1) | (uint16_t{1} << 2)));
#endif
#if NOT_EXCLUDED(OP_slice)
    registerEmitter<sd::ops::slice>(
        result, VulkanKernelRecipe::SLICE,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, movementArguments(1, 2, -1));
#endif
#if NOT_EXCLUDED(OP_strided_slice)
    registerEmitter<sd::ops::strided_slice>(
        result, VulkanKernelRecipe::STRIDED_SLICE,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, movementArguments(1, 8, -1));
#endif
#if NOT_EXCLUDED(OP_stack)
    registerEmitter<sd::ops::stack>(
        result, VulkanKernelRecipe::STACK,
        kNumericWithIndex, kStridedLayout, 0, -1);
#endif
#if NOT_EXCLUDED(OP_split)
    registerEmitter<sd::ops::split>(
        result, VulkanKernelRecipe::SPLIT,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::AXES_IARGS);
#endif
#if NOT_EXCLUDED(OP_split_v)
    registerEmitter<sd::ops::split_v>(
        result, VulkanKernelRecipe::COPY,
        kNumeric32WithStructuralIndex, kGeneralLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::SINGLE_IARG,
        VulkanLoweringContract::DEFAULT, {},
        structuralIndexInputs(uint16_t{1} << 1));
#endif
#if NOT_EXCLUDED(OP_unstack)
    registerEmitter<sd::ops::unstack>(
        result, VulkanKernelRecipe::UNSTACK,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::AXES_IARGS);
#endif
#if NOT_EXCLUDED(OP_matrix_band_part)
    // A general stage (buildMatrixBandPart): bound tensors are real operands,
    // loaded and checked against the matrix extents on every execution and
    // replay, with the op's REQUIRE_TRUE text raised from a status word.
    registerEmitter<sd::ops::matrix_band_part>(
        result, VulkanKernelRecipe::MATRIX_BAND_PART,
        kNumericWithIndex, kGeneralLayout, 2, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::GENERAL_STAGES,
        eitherArguments(exactArguments(1, 1, 0, 2, 0),
                        exactArguments(3, 1, 0, 0, 0)),
        withConvertedInputs({}, (1u << 1) | (1u << 2)));
#endif
#if NOT_EXCLUDED(OP_mergemax)
    registerEmitter<sd::ops::mergemax>(
        result, VulkanKernelRecipe::MERGE_MAX,
        kNumericWithBoolAndIndex, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(rangedArguments(1, -1, 1, 1, 0, 0, 0, 0, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_triu)
    registerEmitter<sd::ops::triu>(
        result, VulkanKernelRecipe::TRIU,
        kFloat, kStridedLayout, 2, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, movementArguments(1, 0, 1));
    registerEmitter<sd::ops::triu_bp>(
        result, VulkanKernelRecipe::TRIU_BP,
        kFloat, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT, movementArguments(2, 0, 1));
#endif
#if NOT_EXCLUDED(OP_win_part)
    registerEmitter<sd::ops::win_part>(
        result, VulkanKernelRecipe::WINDOW_PARTITION,
        kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::WINDOW_GEOMETRY_IARGS,
        VulkanLoweringContract::DEFAULT,
        singleArguments(exactArguments(1, 1, 0, 1, 0)));
#endif
#if NOT_EXCLUDED(OP_win_unpart)
    registerEmitter<sd::ops::win_unpart>(
        result, VulkanKernelRecipe::WINDOW_UNPARTITION,
        kFloat, kStridedLayout, 4, 4,
        VULKAN_EMITTER_TRAIT_NONE,
        VulkanArgumentSchema::WINDOW_GEOMETRY_IARGS,
        VulkanLoweringContract::DEFAULT,
        singleArguments(exactArguments(1, 1, 0, 3, 0)));
#endif

#if NOT_EXCLUDED(OP_fill_as)
    registerEmitter<sd::ops::fill_as>(
        result, VulkanKernelRecipe::FILL_AS,
        kNumeric32, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        eitherArguments(
            exactArguments(1, 1, 1, 0, 0),
            exactArguments(1, 1, 0, 1, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_zeros_as)
    registerEmitter<sd::ops::zeros_as>(
        result, VulkanKernelRecipe::ZEROS_AS,
        kNumeric32, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(exactArguments(1, 1, 0, 0, 0)));
#endif
#if NOT_EXCLUDED(OP_ones_as)
    registerEmitter<sd::ops::ones_as>(
        result, VulkanKernelRecipe::ONES_AS,
        kNumeric32, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(
            rangedArguments(1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1)));
#endif
#if NOT_EXCLUDED(OP_create)
    registerEmitter<sd::ops::create>(
        result, VulkanKernelRecipe::ZEROS_AS,
        kNumeric32WithStructuralIndex, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(
            rangedArguments(1, 1, 1, 1, 0, 0, 2, 2, 0, 1, 0, 1),
            VULKAN_ARGUMENT_VALUES_PRESENT_BARG_ZERO_TRUE),
        structuralIndexInputs(uint16_t{1}));
#endif
#if NOT_EXCLUDED(OP_shape_of)
    // SHAPE_OF is OP_TRAIT_SHAPE_ONLY_OUTPUT: VulkanSegmentRecorder bakes the
    // input's rank/shape as MLIR constants at emission time and the lowering
    // never issues a memref::LoadOp against the input (see
    // VulkanOpLowerings.cpp's SHAPE_OF branch). The input therefore needs no
    // residency/storage on the execution device; reuse the existing
    // absent-placeholder mechanism (a recorder-owned, always-local dummy
    // binding) instead of requiring the real, possibly cross-device buffer.
    // Its output is the framework's 64-bit shape/index dtype, which
    // dtypeSupport (kNumeric32) alone never admits: VULKAN_EMITTER_TRAIT_INDEX_RESULT
    // is the same generic mechanism top_k's Indices output already uses to
    // widen vulkanOutputDtypeSupport() with VULKAN_DTYPE_INDEX; without it
    // validateCatalogOp's output-dtype gate rejects every call with
    // VALIDATION(20) before Policy-specific validation is ever reached.
    registerEmitter<sd::ops::shape_of>(
        result, VulkanKernelRecipe::SHAPE_OF,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_INDEX_RESULT, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        // shape.cpp's iArg is OPTIONAL ("LONG by default"; only consulted
        // when block.numI() > 0), not mandatory. exactArguments(..., 1, 0)
        // forced exactly one iArg and rejected every default (no-iArg,
        // INT64-output) call with argumentContractMatch=0 before this
        // emitter's own validation (VulkanSegmentRecorder.cpp's
        // RECIPE::SHAPE_OF branch) was ever reached.
        singleArguments(rangedArguments(1, 1, 1, 1, 0, 0, 0, 1, 0, 0)),
        withAbsentPlaceholderInputs({}, uint16_t{1}));
#endif
#if NOT_EXCLUDED(OP_onehot)
    registerEmitter<sd::ops::onehot>(
        result, VulkanKernelRecipe::ONE_HOT,
        kNumeric32, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(
            rangedArguments(1, 1, 1, 1, 0, 2, 2, 2, 0, 0, 0, 1),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_eye)
    registerEmitter<sd::ops::eye>(
        result, VulkanKernelRecipe::EYE,
        kFloat, kStridedLayout, 2, -1,
        VULKAN_EMITTER_TRAIT_ARGUMENT_GENERATED, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(
            rangedArguments(0, 0, 1, 1, 0, 1, 1, -1, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_lin_space)
    registerEmitter<sd::ops::lin_space>(
        result, VulkanKernelRecipe::LIN_SPACE,
        kNumeric32, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_ARGUMENT_GENERATED, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        eitherArguments(
            rangedArguments(0, 0, 1, 1, 2, 2, 1, 1, 0, 1, 0, 1),
            rangedArguments(3, 3, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS),
        withConvertedInputs({}, (1u << 1) | (1u << 2)));
#endif
#if NOT_EXCLUDED(OP_range)
    registerEmitter<sd::ops::range>(
        result, VulkanKernelRecipe::RANGE,
        kNumeric32, kStridedLayout, 1, 1,
        VULKAN_EMITTER_TRAIT_ARGUMENT_GENERATED, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        eitherArguments(
            rangedArguments(0, 0, 1, 1, 0, 0, 1, 3, 0, 0, 0, 1),
            rangedArguments(0, 0, 1, 1, 1, 3, 0, 0, 0, 0, 0, 1),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS));
#endif
#if NOT_EXCLUDED(OP_rank)
    // RANK_OF: same metadata-only contract as SHAPE_OF above — the rank is
    // baked as an MLIR constant and the input buffer is never loaded. Its
    // output is also the framework's 64-bit index dtype; see
    // VULKAN_EMITTER_TRAIT_INDEX_RESULT's comment on OP_shape_of above.
    registerEmitter<sd::ops::rank>(
        result, VulkanKernelRecipe::RANK_OF,
        kNumeric32, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_INDEX_RESULT, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(exactArguments(1, 1, 0, 0, 0)),
        withAbsentPlaceholderInputs({}, uint16_t{1}));
#endif
#if NOT_EXCLUDED(OP_size)
    // SIZE_OF: same metadata-only contract as SHAPE_OF above, including the
    // 64-bit index output (see VULKAN_EMITTER_TRAIT_INDEX_RESULT's comment
    // on OP_shape_of above).
    registerEmitter<sd::ops::size>(
        result, VulkanKernelRecipe::SIZE_OF,
        kNumeric32, kStridedLayout, 0, -1,
        VULKAN_EMITTER_TRAIT_INDEX_RESULT, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(exactArguments(1, 1, 0, 0, 0)),
        withAbsentPlaceholderInputs({}, uint16_t{1}));
#endif
#if NOT_EXCLUDED(OP_size_at)
    // SIZE_AT: same metadata-only contract as SHAPE_OF above, including the
    // 64-bit index output (see VULKAN_EMITTER_TRAIT_INDEX_RESULT's comment
    // on OP_shape_of above).
    registerEmitter<sd::ops::size_at>(
        result, VulkanKernelRecipe::SIZE_AT,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_INDEX_RESULT, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(exactArguments(1, 1, 0, 1, 0)),
        withAbsentPlaceholderInputs({}, uint16_t{1}));
#endif
#if NOT_EXCLUDED(OP_min_max_datatype)
    registerEmitter<sd::ops::min_max_datatype>(
        result, VulkanKernelRecipe::MIN_MAX_DATATYPE,
        kNumeric32, kStridedLayout, 0, 0,
        VULKAN_EMITTER_TRAIT_ARGUMENT_GENERATED, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::DEFAULT,
        singleArguments(exactArguments(0, 1, 0, 2, 0)));
#endif

#if NOT_EXCLUDED(OP_reduce_sum)
    registerEmitter<sd::ops::reduce_sum>(
        result, VulkanKernelRecipe::REDUCE_SUM,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
#endif
#if NOT_EXCLUDED(OP_reduce_mean)
    registerEmitter<sd::ops::reduce_mean>(
        result, VulkanKernelRecipe::REDUCE_SUM,
        kFloat, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_MEAN_FINALIZE |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
#endif
#if NOT_EXCLUDED(OP_mean_square)
    registerEmitter<sd::ops::mean_square>(
        result, VulkanKernelRecipe::REDUCE_SUM,
        kFloat, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_IMPLICIT_LAST_AXIS |
            VULKAN_EMITTER_TRAIT_SQUARE_INPUT |
            VULKAN_EMITTER_TRAIT_MEAN_FINALIZE);
#endif
#if NOT_EXCLUDED(OP_reduce_norm1)
    registerEmitter<sd::ops::reduce_norm1>(
        result, VulkanKernelRecipe::REDUCE_SUM,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
#endif
#if NOT_EXCLUDED(OP_reduce_norm2)
    registerEmitter<sd::ops::reduce_norm2>(
        result, VulkanKernelRecipe::REDUCE_SUM,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_SQUARE_INPUT |
            VULKAN_EMITTER_TRAIT_SQRT_FINALIZE |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
#endif
#if NOT_EXCLUDED(OP_reduce_norm_max)
    registerEmitter<sd::ops::reduce_norm_max>(
        result, VulkanKernelRecipe::REDUCE_MAX,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
#endif
#if NOT_EXCLUDED(OP_reduce_sqnorm)
    registerEmitter<sd::ops::reduce_sqnorm>(
        result, VulkanKernelRecipe::REDUCE_SUM,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_SQUARE_INPUT |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
#endif
#if NOT_EXCLUDED(OP_reduce_logsumexp)
    registerEmitter<sd::ops::reduce_logsumexp>(
        result, VulkanKernelRecipe::REDUCE_LOGSUMEXP,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_UNREAD_BOOLEAN_ARGUMENTS,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
#endif
#if NOT_EXCLUDED(OP_reduce_variance)
    registerEmitter<sd::ops::reduce_variance>(
        result, VulkanKernelRecipe::REDUCE_VARIANCE,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_BIAS_CORRECTION_ARGUMENT |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::STATISTICAL_REDUCTION);
#endif
#if NOT_EXCLUDED(OP_reduce_stdev)
    registerEmitter<sd::ops::reduce_stdev>(
        result, VulkanKernelRecipe::REDUCE_STDEV,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_BIAS_CORRECTION_ARGUMENT |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::STATISTICAL_REDUCTION);
#endif
#if NOT_EXCLUDED(OP_reduce_max)
    registerEmitter<sd::ops::reduce_max>(
        result, VulkanKernelRecipe::REDUCE_MAX,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
#endif
#if NOT_EXCLUDED(OP_reduce_min)
    registerEmitter<sd::ops::reduce_min>(
        result, VulkanKernelRecipe::REDUCE_MIN,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
#endif
#if NOT_EXCLUDED(OP_reduce_prod)
    registerEmitter<sd::ops::reduce_prod>(
        result, VulkanKernelRecipe::REDUCE_PRODUCT,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
#endif
#if NOT_EXCLUDED(OP_argmax)
    registerEmitter<sd::ops::argmax>(
        result, VulkanKernelRecipe::REDUCE_MAX,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_INDEX_RESULT |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::INDEX_REDUCTION);
#endif
#if NOT_EXCLUDED(OP_argmin)
    registerEmitter<sd::ops::argmin>(
        result, VulkanKernelRecipe::REDUCE_MIN,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_INDEX_RESULT |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::INDEX_REDUCTION);
#endif
#if NOT_EXCLUDED(OP_argamax)
    registerEmitter<sd::ops::argamax>(
        result, VulkanKernelRecipe::REDUCE_MAX,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_INDEX_RESULT |
            VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::INDEX_REDUCTION);
#endif
#if NOT_EXCLUDED(OP_argamin)
    registerEmitter<sd::ops::argamin>(
        result, VulkanKernelRecipe::REDUCE_MIN,
        kNumeric32, kStridedLayout, 1, -1,
        VULKAN_EMITTER_TRAIT_INDEX_RESULT |
            VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT |
            VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS,
        VulkanArgumentSchema::INDEX_REDUCTION);
#endif

    return result;
  }();
  return catalog;
}

const LegacyEmitterCatalogData& buildLegacyCatalog() {
  static const LegacyEmitterCatalogData catalog = [] {
    LegacyEmitterCatalogData result;

    registerLegacyEmitter<sd::ops::LegacyTransformSameOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_SAME,
        static_cast<int>(sd::transform::Abs),
        VulkanKernelRecipe::ABS, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyTransformSameOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_SAME,
        static_cast<int>(sd::transform::Neg),
        VulkanKernelRecipe::NEGATE, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyTransformSameOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_SAME,
        static_cast<int>(sd::transform::Cube),
        VulkanKernelRecipe::CUBE, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyTransformStrictOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_STRICT,
        static_cast<int>(sd::transform::Sigmoid),
        VulkanKernelRecipe::SIGMOID, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyTransformStrictOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_STRICT,
        static_cast<int>(sd::transform::SoftPlus),
        VulkanKernelRecipe::SOFTPLUS, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyTransformStrictOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_STRICT,
        static_cast<int>(sd::transform::Rint),
        VulkanKernelRecipe::RINT, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyTransformStrictOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_STRICT,
        static_cast<int>(sd::transform::Tanh),
        VulkanKernelRecipe::TANH, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyTransformStrictOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_STRICT,
        static_cast<int>(sd::transform::Swish),
        VulkanKernelRecipe::SILU, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyTransformStrictOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_STRICT,
        static_cast<int>(sd::transform::GELU),
        VulkanKernelRecipe::FAST_GELU, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyTransformStrictOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_STRICT,
        static_cast<int>(sd::transform::PreciseGELU),
        VulkanKernelRecipe::GELU, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyTransformFloatOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_FLOAT,
        static_cast<int>(sd::transform::Sqrt),
        VulkanKernelRecipe::SQRT, kFloat, kGeneralLayout,
        0, -1, VULKAN_EMITTER_TRAIT_FLOAT_RESULT);
    registerLegacyEmitter<sd::ops::LegacyTransformAnyOp>(
        result, VulkanLegacyOpFamily::TRANSFORM_ANY,
        static_cast<int>(sd::transform::Assign),
        // LINEAR_COPY requires equal source and destination dtypes, so BOOL
        // is an exact element copy, never a numeric-to-bool cast.
        VulkanKernelRecipe::ASSIGN, kNumericWithIndex | VULKAN_DTYPE_BOOL,
        kGeneralLayout,
        0, -1, VULKAN_EMITTER_TRAIT_NONE, VulkanArgumentSchema::NONE,
        VulkanLoweringContract::LINEAR_COPY);

    registerLegacyEmitter<sd::ops::LegacyRandomOp>(
        result, VulkanLegacyOpFamily::RANDOM,
        static_cast<int>(sd::random::UniformDistribution),
        VulkanKernelRecipe::UNIFORM_RANDOM, kFloat, kStridedLayout,
        0, -1, VULKAN_EMITTER_TRAIT_RANDOM_STATE,
        VulkanArgumentSchema::NONE, VulkanLoweringContract::DEFAULT,
        singleArguments(
            exactArguments(0, 1, 2, 0, 0),
            VULKAN_ARGUMENT_VALUES_FINITE_TARGS |
                VULKAN_ARGUMENT_VALUES_ORDERED_TARG_PAIR));

    auto registerPairwiseArithmetic = [&](int opNum,
                                          VulkanKernelRecipe recipe,
                                          uint32_t dtypes) {
      registerLegacyEmitter<sd::ops::LegacyPairwiseTransformOp>(
          result, VulkanLegacyOpFamily::PAIRWISE, opNum, recipe, dtypes,
          kGeneralLayout);
    };
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::Add),
                               VulkanKernelRecipe::ADD, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::Subtract),
                               VulkanKernelRecipe::SUBTRACT, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::Multiply),
                               VulkanKernelRecipe::MULTIPLY, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::Divide),
                               VulkanKernelRecipe::DIVIDE, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::ReverseDivide),
                               VulkanKernelRecipe::REVERSE_DIVIDE, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::ReverseSubtract),
                               VulkanKernelRecipe::REVERSE_SUBTRACT, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::MaxPairwise),
                               VulkanKernelRecipe::MAXIMUM, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::MinPairwise),
                               VulkanKernelRecipe::MINIMUM, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::Remainder),
                               VulkanKernelRecipe::MOD, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::FMod),
                               VulkanKernelRecipe::MOD, kFloat);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::Atan2),
                               VulkanKernelRecipe::ATAN2, kFloat);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::FloorDiv),
                               VulkanKernelRecipe::FLOOR_DIVIDE, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::FloorMod),
                               VulkanKernelRecipe::FLOOR_MOD, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::SquaredSubtract),
                               VulkanKernelRecipe::SQUARED_SUBTRACT, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::ReverseMod),
                               VulkanKernelRecipe::MOD, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::Mod),
                               VulkanKernelRecipe::MOD, kNumeric32);
    registerPairwiseArithmetic(static_cast<int>(sd::pairwise::DivideNoNan),
                               VulkanKernelRecipe::DIVIDE, kNumeric32);

    auto registerBroadcastArithmetic = [&](int opNum,
                                           VulkanKernelRecipe recipe,
                                           uint32_t dtypes) {
      registerLegacyEmitter<sd::ops::LegacyBroadcastOp>(
          result, VulkanLegacyOpFamily::BROADCAST, opNum, recipe, dtypes,
          kGeneralLayout);
    };
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::Add),
                                VulkanKernelRecipe::ADD, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::Subtract),
                                VulkanKernelRecipe::SUBTRACT, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::Multiply),
                                VulkanKernelRecipe::MULTIPLY, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::Divide),
                                VulkanKernelRecipe::DIVIDE, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::ReverseDivide),
                                VulkanKernelRecipe::REVERSE_DIVIDE, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::ReverseSubtract),
                                VulkanKernelRecipe::REVERSE_SUBTRACT, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::Pow),
                                VulkanKernelRecipe::POWER, kFloat);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::MinPairwise),
                                VulkanKernelRecipe::MINIMUM, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::MaxPairwise),
                                VulkanKernelRecipe::MAXIMUM, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::SquaredSubtract),
                                VulkanKernelRecipe::SQUARED_SUBTRACT, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::FloorMod),
                                VulkanKernelRecipe::FLOOR_MOD, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::FloorDiv),
                                VulkanKernelRecipe::FLOOR_DIVIDE, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::ReverseMod),
                                VulkanKernelRecipe::REVERSE_MOD, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::Mod),
                                VulkanKernelRecipe::MOD, kNumeric32);
    registerBroadcastArithmetic(static_cast<int>(sd::broadcast::Atan2),
                                VulkanKernelRecipe::ATAN2, kFloat);

    auto registerPairwiseComparison = [&](int opNum,
                                          VulkanKernelRecipe recipe) {
      registerLegacyEmitter<sd::ops::LegacyPairwiseTransformBoolOp>(
          result, VulkanLegacyOpFamily::PAIRWISE_BOOL, opNum, recipe,
          kNumeric32WithBool, kGeneralLayout);
    };
    registerPairwiseComparison(static_cast<int>(sd::pairwise::EqualTo),
                               VulkanKernelRecipe::EQUAL);
    registerPairwiseComparison(static_cast<int>(sd::pairwise::GreaterThan),
                               VulkanKernelRecipe::GREATER);
    registerPairwiseComparison(static_cast<int>(sd::pairwise::LessThan),
                               VulkanKernelRecipe::LESS);
    registerPairwiseComparison(static_cast<int>(sd::pairwise::GreaterThanOrEqual),
                               VulkanKernelRecipe::GREATER_EQUAL);
    registerPairwiseComparison(static_cast<int>(sd::pairwise::NotEqualTo),
                               VulkanKernelRecipe::NOT_EQUAL);
    registerPairwiseComparison(static_cast<int>(sd::pairwise::LessThanOrEqual),
                               VulkanKernelRecipe::LESS_EQUAL);

    auto registerBroadcastComparison = [&](int opNum,
                                           VulkanKernelRecipe recipe) {
      registerLegacyEmitter<sd::ops::LegacyBroadcastBoolOp>(
          result, VulkanLegacyOpFamily::BROADCAST_BOOL, opNum, recipe,
          kNumeric32WithBool, kGeneralLayout);
    };
    registerBroadcastComparison(static_cast<int>(sd::broadcast::EqualTo),
                                VulkanKernelRecipe::EQUAL);
    registerBroadcastComparison(static_cast<int>(sd::broadcast::GreaterThan),
                                VulkanKernelRecipe::GREATER);
    registerBroadcastComparison(static_cast<int>(sd::broadcast::LessThan),
                                VulkanKernelRecipe::LESS);
    registerBroadcastComparison(static_cast<int>(sd::broadcast::GreaterThanOrEqual),
                                VulkanKernelRecipe::GREATER_EQUAL);
    registerBroadcastComparison(static_cast<int>(sd::broadcast::NotEqualTo),
                                VulkanKernelRecipe::NOT_EQUAL);
    registerBroadcastComparison(static_cast<int>(sd::broadcast::LessThanOrEqual),
                                VulkanKernelRecipe::LESS_EQUAL);

    auto registerScalarComparison = [&](int opNum,
                                        VulkanKernelRecipe recipe) {
      registerLegacyEmitter<sd::ops::LegacyScalarBoolOp>(
          result, VulkanLegacyOpFamily::SCALAR_BOOL, opNum, recipe, kNumeric32WithBool,
          kGeneralLayout);
    };
    registerScalarComparison(static_cast<int>(sd::scalar::EqualTo),
                             VulkanKernelRecipe::EQUAL);
    registerScalarComparison(static_cast<int>(sd::scalar::GreaterThan),
                             VulkanKernelRecipe::GREATER);
    registerScalarComparison(static_cast<int>(sd::scalar::LessThan),
                             VulkanKernelRecipe::LESS);
    registerScalarComparison(static_cast<int>(sd::scalar::GreaterThanOrEqual),
                             VulkanKernelRecipe::GREATER_EQUAL);
    registerScalarComparison(static_cast<int>(sd::scalar::NotEqualTo),
                             VulkanKernelRecipe::NOT_EQUAL);
    registerScalarComparison(static_cast<int>(sd::scalar::LessThanOrEqual),
                             VulkanKernelRecipe::LESS_EQUAL);

    // kNumericWithIndex: bounded-control materialization uses legacy scalar
    // add (slot "add_scalar") for genuine INT64 index/count arithmetic (e.g.
    // incrementing a shape_of-derived INT64 value). This is the registration
    // actually consulted for a legacy SCALAR-family dispatch (opNum lookup,
    // not the declarative sd::ops::add entry above, which only serves the
    // non-legacy dispatch path) - see the "op 'Add' (hash=0 legacyType=5
    // opNum=0)" diagnostic, whose recipe/family match this entry. Same
    // capability-safe widening rationale as the declarative registration:
    // width-agnostic arith::AddIOp, gated on caps.int64.
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::Add),
        VulkanKernelRecipe::ADD, kNumericWithIndex, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::Multiply),
        VulkanKernelRecipe::MULTIPLY, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::LeakyRELU),
        VulkanKernelRecipe::LEAKY_RELU, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::RELU),
        VulkanKernelRecipe::RELU, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::Subtract),
        VulkanKernelRecipe::SUBTRACT, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::Divide),
        VulkanKernelRecipe::DIVIDE, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::ReverseDivide),
        VulkanKernelRecipe::REVERSE_DIVIDE, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::ReverseSubtract),
        VulkanKernelRecipe::REVERSE_SUBTRACT, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::MaxPairwise),
        VulkanKernelRecipe::MAXIMUM, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::MinPairwise),
        VulkanKernelRecipe::MINIMUM, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::Mod),
        VulkanKernelRecipe::MOD, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::ReverseMod),
        VulkanKernelRecipe::REVERSE_MOD, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::Remainder),
        VulkanKernelRecipe::MOD, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::FMod),
        VulkanKernelRecipe::FMOD, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::TruncateDiv),
        VulkanKernelRecipe::TRUNCATE_DIV, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::FloorDiv),
        VulkanKernelRecipe::FLOOR_DIVIDE, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::FloorMod),
        VulkanKernelRecipe::FLOOR_MOD, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::SquaredSubtract),
        VulkanKernelRecipe::SQUARED_SUBTRACT, kNumeric32, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::Atan2),
        VulkanKernelRecipe::ATAN2, kFloat, kGeneralLayout);
    registerLegacyEmitter<sd::ops::LegacyScalarOp>(
        result, VulkanLegacyOpFamily::SCALAR,
        static_cast<int>(sd::scalar::Pow),
        VulkanKernelRecipe::POWER, kFloat, kGeneralLayout);

    constexpr uint32_t reductionParameters =
        VULKAN_EMITTER_TRAIT_BOOLEAN_PARAMETERS |
        VULKAN_EMITTER_TRAIT_TAD_REDUCTION_PERMUTATION;
    // REDUCE_SAME keeps the input dtype as both AccT and output (ops.h
    // InterType == X), so INT64/UINT64 inputs reduce in i64. They are
    // admitted alongside kNumeric32 because ND4J's count/compare idiom
    // (eq(...)/lt(...).castTo(LONG).sumNumber(), e.g. equalsWithEps) sums
    // LONG arrays. selectMlirIntegerTypes binds i64 storage only when the
    // device exposes shaderInt64, and ReduceNDToSpirv accumulates i32 and
    // i64 integer storage at its own width.
    registerLegacyEmitter<sd::ops::LegacyReduceSameOp>(
        result, VulkanLegacyOpFamily::REDUCE_SAME,
        static_cast<int>(sd::reduce::Sum),
        VulkanKernelRecipe::REDUCE_SUM, kNumericWithIndex, kStridedLayout,
        1, -1, reductionParameters,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceSameOp>(
        result, VulkanLegacyOpFamily::REDUCE_SAME,
        static_cast<int>(sd::reduce::ASum),
        VulkanKernelRecipe::REDUCE_SUM, kNumericWithIndex, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceSameOp>(
        result, VulkanLegacyOpFamily::REDUCE_SAME,
        static_cast<int>(sd::reduce::Max),
        VulkanKernelRecipe::REDUCE_MAX, kNumericWithIndex, kStridedLayout,
        1, -1, reductionParameters,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceSameOp>(
        result, VulkanLegacyOpFamily::REDUCE_SAME,
        static_cast<int>(sd::reduce::AMax),
        VulkanKernelRecipe::REDUCE_MAX, kNumericWithIndex, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceSameOp>(
        result, VulkanLegacyOpFamily::REDUCE_SAME,
        static_cast<int>(sd::reduce::Min),
        VulkanKernelRecipe::REDUCE_MIN, kNumericWithIndex, kStridedLayout,
        1, -1, reductionParameters,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceSameOp>(
        result, VulkanLegacyOpFamily::REDUCE_SAME,
        static_cast<int>(sd::reduce::AMin),
        VulkanKernelRecipe::REDUCE_MIN, kNumericWithIndex, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceSameOp>(
        result, VulkanLegacyOpFamily::REDUCE_SAME,
        static_cast<int>(sd::reduce::Prod),
        VulkanKernelRecipe::REDUCE_PRODUCT, kNumericWithIndex, kStridedLayout,
        1, -1, reductionParameters,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceFloatOp>(
        result, VulkanLegacyOpFamily::REDUCE_FLOAT,
        static_cast<int>(sd::reduce::Mean),
        VulkanKernelRecipe::REDUCE_SUM, kFloat, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_MEAN_FINALIZE,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceFloatOp>(
        result, VulkanLegacyOpFamily::REDUCE_FLOAT,
        static_cast<int>(sd::reduce::AMean),
        VulkanKernelRecipe::REDUCE_SUM, kNumeric32, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT |
            VULKAN_EMITTER_TRAIT_MEAN_FINALIZE,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceFloatOp>(
        result, VulkanLegacyOpFamily::REDUCE_FLOAT,
        static_cast<int>(sd::reduce::Norm1),
        VulkanKernelRecipe::REDUCE_SUM, kNumeric32, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceFloatOp>(
        result, VulkanLegacyOpFamily::REDUCE_FLOAT,
        static_cast<int>(sd::reduce::Norm2),
        VulkanKernelRecipe::REDUCE_SUM, kNumeric32, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_SQUARE_INPUT |
            VULKAN_EMITTER_TRAIT_SQRT_FINALIZE,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceFloatOp>(
        result, VulkanLegacyOpFamily::REDUCE_FLOAT,
        static_cast<int>(sd::reduce::NormMax),
        VulkanKernelRecipe::REDUCE_MAX, kNumeric32, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceFloatOp>(
        result, VulkanLegacyOpFamily::REDUCE_FLOAT,
        static_cast<int>(sd::reduce::NormP),
        VulkanKernelRecipe::REDUCE_SUM, kNumeric32, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_ABSOLUTE_INPUT |
            VULKAN_EMITTER_TRAIT_P_NORM,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceFloatOp>(
        result, VulkanLegacyOpFamily::REDUCE_FLOAT,
        static_cast<int>(sd::reduce::NormFrobenius),
        VulkanKernelRecipe::REDUCE_SUM, kNumeric32, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_SQUARE_INPUT |
            VULKAN_EMITTER_TRAIT_SQRT_FINALIZE,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);
    registerLegacyEmitter<sd::ops::LegacyReduceFloatOp>(
        result, VulkanLegacyOpFamily::REDUCE_FLOAT,
        static_cast<int>(sd::reduce::SquaredNorm),
        VulkanKernelRecipe::REDUCE_SUM, kNumeric32, kStridedLayout,
        1, -1,
        reductionParameters | VULKAN_EMITTER_TRAIT_FLOAT_RESULT |
            VULKAN_EMITTER_TRAIT_SQUARE_INPUT,
        VulkanArgumentSchema::REDUCTION_KEEPDIMS);

    // Every canonical legacy identity gets a typed descriptor, even when no
    // specialized recipe has been added yet.  The identity remains explicit in
    // the catalog and the lowerer selects its semantics from the same family/op
    // number, so unsupported operations fail at the device contract boundary
    // instead of silently falling back to a host implementation.
    //
    // The copy identities (CopyPws/Copy2: z = y) carry no arithmetic, and
    // ElementwiseBinaryToSpirv's ASSIGN equation forwards the loaded operand at
    // the selected integer width, so they admit INT64/UINT64 like the
    // TRANSFORM_ANY Assign descriptor (e.g. Nd4j.zeros(LONG).assign(3L)).
    // Integer arithmetic keeps its explicit per-op dtype contract above.
    const auto copyIdentityDtypes = [](VulkanLegacyOpFamily family, int opNum) {
      const bool copy =
          (family == VulkanLegacyOpFamily::SCALAR &&
           opNum == static_cast<int>(sd::scalar::CopyPws)) ||
          (family == VulkanLegacyOpFamily::PAIRWISE &&
           (opNum == static_cast<int>(sd::pairwise::CopyPws) ||
            opNum == static_cast<int>(sd::pairwise::Copy2))) ||
          (family == VulkanLegacyOpFamily::BROADCAST &&
           opNum == static_cast<int>(sd::broadcast::CopyPws));
      // CompareAndSet/CompareAndReplace select between the loaded operands;
      // their integer condition is width-generic (emitCompareAndSetCondition),
      // so INT64/UINT64 ride the same i64 AccT as the copies.
      const bool compareAndSet =
          (family == VulkanLegacyOpFamily::SCALAR &&
           opNum == static_cast<int>(sd::scalar::CompareAndSet)) ||
          (family == VulkanLegacyOpFamily::PAIRWISE &&
           (opNum == static_cast<int>(sd::pairwise::CompareAndSet) ||
            opNum == static_cast<int>(sd::pairwise::CompareAndReplace)));
      return copy || compareAndSet ? kNumericWithIndex : kNumeric32;
    };
    for (const auto& entry : VulkanLegacyOpCatalog::entries()) {
      switch (entry.family()) {
        case VulkanLegacyOpFamily::BROADCAST:
          registerLegacyEmitterIfMissing<sd::ops::LegacyBroadcastOp>(
              result, entry.family(), entry.opNum(),
              copyIdentityDtypes(entry.family(), entry.opNum()), kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::BROADCAST_BOOL:
          registerLegacyEmitterIfMissing<sd::ops::LegacyBroadcastBoolOp>(
              result, entry.family(), entry.opNum(), kNumeric32WithBool, kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::BROADCAST_INT:
          registerLegacyEmitterIfMissing<sd::ops::LegacyBroadcastOp>(
              result, entry.family(), entry.opNum(), kNumeric32, kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::PAIRWISE:
          registerLegacyEmitterIfMissing<sd::ops::LegacyPairwiseTransformOp>(
              result, entry.family(), entry.opNum(),
              copyIdentityDtypes(entry.family(), entry.opNum()), kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::PAIRWISE_BOOL:
          registerLegacyEmitterIfMissing<sd::ops::LegacyPairwiseTransformBoolOp>(
              result, entry.family(), entry.opNum(), kNumeric32WithBool, kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::PAIRWISE_INT:
          registerLegacyEmitterIfMissing<sd::ops::LegacyPairwiseTransformOp>(
              result, entry.family(), entry.opNum(), kNumeric32, kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::SCALAR:
          registerLegacyEmitterIfMissing<sd::ops::LegacyScalarOp>(
              result, entry.family(), entry.opNum(),
              copyIdentityDtypes(entry.family(), entry.opNum()), kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::SCALAR_BOOL:
          registerLegacyEmitterIfMissing<sd::ops::LegacyScalarBoolOp>(
              result, entry.family(), entry.opNum(), kNumeric32WithBool, kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::SCALAR_INT:
          registerLegacyEmitterIfMissing<sd::ops::LegacyScalarOp>(
              result, entry.family(), entry.opNum(), kNumeric32, kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::TRANSFORM_SAME:
          registerLegacyEmitterIfMissing<sd::ops::LegacyTransformSameOp>(
              result, entry.family(), entry.opNum(), kNumeric32, kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::TRANSFORM_STRICT:
          registerLegacyEmitterIfMissing<sd::ops::LegacyTransformStrictOp>(
              result, entry.family(), entry.opNum(), kNumeric32, kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::TRANSFORM_FLOAT:
          registerLegacyEmitterIfMissing<sd::ops::LegacyTransformFloatOp>(
              result, entry.family(), entry.opNum(), kFloat, kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::TRANSFORM_BOOL:
          registerLegacyEmitterIfMissing<sd::ops::LegacyTransformBoolOp>(
              result, entry.family(), entry.opNum(), kNumeric32WithBool, kGeneralLayout,
              VULKAN_EMITTER_TRAIT_BOOLEAN_RESULT);
          break;
        case VulkanLegacyOpFamily::TRANSFORM_ANY:
          registerLegacyEmitterIfMissing<sd::ops::LegacyTransformAnyOp>(
              result, entry.family(), entry.opNum(), kNumericWithIndex, kGeneralLayout);
          break;
        case VulkanLegacyOpFamily::REDUCE_SAME:
          registerLegacyEmitterIfMissing<sd::ops::LegacyReduceSameOp>(
              result, entry.family(), entry.opNum(), kNumeric32, kStridedLayout);
          break;
        case VulkanLegacyOpFamily::REDUCE_FLOAT:
          registerLegacyEmitterIfMissing<sd::ops::LegacyReduceFloatOp>(
              result, entry.family(), entry.opNum(), kFloat, kStridedLayout);
          break;
        case VulkanLegacyOpFamily::REDUCE_BOOL:
          registerLegacyEmitterIfMissing<sd::ops::LegacyReduceBoolOp>(
              result, entry.family(), entry.opNum(), kNumeric32WithBool, kStridedLayout);
          break;
        case VulkanLegacyOpFamily::REDUCE_LONG:
          registerLegacyEmitterIfMissing<sd::ops::LegacyReduceLongOp>(
              result, entry.family(), entry.opNum(), kNumeric32, kStridedLayout);
          break;
        case VulkanLegacyOpFamily::REDUCE3:
          registerLegacyEmitterIfMissing<sd::ops::LegacyReduce3Op>(
              result, entry.family(), entry.opNum(), kNumeric32, kStridedLayout);
          break;
        case VulkanLegacyOpFamily::INDEX_REDUCE:
          registerLegacyEmitterIfMissing<sd::ops::LegacyIndexReduceOp>(
              result, entry.family(), entry.opNum(), kNumeric32, kStridedLayout);
          break;
        case VulkanLegacyOpFamily::SUMMARY_STATS:
          registerLegacyEmitterIfMissing<sd::ops::LegacyStatsOp>(
              result, entry.family(), entry.opNum(), kFloat, kStridedLayout);
          break;
        case VulkanLegacyOpFamily::RANDOM:
          registerLegacyEmitterIfMissing<sd::ops::LegacyRandomOp>(
              result, entry.family(), entry.opNum(), kFloat, kStridedLayout);
          break;
      }
    }

    return result;
  }();
  return catalog;
}

const std::unordered_map<sd::LongType, size_t>& catalogIndex() {
  static const std::unordered_map<sd::LongType, size_t> index = [] {
    std::unordered_map<sd::LongType, size_t> result;
    const auto& catalog = buildCatalog();
    result.reserve(catalog.size());
    for (size_t i = 0; i < catalog.size(); ++i) {
      const auto inserted = result.emplace(catalog[i].descriptorHash, i);
      if (!inserted.second) {
        throw std::logic_error(
            "duplicate canonical descriptor hash in Vulkan emitter catalog");
      }
    }
    return result;
  }();
  return index;
}

}  // namespace

VulkanKernelFamily vulkanKernelFamily(
    const VulkanKernelEmitterInfo& emitter) {
  const uint32_t traits = emitter.traits;
  auto hasAny = [&](uint32_t mask) { return (traits & mask) != 0; };
  if (emitter.loweringContract == VulkanLoweringContract::TRIANGULAR_SOLVE) {
    return VulkanKernelFamily::TRIANGULAR_SOLVE;
  }
  // Training backward/updater contracts. subtract_bp carries no addTraits
  // bits and the updaters carry only OP_TRAIT_FULLY_WRITING, so the trait
  // ladder below would throw; add_bp/multiply_bp/matmul_bp would otherwise
  // resolve to elementwise/matmul families whose generic consumers expect a
  // single forward output. Each of these lowerings dispatches purely on its
  // loweringContract + recipe; REDUCTION is the same inert family TOP_K and
  // EINSUM use (no nd4j.nd_reduce attribute is ever set on their carriers,
  // and reductionCallbacksFor has no callbacks for these recipes).
  if (emitter.loweringContract == VulkanLoweringContract::BROADCAST_BINARY_BP ||
      emitter.loweringContract == VulkanLoweringContract::MATMUL_BP ||
      emitter.loweringContract == VulkanLoweringContract::WEIGHTED_LOSS_GRAD ||
      emitter.loweringContract == VulkanLoweringContract::OPTIMIZER_UPDATER) {
    return VulkanKernelFamily::REDUCTION;
  }
  // top_k.cpp's DECLARE_TYPES carries only OP_TRAIT_FULLY_WRITING |
  // OP_TRAIT_DATA_DEPENDENT -- neither maps to any family below, and this
  // function throws for an unroutable descriptor. Route purely on the
  // Vulkan-internal loweringContract, the same way TRIANGULAR_SOLVE does
  // above, rather than editing the shared native op's trait declaration.
  // REDUCTION is a safe, inert choice: the only two places that act on
  // family == REDUCTION without going through the loweringContract switch
  // first (VulkanOpLowerings.cpp's ReduceNDToSpirv) fails gracefully for
  // an unrecognized VulkanKernelRecipe::TOP_K (the nd4j.nd_reduce attribute
  // guard, which top_k's emitter never sets), so it never claims this op.
  if (emitter.loweringContract == VulkanLoweringContract::TOP_K) {
    return VulkanKernelFamily::REDUCTION;
  }
  // einsum.cpp carries the same two unroutable traits as top_k; it is a
  // contraction (sum of products), routed the same inert way. cumsum's
  // OP_TRAIT_REDUCTION already reaches REDUCTION below.
  if (emitter.loweringContract == VulkanLoweringContract::EINSUM) {
    return VulkanKernelFamily::REDUCTION;
  }
  // The four token-sampler ops (sampling_penalties, typical_p_filter,
  // xtc_filter, token_sample) carry addTraits bits that mostly don't map to
  // any family below: typical_p_filter/xtc_filter/token_sample set only
  // OP_TRAIT_DATA_DEPENDENT/OP_TRAIT_FULLY_WRITING (token_sample: just
  // OP_TRAIT_FULLY_WRITING), none of which any hasAny() branch recognizes,
  // so without this early escape all three fall through to the throw below
  // the very first time the Vulkan kernel catalog is built. (sampling_
  // penalties happens to also carry OP_TRAIT_BINARY_ELEMENTWISE and would
  // otherwise resolve to ELEMENTWISE_BINARY instead -- routing it here too
  // keeps all four members of the shared TOKEN_SAMPLER contract uniform,
  // which is harmless since TokenSamplerToSpirv dispatches purely on
  // loweringContract/recipe, never on family.) REDUCTION is the same inert
  // choice TOP_K/EINSUM use above: one real Vulkan invocation scans its row
  // sequentially, same shape as a reduction, and no reduction-specific
  // consumer (ReduceNDToSpirv) claims it because it gates on the
  // nd4j.nd_reduce attribute, which TokenSamplerPolicy's
  // emit branch never sets.
  if (emitter.loweringContract == VulkanLoweringContract::TOKEN_SAMPLER) {
    return VulkanKernelFamily::REDUCTION;
  }
  // legacy_sort*: DATA_MOVEMENT|FULLY_WRITING|DATA_DEPENDENT would resolve
  // to DATA_MOVEMENT below, which DataMovementToSpirv (and every
  // DATA_MOVEMENT schedule predicate) claims by family. Route it the same
  // inert way as TOKEN_SAMPLER: the SORT contract is recorded by
  // recordLegacySortStages and lowered only by LegacySortToSpirv (gated on
  // nd4j.legacy_sort), and no reduction consumer claims a generic without
  // nd4j.nd_reduce or without reduction callbacks for its recipe.
  if (emitter.loweringContract == VulkanLoweringContract::SORT) {
    return VulkanKernelFamily::REDUCTION;
  }
  // GENERAL_STAGES (Where, pad, fill, layer_norm_bp, tensormmul, ...): the
  // same inert routing as SORT. recordGeneralOpStages records the stages and
  // only GeneralOpToSpirv (gated on nd4j.general_op) lowers them, so no
  // family-keyed schedule may claim these descriptors by their op traits.
  if (emitter.loweringContract == VulkanLoweringContract::GENERAL_STAGES) {
    return VulkanKernelFamily::REDUCTION;
  }
  // CONVOLUTION (conv/pool/resize): the same inert routing as SORT and
  // GENERAL_STAGES. recordConvolutionStages records the stages and only
  // ConvolutionToSpirv (gated on nd4j.conv_stage) lowers them.
  if (emitter.loweringContract == VulkanLoweringContract::CONVOLUTION) {
    return VulkanKernelFamily::REDUCTION;
  }
  // Variadic strict-comparison selection uses the per-coordinate movement
  // carrier, not the axis-reduction ABI declared by mergemax's native traits.
  if (emitter.recipe == VulkanKernelRecipe::MERGE_MAX) {
    return VulkanKernelFamily::DATA_MOVEMENT;
  }
  if (hasAny(sd::ops::OP_TRAIT_MATMUL)) {
    return VulkanKernelFamily::MATMUL;
  }
  if (hasAny(sd::ops::OP_TRAIT_ATTENTION)) {
    return VulkanKernelFamily::ATTENTION;
  }
  if (hasAny(sd::ops::OP_TRAIT_NORMALIZATION)) {
    return VulkanKernelFamily::NORMALIZATION;
  }
  if (hasAny(sd::ops::OP_TRAIT_REDUCTION)) {
    return VulkanKernelFamily::REDUCTION;
  }
  if (hasAny(sd::ops::OP_TRAIT_CONSTANT_GENERATION) ||
      (emitter.emitterTraits & VULKAN_EMITTER_TRAIT_RANDOM_STATE) != 0) {
    return VulkanKernelFamily::CONSTANT_GENERATION;
  }
  constexpr uint32_t kDataMovementTraits =
      sd::ops::OP_TRAIT_DATA_MOVEMENT |
      sd::ops::OP_TRAIT_VIEW_PRODUCING |
      sd::ops::OP_TRAIT_GATHER |
      sd::ops::OP_TRAIT_GATHER_ND |
      sd::ops::OP_TRAIT_CONCAT |
      sd::ops::OP_TRAIT_SPLIT |
      sd::ops::OP_TRAIT_SPLIT_V |
      sd::ops::OP_TRAIT_STACK |
      sd::ops::OP_TRAIT_SLICE |
      sd::ops::OP_TRAIT_TILE |
      sd::ops::OP_TRAIT_SCATTER_ND |
      sd::ops::OP_TRAIT_SCATTER_ND_UPDATE;
  if (hasAny(kDataMovementTraits)) {
    return VulkanKernelFamily::DATA_MOVEMENT;
  }
  if (hasAny(sd::ops::OP_TRAIT_CAST)) {
    return VulkanKernelFamily::CAST;
  }
  if (hasAny(sd::ops::OP_TRAIT_TERNARY_ELEMENTWISE)) {
    return VulkanKernelFamily::TERNARY;
  }
  if (hasAny(sd::ops::OP_TRAIT_COMPARISON)) {
    return VulkanKernelFamily::COMPARISON;
  }
  if (hasAny(sd::ops::OP_TRAIT_LOGICAL)) {
    return VulkanKernelFamily::LOGICAL;
  }
  if (hasAny(sd::ops::OP_TRAIT_BINARY_ELEMENTWISE)) {
    return VulkanKernelFamily::ELEMENTWISE_BINARY;
  }
  if (hasAny(sd::ops::OP_TRAIT_UNARY_ELEMENTWISE)) {
    return VulkanKernelFamily::ELEMENTWISE_UNARY;
  }
  throw std::logic_error(
      "Vulkan emitter descriptor has no routable addTraits family");
}

const VulkanKernelEmitterInfo* findVulkanKernelEmitter(
    sd::LongType descriptorHash) {
  const auto& index = catalogIndex();
  const auto found = index.find(descriptorHash);
  return found == index.end() ? nullptr : &buildCatalog()[found->second];
}

const std::vector<VulkanKernelEmitterInfo>& getVulkanKernelEmitterCatalog() {
  return buildCatalog();
}

const VulkanKernelEmitterInfo* findVulkanLegacyKernelEmitter(
    VulkanLegacyOpFamily family, int opNum) {
  const auto& catalog = buildLegacyCatalog();
  const auto found = catalog.indices.find(VulkanLegacyOpKey(family, opNum));
  return found == catalog.indices.end()
             ? nullptr
             : &catalog.entries[found->second];
}

const std::vector<VulkanKernelEmitterInfo>&
getVulkanLegacyKernelEmitterCatalog() {
  return buildLegacyCatalog().entries;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN
