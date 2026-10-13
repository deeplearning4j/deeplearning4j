/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <helpers/shape.h>
#include <legacy/vulkan/VulkanLegacyExecutor.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <memory>
#include <sstream>
#include <utility>

namespace sd {
namespace graph {
namespace {

void setError(std::string* target, const std::string& message) {
  if (target != nullptr) *target = message;
}

// Interprets element `index` of a raw extraParams buffer as a double,
// matching the dtype the buffer was actually allocated in. extraParams is
// always non-null when this is called.
double vulkanLegacyExtraParamAsDouble(const void* extraParams,
                                      sd::DataType dtype, size_t index) {
  switch (dtype) {
    case sd::DataType::DOUBLE:
      return reinterpret_cast<const double*>(extraParams)[index];
    case sd::DataType::FLOAT32:
      return static_cast<double>(
          reinterpret_cast<const float*>(extraParams)[index]);
    case sd::DataType::HALF:
      return static_cast<double>(
          reinterpret_cast<const float16*>(extraParams)[index]);
    case sd::DataType::BFLOAT16:
      return static_cast<double>(
          reinterpret_cast<const bfloat16*>(extraParams)[index]);
    case sd::DataType::INT32:
      return static_cast<double>(
          reinterpret_cast<const int32_t*>(extraParams)[index]);
    case sd::DataType::INT64:
      return static_cast<double>(
          reinterpret_cast<const sd::LongType*>(extraParams)[index]);
    default: {
      std::ostringstream message;
      message << "Vulkan legacy execution cannot interpret an extraParams "
              << "buffer of dtype " << sd::DataTypeUtils::asString(dtype);
      THROW_EXCEPTION(message.str().c_str());
      break;
    }
  }
  // THROW_EXCEPTION only throws when C++ exceptions are enabled; otherwise it
  // logs and returns. Fall back to a defined value rather than reading
  // whatever garbage the switch would otherwise fall through to.
  return 0.0;
}

// Throws (or, with exceptions disabled, logs) a diagnostic naming the exact
// family/opNum this policy does not know a safe, CPU-matching floating
// argument translation for. Callers must `return` immediately after this,
// since it is not actually guaranteed noreturn in every build configuration.
void rejectUnsupportedExtraParams(const char* familyName, int opNum) {
  std::ostringstream message;
  message << "Vulkan legacy " << familyName
          << " execution cannot infer the floating argument count for opNum "
          << opNum << " from a non-null extraParams buffer";
  THROW_EXCEPTION(message.str().c_str());
}

VulkanExecutionStream* resolveStream(sd::LaunchContext* launchContext,
                                     std::string* errorMessage) {
  if (launchContext == nullptr) {
    setError(errorMessage, "Vulkan legacy execution has no launch context");
    return nullptr;
  }

  const int deviceId = launchContext->getDeviceID();
  void* contextOwned = vulkanExecutionStream(launchContext);
  VulkanExecutionStream* stream = nullptr;
  if (contextOwned != nullptr) {
    stream = VulkanExecutionStream::fromOpaque(contextOwned, false);
  } else {
    stream = VulkanExecutionStream::defaultExecution(deviceId);
  }

  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != deviceId) {
    setError(errorMessage,
             "Vulkan legacy execution could not resolve the exact-device stream");
    return nullptr;
  }
  return stream;
}

bool validateTensor(const VulkanLegacyTensor& tensor,
                    const char* role,
                    std::string* errorMessage) {
  if (tensor.hostShapeInfo == nullptr) {
    setError(errorMessage,
             std::string("Vulkan legacy ") + role +
                 " tensor has no host shape information");
    return false;
  }

  const sd::LongType length = shape::length(tensor.hostShapeInfo);
  if (length > 0 && tensor.deviceData == nullptr) {
    setError(errorMessage,
             std::string("Vulkan legacy ") + role +
                 " tensor has no Vulkan device allocation");
    return false;
  }
  return true;
}

std::unique_ptr<NDArray> wrapTensor(const VulkanLegacyTensor& tensor,
                                    sd::LaunchContext* launchContext) {
  auto* shapeInfo = const_cast<sd::LongType*>(tensor.hostShapeInfo);
  if (tensor.dataBuffer != nullptr) {
    // Share the operand's own DataBuffer so the recorder binds its allocation
    // and lays the view out from this offset.
    return std::make_unique<NDArray>(tensor.dataBuffer, shapeInfo,
                                     launchContext, tensor.offset);
  }
  return std::make_unique<NDArray>(
      tensor.hostData, tensor.deviceData, shapeInfo, launchContext,
      /*isBuffAlloc=*/false, /*isBuffDAlloc=*/false, /*offset=*/0);
}

template <typename Execute>
Status executeInvocation(sd::LaunchContext* launchContext,
                         const VulkanInvocationArguments& invocation,
                         std::string* errorMessage, Execute&& execute) {
#if !defined(HAVE_MLIR) || !HAVE_MLIR
  setError(errorMessage, "Vulkan execution requires MLIR support");
  return Status::VALIDATION;
#else
  VulkanExecutionStream* stream = resolveStream(launchContext, errorMessage);
  if (stream == nullptr) return Status::KERNEL_FAILURE;

  std::vector<std::unique_ptr<NDArray>> ownedInputs;
  std::vector<std::unique_ptr<NDArray>> ownedOutputs;
  ownedInputs.reserve(invocation.inputs.size());
  ownedOutputs.reserve(invocation.outputs.size());

  Context context(1);
  for (size_t index = 0; index < invocation.inputs.size(); ++index) {
    if (!validateTensor(invocation.inputs[index], "input", errorMessage)) {
      return Status::VALIDATION;
    }
    ownedInputs.emplace_back(
        wrapTensor(invocation.inputs[index], launchContext));
    context.setInputArray(static_cast<int>(index), ownedInputs.back().get(),
                          /*removable=*/false);
  }
  for (size_t index = 0; index < invocation.outputs.size(); ++index) {
    if (!validateTensor(invocation.outputs[index], "output", errorMessage)) {
      return Status::VALIDATION;
    }
    ownedOutputs.emplace_back(
        wrapTensor(invocation.outputs[index], launchContext));
    context.setOutputArray(static_cast<int>(index), ownedOutputs.back().get(),
                           /*removable=*/false);
  }

  context.setIArguments(invocation.integerArguments);
  context.setTArguments(invocation.floatingArguments);
  context.setBArguments(invocation.booleanArguments);
  return execute(context, *stream);
#endif
}

Status executeDescriptorHash(
    sd::LaunchContext* launchContext, sd::LongType descriptorHash,
    const VulkanInvocationArguments& invocation, std::string* errorMessage) {
  return executeInvocation(
      launchContext, invocation, errorMessage,
      [&](Context& context, VulkanExecutionStream& stream) {
        return VulkanEagerExecutor::execute(
            descriptorHash, context, stream,
            GraphCompilationPolicy::standaloneEagerOp(), errorMessage);
      });
}

}  // namespace

void appendVulkanLegacyFloatingArguments(VulkanLegacyOpFamily family,
                                         int opNum, const void* extraParams,
                                         sd::DataType extraParamsDataType,
                                         VulkanInvocationArguments& invocation) {
  if (extraParams == nullptr) return;

  const auto value = [&](size_t index) {
    return vulkanLegacyExtraParamAsDouble(extraParams, extraParamsDataType,
                                          index);
  };

  switch (family) {
    case VulkanLegacyOpFamily::PAIRWISE: {
      // legacy_ops.h PAIRWISE_TRANSFORM_OPS.
      if (opNum == 10 /* Axpy: alpha */) {
        invocation.floatingArguments.push_back(value(0));
        return;
      }
      if (opNum == 12 /* CompareAndSet: (compare, _, eps, mode) */ ||
          opNum == 13 /* CompareAndReplace: (compare, _, eps, mode) */) {
        // ops.h CompareAndSet/CompareAndReplace read params[0]/[2]/[3]. All
        // four slots travel so the catalogue's exact-four contract holds; the
        // COMPARE_AND_SET/COMPARE_AND_REPLACE emitter freezes compare, eps
        // and mode (params[1] is never read on CPU and is not frozen).
        for (size_t index = 0; index < 4; ++index) {
          invocation.floatingArguments.push_back(value(index));
        }
        return;
      }
      if (opNum == 25 /* BinaryRelativeError: threshold */) {
        invocation.floatingArguments.push_back(value(0));
        return;
      }
      if (opNum == 26 /* BinaryMinimumAbsoluteRelativeError: (min, max) */) {
        invocation.floatingArguments.push_back(value(0));
        invocation.floatingArguments.push_back(value(1));
        return;
      }
      // Every other PAIRWISE_TRANSFORM_OPS entry -- including RelativeError
      // (24, whose with-params ops.h formula is byte-for-byte identical to
      // its no-params formula) and LogicalOr/LogicalXor/LogicalNot/
      // LogicalAnd (27/28/29/30, DECLARE_BINARY_COPY_OP with an identical
      // with-params formula: a raw bitwise op on int-cast operands, no
      // comparand involved) -- never reads extraParams on CPU. Accept and
      // ignore, matching CPU exactly.
      return;
    }
    case VulkanLegacyOpFamily::PAIRWISE_BOOL:
    case VulkanLegacyOpFamily::BROADCAST_BOOL:
    case VulkanLegacyOpFamily::SCALAR_BOOL: {
      // legacy_ops.h PAIRWISE_BOOL_OPS / BROADCAST_BOOL_OPS / SCALAR_BOOL_OPS
      // share one opNum table.
      if (opNum == 3 /* Epsilon: eps */) {
        invocation.floatingArguments.push_back(value(0));
        return;
      }
      if (opNum == 5 /* MatchCondition: (eps, mode) */) {
        // ops.h MatchCondition::op(d1, d2, extraParams): d2 is the per-element
        // compare value, extraParams[0] is eps and extraParams[1] the mode.
        // MatchConditionTransform.java's two-operand constructor supplies
        // exactly {eps, mode}.
        invocation.floatingArguments.push_back(value(0));
        invocation.floatingArguments.push_back(value(1));
        return;
      }
      if (opNum == 7 || opNum == 8 || opNum == 9 /* And / Or / Xor: comp */) {
        invocation.floatingArguments.push_back(value(0));
        return;
      }
      // EqualTo/GreaterThan/LessThan/GreaterThanOrEqual/NotEqualTo/Not/
      // LessThanOrEqual (0/1/2/4/6/10/11) are plain comparisons with no
      // extraParams reference on CPU. Accept and ignore.
      return;
    }
    case VulkanLegacyOpFamily::PAIRWISE_INT:
    case VulkanLegacyOpFamily::BROADCAST_INT:
    case VulkanLegacyOpFamily::SCALAR_INT:
      // legacy_ops.h {PAIRWISE,BROADCAST,SCALAR}_INT_OPS (ShiftLeft,
      // ShiftRight, CyclicShiftLeft, CyclicShiftRight, IntAnd, IntOr,
      // IntXor) are all DECLARE_INTEGER_ONLY_BINARY_OP/_TEMPLATE_OP macros
      // whose formulas reference only d1/d2, never extraParams. Accept and
      // ignore for every opNum in this shared table.
      return;
    case VulkanLegacyOpFamily::BROADCAST:
      // legacy_ops.h BROADCAST_OPS (Add..Xlog1py, including LogicalOr/
      // LogicalXor/LogicalNot/LogicalAnd at 27/28/29/30, which -- like the
      // PAIRWISE case above -- have an identical with/without-params
      // formula on CPU). No BROADCAST opNum reads extraParams. Accept and
      // ignore.
      return;
    case VulkanLegacyOpFamily::SCALAR: {
      // legacy_ops.h SCALAR_OPS.
      if (opNum == 33 /* CompareAndSet: (compare, _, eps, mode) */) {
        // Same ops.h CompareAndSet as pairwise 12, with the scalar as d2.
        for (size_t index = 0; index < 4; ++index) {
          invocation.floatingArguments.push_back(value(index));
        }
        return;
      }
      // LstmClip(42)/Step(41)/SXELogitsSmoother(34) are DECLARE_BINARY_
      // PARAM_OP ops whose "parameter" is the SCALAR family's own second
      // operand (d2), not extraParams; LogicalOr/LogicalXor/LogicalNot/
      // LogicalAnd (27/28/29/30) ignore extraParams exactly as in PAIRWISE/
      // BROADCAST above. Every remaining SCALAR_OPS entry is plain
      // arithmetic with no extraParams reference. Accept and ignore.
      return;
    }
    case VulkanLegacyOpFamily::TRANSFORM_SAME: {
      // legacy_ops.h TRANSFORM_SAME_OPS.
      if (opNum == 13 /* CompareAndSetTransform: (compare, set, eps, mode) */) {
        // ops.h CompareAndSetTransform reads all four; the
        // COMPARE_AND_SET_TRANSFORM emitter freezes them.
        for (size_t index = 0; index < 4; ++index) {
          invocation.floatingArguments.push_back(value(index));
        }
        return;
      }
      if (opNum == 19 /* ClipByValue: (min, max) */) {
        // ops.h ClipByValue: d1 > max ? max : (d1 < min ? min : d1); the
        // CLIP_BY_VALUE emitter freezes both bounds.
        invocation.floatingArguments.push_back(value(0));
        invocation.floatingArguments.push_back(value(1));
        return;
      }
      // Abs/Sign/Ones/Neg/Round/TimesOneMinus/Cube/OneMinus/Reciprocal/
      // Square/Identity/Ceiling/Floor/Copy are unary with no params.
      return;
    }
    case VulkanLegacyOpFamily::TRANSFORM_ANY:
      // legacy_ops.h TRANSFORM_ANY_OPS: Assign(0) only, no params.
      return;
    case VulkanLegacyOpFamily::TRANSFORM_FLOAT:
      // legacy_ops.h TRANSFORM_FLOAT_OPS: Sqrt(1)/RSqrt(3), no params.
      return;
    case VulkanLegacyOpFamily::TRANSFORM_BOOL: {
      // legacy_ops.h TRANSFORM_BOOL_OPS.
      if (opNum == 5 /* MatchConditionBool: (compare, eps, mode) */) {
        // ops.h MatchConditionBool reads all three together; the emitter
        // freezes them and evaluates the same sixteen conditions.
        invocation.floatingArguments.push_back(value(0));
        invocation.floatingArguments.push_back(value(1));
        invocation.floatingArguments.push_back(value(2));
        return;
      }
      // IsInf/IsNan/IsFinite/IsInfOrNan/IsPositive/Not/IsNegative are unary
      // predicates with no params.
      return;
    }
    case VulkanLegacyOpFamily::TRANSFORM_STRICT: {
      // legacy_ops.h TRANSFORM_STRICT_OPS.
      if (opNum == 2 /* ScaledTanh: (alpha, beta) */) {
        invocation.floatingArguments.push_back(value(0));
        invocation.floatingArguments.push_back(value(1));
        return;
      }
      if (opNum == 3 /* Affine: (alpha, beta) */) {
        invocation.floatingArguments.push_back(value(0));
        invocation.floatingArguments.push_back(value(1));
        return;
      }
      if (opNum == 19 /* Stabilize: threshold */) {
        invocation.floatingArguments.push_back(value(0));
        return;
      }
      if (opNum == 25 /* SetRange: (min, max) */) {
        invocation.floatingArguments.push_back(value(0));
        invocation.floatingArguments.push_back(value(1));
        return;
      }
      // Every other TRANSFORM_STRICT_OPS entry (the *Derivative family,
      // Sigmoid, Sin, SoftPlus, Tanh, trig/hyperbolic ops, GELU/Mish and
      // their derivatives, Cosine, Exp, Log, ...) is a fixed-formula unary
      // op with no extraParams reference.
      return;
    }
    case VulkanLegacyOpFamily::SUMMARY_STATS:
      // legacy_ops.h SUMMARY_STATS_OPS: Variance(0)/StandardDeviation(1).
      // Both ignore extraParams entirely (op(SummaryStatsData, Z*
      // extraParams) { return d1; }); biasCorrected travels via a separate
      // bool*, not extraParams.
      return;
    case VulkanLegacyOpFamily::REDUCE_SAME:
      // legacy_ops.h REDUCE_SAME_OPS: Sum/Max/Min/Prod/ASum/AMax/AMin --
      // plain accumulation, no extraParams reference.
      return;
    case VulkanLegacyOpFamily::REDUCE_FLOAT: {
      // legacy_ops.h REDUCE_FLOAT_OPS.
      if (opNum == 6 /* NormP: p-exponent */) {
        // ops.h NormP reads extraParams[0] for both the per-element
        // pow(|d1|, p) and the postProcess 1/p root. The catalog registers
        // NormP with VULKAN_EMITTER_TRAIT_P_NORM: reductionForSlot requires
        // exactly this one finite, positive TArg and the reduction lowering
        // freezes it as nd4j.p_norm (pow |x|^p, sum, then the 1/p root).
        invocation.floatingArguments.push_back(value(0));
        return;
      }
      // Mean/AMean/Norm1/Norm2/NormMax/NormFrobenius/SquaredNorm/Entropy/
      // LogEntropy/ShannonEntropy never reference extraParams.
      return;
    }
    case VulkanLegacyOpFamily::REDUCE_BOOL:
      // legacy_ops.h REDUCE_BOOL_OPS: Any/All/IsFinite/IsInfOrNan/IsNan/
      // IsInf/IsPositive/IsNegative -- plain boolean reductions, no params.
      return;
    case VulkanLegacyOpFamily::REDUCE_LONG: {
      // legacy_ops.h REDUCE_LONG_OPS.
      if (opNum == 2 /* MatchCondition: (compare, eps, mode) */) {
        // ops.h REDUCE_LONG MatchCondition counts op_logic(d1, compare, eps,
        // mode); the reduction emitter freezes all three values.
        invocation.floatingArguments.push_back(value(0));
        invocation.floatingArguments.push_back(value(1));
        invocation.floatingArguments.push_back(value(2));
        return;
      }
      // CountNonZero(0)/CountZero(1) never reference extraParams.
      return;
    }
    case VulkanLegacyOpFamily::INDEX_REDUCE: {
      // legacy_ops.h INDEX_REDUCE_OPS.
      if (opNum == 4 || opNum == 5 /* FirstIndex / LastIndex */) {
        // ops.h FirstIndex/LastIndex keep a candidate only where
        // MatchConditionBool<X,X>::op(value, {compare, eps, mode}) holds; the
        // index-reduction emitter freezes all three values.
        invocation.floatingArguments.push_back(value(0));
        invocation.floatingArguments.push_back(value(1));
        invocation.floatingArguments.push_back(value(2));
        return;
      }
      // IndexMax/IndexMin/IndexAbsoluteMax/IndexAbsoluteMin's own op() is a
      // pass-through (op(d1, d2, extraParams) { return d1; }); they never
      // reference extraParams.
      return;
    }
    case VulkanLegacyOpFamily::REDUCE3:
      // reduce3 has its own three-slot extraParams layout.
      appendVulkanLegacyReduce3FloatingArguments(opNum, extraParams,
                                                 extraParamsDataType,
                                                 invocation);
      return;
    case VulkanLegacyOpFamily::RANDOM:
      // Random distributions read their own parameter block through the
      // random ABI (NativeOpExecutioner_random.cpp freezes the uniform range;
      // the generic random recipe consumes randomExtraArguments directly).
      invocation.randomExtraArguments = const_cast<void*>(extraParams);
      return;
    default:
      // Every VulkanLegacyOpFamily is handled above; anything else is not a
      // legacy family value at all.
      rejectUnsupportedExtraParams("unknown-family", opNum);
      return;
  }
}

void appendVulkanLegacyReduce3FloatingArguments(
    int opNum, const void* extraParams, sd::DataType extraParamsDataType,
    VulkanInvocationArguments& invocation) {
  if (extraParams == nullptr) return;

  // A non-null reduce3 extraParams buffer holds three Z-typed elements:
  // index 0/1 are the running norm accumulators CosineSimilarity/
  // CosineDistance/Jaccard keep, and index 2 is EqualsWithEps's (opNum 4) eps.
  // CUDA's reduce3 kernels (loops/cuda/reduce3.chpp) start both accumulators
  // at zero in shared memory and read only index 2 from the caller's buffer;
  // CPU copies the seeds into every worker's local block, so a non-zero seed
  // there is counted once per worker thread and has no thread-count-
  // independent meaning. Vulkan follows CUDA: the norm sums start at zero (the
  // lowering's own accumulators) and only eps is forwarded.
  const double eps =
      vulkanLegacyExtraParamAsDouble(extraParams, extraParamsDataType, 2);
  if (opNum == 4 /* EqualsWithEps */) {
    invocation.floatingArguments.push_back(eps);
  }
  // Every other reduce3 opNum's CPU postProcess never reads index 2, so it is
  // dropped here exactly as CPU itself ignores it.
}

VulkanLegacyTensor vulkanLegacyTensor(sd::NDArray* array) {
  if (array == nullptr) {
    THROW_EXCEPTION("Vulkan legacy execution received a null operand");
  }
  return vulkanLegacyTensor(array, array->shapeInfo(),
                            array->specialShapeInfo());
}

VulkanLegacyTensor vulkanLegacyTensor(sd::NDArray* array,
                                      const sd::LongType* hostShapeInfo,
                                      const sd::LongType* deviceShapeInfo) {
  if (array == nullptr) {
    THROW_EXCEPTION("Vulkan legacy execution received a null operand");
  }
  VulkanLegacyTensor tensor;
  tensor.hostShapeInfo = hostShapeInfo;
  tensor.deviceShapeInfo = deviceShapeInfo;
  if (shape::isEmptyConst(array->shapeInfo())) return tensor;

  tensor.hostData = array->buffer();
  tensor.deviceData = array->specialBuffer();
  tensor.dataBuffer = array->dataBuffer();
  tensor.offset = array->offset();
  return tensor;
}

Status executeVulkanLegacy(sd::LaunchContext* launchContext,
                           const VulkanLegacyInvocation& invocation,
                           std::string* errorMessage) {
  if (VulkanLegacyOpCatalog::lookup(invocation.family,
                                    invocation.opNum) == nullptr) {
    setError(errorMessage,
             "Vulkan legacy execution received a non-canonical typed identity");
    return Status::VALIDATION;
  }

  return executeInvocation(
      launchContext, invocation, errorMessage,
      [&](Context& context, VulkanExecutionStream& stream) {
        return VulkanEagerExecutor::execute(
            invocation.family, invocation.opNum, context, stream,
            reinterpret_cast<RandomGenerator*>(invocation.randomState),
            GraphCompilationPolicy::standaloneEagerOp(), errorMessage);
      });
}

Status executeVulkanDescriptor(sd::LaunchContext* launchContext,
                               const VulkanDescriptorInvocation& invocation,
                               std::string* errorMessage) {
  return executeDescriptorHash(launchContext, invocation.descriptorHash,
                               invocation, errorMessage);
}

void requireVulkanLegacyExecution(sd::LaunchContext* launchContext,
                                  const VulkanLegacyInvocation& invocation) {
  std::string errorMessage;
  const Status status =
      executeVulkanLegacy(launchContext, invocation, &errorMessage);
  if (status == Status::OK) return;

  std::ostringstream message;
  message << "Vulkan legacy execution failed"
          << " (family=" << static_cast<int>(invocation.family)
          << ", opNum=" << invocation.opNum << ')';
  if (!errorMessage.empty()) message << ": " << errorMessage;
  THROW_EXCEPTION(message.str().c_str());
}

void requireVulkanDescriptorExecution(
    sd::LaunchContext* launchContext,
    const VulkanDescriptorInvocation& invocation) {
  std::string errorMessage;
  const Status status =
      executeVulkanDescriptor(launchContext, invocation, &errorMessage);
  if (status == Status::OK) return;

  std::ostringstream message;
  message << "Vulkan descriptor execution failed"
          << " (hash=" << invocation.descriptorHash << ')';
  if (!errorMessage.empty()) message << ": " << errorMessage;
  THROW_EXCEPTION(message.str().c_str());
}

}  // namespace graph
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
