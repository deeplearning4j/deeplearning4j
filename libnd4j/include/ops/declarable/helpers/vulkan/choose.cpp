/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>
#include <system/op_boilerplate.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN && NOT_EXCLUDED(OP_choose)

#include <array/NDArrayFactory.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <legacy/vulkan/VulkanLegacyExecutor.h>
#include <ops/declarable/headers/boolean.h>
#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/choose.h>
#include <helpers/shape.h>
#include <system/op_enums.h>

#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {
namespace {

void countChooseMatchesOnDevice(LaunchContext* launchContext,
                                const std::vector<NDArray*>& inputs, int mode,
                                const std::vector<double>& tArgs,
                                NDArray* numResults) {
  if (inputs.empty() || inputs[0] == nullptr || numResults == nullptr) {
    THROW_EXCEPTION("Vulkan choose count requires non-null input and numResults");
  }
  LaunchContext* ctx =
      launchContext != nullptr ? launchContext : LaunchContext::defaultContext();

  // Helper to run LEGACY_REDUCE_LONG MatchCondition on the Vulkan GPU.
  const auto countScalarMatch = [&](NDArray* data, double compare) {
    if (data->isEmpty() || data->lengthOf() == 0) {
      numResults->p(0, static_cast<LongType>(0));
      numResults->tickWriteHost();
      numResults->syncToDevice();
      return;
    }
    graph::VulkanLegacyInvocation inv(graph::LEGACY_REDUCE_LONG,
                                      static_cast<int>(reduce::MatchCondition));
    inv.inputs.emplace_back(graph::vulkanLegacyTensor(data));
    inv.outputs.emplace_back(graph::vulkanLegacyTensor(numResults));
    inv.booleanArguments.emplace_back(false);
    inv.floatingArguments = {compare, static_cast<double>(SD_EPSILON),
                             static_cast<double>(mode)};
    graph::requireVulkanLegacyExecution(ctx, inv);
  };

  if (inputs.size() == 1) {
    const double scalar = tArgs.empty() ? 0.0 : tArgs[0];
    countScalarMatch(inputs[0], scalar);
    return;
  }

  NDArray* arg = inputs[0];
  NDArray* comp = inputs[1];
  if (comp == nullptr) {
    const double scalar = tArgs.empty() ? 0.0 : tArgs[0];
    countScalarMatch(arg, scalar);
    return;
  }
  if (arg->isScalar() || comp->isScalar()) {
    NDArray* data = arg->isScalar() ? comp : arg;
    NDArray* scalarArr = arg->isScalar() ? arg : comp;
    scalarArr->syncToHost();
    countScalarMatch(data, scalarArr->e<double>(0));
    return;
  }
  if (arg->isEmpty() || arg->lengthOf() == 0) {
    numResults->p(0, static_cast<LongType>(0));
    numResults->tickWriteHost();
    numResults->syncToDevice();
    return;
  }

  // Two non-scalar inputs: evaluate pairwise MatchCondition into a BOOL mask
  // on the Vulkan GPU, then count true entries with CountNonZero on-device
  // (mirroring helpers/vulkan/compare_elem.cpp).
  std::vector<LongType> shape(arg->shapeOf(), arg->shapeOf() + arg->rankOf());
  NDArray* matched =
      NDArrayFactory::create(DataType::BOOL, arg->ordering(), shape, ctx);
  NDArray* compCast = nullptr;
  try {
    NDArray* compUse = comp;
    if (comp->dataType() != arg->dataType()) {
      compCast = comp->cast(arg->dataType());
      compUse = compCast;
    }
    graph::VulkanLegacyInvocation pairInv(
        graph::LEGACY_PAIRWISE_BOOL, static_cast<int>(pairwise::MatchCondition));
    pairInv.inputs.emplace_back(graph::vulkanLegacyTensor(arg));
    pairInv.inputs.emplace_back(graph::vulkanLegacyTensor(compUse));
    pairInv.outputs.emplace_back(graph::vulkanLegacyTensor(matched));
    pairInv.floatingArguments = {static_cast<double>(SD_EPSILON),
                                 static_cast<double>(mode)};
    graph::requireVulkanLegacyExecution(ctx, pairInv);

    graph::VulkanLegacyInvocation countInv(
        graph::LEGACY_REDUCE_LONG, static_cast<int>(reduce::CountNonZero));
    countInv.inputs.emplace_back(graph::vulkanLegacyTensor(matched));
    countInv.outputs.emplace_back(graph::vulkanLegacyTensor(numResults));
    countInv.booleanArguments.emplace_back(false);
    graph::requireVulkanLegacyExecution(ctx, countInv);
  } catch (...) {
    delete compCast;
    delete matched;
    throw;
  }
  delete compCast;
  delete matched;
}

void executeChoose(LaunchContext* launchContext,
                   const std::vector<NDArray*>& inputs, int mode,
                   const std::vector<double>& tArgs, NDArray* result,
                   NDArray* numResults) {
  if (result == nullptr) {
    countChooseMatchesOnDevice(launchContext, inputs, mode, tArgs, numResults);
    return;
  }
  if (inputs.empty() || inputs[0] == nullptr || numResults == nullptr) {
    THROW_EXCEPTION("Vulkan choose requires non-null input and numResults");
  }
  LaunchContext* ctx =
      launchContext != nullptr ? launchContext : LaunchContext::defaultContext();
  NDArray* arg = inputs[0];
  NDArray* comp = inputs.size() > 1 ? inputs[1] : nullptr;

  if (arg->isEmpty() || arg->lengthOf() == 0) {
    numResults->p(0, static_cast<LongType>(0));
    numResults->tickWriteHost();
    numResults->syncToDevice();
    return;
  }

  // Evaluate the condition on the Vulkan GPU into a BOOL mask matching arg's shape.
  std::vector<LongType> argShape(arg->shapeOf(), arg->shapeOf() + arg->rankOf());
  NDArray* matched = NDArrayFactory::create(DataType::BOOL, 'c', argShape, ctx);
  NDArray* argFlat = nullptr;
  NDArray* compCast = nullptr;
  NDArray* coords = nullptr;
  NDArray* gathered = nullptr;
  try {
    if (comp == nullptr || comp->isScalar()) {
      double scalar = tArgs.empty() ? 0.0 : tArgs[0];
      if (comp != nullptr) {
        comp->syncToHost();
        scalar = comp->e<double>(0);
      }
      graph::VulkanLegacyInvocation condInv(
          graph::LEGACY_TRANSFORM_BOOL,
          static_cast<int>(transform::MatchConditionBool));
      condInv.inputs.emplace_back(graph::vulkanLegacyTensor(arg));
      condInv.outputs.emplace_back(graph::vulkanLegacyTensor(matched));
      condInv.floatingArguments = {scalar, static_cast<double>(SD_EPSILON),
                                   static_cast<double>(mode)};
      graph::requireVulkanLegacyExecution(ctx, condInv);
    } else {
      NDArray* compUse = comp;
      if (comp->dataType() != arg->dataType()) {
        compCast = comp->cast(arg->dataType());
        compUse = compCast;
      }
      graph::VulkanLegacyInvocation pairInv(
          graph::LEGACY_PAIRWISE_BOOL,
          static_cast<int>(pairwise::MatchCondition));
      pairInv.inputs.emplace_back(graph::vulkanLegacyTensor(arg));
      pairInv.inputs.emplace_back(graph::vulkanLegacyTensor(compUse));
      pairInv.outputs.emplace_back(graph::vulkanLegacyTensor(matched));
      pairInv.floatingArguments = {static_cast<double>(SD_EPSILON),
                                   static_cast<double>(mode)};
      graph::requireVulkanLegacyExecution(ctx, pairInv);
    }

    graph::VulkanLegacyInvocation countInv(
        graph::LEGACY_REDUCE_LONG, static_cast<int>(reduce::CountNonZero));
    countInv.inputs.emplace_back(graph::vulkanLegacyTensor(matched));
    countInv.outputs.emplace_back(graph::vulkanLegacyTensor(numResults));
    countInv.booleanArguments.emplace_back(false);
    graph::requireVulkanLegacyExecution(ctx, countInv);

    numResults->syncToHost();
    const LongType matchCount = numResults->e<LongType>(0);
    if (matchCount > 0) {
      const LongType totalLen = arg->lengthOf();
      matched->reshapei({totalLen});
      argFlat = arg->dup('c');
      argFlat->reshapei({totalLen});

      const int deviceId = argFlat->getDataBuffer()->deviceId();
      const auto contextStream =
          launchContext == nullptr ? nullptr
                                   : graph::vulkanExecutionStream(launchContext);
      auto* stream =
          contextStream == nullptr
              ? graph::VulkanExecutionStream::defaultExecution(deviceId)
              : graph::VulkanExecutionStream::fromOpaque(contextStream, false);
      if (stream == nullptr || !stream->isActive() ||
          stream->deviceId() != deviceId) {
        THROW_EXCEPTION("Vulkan choose received an invalid execution stream");
      }

      // 1-input where_np on 1D BOOL mask -> INT64 [matchCount] coordinates.
      coords = NDArrayFactory::create(
          DataType::INT64, 'c', std::vector<LongType>{matchCount}, ctx);
      {
        graph::Context whereCtx(0);
        NDArray* whereIn[1] = {matched};
        NDArray* whereOut[1] = {coords};
        whereCtx.setInputArrays(1, whereIn, false);
        whereCtx.setOutputArrays(1, whereOut, false);
        sd::ops::where_np whereOp;
        std::string err;
        const Status st = graph::VulkanEagerExecutor::execute(
            whereOp.getOpHash(), whereCtx, *stream,
            graph::GraphCompilationPolicy::standaloneEagerOp(), &err);
        if (st != Status::OK) {
          THROW_EXCEPTION(err.empty() ? "Vulkan choose where_np failed"
                                      : err.c_str());
        }
      }

      // gather(argFlat, coords, axis=0) -> matching values in logical order.
      const bool directIntoResult =
          result->rankOf() == 1 && result->lengthOf() == matchCount &&
          result->ordering() == 'c' &&
          shape::strideDescendingCAscendingF(result->shapeInfo()) &&
          result->dataType() == arg->dataType();
      NDArray* gatherTarget = result;
      if (!directIntoResult) {
        gathered = NDArrayFactory::create(
            arg->dataType(), 'c', std::vector<LongType>{matchCount}, ctx);
        gatherTarget = gathered;
      }
      {
        graph::Context gatherCtx(0);
        NDArray* gatherIn[2] = {argFlat, coords};
        NDArray* gatherOut[1] = {gatherTarget};
        gatherCtx.setInputArrays(2, gatherIn, false);
        gatherCtx.setOutputArrays(1, gatherOut, false);
        gatherCtx.setIArguments(std::vector<LongType>{0});
        sd::ops::gather gatherOp;
        std::string err;
        const Status st = graph::VulkanEagerExecutor::execute(
            gatherOp.getOpHash(), gatherCtx, *stream,
            graph::GraphCompilationPolicy::standaloneEagerOp(), &err);
        if (st != Status::OK) {
          THROW_EXCEPTION(err.empty() ? "Vulkan choose gather failed"
                                      : err.c_str());
        }
      }
      if (!directIntoResult) {
        if (result->lengthOf() == matchCount) {
          std::vector<LongType> resShape(result->shapeOf(),
                                         result->shapeOf() + result->rankOf());
          NDArray* gatheredView = gathered->reshape(result->ordering(), resShape, false);
          result->assign(gatheredView);
          delete gatheredView;
        } else {
          std::vector<LongType> flatShape{result->lengthOf()};
          NDArray* resFlat = result->reshape('c', flatShape, false);
          NDArray* resSub = (*resFlat)({0, matchCount});
          resSub->assign(gathered);
          delete resSub;
          delete resFlat;
        }
      }
    }
  } catch (...) {
    delete gathered;
    delete coords;
    delete argFlat;
    delete compCast;
    delete matched;
    throw;
  }
  delete gathered;
  delete coords;
  delete argFlat;
  delete compCast;
  delete matched;
}

}  // namespace

void chooseFunctorArray(LaunchContext* context, NDArray* arg, NDArray* comp,
                        int mode, NDArray* result, NDArray* numResults) {
  executeChoose(context, std::vector<NDArray*>{arg, comp}, mode, {}, result,
                numResults);
}

void chooseFunctorScalar(LaunchContext* context, NDArray* arg, double scalar,
                         int mode, NDArray* result, NDArray* numResults) {
  executeChoose(context, std::vector<NDArray*>{arg}, mode,
                std::vector<double>{scalar}, result, numResults);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
