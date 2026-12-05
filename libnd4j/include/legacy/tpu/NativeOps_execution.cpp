/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// The legacy exec* JNI family (NativeOps.h) for the TPU build. It replaces exactly
// legacy/cpu/NativeOps_execution.cpp in the TPU source set (MainBuildFlow.cmake). Every
// entry point turns its call into the legacy slot argument contract and runs the
// (family, opNum) tuple through TpuEagerExecutor::executeLegacy, i.e. the StableHLO/PJRT
// lowering of the tuple's KernelSpec row (KernelSpecRegistry::findLegacy). This is the
// same route a DSP plan's legacy slot takes on TPU, and the same tuple-keyed route
// Vulkan's legacy entries take (legacy/vulkan/NativeOpExecutioner_*.cpp ->
// executeVulkanLegacy). The argument wiring follows Vulkan's:
//   transform:              inputs {x}
//   pairwise:               inputs {x, y}
//   scalar:                 inputs {x, scalars}; along dimensions the scalars are viewed at
//                           x's rank with unit extents on the TAD dimensions
//   broadcast:              inputs {x, y}, iArgs = dimensions, bArgs = {inverse = false}
//   reduce / index / stats: inputs {x}, iArgs = dimensions,
//                           bArgs = {keepDims (z rank == x rank)[, biasCorrected]}
//   reduce3:                inputs {x, y}, iArgs = dimensions, bArgs = {false, allPairs}
//   random:                 inputs per kernelspec::requireRandomGenerationWiring, the
//                           caller's RandomGenerator bound to the context
// extraParams become tArgs through the shared kernelspec sizing (LegacyExtraParams.h): read
// in x's dtype, or z's for reduce3, as CPU allocates them. The host NativeOpExecutioner is
// untouched: it stays the host math engine behind NDArray internals on TPU.
//
#ifdef SD_TPU

#include <array/NDArray.h>
#include <array/ScalarOperandTypes.h>
#include <execution/LaunchContext.h>
#include <graph/Context.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/NativeSlotRegion.h>
#include <graph/RandomGenerator.h>
#include <graph/kernelspec/LegacyExtraParams.h>
#include <graph/kernelspec/RandomGenerationContract.h>
#include <graph/tpu/TpuEagerExecutor.h>
#include <helpers/shape.h>
#include <legacy/NativeOps.h>

#include <algorithm>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using sd::LongType;
using sd::NDArray;
using sd::graph::Context;
using sd::graph::RandomGenerator;
using sd::graph::SlotArgs;
using sd::graph::TpuEagerExecutor;

struct TpuLegacyCall {
  int family = 0;
  int opNum = 0;
  std::vector<NDArray*> inputs;
  NDArray* output = nullptr;
  std::vector<LongType> iArgs;
  std::vector<double> tArgs;
  std::vector<bool> bArgs;
  RandomGenerator* generator = nullptr;
};

void runTpuLegacy(const TpuLegacyCall& call) {
  if (call.output == nullptr) THROW_EXCEPTION("TPU legacy execution received a null output");
  Context context(1);
  for (size_t index = 0; index < call.inputs.size(); ++index) {
    if (call.inputs[index] == nullptr) THROW_EXCEPTION("TPU legacy execution received a null input");
    context.setInputArray(static_cast<int>(index), call.inputs[index]);
  }
  context.setOutputArray(0, call.output);

  // The plan's own argument binding (NativeSlotRegion.h), so the axis mirror a legacy reduce or
  // broadcast wrapper reads is the one its DSP slot gets.
  SlotArgs args;
  args.numIArgs = static_cast<int>(call.iArgs.size());
  if (args.numIArgs > 0) {
    args.iArgs = new LongType[call.iArgs.size()];
    std::copy(call.iArgs.begin(), call.iArgs.end(), args.iArgs);
  }
  args.numTArgs = static_cast<int>(call.tArgs.size());
  if (args.numTArgs > 0) {
    args.tArgs = new double[call.tArgs.size()];
    std::copy(call.tArgs.begin(), call.tArgs.end(), args.tArgs);
  }
  args.numBArgs = static_cast<int>(call.bArgs.size());
  if (args.numBArgs > 0) {
    args.bArgs = new bool[call.bArgs.size()];
    std::copy(call.bArgs.begin(), call.bArgs.end(), args.bArgs);
  }
  sd::graph::setSlotArguments(context, args, call.family);
  if (call.generator != nullptr) context.bindRandomGenerator(call.generator);

  std::string error;
  const sd::Status status = TpuEagerExecutor::executeLegacy(call.family, call.opNum, context, &error);
  if (status != sd::Status::OK) {
    std::ostringstream message;
    message << "TPU legacy execution failed (legacyType=" << call.family << ", opNum=" << call.opNum << ')';
    if (!error.empty()) message << ": " << error;
    THROW_EXCEPTION(message.str().c_str());
  }
}

// Every exec* entry reports a failure through the launch context's error reference, as the host
// entries do.
template <typename Body>
void reportingFailures(Body&& body) {
  try {
    body();
  } catch (std::exception& e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

// The dimension operand as axes over x: negatives resolved against x's rank; null, empty or the
// whole-array sentinel (one Integer.MAX_VALUE) is "every axis", which is an empty list.
std::vector<LongType> legacyAxes(NDArray* dimension, NDArray* x) {
  std::vector<LongType> axes;
  if (dimension == nullptr || dimension->lengthOf() == 0) return axes;
  axes = dimension->asVectorT<LongType>();
  if (axes.size() == 1 && axes[0] == static_cast<LongType>(std::numeric_limits<int>::max())) {
    axes.clear();
    return axes;
  }
  const LongType rank = x->rankOf();
  for (LongType& axis : axes)
    if (axis < 0) axis += rank;
  return axes;
}

std::vector<double> tArgsIn(int family, int opNum, void* extraParams, NDArray* typed) {
  return sd::kernelspec::legacyExtraParamsAsTArgs(family, opNum, extraParams, typed->dataType());
}

void transform(int family, int opNum, NDArray* x, void* extraParams, NDArray* z) {
  reportingFailures([&] {
    TpuLegacyCall call;
    call.family = family;
    call.opNum = opNum;
    call.inputs = {x};
    call.output = z;
    call.tArgs = tArgsIn(family, opNum, extraParams, x);
    runTpuLegacy(call);
  });
}

void pairwise(int family, int opNum, NDArray* x, NDArray* y, void* extraParams, NDArray* z) {
  reportingFailures([&] {
    TpuLegacyCall call;
    call.family = family;
    call.opNum = opNum;
    call.inputs = {x, y};
    call.output = z;
    call.tArgs = tArgsIn(family, opNum, extraParams, x);
    runTpuLegacy(call);
  });
}

void scalarFamily(int family, int opNum, NDArray* x, NDArray* z, NDArray* scalars, void* extraParams,
                  NDArray* dimension) {
  reportingFailures([&] {
    const std::vector<LongType> axes = legacyAxes(dimension, x);
    NDArray* effectiveScalars = scalars;
    NDArray* view = nullptr;
    if (!axes.empty()) {
      // Along dimensions scalars[r] applies to TAD r of x. Viewing the dense per-TAD scalars at x's
      // rank (unit extents on the TAD dimensions) makes it an ordinary broadcast against x.
      if (sd::scalar_operands::validateAlongDimension("TPU legacy scalar", x->shapeInfo(), scalars->shapeInfo(),
                                                      z->shapeInfo(), axes.data(),
                                                      static_cast<LongType>(axes.size())) == 0)
        return;
      std::vector<LongType> broadcastShape;
      for (int axis = 0; axis < x->rankOf(); ++axis) broadcastShape.push_back(x->sizeAt(axis));
      for (LongType axis : axes) broadcastShape[static_cast<size_t>(axis)] = 1;
      view = scalars->reshape('c', broadcastShape, false);
      effectiveScalars = view;
    }
    TpuLegacyCall call;
    call.family = family;
    call.opNum = opNum;
    call.inputs = {x, effectiveScalars};
    call.output = z;
    call.tArgs = tArgsIn(family, opNum, extraParams, x);
    try {
      runTpuLegacy(call);
    } catch (...) {
      delete view;
      throw;
    }
    delete view;
  });
}

void broadcast(int family, int opNum, NDArray* x, NDArray* y, NDArray* z, void* extraParams, NDArray* dimension) {
  reportingFailures([&] {
    TpuLegacyCall call;
    call.family = family;
    call.opNum = opNum;
    call.inputs = {x, y};
    call.output = z;
    call.iArgs = legacyAxes(dimension, x);
    call.tArgs = tArgsIn(family, opNum, extraParams, x);
    call.bArgs = {false};  // inverse: these entries always describe x's TADs
    runTpuLegacy(call);
  });
}

void reduce(int family, int opNum, NDArray* x, void* extraParams, NDArray* z, NDArray* dimension,
            const bool* biasCorrected) {
  reportingFailures([&] {
    TpuLegacyCall call;
    call.family = family;
    call.opNum = opNum;
    call.inputs = {x};
    call.output = z;
    call.iArgs = legacyAxes(dimension, x);
    call.bArgs = {z->rankOf() == x->rankOf()};
    if (biasCorrected != nullptr) call.bArgs.push_back(*biasCorrected);
    call.tArgs = tArgsIn(family, opNum, extraParams, x);
    runTpuLegacy(call);
  });
}

void reduce3(int opNum, NDArray* x, void* extraParams, NDArray* y, NDArray* z, NDArray* dimension, bool allPairs) {
  reportingFailures([&] {
    TpuLegacyCall call;
    call.family = sd::graph::LEGACY_REDUCE3;
    call.opNum = opNum;
    call.inputs = {x, y};
    call.output = z;
    call.iArgs = legacyAxes(dimension, x);
    call.bArgs = {false, allPairs};
    // reduce3 reads its extraParams in the output dtype (CPU's convention).
    call.tArgs = tArgsIn(call.family, opNum, extraParams, z);
    runTpuLegacy(call);
  });
}

void randomGeneration(int opNum, sd::Pointer state, NDArray* x, NDArray* y, NDArray* z, void* extraArguments) {
  reportingFailures([&] {
    if (state == nullptr) THROW_EXCEPTION("execRandom: stateHost is nullptr - RandomGenerator pointer is invalid");
    if (z == nullptr) THROW_EXCEPTION("execRandom: the output is null");
    const bool yIsZ = y != nullptr && y->buffer() == z->buffer();
    const auto wiring = sd::kernelspec::requireRandomGenerationWiring(opNum, x != nullptr, y != nullptr, yIsZ);
    TpuLegacyCall call;
    call.family = sd::graph::LEGACY_RANDOM;
    call.opNum = opNum;
    if (wiring.passX) call.inputs.push_back(x);
    if (wiring.passY) call.inputs.push_back(y);
    call.output = z;
    call.tArgs = sd::kernelspec::legacyExtraParamsPrefix(extraArguments, z->dataType(),
                                                         static_cast<size_t>(wiring.extraArguments));
    call.generator = reinterpret_cast<RandomGenerator*>(state);
    runTpuLegacy(call);
  });
}

}  // namespace

using sd::graph::LEGACY_BROADCAST;
using sd::graph::LEGACY_BROADCAST_BOOL;
using sd::graph::LEGACY_INDEX_REDUCE;
using sd::graph::LEGACY_PAIRWISE_BOOL;
using sd::graph::LEGACY_PAIRWISE_TRANSFORM;
using sd::graph::LEGACY_REDUCE_BOOL;
using sd::graph::LEGACY_REDUCE_FLOAT;
using sd::graph::LEGACY_REDUCE_LONG;
using sd::graph::LEGACY_REDUCE_SAME;
using sd::graph::LEGACY_SCALAR;
using sd::graph::LEGACY_SCALAR_BOOL;
using sd::graph::LEGACY_STATS;
using sd::graph::LEGACY_TRANSFORM_ANY;
using sd::graph::LEGACY_TRANSFORM_BOOL;
using sd::graph::LEGACY_TRANSFORM_FLOAT;
using sd::graph::LEGACY_TRANSFORM_SAME;
using sd::graph::LEGACY_TRANSFORM_STRICT;

////////////////////////////////////////////////////////////////////////
// transforms

void execTransformFloat(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  transform(LEGACY_TRANSFORM_FLOAT, opNum, x, extraParams, z);
}

void execTransformSame(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  transform(LEGACY_TRANSFORM_SAME, opNum, x, extraParams, z);
}

void execTransformBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  transform(LEGACY_TRANSFORM_BOOL, opNum, x, extraParams, z);
}

void execTransformAny(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  transform(LEGACY_TRANSFORM_ANY, opNum, x, extraParams, z);
}

void execTransformStrict(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  transform(LEGACY_TRANSFORM_STRICT, opNum, x, extraParams, z);
}

////////////////////////////////////////////////////////////////////////
// pairwise

void execPairwiseTransform(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y,
                           OpaqueNDArray z, void *extraParams) {
  pairwise(LEGACY_PAIRWISE_TRANSFORM, opNum, x, y, extraParams, z);
}

void execPairwiseTransformBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y,
                               void *extraParams, OpaqueNDArray z) {
  pairwise(LEGACY_PAIRWISE_BOOL, opNum, x, y, extraParams, z);
}

////////////////////////////////////////////////////////////////////////
// scalar

void execScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar,
                void *extraParams) {
  scalarFamily(LEGACY_SCALAR, opNum, x, z, scalar, extraParams, nullptr);
}

void execScalarBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar,
                    void *extraParams) {
  scalarFamily(LEGACY_SCALAR_BOOL, opNum, x, z, scalar, extraParams, nullptr);
}

void execScalarTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar,
                   void *extraParams, OpaqueNDArray dimension) {
  scalarFamily(LEGACY_SCALAR, opNum, x, z, scalar, extraParams, dimension);
}

void execScalarBoolTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z,
                       OpaqueNDArray scalar, void *extraParams, OpaqueNDArray dimension) {
  scalarFamily(LEGACY_SCALAR_BOOL, opNum, x, z, scalar, extraParams, dimension);
}

////////////////////////////////////////////////////////////////////////
// broadcast

void execBroadcast(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z,
                   void *extraParams, OpaqueNDArray dimension) {
  broadcast(LEGACY_BROADCAST, opNum, x, y, z, extraParams, dimension);
}

void execBroadcastBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z,
                       void *extraParams, OpaqueNDArray dimension) {
  broadcast(LEGACY_BROADCAST_BOOL, opNum, x, y, z, extraParams, dimension);
}

////////////////////////////////////////////////////////////////////////
// reductions

void execReduceFloat(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  reduce(LEGACY_REDUCE_FLOAT, opNum, x, extraParams, z, nullptr, nullptr);
}

void execReduceSame(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  reduce(LEGACY_REDUCE_SAME, opNum, x, extraParams, z, nullptr, nullptr);
}

void execReduceBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z,
                    OpaqueNDArray dimension) {
  reduce(LEGACY_REDUCE_BOOL, opNum, x, extraParams, z, dimension, nullptr);
}

void execReduceLong(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z,
                    OpaqueNDArray dimension) {
  reduce(LEGACY_REDUCE_LONG, opNum, x, extraParams, z, dimension, nullptr);
}

void execReduceFloat2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z,
                      OpaqueNDArray dimension) {
  reduce(LEGACY_REDUCE_FLOAT, opNum, x, extraParams, z, dimension, nullptr);
}

void execReduceSame2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z,
                     OpaqueNDArray dimension) {
  reduce(LEGACY_REDUCE_SAME, opNum, x, extraParams, z, dimension, nullptr);
}

void execReduceBool2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z,
                     OpaqueNDArray dimension) {
  reduce(LEGACY_REDUCE_BOOL, opNum, x, extraParams, z, dimension, nullptr);
}

void execReduceLong2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z,
                     OpaqueNDArray dimension) {
  reduce(LEGACY_REDUCE_LONG, opNum, x, extraParams, z, dimension, nullptr);
}

void execIndexReduceScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams,
                           OpaqueNDArray z) {
  reduce(LEGACY_INDEX_REDUCE, opNum, x, extraParams, z, nullptr, nullptr);
}

void execIndexReduce(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z,
                     OpaqueNDArray dimension) {
  reduce(LEGACY_INDEX_REDUCE, opNum, x, extraParams, z, dimension, nullptr);
}

void execSummaryStatsScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams,
                            OpaqueNDArray z, bool biasCorrected) {
  reduce(LEGACY_STATS, opNum, x, extraParams, z, nullptr, &biasCorrected);
}

void execSummaryStats(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, void *extraParams,
                      bool biasCorrected) {
  reduce(LEGACY_STATS, opNum, x, extraParams, z, nullptr, &biasCorrected);
}

void execSummaryStatsTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams,
                         OpaqueNDArray z, OpaqueNDArray dimension, bool biasCorrected) {
  reduce(LEGACY_STATS, opNum, x, extraParams, z, dimension, &biasCorrected);
}

////////////////////////////////////////////////////////////////////////
// reduce3

void execReduce3(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray y,
                 OpaqueNDArray z) {
  reduce3(opNum, x, extraParams, y, z, nullptr, false);
}

void execReduce3Scalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray y,
                       OpaqueNDArray z) {
  reduce3(opNum, x, extraParams, y, z, nullptr, false);
}

void execReduce3Tad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray y,
                    OpaqueNDArray z, OpaqueNDArray dimension) {
  reduce3(opNum, x, extraParams, y, z, dimension, false);
}

void execReduce3All(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z,
                    OpaqueNDArray dimension, void *extraParams) {
  reduce3(opNum, x, extraParams, y, z, dimension, true);
}

////////////////////////////////////////////////////////////////////////
// random

void execRandom(sd::Pointer *extraPointers, int opNum, sd::Pointer state, OpaqueNDArray z, void *extraArguments) {
  randomGeneration(opNum, state, nullptr, nullptr, z, extraArguments);
}

void execRandom2(sd::Pointer *extraPointers, int opNum, sd::Pointer state, OpaqueNDArray x, OpaqueNDArray z,
                 void *extraArguments) {
  randomGeneration(opNum, state, x, nullptr, z, extraArguments);
}

void execRandom3(sd::Pointer *extraPointers, int opNum, sd::Pointer state, OpaqueNDArray x, OpaqueNDArray y,
                 OpaqueNDArray z, void *extraArguments) {
  randomGeneration(opNum, state, x, y, z, extraArguments);
}

#endif  // SD_TPU
