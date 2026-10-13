/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/NDArray.h>
#include <execution/AffinityManager.h>
#include <execution/LaunchContext.h>
#include <execution/vulkan/VulkanDeviceScope.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <helpers/ShuffleSlotPlan.h>
#include <helpers/shape.h>
#include <legacy/NativeOps.h>
#include <ops/declarable/headers/legacy_indexing.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <vector>


namespace {

using sd::graph::VulkanExecutionStream;

VulkanExecutionStream* resolveIndexingStream(sd::Pointer* extraPointers,
                                             sd::LaunchContext* launchContext,
                                             int deviceId) {
  void* contextOwned = vulkanExecutionStream(launchContext);
  VulkanExecutionStream* stream = nullptr;
  if (extraPointers != nullptr && extraPointers[1] != nullptr) {
    stream = VulkanExecutionStream::fromOpaque(extraPointers[1], false);
  } else if (launchContext != nullptr && contextOwned != nullptr) {
    stream = VulkanExecutionStream::fromOpaque(contextOwned, false);
  } else {
    stream = VulkanExecutionStream::defaultExecution(deviceId);
  }

  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != deviceId) {
    THROW_EXCEPTION(
        "Vulkan indexed-TAD movement could not resolve an active "
        "exact-device execution stream");
  }
  return stream;
}

void requireLogicalShapeMatch(sd::NDArray* source,
                              sd::NDArray* destination,
                              const char* operation) {
  if (source->rankOf() != destination->rankOf()) {
    std::string message(operation);
    message += ": source and destination ranks differ";
    THROW_EXCEPTION(message.c_str());
  }

  for (int dimension = 0; dimension < source->rankOf(); ++dimension) {
    if (source->sizeAt(dimension) != destination->sizeAt(dimension)) {
      std::string message(operation);
      message += ": source and destination shapes differ";
      THROW_EXCEPTION(message.c_str());
    }
  }
}

// The shuffle's in-place form: x and z are one view (same storage, offset,
// shape and strides) - exactly the legacy_shuffle descriptor's one-payload
// test (VulkanSegmentRecorder sameExactView), so the composed slot ids and the
// recorded stages agree. Callers have already matched the logical shapes.
bool sameStorageView(sd::NDArray* source, sd::NDArray* destination) {
  if (source->getDataBuffer() != destination->getDataBuffer() ||
      source->offset() != destination->offset()) {
    return false;
  }
  for (int dimension = 0; dimension < source->rankOf(); ++dimension) {
    if (source->strideAt(dimension) != destination->strideAt(dimension)) {
      return false;
    }
  }
  return true;
}

void requireDeviceArray(sd::NDArray* array, int deviceId, const char* role) {
  if (array == nullptr || array->getDataBuffer() == nullptr) {
    std::string message("Vulkan indexed-TAD movement requires a valid ");
    message += role;
    message += " array";
    THROW_EXCEPTION(message.c_str());
  }
  if (array->lengthOf() > 0 && array->specialBuffer() == nullptr) {
    std::string message("Vulkan indexed-TAD movement requires a device-resident ");
    message += role;
    message += " buffer";
    THROW_EXCEPTION(message.c_str());
  }
  if (array->getDataBuffer()->deviceId() != deviceId) {
    std::string message("Vulkan indexed-TAD movement ");
    message += role;
    message += " arrays must belong to the execution device";
    THROW_EXCEPTION(message.c_str());
  }
}

void requireDimensions(sd::NDArray* array,
                       const std::vector<sd::LongType>& dimensions,
                       const char* operation) {
  if (dimensions.empty()) {
    std::string message(operation);
    message += ": dimensions must not be empty";
    THROW_EXCEPTION(message.c_str());
  }

  std::vector<bool> seen(static_cast<size_t>(array->rankOf()), false);
  for (const auto dimension : dimensions) {
    if (dimension < 0 || dimension >= array->rankOf()) {
      std::string message(operation);
      message += ": dimension is outside the array rank";
      THROW_EXCEPTION(message.c_str());
    }
    const auto index = static_cast<size_t>(dimension);
    if (seen[index]) {
      std::string message(operation);
      message += ": dimensions must not contain duplicates";
      THROW_EXCEPTION(message.c_str());
    }
    seen[index] = true;
  }
}

std::vector<sd::LongType> sharedDimensions(OpaqueNDArray dimension) {
  if (dimension == nullptr || dimension->dataType() != sd::DataType::INT64) {
    THROW_EXCEPTION("Vulkan shuffle dimensions must be an INT64 vector");
  }
  if (dimension->rankOf() != 1 || dimension->lengthOf() <= 0) {
    THROW_EXCEPTION(
        "Vulkan shuffle follows the NativeOps shared dimension-vector contract");
  }

  auto* values = static_cast<sd::NDArray*>(dimension);
  std::vector<sd::LongType> result;
  result.reserve(static_cast<size_t>(dimension->lengthOf()));
  for (sd::LongType index = 0; index < dimension->lengthOf(); ++index) {
    result.push_back(values->e<sd::LongType>(index));
  }
  return result;
}

sd::LongType indexedItemCount(
    sd::NDArray* array,
    const std::vector<sd::LongType>& dimensions) {
  if (array->rankOf() == 1) return array->lengthOf();

  sd::LongType tadLength = 1;
  for (const auto dimension : dimensions) {
    const auto dimensionSize =
        array->sizeAt(static_cast<int>(dimension));
    if (dimensionSize <= 0 ||
        tadLength > std::numeric_limits<sd::LongType>::max() / dimensionSize) {
      THROW_EXCEPTION(
          "Vulkan shuffle TAD length exceeds the supported integer range");
    }
    tadLength *= dimensionSize;
  }

  if (array->lengthOf() % tadLength != 0) {
    THROW_EXCEPTION(
        "Vulkan shuffle dimensions do not define an integral TAD partition");
  }
  return array->lengthOf() / tadLength;
}

template <typename Op>
void executeIndexingDescriptor(
    sd::Pointer* extraPointers, const std::vector<sd::NDArray*>& inputs,
    const std::vector<sd::NDArray*>& outputs,
    const std::vector<sd::LongType>& integerArguments) {
  if (inputs.empty() || outputs.empty() || inputs[0] == nullptr ||
      inputs[0]->getDataBuffer() == nullptr) {
    THROW_EXCEPTION(
        "Vulkan indexed-TAD movement requires input and output tensors");
  }

  auto* launchContext = inputs[0]->getContext();
  if (launchContext == nullptr) {
    launchContext = sd::LaunchContext::defaultContext();
  }
  const int deviceId = inputs[0]->getDataBuffer()->deviceId();
  auto* stream =
      resolveIndexingStream(extraPointers, launchContext, deviceId);

  for (auto* input : inputs) {
    requireDeviceArray(input, deviceId, "input");
  }
  for (auto* output : outputs) {
    requireDeviceArray(output, deviceId, "output");
  }
  sd::NDArray::prepareSpecialUse(outputs, inputs);

  sd::graph::Context context(0);
  context.setInputArrays(static_cast<int>(inputs.size()),
                         const_cast<sd::NDArray**>(inputs.data()), false);
  context.setOutputArrays(static_cast<int>(outputs.size()),
                          const_cast<sd::NDArray**>(outputs.data()), false);
  context.setIArguments(integerArguments);

  Op descriptor;
  std::string errorMessage;
  const auto status = sd::graph::VulkanEagerExecutor::execute(
      descriptor.getOpHash(), context, *stream,
      sd::graph::GraphCompilationPolicy::standaloneEagerOp(), &errorMessage);
  if (status != sd::Status::OK) {
    if (errorMessage.empty()) {
      errorMessage = "Vulkan indexed-TAD emitter execution failed";
    }
    THROW_EXCEPTION(errorMessage.c_str());
  }

  sd::NDArray::registerSpecialUse(outputs, inputs);
}

template <typename Function>
void withIndexingErrors(Function&& function) {
  try {
    function();
  } catch (const std::exception& error) {
    auto* reference = sd::LaunchContext::defaultContext()->errorReference();
    reference->setErrorCode(1);
    reference->setErrorMessage(error.what());
  }
}

}  // namespace

void pullRows(sd::Pointer* extraPointers, OpaqueNDArray x, OpaqueNDArray z,
              sd::LongType n, OpaqueNDArray indexes,
              sd::LongType dimension) {
  withIndexingErrors([&] {
    if (x == nullptr || z == nullptr || indexes == nullptr) {
      THROW_EXCEPTION("Vulkan pullRows requires non-null arrays");
    }
    if (n < 0 || indexes->lengthOf() < n) {
      THROW_EXCEPTION(
          "Vulkan pullRows index count is outside the index tensor length");
    }
    if (n == 0) return;
    if (indexes->dataType() != sd::DataType::INT64) {
      THROW_EXCEPTION("Vulkan pullRows indexes must use INT64 storage");
    }
    if (x->dataType() != z->dataType()) {
      THROW_EXCEPTION(
          "Vulkan pullRows source and destination data types must match");
    }
    if (x->rankOf() < 1 || x->rankOf() > 2 ||
        z->rankOf() != x->rankOf()) {
      THROW_EXCEPTION(
          "Vulkan pullRows follows the established rank-1/2 NativeOps contract");
    }
    if (dimension < 0 || dimension >= x->rankOf() ||
        dimension >= z->rankOf()) {
      THROW_EXCEPTION("Vulkan pullRows dimension is outside the array rank");
    }

    if (x->rankOf() == 1) {
      if (z->lengthOf() != n) {
        THROW_EXCEPTION(
            "Vulkan pullRows rank-1 destination length must equal the index count");
      }
    } else if (dimension == 1) {
      if (z->sizeAt(0) != n || z->sizeAt(1) != x->sizeAt(1)) {
        THROW_EXCEPTION(
            "Vulkan pullRows destination shape does not match retained rows");
      }
    } else if (dimension == 0) {
      if (z->sizeAt(0) != x->sizeAt(0) || z->sizeAt(1) != n) {
        THROW_EXCEPTION(
            "Vulkan pullRows destination shape does not match retained columns");
      }
    } else {
      THROW_EXCEPTION(
          "Vulkan pullRows rank-2 dimension must be zero or one");
    }

    executeIndexingDescriptor<sd::ops::legacy_pull_rows>(
        extraPointers, {x, indexes}, {z}, {n, dimension});
  });
}

// Same contract as CPU and CUDA (helpers/ShuffleSlotPlan.h): for r in order,
// when map[r] >= 0, slot r of x is swapped with slot map[r] of z. When x and z
// are one view this is the in-place shuffle; otherwise it is the legacy
// two-array swap, which writes BOTH x and z exactly like the CPU
// shuffleGeneric and the CUDA pack/unpackShuffleSlots kernels. The ordered
// swaps of ANY valid map (overlapping or chained included) are composed on
// the host over the map (index metadata only) into per-array slot moves over
// [x slots..., z slots...]; the legacy_shuffle descriptor (inputs x, z, moves;
// outputs x, z - here the very same arrays, so both are written on the
// device) packs every moved slot into device scratch and unpacks it into its
// destination with grid-stride stages over all moved TAD elements, so no two
// invocations ever touch the same slot in an order-dependent way.
void shuffle(sd::Pointer* extras, OpaqueNDArrayArr x, OpaqueNDArrayArr z,
             int N, OpaqueNDArray dimension, OpaqueNDArray shuffleMap) {
  withIndexingErrors([&] {
    if (N <= 0) return;
    if (x == nullptr || z == nullptr || shuffleMap == nullptr) {
      THROW_EXCEPTION("shuffle requires non-null arrays");
    }

    std::string error;
    std::vector<int> map;
    if (!sd::shuffle_plan::readShuffleMap(shuffleMap, map, error)) {
      THROW_EXCEPTION(error.c_str());
    }
    const auto dimensions = sharedDimensions(dimension);

    // Validate and plan every array before any device work, so a rejected map
    // leaves all arrays untouched.
    std::vector<std::vector<sd::LongType>> plannedMoves(static_cast<size_t>(N));
    for (int arrayIndex = 0; arrayIndex < N; ++arrayIndex) {
      auto* source = x[arrayIndex];
      auto* destination = z[arrayIndex];
      if (source == nullptr || destination == nullptr) {
        THROW_EXCEPTION("shuffle requires non-null arrays");
      }
      if (source->dataType() != destination->dataType()) {
        THROW_EXCEPTION("shuffle source and destination data types differ");
      }
      requireLogicalShapeMatch(source, destination, "Vulkan shuffle");
      requireDimensions(source, dimensions, "Vulkan shuffle");
      if (source->lengthOf() == 0) continue;

      const auto slots = indexedItemCount(source, dimensions);
      const bool inPlace = sameStorageView(source, destination);
      if (!sd::shuffle_plan::composeShuffleMoves(
              map, slots, inPlace,
              plannedMoves[static_cast<size_t>(arrayIndex)], error)) {
        THROW_EXCEPTION(error.c_str());
      }
      for (const auto slot : plannedMoves[static_cast<size_t>(arrayIndex)]) {
        if (slot > static_cast<sd::LongType>(std::numeric_limits<int>::max())) {
          THROW_EXCEPTION(
              "Vulkan shuffle slot id exceeds the INT32 move-vector range");
        }
      }
    }

    // Every moved array goes into ONE legacy_shuffle descriptor execution, so
    // the whole shuffle is one recorded capture and one submission whatever
    // the array count. legacy_shuffle is a GENERAL_STAGES op
    // (VulkanGeneralPlanner::buildShuffle): it records per-array pack/unpack
    // stages that each bind at most four storage buffers, so the array count
    // is bounded by neither an input cap nor the device's descriptor limit.
    std::vector<std::unique_ptr<sd::NDArray>> moveArrays;
    std::vector<int> movedArrays;
    for (int arrayIndex = 0; arrayIndex < N; ++arrayIndex) {
      const auto& planned = plannedMoves[static_cast<size_t>(arrayIndex)];
      if (planned.empty()) continue;
      auto* source = x[arrayIndex];
      if (source->getDataBuffer() == nullptr) {
        THROW_EXCEPTION("Vulkan shuffle requires a valid source array");
      }

      // The move vector is allocated on the source's device so the descriptor
      // binds it next to the payload; the constructor syncs it to the device.
      std::vector<sd::LongType> moveShape(
          1, static_cast<sd::LongType>(planned.size()));
      std::vector<double> moveValues(planned.begin(), planned.end());
      auto* launchContext = source->getContext() != nullptr
                                ? source->getContext()
                                : sd::LaunchContext::defaultContext();
      {
        sd::VulkanDeviceScope device(source->getDataBuffer()->deviceId(),
                                     "Vulkan shuffle");
        moveArrays.emplace_back(new sd::NDArray('c', moveShape, moveValues,
                                                sd::DataType::INT32,
                                                launchContext));
      }
      movedArrays.push_back(arrayIndex);
    }

    if (movedArrays.empty()) return;

    const size_t movedCount = movedArrays.size();
    std::vector<sd::NDArray*> xs;
    std::vector<sd::NDArray*> zs;
    std::vector<sd::NDArray*> moves;
    xs.reserve(movedCount);
    zs.reserve(movedCount);
    moves.reserve(movedCount);
    std::vector<sd::LongType> integerArguments(
        1, static_cast<sd::LongType>(movedCount));
    integerArguments.reserve(1 + movedCount * (1 + dimensions.size()));
    for (size_t index = 0; index < movedCount; ++index) {
      const int arrayIndex = movedArrays[index];
      xs.push_back(x[arrayIndex]);
      zs.push_back(z[arrayIndex]);
      moves.push_back(moveArrays[index].get());
      integerArguments.push_back(static_cast<sd::LongType>(dimensions.size()));
      integerArguments.insert(integerArguments.end(), dimensions.begin(),
                              dimensions.end());
    }

    // Inputs x, z, moves; outputs x, z - the same arrays, so the device
    // writes both in place (the in-place form leaves output z untouched: it
    // is x itself).
    std::vector<sd::NDArray*> inputs(xs);
    inputs.insert(inputs.end(), zs.begin(), zs.end());
    inputs.insert(inputs.end(), moves.begin(), moves.end());
    std::vector<sd::NDArray*> outputs(xs);
    outputs.insert(outputs.end(), zs.begin(), zs.end());
    executeIndexingDescriptor<sd::ops::legacy_shuffle>(
        extras, inputs, outputs, integerArguments);
  });
}


#endif  // SD_VULKAN && HAVE_VULKAN
