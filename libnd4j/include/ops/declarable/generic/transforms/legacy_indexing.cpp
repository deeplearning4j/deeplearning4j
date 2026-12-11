/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <system/op_boilerplate.h>

#include <array/ArrayOptions.h>
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/shape.h>
#include <ops/declarable/headers/legacy_indexing.h>

#include <memory>
#include <vector>

namespace sd {
namespace ops {
namespace {

bool sameLogicalShape(const sd::LongType* left, const sd::LongType* right) {
  const auto leftRank = shape::rank(left);
  if (leftRank != shape::rank(right)) return false;

  const auto* leftShape = shape::shapeOf(left);
  const auto* rightShape = shape::shapeOf(right);
  for (sd::LongType dimension = 0; dimension < leftRank; ++dimension) {
    if (leftShape[dimension] != rightShape[dimension]) return false;
  }
  return true;
}

void requireDimensionVector(NDArray* array,
                            const std::vector<sd::LongType>& dimensions,
                            const char* operation) {
  REQUIRE_TRUE(!dimensions.empty(), 0, "%s: dimensions must not be empty",
               operation);

  std::vector<bool> seen(static_cast<size_t>(array->rankOf()), false);
  for (const auto dimension : dimensions) {
    REQUIRE_TRUE(dimension >= 0 && dimension < array->rankOf(), 0,
                 "%s: dimension %lld is outside rank %i", operation,
                 static_cast<long long>(dimension), array->rankOf());
    REQUIRE_TRUE(!seen[static_cast<size_t>(dimension)], 0,
                 "%s: dimension %lld is repeated", operation,
                 static_cast<long long>(dimension));
    seen[static_cast<size_t>(dimension)] = true;
  }
}

// Gather-family out-of-range contract: clamp into [0, extent - 1]; negative
// indices are not wrapped. Callers guarantee extent > 0 whenever count > 0.
SD_INLINE sd::LongType clampLegacyPullIndex(sd::LongType value,
                                            sd::LongType extent) {
  return value < 0 ? 0 : (value >= extent ? extent - 1 : value);
}

template <typename T>
void pullIndexedElements(NDArray* source, NDArray* destination,
                         const NDArray* indexes, sd::LongType count) {
  const auto* sourceBuffer = source->bufferAsT<T>();
  auto* destinationBuffer = destination->bufferAsT<T>();
  auto* mutableIndexes = const_cast<NDArray*>(indexes);
  const auto* indexBuffer = mutableIndexes->bufferAsT<sd::LongType>();
  const auto* sourceShapeInfo = source->shapeInfo();
  const auto* destinationShapeInfo = destination->shapeInfo();
  const auto* sourceShape = shape::shapeOf(sourceShapeInfo);
  const auto* destinationShape = shape::shapeOf(destinationShapeInfo);
  const auto* sourceStride = shape::stride(sourceShapeInfo);
  const auto* destinationStride = shape::stride(destinationShapeInfo);
  const auto sourceLength = shape::length(sourceShapeInfo);
  const auto indexRank = mutableIndexes->rankOf();
  const auto* indexShapeInfo = mutableIndexes->shapeInfo();
  const auto* indexShape = shape::shapeOf(indexShapeInfo);
  const auto* indexStride = shape::stride(indexShapeInfo);

  for (sd::LongType pullIndex = 0; pullIndex < count; ++pullIndex) {
    sd::LongType indexCoordinates[SD_MAX_RANK];
    sd::LongType sourceCoordinates[SD_MAX_RANK];
    sd::LongType destinationCoordinates[SD_MAX_RANK];
    sd::LongType indexOffset;
    sd::LongType sourceOffset;
    sd::LongType destinationOffset;

    INDEX2COORDS(pullIndex, indexRank, indexShape, indexCoordinates);
    COORDS2INDEX(indexRank, indexStride, indexCoordinates, indexOffset);
    const auto sourceElement =
        clampLegacyPullIndex(indexBuffer[indexOffset], sourceLength);
    INDEX2COORDS(sourceElement, 1, sourceShape, sourceCoordinates);
    COORDS2INDEX(1, sourceStride, sourceCoordinates, sourceOffset);
    INDEX2COORDS(pullIndex, 1, destinationShape,
                 destinationCoordinates);
    COORDS2INDEX(1, destinationStride, destinationCoordinates,
                 destinationOffset);
    destinationBuffer[destinationOffset] = sourceBuffer[sourceOffset];
  }
}

template <typename T>
void pullIndexedTads(
    NDArray* source, NDArray* destination, const NDArray* indexes,
    sd::LongType count, const std::shared_ptr<sd::TadPack>& sourceTads,
    const std::shared_ptr<sd::TadPack>& destinationTads) {
  const auto* sourceBuffer = source->bufferAsT<T>();
  auto* destinationBuffer = destination->bufferAsT<T>();
  auto* mutableIndexes = const_cast<NDArray*>(indexes);
  const auto* indexBuffer = mutableIndexes->bufferAsT<sd::LongType>();
  const auto indexRank = mutableIndexes->rankOf();
  const auto* indexShapeInfo = mutableIndexes->shapeInfo();
  const auto* indexShape = shape::shapeOf(indexShapeInfo);
  const auto* indexStride = shape::stride(indexShapeInfo);

  const auto* sourceTadShapeInfo = sourceTads->primaryShapeInfo();
  const auto* destinationTadShapeInfo = destinationTads->primaryShapeInfo();
  const auto* sourceTadOffsets = sourceTads->primaryOffsets();
  const auto* destinationTadOffsets = destinationTads->primaryOffsets();

  const auto tadLength = shape::length(sourceTadShapeInfo);
  const auto sourceTadRank = shape::rank(sourceTadShapeInfo);
  const auto destinationTadRank = shape::rank(destinationTadShapeInfo);
  const auto* sourceTadShape = shape::shapeOf(sourceTadShapeInfo);
  const auto* destinationTadShape = shape::shapeOf(destinationTadShapeInfo);
  const auto* sourceTadStride = shape::stride(sourceTadShapeInfo);
  const auto* destinationTadStride = shape::stride(destinationTadShapeInfo);
  const auto sourceTadCount = sourceTads->numberOfTads();

  for (sd::LongType pullIndex = 0; pullIndex < count; ++pullIndex) {
    sd::LongType indexCoordinates[SD_MAX_RANK];
    sd::LongType indexOffset;
    INDEX2COORDS(pullIndex, indexRank, indexShape, indexCoordinates);
    COORDS2INDEX(indexRank, indexStride, indexCoordinates, indexOffset);
    const auto sourceTad =
        clampLegacyPullIndex(indexBuffer[indexOffset], sourceTadCount);
    const auto sourceBase = sourceTadOffsets[sourceTad];
    const auto destinationBase = destinationTadOffsets[pullIndex];

    for (sd::LongType element = 0; element < tadLength; ++element) {
      sd::LongType sourceCoordinates[SD_MAX_RANK];
      sd::LongType destinationCoordinates[SD_MAX_RANK];
      sd::LongType sourceOffset;
      sd::LongType destinationOffset;

      INDEX2COORDS(element, sourceTadRank, sourceTadShape,
                   sourceCoordinates);
      COORDS2INDEX(sourceTadRank, sourceTadStride, sourceCoordinates,
                   sourceOffset);
      INDEX2COORDS(element, destinationTadRank, destinationTadShape,
                   destinationCoordinates);
      COORDS2INDEX(destinationTadRank, destinationTadStride,
                   destinationCoordinates, destinationOffset);

      destinationBuffer[destinationBase + destinationOffset] =
          sourceBuffer[sourceBase + sourceOffset];
    }
  }
}

// Offset of element `element` of slot `slot` (view-safe: logical coordinates
// through the slot shape/strides). Without TAD offsets the slot is one element
// of a rank-1 array described by slotShapeInfo.
SD_INLINE sd::LongType shuffleSlotElementOffset(
    const sd::LongType* slotShapeInfo, const sd::LongType* tadOffsets,
    sd::LongType slot, sd::LongType element) {
  const auto rank = shape::rank(slotShapeInfo);
  const auto* slotShape = shape::shapeOf(slotShapeInfo);
  const auto* slotStride = shape::stride(slotShapeInfo);
  sd::LongType coordinates[SD_MAX_RANK];
  sd::LongType offset;
  if (tadOffsets == nullptr) {
    INDEX2COORDS(slot, rank, slotShape, coordinates);
    COORDS2INDEX(rank, slotStride, coordinates, offset);
    return offset;
  }
  INDEX2COORDS(element, rank, slotShape, coordinates);
  COORDS2INDEX(rank, slotStride, coordinates, offset);
  return tadOffsets[slot] + offset;
}

// Reads the INT32 slot-move vector [sources..., destinations...] honouring its
// own view.
std::vector<sd::LongType> readSlotMoves(NDArray* moves) {
  std::vector<sd::LongType> values(static_cast<size_t>(moves->lengthOf()));
  if (values.empty()) return values;
  const auto* buffer = moves->bufferAsT<int>();
  const auto* movesShapeInfo = moves->shapeInfo();
  const auto rank = shape::rank(movesShapeInfo);
  const auto* movesShape = shape::shapeOf(movesShapeInfo);
  const auto* movesStride = shape::stride(movesShapeInfo);
  for (sd::LongType position = 0; position < moves->lengthOf(); ++position) {
    sd::LongType coordinates[SD_MAX_RANK];
    sd::LongType offset;
    INDEX2COORDS(position, rank, movesShape, coordinates);
    COORDS2INDEX(rank, movesStride, coordinates, offset);
    values[static_cast<size_t>(position)] = buffer[offset];
  }
  return values;
}

// Exact same view: same first element, same logical shape and strides.
bool sameShuffleView(NDArray* left, NDArray* right) {
  return left->buffer() == right->buffer() &&
         shape::haveSameShapeAndStrides(left->shapeInfo(), right->shapeInfo());
}

// The slot geometry of one shuffled array: a TAD per slot along the encoded
// dimensions (TadPack order), or one element per slot of a rank-1 array
// (tadOffsets == nullptr, shapeInfo = the array's own view).
struct ShuffleSlotView {
  std::shared_ptr<sd::TadPack> pack;
  const sd::LongType* shapeInfo = nullptr;
  const sd::LongType* tadOffsets = nullptr;
};

ShuffleSlotView shuffleSlotView(NDArray* array,
                                std::vector<sd::LongType>& dimensions) {
  ShuffleSlotView view;
  view.shapeInfo = array->shapeInfo();
  if (array->rankOf() > 1) {
    view.pack = ConstantTadHelper::getInstance().tadForDimensions(
        array->shapeInfo(), &dimensions);
    view.shapeInfo = view.pack->primaryShapeInfo();
    view.tadOffsets = view.pack->primaryOffsets();
  }
  return view;
}

// destination = source over the logical shape (each through its own strides),
// in parallel over all elements.
template <typename T>
void copyShuffleView(NDArray* source, NDArray* destination) {
  const auto* sourceBuffer = source->bufferAsT<T>();
  auto* destinationBuffer = destination->bufferAsT<T>();
  const auto* sourceShapeInfo = source->shapeInfo();
  const auto rank = shape::rank(sourceShapeInfo);
  const auto* logicalShape = shape::shapeOf(sourceShapeInfo);
  const auto* sourceStride = shape::stride(sourceShapeInfo);
  const auto* destinationStride = shape::stride(destination->shapeInfo());
  auto copy = PRAGMA_THREADS_FOR {
    for (auto element = start; element < stop; element += increment) {
      sd::LongType coordinates[SD_MAX_RANK];
      sd::LongType sourceOffset;
      sd::LongType destinationOffset;
      INDEX2COORDS(element, rank, logicalShape, coordinates);
      COORDS2INDEX(rank, sourceStride, coordinates, sourceOffset);
      COORDS2INDEX(rank, destinationStride, coordinates, destinationOffset);
      destinationBuffer[destinationOffset] = sourceBuffer[sourceOffset];
    }
  };
  samediff::Threads::parallel_for(copy, 0, source->lengthOf());
}

// One array's legacy shuffle over the slot id space [x slots..., z slots...]
// (helpers/ShuffleSlotPlan.h): slot id s < slots is x slot s, otherwise z slot
// s - slots. When x and z are one payload (the in-place NativeOps form) every
// id is an x slot. moves = [sources..., destinations...].
//
//   1. gather   staged[m, e] = slot moves[m], element e  (read from x / z)
//   2. copy     xOutput = x, zOutput = z when an output is not its input's view
//   3. scatter  slot moves[moveCount + m], element e = staged[m, e]
//               (written to xOutput / zOutput)
//   4. one payload: zOutput = xOutput when zOutput is a distinct view
//
// Every phase is order-free and runs in parallel (samediff::Threads) over all
// moved TAD elements; the gather finishes before anything is written, so the
// result is exact when outputs alias their inputs (the NativeOps case).
// Destination ids are distinct (validated), so the scatter never races.
template <typename T>
void applyShuffleMoves(NDArray* x, NDArray* z, NDArray* xOutput,
                       NDArray* zOutput, bool onePayload,
                       const std::vector<sd::LongType>& moves,
                       const ShuffleSlotView& xView,
                       const ShuffleSlotView& zView,
                       const ShuffleSlotView& xOutputView,
                       const ShuffleSlotView& zOutputView,
                       sd::LongType slots, sd::LongType slotLength) {
  const auto moveCount = static_cast<sd::LongType>(moves.size() / 2);
  const auto total = moveCount * slotLength;
  const sd::LongType* sourceSlots = moves.data();
  const sd::LongType* destinationSlots = moves.data() + moveCount;

  // unique_ptr<T[]> rather than std::vector<T>: vector<bool> packs bits and
  // cannot take concurrent writes.
  std::unique_ptr<T[]> scratch(total > 0 ? new T[static_cast<size_t>(total)]
                                         : nullptr);
  T* staged = scratch.get();
  if (total > 0) {
    const auto* xBuffer = x->bufferAsT<T>();
    const auto* zBuffer = z->bufferAsT<T>();
    auto gather = PRAGMA_THREADS_FOR {
      for (auto linear = start; linear < stop; linear += increment) {
        const sd::LongType move = linear / slotLength;
        const sd::LongType element = linear - move * slotLength;
        const sd::LongType slot = sourceSlots[move];
        staged[linear] =
            slot < slots
                ? xBuffer[shuffleSlotElementOffset(xView.shapeInfo,
                                                   xView.tadOffsets, slot,
                                                   element)]
                : zBuffer[shuffleSlotElementOffset(zView.shapeInfo,
                                                   zView.tadOffsets,
                                                   slot - slots, element)];
      }
    };
    samediff::Threads::parallel_for(gather, 0, total);
  }

  if (!sameShuffleView(x, xOutput)) copyShuffleView<T>(x, xOutput);
  if (!onePayload && !sameShuffleView(z, zOutput)) copyShuffleView<T>(z, zOutput);

  if (total > 0) {
    auto* xOutputBuffer = xOutput->bufferAsT<T>();
    auto* zOutputBuffer = zOutput->bufferAsT<T>();
    auto scatter = PRAGMA_THREADS_FOR {
      for (auto linear = start; linear < stop; linear += increment) {
        const sd::LongType move = linear / slotLength;
        const sd::LongType element = linear - move * slotLength;
        const sd::LongType slot = destinationSlots[move];
        if (slot < slots) {
          xOutputBuffer[shuffleSlotElementOffset(xOutputView.shapeInfo,
                                                 xOutputView.tadOffsets, slot,
                                                 element)] = staged[linear];
        } else {
          zOutputBuffer[shuffleSlotElementOffset(zOutputView.shapeInfo,
                                                 zOutputView.tadOffsets,
                                                 slot - slots, element)] =
              staged[linear];
        }
      }
    };
    samediff::Threads::parallel_for(scatter, 0, total);
  }

  if (onePayload && !sameShuffleView(xOutput, zOutput)) {
    copyShuffleView<T>(xOutput, zOutput);
  }
}

}  // namespace

CUSTOM_OP_IMPL(legacy_pull_rows, 2, 1, false, 0, 2) {
  auto* source = INPUT_VARIABLE(0);
  auto* indexes = INPUT_VARIABLE(1);
  auto* destination = OUTPUT_VARIABLE(0);
  const auto count = INT_ARG(0);
  const auto dimension = INT_ARG(1);

  REQUIRE_TRUE(count >= 0, 0, "legacy_pull_rows: count must be non-negative");
  REQUIRE_TRUE(indexes->dataType() == DataType::INT64, 0,
               "legacy_pull_rows: indexes must use INT64 storage");
  REQUIRE_TRUE(indexes->lengthOf() >= count, 0,
               "legacy_pull_rows: indexes contain fewer than %lld entries",
               static_cast<long long>(count));
  REQUIRE_TRUE(source->dataType() == destination->dataType(), 0,
               "legacy_pull_rows: source and destination data types differ");
  REQUIRE_TRUE(source->rankOf() == 1 || source->rankOf() == 2, 0,
               "legacy_pull_rows: source rank must be 1 or 2");
  REQUIRE_TRUE(destination->rankOf() == source->rankOf(), 0,
               "legacy_pull_rows: source and destination ranks differ");
  REQUIRE_TRUE(dimension >= 0 && dimension < source->rankOf(), 0,
               "legacy_pull_rows: dimension %lld is outside source rank %i",
               static_cast<long long>(dimension), source->rankOf());

  // Out-of-range row ids are clamped into [0, extent - 1] by the copy loops
  // (gather-family contract), so only the metadata that makes the clamp
  // well-defined is validated here; index values are never rejected.
  //
  // This op body is the host implementation in every artifact that runs it
  // eagerly (the CUDA artifact compiles this TU with the host compiler and has
  // no device helper for it). The primary-use bracket below makes the host
  // buffers current and marks the destination host-written; it copies only
  // when the device copy is newer and is a no-op on CPU.
  if (source->rankOf() == 1) {
    REQUIRE_TRUE(destination->lengthOf() == count, 0,
                 "legacy_pull_rows: rank-1 destination length must equal count");
    REQUIRE_TRUE(count == 0 || source->lengthOf() > 0, 0,
                 "legacy_pull_rows: cannot pull %lld elements from an empty source",
                 static_cast<long long>(count));

    NDArray::preparePrimaryUse({destination}, {source, indexes});
    BUILD_SINGLE_SELECTOR(
        source->dataType(), pullIndexedElements,
        (source, destination, indexes, count), SD_COMMON_TYPES);
    NDArray::registerPrimaryUse({destination}, {source, indexes});
    return Status::OK;
  }

  std::vector<sd::LongType> tadDimensions{dimension};
  auto sourceTads = ConstantTadHelper::getInstance().tadForDimensions(
      source->shapeInfo(), &tadDimensions);
  auto destinationTads = ConstantTadHelper::getInstance().tadForDimensions(
      destination->shapeInfo(), &tadDimensions);

  REQUIRE_TRUE(sameLogicalShape(sourceTads->primaryShapeInfo(),
                                destinationTads->primaryShapeInfo()),
               0, "legacy_pull_rows: source and destination TAD shapes differ");
  REQUIRE_TRUE(destinationTads->numberOfTads() == count, 0,
               "legacy_pull_rows: destination TAD count must equal %lld",
               static_cast<long long>(count));
  REQUIRE_TRUE(count == 0 || sourceTads->numberOfTads() > 0, 0,
               "legacy_pull_rows: cannot pull %lld TADs from a source with no TADs",
               static_cast<long long>(count));

  NDArray::preparePrimaryUse({destination}, {source, indexes});
  BUILD_SINGLE_SELECTOR(
      source->dataType(), pullIndexedTads,
      (source, destination, indexes, count, sourceTads, destinationTads),
      SD_COMMON_TYPES);
  NDArray::registerPrimaryUse({destination}, {source, indexes});
  return Status::OK;
}

DECLARE_TYPES(legacy_pull_rows) {
  // The row ids (input 1) are an INDEX input (ADR-0166 "Input roles"), mirrored by the row's IndexMovement.
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 2, 2);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS})
      ->setAllowedInputTypes(1, DataType::INT64)
      ->setAllowedOutputTypes(0, {ALL_INTS, ALL_FLOATS})
      ->setSameMode(false);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT |
                               OP_TRAIT_GATHER |
                               OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_DATA_DEPENDENT);
}

DECLARE_SHAPE_FN(legacy_pull_rows) {
  REQUIRE_TRUE(inputShape != nullptr && inputShape->size() == 2, 0,
               "legacy_pull_rows shape inference requires two inputs");
  const auto* arguments = block.getIArguments();
  REQUIRE_TRUE(arguments != nullptr && arguments->size() == 2, 0,
               "legacy_pull_rows shape inference requires count and dimension");

  const auto* sourceShapeInfo = inputShape->at(0);
  const auto count = arguments->at(0);
  const auto dimension = arguments->at(1);
  const auto rank = shape::rank(sourceShapeInfo);

  REQUIRE_TRUE(count >= 0, 0,
               "legacy_pull_rows shape inference requires non-negative count");
  REQUIRE_TRUE(rank == 1 || rank == 2, 0,
               "legacy_pull_rows shape inference requires rank 1 or 2");
  REQUIRE_TRUE(dimension >= 0 && dimension < rank, 0,
               "legacy_pull_rows shape inference received an invalid dimension");

  std::vector<sd::LongType> outputShape;
  if (rank == 1) {
    outputShape = {count};
  } else if (dimension == 1) {
    outputShape = {count, shape::sizeAt(sourceShapeInfo, 1)};
  } else {
    outputShape = {shape::sizeAt(sourceShapeInfo, 0), count};
  }

  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
      ArrayOptions::dataType(sourceShapeInfo), shape::order(sourceShapeInfo),
      outputShape));
}

CUSTOM_OP_IMPL(legacy_shuffle, -1, -1, true, 0, -1) {
  const auto* integerArguments = block.getIArguments();
  REQUIRE_TRUE(integerArguments != nullptr && !integerArguments->empty(), 0,
               "legacy_shuffle: array count argument is required");
  const auto& arguments = *integerArguments;

  // The NativeOps::shuffle contract (x[i] slot r swapped with z[i] slot
  // map[r], in r order) as a descriptor; see headers/legacy_indexing.h.
  //   IArgs:   [N, (dimCount, dims...) x N]
  //   Inputs:  x [0, N), z [N, 2N), INT32 slot moves [2N, 3N)
  //   Outputs: x [0, N), z [N, 2N) (NativeOps passes them aliased to inputs)
  // Moves are [sources..., destinations...] over the slot id space
  // [x slots..., z slots...] (helpers/ShuffleSlotPlan.h: NativeOps composes the
  // ordered swaps of any valid map on the host). When x and z are one view
  // (in-place NativeOps) every id is an x slot and output z equals output x.
  // Slots are TADs along the encoded dimensions, or elements of a rank-1 array.
  const auto arrayCount = arguments[0];
  REQUIRE_TRUE(arrayCount > 0, 0,
               "legacy_shuffle: array count must be positive");
  const sd::LongType movesOffset = 2 * arrayCount;
  REQUIRE_TRUE(block.width() == static_cast<size_t>(3 * arrayCount), 0,
               "legacy_shuffle: expected %lld x arrays, %lld z arrays and %lld slot-move vectors",
               static_cast<long long>(arrayCount),
               static_cast<long long>(arrayCount),
               static_cast<long long>(arrayCount));

  size_t argumentOffset = 1;

  for (sd::LongType arrayIndex = 0; arrayIndex < arrayCount; ++arrayIndex) {
    REQUIRE_TRUE(argumentOffset < arguments.size(), 0,
                 "legacy_shuffle: missing dimension count for array %lld",
                 static_cast<long long>(arrayIndex));
    const auto dimensionCount = arguments[argumentOffset++];
    REQUIRE_TRUE(dimensionCount > 0, 0,
                 "legacy_shuffle: dimensions must not be empty");
    REQUIRE_TRUE(argumentOffset + static_cast<size_t>(dimensionCount) <=
                     arguments.size(),
                 0, "legacy_shuffle: truncated dimension vector");

    std::vector<sd::LongType> arrayDimensions(
        arguments.begin() + static_cast<ptrdiff_t>(argumentOffset),
        arguments.begin() +
            static_cast<ptrdiff_t>(argumentOffset + dimensionCount));
    argumentOffset += static_cast<size_t>(dimensionCount);

    auto* x = INPUT_VARIABLE(static_cast<int>(arrayIndex));
    auto* z = INPUT_VARIABLE(static_cast<int>(arrayCount + arrayIndex));
    auto* moves = INPUT_VARIABLE(static_cast<int>(movesOffset + arrayIndex));
    auto* xOutput = OUTPUT_VARIABLE(static_cast<int>(arrayIndex));
    auto* zOutput = OUTPUT_VARIABLE(static_cast<int>(arrayCount + arrayIndex));
    const auto payloadType = x->dataType();
    const auto zPayloadType = z->dataType();
    // Each output is its own input's array (NativeOps passes them aliased; the shape function gives each its
    // input's type), but x and z need not share a type: a slot moving between them converts at the store.
    REQUIRE_TRUE(xOutput->dataType() == payloadType && zOutput->dataType() == zPayloadType, 0,
                 "legacy_shuffle: each output must have its own input's data type");
    REQUIRE_TRUE(sameLogicalShape(x->shapeInfo(), z->shapeInfo()) &&
                     sameLogicalShape(x->shapeInfo(), xOutput->shapeInfo()) &&
                     sameLogicalShape(x->shapeInfo(), zOutput->shapeInfo()),
                 0, "legacy_shuffle: x, z and output shapes differ");
    requireDimensionVector(x, arrayDimensions, "legacy_shuffle");
    REQUIRE_TRUE(moves->dataType() == DataType::INT32 && moves->rankOf() <= 1 &&
                     moves->lengthOf() % 2 == 0,
                 0, "legacy_shuffle: slot moves must be an even-length INT32 vector");
    if (x->lengthOf() == 0) continue;

    NDArray::preparePrimaryUse({xOutput, zOutput}, {x, z, moves});

    // x and z as one view: the in-place form, whose ids address x slots only.
    const bool onePayload = sameShuffleView(x, z);
    const auto xView = shuffleSlotView(x, arrayDimensions);
    const auto zView = shuffleSlotView(z, arrayDimensions);
    const auto xOutputView = shuffleSlotView(xOutput, arrayDimensions);
    const auto zOutputView = shuffleSlotView(zOutput, arrayDimensions);
    sd::LongType slots = x->lengthOf();
    sd::LongType slotLength = 1;
    if (xView.pack != nullptr) {
      const auto tadCount = xView.pack->numberOfTads();
      for (const auto* view : {&zView, &xOutputView, &zOutputView}) {
        REQUIRE_TRUE(sameLogicalShape(xView.shapeInfo, view->shapeInfo) &&
                         view->pack->numberOfTads() == tadCount,
                     0, "legacy_shuffle: x, z and output TAD layouts differ");
      }
      slots = tadCount;
      slotLength = shape::length(xView.shapeInfo);
    }

    const auto slotMoves = readSlotMoves(moves);
    const auto moveCount = static_cast<sd::LongType>(slotMoves.size() / 2);
    const sd::LongType slotIds = onePayload ? slots : 2 * slots;
    REQUIRE_TRUE(moveCount <= slotIds, 0,
                 "legacy_shuffle: more slot moves than slots");
    std::vector<char> written(static_cast<size_t>(slotIds), 0);
    for (sd::LongType position = 0;
         position < static_cast<sd::LongType>(slotMoves.size()); ++position) {
      const auto slot = slotMoves[static_cast<size_t>(position)];
      REQUIRE_TRUE(slot >= 0 && slot < slotIds, 0,
                   "legacy_shuffle: slot move %lld is outside the slot range %lld",
                   static_cast<long long>(slot), static_cast<long long>(slotIds));
      if (position >= moveCount) {
        REQUIRE_TRUE(written[static_cast<size_t>(slot)] == 0, 0,
                     "legacy_shuffle: destination slot %lld is written twice",
                     static_cast<long long>(slot));
        written[static_cast<size_t>(slot)] = 1;
      }
    }

    if (zPayloadType == payloadType) {
      BUILD_SINGLE_SELECTOR(
          payloadType, applyShuffleMoves,
          (x, z, xOutput, zOutput, onePayload, slotMoves, xView, zView,
           xOutputView, zOutputView, slots, slotLength),
          SD_COMMON_TYPES);
    } else {
      // x and z of different types (never one payload: one view has one type). Each destination is
      // written in its own array's type from its source converted once into that type, and no element
      // that does not move ever round-trips through the other type (an INT64 x beside a FLOAT z keeps
      // every unmoved value exact). Both converted copies are taken before either pass writes, so an
      // output aliasing its input changes nothing the second pass reads:
      //   pass 1, in x's type:  sources (x, z->x's type), writes xOutput; its z-side writes land in
      //                         the discarded copy itself;
      //   pass 2, in z's type:  sources (x->z's type, z), writes zOutput; its x-side writes land in
      //                         the discarded copy itself.
      NDArray* zAsX = z->cast(payloadType);
      NDArray* xAsZ = x->cast(zPayloadType);
      NDArray::preparePrimaryUse({zAsX, xAsZ}, {zAsX, xAsZ});
      const auto zAsXView = shuffleSlotView(zAsX, arrayDimensions);
      const auto xAsZView = shuffleSlotView(xAsZ, arrayDimensions);
      BUILD_SINGLE_SELECTOR(
          payloadType, applyShuffleMoves,
          (x, zAsX, xOutput, zAsX, false, slotMoves, xView, zAsXView,
           xOutputView, zAsXView, slots, slotLength),
          SD_COMMON_TYPES);
      BUILD_SINGLE_SELECTOR(
          zPayloadType, applyShuffleMoves,
          (xAsZ, z, xAsZ, zOutput, false, slotMoves, xAsZView, zView,
           xAsZView, zOutputView, slots, slotLength),
          SD_COMMON_TYPES);
      delete zAsX;
      delete xAsZ;
    }

    NDArray::registerPrimaryUse({xOutput, zOutput}, {x, z, moves});
  }

  REQUIRE_TRUE(argumentOffset == arguments.size(), 0,
               "legacy_shuffle: unexpected trailing dimension arguments");
  return Status::OK;
}

DECLARE_TYPES(legacy_shuffle) {
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_INTS, ALL_FLOATS, DataType::BOOL})
      ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS, DataType::BOOL})
      ->setSameMode(false);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT |
                               OP_TRAIT_DATA_DEPENDENT);
}

DECLARE_SHAPE_FN(legacy_shuffle) {
  const auto* arguments = block.getIArguments();
  REQUIRE_TRUE(arguments != nullptr && !arguments->empty(), 0,
               "legacy_shuffle shape inference requires encoded dimensions");

  const auto arrayCount = arguments->at(0);
  REQUIRE_TRUE(arrayCount > 0, 0,
               "legacy_shuffle shape inference requires a positive array count");
  REQUIRE_TRUE(inputShape != nullptr &&
                   inputShape->size() == static_cast<size_t>(3 * arrayCount),
               0, "legacy_shuffle shape inference expects x arrays, z arrays and slot-move vectors");

  size_t argumentOffset = 1;
  for (sd::LongType arrayIndex = 0; arrayIndex < arrayCount; ++arrayIndex) {
    REQUIRE_TRUE(argumentOffset < arguments->size(), 0,
                 "legacy_shuffle shape inference is missing a dimension count");
    const auto dimensionCount = arguments->at(argumentOffset++);
    REQUIRE_TRUE(dimensionCount > 0, 0,
                 "legacy_shuffle shape inference requires non-empty dimensions");
    REQUIRE_TRUE(argumentOffset + static_cast<size_t>(dimensionCount) <=
                     arguments->size(),
                 0, "legacy_shuffle shape inference has truncated dimensions");
    argumentOffset += static_cast<size_t>(dimensionCount);
  }
  REQUIRE_TRUE(argumentOffset == arguments->size(), 0,
               "legacy_shuffle shape inference has trailing dimensions");

  // Outputs: x [0, N) shaped as the x inputs, then z [N, 2N) as the z inputs.
  auto result = SHAPELIST();
  for (sd::LongType outputIndex = 0; outputIndex < 2 * arrayCount; ++outputIndex) {
    result->push_back(ConstantShapeHelper::getInstance().createFromExisting(
        inputShape->at(static_cast<size_t>(outputIndex))));
  }
  return result;
}

}  // namespace ops
}  // namespace sd
