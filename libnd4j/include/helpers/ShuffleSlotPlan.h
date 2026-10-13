/* ******************************************************************************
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
// Host-side planning shared by every backend's NativeOps::shuffle (CPU, CUDA, Vulkan).
//
// Legacy contract: for r = 0 .. slots - 1 in order, when map[r] >= 0, slot r of x is swapped with
// slot map[r] of z. A slot is a TAD, or one element of a rank-1 array. Swaps that share a slot are
// order-dependent (overlapping or chained maps), so no backend runs them concurrently. Instead the
// ordered swaps are composed here, over the map only (index metadata, never payload), into the final
// origin of every slot. The result is a move list [sources..., destinations...]: every displaced
// slot is packed once into scratch and unpacked once into its destination, which is order-free and
// therefore safe to run fully in parallel on any device.
//
// Slot ids: when x and z are the same view (in place), z slot t is x slot t and ids are [0, slots).
// Otherwise z slot t has id slots + t, so ids are [0, 2 * slots).
//
// Header-only on purpose: the Vulkan backend build excludes most helper implementation sources.
//
#ifndef LIBND4J_SHUFFLESLOTPLAN_H
#define LIBND4J_SHUFFLESLOTPLAN_H

#include <array/NDArray.h>
#include <array/TadPack.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/shape.h>
#include <system/common.h>

#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace sd {
// Not named `shuffle`: translation units with `using namespace sd;` also see the global NativeOps
// shuffle() entry point.
namespace shuffle_plan {

// Reads the shuffle map honouring its shape and strides (the map may itself be a view). The map is
// index metadata consumed on the host; syncToHost copies only when the device copy is newer.
inline bool readShuffleMap(NDArray *shuffleMap, std::vector<int> &values, std::string &error) {
  if (shuffleMap == nullptr) {
    error = "shuffle requires non-null arrays";
    return false;
  }
  if (shuffleMap->dataType() != DataType::INT32) {
    error = "shuffle map must use INT32 storage";
    return false;
  }
  const LongType length = shuffleMap->lengthOf();
  values.assign(static_cast<size_t>(length > 0 ? length : 0), -1);
  if (length <= 0) return true;

  shuffleMap->syncToHost();
  const int *buffer = shuffleMap->bufferAsT<int>();
  const LongType *mapShapeInfo = shuffleMap->shapeInfo();
  const LongType mapRank = shape::rank(mapShapeInfo);
  const LongType *mapShape = shape::shapeOf(mapShapeInfo);
  const LongType *mapStride = shape::stride(mapShapeInfo);
  for (LongType position = 0; position < length; ++position) {
    LongType coords[SD_MAX_RANK];
    LongType offset;
    INDEX2COORDS(position, mapRank, mapShape, coords);
    COORDS2INDEX(mapRank, mapStride, coords, offset);
    values[static_cast<size_t>(position)] = buffer[offset];
  }
  return true;
}

// One consistent rejection for every backend: a map shorter than the shuffled slots, or any entry
// r < slots naming a slot outside [0, slots). Negative entries mean "no swap" and are valid.
inline bool validateShuffleTargets(const std::vector<int> &map, LongType slots, std::string &error) {
  if (static_cast<LongType>(map.size()) < slots) {
    error = "shuffle map is shorter than the number of shuffled slots";
    return false;
  }
  for (LongType r = 0; r < slots; ++r) {
    const int target = map[static_cast<size_t>(r)];
    if (target >= 0 && static_cast<LongType>(target) >= slots) {
      error = std::string("shuffle target ") + std::to_string(target) + " is outside the slot range " +
              std::to_string(slots);
      return false;
    }
  }
  return true;
}

// x and z are the same view: same storage, shape and strides. The data pointers are the backend's
// own view pointers (already offset), so two views of one buffer at different offsets are distinct.
inline bool shuffleIsInPlace(const void *xData, const LongType *xShapeInfo, const void *zData,
                             const LongType *zShapeInfo) {
  return xData == zData && shape::haveSameShapeAndStrides(xShapeInfo, zShapeInfo);
}

// Composes the ordered swaps into moves = [sources..., destinations...] (moveCount = moves.size() / 2).
// Validates the targets first, so a rejected map never produces a partial plan.
inline bool composeShuffleMoves(const std::vector<int> &map, LongType slots, bool inPlace,
                                std::vector<LongType> &moves, std::string &error) {
  moves.clear();
  if (!validateShuffleTargets(map, slots, error)) return false;

  const LongType totalSlots = inPlace ? slots : 2 * slots;
  // origin[s]: the slot whose original contents end up in slot s.
  std::vector<LongType> origin(static_cast<size_t>(totalSlots));
  std::iota(origin.begin(), origin.end(), static_cast<LongType>(0));
  for (LongType r = 0; r < slots; ++r) {
    const int target = map[static_cast<size_t>(r)];
    if (target < 0) continue;
    const LongType zSlot = inPlace ? static_cast<LongType>(target) : slots + static_cast<LongType>(target);
    std::swap(origin[static_cast<size_t>(r)], origin[static_cast<size_t>(zSlot)]);
  }

  for (LongType s = 0; s < totalSlots; ++s) {
    if (origin[static_cast<size_t>(s)] != s) moves.push_back(origin[static_cast<size_t>(s)]);
  }
  const size_t moveCount = moves.size();
  if (moveCount == 0) return true;
  moves.reserve(2 * moveCount);
  for (LongType s = 0; s < totalSlots; ++s) {
    if (origin[static_cast<size_t>(s)] != s) moves.push_back(s);
  }
  return true;
}

// Slot layout of one x/z pair for the TadPack-based backends (CPU, CUDA). Rank-1 arrays shuffle their
// elements (no TAD packs); higher ranks shuffle the TADs along `dimensions`.
struct ShuffleSlotLayout {
  std::shared_ptr<TadPack> xPack;
  std::shared_ptr<TadPack> zPack;
  LongType slots = 0;
  LongType slotLength = 1;
};

inline bool resolveShuffleSlotLayout(NDArray *x, NDArray *z, LongType *dimensions, LongType dimensionLength,
                                     ShuffleSlotLayout &layout, std::string &error) {
  layout = ShuffleSlotLayout{};
  if (x == nullptr || z == nullptr) {
    error = "shuffle requires non-null arrays";
    return false;
  }
  if (x->dataType() != z->dataType()) {
    error = "shuffle source and destination data types differ";
    return false;
  }
  if (x->rankOf() != z->rankOf()) {
    error = "shuffle source and destination ranks differ";
    return false;
  }
  if (x->lengthOf() == 0) return true;

  if (x->rankOf() == 1) {
    if (z->lengthOf() != x->lengthOf()) {
      error = "shuffle rank-1 source and destination lengths differ";
      return false;
    }
    layout.slots = x->lengthOf();
    layout.slotLength = 1;
    return true;
  }

  if (dimensions == nullptr || dimensionLength <= 0) {
    error = "shuffle requires TAD dimensions for arrays of rank above one";
    return false;
  }
  layout.xPack = ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), dimensions, dimensionLength);
  layout.zPack = ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(), dimensions, dimensionLength);
  layout.slots = layout.xPack->numberOfTads();
  layout.slotLength = shape::length(layout.xPack->primaryShapeInfo());
  if (layout.zPack->numberOfTads() != layout.slots ||
      shape::length(layout.zPack->primaryShapeInfo()) != layout.slotLength) {
    error = "shuffle source and destination TAD layouts differ";
    return false;
  }
  return true;
}

}  // namespace shuffle_plan
}  // namespace sd

#endif  // LIBND4J_SHUFFLESLOTPLAN_H
