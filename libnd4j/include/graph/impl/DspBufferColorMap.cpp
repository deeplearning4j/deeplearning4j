/* ******************************************************************************
 *
 * Copyright (c) 2024-2026 Contributors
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

#include <graph/DspBufferColorMap.h>
#include <graph/DspBufferPool.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspDeviceDispatch.h>
#include <array/DataTypeUtils.h>
#include <helpers/ShapeUtils.h>
#include <execution/AffinityManager.h>
#include <execution/LaunchContext.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

namespace {

inline bool warmupDeviceAllowed(int device) {
  return dspHasDeviceMemory() ? (device >= 0) : true;
}

inline bool warmupStreamAllowed(void* stream) {
  return dspHasDeviceMemory() ? (stream != nullptr) : true;
}

inline bool warmupBufferMatchesDevice(DataBuffer* db, int device) {
  if (db == nullptr) return false;
  if (dspHasDeviceMemory()) {
    return db->special() != nullptr && db->deviceId() == device;
  }
  return db->primary() != nullptr;
}

}  // namespace

// ─── SlotLivenessData validation ─────────────────────────────────────────────

void SlotLivenessData::validate() const {
  if (totalOutputSlots <= 0) {
    THROW_EXCEPTION("SlotLivenessData::validate(): totalOutputSlots <= 0");
  }
  if (producerStep == nullptr || lastConsumerStep == nullptr) {
    THROW_EXCEPTION("SlotLivenessData::validate(): null producerStep or lastConsumerStep");
  }
  for (int i = 0; i < totalOutputSlots; i++) {
    if (producerStep[i] >= 0 && lastConsumerStep[i] >= 0) {
      if (producerStep[i] > lastConsumerStep[i]) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "SlotLivenessData::validate(): slot %d has producerStep=%d > lastConsumerStep=%d",
                 i, producerStep[i], lastConsumerStep[i]);
        THROW_EXCEPTION(msg);
      }
    }
  }
}

// ─── DspBufferColorMap ───────────────────────────────────────────────────────

DspBufferColorMap::DspBufferColorMap() {}

DspBufferColorMap::~DspBufferColorMap() {
  delete[] colorOf_;
  colorOf_ = nullptr;
}

void DspBufferColorMap::beginWarmup(const SlotLivenessData& liveness,
                                   const std::vector<bool>& eligible,
                                   std::vector<std::vector<int>> storageReaders,
                                   std::vector<int> aliasSource) {
  liveness.validate();
  const auto slots = static_cast<size_t>(liveness.totalOutputSlots);
  if (eligible.size() != slots || storageReaders.size() != slots || aliasSource.size() != slots)
    THROW_EXCEPTION("Warmup coloring eligibility size mismatch");
  reset();
  totalOutputSlots_ = liveness.totalOutputSlots;
  colorOf_ = new int[totalOutputSlots_];
  std::fill(colorOf_, colorOf_ + totalOutputSlots_, -1);
  appliedSlots_.assign(totalOutputSlots_, false);
  warmupEligible_ = eligible;
  warmupProducer_.assign(liveness.producerStep, liveness.producerStep + totalOutputSlots_);
  warmupReaders_ = std::move(storageReaders);
  warmupAliasSource_ = std::move(aliasSource);
  incremental_ = true;
  computed_ = true;
  if (DSP_DIAG_ENABLED(MEMORY)) {
    std::string eligibleSlots;
    for (size_t i = 0; i < eligible.size(); i++) {
      if (eligible[i]) eligibleSlots += std::to_string(i) + " ";
    }
    DSP_DIAG(MEMORY, "BEGIN_WARMUP: totalSlots=%zu eligible=[%s]",
             eligible.size(), eligibleSlots.c_str());
  }
}

bool DspBufferColorMap::warmupEligible(int slot) const {
  return incremental_ && slot >= 0 && slot < totalOutputSlots_ && warmupEligible_[slot];
}

bool DspBufferColorMap::warmupReadersPrecede(int occupant, int step,
                                             const std::vector<bool>& ancestors) const {
  if (occupant < 0 || occupant >= totalOutputSlots_) return false;
  auto precedes = [&](int s) {
    return s >= 0 && s < step && static_cast<size_t>(s) < ancestors.size() && ancestors[s];
  };
  const auto& readers = warmupReaders_[occupant];
  if (!precedes(warmupProducer_[occupant])) return false;
  for (int reader : readers) {
    if (!precedes(reader)) return false;
  }
  return true;
}

bool DspBufferColorMap::aliasReachesColor(int slot, int c) const {
  if (c < 0 || slot < 0 || slot >= static_cast<int>(warmupAliasSource_.size())) return false;
  // Alias sources always precede their aliases, so a valid chain has at most
  // totalOutputSlots_ links; the bound only guards malformed input.
  for (int s = warmupAliasSource_[slot], hops = 0; s >= 0 && s < totalOutputSlots_ &&
       hops < totalOutputSlots_; s = warmupAliasSource_[s], ++hops) {
    if (colorOf_[s] == c) return true;
  }
  return false;
}

static bool isWarmupDenseContiguous_(const LongType* info) {
  if (info == nullptr) return false;
  if (shape::order(info) == 'c') return shape::isDenseRowMajor(info);
  return shape::strideDescendingCAscendingF(const_cast<LongType*>(info));
}

NDArray* DspBufferColorMap::reuseWarmup(
    int slot, int step, const LongType* shapeInfo, int device, void* stream,
    const std::vector<bool>& ancestors, NDArray** outputSlots) {
  if (!warmupEligible(slot) || colorOf_[slot] >= 0 ||
      !warmupDeviceAllowed(device) || !warmupStreamAllowed(stream) ||
      shape::isEmptyConst(shapeInfo) ||
      !isWarmupDenseContiguous_(shapeInfo)) {
    DSP_DIAG(MEMORY, "WARMUP_REUSE_DECLINE: slot=%d eligible=%d hasColor=%d device=%d stream=%p "
             "empty=%d contig=%d",
             slot, warmupEligible(slot) ? 1 : 0, colorOf_[slot] >= 0 ? 1 : 0, device, stream,
             shape::isEmptyConst(shapeInfo) ? 1 : 0,
             isWarmupDenseContiguous_(shapeInfo) ? 1 : 0);
    return nullptr;
  }
  const auto dtype = ArrayOptions::dataType(shapeInfo);
  const char order = shape::order(shapeInfo);
  const size_t bytes = static_cast<size_t>(shape::length(shapeInfo)) * DataTypeUtils::sizeOf(dtype);
  int best = -1;
  for (int c = 0; c < numColors_; ++c) {
    const auto& color = colorInfos_[c];
    // Graph dependence, not just topological position, establishes ordering even
    // if a backend batches/reorders independent producers later. Every step
    // that may read the occupant's storage (directly or through a view) must
    // be an ancestor of this writer; sibling readers need no mutual order.
    if (!color.warmupReusable || color.deviceId != device || color.stream != stream ||
        color.bufferBytes < bytes || color.dtype != dtype || color.order != order ||
        !warmupReadersPrecede(color.occupantSlot, step, ancestors)) continue;
    // A contiguous offset-zero borrower only needs sufficient capacity, not
    // the master's exact logical shape. Keep the original allocation capacity:
    // the borrower has its own shapeInfo, while all existing liveness, alias,
    // device and stream guards still apply. Never grow or replace shared storage.
    auto* master = outputSlots[color.masterSlotIdx];
    if (master == nullptr || master->dataBuffer() != color.sharedBuffer ||
        !color.sharedBuffer->isValid() || color.sharedBuffer->isClosed() ||
        !warmupBufferMatchesDevice(color.sharedBuffer, device)) continue;
    // Best fit: the smallest free storage that holds this slot keeps larger
    // colors free for the larger writers that follow.
    if (best < 0 || color.bufferBytes < colorInfos_[best].bufferBytes) best = c;
  }
  if (best < 0) return nullptr;
  auto& color = colorInfos_[best];
  auto* borrowed = new NDArray(color.sharedBuffer, const_cast<LongType*>(shapeInfo),
                               outputSlots[color.masterSlotIdx]->getContext(), 0);
  warmupArrays_.insert(borrowed);
  colorOf_[slot] = best;
  appliedSlots_[slot] = true;
  const int previousOccupant = color.occupantSlot;
  color.memberCount++;
  color.occupantSlot = slot;
  color.lastConsumer = warmupReaders_[slot].empty() ? -1 : warmupReaders_[slot].back();
  numColoredSlots_++;
  bytesBefore_ += bytes;
  bytesSaved_ += bytes;
  applied_ = true;
  DSP_DIAG(MEMORY, "WARMUP_COLOR_REUSE: slot=%d color=%d master=%d previous=%d device=%d "
           "bytes=%zu capacity=%zu", slot, best, color.masterSlotIdx, previousOccupant, device,
           bytes, color.bufferBytes);
  return borrowed;
}

void DspBufferColorMap::noteWarmupRead(int slot, NDArray* published, int device, void* stream) {
  if (!incremental_ || slot < 0 || slot >= totalOutputSlots_) return;
  auto note = [&](int c) {
    if (c < 0 || c >= numColors_) return;
    auto& color = colorInfos_[c];
    if (color.deviceId != device || color.stream != stream) color.warmupReusable = false;
  };
  note(colorOf_[slot]);
  // A view of colored storage is not itself colored; attribute the read to the
  // storage it actually touches.
  if (published != nullptr && published->dataBuffer() != nullptr) {
    auto it = warmupColorByBuffer_.find(published->dataBuffer());
    if (it != warmupColorByBuffer_.end() && it->second != colorOf_[slot]) note(it->second);
  }
}

void DspBufferColorMap::recordWarmup(int slot, NDArray* array, int device, void* stream) {
  if (!warmupEligible(slot) || colorOf_[slot] >= 0 ||
      !warmupDeviceAllowed(device) || !warmupStreamAllowed(stream) ||
      array == nullptr || array->offset() != 0 ||
      !isWarmupDenseContiguous_(array->shapeInfo())) {
    if (DSP_DIAG_ENABLED(MEMORY)) {
      DSP_DIAG(MEMORY, "WARMUP_RECORD_DECLINE: slot=%d eligible=%d hasColor=%d device=%d "
               "stream=%p array=%p offset=%lld contig=%d",
               slot, warmupEligible(slot) ? 1 : 0, colorOf_[slot] >= 0 ? 1 : 0,
               device, stream, (void*)array,
               array != nullptr ? (long long)array->offset() : -1LL,
               array != nullptr
                   ? isWarmupDenseContiguous_(array->shapeInfo()) ? 1 : 0
                   : 0);
    }
    return;
  }
  // Ownership decides, not the ARRAY_IS_VIEW shape bit. A zero-copy view
  // wrapper borrows its input's DataBuffer (ownsDataBuffer()==false) and must
  // never become a color master. The warmup-dedicated output of a view-capable
  // op mints a fresh buffer even though its cached shape still carries the
  // ARRAY_IS_VIEW bit — that array owns its storage and is exactly the
  // narrowed-eligibility candidate this coloring path exists to admit.
  if (!array->ownsDataBuffer()) {
    DSP_DIAG(MEMORY, "WARMUP_RECORD_DECLINE_VIEW: slot=%d borrows input buffer (isView=%d)",
             slot, array->isView() ? 1 : 0);
    return;
  }
  auto* db = array->dataBuffer();
  if (!warmupBufferMatchesDevice(db, device)) return;
  ColorInfo color;
  color.masterSlotIdx = slot;
  color.memberCount = 1;
  color.bufferBytes = static_cast<size_t>(array->lengthOf()) * DataTypeUtils::sizeOf(array->dataType());
  color.sharedBuffer = db;
  color.occupantSlot = slot;
  color.lastConsumer = warmupReaders_[slot].empty() ? -1 : warmupReaders_[slot].back();
  color.deviceId = device;
  color.stream = stream;
  color.dtype = array->dataType();
  color.order = array->ordering();
  warmupArrays_.insert(array);
  warmupColorByBuffer_[db] = numColors_;
  colorOf_[slot] = numColors_++;
  colorInfos_.push_back(color);
  numColoredSlots_++;
  bytesBefore_ += color.bufferBytes;
  bytesAfter_ += color.bufferBytes;
  DSP_DIAG(MEMORY, "WARMUP_RECORD: slot=%d color=%d bytes=%zu device=%d",
           slot, colorOf_[slot], color.bufferBytes, device);
}

// ─── forgetReplacedMaster() ──────────────────────────────────────────────────

void DspBufferColorMap::forgetReplacedMaster(int slot, NDArray* finalArray) {
  if (!incremental_ || slot < 0 || slot >= totalOutputSlots_) return;
  const int c = colorOf_[slot];
  if (c < 0) return;
  auto& color = colorInfos_[c];
  if (finalArray == nullptr) return;
  auto* db = finalArray->dataBuffer();
  if (db != nullptr && db == color.sharedBuffer) return;  // Master storage intact.

  // The slot's final warmup publication no longer owns the recorded master
  // storage (borrowed wrapper or foreign buffer). Retire the color: the
  // abandoned master wrapper must leave the tracking set so post-capture
  // retirement cannot treat it as live plan storage, and later writers must
  // not borrow storage the plan no longer references.
  NDArray* abandoned = nullptr;
  for (auto* arr : warmupArrays_) {
    if (arr != nullptr && arr != finalArray && arr->dataBuffer() == color.sharedBuffer &&
        arr->ownsDataBuffer()) {
      abandoned = arr;
      break;
    }
  }
  if (abandoned != nullptr) {
    warmupArrays_.erase(abandoned);
  }
  if (slot == color.masterSlotIdx) {
    // The master storage is about to leave the plan; no later writer may borrow it.
    color.warmupReusable = false;
    warmupColorByBuffer_.erase(color.sharedBuffer);
  }
  colorOf_[slot] = -1;
  if (color.memberCount > 0) color.memberCount--;
  if (numColoredSlots_ > 0) numColoredSlots_--;
  if (bytesSaved_ >= color.bufferBytes && color.memberCount <= 1) {
    bytesSaved_ -= color.bufferBytes;
  }
  DSP_DIAG(MEMORY, "WARMUP_FORGET_REPLACED_MASTER: slot=%d color=%d abandoned=%p "
           "memberCount=%d", slot, c, (void*)abandoned, color.memberCount);
}

// ─── compute() ───────────────────────────────────────────────────────────────

void DspBufferColorMap::compute(
    const SlotLivenessData& liveness,
    NDArray** outputSlots,
    int totalOutputSlots,
    const SlotBufferInfo* ownership,
    const std::unordered_set<NDArray*>& planOwnedArrays,
    const std::unordered_set<int>& requestedOutputSlots) {

  DSP_DIAG(MEMORY, "COLORING_COMPUTE_START: totalSlots=%d", totalOutputSlots);

  // Validate inputs
  if (liveness.totalOutputSlots != totalOutputSlots) {
    char msg[256];
    snprintf(msg, sizeof(msg),
             "DspBufferColorMap::compute(): liveness.totalOutputSlots=%d != totalOutputSlots=%d",
             liveness.totalOutputSlots, totalOutputSlots);
    THROW_EXCEPTION(msg);
  }

  liveness.validate();

  // First-pass colors already have physical storage when warmup actually shared
  // at least one buffer (applied_). Preserve them while their publications still
  // match; if incremental warmup shared nothing (applied_ == false), fall through
  // to full post-warmup interval graph coloring.
  if (incremental_ && applied_) {
    bool intact = true;
    for (int i = 0; i < totalOutputSlots_ && intact; ++i) {
      int c = colorOf_[i];
      if (c >= 0 && (outputSlots[i] == nullptr ||
                    outputSlots[i]->dataBuffer() != colorInfos_[c].sharedBuffer)) intact = false;
    }
    if (intact) return;
    // Existing wrappers/owners remain under plan lifetime management. The full
    // ownership scan below excludes any remaining shared storage from recoloring.
    applied_ = false;
  }
  // Reset any previous computation
  reset();

  totalOutputSlots_ = totalOutputSlots;
  colorOf_ = new int[totalOutputSlots];
  std::memset(colorOf_, -1, sizeof(int) * totalOutputSlots);  // -1 = uncolored
  appliedSlots_.assign(totalOutputSlots, false);

  // Step 1: Determine eligibility.
  // Ownership metadata is necessary but not sufficient here: warmup operations
  // can publish aliases without going through the central slot writer, leaving a
  // stale SLOT_OWNED classification. Count the actual final wrapper and
  // DataBuffer identities as an independent safety check.
  std::unordered_map<NDArray*, int> arrayRefCounts;
  std::unordered_map<DataBuffer*, int> bufferRefCounts;
  for (int i = 0; i < totalOutputSlots; i++) {
    NDArray* arr = outputSlots[i];
    if (arr == nullptr) continue;
    arrayRefCounts[arr]++;
    if (arr->dataBuffer() != nullptr) {
      bufferRefCounts[arr->dataBuffer()]++;
    }
  }

  std::vector<bool> eligible(totalOutputSlots, false);
  int numViews = 0;
  int numViewParents = 0;
  int numOutputs = 0;
  int numNoLiveness = 0;
  int numNull = 0;
  int numBorrowed = 0;
  int numAliased = 0;

  for (int i = 0; i < totalOutputSlots; i++) {
    NDArray* arr = outputSlots[i];
    if (arr == nullptr || arr->dataBuffer() == nullptr) { numNull++; continue; }
    DataBuffer* db = arr->dataBuffer();
    // Shape-only placeholders (e.g. NNAPI/backendShapeOnlyWarmup metadata-only
    // outputs, elided outputs, dead Switch branches) carry a DataBuffer with
    // logical length but no primary/special storage. Coloring them saves no RAM,
    // exposes storageless masters to live slots, and breaks eject() copyback.
    const bool hasStorage = dspHasDeviceMemory()
        ? (db->special() != nullptr || db->primary() != nullptr)
        : (db->primary() != nullptr);
    if (!db->isValid() || db->isClosed() || !hasStorage || db->getNumElements() < 1) {
      numNull++;
      continue;
    }
    const LongType* shapeInfo = arr->shapeInfo();
    // apply() wraps non-master slots at offset 0 over masterDb; mirror
    // recordWarmup/reuseWarmup so non-dense/strided/offset/empty layouts never
    // trigger NDArray constructor 13's viewSpanRejection mid-apply.
    if (shapeInfo == nullptr || shape::isEmptyConst(shapeInfo) || arr->lengthOf() <= 0 ||
        arr->offset() != 0 || !isWarmupDenseContiguous_(shapeInfo)) {
      numViews++;
      continue;
    }
    const size_t requiredBytes =
        static_cast<size_t>(arr->lengthOf()) * DataTypeUtils::sizeOfElement(arr->dataType());
    if (db->getLenInBytes() < requiredBytes) {
      numNull++;
      continue;
    }
    if (ownership[i].ownership != BufferOwnership::SLOT_OWNED) { numViews++; continue; }
    if (ownership[i].viewRefCount > 0) { numViewParents++; continue; }
    if (planOwnedArrays.count(arr) == 0) { numBorrowed++; continue; }
    if (arrayRefCounts[arr] > 1 || bufferRefCounts[db] > 1) {
      numAliased++;
      continue;
    }
    if (requestedOutputSlots.count(i) > 0) { numOutputs++; continue; }
    if (liveness.producerStep[i] < 0 || liveness.lastConsumerStep[i] < 0) {
      numNoLiveness++;
      continue;
    }
    eligible[i] = true;
  }

  int numEligible = 0;
  for (int i = 0; i < totalOutputSlots; i++) {
    if (eligible[i]) numEligible++;
  }

  DSP_DIAG(MEMORY, "COLORING_ELIGIBILITY: eligible=%d (null=%d views=%d viewParents=%d "
           "borrowed=%d aliased=%d outputs=%d noLiveness=%d) of total=%d",
           numEligible, numNull, numViews, numViewParents, numBorrowed, numAliased,
           numOutputs, numNoLiveness, totalOutputSlots);

  if (numEligible == 0) {
    computed_ = true;
    return;  // Nothing to color
  }

  // Step 2: Compute view-extended liveness
  int* effectiveLastConsumer = new int[totalOutputSlots];
  std::memcpy(effectiveLastConsumer, liveness.lastConsumerStep, sizeof(int) * totalOutputSlots);
  computeViewExtendedLiveness(ownership, totalOutputSlots,
                              liveness.producerStep, liveness.lastConsumerStep,
                              effectiveLastConsumer);

  // Step 3: Group eligible slots by (shape signature, dtype, device)
  // Shape signature = product of dimensions (element count) since we're matching buffers
  struct ShapeKey {
    LongType numElements;
    DataType dtype;
    int deviceId;

    bool operator==(const ShapeKey& o) const {
      return numElements == o.numElements && dtype == o.dtype && deviceId == o.deviceId;
    }
  };
  struct ShapeKeyHash {
    size_t operator()(const ShapeKey& k) const {
      size_t h = std::hash<LongType>{}(k.numElements);
      h ^= std::hash<int>{}(static_cast<int>(k.dtype)) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<int>{}(k.deviceId) + 0x9e3779b9 + (h << 6) + (h >> 2);
      return h;
    }
  };

  std::unordered_map<ShapeKey, std::vector<int>, ShapeKeyHash> groups;

  for (int i = 0; i < totalOutputSlots; i++) {
    if (!eligible[i]) continue;

    auto* arr = outputSlots[i];
    ShapeKey key;
    key.numElements = arr->lengthOf();
    key.dtype = arr->dataType();
    key.deviceId = ownership[i].deviceId;
    groups[key].push_back(i);
  }

  int largestGroup = 0;
  for (auto& kv : groups) {
    if (static_cast<int>(kv.second.size()) > largestGroup) {
      largestGroup = static_cast<int>(kv.second.size());
    }
  }

  DSP_DIAG(MEMORY, "COLORING_SHAPE_GROUPS: numGroups=%d largestGroup=%d",
           static_cast<int>(groups.size()), largestGroup);

  // Step 4: Greedy interval coloring within each shape group
  // For each group, sort slots by producerStep (ascending).
  // Greedily assign each slot to the first color whose last member's
  // effectiveLastConsumer < this slot's producerStep.

  int nextColor = 0;
  bytesBefore_ = 0;

  for (auto& kv : groups) {
    auto& slots = kv.second;

    if (slots.size() <= 1) {
      // Single-slot groups can't share, skip
      for (int s : slots) {
        bytesBefore_ += outputSlots[s]->lengthOf() * DataTypeUtils::sizeOfElement(outputSlots[s]->dataType());
      }
      continue;
    }

    // Sort by producer step
    std::sort(slots.begin(), slots.end(), [&](int a, int b) {
      return liveness.producerStep[a] < liveness.producerStep[b];
    });

    // Track the last consumer step for each color in this group
    struct ColorEnd {
      int colorId;
      int lastConsumer;  // effectiveLastConsumer of the last assigned slot
    };
    std::vector<ColorEnd> colorEnds;

    for (int slotIdx : slots) {
      int producer = liveness.producerStep[slotIdx];

      // Try to reuse an existing color whose last member is dead before this slot
      int bestColor = -1;
      int bestLastConsumer = -1;
      for (int c = 0; c < static_cast<int>(colorEnds.size()); c++) {
        if (colorEnds[c].lastConsumer < producer) {
          // This color is available — pick the one with the latest lastConsumer
          // (best-fit: minimize wasted "gap" between colors)
          if (bestColor == -1 || colorEnds[c].lastConsumer > bestLastConsumer) {
            bestColor = c;
            bestLastConsumer = colorEnds[c].lastConsumer;
          }
        }
      }

      if (bestColor >= 0) {
        // Reuse existing color
        colorOf_[slotIdx] = colorEnds[bestColor].colorId;
        colorEnds[bestColor].lastConsumer = effectiveLastConsumer[slotIdx];
      } else {
        // Need a new color
        int newColorId = nextColor++;
        colorOf_[slotIdx] = newColorId;
        colorEnds.push_back({newColorId, effectiveLastConsumer[slotIdx]});
      }

      size_t slotBytes = outputSlots[slotIdx]->lengthOf() *
                         DataTypeUtils::sizeOfElement(outputSlots[slotIdx]->dataType());
      bytesBefore_ += slotBytes;
    }
  }

  // Also count bytes for uncolored eligible slots
  for (int i = 0; i < totalOutputSlots; i++) {
    if (eligible[i] && colorOf_[i] == -1) {
      bytesBefore_ += outputSlots[i]->lengthOf() *
                      DataTypeUtils::sizeOfElement(outputSlots[i]->dataType());
    }
  }

  // Step 5: Build color info
  numColors_ = nextColor;
  numColoredSlots_ = 0;
  colorInfos_.resize(numColors_);
  for (int c = 0; c < numColors_; c++) {
    colorInfos_[c].masterSlotIdx = -1;
    colorInfos_[c].memberCount = 0;
    colorInfos_[c].bufferBytes = 0;
    colorInfos_[c].sharedBuffer = nullptr;
  }

  for (int i = 0; i < totalOutputSlots; i++) {
    int c = colorOf_[i];
    if (c < 0) continue;
    numColoredSlots_++;
    colorInfos_[c].memberCount++;
    if (colorInfos_[c].masterSlotIdx == -1) {
      colorInfos_[c].masterSlotIdx = i;
      colorInfos_[c].bufferBytes = outputSlots[i]->lengthOf() *
                                    DataTypeUtils::sizeOfElement(outputSlots[i]->dataType());
    }
  }

  // Remove colors with only 1 member (nothing to share)
  for (int i = 0; i < totalOutputSlots; i++) {
    int c = colorOf_[i];
    if (c >= 0 && colorInfos_[c].memberCount <= 1) {
      colorOf_[i] = -1;
      numColoredSlots_--;
    }
  }

  // Recount after pruning singles
  int actualColors = 0;
  for (int c = 0; c < numColors_; c++) {
    if (colorInfos_[c].memberCount > 1) actualColors++;
  }

  // Compute bytes after (one buffer per color with >1 member, plus all uncolored)
  bytesAfter_ = 0;
  for (int c = 0; c < numColors_; c++) {
    if (colorInfos_[c].memberCount > 1) {
      bytesAfter_ += colorInfos_[c].bufferBytes;
    }
  }
  for (int i = 0; i < totalOutputSlots; i++) {
    if (eligible[i] && colorOf_[i] == -1) {
      bytesAfter_ += outputSlots[i]->lengthOf() *
                     DataTypeUtils::sizeOfElement(outputSlots[i]->dataType());
    }
  }

  bytesSaved_ = (bytesBefore_ > bytesAfter_) ? (bytesBefore_ - bytesAfter_) : 0;

  // Validate no overlaps within each color
  for (int c = 0; c < numColors_; c++) {
    if (colorInfos_[c].memberCount <= 1) continue;
    std::vector<int> members;
    for (int i = 0; i < totalOutputSlots; i++) {
      if (colorOf_[i] == c) members.push_back(i);
    }
    for (size_t a = 0; a < members.size(); a++) {
      for (size_t b = a + 1; b < members.size(); b++) {
        assertNoOverlap(members[a], members[b],
                        liveness.producerStep, effectiveLastConsumer, c);
      }
    }
  }

  delete[] effectiveLastConsumer;

  computed_ = true;

  DSP_DIAG(MEMORY, "COLORING_COMPUTE_DONE: %d slots -> %d colors (effective=%d), saving %zuMB",
           numColoredSlots_, numColors_, actualColors,
           bytesSaved_ / (1024 * 1024));
}

// ─── apply() ─────────────────────────────────────────────────────────────────

// Replace a colored slot without trusting SlotBufferInfo as a deletion permit.
// The wrapper must be plan-owned, and no live slot may still reference the same
// wrapper. During apply, also retain a storage-owning wrapper while any slot
// still borrows its DataBuffer.
static void replaceColoredSlot(
    NDArray** outputSlots,
    int totalOutputSlots,
    int slotIdx,
    NDArray* replacement,
    std::unordered_set<NDArray*>& planOwnedArrays,
    bool preserveSharedBufferOwner,
    std::vector<NDArray*>& deferredDeletes) {
  NDArray* oldArr = outputSlots[slotIdx];
  outputSlots[slotIdx] = replacement;
  if (replacement != nullptr) {
    planOwnedArrays.insert(replacement);
  }

  if (oldArr == nullptr || oldArr == replacement ||
      planOwnedArrays.count(oldArr) == 0) {
    return;
  }

  DataBuffer* oldDb = oldArr->dataBuffer();
  for (int i = 0; i < totalOutputSlots; i++) {
    NDArray* live = outputSlots[i];
    if (live == nullptr) continue;
    if (live == oldArr ||
        (preserveSharedBufferOwner && oldDb != nullptr &&
         live->dataBuffer() == oldDb)) {
      DSP_DIAG(MEMORY,
               "COLORING_RETAIN_OWNER: replacedSlot=%d old=%p db=%p "
               "stillReferencedBy=%d",
               slotIdx, (void*)oldArr, (void*)oldDb, i);
      return;
    }
  }

  planOwnedArrays.erase(oldArr);
  // Coloring runs inside NativeDynamicShapePlan::execute(). Deleting a slot
  // wrapper here mutates allocator state while adjacent plan slots are still
  // being traversed and has produced timing-sensitive fasttop corruption.
  // Retire through the same post-execution queue used by writeOutputSlot().
  deferredDeletes.push_back(oldArr);
}

int DspBufferColorMap::apply(
    NDArray** outputSlots,
    SlotBufferInfo* ownership,
    std::unordered_set<NDArray*>& planOwnedArrays,
    DspBufferPool& pool,
    std::vector<NDArray*>& deferredDeletes) {

  if (incremental_) return 0; // Published as each first-pass output was allocated.
  if (!computed_) {
    THROW_EXCEPTION("DspBufferColorMap::apply(): compute() not called yet");
  }
  if (applied_) {
    THROW_EXCEPTION("DspBufferColorMap::apply(): already applied");
  }

  int consolidated = 0;

  for (int c = 0; c < numColors_; c++) {
    if (colorInfos_[c].memberCount <= 1) continue;

    int masterIdx = colorInfos_[c].masterSlotIdx;
    if (masterIdx < 0 || outputSlots[masterIdx] == nullptr) {
      char msg[256];
      snprintf(msg, sizeof(msg),
               "DspBufferColorMap::apply(): master slot %d for color %d is null",
               masterIdx, c);
      THROW_EXCEPTION(msg);
    }

    // The master keeps its own buffer — record it
    auto* masterDb = outputSlots[masterIdx]->dataBuffer();
    colorInfos_[c].sharedBuffer = masterDb;

    // For all non-master members: create new NDArray wrapping the master's buffer
    for (int i = 0; i < totalOutputSlots_; i++) {
      if (colorOf_[i] != c || i == masterIdx) continue;

      auto* oldArr = outputSlots[i];
      if (oldArr == nullptr) continue;

      // Create new NDArray wrapping the master's DataBuffer with this slot's shape
      auto* shapeInfo = const_cast<LongType*>(oldArr->shapeInfo());
      auto* newArr = new NDArray(masterDb, shapeInfo, LaunchContext::defaultContext(), 0);

      DSP_DIAG(MEMORY, "COLORING_APPLY_SLOT: slot=%d color=%d masterSlot=%d buffer=%p",
               i, c, masterIdx, (void*)masterDb);

      // Validate shape match
      if (newArr->dataType() != oldArr->dataType() || newArr->lengthOf() != oldArr->lengthOf()) {
        delete newArr;
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "DspBufferColorMap::apply(): shape mismatch slot %d vs master %d", i, masterIdx);
        THROW_EXCEPTION(msg);
      }

      // Publish the borrowing wrapper before deleting anything. If stale
      // metadata hid an alias, replaceColoredSlot retains the actual storage
      // owner until the last DataBuffer borrower is gone.
      replaceColoredSlot(outputSlots, totalOutputSlots_, i, newArr,
                         planOwnedArrays, true, deferredDeletes);
      appliedSlots_[i] = true;
      applied_ = true;

      // Update ownership to reflect shared buffer
      ownership[i].dataBuffer = masterDb;

      consolidated++;
    }
  }

  applied_ = consolidated > 0;

  DSP_DIAG(MEMORY, "COLORING_APPLY_DONE: consolidated=%d, saved %zuMB",
           consolidated, bytesSaved_ / (1024 * 1024));

  return consolidated;
}

// ─── eject() ─────────────────────────────────────────────────────────────────

int DspBufferColorMap::eject(
    NDArray** outputSlots,
    SlotBufferInfo* ownership,
    std::unordered_set<NDArray*>& planOwnedArrays,
    DspBufferPool& pool,
    std::vector<NDArray*>& deferredDeletes) {

  if (!applied_) {
    return 0;  // Nothing to eject
  }

  int restored = 0;

  for (int c = 0; c < numColors_; c++) {
    if (colorInfos_[c].memberCount <= 1) continue;
    int masterIdx = colorInfos_[c].masterSlotIdx;

    // For each non-master member that apply() actually replaced, give
    // it a fresh dedicated buffer. This also makes partial-apply rollback safe.
    for (int i = 0; i < totalOutputSlots_; i++) {
      if (colorOf_[i] != c || i == masterIdx || !appliedSlots_[i]) continue;

      auto* oldArr = outputSlots[i];
      if (oldArr == nullptr) continue;

      LongType numElements = oldArr->lengthOf();
      DataType dtype = oldArr->dataType();
      auto* sharedDb = oldArr->dataBuffer();

      // The dedicated buffer belongs on the slot's device, which a multi-device plan need not have
      // current here: DataBuffer allocates on the current device and the caller's pool is its own
      // device's. Switch for the allocation and the copy, restoring the caller's device on any exit.
      const int callerDevice = AffinityManager::currentDeviceId();
      const int slotDevice = sharedDb != nullptr ? sharedDb->deviceId() : callerDevice;
      const bool switchDevice = slotDevice >= 0 && slotDevice != callerDevice;
      // acquire() transfers ownership to the caller. Keep an RAII owner until
      // the NDArray ownership-transfer constructor succeeds.
      std::unique_ptr<DataBuffer> freshDb;
      if (switchDevice) AffinityManager::setCurrentNativeDevice(slotDevice);
      try {
        freshDb.reset((switchDevice ? DspBufferPool::forDevice(slotDevice) : pool).acquire(numElements, dtype));
        // Copy current data from shared buffer to new dedicated buffer: a routed copy that
        // follows the source's actual side and throws on failure. Skip copy if the shared
        // buffer is a storageless placeholder with no backing host/device memory.
        const bool sharedHasCopyStorage =
            sharedDb != nullptr && sharedDb->isValid() && !sharedDb->isClosed() &&
            (dspHasDeviceMemory()
                 ? ((sharedDb->isSpecialActual() && sharedDb->special() != nullptr) ||
                    (sharedDb->isPrimaryActual() && sharedDb->primary() != nullptr))
                 : (sharedDb->primary() != nullptr));
        if (sharedHasCopyStorage) DataBuffer::memcpy(freshDb.get(), sharedDb, 0, 0, numElements);
      } catch (...) {
        if (switchDevice) AffinityManager::setCurrentNativeDevice(callerDevice);
        throw;
      }
      if (switchDevice) AffinityManager::setCurrentNativeDevice(callerDevice);

      std::vector<LongType> shape(oldArr->rankOf());
      for (int d = 0; d < oldArr->rankOf(); d++) {
        shape[d] = oldArr->sizeAt(d);
      }
      auto* newArr = new NDArray(
          freshDb.get(), oldArr->ordering(), shape, dtype, oldArr->getContext(),
          true, false, 0);
      DataBuffer* installedDb = freshDb.release();

      // Colored wrappers created by apply() borrow the master's DataBuffer.
      // They can be deleted once their exact wrapper identity is unpublished.
      replaceColoredSlot(outputSlots, totalOutputSlots_, i, newArr,
                         planOwnedArrays, false, deferredDeletes);
      appliedSlots_[i] = false;

      ownership[i].ownership = BufferOwnership::SLOT_OWNED;
      ownership[i].parentSlotIdx = -1;
      ownership[i].viewRefCount = 0;
      ownership[i].dataBuffer = installedDb;

      restored++;
    }
  }

  applied_ = false;

  // Clear color info shared buffer refs
  for (auto& ci : colorInfos_) {
    ci.sharedBuffer = nullptr;
  }

  DSP_DIAG(MEMORY, "COLORING_EJECTED: restored %d slots", restored);

  return restored;
}

// ─── validate() ──────────────────────────────────────────────────────────────

void DspBufferColorMap::validate(
    NDArray** outputSlots,
    const SlotBufferInfo* ownership,
    int totalOutputSlots) const {

  if (!applied_) return;  // Nothing to validate if not applied

  if (totalOutputSlots != totalOutputSlots_) {
    THROW_EXCEPTION("DspBufferColorMap::validate(): totalOutputSlots mismatch");
  }

  // Check 1: Same-color slots must share the same DataBuffer address.
  // Warmup colors are anchored to the storage recorded at first execution: a
  // view-capable member may later republish a zero-copy view of its input,
  // which leaves the color storage untouched rather than sharing it.
  for (int c = 0; c < numColors_; c++) {
    if (colorInfos_[c].memberCount <= 1) continue;
    int masterIdx = colorInfos_[c].masterSlotIdx;
    if (masterIdx < 0 || outputSlots[masterIdx] == nullptr) continue;

    DataBuffer* expectedDb = incremental_ ? colorInfos_[c].sharedBuffer
                                          : outputSlots[masterIdx]->dataBuffer();

    for (int i = 0; i < totalOutputSlots; i++) {
      if (colorOf_[i] != c || (!incremental_ && i == masterIdx)) continue;
      if (outputSlots[i] == nullptr) continue;

      DataBuffer* actualDb = outputSlots[i]->dataBuffer();
      if (incremental_ && actualDb != expectedDb && !outputSlots[i]->ownsDataBuffer() &&
          warmupAliasSource_[i] >= 0) continue;
      if (actualDb != expectedDb) {
        char msg[512];
        snprintf(msg, sizeof(msg),
                 "DspBufferColorMap::validate(): color %d slot %d has DataBuffer %p "
                 "but master slot %d has %p",
                 c, i, (void*)actualDb, masterIdx, (void*)expectedDb);
        THROW_EXCEPTION(msg);
      }
    }
  }

  // Check 2: VIEW_OF_SLOT parents must NOT be colored
  for (int i = 0; i < totalOutputSlots; i++) {
    if (ownership[i].viewRefCount > 0 && colorOf_[i] >= 0) {
      // Warmup: a child may be a same-color borrower, or a view/identity/in-place
      // result whose alias chain reaches this color (its readers were charged to
      // that member). Anything else is an alias the coloring never saw.
      int colorBorrowers = 0;
      if (incremental_) {
        for (int child = 0; child < totalOutputSlots; ++child) {
          if (ownership[child].ownership == BufferOwnership::VIEW_OF_SLOT &&
              ownership[child].parentSlotIdx == i &&
              (colorOf_[child] == colorOf_[i] || aliasReachesColor(child, colorOf_[i]))) ++colorBorrowers;
        }
      }
      if (colorBorrowers == ownership[i].viewRefCount) continue;
      char msg[256];
      snprintf(msg, sizeof(msg),
               "DspBufferColorMap::validate(): slot %d has viewRefCount=%d but is colored (color %d)",
               i, ownership[i].viewRefCount, colorOf_[i]);
      THROW_EXCEPTION(msg);
    }
  }

  // Check 3: Uncolored SLOT_OWNED slots should retain their own buffer
  // (not sharing with any colored slot)
  // Warmup colors own the recorded storage, not whatever a member republished.
  std::unordered_set<DataBuffer*> coloredBuffers;
  for (int i = 0; i < totalOutputSlots; i++) {
    if (colorOf_[i] >= 0 && outputSlots[i] != nullptr) {
      coloredBuffers.insert(incremental_ ? colorInfos_[colorOf_[i]].sharedBuffer
                                         : outputSlots[i]->dataBuffer());
    }
  }

  for (int i = 0; i < totalOutputSlots; i++) {
    if (colorOf_[i] >= 0) continue;  // colored — skip
    if (outputSlots[i] == nullptr) continue;
    if (ownership[i].ownership != BufferOwnership::SLOT_OWNED) continue;

    DataBuffer* db = outputSlots[i]->dataBuffer();
    if (coloredBuffers.count(db) > 0) {
      char msg[256];
      snprintf(msg, sizeof(msg),
               "DspBufferColorMap::validate(): uncolored SLOT_OWNED slot %d shares "
               "DataBuffer %p with a colored slot",
               i, (void*)db);
      THROW_EXCEPTION(msg);
    }
  }

  DSP_DIAG(MEMORY, "COLORING_VALIDATE_OK: all invariants passed");
}

// ─── Introspection ───────────────────────────────────────────────────────────

int DspBufferColorMap::colorOf(int slotIdx) const {
  if (colorOf_ == nullptr) return -1;
  if (slotIdx < 0 || slotIdx >= totalOutputSlots_) {
    char msg[128];
    snprintf(msg, sizeof(msg), "DspBufferColorMap::colorOf(): slotIdx %d out of range [0, %d)",
             slotIdx, totalOutputSlots_);
    THROW_EXCEPTION(msg);
  }
  return colorOf_[slotIdx];
}

int DspBufferColorMap::colorMemberCount(int colorId) const {
  if (colorId < 0 || colorId >= numColors_) return 0;
  return colorInfos_[colorId].memberCount;
}

size_t DspBufferColorMap::colorBufferBytes(int colorId) const {
  if (colorId < 0 || colorId >= numColors_) return 0;
  return colorInfos_[colorId].bufferBytes;
}

DspBufferColorMap::ColoringReport DspBufferColorMap::report() const {
  ColoringReport r;
  r.totalSlots = totalOutputSlots_;
  r.coloredSlots = numColoredSlots_;
  r.uncoloredSlots = totalOutputSlots_ - numColoredSlots_;
  r.numColors = numColors_;
  r.bytesBefore = bytesBefore_;
  r.bytesAfter = bytesAfter_;
  r.bytesSaved = bytesSaved_;

  // Count shape groups and largest
  r.numShapeGroups = 0;
  r.largestGroupSize = 0;
  for (int c = 0; c < numColors_; c++) {
    if (colorInfos_[c].memberCount > 1) {
      r.numShapeGroups++;
      if (colorInfos_[c].memberCount > r.largestGroupSize) {
        r.largestGroupSize = colorInfos_[c].memberCount;
      }
    }
  }

  return r;
}

// ─── reset() ─────────────────────────────────────────────────────────────────

void DspBufferColorMap::reset() {
  if (applied_ && !incremental_) {
    DSP_DIAG(MEMORY, "COLORING_RESET: WARNING — reset() called while still applied, "
             "call eject() first to avoid buffer leaks");
  }

  int oldColors = numColors_;
  delete[] colorOf_;
  colorOf_ = nullptr;
  totalOutputSlots_ = 0;
  numColors_ = 0;
  numColoredSlots_ = 0;
  bytesBefore_ = 0;
  bytesAfter_ = 0;
  bytesSaved_ = 0;
  computed_ = false;
  applied_ = false;
  appliedSlots_.clear();
  colorInfos_.clear();
  incremental_ = false;
  warmupEligible_.clear();
  warmupProducer_.clear();
  warmupReaders_.clear();
  warmupAliasSource_.clear();
  warmupColorByBuffer_.clear();

  DSP_DIAG(MEMORY, "COLORING_RESET: cleared %d colors", oldColors);
}

// ─── View-extended liveness ──────────────────────────────────────────────────

void DspBufferColorMap::computeViewExtendedLiveness(
    const SlotBufferInfo* ownership,
    int totalOutputSlots,
    const int* producerStep,
    const int* lastConsumerStep,
    int* effectiveLastConsumer) const {

  // For each VIEW_OF_SLOT slot, extend its parent's effective lastConsumer
  // to at least cover the view's lastConsumerStep.
  for (int i = 0; i < totalOutputSlots; i++) {
    if (ownership[i].ownership == BufferOwnership::VIEW_OF_SLOT) {
      int parent = ownership[i].parentSlotIdx;
      if (parent >= 0 && parent < totalOutputSlots) {
        if (lastConsumerStep[i] > effectiveLastConsumer[parent]) {
          effectiveLastConsumer[parent] = lastConsumerStep[i];
        }
      }
    }
  }
}

// ─── Overlap assertion ───────────────────────────────────────────────────────

void DspBufferColorMap::assertNoOverlap(
    int slotA, int slotB,
    const int* producerStep,
    const int* effectiveLastConsumer,
    int color) const {

  int startA = producerStep[slotA];
  int endA = effectiveLastConsumer[slotA];
  int startB = producerStep[slotB];
  int endB = effectiveLastConsumer[slotB];

  // Overlap: [startA, endA] ∩ [startB, endB] ≠ ∅
  // i.e., startA <= endB && startB <= endA
  if (startA <= endB && startB <= endA) {
    char msg[256];
    snprintf(msg, sizeof(msg),
             "DspBufferColorMap: overlap in color %d: slot %d [%d,%d] vs slot %d [%d,%d]",
             color, slotA, startA, endA, slotB, startB, endB);
    THROW_EXCEPTION(msg);
  }
}

}  // namespace graph
}  // namespace sd
