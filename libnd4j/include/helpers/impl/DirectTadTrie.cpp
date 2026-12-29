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

#include "../DirectTadTrie.h"

#include <array/TadPack.h>
#include <execution/AffinityManager.h>

#include <algorithm>
#include <memory>
#include <atomic>
#include <sstream>
#include <string>
#include <unordered_set>

#include "array/TadCalculator.h"

namespace sd {

namespace {

// The key of one trie node under its parent: enough to find or re-create it.
struct TadTrieStep {
  LongType value;
  int level;
  bool isDimension;
  int shapeRank;
};

// A pack that something outside the trie still holds, with the path from its stripe root.
struct HeldTadPack {
  std::vector<TadTrieStep> path;
  std::shared_ptr<TadPack> pack;
};

// Drops the trie's reference to every pack under node. A pack nothing else holds is destroyed here,
// which runs its destructor (and its lifecycle-tracking deallocation record). A pack that something
// else still holds is returned in held, with its path.
void takeTadPacks(TadTrieNode* node, std::vector<TadTrieStep>& path, std::vector<HeldTadPack>& held) {
  for (const auto& child : node->children()) {
    path.push_back({child->value(), child->level(), child->isDimension(), child->shapeRank()});
    takeTadPacks(child.get(), path, held);
    path.pop_back();
  }

  std::shared_ptr<TadPack> pack = node->pack();
  if (!pack) return;
  node->setPack(nullptr);
  if (pack.use_count() > 1) held.push_back({path, std::move(pack)});
}

}  // namespace

std::shared_ptr<TadPack> DirectTadTrie::enhancedSearch(const std::vector<LongType>& dimensions, LongType* originalShape, size_t stripeIdx) {
  const TadTrieNode* current = _roots[stripeIdx].get();
  int rank = shape::rank(originalShape);

  int deviceId = AffinityManager::currentDeviceId();
  current = findChild(current, deviceId, 0, false, rank);
  if (!current) return nullptr;

  // Navigate to dimension length node (now level 1)
  current = findChild(current, dimensions.size(), 1, false, rank);
  if (!current) return nullptr;

  // Navigate through dimension nodes (now starting at level 2)
  for (size_t i = 0; i < dimensions.size(); i++) {
    current = findChild(current, dimensions[i], i + 2, true, rank);
    if (!current) return nullptr;
  }

  // Navigate through original shape dimension nodes (prevents collisions
  // between arrays with same rank/TAD dims but different shapes)
  int shapeLevel = dimensions.size() + 2;
  LongType* shapeOf = shape::shapeOf(originalShape);
  for (int i = 0; i < rank; i++) {
    current = findChild(current, shapeOf[i], shapeLevel + i, false, rank);
    if (!current) return nullptr;
  }

  // Navigate through original strides and layout metadata. The stripe hash is
  // stride-aware, but hashes are not keys; the trie path itself must separate
  // same-shaped views with different strides to avoid reusing wrong offsets.
  int strideLevel = shapeLevel + rank;
  LongType* strides = shape::stride(originalShape);
  for (int i = 0; i < rank; i++) {
    current = findChild(current, strides[i], strideLevel + i, false, rank);
    if (!current) return nullptr;
  }

  int metadataLevel = strideLevel + rank;
  current = findChild(current, shape::elementWiseStride(originalShape),
                       metadataLevel, false, rank);
  if (!current) return nullptr;

  current = findChild(current, static_cast<LongType>(shape::order(originalShape)),
                       metadataLevel + 1, false, rank);
  if (!current) return nullptr;

  // Navigate to dtype node
  current = findChild(current, static_cast<LongType>(ArrayOptions::dataType(originalShape)),
                       metadataLevel + 2, false, rank);
  if (!current) return nullptr;

  // Found a matching node, now verify TadPack exists
  std::shared_ptr<TadPack> pack = current->pack();
  if (!pack) return nullptr;

  return pack;
}

// Enhanced stride-aware hash computation
size_t DirectTadTrie::computeStrideAwareHash(const std::vector<LongType>& dimensions, LongType* originalShape)  {
  if (!originalShape) return 0;

  size_t hash = 17; // Prime number starting point

  int deviceId = AffinityManager::currentDeviceId();
  hash = hash * 53 + static_cast<size_t>(deviceId) * 59;

  // Handle empty dimensions specially
  if (dimensions.empty()) {
    // Empty dimensions case - hash based on shape only
    hash = hash * 31 + 0; // Marker for empty dimensions
  } else {
    // Add dimension-specific hash contribution with position-dependence
    for (size_t i = 0; i < dimensions.size(); i++) {
      hash = hash * 31 + static_cast<size_t>(dimensions[i]) * (i + 1);
    }
  }

  // Add rank - critical for distinguishing different dimension arrays
  int rank = shape::rank(originalShape);
  hash = hash * 13 + rank * 19;

  // Add shape signature based on shape dimensions with position-dependence
  LongType* shapeInfo = shape::shapeOf(originalShape);
  for (int i = 0; i < rank; i++) {
    hash = hash * 17 + static_cast<size_t>(shapeInfo[i]) * (11 + i);
  }

  // Add stride information to make the hash more specific
  LongType* strides = shape::stride(originalShape);
  for (int i = 0; i < rank; i++) {
    hash = hash * 23 + static_cast<size_t>(strides[i]) * (7 + i);
  }

  // Add total element count to distinguish differently sized arrays
  hash = hash * 41 + shape::length(originalShape);

  // Add data type and order information
  hash = hash * 29 + static_cast<size_t>(ArrayOptions::dataType(originalShape));
  hash = hash * 37 + static_cast<size_t>(shape::order(originalShape));

  // Compute the final stripe index
  return hash % NUM_STRIPES;
}

bool DirectTadTrie::exists(const std::vector<LongType>& dimensions, LongType* originalShape)  {
  if (!originalShape) return false;

  const size_t stripeIdx = computeStrideAwareHash(dimensions, originalShape);
  SHARED_LOCK_TYPE<MUTEX_TYPE> lock(_mutexes[stripeIdx]);

  // Using the enhanced search method which verifies TadPack compatibility
  return enhancedSearch(dimensions, originalShape, stripeIdx) != nullptr;
}

std::vector<LongType> DirectTadTrie::sortDimensions(const std::vector<LongType>& dimensions) const {
  std::vector<LongType> sorted = dimensions;
  std::sort(sorted.begin(), sorted.end());
  return sorted;
}

std::shared_ptr<TadPack> DirectTadTrie::search(const std::vector<LongType>& dimensions, int originalShapeRank, size_t stripeIdx) const {
  // No need for locking - caller handles locking (e.g., in getOrCreate)
  // NOTE: This method only navigates to the dimension level — it does NOT
  // navigate through shape/dtype levels. It is used only by exists() for
  // basic presence checks. For full matching, use enhancedSearch().
  const TadTrieNode* current = _roots[stripeIdx].get();

  int deviceId = AffinityManager::currentDeviceId();
  current = findChild(current, deviceId, 0, false, originalShapeRank);
  if (!current) return nullptr;

  // Second level: dimension length (now level 1)
  current = findChild(current, dimensions.size(), 1, false, originalShapeRank);
  if (!current) return nullptr;

  // Third level: dimensions (now starting at level 2)
  for (size_t i = 0; i < dimensions.size(); i++) {
    current = findChild(current, dimensions[i], i + 2, true, originalShapeRank);
    if (!current) return nullptr;
  }

  return current->pack();
}

std::shared_ptr<TadPack> DirectTadTrie::getOrCreate(std::vector<LongType>& dimensions, LongType* originalShape) {
  if (!originalShape) {
    THROW_EXCEPTION("Original shape cannot be null in TAD calculation");
  }

  // Use the enhanced hash computation for better distribution
  const size_t stripeIdx = computeStrideAwareHash(dimensions, originalShape);

  // First try a read-only lookup
  {
    SHARED_LOCK_TYPE<MUTEX_TYPE> readLock(_mutexes[stripeIdx]);
    std::shared_ptr<TadPack> existing = enhancedSearch(dimensions, originalShape, stripeIdx);
    if (existing) {
      return existing;
    }
  }

  // If not found, use insert which will handle the write lock
  return insert(dimensions, originalShape);
}

std::shared_ptr<TadPack> DirectTadTrie::insert(std::vector<LongType>& dimensions, LongType* originalShape) {
  if (!originalShape) {
    THROW_EXCEPTION("Original shape cannot be null in TAD calculation");
  }

  int rank = shape::rank(originalShape);
  // Use the enhanced hash computation for better distribution
  const size_t stripeIdx = computeStrideAwareHash(dimensions, originalShape);
  // Use exclusive lock for write operation (inserting new TAD packs)
  EXCLUSIVE_LOCK_TYPE<MUTEX_TYPE> lock(_mutexes[stripeIdx]);

  // Check if a compatible TadPack already exists
  std::shared_ptr<TadPack> existing = enhancedSearch(dimensions, originalShape, stripeIdx);
  if (existing) {
    return existing;
  }

  // No compatible TadPack found, create a new one
  TadTrieNode* current = _roots[stripeIdx].get();

  int deviceId = AffinityManager::currentDeviceId();
  current = current->findOrCreateChild(deviceId, 0, false, rank);
  if (!current) {
    THROW_EXCEPTION("Failed to create device ID node");
  }

  // Second level: dimension length node with shape rank (now level 1)
  current = current->findOrCreateChild(dimensions.size(), 1, false, rank);
  if (!current) {
    THROW_EXCEPTION("Failed to create dimension length node");
  }

  // Third level: dimension nodes with shape rank (now starting at level 2)
  for (size_t i = 0; i < dimensions.size(); i++) {
    current = current->findOrCreateChild(dimensions[i], i + 2, true, rank);
    if (!current) {
      THROW_EXCEPTION("Failed to create dimension node");
    }
  }

  // Fourth level: original shape dimensions to prevent collisions between
  // arrays with the same rank and TAD dims but different shapes.
  // E.g., [1,4,512,512]@dim3 vs [1,1,1,2]@dim3 both have rank=4, dims={3},
  // but need different TAD packs (2048 vs 2 offsets).
  int shapeLevel = dimensions.size() + 2;
  LongType* shapeOf = shape::shapeOf(originalShape);
  for (int i = 0; i < rank; i++) {
    current = current->findOrCreateChild(shapeOf[i], shapeLevel + i, false, rank);
    if (!current) {
      THROW_EXCEPTION("Failed to create shape dimension node");
    }
  }

  // Fifth level: original strides and layout metadata. These are part of the
  // logical TAD identity because offsets and TAD shape strides are derived from
  // the original strides. Do not rely on the stripe hash alone for this.
  int strideLevel = shapeLevel + rank;
  LongType* strides = shape::stride(originalShape);
  for (int i = 0; i < rank; i++) {
    current = current->findOrCreateChild(strides[i], strideLevel + i, false, rank);
    if (!current) {
      THROW_EXCEPTION("Failed to create stride node");
    }
  }

  int metadataLevel = strideLevel + rank;
  current = current->findOrCreateChild(shape::elementWiseStride(originalShape),
                                       metadataLevel, false, rank);
  if (!current) {
    THROW_EXCEPTION("Failed to create element-wise stride node");
  }

  current = current->findOrCreateChild(static_cast<LongType>(shape::order(originalShape)),
                                       metadataLevel + 1, false, rank);
  if (!current) {
    THROW_EXCEPTION("Failed to create order node");
  }

  // Sixth level: data type to prevent collisions between same-shaped arrays
  // with different dtypes (e.g., FLOAT32 vs FLOAT16)
  current = current->findOrCreateChild(
      static_cast<LongType>(ArrayOptions::dataType(originalShape)),
      metadataLevel + 2, false, rank);
  if (!current) {
    THROW_EXCEPTION("Failed to create dtype node");
  }

  // Create the TadPack only if it doesn't exist yet
  if (!current->pack()) {
    TadCalculator *calculator = nullptr;
    std::shared_ptr<TadPack> newPack;

    try {
      calculator = new TadCalculator(originalShape);
      calculator->createTadPack(dimensions);

      // Create a new TadPack with full dimension information
      // Use releaseOffsets() to transfer ownership of the offsets buffer to TadPack
      // Wrap in shared_ptr for proper memory management
      newPack = std::make_shared<TadPack>(
          calculator->tadShape(),
          calculator->releaseOffsets(),  // Transfer ownership
          calculator->numberOfTads(),
          dimensions.data(),
          dimensions.size(),
          calculator->tadShapeOwnership());

      // Store the TadPack in the node
      // setPack now also caches the signature for future fast comparisons
      // Pass originalShape so the signature stores the original array's shape
      current->setPack(newPack, originalShape);

      // Update approximate live counters and enforce a bounded CPU TAD cache budget
      // so long-running variable-shape CPU workloads never accumulate unbounded TAD
      // offset arrays. Only CPU strips unheld packs automatically: CUDA/Vulkan may
      // bake TAD device pointers into captured graphs.
      LongType addedBytes = 0;
      if (newPack->primaryShapeInfo() != nullptr) {
        addedBytes += shape::shapeInfoLength(newPack->primaryShapeInfo()) * static_cast<LongType>(sizeof(LongType));
      }
      if (newPack->primaryOffsets() != nullptr) {
        addedBytes += newPack->numberOfTads() * static_cast<LongType>(sizeof(LongType));
      }
      _stripeCounts[stripeIdx].fetch_add(1, std::memory_order_relaxed);
      LongType approxBytes = _current_bytes.fetch_add(addedBytes, std::memory_order_relaxed) + addedBytes;
      LongType approxEntries = _current_entries.fetch_add(1, std::memory_order_relaxed) + 1;
      LongType prevPeakEntries = _peak_entries.load(std::memory_order_relaxed);
      while (approxEntries > prevPeakEntries &&
             !_peak_entries.compare_exchange_weak(prevPeakEntries, approxEntries, std::memory_order_relaxed)) {}
      LongType prevPeakBytes = _peak_bytes.load(std::memory_order_relaxed);
      while (approxBytes > prevPeakBytes &&
             !_peak_bytes.compare_exchange_weak(prevPeakBytes, approxBytes, std::memory_order_relaxed)) {}
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
      constexpr LongType kDefaultCpuTadMaxBytes = 64LL * 1024LL * 1024LL;
      constexpr LongType kDefaultCpuTadMaxEntries = 8192LL;
      if ((approxBytes > kDefaultCpuTadMaxBytes || approxEntries > kDefaultCpuTadMaxEntries) &&
          !_shutdownInProgress.load(std::memory_order_acquire)) {
        // Evict unheld packs from this stripe (newPack stays alive via local shared_ptr
        // and is kept in the trie).
        std::vector<TadTrieStep> path;
        std::vector<HeldTadPack> held;
        LongType beforeEntries = 0, beforeBytes = 0;
        countEntriesAndBytes(_roots[stripeIdx].get(), beforeEntries, beforeBytes);
        takeTadPacks(_roots[stripeIdx].get(), path, held);
        _roots[stripeIdx] = std::make_unique<TadTrieNode>(0, 0, false);
        for (auto& entry : held) {
          TadTrieNode* node = _roots[stripeIdx].get();
          for (const auto& step : entry.path) {
            node = node->findOrCreateChild(step.value, step.level, step.isDimension, step.shapeRank);
          }
          node->setPack(std::move(entry.pack));
        }
        LongType afterEntries = 0, afterBytes = 0;
        countEntriesAndBytes(_roots[stripeIdx].get(), afterEntries, afterBytes);
        _stripeCounts[stripeIdx].store(static_cast<size_t>(afterEntries), std::memory_order_relaxed);
        LongType freedEntries = std::max<LongType>(0, beforeEntries - afterEntries);
        LongType freedBytes = std::max<LongType>(0, beforeBytes - afterBytes);
        if (freedEntries > 0) {
          LongType curE = _current_entries.load(std::memory_order_relaxed);
          while (!_current_entries.compare_exchange_weak(curE, std::max<LongType>(0, curE - freedEntries),
                                                         std::memory_order_relaxed)) {}
        }
        if (freedBytes > 0) {
          LongType curB = _current_bytes.load(std::memory_order_relaxed);
          while (!_current_bytes.compare_exchange_weak(curB, std::max<LongType>(0, curB - freedBytes),
                                                       std::memory_order_relaxed)) {}
        }
      }
#endif

      // Clean up the calculator (safe now that offsets ownership was transferred)
      delete calculator;
      calculator = nullptr;
      return newPack;

    } catch (const std::exception& e) {
      // Clean up on exception to prevent memory leaks
      // shared_ptr will automatically clean up newPack
      if (calculator != nullptr) {
        delete calculator;
        calculator = nullptr;
      }
      std::string msg = "TAD creation failed: ";
      msg += e.what();
      THROW_EXCEPTION(msg.c_str());
    }
  }

  return current->pack();
}


const TadTrieNode* DirectTadTrie::findChild(const TadTrieNode* node, LongType value, int level, bool isDimension, int shapeRank) const {
  if (!node) return nullptr;

  for (const auto& child : node->children()) {
    if (child->value() == value &&
        child->level() == level &&
        child->isDimension() == isDimension &&
        child->shapeRank() == shapeRank) {
      return child.get();
    }
  }

  return nullptr;
}

void DirectTadTrie::clear() {
  if (_shutdownInProgress.load(std::memory_order_acquire)) {
    return;  // Let the OS reclaim memory at exit - this is safe
  }

  // Frees every pack only the trie holds, and keeps the packs something else still holds: callers
  // holding the pack they were given, and the registry that pins every pack NativeOps hands to Java.
  // Dropping a held pack freed nothing, and the next request for the same TAD then built and pinned a
  // duplicate, so each clear (after every inference, and every N ops on CPU) grew native memory, and
  // the Java wrappers keyed by pack address, without bound.
  LongType entries = 0;
  LongType bytes = 0;
  for (size_t i = 0; i < NUM_STRIPES; i++) {
    EXCLUSIVE_LOCK_TYPE<MUTEX_TYPE> lock(_mutexes[i]);

    std::vector<TadTrieStep> path;
    std::vector<HeldTadPack> held;
    takeTadPacks(_roots[i].get(), path, held);

    // The old nodes no longer hold packs, so replacing the root only frees the nodes
    _roots[i] = std::make_unique<TadTrieNode>(0, 0, false);
    _stripeCounts[i].store(0);

    // A held pack goes back to the same path in the same stripe, so lookups find it again
    for (auto& entry : held) {
      TadTrieNode* node = _roots[i].get();
      for (const auto& step : entry.path) {
        node = node->findOrCreateChild(step.value, step.level, step.isDimension, step.shapeRank);
      }
      node->setPack(std::move(entry.pack));
    }
    countEntriesAndBytes(_roots[i].get(), entries, bytes);
  }

  // Peak values are kept for diagnostics
  _current_entries.store(entries);
  _current_bytes.store(bytes);
}

void DirectTadTrie::countEntriesAndBytes(const TadTrieNode* node, LongType& entries, LongType& bytes) const {
  if (node == nullptr) return;

  // If this node has a TadPack, count it
  auto pack = node->pack();
  if (pack != nullptr) {
    entries++;

    // Calculate total bytes for this TadPack
    // Shape info buffer
    const LongType* shapeInfo = pack->primaryShapeInfo();
    if (shapeInfo != nullptr) {
      LongType shapeInfoLength = shape::shapeInfoLength(shapeInfo);
      bytes += shapeInfoLength * sizeof(LongType);
    }

    // Offsets buffer
    const LongType* offsets = pack->primaryOffsets();
    if (offsets != nullptr) {
      LongType numTads = pack->numberOfTads();
      bytes += numTads * sizeof(LongType);
    }
  }

  // Recursively count children
  const std::vector<std::unique_ptr<TadTrieNode>>& children = node->children();
  for (const auto& child : children) {
    countEntriesAndBytes(child.get(), entries, bytes);
  }
}

LongType DirectTadTrie::getCachedEntries() const {
  LongType total_entries = 0;
  LongType total_bytes = 0;

  // Count entries across all stripes
  for (size_t i = 0; i < NUM_STRIPES; i++) {
    // Lock this stripe for reading
    SHARED_LOCK_TYPE<MUTEX_TYPE> lock(_mutexes[i]);

    const TadTrieNode* root = _roots[i].get();
    if (root != nullptr) {
      countEntriesAndBytes(root, total_entries, total_bytes);
    }
  }

  // Update current counters
  _current_entries.store(total_entries);
  _current_bytes.store(total_bytes);

  // Update peak if current exceeds it
  LongType current_peak = _peak_entries.load();
  while (total_entries > current_peak) {
    if (_peak_entries.compare_exchange_weak(current_peak, total_entries)) {
      break;
    }
  }

  current_peak = _peak_bytes.load();
  while (total_bytes > current_peak) {
    if (_peak_bytes.compare_exchange_weak(current_peak, total_bytes)) {
      break;
    }
  }

  return total_entries;
}

LongType DirectTadTrie::getCachedBytes() const {
  // getCachedEntries() updates both entries and bytes
  getCachedEntries();
  return _current_bytes.load();
}

LongType DirectTadTrie::getPeakCachedEntries() const {
  return _peak_entries.load();
}

LongType DirectTadTrie::getPeakCachedBytes() const {
  return _peak_bytes.load();
}

void DirectTadTrie::buildStringRepresentation(const TadTrieNode* node, std::stringstream& ss,
                                              const std::string& indent, int currentDepth,
                                              int maxDepth, int& entriesShown, int maxEntries) const {
  if (node == nullptr) return;
  if (maxDepth != -1 && currentDepth > maxDepth) return;
  if (maxEntries != -1 && entriesShown >= maxEntries) return;

  // Check if this node has a TadPack
  auto pack = node->pack();
  if (pack != nullptr) {
    entriesShown++;

    // Display node info
    ss << indent << "Node[level=" << node->level()
       << ", value=" << node->value()
       << ", isDim=" << (node->isDimension() ? "true" : "false")
       << ", rank=" << node->shapeRank()
       << "]\n";

    // Display TAD pack details
    const LongType* shapeInfo = pack->primaryShapeInfo();
    if (shapeInfo != nullptr) {
      int rank = shape::rank(shapeInfo);
      ss << indent << "  TAD Shape: rank=" << rank
         << ", order=" << shape::order(shapeInfo)
         << ", dtype=" << DataTypeUtils::asString(ArrayOptions::dataType(shapeInfo)) << "\n";

      // Display TAD dimensions
      ss << indent << "  TAD Dims: [";
      const LongType* dims = shape::shapeOf(shapeInfo);
      for (int i = 0; i < rank; i++) {
        if (i > 0) ss << ", ";
        ss << dims[i];
      }
      ss << "]\n";

      // Display TAD strides
      ss << indent << "  TAD Strides: [";
      const LongType* strides = shape::stride(shapeInfo);
      for (int i = 0; i < rank; i++) {
        if (i > 0) ss << ", ";
        ss << strides[i];
      }
      ss << "]\n";
    }

    // Display number of TADs and offset info
    LongType numTads = pack->numberOfTads();
    ss << indent << "  Number of TADs: " << numTads << "\n";

    // Display memory usage
    LongType shapeInfoBytes = 0;
    LongType offsetsBytes = 0;
    if (shapeInfo != nullptr) {
      LongType shapeInfoLength = shape::shapeInfoLength(shapeInfo);
      shapeInfoBytes = shapeInfoLength * sizeof(LongType);
    }
    if (pack->primaryOffsets() != nullptr) {
      offsetsBytes = numTads * sizeof(LongType);
    }
    ss << indent << "  Memory: shape_info=" << shapeInfoBytes
       << " bytes, offsets=" << offsetsBytes
       << " bytes, total=" << (shapeInfoBytes + offsetsBytes) << " bytes\n";

    if (maxEntries != -1 && entriesShown >= maxEntries) {
      ss << indent << "  ... (max entries reached)\n";
      return;
    }
  }

  // Recursively process children
  const std::vector<std::unique_ptr<TadTrieNode>>& children = node->children();
  if (!children.empty() && (maxDepth == -1 || currentDepth < maxDepth)) {
    for (const auto& child : children) {
      if (maxEntries != -1 && entriesShown >= maxEntries) break;
      buildStringRepresentation(child.get(), ss, indent + "  ", currentDepth + 1,
                               maxDepth, entriesShown, maxEntries);
    }
  }
}

std::string DirectTadTrie::toString(int maxDepth, int maxEntries) const {
  std::stringstream ss;

  // Get current statistics
  LongType totalEntries = getCachedEntries();
  LongType totalBytes = getCachedBytes();
  LongType peakEntries = getPeakCachedEntries();
  LongType peakBytes = getPeakCachedBytes();

  // Header
  ss << "DirectTadTrie [" << NUM_STRIPES << " stripes]\n";
  ss << "Current: " << totalEntries << " entries, " << totalBytes << " bytes\n";
  ss << "Peak: " << peakEntries << " entries, " << peakBytes << " bytes\n";
  ss << "Showing: max depth=" << (maxDepth == -1 ? "unlimited" : std::to_string(maxDepth))
     << ", max entries=" << (maxEntries == -1 ? "unlimited" : std::to_string(maxEntries)) << "\n";
  ss << "---\n";

  int entriesShown = 0;

  // Traverse each stripe
  for (size_t i = 0; i < NUM_STRIPES; i++) {
    // Lock this stripe for reading
    SHARED_LOCK_TYPE<MUTEX_TYPE> lock(_mutexes[i]);

    const TadTrieNode* root = _roots[i].get();
    if (root != nullptr && !root->children().empty()) {
      ss << "Stripe " << i << ":\n";
      buildStringRepresentation(root, ss, "  ", 0, maxDepth, entriesShown, maxEntries);

      if (maxEntries != -1 && entriesShown >= maxEntries) {
        ss << "... (max entries limit reached, " << (totalEntries - entriesShown)
           << " more entries not shown)\n";
        break;
      }
    }
  }

  if (entriesShown == 0) {
    ss << "(Cache is empty)\n";
  }

  return ss.str();
}

void DirectTadTrie::getCachedPointers(std::unordered_set<void*>& out_pointers) const {
  // Traverse all stripes and collect TadPack pointers
  for (size_t i = 0; i < NUM_STRIPES; i++) {
    SHARED_LOCK_TYPE<MUTEX_TYPE> lock(_mutexes[i]);

    const TadTrieNode* root = _roots[i].get();
    if (root != nullptr) {
      collectCachedPointers(root, out_pointers);
    }
  }
}

void DirectTadTrie::collectCachedPointers(const TadTrieNode* node, std::unordered_set<void*>& out_pointers) const {
  if (node == nullptr) return;

  // If this node has a TadPack, add it to the set
  auto pack = node->pack();
  if (pack != nullptr) {
    out_pointers.insert(pack.get());
  }

  // Recursively collect from all children
  for (const auto& child : node->children()) {
    collectCachedPointers(child.get(), out_pointers);
  }
}

}  // namespace sd
