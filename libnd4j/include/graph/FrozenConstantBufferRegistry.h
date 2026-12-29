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

#ifndef SD_GRAPH_FROZEN_CONSTANT_BUFFER_REGISTRY_H
#define SD_GRAPH_FROZEN_CONSTANT_BUFFER_REGISTRY_H

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace sd {
class DataBuffer;

namespace graph {

/**
 * Registers the set of DataBuffers produced by sealed frozenConstantSlot()
 * outputs of `planOwner` (along with each buffer's contentGeneration at seal
 * time). Replaces any prior registration for `planOwner`.
 *
 * Consumers (e.g. oneDNN weight caches) can treat a registered buffer as
 * immutable for as long as its contentGeneration matches and `planOwner` has
 * not cleared/unsealed it, avoiding per-call content hashing over derived
 * constant weights (such as WeightNorm conv1d kernels and ONNX LSTM weights).
 */
void registerSealedFrozenConstantBuffers(
    const void* planOwner,
    const std::vector<std::pair<const sd::DataBuffer*, uint64_t>>& buffers);

/**
 * Unregisters all sealed frozen-constant DataBuffers owned by `planOwner`.
 * Must be called whenever frozen constants are invalidated, demoted, released,
 * or before `planOwner` destroys its output arrays.
 */
void clearSealedFrozenConstantBuffers(const void* planOwner);

/**
 * Returns true iff `db` is currently registered as a sealed DSP frozen-constant
 * buffer with matching `contentGen`. O(1) atomic fast-path when no plan has
 * registered buffers.
 */
bool isSealedFrozenConstantBuffer(const sd::DataBuffer* db, uint64_t contentGen);

/**
 * Thread-local packed weight cache lifecycle hooks (conv1d, deconv1d, matmul, LSTM).
 * Allows plan release (`clearSealedFrozenConstantBuffers`) to surgically evict dead
 * weight pointers and `trimMemoryPool()` to purge stale thread-local packed weights
 * without link-time coupling to optional helper backends (e.g. oneDNN).
 */
struct ThreadLocalWeightCacheHooks {
  void* ctx = nullptr;
  void (*evictPtrs)(void* ctx, const void* const* ptrs, size_t count) = nullptr;
  void (*clearAll)(void* ctx) = nullptr;
};

void registerThreadLocalWeightCache(const ThreadLocalWeightCacheHooks& hooks);
void unregisterThreadLocalWeightCache(void* ctx);
void purgeThreadLocalWeightCaches();
uint64_t weightCachePurgeEpoch();

}  // namespace graph
}  // namespace sd

#endif  // SD_GRAPH_FROZEN_CONSTANT_BUFFER_REGISTRY_H
