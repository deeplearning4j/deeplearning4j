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
// ADR-0191 phase 3: the one compiled-segment registry and the one compile
// audit every graph backend uses.
//
// A backend's compiled artifact is owned by the segment
// (GraphSegment::setCompiledGraphBackendArtifact). The backend singleton only
// observes the live artifacts weakly so invalidateCache() can retire every one
// of them. Each backend used to repeat this as a weak_ptr vector, a mutex, a
// prune-then-push on publication and an invalidate-all loop, plus a
// lastCompilationAudit_ vector that some backends read without the lock its
// writers held.
//
// Generations: invalidateAll() advances the registry generation. A build
// reads beginBuild() before it starts and publishes with publishIfCurrent();
// if an invalidation ran in between, the artifact was built against retired
// state and is not published.
//
// Kept out of every lowering-ABI closure (cmake/*LoweringSources.cmake): this
// is cache machinery, never emission.
//

#ifndef LIBND4J_GRAPH_COMPILED_SEGMENT_REGISTRY_H
#define LIBND4J_GRAPH_COMPILED_SEGMENT_REGISTRY_H

#include <graph/GraphBackend.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

/**
 * Weak registry of a backend's live segment-owned artifacts. `Artifact` must
 * provide `void invalidate()`, which takes the artifact's own execution lock,
 * marks it invalid and releases its compiled state.
 */
template <typename Artifact>
class CompiledSegmentRegistry {
 public:
  /** The generation a build starts under; pass it to publishIfCurrent(). */
  uint64_t beginBuild() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return generation_;
  }

  /**
   * Register a successfully built artifact. Returns false without registering
   * it when invalidateAll() ran after `buildGeneration` was read: the artifact
   * was built against retired state, and the caller discards it (its own
   * destructor releases it; it is never published to the segment).
   * `currentGeneration`, when non-null, receives the generation compared.
   * `onPublished` runs under the registry lock after registration, so handing
   * the artifact to its segment is atomic with invalidateAll(): an
   * invalidation either precedes the generation check or follows the hand-off,
   * never interleaves with it.
   */
  template <typename OnPublished>
  bool publishIfCurrent(const std::shared_ptr<Artifact>& artifact, uint64_t buildGeneration,
                        uint64_t* currentGeneration, OnPublished&& onPublished) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (currentGeneration != nullptr) *currentGeneration = generation_;
    if (buildGeneration != generation_) return false;
    pruneExpiredLocked();
    artifacts_.push_back(artifact);
    onPublished();
    return true;
  }

  /** Register an artifact unconditionally (a backend that serializes its builds with invalidation itself). */
  void publish(const std::shared_ptr<Artifact>& artifact) {
    std::lock_guard<std::mutex> lock(mtx_);
    pruneExpiredLocked();
    artifacts_.push_back(artifact);
  }

  /** Invalidate every live artifact and advance the generation. */
  void invalidateAll() {
    std::lock_guard<std::mutex> lock(mtx_);
    ++generation_;
    for (auto& weakArtifact : artifacts_) {
      if (auto artifact = weakArtifact.lock()) artifact->invalidate();
    }
    artifacts_.clear();
  }

 private:
  void pruneExpiredLocked() {
    artifacts_.erase(std::remove_if(artifacts_.begin(), artifacts_.end(),
                                    [](const std::weak_ptr<Artifact>& artifact) { return artifact.expired(); }),
                     artifacts_.end());
  }

  mutable std::mutex mtx_;
  uint64_t generation_ = 0;
  std::vector<std::weak_ptr<Artifact>> artifacts_;
};

/** The most recent compileSegment() audit of one backend, read and written under its own lock. */
class CompilationAuditStore {
 public:
  void set(std::vector<CompilationAuditEntry> audit) {
    std::lock_guard<std::mutex> lock(mtx_);
    audit_ = std::move(audit);
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mtx_);
    audit_.clear();
  }

  std::vector<CompilationAuditEntry> get() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return audit_;
  }

 private:
  mutable std::mutex mtx_;
  std::vector<CompilationAuditEntry> audit_;
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_COMPILED_SEGMENT_REGISTRY_H
