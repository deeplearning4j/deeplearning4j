/* ******************************************************************************
 *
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

#ifndef LIBND4J_PTX_GRAPH_BACKEND_H
#define LIBND4J_PTX_GRAPH_BACKEND_H

#include <graph/GraphBackend.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/gpu/JitGraphBackendCommon.h>

#ifdef SD_CUDA

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

/**
 * PTX template GPU backend for the native plan executor.
 *
 * Generates PTX assembly text directly via string templates for fused
 * element-wise chains. No compilation step -- the PTX text is loaded
 * directly via cuModuleLoadDataEx, which JIT-compiles PTX to SASS.
 *
 * This is the fastest "compilation" path (just string concatenation)
 * but produces less optimized code than NVRTC or Triton. Only ops with an
 * eager-exact PTX lowering are admitted; transcendental ops (PTX offers only
 * .approx instructions for them) are not fused by this backend.
 *
 * Dispatch priority: Triton -> NVRTC -> PTX -> CUDA Graphs -> slot-by-slot
 */
class PtxGraphBackend : public GraphBackend {
 public:
  PtxGraphBackend();
  ~PtxGraphBackend() override;

  const char* name() const override { return "PTX Template"; }
  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const override {
    auto policy = GraphBackend::planningPolicy(request);
    policy.requiresPlatformReplayHandle = true;
    policy.requiresCaptureSafeNativeRanges = true;
    policy.artifactKind = GraphBackendArtifactKind::PLATFORM_REPLAY_REQUIRED;
    return policy;
  }
  bool canFuseSegment(NativeSlot* slots, int start, int end) override;

  bool compileSegment(GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey,
                      int totalSlots = 0,
                      int* requestedOutputSlotIndices = nullptr,
                      int numRequestedOutputs = 0) override;

  Status executeSegment(GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots,
                        void* stream) override;

  void invalidateCache() override;

  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override;

  static PtxGraphBackend& getInstance();

 private:
  std::unordered_map<JitSegmentCacheKey, JitCompiledKernel, JitSegmentCacheHash> cache_;
  std::mutex cacheMtx_;
  std::vector<CompilationAuditEntry> lastCompilationAudit_;

  // Generate PTX text for a fused chain following the shared JIT kernel ABI
  // (JitGraphBackendCommon.h). Fills result.argMap from the plan. Returns ""
  // when an op has no eager-exact PTX lowering.
  std::string generatePtx(NativeSlot* slots, int startSlot, int endSlot,
                           const JitSegmentPlan& plan,
                           JitCompiledKernel& result);

  // Get SM version for PTX target directive
  static int getSmVersion();
};

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
#endif  // LIBND4J_PTX_GRAPH_BACKEND_H
