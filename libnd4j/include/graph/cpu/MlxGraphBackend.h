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

#ifndef LIBND4J_MLX_GRAPH_BACKEND_H
#define LIBND4J_MLX_GRAPH_BACKEND_H

#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/CompiledSegmentRegistry.h>
#include <graph/NativeDynamicShapePlan.h>

#include <config.h>

#if HAVE_MLX

#include <graph/cpu/MlxIRBuilder.h>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * MLX Apple Silicon graph backend for the native plan executor.
 *
 * Compiles fused Metal GPU kernels from NativeSlot segments using
 * MlxIRBuilder (mlx::core lazy computation graphs) evaluated via Metal.
 *
 * Supported op groups:
 *   Element-wise (binary, unary, comparison, logical, ternary, identity, cast)
 *   Reductions, matmul, normalization, shape manipulation, data movement, constant gen
 *   Convolution (conv2d, depthwise_conv2d)
 *
 * This lane has no RoPE (mx::fast::rope), GQA, flash attention, sliding
 * window attention, fused_rms_norm_swiglu, KV cache update, embedding
 * lookup, or top-k primitive. A forward attention op falls through to the
 * generic ATTENTION composite's native fallback like every other unbuilt
 * lowering. Do not add a capability line here without the matching
 * primitive landing in the same change.
 *
 * Resolution priority in the shared backend catalog:
 *   MLX (Apple Silicon) > oneDNN (Intel) > ACL (ARM) > MLIR JIT (universal)
 *
 * This is the highest-priority CPU backend on macOS/Apple Silicon.
 */
class MlxGraphBackend : public GraphBackend {
 public:
  MlxGraphBackend();
  ~MlxGraphBackend() override;

  // name() is the backend's fixed registry identifier, looked up verbatim by
  // BackendPlanManager::setSegmentBackendOverride and matched verbatim by
  // DspHandle::availableBackends()/segmentCompiledBackend() -- see
  // DspMatmulVectorAndBatchLaneTest.java's MLX = "MLX Apple Silicon"
  // constant, used identically to how ACL ("ARM ACL") and NNAPI
  // ("Android NNAPI") never vary their registry name by host even though
  // their *availability* is host/toolchain-gated. Keep this a fixed string
  // across platforms; report the backend actually running (Metal/CUDA/CPU)
  // in diagnostics only -- see mlxBackendLabel() in MlxGraphBackend.cpp.
  const char* name() const override { return "MLX Apple Silicon"; }
  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const override {
    auto policy = GraphBackend::planningPolicy(request);
    policy.artifactKind = GraphBackendArtifactKind::DIRECT_COMPILED;
    // compileSegment lowers the admitted range as one dispatch range
    // (planDispatchRange) and fails the segment on a decline, like
    // MlirCpuGraphBackend / NvrtcGraphBackend / PtxGraphBackend: the plan must
    // split at every boundary the lane's own range admission rejects.
    policy.requiresCapabilityPartitioning = true;
    return policy;
  }
  // RowDispatch.h lowering lane: names mlx's registered KernelLane tables
  // (MlxKernelExprLane.cpp's registerLaneTables<MlxExprLane>) so
  // GraphBackend.h's defaults answer canFuseSegment / canResolveSegment /
  // canResolveSlot / segmentRejection / slotRejection centrally, from this
  // engine's registered DeviceProfile (MlxGraphBackend.cpp's
  // buildMlxDeviceProfile) and dispatchSlot's own per-row admission. This
  // backend overrides none of those -- every one of them answers from the
  // slot's registered device profile as GraphBackend::slotDeviceProfile
  // resolves it: the profile states the device's hardware truthfully (Metal
  // has no f64), and a type the device lacks is legalized by this engine's
  // lowering (TypeLegalization, ADR-0184), never promised by a profile
  // override or moved to another device.
  const char* kernelLaneEngine() const override;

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

  static MlxGraphBackend& getInstance();

 private:
  MlxIRBuilder irBuilder_;

  // Segment-owned compiled artifact. MLX graphs are lazy and snapshot their
  // input buffers when built, so the artifact records the admitted contract
  // and executeSegment rebuilds the graph from the current inputs; only the
  // snapshots of plan constants are kept between executions.
  struct CompiledSegment {
    LongType shapeKey;
    bool valid;
    std::shared_ptr<std::mutex> executionMtx = std::make_shared<std::mutex>();
    // Slot count of the owning plan; executeSegment's interface does not carry it.
    int totalSlots = 0;
    std::string deviceId;

    // ArgMapping from GraphBackendCommon.h
    std::vector<ArgMapping> argMappings;

    // Per-slot compilation audit
    std::vector<CompilationAuditEntry> compilationAudit;

    // Bridge copies of the segment's plan constants, made on first use and
    // kept for later executions (MlxIRBuilder::RetainedInputs).
    MlxIRBuilder::RetainedInputs retainedInputs;

    // Published evidence (EmissionEvidence.h): the generated slots' central dispatches, the artifact identity their
    // COMPILED / EXECUTED / CACHE_REUSED facts name, and which run facts were published (read and set under
    // executionMtx).
    std::vector<kernelspec::RowDispatch> dispatches;
    std::string artifactIdentity;
    bool executionEvidencePublished = false;
    bool cacheEvidencePublished = false;

    CompiledSegment() : shapeKey(0), valid(false) {}

    void invalidate() {
      std::lock_guard<std::mutex> lock(*executionMtx);
      valid = false;
      argMappings.clear();
      retainedInputs.entries.clear();
    }
  };

  // Segments own their artifacts; the singleton keeps weak references only
  // for explicit invalidation.
  CompiledSegmentRegistry<CompiledSegment> compiledArtifacts_;

  CompilationAuditStore lastCompilationAudit_;

  // Cached availability check result
  mutable bool availabilityChecked_ = false;
  mutable bool available_ = false;
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX
#endif  // LIBND4J_MLX_GRAPH_BACKEND_H
