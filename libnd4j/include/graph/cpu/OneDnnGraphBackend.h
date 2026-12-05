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

#ifndef LIBND4J_ONEDNN_GRAPH_BACKEND_H
#define LIBND4J_ONEDNN_GRAPH_BACKEND_H

#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/CompiledSegmentRegistry.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/cpu/OneDnnBoundaryUnits.h>

#include <config.h>

#if HAVE_ONEDNN

#include <oneapi/dnnl/dnnl_graph.hpp>
#include <dnnl.hpp>

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

namespace dg = dnnl::graph;

// The single vendor storage representation map, shared by boundary binding
// and metadata-routed API emission. Conversion exactness is a separate token contract.
dg::logical_tensor::data_type oneDnnGraphDataType(DataType type);

/**
 * oneDNN Graph API backend for the native plan executor: a DELEGATION lane
 * (kernelspec::LaneKind::DELEGATION, ADR-0184).
 *
 * The backend runs a segment as the list of dnnl::graph ops the lane's two
 * sealed tables name (OneDnnGraphKernelExprLane.cpp's oneDnnExprTable /
 * oneDnnTensorTable) plus the centrally translated regions of its API
 * mappings. A segment holds only slots the lane admits: it lets oneDNN
 * partition and fuse the emitted ops, compiles the partitions, caches them by
 * shape key and executes them on the framework's own buffers. It runs no
 * native op and carries no native callback -- a slot the lane does not list is
 * run by the central dispatcher on another lane or as the native op, in a
 * segment of its own, and a segment the lane cannot build is a failed build.
 *
 * Pattern follows the existing sdpa.cpp implementation.
 */
class OneDnnGraphBackend : public GraphBackend {
 public:
  OneDnnGraphBackend();
  ~OneDnnGraphBackend() override;

  const char* name() const override { return "OneDNN Graph"; }
  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const override {
    auto policy = GraphBackend::planningPolicy(request);
    policy.artifactKind = GraphBackendArtifactKind::DIRECT_COMPILED;
    policy.requiresSuccessfulShapePrePass =
        request.executionMode == GraphExecutionMode::GEM_ONEDNN;
    policy.requiresCompleteLowering =
        request.executionMode == GraphExecutionMode::GEM_ONEDNN;
    // Under GEM_ONEDNN this lane is the only one and every range must lower
    // (requiresCompleteLowering), so the shared segment partitioner must split
    // where the central range admission refuses -- a storage-view retype edge
    // the lane cannot express inside one range (ADR-0141 "A storage-view
    // operand": oneDNN Graph declares no retypesStorageViewsInRange), or any
    // other range-level refusal -- instead of handing it a range it fails whole.
    // MLIR CPU, NNAPI, MLX, NVRTC and PTX declare the same. Under AUTO the
    // cascade offers a refused range to another lane, so segmentation there
    // is unchanged.
    policy.requiresCapabilityPartitioning =
        request.executionMode == GraphExecutionMode::GEM_ONEDNN;
    // supportsDataDependentExtents stays false: a compiled partition binds
    // fixed extents, so a data-dependent output extent (ADR-0144) is never on
    // this lane's op list. kernelspec::LaneTableTraits::dataDependentExtents
    // (OneDnnGraphKernelExprLane.cpp) states the same fact for central
    // admission, which declines such a slot (admitDispatch,
    // SLOT_DYNAMIC_OUTPUT_SIZE); the two agree.
    return policy;
  }
  // GraphBackend's defaults answer canResolveSlot / slotRejection /
  // canFuseSegment / canResolveSegment / segmentRejection from the central
  // dispatcher (kernelspec::kernelLaneSlotRejection / kernelLaneSegmentRejection)
  // using kernelLaneEngine() below plus the DeviceProfile
  // kernelspec::findDeviceProfile resolves for it. This backend owns
  // lowering (its KernelLane tables), never per-op admission.

  // The kernelspec::kEngineXxx lane whose registered KernelLane tables
  // (OneDnnGraphKernelExprLane.cpp's registerLaneTables call) answer this
  // backend's admission centrally. oneDNN Graph binds one CPU engine
  // (engine_, below), registered once at ordinal 0 with
  // kernelspec::registerDeviceProfile (OneDnnGraphBackend.cpp): storage
  // dtypes FLOAT32/BOOL (OneDnnGraphKernelExprLane.cpp's oneDnnDtype()),
  // matrixUnitTypes FLOAT32 for CONTRACT. GraphBackend's default
  // slotDeviceProfile (kernelspec::findDeviceProfile(kernelLaneEngine(),
  // slot.targetDeviceId)) resolves every slot to that one registered
  // device; this backend declares no override of its own.
  const char* kernelLaneEngine() const override;

  // A delegation lane carries no native-range executor: it inherits
  // GraphBackend's no-op setNativeSlotExecutor/clearNativeSlotExecutor, and
  // the request- and resizer-carrying overloads of compileSegment/
  // executeSegment forward to the two entries below. Every slot of a segment
  // is on this lane's op list, or the build fails with the slot and the reason
  // -- under every execution mode alike, GEM_ONEDNN's strict one included.
  bool compileSegment(GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey,
                      int totalSlots = 0,
                      int* requestedOutputSlotIndices = nullptr,
                      int numRequestedOutputs = 0) override;

  // A segment whose GraphSegment::def.rangeHasDataDependentExtent is set never
  // reaches this lane (supportsDataDependentExtents is false); the entry fails
  // such a segment closed instead of running it against outputs sized for a
  // stale extent.
  Status executeSegment(GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots,
                        void* stream) override;

  void invalidateCache() override;

  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override;

  static OneDnnGraphBackend& getInstance();

 private:
  dnnl::engine engine_;

  // Thread-local stream for reduced allocation overhead
  dnnl::stream& getThreadStream();

  // Map NDArray DataType to oneDNN graph logical tensor data type.
  static dg::logical_tensor::data_type mapDataType(DataType dt);

  struct CentralArtifactEvidence {
    std::vector<kernelspec::RowDispatch> dispatches;
    std::string identity;
    std::once_flag compiled, executed, reused;
    void publish(kernelspec::CentralLaneEvidenceStage stage);
  };

  // Cached compiled segment: partitions + compiled partition objects
  struct CompiledSegment {
    LongType shapeKey;
    bool valid;
    std::mutex* executionMtx = new std::mutex();
    // Owned by this segment (deleted in the destructor, transferred by move).
    CentralArtifactEvidence* evidence = new CentralArtifactEvidence();

    // One compiled partition per oneDNN partition (usually 1 for a fusible segment)
    struct PartitionEntry {
      dg::compiled_partition compiledPartition;
      std::vector<size_t> inputTensorIds;   // Logical tensor IDs for inputs
      std::vector<size_t> outputTensorIds;  // Logical tensor IDs for outputs

      // Compiled logical tensor descriptors queried from oneDNN. Runtime tensor
      // wrappers bind the current framework buffers to these immutable contracts.
      struct CachedTensor {
        dg::logical_tensor lt;
      };
      std::vector<CachedTensor> cachedInputTensors;
      std::vector<CachedTensor> cachedOutputTensors;

      // Slot range this partition covers
      int startSlot = -1;
      int endSlot = -1;
    };
    std::vector<PartitionEntry> partitions;

    // Execution order: indices into `partitions`, in scheduleUnits order
    // (BackendUnitSchedule.h) -- port tensor dependencies plus slot order --
    // across every island of the segment. oneDNN's own get_partitions() order
    // knows nothing of framework-level slot dependencies such as a DSP
    // shape-pre-pass in-place alias (one slot's output buffer == an earlier
    // slot's output buffer), so the partitions are never walked in storage
    // order.
    std::vector<size_t> partitionSchedule;

    // A host pass the lane emitted (OneDnnBoundaryUnits.h), with the compiled
    // descriptor of every tensor it reads and writes, in its own order.
    struct HostPassEntry {
      OneDnnHostPass pass;
      std::vector<dg::logical_tensor> readTensors;
      std::vector<dg::logical_tensor> writeTensors;
    };
    std::vector<HostPassEntry> hostPasses;

    // What executeSegment runs, in order: every partition of partitionSchedule
    // with the host passes interleaved where scheduleUnits placed them
    // (oneDnnBoundaryUnitSchedule). A host pass runs on every execution.
    struct ScheduleStep {
      bool hostPass = false;
      size_t index = 0;  // into hostPasses when hostPass, else into partitions
    };
    std::vector<ScheduleStep> schedule;

    // Tensor ID of a lane tensor view -> the tensor it is a view of, with that
    // tensor's compiled descriptor. A view owns no storage: it binds its
    // source's buffer (a slot array, a constant or an intermediate), and a
    // slot array is checked against the source's descriptor.
    struct TensorAlias {
      size_t sourceId = 0;
      dg::logical_tensor source;
    };
    std::unordered_map<size_t, TensorAlias> tensorAliases;

    // The vendor-fusion rules (OneDnnGraphKernelExprLane.cpp's
    // oneDnnApplyFusionRules) that fired while this segment's slots were
    // emitted, one "RULE:count" entry per rule, summed across the segment.
    // Reported with the compile outcome; an executor never reads it.
    std::vector<std::string> fusionRules;

    // Tensor ID → slot mapping for wiring inputs/outputs at execution time
    // Maps tensor ID to: >=0 = outputSlot index, <0 = -(externalInputIndex+1)
    std::unordered_map<size_t, int> tensorIdToSlotMap;

    // Tensor ID -> the array DataType a slot/external tensor was built over,
    // recorded only where the tensor's logical type is not that array's own
    // mapped type: a storage view held at its read type, or a forwarded INT32
    // carried as f32 bits (OneDnnGraphKernelExprLane.h's oneDnnOperandHolding).
    // The execute-time descriptor check binds such a tensor to exactly this
    // array dtype.
    std::unordered_map<size_t, DataType> tensorIdBoundLiveType;

    // Tensor ID -> literal FLOAT32 payload for a OneDnnGraphKernelExprLane
    // constant (CONST_F/SCALAR_PARAM/NEG's minted
    // `property_type::constant` partition inputs; see
    // OneDnnGraphKernelExprLane.h's OneDnnKernelExprConstant). A tensor ID
    // present here is neither a real output slot nor an external input and
    // must be checked before tensorIdToSlotMap in every lookup. The host
    // buffer is this plain map value itself -- owned by this CompiledSegment
    // (no separate allocation to free) and lives exactly as long as the
    // segment it is compiled into.
    std::unordered_map<size_t, float> constantBuffers;

    // Tensor ID -> owned FLOAT32 scratch buffer for a OneDnnGraphKernelExprLane
    // intermediate: a value a lane minted with `freshLike` that is neither
    // this segment's real output slot/external-input (those stay in
    // tensorIdToSlotMap) nor a literal constant (those stay in
    // constantBuffers). An intermediate id reaches this map only when it
    // ends up a partition boundary port -- i.e. oneDNN did NOT fuse the ops
    // producing/consuming it into the same partition (proven to happen for
    // e.g. any WIDEN/NARROW TypeCast at a bf16/f16 body's edges, since
    // TypeCast never fuses on this backend's CPU graph implementation; see
    // OneDnnGraphKernelExprLane.cpp's file header). Purely-internal
    // intermediates that stay inside one fused partition are still
    // registered here (buildGraph cannot know in advance which ids will
    // become ports until after `get_partitions()` runs), so an entry here
    // does not imply the id is actually bound at execute time -- only ids
    // that appear in some partition's own inputTensorIds/outputTensorIds
    // are ever looked up. Each buffer's length is the minted logical
    // tensor's own element count, fixed at compile time; the buffer is
    // zero-initialized once and is live scratch memory for execute-time
    // partition-to-partition dataflow within this segment (not a literal,
    // unlike constantBuffers) -- owned by this CompiledSegment, stable
    // across every replay, freed when the segment is destroyed/invalidated.
    std::unordered_map<size_t, std::vector<float>> intermediateBuffers;

    // RUNTIME_STATE operands (RowDispatch.h section 2b): each member that
    // declares any (its plan slot, read for live IArgs, tArgs and the plan
    // generator, and its dispatch, whose operands' bytes runtimeStateBytes
    // defines), and per partition-input tensor id the (member, operand) it
    // carries plus its host bytes. The bytes are restaged before every
    // execution (RuntimeStateStaging) and bound as a variable-property tensor:
    // a runtime value is read by the compiled partition, never folded into it.
    // A tensor id present here is neither a slot, a constant nor an intermediate.
    struct RuntimeMember {
      int slot = -1;
      kernelspec::RowDispatch dispatch;
    };
    struct RuntimeOperand {
      size_t member = 0;
      size_t state = 0;
    };
    std::vector<RuntimeMember> runtimeMembers;
    std::unordered_map<size_t, RuntimeOperand> runtimeOperands;
    std::unordered_map<size_t, std::vector<uint8_t>> runtimeBuffers;

    // GEMM's beta term is the shared native beta*+0 contract, evaluated
    // after conversion to AccT; it never reads stale output storage.
    // intermediateBuffers back ordinary partition-boundary values, not a
    // prior-output snapshot or a backend-specific epilogue.

    // Per-slot compilation audit: tracks which ops were compiled vs skipped
    std::vector<CompilationAuditEntry> compilationAudit;

    CompiledSegment() : shapeKey(0), valid(false) {}
    ~CompiledSegment() {
      delete executionMtx;
      delete evidence;
    }
    CompiledSegment(const CompiledSegment&) = delete;
    CompiledSegment& operator=(const CompiledSegment&) = delete;
    // Only unpublished build results move. The mutex address follows the
    // schedule, just as its scratch buffers do.
    CompiledSegment(CompiledSegment&& other) noexcept
        : shapeKey(other.shapeKey), valid(other.valid),
          executionMtx(other.executionMtx), evidence(other.evidence), partitions(std::move(other.partitions)),
          partitionSchedule(std::move(other.partitionSchedule)), hostPasses(std::move(other.hostPasses)),
          schedule(std::move(other.schedule)), tensorAliases(std::move(other.tensorAliases)),
          fusionRules(std::move(other.fusionRules)),
          tensorIdToSlotMap(std::move(other.tensorIdToSlotMap)),
          tensorIdBoundLiveType(std::move(other.tensorIdBoundLiveType)), constantBuffers(std::move(other.constantBuffers)),
          intermediateBuffers(std::move(other.intermediateBuffers)), runtimeMembers(std::move(other.runtimeMembers)),
          runtimeOperands(std::move(other.runtimeOperands)), runtimeBuffers(std::move(other.runtimeBuffers)),
          compilationAudit(std::move(other.compilationAudit)) {
      other.executionMtx = nullptr;
      other.evidence = nullptr;
      other.valid = false;
    }
    CompiledSegment& operator=(CompiledSegment&& other) noexcept {
      if (this != &other) {
        delete executionMtx;
        delete evidence;
        shapeKey = other.shapeKey;
        valid = other.valid;
        executionMtx = other.executionMtx;
        evidence = other.evidence;
        other.evidence = nullptr;
        partitions = std::move(other.partitions);
        partitionSchedule = std::move(other.partitionSchedule);
        hostPasses = std::move(other.hostPasses);
        schedule = std::move(other.schedule);
        tensorAliases = std::move(other.tensorAliases);
        fusionRules = std::move(other.fusionRules);
        tensorIdToSlotMap = std::move(other.tensorIdToSlotMap);
        tensorIdBoundLiveType = std::move(other.tensorIdBoundLiveType);
        constantBuffers = std::move(other.constantBuffers);
        intermediateBuffers = std::move(other.intermediateBuffers);
        runtimeMembers = std::move(other.runtimeMembers);
        runtimeOperands = std::move(other.runtimeOperands);
        runtimeBuffers = std::move(other.runtimeBuffers);
        compilationAudit = std::move(other.compilationAudit);
        other.executionMtx = nullptr;
        other.valid = false;
      }
      return *this;
    }

    void invalidate() {
      std::lock_guard<std::mutex> lock(*executionMtx);
      valid = false;
      partitions.clear();
      partitionSchedule.clear();
      hostPasses.clear();
      schedule.clear();
      tensorAliases.clear();
      fusionRules.clear();
      tensorIdToSlotMap.clear();
      tensorIdBoundLiveType.clear();
      constantBuffers.clear();
      intermediateBuffers.clear();
      runtimeMembers.clear();
      runtimeOperands.clear();
      runtimeBuffers.clear();
    }
  };

  // Plans own mutable compiled schedules. The singleton keeps weak references
  // only for explicit global invalidation; slot range and shape are not model
  // identities and must never be a process-wide cache key.
  CompiledSegmentRegistry<CompiledSegment> compiledArtifacts_;

  // Most recent compilation audit (updated by compileSegment)
  CompilationAuditStore lastCompilationAudit_;

  // The one execution of a compiled segment behind executeSegment. `slots`
  // supplies each runtime member's live IArgs, tArgs and plan generator.
  Status executeCompiledSegment(GraphSegment& seg, NativeSlot* slots,
                                NDArray** externalInputs, int numExternalInputs,
                                NDArray** outputSlots, int totalOutputSlots);

  // Build the dg::graph islands of a segment: every slot of [startSlot,
  // endSlot] must be on this lane's op list (the same oneDnnDispatchRejection
  // central admission asks), or the build fails with that slot and its reason
  // in the audit. A failed emitted partition is terminal; buildGraph never
  // demotes a slot, runs one natively or requests a retry.
  CompiledSegment buildGraph(NativeSlot* slots, int startSlot, int endSlot,
                             NDArray** externalInputs, int numExternalInputs,
                             NDArray** outputSlots, int totalOutputSlots);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_ONEDNN
#endif  // LIBND4J_ONEDNN_GRAPH_BACKEND_H
