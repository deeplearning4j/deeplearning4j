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

#ifndef LIBND4J_ACL_GRAPH_BACKEND_H
#define LIBND4J_ACL_GRAPH_BACKEND_H

#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/CompiledSegmentRegistry.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/KernelExprEmitter.h>

#include <config.h>

#if HAVE_ARMCOMPUTE

#include <arm_compute/core/Types.h>
#include <arm_compute/runtime/NEON/NEFunctions.h>
#include <arm_compute/runtime/Tensor.h>

#include <graph/cpu/AclKernelExprLane.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/RuntimeStateStaging.h>

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

/**
 * ARM Compute Library backend for the native plan executor.
 *
 * Uses ACL's NEFunctions for individual ops and composes completely covered
 * operation ranges into one segment-owned execution group.
 *
 * Follows the existing armcompute platform helper patterns:
 * - Tensor info from NDArray shape/dtype
 * - import_memory() for zero-copy when possible
 * - Segment-owned configured functions keyed by shape
 */
class AclGraphBackend : public GraphBackend {
 public:
  AclGraphBackend();
  ~AclGraphBackend() override;

  const char* name() const override { return "ARM ACL"; }
  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const override {
    auto policy = GraphBackend::planningPolicy(request);
    policy.artifactKind = GraphBackendArtifactKind::DIRECT_COMPILED;
    return policy;
  }
  // ADR-0141 addendum (RowDispatch.h): ACL is a KernelSpec
  // lowering lane. kernelLaneEngine() is the ONLY override this backend
  // needs for admission: the inherited GraphBackend defaults for
  // canResolveSlot / canResolveSegment / canFuseSegment / slotRejection /
  // slotDeviceProfile all answer from the central dispatcher
  // (kernelspec::findDeviceProfile(kernelLaneEngine(), ...) ->
  // kernelLaneSlotRejection / kernelLaneSegmentRejection) through this one
  // hook. No local canFuseSegment / canResolveSegment / slotRejection /
  // slotDeviceProfile override exists any more -- the device profile this
  // backend exposes is registered once, eagerly, in AclGraphBackend.cpp
  // (registerDeviceProfile(kEngineAcl, ...) at namespace scope), not
  // produced lazily inside an admission query.
  const char* kernelLaneEngine() const override { return kernelspec::kEngineAcl; }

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

  static AclGraphBackend& getInstance();

 private:
  // Helper to map NDArray DataType to ACL DataType
  static arm_compute::DataType mapDataType(DataType dt);

  // Helper to create TensorInfo from NDArray. `storage` is the type the tensor
  // is typed with when it is not the array's own dtype: the signed integer an
  // equal-width bitcast reads the array's bytes as (ADR-0141 "A storage-view
  // operand"). UNKNOWN means the array's own dtype. The two have one element
  // width, so the shape and the byte size are the same either way; a caller
  // that retypes a tensor that already exists re-asserts that width
  // (AclGraphBackend::buildFunctions, TypedAlias).
  static arm_compute::TensorInfo getTensorInfo(NDArray* arr, DataType storage = DataType::UNKNOWN);

  // A compiled ACL function group: a sequence of ACL NEFunctions + their tensors
  struct AclFunctionGroup {
    LongType shapeKey = 0;
    int startSlot = -1;
    int endSlot = -1;
    bool valid = false;
    std::mutex executionMtx;
    std::string artifactId;
    uint8_t evidenceStages = 0;
    struct CentralMember {
      int slotIndex = -1;
      size_t firstFunction = 0;
      size_t endFunction = 0;
      kernelspec::RowDispatch dispatch;
      kernelspec::SlotDescriptor compilationDescriptor;
      std::vector<std::shared_ptr<arm_compute::Tensor>> runtimeOperands;
    };
    // SUPPLY regions are deliberately absent from the emitted member list.
    std::vector<CentralMember> centralMembers;
    void recordEvidence(kernelspec::CentralLaneEvidenceStage stage);
    // Stages every RUNTIME_STATE operand's bytes through `staging`
    // (kernelspec::RuntimeStateStaging, RuntimeStateStaging.h) -- never the
    // live generator directly -- and copies them into this member's ACL
    // tensors. The caller commits `staging` once, after the whole segment's
    // functions have all run successfully.
    std::string refreshRuntimeOperands(const CentralMember& member, const NativeSlot& live,
                                       kernelspec::RuntimeStateStaging& staging);
    bool matchesCompilationArguments(const NativeSlot* slots) const;

    struct FunctionEntry {
      std::unique_ptr<arm_compute::IFunction> function;
      // Input/output tensor wrappers (ACL Tensor objects)
      std::vector<std::shared_ptr<arm_compute::Tensor>> tensors;
    };
    std::vector<FunctionEntry> functions;

    // Mapping from slot index to ACL tensor for buffer import at execution time
    // slotIdx -> index into the tensors vector
    std::unordered_map<int, std::shared_ptr<arm_compute::Tensor>> slotToTensor;
    std::unordered_map<int, std::shared_ptr<arm_compute::Tensor>> extToTensor;
    std::unordered_set<int> producedSlots;

    // A typed alias: a second arm_compute::Tensor over the SAME memory as `root`,
    // carrying another data type of the same element width (ADR-0141 "A
    // storage-view operand": a plain<->view edge, e.g. a HALF value read by an
    // equal-width bitcast as INT16 bits and read back as HALF). It is the one
    // bit-exact retype this lane has: a TensorInfo that differs from the root's
    // only in its data type, which imports the root's buffer at execution. No
    // function runs between the two, so no Convert/Cast stands in for it.
    //
    // A value read at two types therefore owns ONE tensor (its root, the first
    // tensor registered or created for it -- a producer's output or the type the
    // first reader asked for) plus an alias for each other type; never two
    // independently bound tensors, which would read two different buffers. An
    // alias's root is always a primary, never another alias, so there is no
    // chain to resolve at execution.
    struct TypedAlias {
      bool external = false;   // `index` names an external input (else an output slot)
      int index = 0;           // extToTensor / slotToTensor key the reader asked for
      arm_compute::DataType type = arm_compute::DataType::UNKNOWN;
      int firstReaderSlot = -1;  // the slot whose read created it (diagnostics only)
      std::shared_ptr<arm_compute::Tensor> root;
      std::shared_ptr<arm_compute::Tensor> tensor;
    };
    // Creation order. executeSegment imports every alias after every primary is
    // bound (an imported array buffer or an ACL allocation) and before any
    // function runs, so each alias sees its root's memory for this execution.
    std::vector<TypedAlias> aliases;

    // Per-slot compilation audit: tracks which ops were compiled vs skipped
    std::vector<CompilationAuditEntry> compilationAudit;

    // Staged ACL tensors whose backing buffers are owned by ACL's allocator and
    // reused across executions under executionMtx (avoids per-token free/allocate).
    std::unordered_set<arm_compute::Tensor*> ownedStagedTensors;

    // Precomputed flat execution binding tables populated once at the end of
    // buildFunctions() so executeSegment() performs zero hash-table allocations.
    struct PrimarySlotBinding {
      int slotIdx = -1;
      arm_compute::Tensor* tensor = nullptr;
      int producedBindingIdx = -1;  // index into producedSlotBindings, or -1 if input-only
    };
    struct DeferredSharedBinding {
      int slotIdx = -1;
      arm_compute::Tensor* tensor = nullptr;
      int producedBindingIdx = -1;
    };
    struct ExtBinding {
      int extIdx = -1;
      arm_compute::Tensor* tensor = nullptr;
    };
    struct ProducedSlotBinding {
      int slotIdx = -1;
      arm_compute::Tensor* tensor = nullptr;
      bool alwaysCopyOut = false;  // true for alias or shared-forwarded slots
    };
    std::vector<PrimarySlotBinding> primarySlotBindings;
    std::vector<DeferredSharedBinding> deferredSharedBindings;
    std::vector<ExtBinding> extBindings;
    std::vector<ProducedSlotBinding> producedSlotBindings;
    std::vector<uint8_t> scratchProducedCopyOut;
    bool bindingTablesBuilt = false;

    void invalidate() {
      std::lock_guard<std::mutex> lock(executionMtx);
      valid = false;
      ownedStagedTensors.clear();
      primarySlotBindings.clear();
      deferredSharedBindings.clear();
      extBindings.clear();
      producedSlotBindings.clear();
      scratchProducedCopyOut.clear();
      bindingTablesBuilt = false;
      functions.clear();
      slotToTensor.clear();
      extToTensor.clear();
      producedSlots.clear();
      aliases.clear();
      centralMembers.clear();
    }
  };

  // Plans own compiled groups. The singleton retains weak references only for
  // explicit global invalidation, avoiding mutable cross-plan tensor sharing.
  CompiledSegmentRegistry<AclFunctionGroup> compiledArtifacts_;
  // Serializes a whole compileSegment with invalidateCache, so an invalidation never interleaves with a
  // build (lock order: buildMtx_, then the registry, then the group).
  std::mutex buildMtx_;

  // Most recent compilation audit (updated by compileSegment)
  CompilationAuditStore lastCompilationAudit_;

  // Build ACL functions for a segment. `totalSlots` is threaded through from
  // compileSegment's own parameter so a frozen-constant axes/parameter
  // source resolves the same way NnapiGraphBackend::buildModel does.
  std::shared_ptr<AclFunctionGroup> buildFunctions(
      NativeSlot* slots, int startSlot, int endSlot,
      NDArray** externalInputs, int numExternalInputs,
      NDArray** outputSlots, int totalOutputSlots, int totalSlots);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_ARMCOMPUTE
#endif  // LIBND4J_ACL_GRAPH_BACKEND_H
