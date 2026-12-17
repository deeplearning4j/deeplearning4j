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

#ifndef LIBND4J_MLIR_CPU_GRAPH_BACKEND_H
#define LIBND4J_MLIR_CPU_GRAPH_BACKEND_H

#include <config.h>

#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/CompiledSegmentRegistry.h>
#include <graph/NativeDynamicShapePlan.h>

#if HAVE_MLIR

#include <graph/FusedKernelAbi.h>
#include <graph/cpu/CpuIRBuilder.h>
#include <mlir/runtime/MLIREngine.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

/**
 * MLIR JIT CPU graph backend for the native plan executor.
 *
 * Compiles a NativeSlot range into one fused_kernel through CpuIRBuilder (the
 * FusedKernelAbi around the central KernelSpec dispatcher's emission on the
 * CPU-MLIR lane tables) and MLIREngine's CPU lowering pipeline (LLVM JIT).
 * It decides no program and admits nothing itself: kernelLaneEngine() names
 * the lane whose registered tables the central dispatcher admits against,
 * and an op whose program reaches a primitive the tables decline runs native.
 *
 * Resolution priority in the shared backend catalog:
 *   oneDNN (Intel-optimized) > ACL (ARM-optimized) > MLIR JIT (universal)
 */
class MlirCpuGraphBackend : public GraphBackend {
 public:
  MlirCpuGraphBackend();
  ~MlirCpuGraphBackend() override;

  const char* name() const override { return "MLIR CPU JIT"; }
  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const override {
    auto policy = GraphBackend::planningPolicy(request);
    policy.artifactKind = GraphBackendArtifactKind::DIRECT_COMPILED;
    // CpuIRBuilder::prepareSegment/analyzeSegment admit [startSlot, endSlot]
    // as ONE fused_kernel through the central dispatcher's admitDispatchRange
    // -> planDispatchRange (RowDispatchRange.cpp): for more than one member,
    // every member after the producer must be a MAP over the producer's
    // output space. There is no internal fallback here that can run part of
    // a declined range natively and compile the rest (unlike OneDnnGraphBackend's
    // NativeSlotExecutor-backed mixed segments, or Triton's own internal
    // range-chaining/native-gap handling) -- a decline for the whole range
    // fails the whole compile (see failAdmitted() in MlirCpuGraphBackend.cpp).
    // So, exactly like NvrtcGraphBackend/PtxGraphBackend (whose compile model
    // is the same "admit the whole range or decline it whole"), the shared
    // segment partitioner (NativeDynamicShapePlan::buildSegments) must never
    // hand this lane a range planDispatchRange would reject: it must split at
    // every slot boundary where the lane's own admission disagrees, the same
    // single source of truth (planDispatchRange, via
    // admitRangeOnRegisteredLane) that compileSegment itself uses.
    policy.requiresCapabilityPartitioning = true;
    // ADR-0144/G1: CpuIRBuilder::buildModule gives a compaction dispatch
    // (where/where_np's 1-input coordinate form, unique, unique_with_counts,
    // listdiff) a persistent, host-owned scratch ABI, and the
    // DynamicOutputResizer-carrying executeSegment overload below grows the
    // real output before launch and shrinks it to the true count after --
    // the same capability OpenVINO/Triton/NVRTC/PTX/Vulkan already declare.
    // kernelspec::LaneTableTraits::dataDependentExtents (CpuLaneTypeMetadata::
    // traits(), CpuKernelExprMetadata.h) states the identical fact for
    // central admission; the two must agree (see GraphBackendPlanningPolicy::
    // supportsDataDependentExtents's own doc).
    policy.supportsDataDependentExtents = true;
    return policy;
  }
  // The CPU-MLIR lane (kernelspec::kEngineCpuMlir) whose registered tables
  // answer this backend's admission in the central dispatcher.
  const char* kernelLaneEngine() const override;

  bool canResolveSegment(const GraphBackendRequest& request,
                         NativeSlot* slots, int start, int end) override;
  bool canResolveSlot(const GraphBackendRequest& request,
                      NativeSlot* slots, int slotIndex) override;
  std::string slotRejection(const GraphBackendRequest& request,
                            NativeSlot* slots, int slotIndex) override;
  std::string segmentRejection(const GraphBackendRequest& request,
                               NativeSlot* slots, int start, int end) override;

  // ADR-0194 R4 (M2): what the segment's own artifact bakes (CompiledSegment::binding.baked, the union over its
  // valid variants) mapped onto its cross inputs (bakedExtentsOnto). every() while the segment holds no artifact of
  // this backend, so the plan key keeps every extent until a program states which ones it reads at run time.
  BakedExtentDeclaration bakedExtents(const GraphSegment& segment,
                                      const std::vector<int>& crossInputBindings) const override;

  bool compileSegment(GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey,
                      int totalSlots = 0,
                      int* requestedOutputSlotIndices = nullptr,
                      int numRequestedOutputs = 0) override;
  // Compiles for the device the plan placed slots[startSlot] on
  // (slotDeviceProfile), so admission and the emitted module read the same
  // registered profile.
  bool compileSegment(const GraphBackendRequest& request,
                      GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey, int totalSlots,
                      int* requestedOutputSlotIndices,
                      int numRequestedOutputs) override;

  Status executeSegment(GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots,
                        void* stream) override;

  // ADR-0144/G1: the DynamicOutputResizer-carrying overload for a segment
  // whose GraphSegment::def.rangeHasDataDependentExtent is set. Grows every
  // data-dependent output to its upper bound, launches (executeCompiledSegment,
  // the exact same compiled-kernel invocation the plain overload above uses),
  // then shrinks each one to the true count this invocation's own host
  // scratch just published. Forwards straight to the plain overload above
  // (unchanged) for every other segment.
  Status executeSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                        int totalOutputSlots, void* stream,
                        DynamicOutputResizer* dynamicOutputResizer) override;

  void invalidateCache() override;

  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override;

  static MlirCpuGraphBackend& getInstance();

 protected:
  /// Target tuning for the shared fused_kernel compile. Derived CPU targets
  /// (ARM) change only these options; admission, argument layouts, the
  /// per-layout cache, and execution are this class's.
  virtual sd::mlir_runtime::MLIRCompileOptions compileOptions() const;

 private:
  CpuIRBuilder irBuilder_;

  // Compiled segment: holds the JIT kernel and argument mapping
  struct CompiledSegment {
    std::shared_ptr<sd::mlir_runtime::CompiledKernel> kernel;
    LongType shapeKey;
    bool valid;
    bool rawBufferCopy = false;
    bool rawBufferReinterpret = false;

    // ArgMapping from GraphBackendCommon.h
    std::vector<ArgMapping> argMappings;
    // Layouts and storage relations baked into the emitted program. Base
    // pointers are supplied at invocation; only how arguments overlap is keyed.
    FusedKernelBinding binding;
    int totalSlots = 0;
    CpuSegmentDispatch dispatch;
    std::vector<kernelspec::SlotDescriptor> compilationDescriptors;
    std::string artifactIdentity;
    std::atomic<bool> executionEvidencePublished{false};
    std::atomic<bool> cacheEvidencePublished{false};

    // ADR-0144/G1: this segment's own persistent scratch ABI, recorded once
    // at compile time (CpuIRBuilder::buildModule appended one host-owned
    // fused_kernel memref argument per entry here, in this exact order) --
    // never recomputed by guesswork at execute time, exactly mirroring the
    // JIT lanes' own jitRecordCompactionTotalScratch. Empty/-1 when this
    // segment is not a (single-member) compaction dispatch.
    std::vector<kernelspec::KernelScratch> scratchDescriptors;
    int compactionTotalScratchBuffer = -1;
    LongType compactionTotalScratchElement = 0;

    bool matchesLiveBinding(NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
                            NDArray** outputSlots, int totalOutputSlots) const;

    // Per-slot compilation audit
    std::vector<CompilationAuditEntry> compilationAudit;

    CompiledSegment() : kernel(nullptr), shapeKey(0), valid(false) {}
    ~CompiledSegment() = default;
  };

  // ADR-0144/G1: the compaction-total count executeCompiledSegment() read
  // directly out of this invocation's own host scratch bytes immediately
  // after the compiled kernel returned (never a wait, never a device/stream
  // query -- CPU-MLIR execution is already synchronous on this thread).
  // `valid` false means either the segment is not a compaction dispatch, or
  // the readback itself failed (`reason` then set; never silently zero).
  struct CompactionCountReadback {
    bool valid = false;
    LongType count = 0;
    std::string reason;
  };

  // A segment's programs for one shape key: one variant per exact argument
  // binding, so returning to a previously compiled C/F/stepped layout or
  // aliasing does not compile again. The plan segment owns it
  // (GraphSegment::compiledGraphBackendArtifact); this process-wide backend
  // only tracks it weakly so invalidateCache() can retire it.
  struct CompiledBindings {
    LongType shapeKey = 0;
    int totalSlots = 0;
    bool valid = true;
    std::vector<std::shared_ptr<CompiledSegment>> variants;
    std::vector<int> requestedOutputs;
    std::mutex mtx;
    std::mutex invocationMtx;

    void invalidate() {
      std::lock_guard<std::mutex> lock(mtx);
      valid = false;
    }
  };

  CompiledSegmentRegistry<CompiledBindings> compiledArtifacts_;
  CompilationAuditStore lastCompilationAudit_;

  bool isCpuBufferBytesSlot(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) const;

  // The real compiled-kernel invocation both executeSegment overloads share:
  // resolves/compiles the live binding, binds arguments, allocates this
  // invocation's own per-call scratch (runtime-state draws and, for a
  // compaction dispatch, its persistent-scratch-ABI buffers), launches, and
  // (when `outReadback` is non-null) reads the compaction-total count back
  // out of this invocation's own host scratch before it goes out of scope.
  // `outReadback` stays default-constructed (valid=false) on every early
  // return; it is only ever populated on the final success path.
  Status executeCompiledSegment(GraphSegment& seg, NativeSlot* slots,
                                NDArray** externalInputs, int numExternalInputs,
                                NDArray** outputSlots, int totalOutputSlots,
                                void* stream, CompactionCountReadback* outReadback);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
#endif  // LIBND4J_MLIR_CPU_GRAPH_BACKEND_H
