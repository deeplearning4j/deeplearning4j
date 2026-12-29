/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// TritonCpuGraphBackend: the CPU analog of TritonGraphBackend (graph/gpu/
// TritonGraphBackend.h). Same admission path (GraphBackend's default slot
// admission through kernelLaneSlotRejection to the Triton lane tables
// TritonKernelExprLane.cpp registered under kernelspec::kEngineTriton -- see
// kernelLaneEngine() below -- and the shared mixed-segment rule,
// tritonMixedSegmentRejection in TritonSegmentPlanner.h), and the same
// shared emission entry point (kernelspec::dispatchSlot +
// emitTritonStages()/tritonRangeRejection(), TritonKernelExprLane.h) the
// CUDA backend drives. No op is named, classified or emitted here: this
// file owns only what differs for a host CPU device --
//   compile:  TritonCpuTarget::compile() (ttir->ttcir->tttcir->llir + JIT)
//             instead of TritonTargetDispatch::compile() + a GPU driver load.
//   execute:  CpuKernelLauncher::launch() over a host int64 argument table
//             instead of a CUDA driver kernel launch; no device/host
//             buffer split, so no H2D copy and no graph-capture concept.
//   available: isAvailable() requires a real backend-init self-check (one
//             canonical kernel compiled and executed through this exact
//             pipeline, compared against a reference value) to pass, not a
//             compile-time constant and not a dialect-load-only probe (see
//             TritonCpuTarget::isReady() for the cheaper probe this layers
//             on top of).
//   extents:  a data-dependent output extent (the compaction dispatches:
//             where/where_np coordinates, unique, unique_with_counts,
//             listdiff) is grown to its upper bound before the launch and
//             narrowed to the kept count the launch published in this
//             invocation's host scratch -- the lane-neutral protocol of
//             kernelspec/DynamicOutputExtents.h, whose one device-specific
//             seam (the count readback) is a host memory read here.

#ifndef LIBND4J_GRAPH_GPU_TRITONCPUGRAPHBACKEND_H
#define LIBND4J_GRAPH_GPU_TRITONCPUGRAPHBACKEND_H

#include <config.h>

#if HAVE_TRITON && HAVE_TRITON_CPU

#include <graph/GraphBackend.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/gpu/TritonCpuTarget.h>
#include <graph/gpu/TritonIRBuilder_types.h>
#include <graph/kernelspec/RowDispatch.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

class TritonCpuGraphBackend : public GraphBackend {
 public:
  static TritonCpuGraphBackend& getInstance();

  TritonCpuGraphBackend(const TritonCpuGraphBackend&) = delete;
  TritonCpuGraphBackend& operator=(const TritonCpuGraphBackend&) = delete;

  ~TritonCpuGraphBackend() override;

  const char* name() const override { return "Triton CPU"; }

  // True only once the backend-init self-check (selfCheck(), run once from
  // the constructor) has compiled and executed one canonical kernel through
  // TritonCpuTarget + CpuKernelLauncher and verified its output against a
  // reference value. Never a compile-time constant; never a dialect-load
  // probe alone (that is TritonCpuTarget::isReady(), a cheaper prerequisite
  // this self-check also requires).
  bool isAvailable() const override { return selfCheckPassed_; }

  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  GraphBackendPlanningPolicy planningPolicy(const GraphBackendRequest& request) const override;
  GraphBackendExecutionPolicy executionPolicy(const GraphBackendRequest& request) const override;

  // Slot admission (canResolveSlot/slotRejection) is GraphBackend's default,
  // which reaches kernelLaneSlotRejection for this engine name -- the same
  // central dispatcher admission the CUDA Triton backend uses, against the
  // device profile TritonCpuGraphBackend's constructor registers. No per-op
  // code here.
  const char* kernelLaneEngine() const override { return kernelspec::kEngineTriton; }

  // Segment admission: obtainProgram builds a mixed segment (compiled ranges
  // with native schedule steps between them), so a multi-slot range is
  // admitted on the mixed-range rule, tritonMixedSegmentRejection
  // (TritonSegmentPlanner.h), shared with TritonGraphBackend.
  using GraphBackend::canResolveSegment;
  bool canResolveSegment(const GraphBackendRequest& request, NativeSlot* slots, int start, int end) override;
  bool canFuseSegment(NativeSlot* slots, int start, int end) override;
  std::string segmentRejection(const GraphBackendRequest& request, NativeSlot* slots, int start,
                               int end) override;

  bool compileSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots, LongType shapeKey, int totalSlots = 0,
                      int* requestedOutputSlotIndices = nullptr, int numRequestedOutputs = 0) override;
  // The compile plan lowering runs (GraphBackendResolver::lowerSegment): the request's
  // recorded keyed-external values describe the segment's slots as admission did. The
  // overload above wraps it for a caller with no plan request.
  bool compileSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                      int totalOutputSlots, LongType shapeKey, int totalSlots, int* requestedOutputSlotIndices,
                      int numRequestedOutputs) override;

  // Fails closed on a segment whose GraphSegment::def.rangeHasDataDependentExtent
  // is set: without a DynamicOutputResizer the launch could neither grow a
  // data-dependent output to its upper bound nor narrow it to the true count.
  Status executeSegment(GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots, void* stream) override;

  // The DynamicOutputResizer-carrying overload the plan calls for every
  // segment this backend resolves (planningPolicy() sets
  // supportsDataDependentExtents, a request-level fact). A segment without
  // rangeHasDataDependentExtent runs its compiled schedule as the overload above
  // does, a program it lacks for the live emission identity being obtained under
  // `request`. A segment with one runs grow -> launch -> narrow: every
  // data-dependent output of the segment is grown to the upper bound the compiled
  // kernel addresses (kernelspec::growDataDependentOutputs), the compiled steps
  // run, and each compiled step that holds a data-dependent slot narrows that
  // slot's outputs to the kept count its own launch published, before the
  // next step of the segment runs (kernelspec::shrinkDataDependentOutputs),
  // so a native step later in the segment reads the true shape.
  Status executeSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                        NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                        int totalOutputSlots, void* stream, DynamicOutputResizer* dynamicOutputResizer) override;

  void invalidateCache() override;

  // Slots a compiled segment leaves to native execution (the central
  // admission's rejections) run in slot order
  // between its compiled stages through the plan's executor, installed per
  // calling thread for one executeSegment (oneDNN's model). A segment with a
  // native step and no executor fails closed.
  void setNativeSlotExecutor(NativeSlotExecutor executor) override;
  void clearNativeSlotExecutor() override;

  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    return lastCompilationAudit_;
  }

 private:
  TritonCpuGraphBackend();

  // Runs the admitted, chained-range dispatch -> TritonCpuTarget::compile ->
  // CpuKernelLauncher::launch pipeline once over a trivial two-element
  // elementwise ADD kernel at construction time, comparing JIT'd output
  // against the scalar reference sum. Never a stub, never a fallback: a
  // failure here is recorded via DSP_DIAG(BACKEND, ...) and leaves
  // selfCheckPassed_ false, exactly the same outcome a real compile failure
  // produces later -- admission == build.
  bool runSelfCheck();

  // One admitted, contiguous range's compiled artifact: one TritonCpuKernel
  // per emitted stage, the stage's argument layout (so execute can refresh
  // real buffer pointers every call) and its launch grid.
  struct CompiledStage {
    TritonCpuKernel kernel;
    std::vector<TritonKernelArg> args;
    unsigned int gridX = 1;
    // Runtime shape polymorphism metadata copied from TritonIRModule (0=baked, 1=totalElems, 2=rowBroadcastInner).
    uint8_t cpuDynamicShapeMode = 0;
    int64_t cpuDynamicStaticOuterRows = 0;
    uint8_t cpuDynamicGridPolicy = 0;
    // The range members whose RUNTIME_STATE `args` reads, indexed by range
    // member (TritonKernelArg::runtimeMember); empty when `args` holds no
    // RUNTIME_STATE argument, and a member whose state the stage does not read
    // stays default-constructed. Captured at compile time (obtainProgram), the
    // same way GpuRuntimeStateBinding::descriptor captures it for the CUDA
    // Triton backend. executeSegment's launchStage stages each member's
    // RUNTIME_STATE operand bytes per invocation through
    // kernelspec::RuntimeStateStaging, the same shared host-staging policy
    // MlirCpuGraphBackend::executeSegment uses.
    std::vector<kernelspec::RowDispatch> runtimeStateMembers;
    // ADR-0194 R1: unified range SHAPE_TABLE metadata when `args` holds one.
    std::vector<kernelspec::RowDispatch> rangeTableMembers;
    std::vector<int> rangeTableMemberSlots;
    kernelspec::DispatchKernel rangeTableKernel;
  };

  // One step of a compiled segment, in slot order: either native slots
  // [first, last] or compiled stages [stageBegin, stageEnd) covering them.
  struct ScheduleStep {
    bool native = false;
    int first = 0;
    int last = 0;
    size_t stageBegin = 0;
    size_t stageEnd = 0;
    // Where a compiled step's stages publish the kept count of a compaction
    // dispatch: the segment-wide scratch buffer (TritonKernelArg::scratchIndex
    // space) holding the final prefix, and the byte offset of its INT64 count
    // element (kernelspec::compactionTotalScratch). A compaction dispatch is
    // always a single-member range, so such a step covers exactly one slot.
    // -1 for a step whose dispatch publishes no count (every non-compaction
    // step, and the selection forms and in_top_k, whose output extent is fixed).
    int compactionTotalScratch = -1;
    size_t compactionTotalByteOffset = 0;
  };

  // dispatchFingerprint is the ADR-0168 DispatchEpoch fingerprint the program
  // was planned under (routing policy, numerics permissions, helper config,
  // Triton compile scope), as in GraphBackendCommon.h's SegmentCacheKey. A
  // program records which slots it compiles and which it runs natively, and
  // that partition is decided by the compile scope: without the fingerprint a
  // program planned while a category was native-ordered is served, from the
  // process-wide cache_, to a later plan whose scope compiles that category.
  // makeCacheKey is the only place a live key is built and it fills the field.
  struct SegmentCacheKey {
    int startSlot = 0;
    int endSlot = 0;
    LongType shapeKey = 0;
    size_t segInternalDtypeHash = 0;
    uint64_t dispatchFingerprint = 0;

    bool operator==(const SegmentCacheKey& other) const {
      return startSlot == other.startSlot && endSlot == other.endSlot && shapeKey == other.shapeKey &&
             segInternalDtypeHash == other.segInternalDtypeHash && dispatchFingerprint == other.dispatchFingerprint;
    }
  };

  struct SegmentCacheKeyHash {
    size_t operator()(const SegmentCacheKey& key) const {
      size_t h = std::hash<int>()(key.startSlot);
      h = h * 31 + std::hash<int>()(key.endSlot);
      h = h * 31 + std::hash<LongType>()(key.shapeKey);
      h = h * 31 + std::hash<size_t>()(key.segInternalDtypeHash);
      h = h * 31 + std::hash<uint64_t>()(key.dispatchFingerprint);
      return h;
    }
  };

  // One emission identity's compiled program. Immutable once built: plans
  // and threads share it. It holds no mutable execution state; stage scratch
  // is sized here (bytes, by the segment-wide TritonKernelArg::scratchIndex)
  // and allocated per invocation, as CPU-MLIR allocates its runtime bytes.
  struct CompiledSegment {
    SegmentCacheKey key;
    std::vector<ScheduleStep> schedule;
    std::vector<CompiledStage> stages;  // compiled islands, in launch order
    std::vector<size_t> scratchBytes;
    std::vector<CompilationAuditEntry> audit;
    bool valid = false;
    // Published evidence (EmissionEvidence.h), an observation execution never reads: every compiled range's
    // members, the artifact identity their COMPILED / EXECUTED / CACHE_REUSED facts name, and which run facts were
    // published (shared flags, so the program itself stays immutable).
    std::vector<kernelspec::RowDispatch> evidenceMembers;
    std::string artifactIdentity;
    std::shared_ptr<std::atomic<bool>> executionEvidencePublished = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<std::atomic<bool>> cacheEvidencePublished = std::make_shared<std::atomic<bool>>(false);
  };

  // A plan segment's own programs for one shape key, one per emission
  // identity it has executed with (CPU-MLIR's CompiledBindings model). The
  // segment owns it (GraphSegment::compiledGraphBackendArtifact), so its
  // lifetime is the segment's; the process-wide cache_ only shares compiled
  // programs between segments and invalidateCache() only stops that sharing.
  struct SegmentArtifacts {
    LongType shapeKey = 0;
    int totalSlots = 0;
    std::vector<int> requestedOutputs;
    std::mutex mtx;
    std::vector<std::shared_ptr<const CompiledSegment>> variants;
  };

  static size_t computeSegInternalDtypeHash(NativeSlot* slots, int startSlot, int endSlot, NDArray** externalInputs,
                                            int numExternalInputs, NDArray** outputSlots, int totalOutputSlots);

  SegmentCacheKey makeCacheKey(GraphSegment& seg, LongType shapeKey, NativeSlot* slots, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots) const;

  // The program for `key`: the shared cache's, or compiled and shared.
  // Null on failure (failure/audit describe it; admitted marks a build
  // failure of an admitted range, which must throw rather than decline).
  std::shared_ptr<const CompiledSegment> obtainProgram(const GraphBackendRequest& request, const GraphSegment& seg,
                                                       const SegmentCacheKey& key, NativeSlot* slots,
                                                       NDArray** externalInputs, int numExternalInputs,
                                                       NDArray** outputSlots, int totalOutputSlots, int totalSlots,
                                                       const int* requestedOutputSlotIndices, int numRequestedOutputs,
                                                       std::string& failure, bool& admitted);

  // The compiled-schedule invocation both executeSegment overloads share:
  // resolves the segment's program for the live emission identity, allocates
  // this invocation's own stage scratch, and runs the schedule in slot order.
  // A program the segment lacks for that identity is obtained under `request`, the
  // description compileSegment and central admission read.
  // With a non-null `dynamicOutputResizer` (the caller already grew every
  // data-dependent output of the segment to its upper bound), a compiled step
  // that holds a data-dependent slot reads the kept count out of its own
  // scratch right after its launch -- the bytes die with this call -- and
  // narrows that slot's outputs before the next step runs.
  Status executeCompiledSegment(const GraphBackendRequest& request, GraphSegment& seg, NativeSlot* slots,
                                NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                int totalOutputSlots, DynamicOutputResizer* dynamicOutputResizer);

  mutable std::mutex cacheMtx_;
  std::unordered_map<SegmentCacheKey, std::shared_ptr<const CompiledSegment>, SegmentCacheKeyHash> cache_;
  static thread_local NativeSlotExecutor nativeExecutor_;
  std::vector<CompilationAuditEntry> lastCompilationAudit_;
  bool selfCheckPassed_ = false;
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON && HAVE_TRITON_CPU
#endif  // LIBND4J_GRAPH_GPU_TRITONCPUGRAPHBACKEND_H
