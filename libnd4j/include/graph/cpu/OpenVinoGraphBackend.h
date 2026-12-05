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

#ifndef LIBND4J_OPENVINO_GRAPH_BACKEND_H
#define LIBND4J_OPENVINO_GRAPH_BACKEND_H

#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/CompiledSegmentRegistry.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/RowDispatch.h>

#include <config.h>

#if HAVE_OPENVINO

#include <openvino/openvino.hpp>
#include <openvino/op/ops.hpp>

#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

/**
 * OpenVINO CPU graph backend for the native plan executor.
 *
 * Maps sequences of ops in a plan segment to OpenVINO opset13 operations,
 * compiles via ov::Core::compile_model("CPU"), caches by shape key,
 * and executes with zero-copy ov::Tensor wrappers around NDArray host buffers.
 *
 * OpenVINO is a delegation lane (ADR-0184): its opset is the vendor op list and
 * it hosts no native region. The central range admission refuses a range that
 * holds an operation the list does not take, so the plan runs that operation on
 * another lane or as its own native op, outside any segment this backend owns.
 * compileSegment still splits a segment it owns around a slot its own build
 * declines (an index read over an operand that may be dynamic, a fused chain
 * beside such a slot): the NativeSlotExecutor callback runs those between the
 * compiled OV "islands", and the audit reports them as
 * {@code wasCompiled=false, isNativeHandled=true} with the reason.
 */
class OpenVinoGraphBackend : public GraphBackend {
 public:
  // Callback type for executing native (non-OV) slot ranges
  using NativeSlotExecutor = std::function<Status(int startSlot, int endSlot)>;

  OpenVinoGraphBackend();
  ~OpenVinoGraphBackend() override;

  const char* name() const override { return "OpenVINO"; }
  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const override {
    auto policy = GraphBackend::planningPolicy(request);
    policy.artifactKind = GraphBackendArtifactKind::DIRECT_COMPILED;
    policy.materializesAllFrameworkSlots = false;
    // ADR-0184: this lane hosts no native region, so the central range admission
    // refuses every range that holds a slot its vendor op list does not take.
    // Under GEM_OPENVINO this lane is the only one and compilation is required
    // (ModeContract requiresCompilation), so the shared segment partitioner must
    // split where that admission refuses and leave the declined slot to the
    // plan's own native run between the lowered segments -- compileAndSealSegments
    // would otherwise report the refused range as an unresolved segment. Under
    // AUTO the cascade offers a refused range to another lane or to native, so
    // segmentation there is unchanged (OneDnnGraphBackend states the same).
    policy.requiresCapabilityPartitioning =
        request.executionMode == GraphExecutionMode::GEM_OPENVINO;
    // ADR-0144: OpenVINO's opset13 NonZero/Gather lowering (see
    // executeSegment's where_np coordinate-form branch) already produces a
    // real dynamic model output; executeSegment reports the actual inferred
    // shape back through DynamicOutputResizer instead of pre-binding a
    // fixed-size host buffer for such an output.
    policy.supportsDataDependentExtents = true;
    return policy;
  }
  // canResolveSlot / slotRejection / canResolveSegment / canFuseSegment /
  // segmentRejection / slotDeviceProfile are NOT overridden: GraphBackend's
  // own defaults (GraphBackend.h) answer every one of them from the central
  // dispatcher (kernelspec::kernelLaneSlotRejection / kernelLaneSegmentRejection,
  // RowDispatch.h) through kernelLaneEngine() below plus the one CPU device
  // profile this backend registers at construction
  // (kernelspec::registerDeviceProfile; GraphBackend::slotDeviceProfile's
  // default reads it back via kernelspec::findDeviceProfile) -- ADR-0137
  // addendum / ADR-0141. This backend owns lowering (its
  // KernelLane tables), never per-op or per-segment admission, and never a
  // second device-profile lookup of its own.
  const char* kernelLaneEngine() const override;

  bool compileSegment(GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey,
                      int totalSlots = 0,
                      int* requestedOutputSlotIndices = nullptr,
                      int numRequestedOutputs = 0) override;

  // The plan's compile: as above, with the request's artifact directories (deviceCompilationCacheDirectory,
  // runtimeArtifactDirectory, artifactOutputDirectory) reaching every island's compiled-model lookup.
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

  // ADR-0144: the plan passes a non-null resizer only for a segment whose
  // resolvedGraphBackendPolicy.supportsDataDependentExtents is true (this
  // backend opts in above). Stashes the resizer thread-locally (mirroring
  // setNativeSlotExecutor/nativeExecutor_ below) around the real execution
  // path so a data-dependent output (where_np/NonZero) can report its actual
  // post-infer shape instead of being pre-bound to a fixed-size host buffer.
  Status executeSegment(const GraphBackendRequest& request, GraphSegment& seg,
                        NativeSlot* slots, NDArray** externalInputs,
                        int numExternalInputs, NDArray** outputSlots,
                        int totalOutputSlots, void* stream,
                        DynamicOutputResizer* dynamicOutputResizer) override;

  void invalidateCache() override;

  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override;

  // Native slot executor management (thread-local, set by the plan executor)
  void setNativeSlotExecutor(NativeSlotExecutor executor) override;
  void clearNativeSlotExecutor() override;

  static OpenVinoGraphBackend& getInstance();

  // The inference precisions an island holding `dispatch` can be compiled
  // under, most specialised first. An island's precision is decided over all of
  // its dispatches: bf16 (an explicit per-compile request) when this host's ISA
  // computes BFLOAT16 and every dispatch of the island computes it, f32 (the
  // precision the constructor pins for every compile) otherwise. A dispatch that
  // computes BFLOAT16 on such a host can therefore be compiled under bf16 alone
  // in its island and under f32 beside a dispatch that computes another type; any
  // other dispatch only under f32. buildIsland derives its island's precision
  // from this set, and the emission probe (OpenVinoKernelExprLane.cpp,
  // OpenVinoExprLane::probeEmission) compiles a row under every member of it, so
  // the probe covers each precision the island build can choose for the row.
  static std::vector<ov::element::Type> islandPrecisionsOf(const kernelspec::RowDispatch& dispatch);

  // The native evidence that an island is compiled under a precision its
  // dispatches allow. Builds islands from the dispatches this lane admits for
  // the catalog's rows on every OpenVINO coverage device (every BFLOAT16-compute
  // dispatch alone, and each beside a FLOAT32-compute one in both orders, plus
  // the empty island, the FLOAT32 dispatch alone and every BFLOAT16 dispatch
  // together) and checks, for each island, that the precision buildIsland would
  // compile it under is a member of islandPrecisionsOf of every dispatch of the
  // island and is the most specialised member those sets share. One
  // "ISLAND_PRECISION OK|FAIL" line per island, one "ISLAND_PRECISION_SHAPE"
  // line per island shape and a closing "ISLAND_PRECISION_ISSUES count=<n>"
  // line, 0 when every island holds. NativeOpsDsp.h's
  // openVinoIslandPrecisionSelfCheckReport reports this text.
  static std::string islandPrecisionSelfCheckReport();

  // `text` (a refusal: compile_model's validation, a plugin pass naming its operands, an emission check) with every
  // OpenVINO default node name "<Type>_<instance id>" at a node-name position renumbered by first appearance
  // ("<Type>_~1", "<Type>_~2", ...). The instance id is a process-global counter; the result is the same in every
  // process for the same model. The emission probe reports its refusals through it.
  static std::string withoutProcessNodeCounters(const std::string& text);

  // Scoped pointer to the executing plan's externalInputIsVariable_ table so
  // runIsland can cache promoted/staged tensors for frozen SOURCE_VARIABLE
  // model weights without re-converting them on every decode token, while
  // still re-converting any variable marked mutable via markExternalInputVariable().
  static const std::vector<bool>* setCurrentPlanExternalVariableFlags(const std::vector<bool>* flags);

  // The native evidence for withoutProcessNodeCounters: one "OPENVINO_REFUSAL_NAMES_SELF_CHECK OK|FAIL ..." line over a
  // deterministic refusal (an invalid v1::Select constructed twice). NativeOpsDsp.h's
  // openVinoIslandPrecisionSelfCheckReport appends it after the island-precision lines.
  static std::string refusalNamesSelfCheckReport();

  // Where compileIslandModel's CompiledModel came from.
  enum class ModelSource { COMPILED, CACHE, BUNDLE };

  // compileIslandModel's bundle-only miss: the policy forbids runtime
  // compilation and neither the bundle nor the compiled-model tier serves the
  // model. No compile ran. Its own type so the emission probe tells it apart
  // from the plugin refusing a model (a decline of scope, not an emission
  // defect); every other caller handles it as any std::exception.
  struct MissingArtifact : std::runtime_error {
    using std::runtime_error::runtime_error;
  };

  // The one step that turns an island's model into a compiled one, under the
  // full compile configuration for `precision` (openVinoCompileConfig in the
  // .cpp) on this ov::Core and the "CPU" device. The compiled model is an
  // ADR-0191 kernel artifact like Triton's and Vulkan's (KernelArtifactStore,
  // openVinoModelArtifactLayout), keyed by modelArtifactKey: imported from the
  // policy's bundle directory (runtimeArtifactDirectory), then from the
  // cache tier (<replay root>/openvino, `cacheRoot` when it names one), else
  // compiled and stored there -- unless the policy forbids runtime compilation
  // (requiresPrecompiledArtifact), when a model neither serves throws instead.
  // A cached blob the plugin refuses to import is evicted and recompiled once;
  // a bundle blob is never touched. With an artifactOutputDirectory the exact
  // blob is exported there on every path. `policy` is the admitting plan's: the
  // request's compilationPolicy() for an island, the dispatch's
  // SlotDescriptor::compilation for the emission probe, so a probe follows the
  // contract of the build it predicts. `cacheRoot` is the request's
  // deviceCompilationCacheDirectory (empty: the process root). `modelName`
  // ("island" or "probe") labels the artifact's metadata and diagnostics.
  // Throws ov::Exception when the plugin refuses the model, bundle-only finds no
  // servable artifact, or an export fails.
  // `artifactKey`, when given, receives the model's persistent key (empty when it has none).
  ov::CompiledModel compileIslandModel(const std::shared_ptr<ov::Model>& model, const ov::element::Type& precision,
                                       const GraphCompilationPolicy& policy, const std::string& cacheRoot,
                                       const char* modelName, ModelSource* source = nullptr,
                                       std::string* artifactKey = nullptr);

  // The deterministic content of `model`, fed to `part` piece by piece: its IR
  // serialization with every op of it and of its bodies named by position
  // (friendly names are per-process instance counters and are restored on
  // return), then every op's deterministic runtime attribute by name and
  // printed value. It tells apart at least every pair of models OpenVINO's own
  // ModelCache::compute_hash tells apart. False when the model does not
  // serialize. The one definition of model identity: the probe verdict memo and
  // the persistent compiled-model key both read it.
  static bool forEachModelIdentityPart(const std::shared_ptr<ov::Model>& model,
                                       const std::function<void(const std::string&)>& part);

  // The persistent key of `model` compiled under `precision` on this device: the SHA-256 of
  // forEachModelIdentityPart, the compile configuration and the CPU device identity. Empty when the model does not
  // serialize (it is then compiled and never stored).
  std::string modelArtifactKey(const std::shared_ptr<ov::Model>& model, const ov::element::Type& precision) const;

  // The OpenVINO compiler identity a stored blob is valid for: the runtime build and the libnd4j compiler patch
  // digest (the compiled-model tier's lowering ABI).
  static std::string compilerAbi();

  // The compile configuration compileIslandModel compiles and keys a model under at `precision`, as text.
  static std::string compileConfigFingerprint(const ov::element::Type& precision);

  // How an island binds an operand of element type `dtype`, in two steps.
  // islandParameterElementOf gives the element type the operand is bound as:
  // an f16 operand is bound as f32 without a native FP16 ISA (runIsland
  // converts on the host; emitOpenVinoDispatch presents it as f16 again),
  // unless it is a BAND_MASK storage-data source (`storageData`), which keeps
  // its stored bytes. islandParameter builds the Parameter of that element
  // type. Every f16, bf16, f64, i64 or u64 Parameter is StorageExact, so the
  // f32 inference precision on this backend's ov::Core does not retype it.
  // buildIsland binds its operands through these, and the emission probe
  // (OpenVinoKernelExprLane.cpp, OpenVinoExprLane::probeEmission) binds the
  // slot operands of the model it compiles through them too. The probe
  // therefore compiles what an island build compiles.
  static ov::element::Type islandParameterElementOf(const ov::element::Type& dtype, bool storageData);
  static std::shared_ptr<ov::op::v0::Parameter> islandParameter(const ov::element::Type& element,
                                                                const ov::PartialShape& shape);

  // Check if a slot has an op-table row and an OpenVINO opset13 emission
  // case. This is buildIsland's/compileSegment's admission oracle
  // (OpenVinoGraphBackend.cpp's hasContract): supplied ops, KernelExpr-covered
  // rows, and (for everything else, including CAST/CONSTANT_GENERATION/
  // CONVOLUTION/DATA_MOVEMENT/FUSED_ATTENTION/FUSED_LLM rows) the row's own
  // structural contract. REDUCTION/NORMALIZATION/MATMUL (with a program) and
  // BAND_MASK decline here now: they are the central dispatcher's own
  // category (RowDispatch.h Sec.4), not wired through this check yet.
  // `dispatch` is the caller's own kernelspec::dispatchSlot result for this
  // slot (computed once per slot, never re-described here): every row ->
  // program classification reads dispatch.kind, never row->category.
  static bool isOpenVinoMappable(const NativeSlot& slot, const kernelspec::RowDispatch& dispatch);
  // isOpenVinoMappable's verdict in its own words: empty when mappable.
  static std::string openVinoMappingRejection(const NativeSlot& slot, const kernelspec::RowDispatch& dispatch);

 private:
  ov::Core core_;

  // Whether core_ enumerates the "CPU" device, read once when the backend is
  // constructed. The device set is fixed by the plugins core_ loaded, so
  // isAvailable() answers from these instead of enumerating devices on every
  // dispatch (NativeDynamicShapePlan::getGraphBackendCandidates asks per call).
  bool cpuDeviceAvailable_ = false;
  bool deviceEnumerationFailed_ = false;

  // The CPU device profile OpenVinoGraphBackend.cpp registers once at load
  // (kernelspec::registerDeviceProfile) and answers from slotDeviceProfile()
  // above: the one engine/device identity and the storage/compute types this
  // lane's tables actually carry (FLOAT32 always, plus HALF only with
  // cpuHasNativeFp16()). profileKey() folds into the model-cache identity the
  // same way SD_OPENVINO_COMPILER_PATCH_ID already does, so an artifact
  // compiled for one device profile is never replayed against another.
  kernelspec::DeviceProfile openVinoCpuDeviceProfile_;

  // ov::device::full_name of the CPU device, read once at construction: part of every persistent compiled-model
  // key, as it is OpenVINO's own cache identity's (a blob tokenized for one CPU is never imported on another).
  std::string cpuDeviceFullName_;

  // compileSegment's body; `request` is null for the request-less overload.
  bool compileSegmentWith(const GraphBackendRequest* request,
                          GraphSegment& seg, NativeSlot* slots,
                          NDArray** externalInputs, int numExternalInputs,
                          NDArray** outputSlots, int totalOutputSlots,
                          LongType shapeKey, int totalSlots,
                          int* requestedOutputSlotIndices,
                          int numRequestedOutputs);

  // A contiguous range of slots executed natively (not through OV)
  struct NativeRange {
    int startSlot;
    int endSlot;
  };

  // Immutable model ownership, shared InferRequest (serialized via inferMtx so
  // equivalent transformer layers reuse one internal scratch arena instead of
  // retaining N separate prefill-sized InferRequests), and exact central-program
  // observations travel together through topology reuse.
  struct OvArtifact {
    std::shared_ptr<ov::CompiledModel> compiled;
    std::shared_ptr<ov::InferRequest> request;
    std::mutex inferMtx;
    std::vector<kernelspec::RowDispatch> dispatches;
    std::string identity;
    // The compiled-model tier key (modelArtifactKey) and the precision it was compiled under, so a share of this
    // artifact can still be exported to an offline bundle (exportIslandArtifact). Empty key: never exportable.
    std::string artifactKey;
    ov::element::Type precision = ov::element::f32;
    std::once_flag compiledEvidence, executedEvidence, reusedEvidence;
    void publish(kernelspec::CentralLaneEvidenceStage stage);
  };

  // Publish `artifact`'s compiled blob to the offline bundle directory `outputDirectory` (export_model of the live
  // model). False with the cause in `reason` when it has no key or the write fails.
  bool exportIslandArtifact(const OvArtifact& artifact, const std::string& outputDirectory, std::string& reason);

  // A compiled OV island covering a contiguous range of OV-compilable slots
  struct OvIsland {
    int startSlot;
    int endSlot;
    std::shared_ptr<ov::CompiledModel> compiled;
    std::shared_ptr<OvArtifact> artifact;
    std::vector<kernelspec::RowDispatch> centralDispatches;
    std::shared_ptr<ov::InferRequest> request;
    std::vector<int> inputSlotMap;   // OV input index -> source slot/ext index
    std::vector<bool> inputIsImmutable;  // true only for SOURCE_CONSTANT externals
    std::vector<bool> inputIsWeightVariable;  // true for SOURCE_VARIABLE externals (immutable iff not marked mutable by plan)
    // BAND_MASK control ABI: native e<LongType>(0), then negative -> -1.
    // Values remain runtime inputs; i32 is exact after the shared bound guard.
    std::vector<bool> inputIsBandBound;
    // BAND_MASK storage-data ABI: true only for a DOUBLE/INT64/UINT64 band
    // data source. oneDNN has no f64/i64/u64 memory descriptor, so the
    // compiled island's real Parameter element type is i32 with one extra
    // trailing extent of 2 -- the exact byte-for-byte reinterpretation of the
    // original 8-byte element as two adjacent i32 lanes, never a numeric
    // conversion. The matching output flag below undoes the same
    // reinterpretation on the way out. See OpenVinoKernelExprLane.cpp
    // emitOpenVinoBandMask and ovStageBandWideStorageInput/
    // ovUnstageBandWideStorageOutput in OpenVinoGraphBackend.cpp.
    std::vector<bool> inputIsBandWideStorage;
    std::vector<int> outputSlotMap;  // OV output index -> outputSlot index
    // Physical dimension order of each bound input/output array (empty: the
    // logical order is packed C). The tensor is bound zero-copy in physical
    // order and the island transposes between physical and logical order; an
    // array that does not pack in that order is staged through a packed copy.
    std::vector<std::vector<int>> inputPhysicalOrder;
    std::vector<std::vector<int>> outputPhysicalOrder;
    // Parallel to outputPhysicalOrder; true for a BAND_MASK DOUBLE/INT64/
    // UINT64 output carried through the compiled graph as the same i32
    // trailing-2-lane reinterpretation described above.
    std::vector<bool> outputIsBandWideStorage;
    // Parallel to outputSlotMap; true for an f32 Result whose array holds the
    // HALF/BFLOAT16 storage the lane keeps only as its wide value
    // (TensorLaneTable::holdsRoundedOutput). The slot ends its island;
    // runIsland stages the f32 result through cachedNarrowedOutputs and rounds
    // it into the array with the eager conversion (NDArray::assign).
    std::vector<bool> outputIsRoundedAnchor;

    // A central dispatch with RUNTIME_STATE operands (dispatchKernelOf's
    // inputs after the slot's tensor inputs): its operands are Parameters
    // firstParameter.. of the compiled model, all after every inputSlotMap
    // Parameter. runIsland feeds them every call from the central
    // runtimeStateBytes through one kernelspec::RuntimeStateStaging, in
    // member order, and commits it only after the island has run.
    struct RuntimeMember {
      int slot = -1;
      kernelspec::RowDispatch dispatch;
      int firstParameter = -1;
    };
    std::vector<RuntimeMember> runtimeMembers;

    // Register-pressure cut count sweepOpenVinoIsland recorded for every
    // central dispatch it cut (absolute slot index ->
    // CompilationAuditEntry::registerPressureCuts) --
    // markOpenVinoRegisterPressureCuts (OpenVinoKernelExprLane.cpp) measures
    // each slot's own real emitted ov::Node graph once the island's Results exist.
    // A slot with no cuts is absent (a slot a vendor fusion rule restated has
    // none: its fused op is no Snippets body) and defaults to 0 when the audit
    // entry is built.
    std::unordered_map<int, int> registerPressureCutsBySlot;

    // Set at the specific point buildIsland gave up (empty model, a boundary
    // output with no producer node, a narrow-dtype output mismatch, or an
    // ov::Exception caught at the call site). Empty exactly when compiled !=
    // nullptr. compileSegment's audit uses this instead of a single generic
    // "island compilation failed" string so the real cause survives into
    // CompilationAuditEntry::reason.
    std::string declineReason;

    // Cached staged tensors for island inputs: f16 inputs that the model reads
    // as f32, and inputs that do not pack in their compiled physical order.
    // Allocated once on first execution, reused on subsequent calls to avoid
    // per-infer() malloc overhead (~500 allocations/token for FP16 models).
    struct PromotedTensor {
      ov::Tensor tensor;           // pre-allocated tensor of the model input type
      void* lastSourceBuffer = nullptr;  // last NDArray buffer (skip conversion if unchanged)
    };
    std::vector<PromotedTensor> cachedPromotedInputs;
    bool promotionInitialized = false;

    // Staged island outputs, copied into their arrays after infer(): f32
    // results of HALF/BFLOAT16 matmul anchors (stored with the eager
    // round-to-nearest-even conversion) and outputs whose arrays do not pack
    // in their compiled physical order.
    std::vector<ov::Tensor> cachedNarrowedOutputs;

    // Cached per-island vectors to avoid per-token heap allocations.
    // Populated on first execution, reused on subsequent calls.
    std::vector<ov::Shape> cachedInputShapes;
    std::vector<ov::Shape> cachedOutputShapes;
    bool steadyStateCachesInitialized = false;

    // Lazily-discovered Parameter (input) index that a given Result (output)
    // silently aliases when the OpenVINO CPU plugin substitutes its own
    // in-place memory for a trivial Parameter->Result pass-through (see the
    // substitution handling in runIsland). -1 means "not yet known to be a
    // pass-through output". The substitution's target address is derived
    // from whichever Parameter tensor was bound the FIRST time the plugin
    // made that decision and is observed NOT to be re-derived on later
    // infer() calls even though this backend rebinds a brand-new external
    // ov::Tensor to that Parameter port on every call -- get_output_tensor()
    // keeps returning the first decision's address, which replays that
    // earlier call's own values (DelegationLaneRuntimeContractTest
    // #passThroughIslandReturnsTheCurrentCallsValues[OPENVINO]: call 2, the
    // first real infer() on a freshly compiled island, substitutes and
    // copies correctly; call 3 onward keeps returning call 2's values).
    // Once resolved to a real input index, every later call bypasses
    // get_output_tensor() for that output entirely and copies straight from
    // the Parameter tensor THIS call bound moments ago instead, which is
    // always fresh because this backend never reuses a prior call's
    // ov::Tensor object for an input.
    std::vector<int> outputAliasesInputIdx;
    // Per output: an earlier output whose runtime-model Result reads the same
    // computed edge (-1: none). The plugin backs one edge with one memory and
    // honours one user tensor for it (add_bp HALF/BFLOAT16: two Results on one
    // Convert, output 0 left on other storage), so such an output is given no
    // tensor and is copied from that earlier output's tensor after infer().
    std::vector<int> outputSharesResultIdx;
  };

  // Execution schedule step: either an OV island or a native range
  struct ExecutionStep {
    bool isNative;
    int index;  // index into ovIslands or nativeRanges
  };

  // Cached compiled segment with mixed execution support
  struct CompiledSegment {
    LongType shapeKey;
    bool valid;
    std::shared_ptr<std::mutex> executionMtx = std::make_shared<std::mutex>();

    // OV islands (compiled subgraphs between native ops)
    std::vector<OvIsland> ovIslands;
    // Native ranges (slots executed via NativeSlotExecutor)
    std::vector<NativeRange> nativeRanges;
    // Interleaved execution order
    std::vector<ExecutionStep> executionSchedule;

    // Per-slot compilation audit
    std::vector<CompilationAuditEntry> compilationAudit;

    CompiledSegment() : shapeKey(0), valid(false) {}

    void invalidate() {
      std::lock_guard<std::mutex> lock(*executionMtx);
      valid = false;
      ovIslands.clear();
      nativeRanges.clear();
      executionSchedule.clear();
    }
  };

  // Plans own mutable infer requests and mappings. The singleton retains weak
  // references only for explicit invalidation; immutable CompiledModels may
  // still be shared through modelCache_.
  CompiledSegmentRegistry<CompiledSegment> compiledArtifacts_;

  // Topology-based compiled model sharing.
  // Segments share a CompiledModel only when their canonical descriptors,
  // normalized wiring, exact tensor layouts, arguments, and visible outputs
  // match. Each segment gets its own InferRequest (cheap, ~KB). The plans'
  // islands own the models; this map only finds a live one, so a topology no
  // plan uses any more releases its model (the persistent OpenVINO model
  // cache still serves a later recompile of it).
  std::unordered_map<std::string, std::weak_ptr<OvArtifact>> modelCache_;
  std::mutex modelCacheMtx_;

  // Exact cache equality includes native provenance and central storage /
  // compute bindings. The hash is diagnostic only, never the equality proof.
  // `inputIsBandBound` marks, per island input, the INT32 Parameter of a
  // guard-normalized control, and `slotControlInputs` the input ordinals each
  // slot reads through one: a source read both ways has two Parameters, and a
  // slot's input names the one it reads.
  std::string computeIslandTopologyKey(NativeSlot* slots, int startSlot, int endSlot,
                                     NDArray** externalInputs, int numExternalInputs,
                                     NDArray** outputSlots, int totalOutputSlots,
                                     const std::vector<int>& inputSourceMap,
                                     const std::vector<bool>& inputIsBandBound,
                                     const std::unordered_map<int, std::vector<int>>& slotControlInputs,
                                     const std::vector<int>& outputSourceMap,
                                     const std::vector<kernelspec::RowDispatch>& emitted,
                                     uint64_t& topologyHash);

  // Most recent compilation audit
  CompilationAuditStore lastCompilationAudit_;

  // Thread-local native executor (set by plan before executeSegment)
  static thread_local NativeSlotExecutor nativeExecutor_;

  // ADR-0144: thread-local DynamicOutputResizer for the executeSegment call
  // currently in flight on this thread (set by the resizer-carrying
  // executeSegment overload above, read by the real execution path's
  // post-infer handling of a data-dependent output). Null whenever the
  // segment was not admitted through the capability-aware path.
  static thread_local DynamicOutputResizer* dynamicOutputResizer_;

  // Map NDArray DataType to OpenVINO element type
  static ov::element::Type mapDataType(DataType dt);

  // Build an OV model from a contiguous range of OV-compilable slots.
  // Output materialization is selected by backend-neutral NativeSlot dataflow.
  OvIsland buildIsland(NativeSlot* slots, int startSlot, int endSlot,
                       NDArray** externalInputs, int numExternalInputs,
                       NDArray** outputSlots, int totalOutputSlots,
                       int totalSlots,
                       const int* requestedOutputSlotIndices,
                       int numRequestedOutputs,
                       const GraphBackendRequest* request);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_OPENVINO
#endif  // LIBND4J_OPENVINO_GRAPH_BACKEND_H
