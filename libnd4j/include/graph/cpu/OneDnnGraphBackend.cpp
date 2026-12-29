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

#include <config.h>

#if HAVE_ONEDNN

#include <graph/cpu/OneDnnGraphBackend.h>
#include <graph/cpu/OneDnnGraphKernelExprLane.h>
#include <graph/BackendUnitSchedule.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/GraphBackendCommon.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/VendorDeviceApis.h>
#include <exceptions/ErrorContextProbeGuard.h>
#include <execution/LaunchContext.h>
#include <ops/declarable/platform/mkldnn/OnednnVersionProvider.h>
#include <ops/declarable/platform/mkldnn/mkldnnUtils.h>
#include <system/Environment.h>
#include <system/common.h>
#include <array/NDArrayFactory.h>
#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <helpers/shape.h>

// dnnl_status2str: only needed to render dnnl::error::status (an opaque
// dnnl_status_t) into the real status name for diagnostics -- see the
// catch (const dnnl::error&) block below. Kept in the .cpp, not
// OneDnnGraphBackend.h, so this doesn't cascade-invalidate every other
// translation unit that includes the header.
#include <oneapi/dnnl/dnnl_debug.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace sd {
namespace graph {

void OneDnnGraphBackend::CentralArtifactEvidence::publish(kernelspec::CentralLaneEvidenceStage stage) {
  using Stage = kernelspec::CentralLaneEvidenceStage;
  // recordCentralLaneEvidence's one THROW (a COMPILED / EXECUTED fact without an artifact identity) is checked before
  // the call_once, as NnapiGraphBackend::CompiledModel::publish checks it, so the callable cannot throw and
  // std::call_once's retry after a throw is never relied on (libstdc++ PR 66146).
  if ((stage == Stage::COMPILED || stage == Stage::EXECUTED) && identity.empty())
    THROW_EXCEPTION("OneDNN Graph evidence: a successful compilation/execution requires an artifact identity");
  auto& once = stage == Stage::COMPILED ? compiled : stage == Stage::EXECUTED ? executed : reused;
  std::call_once(once, [&]() {
    for (const auto& dispatch : dispatches)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineOneDnnGraph, dispatch, stage, identity);
  });
}

// Every slot this backend generates goes through one path: the central
// kernelspec::dispatchSlot RowDispatch, admitted by oneDnnDispatchRejection
// and produced by emitOneDnnDispatch (OneDnnGraphKernelExprLane.cpp).
// Convolution/pooling reach oneDNN through the lane's CONVOLUTION/1 and
// POOL/1 "onednn.window" program mappings; this file never decodes geometry.

// A lane tensor view (OneDnnBoundaryUnits.h) described over `source`, the descriptor its source was registered with
// (a slot array's exact strides, which the lane never sees): a same-type view takes the source's dims and strides, or
// is its leading-1 rank expansion (oneDnnSelectCondition: a rank-short Select condition read at the Select's rank),
// whose added extent-1 axes hold the same elements and take the stride that continues the source's outermost axis; a
// u8 byte view [..., w] takes the source's dims plus w, its strides scaled to bytes plus 1, where w is at most the
// source element's width (w below it reads the element's leading bytes: the lane's byte-pair literal reads two of a
// scalar f32 constant's four); a prefix box (the lane's tokenPrefix, kernelspec::prefixBoxAxis), same-type or a
// same-width retype, is [c, sourceDims[j + 1 ..]] with 1 <= c <= sourceDims[j], j = rank(source) - rank(view): the
// first c slabs of axis j from the source's first element, at the source's strides from axis j on. Throws for any
// other pairing, which the lane never emits.
// The width in bytes of one element held at `dtype`; 0 for undef.
static size_t oneDnnViewElementBytes(dg::logical_tensor::data_type dtype) {
  if (dtype == dg::logical_tensor::data_type::undef) return 0;
  return dg::logical_tensor(0, dtype, dg::logical_tensor::dims{1}, dg::logical_tensor::layout_type::strided)
      .get_mem_size();
}

static dg::logical_tensor oneDnnExactView(const dg::logical_tensor& view, const dg::logical_tensor& source) {
  const dg::logical_tensor::dims sourceDims = source.get_dims();
  dg::logical_tensor::dims strides = source.get_strides();
  if (strides.size() != sourceDims.size()) {
    strides.assign(sourceDims.size(), 1);
    for (size_t i = sourceDims.size(); i > 1; --i) strides[i - 2] = strides[i - 1] * sourceDims[i - 1];
  }
  const size_t viewBytes = oneDnnViewElementBytes(view.get_data_type());
  if (viewBytes != 0 && viewBytes == oneDnnViewElementBytes(source.get_data_type())) {
    const dg::logical_tensor::dims viewDims = view.get_dims();
    if (!viewDims.empty() && viewDims.size() <= sourceDims.size() && viewDims != sourceDims) {
      const size_t axis = sourceDims.size() - viewDims.size();
      if (viewDims.front() >= 1 && viewDims.front() <= sourceDims[axis] &&
          std::equal(viewDims.begin() + 1, viewDims.end(), sourceDims.begin() + static_cast<std::ptrdiff_t>(axis) + 1))
        return dg::logical_tensor(view.get_id(), view.get_data_type(), viewDims,
                                  dg::logical_tensor::dims(strides.begin() + static_cast<std::ptrdiff_t>(axis),
                                                           strides.end()));
    }
  }
  if (view.get_data_type() == source.get_data_type()) {
    const dg::logical_tensor::dims viewDims = view.get_dims();
    if (viewDims.size() < sourceDims.size())
      THROW_EXCEPTION("OneDnnGraphBackend: a same-type tensor view of lower rank than its source");
    const size_t added = viewDims.size() - sourceDims.size();
    if (!std::equal(sourceDims.begin(), sourceDims.end(), viewDims.begin() + static_cast<std::ptrdiff_t>(added)) ||
        std::any_of(viewDims.begin(), viewDims.begin() + static_cast<std::ptrdiff_t>(added),
                    [](int64_t extent) { return extent != 1; }))
      THROW_EXCEPTION(
          "OneDnnGraphBackend: a same-type tensor view that is neither its source's dims nor a leading-1 rank "
          "expansion of them");
    const int64_t outer = sourceDims.empty() ? 1 : strides.front() * sourceDims.front();
    strides.insert(strides.begin(), added, outer);
    return dg::logical_tensor(view.get_id(), view.get_data_type(), viewDims, strides);
  }
  const dg::logical_tensor::dims viewDims = view.get_dims();
  // A storage retype (the lane's oneDnnStorageView: a scratch retype, an FP8 code's byte): the source's elements read
  // at another type of the same width, element for element, so it keeps the source's dims and element strides.
  if (viewDims == sourceDims && oneDnnViewElementBytes(view.get_data_type()) != 0 &&
      oneDnnViewElementBytes(view.get_data_type()) == oneDnnViewElementBytes(source.get_data_type()))
    return dg::logical_tensor(view.get_id(), view.get_data_type(), viewDims, strides);
  if (view.get_data_type() != dg::logical_tensor::data_type::u8 || viewDims.size() != sourceDims.size() + 1 ||
      !std::equal(sourceDims.begin(), sourceDims.end(), viewDims.begin()))
    THROW_EXCEPTION("OneDnnGraphBackend: a tensor view that is neither same-type nor a u8 byte view of its source");
  const int64_t width = viewDims.back();
  int64_t elementWidth = 0;
  switch (source.get_data_type()) {
    case dg::logical_tensor::data_type::f32: elementWidth = 4; break;
    case dg::logical_tensor::data_type::bf16:
    case dg::logical_tensor::data_type::f16: elementWidth = 2; break;
    default: THROW_EXCEPTION("OneDnnGraphBackend: a byte view of a type that is not f32/bf16/f16");
  }
  if (width < 1 || width > elementWidth)
    THROW_EXCEPTION("OneDnnGraphBackend: a byte view wider than its source element");
  // Element strides scale by the element's width in bytes, not the view's byte count.
  for (auto& stride : strides) stride *= elementWidth;
  strides.push_back(1);
  return dg::logical_tensor(view.get_id(), view.get_data_type(), viewDims, strides);
}

// The storage a lane tensor view binds: the end of its alias chain (CompiledSegment::tensorAliases). A view may be taken
// over another view -- oneDnnByteView over a tokenPrefix box when a 16-bit value read at its first element is widened
// exactly, a Select condition over a storage view -- and binds the buffer at the chain's end. Each view's descriptor is
// already composed over its source's exact one (buildGraph's oneDnnExactView), so the chain's strides address the root's
// storage from its first element. `chain`, when given, receives every id from `tensorId` to the root. The lane mints a
// view's id after its source's, so a chain longer than the alias map is a cycle: a defect that fails loudly.
template <typename AliasMap>
static size_t oneDnnAliasRoot(const AliasMap& aliases, size_t tensorId, std::vector<size_t>* chain = nullptr) {
  size_t id = tensorId;
  if (chain != nullptr) chain->push_back(id);
  for (size_t hops = 0;; ++hops) {
    const auto alias = aliases.find(id);
    if (alias == aliases.end()) return id;
    if (hops >= aliases.size())
      THROW_EXCEPTION(("OneDnnGraphBackend: the tensor-view chain of tensor " + std::to_string(tensorId) +
                       " never reaches its storage (a cycle)")
                          .c_str());
    id = alias->second.sourceId;
    if (chain != nullptr) chain->push_back(id);
  }
}

// "317 -> 315 -> 4": a view chain as oneDnnAliasRoot recorded it.
static std::string oneDnnAliasChainText(const std::vector<size_t>& chain) {
  std::string text;
  for (size_t i = 0; i < chain.size(); ++i) text += (i == 0 ? "" : " -> ") + std::to_string(chain[i]);
  return text;
}

// ─── Thread-local stream ────────────────────────────────────────────────────

// One stream per thread per engine, owned centrally by onednnUtils::threadStream()
// (ADR-0155 Section 5). engine_ (above) is the same shared LaunchContext engine
// that accessor builds its stream on, so this is the same handle every other
// oneDNN eager helper now reuses -- no private thread-local here anymore.
dnnl::stream& OneDnnGraphBackend::getThreadStream() {
  return onednnUtils::threadStream();
}

// ─── Singleton ──────────────────────────────────────────────────────────────

OneDnnGraphBackend& OneDnnGraphBackend::getInstance() {
  static OneDnnGraphBackend* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new OneDnnGraphBackend();
  });
  return *instance;
}

// The one oneDNN CPU engine every eager oneDNN helper already binds
// (ADR-0155 Section 5): dnnl::engine is a shared handle, so this copy is
// the LaunchContext's engine, not a second one.
OneDnnGraphBackend::OneDnnGraphBackend()
    : engine_(onednnUtils::getEngine(LaunchContext::defaultContext()->engine())) {
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_OMP
  // The OpenMP team size is a per-thread ICV read when a partition executes, so it is applied on
  // the executing thread at every execution (executeSegment), not once here on whichever thread
  // first constructed the backend.
  DSP_DIAG(COMPILE, "OneDNN: OMP team size from Environment at execution (maxMasterThreads=%d)",
           sd::Environment::getInstance().maxMasterThreads());
#else
  // Under the THREADPOOL runtime the stream carries libnd4j's worker pool and every execution
  // reads Environment's maxMasterThreads itself (onednnUtils::threadStream, mkldnnUtils.cpp).
  DSP_DIAG(COMPILE, "OneDNN: team size from Environment (maxMasterThreads=%d)",
           sd::Environment::getInstance().maxMasterThreads());
#endif
}

OneDnnGraphBackend::~OneDnnGraphBackend() = default;

// ─── Availability ───────────────────────────────────────────────────────────

bool OneDnnGraphBackend::isAvailable() const {
  static std::once_flag selfTestFlag;
  std::call_once(selfTestFlag, []() {
    try {
      // Caught below as a logged decline only (no recordSlotRejection, no
      // safeSetErrorContext, never rethrown) -- guard against leaking
      // THROW_EXCEPTION's error-context side effect past this one-time
      // self-test.
      const ErrorContextProbeGuard errorContextGuard;
      dg::graph selfTest = kernelspec::oneDnnStrictGraph(dnnl::engine::kind::cpu);
      auto st_in0 = dg::logical_tensor(90000, dg::logical_tensor::data_type::f32,
                                         {1, 7, 1024}, dg::logical_tensor::layout_type::strided);
      auto st_in1 = dg::logical_tensor(90001, dg::logical_tensor::data_type::f32,
                                         {1024, 2048}, dg::logical_tensor::layout_type::strided);
      auto st_out = dg::logical_tensor(90002, dg::logical_tensor::data_type::f32,
                                         {1, 7, 2048}, dg::logical_tensor::layout_type::strided);
      dg::op st_mm(90003, dg::op::kind::MatMul, "selftest_matmul");
      st_mm.set_attr<bool>(dg::op::attr::transpose_a, false);
      st_mm.set_attr<bool>(dg::op::attr::transpose_b, false);
      st_mm.add_inputs({st_in0, st_in1});
      st_mm.add_outputs({st_out});
      selfTest.add_op(st_mm);
      selfTest.finalize();
      auto stParts = selfTest.get_partitions();
      DSP_DIAG(COMPILE, "OneDNN SELF-TEST: %d partitions, first supported=%d",
               static_cast<int>(stParts.size()),
               stParts.empty() ? -1 : (stParts[0].is_supported() ? 1 : 0));
    } catch (const std::exception& e) {
      DSP_DIAG(COMPILE, "OneDNN SELF-TEST: EXCEPTION: %s", e.what());
    }
  });
  return sd::ops::platforms::onednn::OnednnVersionProvider::hasGraphApi();
}

bool OneDnnGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  if (!request.runtimeCompilationAllowed && request.runtimeArtifactDirectory.empty()) {
    return false;
  }
  return request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY ||
         request.executionMode == GraphExecutionMode::GEM_ONEDNN;
}

int OneDnnGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_ONEDNN ? 1000 : 500;
}

// ─── Data type mapping ──────────────────────────────────────────────────────

// oneDNN's one storage table (kernelspec/OneDnnElements.h), as the Graph API
// spells it (no f64, no 16/64-bit or wide unsigned integers). undef when
// unmapped, so callers detect and decline the slot; never a substitute type.
dg::logical_tensor::data_type oneDnnGraphDataType(DataType dt) {
  dnnl_data_type_t element = dnnl_data_type_undef;
  if (!kernelspec::oneDnnGraphStorage(dt, element)) return dg::logical_tensor::data_type::undef;
  return static_cast<dg::logical_tensor::data_type>(element);
}

dg::logical_tensor::data_type OneDnnGraphBackend::mapDataType(DataType dt) {
  return oneDnnGraphDataType(dt);
}

// This backend does not override canResolveSlot/slotRejection/
// canResolveSegment: GraphBackend's defaults answer them centrally through
// kernelspec::kernelLaneSlotRejection/kernelLaneSegmentRejection, using
// kernelLaneEngine() below and the DeviceProfile registered for it.
// Admission and production share one answer: buildGraph classifies each slot
// with the same oneDnnDispatchRejection (kernelspec::admitDispatch) the
// central segment admission runs, so a storage type the lane cannot hold
// (OneDnnExprLane::bindTypes) is rejected identically in both places.

// A segment is pure oneDNN Graph under every execution mode, GEM_ONEDNN's
// strict one included: this lane is a delegation lane (ADR-0184) and runs no
// native op, so it holds no native range and no mixed segment. A slot it does
// not list is never offered to it -- the central dispatcher runs that slot on
// another lane or as the native op, in a segment of its own -- and a build that
// meets one anyway fails with the slot and the reason.

// This backend declares no canResolveSlot/slotRejection/canFuseSegment/
// canResolveSegment/segmentRejection of its own: GraphBackend.h's defaults
// answer every one of them centrally via kernelLaneEngine() below
// (kernelspec::kernelLaneSlotRejection/kernelLaneSegmentRejection, which run
// planDispatchRange/scoreDispatchRange -- never a hand-rolled anchor/
// mappable count). Production admission and emission use the same dispatch.
const char* OneDnnGraphBackend::kernelLaneEngine() const { return kernelspec::kEngineOneDnnGraph; }

namespace {
// oneDNN Graph here always binds a CPU dnnl::engine (engine_, this file's
// constructor): there is no per-device enumeration the way CUDA/Vulkan have
// one. The profile names that single device; its capability facts are the
// host class's for HostCpuLane::ONEDNN_GRAPH (kernelspec::applyHostCpuDeviceFacts,
// DeviceClassFacts.h), which the canonical oneDNN Graph sample applies too:
//  - storage is every representable boundary tensor the Graph API spells
//    (oneDnnGraphStorageTypes(), OneDnnElements.h), not only a MAP result; a
//    BF16/F16 input must reach WIDEN rather than fail device admission.
//    Type conversion and computation exactness are separate primitive
//    contracts, not a device-wide ban on input storage;
//  - compute is FLOAT32 in the list sense (DeviceProfile::computesIn()); the
//    lane itself decides a real compute request in OneDnnExprLane::bindTypes;
//  - 16- and 8-bit storage are byte-holding facts, not ISA/compute claims
//    (oneDnnIsaComputes gates BFLOAT16/HALF COMPUTE in each lane admission that
//    computes in one), so deviceTypeRejection's STORAGE16 / STORAGE8 checks do
//    not reject a pair before OneDnnExprLane::bindTypes applies its own,
//    ISA-gated admission. The lane emits no packed int8 dot;
//  - fp16/bf16 are oneDNN's own f16/bf16 data-type support on this host's
//    effective ISA (oneDnnIsaComputes(HALF / BFLOAT16, DATA_TYPE): oneDNN
//    3.8.1 has_data_type_support, the check its Graph backend runs for the
//    inference ops this lane builds), the predicates the lane's own 16-bit
//    admission and CONTRACT coverage read; whether this
//    lane admits a 16-bit type as a MAP output is table data
//    (ExprLaneTable::requires), never a device fact;
//  - the matrix-unit types are the operand types oneDnnTensorTable()'s CONTRACT
//    entry covers: FLOAT32, then BFLOAT16 and HALF where the ISA computes them
//    (oneDnnIsaHalfTypes). The entry requires DeviceCapability::MATRIX_UNIT for
//    tokenContract's dg::op::kind::MatMul, oneDNN's own JIT-compiled GEMM;
//  - the float environment is all-preserved: the signed-zero/denormal loss
//    of the standalone TypeCast op form (OneDnnGraphKernelExprLane.cpp's
//    probeTypeCastSignZeroAndDenormal essay above oneDnnDtype) is already
//    declined locally by the lane's covers(WIDEN)/covers(NARROW) conversion
//    declarations, so it is not a lane-wide float-environment fact (ADR-0154).
kernelspec::DeviceProfile buildOneDnnGraphDeviceProfile() {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineOneDnnGraph;
  // registerDeviceProfile throws on ordinal < 0 (DeviceProfile.cpp); this is
  // the one CPU host device findDeviceProfile resolves an unplaced slot
  // (targetDeviceId -1, "auto") to via AffinityManager::currentDeviceId().
  profile.ordinal = 0;
  profile.deviceId = "cpu";
  profile.acceleratorName = "oneDNN Graph CPU engine";
  kernelspec::applyHostCpuDeviceFacts(
      profile, kernelspec::HostCpuLane::ONEDNN_GRAPH,
      kernelspec::HostCpuIsa{kernelspec::oneDnnIsaComputes(DataType::HALF, kernelspec::OneDnnTypeCheck::DATA_TYPE),
                             kernelspec::oneDnnIsaComputes(DataType::BFLOAT16, kernelspec::OneDnnTypeCheck::DATA_TYPE)});
  // The one SDK-free list the canonical oneDNN Graph sample reads too (VendorDeviceApis.h).
  profile.apis = kernelspec::oneDnnGraphDeviceApis();
  return profile;
}
const bool kOneDnnGraphDeviceProfileRegistered =
    kernelspec::registerDeviceProfile(kernelspec::kEngineOneDnnGraph, buildOneDnnGraphDeviceProfile());
}  // namespace

// ─── Graph building ─────────────────────────────────────────────────────────
//
// Every op of [startSlot, endSlot] is on this lane's op list, so the range is
// built as one or more dg::graph islands covering all of its slots, each
// partitioned and compiled by oneDNN. An island boundary falls only where a
// slot's ordered Maximum/Minimum operand is produced inside the island (see
// the island split in buildGraph): the boundary costs fusion across that edge,
// never coverage. The islands' partitions run in partitionSchedule order.

OneDnnGraphBackend::CompiledSegment OneDnnGraphBackend::buildGraph(
    NativeSlot* slots, int startSlot, int endSlot,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots) {

  CompiledSegment result;
  result.valid = false;

  // Helper: resolve an NDArray* from a wiring source index. planSourceArray
  // (GraphBackendCommon.h, ADR-0159 B7) is the one bounds-checked resolution
  // every backend reads this exact branch through now.
  auto resolveWiringArray = [&](int srcIdx) -> NDArray* {
    return planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  };

  // Wiring sources name output buffers, not producer slots. Multi-output
  // producers and non-identity output numbering make the distinction essential
  // to ordered-select/post-op admission.
  std::unordered_map<int, std::vector<int>> outputProducer;
  for (int s = startSlot; s <= endSlot; ++s)
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o)
      outputProducer[slots[s].wiring.outputSlotIndices[o]].push_back(s);

  // A build failure names the slot and the reason: an admitted slot the build
  // then cannot emit aborts the whole segment, so the cascade's failure names
  // them instead of reporting no per-slot reason.
  auto recordSlotRejection = [&](int slotIndex, const std::string& why) {
    CompilationAuditEntry entry;
    entry.slotIndex = slotIndex;
    entry.opName = slots[slotIndex].ident.opName;
    entry.wasCompiled = false;
    entry.isNativeHandled = false;
    entry.reason = why;
    result.compilationAudit.push_back(std::move(entry));
  };

  // Every slot resolves through the central dispatcher alone:
  // kernelspec::dispatchSlot over the bound IO, admitDispatch against this
  // lane's KernelLane (oneDnnDispatchRejection), then the vendor operand-order
  // contract read from the ops the lane actually emits
  // (oneDnnOrderedOperandRejection). Names are diagnostic only. This lane runs
  // no native op (ADR-0184), so a slot with a non-empty reason is not on its
  // op list: central range admission never offers such a slot to this
  // backend (admission == build, ADR-0141), and a build that meets one anyway
  // fails with that reason instead of running the slot some other way.
  const int totalOps = endSlot - startSlot + 1;
  std::vector<kernelspec::RowDispatch> slotDispatch(static_cast<size_t>(totalOps));
  // The slot inputs whose post-op binding the central rule
  // (oneDnnOrderedPickRejection) rejects: each is exact only while it is a
  // partition input of the graph the slot is built in.
  std::vector<std::vector<int>> slotOrderedInputs(static_cast<size_t>(totalOps));
  bool everySlotListed = true;
  const kernelspec::DeviceProfile oneDnnDeviceProfile = buildOneDnnGraphDeviceProfile();
  for (int s = startSlot; s <= endSlot; s++) {
    const size_t local = static_cast<size_t>(s - startSlot);
    std::vector<NDArray*> inputs, outputs;
    for (int i = 0; i < slots[s].wiring.numInputs; ++i)
      inputs.push_back(resolveWiringArray(slots[s].wiring.inputSourceIndices[i]));
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o)
      outputs.push_back(resolveWiringArray(slots[s].wiring.outputSlotIndices[o]));
    const kernelspec::SlotDescriptor descriptor = kernelspec::describeBoundSlot(
        oneDnnDeviceProfile, slots[s], inputs.data(), static_cast<int>(inputs.size()),
        outputs.data(), static_cast<int>(outputs.size()));
    auto& dispatch = slotDispatch[local];
    dispatch = kernelspec::dispatchSlot(descriptor);
    std::string reason = oneDnnDispatchRejection(dispatch);
    if (reason.empty()) reason = oneDnnOrderedOperandRejection(dispatch, slotOrderedInputs[local]);
    if (reason.empty()) continue;
    DSP_DIAG(COMPILE, "OneDnnGraphBackend: slot %d op '%s' is not on this lane's op list: %s", s,
             slots[s].ident.opName.c_str(), reason.c_str());
    recordSlotRejection(s, reason);
    everySlotListed = false;
  }
  if (!everySlotListed) return result;

  // A fused chain executes from its head (a tail skips because its head runs
  // the complete chain), so a chain that crosses the segment boundary cannot
  // lower in part: the segment is rejected.
  for (int s = startSlot; s <= endSlot; ++s) {
    const FusedChain& chain = slots[s].fusedChain;
    if (!chain.isFusedChainHead || chain.fusedChainLength < 2) continue;
    for (int chainIndex = 0; chainIndex < chain.fusedChainLength; ++chainIndex) {
      const int chainSlot = chain.fusedChainSlots[chainIndex];
      if (chainSlot < startSlot || chainSlot > endSlot) {
        DSP_DIAG(COMPILE,
                 "OneDnnGraphBackend: fused chain head=%d crosses segment "
                 "[%d-%d] at slot=%d; rejecting partial-chain lowering",
                 s, startSlot, endSlot, chainSlot);
        recordSlotRejection(s, "the fused chain headed here reaches slot " + std::to_string(chainSlot) +
                                   ", outside segment [" + std::to_string(startSlot) + "-" +
                                   std::to_string(endSlot) + "]");
        return result;
      }
    }
  }

  // ── Islands: the dg::graphs the segment is built in ─────────────────────
  // One island is one dg::graph, and oneDNN fuses only inside one graph. A
  // Maximum/Minimum whose second operand a slot of the same island produces
  // could be fused as that producer's post-op, which binds the producer to the
  // op's first input slot and swaps which operand supplies the NaN/tie value
  // (FusionHazards.h, kOneDnnOrderedPick). The slot therefore opens a new
  // island: the producer's array is then a partition boundary of the new
  // graph, an input that keeps its slot, and the binding is exact by
  // construction. The split costs fusion across that edge and never exactness
  // or coverage; the segment stays on oneDNN Graph.
  //
  // One tensor id is one description (finalize() refuses an id described two
  // ways), so a value is held at one type per graph: the type its in-island
  // producer wrote it at, else the type its first in-island reader read it at
  // (oneDnnOperandHolding). A slot that reads such a value at another holding
  // -- a forwarding CAST carrying a 16-bit float as the bf16 or byte carrier
  // where its own copy forms are not measured exact, after an op that produced
  // it as a number -- also opens a new island: the value is then a partition
  // boundary there, bound to the same array at the reader's own type (the
  // execute-time descriptor check, tensorIdBoundLiveType). Again the split
  // costs fusion across that edge only.
  //
  // The type a slot operand is READ at: its storage view's type when the
  // operand is a view bound to this array (kernelspec::operandBindsLive),
  // else the array's own -- the rule AclGraphBackend's storageTypeOf
  // applies. Island formation and the build read the same rule.
  auto readTypeOf = [](const kernelspec::SlotOperand& operand, NDArray* arr) -> DataType {
    if (operand.liveType != DataType::UNKNOWN && kernelspec::operandBindsLive(operand, arr->dataType()))
      return operand.type;
    return arr->dataType();
  };
  struct Island {
    int first, last;
  };
  std::vector<Island> islands;
  {
    int islandFirst = startSlot;
    // Wiring source index -> the type the island being formed holds it at.
    std::unordered_map<int, dg::logical_tensor::data_type> islandHeld;
    for (int s = startSlot; s <= endSlot; ++s) {
      const auto& formDispatch = slotDispatch[static_cast<size_t>(s - startSlot)];
      // A dispatch whose operands do not match the wiring is refused by the
      // build below; formation reads no holding for it.
      const bool operandsMatchWiring =
          formDispatch.slot.inputs.size() == static_cast<size_t>(slots[s].wiring.numInputs) &&
          formDispatch.slot.outputs.size() == static_cast<size_t>(slots[s].wiring.numOutputs);
      // The holding each input of slot s is read at, or nothing for an input with no array (the build refuses it).
      std::vector<std::pair<int, dg::logical_tensor::data_type>> slotReads;
      if (operandsMatchWiring) {
        for (int input = 0; input < slots[s].wiring.numInputs; ++input) {
          const int source = slots[s].wiring.inputSourceIndices[input];
          NDArray* arr = resolveWiringArray(source);
          if (arr == nullptr) continue;
          slotReads.emplace_back(
              source, oneDnnOperandHolding(formDispatch, /*output=*/false, static_cast<size_t>(input),
                                           readTypeOf(formDispatch.slot.inputs[static_cast<size_t>(input)], arr)));
        }
      }
      bool heldAtAnotherType = false;
      for (const auto& read : slotReads) {
        const auto held = islandHeld.find(read.first);
        if (held != islandHeld.end() && held->second != read.second) heldAtAnotherType = true;
      }
      bool producedInIsland = false;
      for (const int input : slotOrderedInputs[static_cast<size_t>(s - startSlot)]) {
        if (input < 0 || input >= slots[s].wiring.numInputs)
          THROW_EXCEPTION("oneDNN ordered operand names an input the slot's wiring does not hold");
        const auto producer = outputProducer.find(slots[s].wiring.inputSourceIndices[input]);
        if (producer == outputProducer.end()) continue;
        // A reused output ordinal reads its most recent preceding writer,
        // never a future overwrite elsewhere in the same range.
        const auto next = std::lower_bound(producer->second.begin(), producer->second.end(), s);
        if (next == producer->second.begin()) continue;
        const int producerSlot = *std::prev(next);
        if (producerSlot >= islandFirst && producerSlot < s) producedInIsland = true;
      }
      if (producedInIsland) {
        DSP_DIAG(COMPILE,
                 "OneDnnGraphBackend: slot %d op '%s' reads an ordered Maximum/Minimum operand produced inside "
                 "island [%d-%d]; it opens a new island so no post-op fusion can bind that operand",
                 s, slots[s].ident.opName.c_str(), islandFirst, s - 1);
      } else if (heldAtAnotherType) {
        DSP_DIAG(COMPILE,
                 "OneDnnGraphBackend: slot %d op '%s' reads a value island [%d-%d] holds at another type; it "
                 "opens a new island so the value is a boundary held at this reader's type",
                 s, slots[s].ident.opName.c_str(), islandFirst, s - 1);
      }
      if ((producedInIsland || heldAtAnotherType) && s > islandFirst) {
        islands.push_back({islandFirst, s - 1});
        islandFirst = s;
        islandHeld.clear();
      }
      for (const auto& read : slotReads) islandHeld.emplace(read.first, read.second);
      if (operandsMatchWiring) {
        for (int output = 0; output < slots[s].wiring.numOutputs; ++output) {
          const int outputSlot = slots[s].wiring.outputSlotIndices[output];
          NDArray* arr = resolveWiringArray(outputSlot);
          if (arr == nullptr) continue;
          // A later write is a new value: its producer's holding replaces the old one.
          islandHeld[outputSlot] =
              oneDnnOperandHolding(formDispatch, /*output=*/true, static_cast<size_t>(output),
                                   readTypeOf(formDispatch.slot.outputs[static_cast<size_t>(output)], arr));
        }
      }
    }
    islands.push_back({islandFirst, endSlot});
  }

  DSP_DIAG(COMPILE, "OneDnnGraphBackend::buildGraph [%d-%d]: totalOps=%d islands=%d", startSlot, endSlot,
           totalOps, static_cast<int>(islands.size()));

  // ── Compile each island into its own dg::graph ──────────────────────────
  // Each island is independent: values produced by an earlier island are
  // external inputs of the next, bound to the same framework arrays.
  //
  // IMPORTANT: Use a single global tensorId counter across all islands.
  // Each island builds its own dg::graph but they all share result.tensorIdToSlotMap.
  // If each island reset tensorId=0, different islands would assign the same numeric
  // ID to different slots/externals, corrupting the tensorIdToSlotMap lookups used
  // at execution time to resolve NDArray* pointers from PartitionEntry tensor IDs.
  size_t globalTensorId = 0;
  // The vendor-fusion rules that fired, summed across the segment's slots.
  std::map<std::string, size_t> fusionRuleCounts;

  for (size_t islandIdx = 0; islandIdx < islands.size(); ++islandIdx) {
    Island island = islands[islandIdx];

    // ── Build one dg::graph for this OneDNN island ──────────────────────
    try {
      dg::graph g = kernelspec::oneDnnStrictGraph(dnnl::engine::kind::cpu);
      // Use globalTensorId (NOT a local reset-to-zero counter) so IDs are unique
      // across all islands within this segment. All islands share result.tensorIdToSlotMap,
      // so collisions would cause wrong NDArray* resolution at execute time.
      size_t& tensorId = globalTensorId;

      std::unordered_map<int, size_t> slotToTensorId;
      std::unordered_map<int, size_t> extToTensorId;
      std::unordered_map<size_t, dg::logical_tensor> logicalTensors;
      // Tensors produced by slots in this island (id -> producer slot index) and the subset already consumed
      // directly by a subsequent slot in the same island.
      std::unordered_map<size_t, int> inIslandProducedSlot;
      std::unordered_set<size_t> inIslandDirectConsumers;
      // The logical tensor each in-island producer op was added to the graph
      // with, by output slot. A graph edge is one logical tensor: finalize()
      // refuses a graph whose producer and consumer describe one id
      // differently (invalid_graph). `logicalTensors` holds the same id with
      // the real array's strides, which is what a partition is compiled and
      // bound with; for an array that is not dense C-order those differ.
      std::unordered_map<int, dg::logical_tensor> graphEdgeTensors;

      // Per-island staged additions to `result`, committed only once this island finishes (a view split retry leaves
      // `result` untouched).
      struct IslandStaging {
        std::vector<std::pair<size_t, int>> tensorIdToSlotMap;
        std::vector<std::pair<size_t, DataType>> tensorIdBoundLiveType;
        std::vector<CompiledSegment::RuntimeMember> runtimeMembers;
        std::vector<std::pair<size_t, CompiledSegment::RuntimeOperand>> runtimeOperands;
        std::vector<std::pair<size_t, std::vector<uint8_t>>> runtimeBuffers;
        std::vector<kernelspec::RowDispatch> evidenceDispatches;
        std::vector<std::pair<size_t, float>> constantBuffers;
        std::vector<std::pair<size_t, std::vector<float>>> intermediateBuffers;
        std::unordered_map<size_t, CompiledSegment::TensorAlias> tensorAliases;
        std::vector<CompilationAuditEntry> compilationAudit;
        std::map<std::string, size_t> fusionRuleCounts;
      } staged;
      auto stagedContainsStorageRoot = [&](size_t root) -> bool {
        if (result.tensorIdToSlotMap.count(root) != 0 || result.constantBuffers.count(root) != 0 ||
            result.intermediateBuffers.count(root) != 0 || result.runtimeBuffers.count(root) != 0)
          return true;
        for (const auto& kv : staged.tensorIdToSlotMap)
          if (kv.first == root) return true;
        for (const auto& kv : staged.constantBuffers)
          if (kv.first == root) return true;
        for (const auto& kv : staged.intermediateBuffers)
          if (kv.first == root) return true;
        for (const auto& kv : staged.runtimeBuffers)
          if (kv.first == root) return true;
        return false;
      };

      // Compile against the exact framework strides. The emitter has already
      // rejected unsupported views, so runtime binding must match this contract.
      // `byteExtent` > 1: the array is held as its bytes (oneDnnHeldTrailingExtent), so the
      // tensor gains a trailing byte axis of that extent and every element stride is scaled to bytes.
      auto makeLT = [](size_t id, dg::logical_tensor::data_type dtype, NDArray* array,
                       int64_t byteExtent) -> dg::logical_tensor {
        if (array == nullptr || dtype == dg::logical_tensor::data_type::undef) {
          THROW_EXCEPTION("OneDnnGraphBackend: missing exact tensor descriptor");
        }
        const int rank = array->rankOf();
        if (rank == 0 && byteExtent <= 1) {
          return dg::logical_tensor(
              id, dtype, std::vector<int64_t>{},
              dg::logical_tensor::layout_type::strided);
        }
        std::vector<int64_t> dimensions(rank);
        std::vector<int64_t> strides(rank);
        for (int dimension = 0; dimension < rank; ++dimension) {
          dimensions[dimension] = array->sizeAt(dimension);
          strides[dimension] = array->strideAt(dimension) * (byteExtent > 1 ? byteExtent : 1);
        }
        if (byteExtent > 1) {
          dimensions.push_back(byteExtent);
          strides.push_back(1);
        }
        return dg::logical_tensor(id, dtype, dimensions, strides);
      };

      // A tensor is held at the type its reader asks for (oneDnnOperandHolding:
      // a storage view's read type, a forwarded INT32 as f32 bits, a forwarded
      // BOOL as u8 bytes). Where that
      // is not the array's own mapped type, the array dtype it was built over is
      // recorded for the execute-time descriptor check.
      auto recordBoundLiveType = [&](size_t id, dg::logical_tensor::data_type held, NDArray* arr) {
        if (arr != nullptr && held != mapDataType(arr->dataType()))
          staged.tensorIdBoundLiveType.emplace_back(id, arr->dataType());
      };

      auto getExternalInputTensor = [&](int extIdx, dg::logical_tensor::data_type held,
                                        int64_t byteExtent) -> dg::logical_tensor {
        auto it = extToTensorId.find(extIdx);
        if (it != extToTensorId.end()) return logicalTensors.at(it->second);

        NDArray* arr = externalInputs[extIdx];
        if (arr == nullptr) THROW_EXCEPTION("OneDnnGraphBackend: null external input");

        size_t id = tensorId++;
        auto lt = makeLT(id, held, arr, byteExtent);
        logicalTensors.emplace(id, lt);
        extToTensorId[extIdx] = id;
        staged.tensorIdToSlotMap.emplace_back(id, -(extIdx + 1));
        recordBoundLiveType(id, held, arr);
        return lt;
      };

      auto getSlotOutputTensor = [&](int slotIdx, NDArray* arr, dg::logical_tensor::data_type held,
                                     int64_t byteExtent) -> dg::logical_tensor {
        // A slot produced in this island is consumed as the tensor its
        // producer op wrote, so both ends of the edge are one description.
        auto edge = graphEdgeTensors.find(slotIdx);
        if (edge != graphEdgeTensors.end()) return edge->second;
        auto it = slotToTensorId.find(slotIdx);
        if (it != slotToTensorId.end()) return logicalTensors.at(it->second);

        size_t id = tensorId++;
        dg::logical_tensor lt = makeLT(id, held, arr, byteExtent);
        logicalTensors.emplace(id, lt);
        slotToTensorId[slotIdx] = id;
        staged.tensorIdToSlotMap.emplace_back(id, slotIdx);
        recordBoundLiveType(id, held, arr);
        return lt;
      };

      int opsAdded = 0;
      bool retrySplitIsland = false;
      // Map from dg::op ID → slot index, so we can recover which slots belong
      // to each partition after oneDNN partitions the graph.
      std::unordered_map<size_t, int> opIdToSlot;
      // Every Maximum/Minimum the lane emitted for this island, checked
      // against the partitions after get_partitions().
      std::vector<OneDnnKernelExprOrderedOp> islandOrderedOps;
      // The tensor views and host passes every slot of this island emitted (OneDnnBoundaryUnits.h), and the slot
      // each pass belongs to, scheduled with the island's partitions after get_partitions().
      OneDnnBoundaryUnits islandBoundary;
      std::vector<int> islandPassSlots;

      for (int s = island.first; s <= island.last; s++) {
        NativeSlot& slot = slots[s];

        {
          // Every mapped slot is the central dispatch classification admitted.
          // Its inputs are the exact-stride partition tensors; ids for every
          // tensor/op the lane mints come from the same global `tensorId`
          // counter, so they never collide with the rest of the partition.
          const auto& dispatch = slotDispatch.at(static_cast<size_t>(s - startSlot));
          // Operands are read at readTypeOf (above the island formation). A
          // dispatch whose operands do not match the wiring is refused.
          if (dispatch.slot.inputs.size() != static_cast<size_t>(slot.wiring.numInputs) ||
              dispatch.slot.outputs.size() != static_cast<size_t>(slot.wiring.numOutputs)) {
            recordSlotRejection(s, "central dispatch operands do not match the slot's wiring");
            return result;
          }
          const auto partReadsInput = [](const kernelspec::RowDispatch& part, int role, auto&& self) -> bool {
            if (!part.matmulParts.empty() || !part.matmulCombines.empty()) {
              for (const auto& nested : part.matmulParts)
                if (self(nested, role, self)) return true;
              for (const auto& combine : part.matmulCombines)
                if (combine.leftIsRealInput && combine.left == role) return true;
              return false;
            }
            const auto holds = [role](const std::vector<int>& roles) {
              return std::find(roles.begin(), roles.end(), role) != roles.end();
            };
            if (!part.partInputRoles.empty()) return holds(part.partInputRoles);
            if (part.kind == kernelspec::RowProgramKind::MATMUL) {
              const auto& a = part.matmulAddressing;
              return a.leftInput == role || holds(a.rightInputs) || holds(a.paramInputs);
            }
            if (!part.reduceOutputs.empty()) {
              for (const auto& r : part.reduceOutputs)
                if (holds(r.dataSrcs)) return true;
              return false;
            }
            return true;
          };
          const auto unreadControlInput = [&](int inputIdx) -> bool {
            if (!kernelspec::stagesAsMatmul(dispatch.kind) ||
                (dispatch.matmulParts.empty() && dispatch.matmulCombines.empty()))
              return false;
            const auto idx = static_cast<size_t>(inputIdx);
            if (idx >= dispatch.slot.inputs.size() || !dispatch.slot.inputs[idx].valuesKnown) return false;
            for (const auto& part : dispatch.matmulParts)
              if (partReadsInput(part, inputIdx, partReadsInput)) return false;
            for (const auto& combine : dispatch.matmulCombines)
              if (combine.leftIsRealInput && combine.left == inputIdx) return false;
            return true;
          };
          std::vector<dg::logical_tensor> laneInputs;
          bool resolvedAllOperands = true;
          for (int input = 0; input < slot.wiring.numInputs; ++input) {
            if (unreadControlInput(input)) {
              laneInputs.push_back(dg::logical_tensor());
              continue;
            }
            const int srcIdx = slot.wiring.inputSourceIndices[input];
            NDArray* arr = resolveWiringArray(srcIdx);
            if (arr == nullptr) {
              resolvedAllOperands = false;
              break;
            }
            const DataType readType = readTypeOf(dispatch.slot.inputs[static_cast<size_t>(input)], arr);
            const dg::logical_tensor::data_type held =
                oneDnnOperandHolding(dispatch, /*output=*/false, static_cast<size_t>(input), readType);
            const int64_t byteExtent = oneDnnHeldTrailingExtent(readType, held);
            dg::logical_tensor lt = srcIdx >= 0
                ? getSlotOutputTensor(srcIdx, (srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr, held,
                                      byteExtent)
                : getExternalInputTensor(-(srcIdx + 1), held, byteExtent);
            // One id is one description (finalize() refuses an id described two
            // ways). Island formation opens a new island at a slot that reads a
            // value the island holds at another type, so this refuses only a
            // slot that itself reads one value at two holdings.
            if (lt.get_data_type() != held) {
              recordSlotRejection(s, "input " + std::to_string(input) +
                                         " is already held at another type in this island (one tensor id, one type)");
              return result;
            }
            laneInputs.push_back(lt);
          }
          for (int output = 0; resolvedAllOperands && output < slot.wiring.numOutputs; ++output) {
            const int outputSlot = slot.wiring.outputSlotIndices[output];
            if (outputSlot < 0 || outputSlot >= totalOutputSlots || outputSlots[outputSlot] == nullptr)
              resolvedAllOperands = false;
          }
          if (!resolvedAllOperands) {
            DSP_DIAG(COMPILE, "OneDnnGraphBackend: slot %d op '%s' has no concrete input/output array", s,
                     slot.ident.opName.c_str());
            recordSlotRejection(s, "the lane has no concrete input/output array for the slot");
            return result;
          }
          // RUNTIME_STATE operands (RowDispatch.h section 2b) follow the slot inputs, as dispatchKernelOf lists
          // them: each is a variable-property partition input over this segment's own host bytes, restaged from
          // runtimeStateBytes before every execution (executeCompiledSegment), so the compiled partition reads the
          // value of each call and no runtime value is folded into it.
          struct PendingRuntime {
            size_t id;
            dg::logical_tensor lt;
            size_t state;
            std::vector<uint8_t> buf;
          };
          std::vector<PendingRuntime> pendingRuntime;
          if (!dispatch.runtimeState.empty()) {
            for (size_t state = 0; state < dispatch.runtimeState.size(); ++state) {
              const kernelspec::SlotOperand& operand = dispatch.runtimeState[state];
              const dg::logical_tensor::data_type held = mapDataType(operand.type);
              if (held == dg::logical_tensor::data_type::undef) {
                recordSlotRejection(s, "runtime-state operand " + std::to_string(state) + " holds " +
                                           DataTypeUtils::asString(operand.type) +
                                           ", which the oneDNN Graph API stores in no data type");
                return result;
              }
              const size_t id = tensorId++;
              const dg::logical_tensor::dims dims(operand.shape.begin(), operand.shape.end());
              const dg::logical_tensor::dims strides(operand.strides.begin(), operand.strides.end());
              const dg::logical_tensor lt(id, held, dims, strides);
              pendingRuntime.push_back(
                  {id, lt, state,
                   std::vector<uint8_t>(static_cast<size_t>(operand.elements()) *
                                            static_cast<size_t>(DataTypeUtils::sizeOfElement(operand.type)),
                                        0)});
              laneInputs.push_back(lt);
            }
          }

          const size_t idRangeStart = tensorId;
          std::vector<dg::op> laneEmittedOps;
          std::vector<OneDnnKernelExprConstant> laneConstants;
          std::vector<dg::logical_tensor> laneIntermediates;
          std::vector<std::string> laneFusionRules;
          OneDnnBoundaryUnits laneBoundary;
          std::vector<OneDnnKernelExprOrderedOp> slotOrderedOps;
          std::vector<dg::logical_tensor> laneResults = emitOneDnnDispatch(
              dispatch, laneInputs, tensorId, laneEmittedOps, laneConstants, laneIntermediates, slotOrderedOps,
              &laneFusionRules, laneBoundary);
          if (laneResults.size() != static_cast<size_t>(slot.wiring.numOutputs)) {
            recordSlotRejection(s, "central dispatch produced " + std::to_string(laneResults.size()) +
                                       " output(s) for a slot wired with " +
                                       std::to_string(slot.wiring.numOutputs));
            return result;
          }
          // If this slot accesses (via a boundary view or host pass) an earlier slot's output produced inside the
          // SAME island, end the island before this slot so the producer materializes its output buffer in a prior
          // island instead of fusing across the boundary view (swallowing the producer edge or reversing schedule order).
          if (s > island.first && !inIslandProducedSlot.empty() &&
              (!laneBoundary.views.empty() || !laneBoundary.passes.empty())) {
            std::unordered_map<size_t, size_t> slotViewSources;
            for (const OneDnnTensorView& view : laneBoundary.views)
              slotViewSources[view.view.get_id()] = view.sourceId;
            const auto rootOf = [&](size_t id) -> size_t {
              size_t cur = id;
              const size_t limit = staged.tensorAliases.size() + slotViewSources.size() + 1;
              for (size_t hops = 0; hops < limit; ++hops) {
                const auto sv = slotViewSources.find(cur);
                if (sv != slotViewSources.end()) {
                  cur = sv->second;
                  continue;
                }
                const auto iv = staged.tensorAliases.find(cur);
                if (iv != staged.tensorAliases.end()) {
                  cur = iv->second.sourceId;
                  continue;
                }
                break;
              }
              return cur;
            };
            int earliestProducer = INT_MAX;
            bool alreadyDirectlyConsumed = false;
            const auto noteBoundaryId = [&](size_t id) {
              const size_t root = rootOf(id);
              const auto prod = inIslandProducedSlot.find(root);
              if (prod == inIslandProducedSlot.end()) return;
              const int prodSlot = prod->second;
              if (prodSlot < island.first || prodSlot >= s) return;
              earliestProducer = std::min(earliestProducer, prodSlot);
              if (inIslandDirectConsumers.count(root) != 0) alreadyDirectlyConsumed = true;
            };
            for (const OneDnnTensorView& view : laneBoundary.views) noteBoundaryId(view.view.get_id());
            for (const OneDnnHostPass& pass : laneBoundary.passes) {
              for (const size_t id : pass.reads) noteBoundaryId(id);
              for (const size_t id : pass.writes) noteBoundaryId(id);
            }
            if (earliestProducer < s) {
              if (!alreadyDirectlyConsumed) {
                DSP_DIAG(COMPILE,
                         "OneDnnGraphBackend: slot %d op '%s' reads an in-island producer through a boundary view; "
                         "ending island at [%d-%d] so the producer materializes its buffer first",
                         s, slot.ident.opName.c_str(), island.first, s - 1);
                islands.insert(islands.begin() + static_cast<std::ptrdiff_t>(islandIdx + 1),
                               Island{s, island.last});
                island.last = s - 1;
                break;
              }
              DSP_DIAG(COMPILE,
                       "OneDnnGraphBackend: slot %d op '%s' views slot %d's output after another in-island slot read "
                       "it directly; splitting after slot %d",
                       s, slot.ident.opName.c_str(), earliestProducer, earliestProducer);
              islands.insert(islands.begin() + static_cast<std::ptrdiff_t>(islandIdx + 1),
                             {Island{island.first, earliestProducer}, Island{earliestProducer + 1, island.last}});
              retrySplitIsland = true;
              break;
            }
          }
          for (const auto& lt : laneInputs)
            if (inIslandProducedSlot.count(lt.get_id()) != 0) inIslandDirectConsumers.insert(lt.get_id());
          if (!pendingRuntime.empty()) {
            const size_t member = result.runtimeMembers.size() + staged.runtimeMembers.size();
            staged.runtimeMembers.push_back(CompiledSegment::RuntimeMember{s, dispatch});
            for (PendingRuntime& pr : pendingRuntime) {
              logicalTensors.emplace(pr.id, pr.lt);
              staged.runtimeOperands.emplace_back(pr.id, CompiledSegment::RuntimeOperand{member, pr.state});
              staged.runtimeBuffers.emplace_back(pr.id, std::move(pr.buf));
            }
          }
          islandOrderedOps.insert(islandOrderedOps.end(), slotOrderedOps.begin(), slotOrderedOps.end());
          // The vendor-fusion rules that fired on this slot's emission, each
          // reported as "RULE:count"; the segment reports their sum per rule.
          for (const std::string& rule : laneFusionRules) {
            const size_t colon = rule.rfind(':');
            if (colon == std::string::npos || colon + 1 >= rule.size())
              THROW_EXCEPTION("OneDnnGraphBackend: the lane reported a vendor-fusion rule with no count");
            staged.fusionRuleCounts[rule.substr(0, colon)] += static_cast<size_t>(std::stoull(rule.substr(colon + 1)));
          }
          // Every id the lane minted while emitting this slot (tensor ids
          // and op ids share one counter by this file's convention, see
          // globalTensorId above) belongs to slot s; register the whole
          // range so partition recovery (opIdToSlot, below) attributes any
          // of this slot's extra ops to the right slot.
          for (size_t id = idRangeStart; id < tensorId; ++id) opIdToSlot[id] = s;

          for (dg::op& builtOp : laneEmittedOps) {
            try {
              g.add_op(builtOp);
              opsAdded++;
            } catch (const dnnl::error& e) {
              safeSetErrorContext(1, e.message);
              DSP_DIAG(COMPILE, "OneDNN Graph: add_op failed for dispatch slot %d op '%s': %s", s,
                       slot.ident.opName.c_str(), e.message);
              recordSlotRejection(s, std::string("oneDNN Graph add_op refused a lane op: ") + e.message);
              return result;
            }
          }

          for (int output = 0; output < slot.wiring.numOutputs; ++output) {
            // An output the plan elided (ADR-0141): the lane handed back no tensor and no boundary exposes it.
            if (kernelspec::slotOutputElided(dispatch.slot, static_cast<size_t>(output))) continue;
            const dg::logical_tensor& produced = laneResults[static_cast<size_t>(output)];
            const int outputSlot = slot.wiring.outputSlotIndices[output];
            NDArray* arr = (outputSlot >= 0 && outputSlot < totalOutputSlots) ? outputSlots[outputSlot] : nullptr;
            // The lane builds its output tensor's id/dtype/shape but not the
            // real array's exact strides (it never sees an NDArray*); the
            // compiled partition binds a boundary tensor by id through
            // `logicalTensors` (see the partition-recovery loop below, which
            // looks up info.outputLTs from this same map), so rebuild the
            // exact layout here under the SAME id, mirroring
            // getSlotOutputTensor's own makeLT call.
            // The lane's produced type must be the type this output is held at
            // (its read type, or the equal-width carrier of a forwarded value
            // with no copy op of its own: oneDnnOperandHolding), or the array
            // could not be bound to it.
            const DataType outputReadType =
                arr == nullptr ? DataType::INHERIT : readTypeOf(dispatch.slot.outputs[static_cast<size_t>(output)], arr);
            const dg::logical_tensor::data_type held =
                arr == nullptr ? mapDataType(DataType::INHERIT)
                               : oneDnnOperandHolding(dispatch, /*output=*/true, static_cast<size_t>(output),
                                                      outputReadType);
            if (produced.get_data_type() != held) {
              recordSlotRejection(s, "output " + std::to_string(output) +
                                         " was produced at a type other than the one its array is held at");
              return result;
            }
            dg::logical_tensor exact = makeLT(produced.get_id(), produced.get_data_type(), arr,
                                              oneDnnHeldTrailingExtent(outputReadType, held));
            graphEdgeTensors.emplace(outputSlot, produced);
            inIslandProducedSlot[produced.get_id()] = s;
            logicalTensors.emplace(exact.get_id(), exact);
            slotToTensorId[outputSlot] = exact.get_id();
            staged.tensorIdToSlotMap.emplace_back(exact.get_id(), outputSlot);
            recordBoundLiveType(exact.get_id(), held, arr);
          }

          // Every slot, including CONVOLUTION/POOL program mappings, is
          // central emitted output and records central evidence.
          staged.evidenceDispatches.push_back(dispatch);

          // Register every constant this slot's lane invocation minted
          // (CONST_F/SCALAR_PARAM/NEG literals; see OneDnnKernelExprConstant
          // in OneDnnGraphKernelExprLane.h). The logical tensor must be
          // visible to the SAME `logicalTensors` map the partition-recovery
          // loop below consults (it rejects any input/output port id it
          // cannot find there); the literal value is owned by
          // `result.constantBuffers`, a plain map on the CompiledSegment
          // this buildGraph call returns, freed automatically when the
          // segment is destroyed/invalidated. A constant's id is
          // deliberately absent from `result.tensorIdToSlotMap`: it is
          // neither a real output slot nor an external input, and
          // executeSegment's validation/execute paths check
          // `constantBuffers` before falling through to that map.
          for (OneDnnKernelExprConstant& constant : laneConstants) {
            const dg::logical_tensor& mintedLt = constant.value;
            logicalTensors.emplace(mintedLt.get_id(), mintedLt);
            staged.constantBuffers.emplace_back(mintedLt.get_id(), constant.data);
          }

          // Register every intermediate logical tensor this slot's lane
          // invocation minted (OneDnnExprLane::intermediates in
          // OneDnnGraphKernelExprLane.cpp -- every id freshLike mints,
          // including ones that never cross a partition boundary). The
          // lane has no way to know, at emission time, which of its ids a
          // partition boundary will end up exposing (that is only known
          // after get_partitions() runs, below), so the backend must make
          // every one of them resolvable through `logicalTensors` and own
          // real scratch memory for it (CompiledSegment::intermediateBuffers)
          // -- see OneDnnGraphBackend.h's comment on that member for the
          // ownership/lifetime contract. One id in this list is always the
          // slot's own final output value (every freshLike call is
          // recorded unconditionally, including the one that produced the
          // value returned in laneResults): that id is already registered
          // above with the real framework output buffer, under
          // result.tensorIdToSlotMap, so it must be skipped here rather
          // than shadowed with an unused scratch allocation.
          for (const dg::logical_tensor& mintedLt : laneIntermediates) {
            const size_t mintedId = mintedLt.get_id();
            const bool mappedAsSlot = std::any_of(
                staged.tensorIdToSlotMap.begin(), staged.tensorIdToSlotMap.end(),
                [mintedId](const std::pair<size_t, int>& kv) { return kv.first == mintedId; });
            if (mappedAsSlot || result.tensorIdToSlotMap.find(mintedId) != result.tensorIdToSlotMap.end()) {
              continue;
            }
            logicalTensors.emplace(mintedId, mintedLt);
            const dg::logical_tensor::dims dims = mintedLt.get_dims();
            size_t elements = 1;
            for (int64_t d : dims) elements *= static_cast<size_t>(d);
            staged.intermediateBuffers.emplace_back(mintedId, std::vector<float>(elements, 0.0f));
          }

          // Every tensor view this slot emitted is described over its source's registered descriptor (a slot
          // array's exact strides, which the lane never sees), under the view's own id, and binds the source's
          // storage at execute time (CompiledSegment::tensorAliases). Every source is registered above: a slot
          // input or output, a constant or an intermediate.
          for (OneDnnTensorView& view : laneBoundary.views) {
            const auto source = logicalTensors.find(view.sourceId);
            if (source == logicalTensors.end())
              THROW_EXCEPTION("OneDnnGraphBackend: a lane tensor view over a tensor this build never registered");
            const dg::logical_tensor exact = oneDnnExactView(view.view, source->second);
            logicalTensors.emplace(exact.get_id(), exact);
            staged.tensorAliases[exact.get_id()] = {view.sourceId, source->second};
            // A view of a view binds the storage at its chain's end (oneDnnAliasRoot). That end must be storage this
            // segment binds; a chain that ends elsewhere is refused here, at compile time, never at execution.
            std::vector<size_t> chain;
            const size_t root = oneDnnAliasRoot(staged.tensorAliases, exact.get_id(), &chain);
            if (!stagedContainsStorageRoot(root))
              THROW_EXCEPTION(("OneDnnGraphBackend: the lane tensor-view chain " + oneDnnAliasChainText(chain) +
                               " ends at a tensor that is no slot array, constant, intermediate or runtime-state "
                               "buffer of this segment")
                                  .c_str());
            view.view = exact;
            islandBoundary.views.push_back(std::move(view));
          }
          for (OneDnnHostPass& pass : laneBoundary.passes) {
            islandBoundary.passes.push_back(std::move(pass));
            islandPassSlots.push_back(s);
          }

          DSP_DIAG(COMPILE, "  slot %d op '%s' generated by OneDnnGraphKernelExprLane, %d extra op(s), "
                   "%d constant(s), %d intermediate(s)",
                   s, slot.ident.opName.c_str(), static_cast<int>(laneEmittedOps.size()),
                   static_cast<int>(laneConstants.size()), static_cast<int>(laneIntermediates.size()));

          CompilationAuditEntry laneAuditEntry;
          laneAuditEntry.slotIndex = s;
          laneAuditEntry.opName = slot.ident.opName;
          laneAuditEntry.wasCompiled = true;
          staged.compilationAudit.push_back(std::move(laneAuditEntry));
        }
      }

      if (retrySplitIsland) continue;
      if (opsAdded < 1) continue;  // Empty island — shouldn't happen

      for (const auto& kv : staged.tensorIdToSlotMap) result.tensorIdToSlotMap[kv.first] = kv.second;
      for (const auto& kv : staged.tensorIdBoundLiveType) result.tensorIdBoundLiveType[kv.first] = kv.second;
      for (auto& m : staged.runtimeMembers) result.runtimeMembers.push_back(std::move(m));
      for (const auto& kv : staged.runtimeOperands) result.runtimeOperands[kv.first] = kv.second;
      for (auto& kv : staged.runtimeBuffers) result.runtimeBuffers[kv.first] = std::move(kv.second);
      for (auto& d : staged.evidenceDispatches) {
        result.evidence->dispatches.push_back(d);
        kernelspec::recordCentralLaneEvidence(kernelspec::kEngineOneDnnGraph, d,
                                              kernelspec::CentralLaneEvidenceStage::GENERATED);
      }
      for (const auto& kv : staged.constantBuffers) result.constantBuffers[kv.first] = kv.second;
      for (auto& kv : staged.intermediateBuffers) result.intermediateBuffers[kv.first] = std::move(kv.second);
      for (auto& kv : staged.tensorAliases) result.tensorAliases[kv.first] = std::move(kv.second);
      for (auto& a : staged.compilationAudit) result.compilationAudit.push_back(std::move(a));
      for (const auto& kv : staged.fusionRuleCounts) fusionRuleCounts[kv.first] += kv.second;

      g.finalize();

      auto partitions = g.get_partitions();
      DSP_DIAG(COMPILE, "OneDnnGraphBackend: OneDNN island [%d-%d] → %d partitions (%d ops)",
               island.first, island.last, static_cast<int>(partitions.size()), opsAdded);
      // Each partition's ops and ports by id. With the lane's "emitted op" lines, which carry each op's kind and each
      // tensor's dtype under the same ids, this names which ops a partition fused. Diagnostics only.
      if (DSP_DIAG_ENABLED(COMPILE)) {
        const auto idList = [](const std::vector<size_t>& ids) {
          std::string list;
          for (const size_t id : ids) list += (list.empty() ? "" : ",") + std::to_string(id);
          return list;
        };
        const auto portIds = [](const std::vector<dg::logical_tensor>& ports) {
          std::vector<size_t> ids;
          for (const dg::logical_tensor& port : ports) ids.push_back(port.get_id());
          return ids;
        };
        for (size_t p = 0; p < partitions.size(); ++p)
          DSP_DIAG(COMPILE, "OneDnnGraphBackend: island [%d-%d] partition %zu %s ops=[%s] in=[%s] out=[%s]",
                   island.first, island.last, p, partitions[p].is_supported() ? "supported" : "UNSUPPORTED",
                   idList(partitions[p].get_ops()).c_str(), idList(portIds(partitions[p].get_input_ports())).c_str(),
                   idList(portIds(partitions[p].get_output_ports())).c_str());
      }
      if (partitions.empty()) {
        // Every op added to a finalized graph belongs to some partition, so an
        // island with ops and no partitions would leave its slots unexecuted.
        DSP_DIAG(COMPILE, "OneDnnGraphBackend: no partitions for island [%d-%d]", island.first, island.last);
        recordSlotRejection(island.first, "oneDNN Graph returned no partitions for island [" +
                                          std::to_string(island.first) + "-" + std::to_string(island.last) + "] of " +
                                          std::to_string(opsAdded) + " op(s)");
        return result;
      }

      // Every emitted Maximum/Minimum is an ordered pick (FusionHazards.h), exact in every partition the
      // library can form: the lane reads a second operand whose fused binding would be inexact through a
      // view (emitOrderedSelect), so that operand is a partition input no producer fuses into.

      // Every catalog-admitted operation must be accepted by oneDNN. An
      // unsupported partition means the catalog claim is wrong for this concrete
      // contract, so fail lowering before execution begins. The admitted
      // attempt is terminal, not permission to choose a different backend.

      struct PartitionSlotInfo {
        int minSlot, maxSlot;
        int partitionIdx;  // into partitions vector
        bool supported;
        // For supported partitions:
        std::vector<dg::logical_tensor> inputLTs, outputLTs;
      };
      std::vector<PartitionSlotInfo> partInfos;

      int supportedCount = 0;
      for (size_t partIdx = 0; partIdx < partitions.size(); partIdx++) {
        auto& partition = partitions[partIdx];
        PartitionSlotInfo info;
        info.supported = partition.is_supported();
        info.partitionIdx = -1;

        // Determine which slots this partition covers
        auto opIds = partition.get_ops();
        info.minSlot = INT_MAX;
        info.maxSlot = INT_MIN;
        for (auto opId : opIds) {
          auto slotIt = opIdToSlot.find(opId);
          if (slotIt != opIdToSlot.end()) {
            info.minSlot = std::min(info.minSlot, slotIt->second);
            info.maxSlot = std::max(info.maxSlot, slotIt->second);
          }
        }
        DSP_DIAG(COMPILE, "  partition[%d] supported=%d numOps=%d opIds=[%s] minSlot=%d maxSlot=%d",
                 static_cast<int>(partIdx), info.supported ? 1 : 0,
                 static_cast<int>(opIds.size()),
                 opIds.empty() ? "" : std::to_string(opIds[0]).c_str(),
                 info.minSlot, info.maxSlot);
        if (info.minSlot == INT_MAX) {
          DSP_DIAG(COMPILE, "  partition[%d] rejected: no slot mapping for any opId", static_cast<int>(partIdx));
          recordSlotRejection(island.first, "oneDNN Graph partition " + std::to_string(partIdx) + " of island [" +
                                            std::to_string(island.first) + "-" + std::to_string(island.last) +
                                            "] holds no op this build emitted");
          return result;
        }

        if (!info.supported) {
          DSP_DIAG(COMPILE,
                   "OneDnnGraphBackend: catalog-admitted island [%d-%d] produced "
                   "unsupported partition [%d-%d]",
                   island.first, island.last, info.minSlot, info.maxSlot);
          std::string opKinds;
          for (size_t opId : opIds) {
            const auto owner = opIdToSlot.find(opId);
            if (!opKinds.empty()) opKinds += ", ";
            opKinds += owner == opIdToSlot.end() ? std::string("?")
                                                 : "slot " + std::to_string(owner->second) + " '" +
                                                       slots[owner->second].ident.opName + "'";
          }
          recordSlotRejection(info.minSlot, "oneDNN Graph has no kernel for the partition over slots [" +
                                                std::to_string(info.minSlot) + "-" + std::to_string(info.maxSlot) +
                                                "] (ops: " + opKinds + ")");
          return result;
        }
        supportedCount++;
          auto inPorts = partition.get_input_ports();
          auto outPorts = partition.get_output_ports();
          // A port id missing from `logicalTensors` must fail closed, not
          // silently compile with a short input/output list: every id this
          // buildGraph call can ever produce (external inputs, slot
          // outputs, lane constants, lane intermediates) is registered into
          // this map before get_partitions() runs above, so a miss here
          // means some id-minting path failed to register what it minted
          // (e.g. a lane intermediate the backend never wired through) --
          // compiling the partition anyway would silently bind a wrong or
          // missing tensor at a later port index.
          for (auto& lt : inPorts) {
            auto it = logicalTensors.find(lt.get_id());
            if (it != logicalTensors.end()) {
              info.inputLTs.push_back(it->second);
            } else {
              DSP_DIAG(COMPILE,
                       "OneDnnGraphBackend: island [%d-%d] partition input port id=%zu "
                       "has no registered logical tensor (lane intermediate never "
                       "registered?) -- failing closed instead of compiling with a "
                       "short input list",
                       island.first, island.last, lt.get_id());
              recordSlotRejection(info.minSlot, "partition input port tensor " + std::to_string(lt.get_id()) +
                                                    " was never registered by this build");
              return result;
            }
          }
          for (auto& lt : outPorts) {
            auto it = logicalTensors.find(lt.get_id());
            if (it != logicalTensors.end()) {
              info.outputLTs.push_back(it->second);
            } else {
              DSP_DIAG(COMPILE,
                       "OneDnnGraphBackend: island [%d-%d] partition output port id=%zu "
                       "has no registered logical tensor (lane intermediate never "
                       "registered?) -- failing closed instead of compiling with "
                       "outputs=[]",
                       island.first, island.last, lt.get_id());
              recordSlotRejection(info.minSlot, "partition output port tensor " + std::to_string(lt.get_id()) +
                                                    " was never registered by this build");
              return result;
            }
          }

          try {
            CompiledSegment::PartitionEntry entry;
            entry.compiledPartition = partition.compile(info.inputLTs, info.outputLTs, engine_);
            entry.startSlot = info.minSlot;
            entry.endSlot = info.maxSlot;
            for (auto& lt : info.inputLTs) entry.inputTensorIds.push_back(lt.get_id());
            for (auto& lt : info.outputLTs) entry.outputTensorIds.push_back(lt.get_id());
            info.partitionIdx = static_cast<int>(result.partitions.size());
            result.partitions.push_back(std::move(entry));
          } catch (const dnnl::error& e) {
            // dnnl::error carries the real dnnl_status_t the generic
            // std::exception catch below discards -- e.what() only returns
            // e.message (dnnl_common.hpp's error::what() is `return
            // message;`), never the numeric status, so without this catch
            // the actual reason `compile()` rejected the partition (e.g.
            // dnnl_invalid_graph_op vs dnnl_invalid_shape vs
            // dnnl_unimplemented) never reaches the log. Logical-tensor
            // dumps are included here too since the ones already logged at
            // add_op time (above) are per-op, not per-partition -- a
            // partition can merge several ops, and compile()'s own
            // inputLTs/outputLTs (post get_input_ports/get_output_ports)
            // are the actual tensors it rejected.
            auto dumpLTs = [](const std::vector<dg::logical_tensor>& lts) {
              std::string out;
              for (auto& lt : lts) {
                auto dims = lt.get_dims();
                out += " id=" + std::to_string(lt.get_id()) +
                       " dtype=" + std::to_string(static_cast<int>(lt.get_data_type())) +
                       " shape=[";
                for (size_t d = 0; d < dims.size(); d++) {
                  if (d > 0) out += ",";
                  out += std::to_string(dims[d]);
                }
                out += "];";
              }
              return out;
            };
            safeSetErrorContext(1, e.message);
            DSP_DIAG(COMPILE,
                     "OneDnnGraphBackend: island [%d-%d] partition [%d-%d] compile failed: "
                     "dnnl_status=%d (%s) message=%s inputs=[%s] outputs=[%s]",
                     island.first, island.last, info.minSlot, info.maxSlot,
                     static_cast<int>(e.status), dnnl_status2str(e.status), e.message,
                     dumpLTs(info.inputLTs).c_str(), dumpLTs(info.outputLTs).c_str());
            recordSlotRejection(info.minSlot, "oneDNN Graph refused to compile the partition over slots [" +
                                                  std::to_string(info.minSlot) + "-" +
                                                  std::to_string(info.maxSlot) + "]: " +
                                                  dnnl_status2str(e.status) + ": " + e.message +
                                                  "; inputs" + dumpLTs(info.inputLTs) + " outputs" +
                                                  dumpLTs(info.outputLTs));
            return result;
          }
          // No catch(std::exception) fallback here: partition.compile() only
          // ever refuses via dnnl::error (caught above); a plain std::exception
          // reaching this scope would be our own bug and must propagate.

        partInfos.push_back(std::move(info));
      }

      // Order partitions by their port tensors, not by slot: oneDNN fuses
      // across slots, so a partition spanning slots [0-1] can read what a
      // partition over slot 1 alone produces (biasadd's channel reshape) and
      // still have the lower minSlot.
      std::vector<ScheduledUnit> units(partInfos.size());
      for (size_t p = 0; p < partInfos.size(); ++p) {
        units[p].minSlot = partInfos[p].minSlot;
        units[p].maxSlot = partInfos[p].maxSlot;
        for (const auto& lt : partInfos[p].inputLTs) units[p].consumes.push_back(lt.get_id());
        for (const auto& lt : partInfos[p].outputLTs) units[p].produces.push_back(lt.get_id());
      }
      // The island's host passes are units of the same schedule, and a view counts as the tensor under it
      // (oneDnnBoundaryUnitSchedule, the rule the emission probe admitted the rows with).
      std::vector<int> partitionOrder;
      const std::string unordered =
          scheduleUnits(oneDnnBoundaryUnitSchedule(std::move(units), islandBoundary, islandPassSlots), partitionOrder);
      if (!unordered.empty()) {
        recordSlotRejection(island.first, "oneDNN Graph island [" + std::to_string(island.first) + "-" +
                                          std::to_string(island.last) + "] has no partition order: " + unordered);
        return result;
      }

      // Append this island's partitions to the segment's schedule, in the
      // port-dependency order scheduleUnits chose.
      for (int p : partitionOrder) {
        if (static_cast<size_t>(p) >= partInfos.size()) {
          // A host pass: its tensors' compiled descriptors (views carry their exact form, registered above).
          OneDnnHostPass& pass = islandBoundary.passes.at(static_cast<size_t>(p) - partInfos.size());
          CompiledSegment::HostPassEntry entry;
          for (const size_t id : pass.reads) entry.readTensors.push_back(logicalTensors.at(id));
          for (const size_t id : pass.writes) entry.writeTensors.push_back(logicalTensors.at(id));
          entry.pass = std::move(pass);
          result.schedule.push_back({/*hostPass=*/true, result.hostPasses.size()});
          result.hostPasses.push_back(std::move(entry));
          continue;
        }
        const auto& info = partInfos[static_cast<size_t>(p)];
        if (!info.supported || info.partitionIdx < 0) {
          recordSlotRejection(info.minSlot, "oneDNN Graph partition over slots [" + std::to_string(info.minSlot) +
                                                "-" + std::to_string(info.maxSlot) + "] was not compiled");
          return result;
        }
        result.partitionSchedule.push_back(static_cast<size_t>(info.partitionIdx));
        result.schedule.push_back({/*hostPass=*/false, static_cast<size_t>(info.partitionIdx)});
      }
      DSP_DIAG(COMPILE, "OneDnnGraphBackend: island [%d-%d] compiled %d partitions",
               island.first, island.last, supportedCount);

    } catch (const dnnl::error& e) {
      // Only oneDNN's own refusal (dnnl::error from graph construction,
      // finalize, get_partitions) declines the island; libnd4j THROWs and
      // .at() misses are invariant violations and propagate.
      safeSetErrorContext(1, e.message);
      DSP_DIAG(COMPILE,
               "OneDnnGraphBackend: island [%d-%d] build failed: dnnl_status=%d (%s) message=%s",
               island.first, island.last, static_cast<int>(e.status), dnnl_status2str(e.status), e.message);
      recordSlotRejection(island.first, "oneDNN Graph refused island [" + std::to_string(island.first) + "-" +
                                            std::to_string(island.last) + "]: " + dnnl_status2str(e.status) + ": " +
                                            e.message);
      return result;
    }
  }

  // Reaching this line means every island across [startSlot, endSlot]
  // already succeeded -- every failure path above returns `result` early
  // with `valid` left false. `partitionSchedule` is populated by every
  // compiled partition, so its non-emptiness is the validity signal: a
  // segment that compiled no partition covers none of its slots.
  if (result.partitionSchedule.empty()) {
    recordSlotRejection(startSlot, "oneDNN Graph compiled no partition for segment [" + std::to_string(startSlot) +
                                       "-" + std::to_string(endSlot) + "]");
    return result;
  }
  for (const auto& rule : fusionRuleCounts) result.fusionRules.push_back(rule.first + ":" + std::to_string(rule.second));
  result.valid = true;
  DSP_DIAG(COMPILE, "OneDnnGraphBackend: segment [%d-%d] compiled: %d partitions, %d islands, valid=true",
           startSlot, endSlot, static_cast<int>(result.partitions.size()), static_cast<int>(islands.size()));

  return result;
}

// ─── Compile segment ────────────────────────────────────────────────────────

bool OneDnnGraphBackend::compileSegment(
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    LongType shapeKey,
    int totalSlots,
    int* requestedOutputSlotIndices,
    int numRequestedOutputs) {

  seg.compilationAudit.clear();
  lastCompilationAudit_.clear();
  if (seg.compiledGraphBackendArtifactOwner == this &&
      seg.compiledGraphBackendArtifactShapeKey == shapeKey &&
      seg.compiledGraphBackendArtifact) {
    auto existing = std::static_pointer_cast<CompiledSegment>(
        seg.compiledGraphBackendArtifact);
    std::lock_guard<std::mutex> executionLock(*existing->executionMtx);
    if (existing->valid) {
      lastCompilationAudit_.set(existing->compilationAudit);
      existing->evidence->publish(kernelspec::CentralLaneEvidenceStage::CACHE_REUSED);
      kernelspec::witnessDelegatedSegmentLookup(kernelspec::kEngineOneDnnGraph, &seg, seg.def.startSlot,
                                                seg.def.endSlot, shapeKey, true);
      return true;
    }
  }

  // ADR-0194 phase-4 witness (ArtifactCacheWitness.h, onednn_graph): the segment's own compiled graph missed.
  kernelspec::witnessDelegatedSegmentLookup(kernelspec::kEngineOneDnnGraph, &seg, seg.def.startSlot, seg.def.endSlot,
                                            shapeKey, false);

  // Exactly one build after admission: a failed emitted island is terminal,
  // never retried and never replaced by another way of running its slots.
  // shared_ptr is the framework's artifact contract, not a lane choice:
  // GraphSegment::setCompiledGraphBackendArtifact owns the artifact as a
  // shared_ptr<void>, and compiledArtifacts_ observes it weakly for
  // invalidateCache. Everything inside CompiledSegment is held by value or
  // by raw pointer.
  auto compiled = std::make_shared<CompiledSegment>(
      buildGraph(slots, seg.def.startSlot, seg.def.endSlot,
                 externalInputs, numExternalInputs, outputSlots, totalOutputSlots));
  compiled->shapeKey = shapeKey;
  if (!compiled->valid) {
    for (auto& entry : compiled->compilationAudit) {
      entry.wasCompiled = false;
      entry.isNativeHandled = false;
    }
  }

  lastCompilationAudit_.set(compiled->compilationAudit);

  if (compiled->valid) {
    static std::atomic<uint64_t> nextArtifact{1};
    compiled->evidence->identity = "onednn.graph/" + std::to_string(shapeKey) + "/" +
        std::to_string(nextArtifact.fetch_add(1));
    compiled->evidence->publish(kernelspec::CentralLaneEvidenceStage::COMPILED);
    std::string fusionRules;
    for (const std::string& rule : compiled->fusionRules) {
      if (!fusionRules.empty()) fusionRules += ",";
      fusionRules += rule;
    }
    DSP_DIAG(COMPILE, "OneDnnGraphBackend::compileSegment [%d-%d]: SUCCESS partitions=%d fusionRules=[%s]",
             seg.def.startSlot, seg.def.endSlot, (int)compiled->partitions.size(), fusionRules.c_str());
    compiledArtifacts_.publish(compiled);
    seg.compilationAudit = compiled->compilationAudit;
    size_t ownedBytes = compiled->constantBuffers.size() * sizeof(float);
    for (const auto& kv : compiled->intermediateBuffers) {
      ownedBytes += kv.second.capacity() * sizeof(float);
    }
    for (const auto& kv : compiled->runtimeBuffers) {
      ownedBytes += kv.second.capacity();
    }
    seg.setCompiledGraphBackendArtifact(this, shapeKey, compiled, ownedBytes);
    return true;
  }

  // clearCompiledGraphBackendArtifact() also clears seg.compilationAudit, so
  // publish the failed build's audit only after discarding the artifact.
  seg.clearCompiledGraphBackendArtifact();
  seg.compilationAudit = compiled->compilationAudit;
  std::string reason = "OneDnnGraphBackend: admitted partition build failed";
  for (const auto& entry : compiled->compilationAudit) {
    if (!entry.reason.empty()) reason += "; slot " + std::to_string(entry.slotIndex) + ": " + entry.reason;
  }
  DSP_DIAG(COMPILE, "%s", reason.c_str());
  throw std::runtime_error(reason);
}

// ─── Compilation audit ──────────────────────────────────────────────────────

std::vector<CompilationAuditEntry> OneDnnGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_.get();
}

// ─── Execute segment ────────────────────────────────────────────────────────

Status OneDnnGraphBackend::executeSegment(
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    void* stream) {
  // The compiled partitions bind arrays by tensor id and execute on the
  // thread's own oneDNN stream (onednnUtils::threadStream): no caller stream
  // handle is read here. The slots supply runtime members' live IArgs, tArgs
  // and plan generators (executeCompiledSegment).
  (void)stream;
  // A compiled partition binds fixed extents, so a data-dependent output extent
  // (ADR-0144) is never on this lane's op list and the plan never admits such a
  // range here (supportsDataDependentExtents is false). A segment that carries
  // one anyway fails closed: the failure names the segment and carries
  // KERNEL_FAILURE, never BAD_GRAPH, because the resolver must not retry
  // another backend after a refusal this late.
  if (seg.def.rangeHasDataDependentExtent) {
    const std::string message =
        "rangeHasDataDependentExtent segment reached a oneDNN Graph lane that sizes no data-dependent extent "
        "(ADR-0144) [oneDNN Graph segment " +
        std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot) +
        ", status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  }
  return executeCompiledSegment(seg, slots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
}

Status OneDnnGraphBackend::executeCompiledSegment(
    GraphSegment& seg, NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots) {

  auto fail = [&](const std::string& reason) {
    const std::string message =
        reason + " [oneDNN Graph segment " +
        std::to_string(seg.def.startSlot) + "-" +
        std::to_string(seg.def.endSlot) +
        ", status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  };

  if (seg.compiledGraphBackendArtifactOwner != this ||
      !seg.compiledGraphBackendArtifact) {
    DSP_DIAG(EXECUTE,
             "OneDnnGraphBackend::executeSegment [%d-%d]: no owned artifact",
             seg.def.startSlot, seg.def.endSlot);
    return fail("oneDNN Graph execution has no segment-owned compiled artifact");
  }
  auto compiledHandle = std::static_pointer_cast<CompiledSegment>(
      seg.compiledGraphBackendArtifact);
  std::lock_guard<std::mutex> executionLock(*compiledHandle->executionMtx);
  CompiledSegment* compiled = compiledHandle.get();
  // This validity check is keyed on shapeKey ONLY -- never on operand
  // addresses -- because every operand is re-resolved and re-bound from the
  // live NDArray/externalInputs/outputSlots arrays on each executeSegment()
  // call below, not cached inside CompiledSegment. Any future cross-execution
  // pointer/handle cache added here must gate on
  // seg.exec.needsArgRefresh() (GraphSegmentExec, NativeDynamicShapePlan.h
  // ~1426-1486) rather than inventing a parallel staleness flag.
  if (!compiled->valid || compiled->shapeKey != seg.def.shapeKeyState.compiledShapeKey ||
      seg.compiledGraphBackendArtifactShapeKey != compiled->shapeKey) {
    DSP_DIAG(EXECUTE,
             "OneDnnGraphBackend::executeSegment [%d-%d]: stale artifact "
             "artifactKey=0x%llx compiledKey=0x%llx",
             seg.def.startSlot, seg.def.endSlot,
             (long long)compiled->shapeKey,
             (long long)seg.def.shapeKeyState.compiledShapeKey);
    return fail(
        "oneDNN Graph compiled artifact is invalid or stale: artifactShapeKey=" +
        std::to_string(compiled->shapeKey) + ", planShapeKey=" +
        std::to_string(seg.def.shapeKeyState.compiledShapeKey) +
        ", ownedShapeKey=" +
        std::to_string(seg.compiledGraphBackendArtifactShapeKey));
  }

  auto& strm = getThreadStream();

  // This execution's RUNTIME_STATE bytes (RowDispatch.h section 2b), through the shared staging policy
  // (RuntimeStateStaging.h): live IArgs and tArgs, and a staged copy of each plan generator a member draws from,
  // advanced in member order. The staged copies are published only after every partition ran (staging.commit()).
  kernelspec::RuntimeStateStaging staging;
  for (size_t m = 0; m < compiled->runtimeMembers.size(); ++m) {
    const CompiledSegment::RuntimeMember& member = compiled->runtimeMembers[m];
    if (slots == nullptr) return fail("oneDNN Graph segment reads RUNTIME_STATE operands and the execution supplies no slots");
    const NativeSlot& slot = slots[member.slot];
    if (kernelspec::runtimeStateMemberNeedsGenerator(member.dispatch) && slot.runtimeRandomGenerator == nullptr)
      return fail("slot " + std::to_string(member.slot) + ": a GENERATOR operand has no live plan generator");
    const std::vector<std::vector<uint8_t>> operandBytes =
        staging.bind(member.dispatch, slot.runtimeRandomGenerator, slot.args.runtimeIArgs(), slot.args.runtimeTArgs());
    for (auto& entry : compiled->runtimeOperands) {
      if (entry.second.member != m) continue;
      std::vector<uint8_t>& buffer = compiled->runtimeBuffers.at(entry.first);
      const std::vector<uint8_t>& bytes = operandBytes.at(entry.second.state);
      if (bytes.size() != buffer.size())
        return fail("slot " + std::to_string(member.slot) + ": runtime-state operand " +
                    std::to_string(entry.second.state) + " holds " + std::to_string(bytes.size()) +
                    " bytes; its partition input takes " + std::to_string(buffer.size()));
      std::copy(bytes.begin(), bytes.end(), buffer.begin());
    }
  }
  // A RUNTIME_STATE tensor id (CompiledSegment::runtimeBuffers) is the segment's own read-only storage, restaged
  // above; it is never a slot, a constant or an intermediate.
  auto runtimeBuffer = [&](size_t tensorId) -> void* {
    auto it = compiled->runtimeBuffers.find(tensorId);
    return it == compiled->runtimeBuffers.end() ? nullptr : static_cast<void*>(it->second.data());
  };

  // Helper: resolve NDArray from slot index. Same shared resolution as
  // resolveWiringArray above (planSourceArray, GraphBackendCommon.h).
  auto resolveArray = [&](int slotIdx) -> NDArray* {
    return planSourceArray(slotIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  };

  auto matchesCompiledDescriptor = [&](NDArray* array,
                                       const dg::logical_tensor& tensor) {
    if (array == nullptr) return false;
    // A tensor buildGraph held at a type other than its array's own (a storage
    // view's read type, or a forwarded INT32 carried as f32 bits:
    // oneDnnOperandHolding) binds exactly the array dtype it was built over;
    // every other tensor binds the array its own dtype maps to.
    const auto bound = compiled->tensorIdBoundLiveType.find(tensor.get_id());
    if (bound != compiled->tensorIdBoundLiveType.end()
            ? array->dataType() != bound->second
            : mapDataType(array->dataType()) != tensor.get_data_type()) {
      return false;
    }
    // A tensor held as its array's bytes (oneDnnHeldTrailingExtent) carries a trailing byte axis and byte strides.
    const int64_t byteExtent = oneDnnHeldTrailingExtent(array->dataType(), tensor.get_data_type());
    const int64_t strideScale = byteExtent > 1 ? byteExtent : 1;
    const size_t heldRank = static_cast<size_t>(array->rankOf()) + (byteExtent > 1 ? 1 : 0);
    const auto dimensions = tensor.get_dims();
    if (dimensions.size() != heldRank) return false;
    const auto strides = tensor.get_strides();
    if (!strides.empty() && strides.size() != dimensions.size()) return false;
    for (int dimension = 0; dimension < array->rankOf(); ++dimension) {
      if (dimensions[static_cast<size_t>(dimension)] != array->sizeAt(dimension)) {
        return false;
      }
      if (!strides.empty() &&
          strides[static_cast<size_t>(dimension)] != array->strideAt(dimension) * strideScale) {
        return false;
      }
    }
    if (byteExtent > 1 && (dimensions.back() != byteExtent || (!strides.empty() && strides.back() != 1))) return false;
    return true;
  };

  // A OneDnnGraphKernelExprLane constant tensor id (CONST_F/SCALAR_PARAM/NEG's
  // minted `property_type::constant` partition input; see
  // CompiledSegment::constantBuffers and OneDnnKernelExprConstant in
  // OneDnnGraphKernelExprLane.h) has no framework-array slot mapping in
  // tensorIdToSlotMap and needs no descriptor match: its host buffer is
  // this fixed FLOAT32 literal, owned by the compiled segment itself for as
  // long as the segment lives.
  auto constantBuffer = [&](size_t tensorId) -> float* {
    auto it = compiled->constantBuffers.find(tensorId);
    return it == compiled->constantBuffers.end() ? nullptr : &it->second;
  };

  // A OneDnnGraphKernelExprLane intermediate tensor id (a value `freshLike`
  // minted that ended up a partition boundary port -- see
  // CompiledSegment::intermediateBuffers in OneDnnGraphBackend.h) has no
  // framework-array slot mapping either: its host buffer is this segment's
  // own owned scratch allocation, sized once at compile time to the
  // minted logical tensor's element count and live for as long as the
  // segment lives. Mirrors constantBuffer immediately above; checked
  // wherever that is, since an id is never both a constant and an
  // intermediate.
  auto intermediateBuffer = [&](size_t tensorId) -> float* {
    auto it = compiled->intermediateBuffers.find(tensorId);
    if (it == compiled->intermediateBuffers.end()) return nullptr;
    static float kEmptyIntermediateScratch = 0.0f;
    return it->second.empty() ? &kEmptyIntermediateScratch : it->second.data();
  };

  // A lane tensor view (CompiledSegment::tensorAliases) binds the storage at the end of its view chain
  // (oneDnnAliasRoot); every other id is its own storage. `writable` refuses a constant: a partition output or a
  // host-pass write never targets one.
  auto storageIdOf = [&](size_t tensorId) -> size_t { return oneDnnAliasRoot(compiled->tensorAliases, tensorId); };
  // The descriptor a view's live root array is checked against: the root as buildGraph registered it, which the last
  // hop of its chain holds (`chain` from oneDnnAliasRoot). A tensor that is no view is checked against its own.
  auto rootDescriptor = [&](const std::vector<size_t>& chain,
                            const dg::logical_tensor& compiledTensor) -> const dg::logical_tensor& {
    return chain.size() < 2 ? compiledTensor : compiled->tensorAliases.at(chain[chain.size() - 2]).source;
  };
  auto bindsStorage = [&](size_t tensorId, bool writable) -> bool {
    const size_t storageId = storageIdOf(tensorId);
    return (!writable && compiled->constantBuffers.find(storageId) != compiled->constantBuffers.end()) ||
           (!writable && compiled->runtimeBuffers.find(storageId) != compiled->runtimeBuffers.end()) ||
           compiled->intermediateBuffers.find(storageId) != compiled->intermediateBuffers.end() ||
           compiled->tensorIdToSlotMap.find(storageId) != compiled->tensorIdToSlotMap.end();
  };
  // Whether the live array under `tensorId` still matches the descriptor it was compiled with: the root's registered
  // descriptor for a view (however many hops), else `compiledTensor`. Constants and intermediates are the segment's
  // own storage.
  auto boundTensorMatches = [&](size_t tensorId, const dg::logical_tensor& compiledTensor) -> bool {
    std::vector<size_t> chain;
    const size_t storageId = oneDnnAliasRoot(compiled->tensorAliases, tensorId, &chain);
    if (constantBuffer(storageId) != nullptr || intermediateBuffer(storageId) != nullptr ||
        runtimeBuffer(storageId) != nullptr)
      return true;
    const auto mapping = compiled->tensorIdToSlotMap.find(storageId);
    return mapping != compiled->tensorIdToSlotMap.end() &&
           matchesCompiledDescriptor(resolveArray(mapping->second), rootDescriptor(chain, compiledTensor));
  };
  // The host buffer `tensorId` binds this execution (null when it has none).
  auto boundStorage = [&](size_t tensorId) -> void* {
    const size_t storageId = storageIdOf(tensorId);
    if (float* constant = constantBuffer(storageId)) return constant;
    if (float* intermediate = intermediateBuffer(storageId)) return intermediate;
    if (void* runtime = runtimeBuffer(storageId)) return runtime;
    const auto mapping = compiled->tensorIdToSlotMap.find(storageId);
    if (mapping == compiled->tensorIdToSlotMap.end()) return nullptr;
    NDArray* array = resolveArray(mapping->second);
    if (array == nullptr) return nullptr;
    if (array->buffer() == nullptr && array->isEmpty()) {
      static float kEmptySlotScratch = 0.0f;
      return &kEmptySlotScratch;
    }
    return array->buffer();
  };

  // Validate every oneDNN boundary before the schedule starts. Returning
  // BAD_GRAPH here is a pre-execution lowering miss, so the resolver may choose
  // another backend without risking partial execution. Each rejection names its boundary and the check it failed
  // (rejectBoundary): a DSP_DIAG(BACKEND) line, and the error reference's message only -- never its code, so a
  // rejection the resolver retries sets no failure status. The plan restores the message when it retries
  // (executeSegmentWithGraphBackend, platformTryFrozenFastPath), and a terminal BAD_GRAPH carries it to the caller.
  auto describeDescriptor = [](const dg::logical_tensor& tensor) {
    std::string text = "id=" + std::to_string(tensor.get_id()) +
                       " type=" + std::to_string(static_cast<int>(tensor.get_data_type())) + " dims=[";
    const auto dims = tensor.get_dims();
    for (size_t a = 0; a < dims.size(); ++a) text += (a == 0 ? "" : ",") + std::to_string(dims[a]);
    text += "]";
    if (tensor.get_layout_type() == dg::logical_tensor::layout_type::strided) {
      text += " strides=[";
      const auto strides = tensor.get_strides();
      for (size_t a = 0; a < strides.size(); ++a) text += (a == 0 ? "" : ",") + std::to_string(strides[a]);
      text += "]";
    } else {
      text += " layout=" + std::to_string(static_cast<int>(tensor.get_layout_type()));
    }
    return text;
  };
  // What boundTensorMatches compared for `tensorId`: the live array under its storage against the descriptor it was
  // compiled with (the view's source descriptor for a lane view).
  auto describeBinding = [&](size_t tensorId, const dg::logical_tensor& compiledTensor) {
    std::vector<size_t> chain;
    const size_t storageId = oneDnnAliasRoot(compiled->tensorAliases, tensorId, &chain);
    const dg::logical_tensor& described = rootDescriptor(chain, compiledTensor);
    std::string text = "storage " + std::to_string(storageId) +
                       (chain.size() < 2 ? std::string() : " (the end of view chain " + oneDnnAliasChainText(chain) + ")");
    const auto mapping = compiled->tensorIdToSlotMap.find(storageId);
    if (mapping == compiled->tensorIdToSlotMap.end()) return text + " has no slot mapping";
    text += ", plan source " + std::to_string(mapping->second) + ": live ";
    NDArray* array = resolveArray(mapping->second);
    if (array == nullptr) return text + "array is null";
    text += DataTypeUtils::asString(array->dataType()) + " shape=[";
    for (int a = 0; a < array->rankOf(); ++a) text += (a == 0 ? "" : ",") + std::to_string(array->sizeAt(a));
    text += "] strides=[";
    for (int a = 0; a < array->rankOf(); ++a) text += (a == 0 ? "" : ",") + std::to_string(array->strideAt(a));
    text += "] against descriptor " + describeDescriptor(described);
    const auto bound = compiled->tensorIdBoundLiveType.find(described.get_id());
    text += bound != compiled->tensorIdBoundLiveType.end()
                ? ", built over live " + DataTypeUtils::asString(bound->second)
                : ", the live type maps to " + std::to_string(static_cast<int>(mapDataType(array->dataType())));
    return text;
  };
  auto rejectBoundary = [&](const char* unit, size_t unitIndex, const char* role, size_t index, size_t tensorId,
                            const std::string& check) {
    const std::string message = std::string("oneDNN Graph rejected its boundary before execution: ") + unit + " " +
                                std::to_string(unitIndex) + " " + role + " " + std::to_string(index) + " (tensor " +
                                std::to_string(tensorId) + ") " + check + " [oneDNN Graph segment " +
                                std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot) +
                                ", status=BAD_GRAPH (30)]";
    DSP_DIAG(BACKEND, "ONEDNN_BOUNDARY_REJECT %s", message.c_str());
    LaunchContext::defaultContext()->errorReference()->setErrorMessage(message);
    return Status::BAD_GRAPH;
  };
  auto noStorage = [&](size_t tensorId, bool writable) {
    std::vector<size_t> chain;
    const size_t storageId = oneDnnAliasRoot(compiled->tensorAliases, tensorId, &chain);
    return std::string("binds no ") + (writable ? "writable " : "") + "storage: storage id " +
           std::to_string(storageId) +
           (chain.size() < 2 ? std::string() : " (the end of view chain " + oneDnnAliasChainText(chain) + ")") +
           (writable ? " is none of the segment's intermediates or slot mappings (a constant or runtime-state "
                       "buffer is never written)"
                     : " is none of the segment's constants, runtime-state buffers, intermediates or slot mappings");
  };
  auto mismatch = [&](size_t tensorId, const dg::logical_tensor& compiledTensor) {
    return "does not match its compiled descriptor: " + describeBinding(tensorId, compiledTensor);
  };
  for (size_t p = 0; p < compiled->partitions.size(); ++p) {
    auto& part = compiled->partitions[p];
    if (part.cachedInputTensors.empty()) {
      part.cachedInputTensors.resize(part.inputTensorIds.size());
      for (size_t index = 0; index < part.inputTensorIds.size(); ++index) {
        const size_t tensorId = part.inputTensorIds[index];
        if (!bindsStorage(tensorId, /*writable=*/false))
          return rejectBoundary("partition", p, "input", index, tensorId, noStorage(tensorId, false));
        part.cachedInputTensors[index].lt =
            part.compiledPartition.query_logical_tensor(tensorId);
      }
    }
    if (part.cachedOutputTensors.empty()) {
      part.cachedOutputTensors.resize(part.outputTensorIds.size());
      for (size_t index = 0; index < part.outputTensorIds.size(); ++index) {
        const size_t tensorId = part.outputTensorIds[index];
        if (!bindsStorage(tensorId, /*writable=*/true))
          return rejectBoundary("partition", p, "output", index, tensorId, noStorage(tensorId, true));
        part.cachedOutputTensors[index].lt =
            part.compiledPartition.query_logical_tensor(tensorId);
      }
    }
    for (size_t index = 0; index < part.inputTensorIds.size(); ++index)
      if (!boundTensorMatches(part.inputTensorIds[index], part.cachedInputTensors[index].lt))
        return rejectBoundary("partition", p, "input", index, part.inputTensorIds[index],
                              mismatch(part.inputTensorIds[index], part.cachedInputTensors[index].lt));
    for (size_t index = 0; index < part.outputTensorIds.size(); ++index)
      if (!boundTensorMatches(part.outputTensorIds[index], part.cachedOutputTensors[index].lt))
        return rejectBoundary("partition", p, "output", index, part.outputTensorIds[index],
                              mismatch(part.outputTensorIds[index], part.cachedOutputTensors[index].lt));
  }
  for (size_t h = 0; h < compiled->hostPasses.size(); ++h) {
    const auto& entry = compiled->hostPasses[h];
    for (size_t index = 0; index < entry.pass.reads.size(); ++index) {
      const size_t tensorId = entry.pass.reads[index];
      if (!bindsStorage(tensorId, /*writable=*/false))
        return rejectBoundary("host pass", h, "read", index, tensorId, noStorage(tensorId, false));
      if (!boundTensorMatches(tensorId, entry.readTensors[index]))
        return rejectBoundary("host pass", h, "read", index, tensorId, mismatch(tensorId, entry.readTensors[index]));
    }
    for (size_t index = 0; index < entry.pass.writes.size(); ++index) {
      const size_t tensorId = entry.pass.writes[index];
      if (!bindsStorage(tensorId, /*writable=*/true))
        return rejectBoundary("host pass", h, "write", index, tensorId, noStorage(tensorId, true));
      if (!boundTensorMatches(tensorId, entry.writeTensors[index]))
        return rejectBoundary("host pass", h, "write", index, tensorId, mismatch(tensorId, entry.writeTensors[index]));
    }
  }

  // Framework-owned GEMM output is zeroed before each execution.
  // EVALUATES_EPILOGUE consumes the shared typed beta*zero expression, not
  // the buffer's previous replay result; there is no zPrior snapshot/copy.

  // Execute every partition in partitionSchedule order: buildGraph fills it in
  // scheduleUnits order (BackendUnitSchedule.h) -- port tensor dependencies
  // plus slot order -- because oneDNN's own get_partitions() order has no
  // knowledge of framework-level slot dependencies such as a DSP
  // shape-pre-pass in-place alias (one slot's output buffer == an earlier
  // slot's output buffer). Iterating compiled->partitions directly would use
  // raw get_partitions() insertion order instead, which can execute a
  // higher-slot partition (e.g. an aliased `assign`) before the lower-slot
  // partition whose buffer it shares (e.g. `mul_scalar`), corrupting the
  // aliased buffer with whichever op happened to run last.
  DSP_DIAG(EXECUTE, "OneDnnGraphBackend::executeSegment [%d-%d]: %d partitions, %d host passes, %d schedule steps",
           seg.def.startSlot, seg.def.endSlot, (int)compiled->partitions.size(), (int)compiled->hostPasses.size(),
           (int)compiled->schedule.size());

#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_OMP
  // A oneDNN built on OpenMP sizes each partition's team from this thread's
  // omp_get_max_threads(): pin it to Environment's current budget on the
  // thread that executes, so a budget change or another executing thread is
  // honoured.
  {
    int numThreads = sd::Environment::getInstance().maxMasterThreads();
    if (numThreads <= 0) numThreads = static_cast<int>(std::thread::hardware_concurrency());
    if (numThreads > 0 && omp_get_max_threads() != numThreads) omp_set_num_threads(numThreads);
  }
#endif

  for (const auto& step : compiled->schedule) {
    if (step.hostPass) {
      if (step.index >= compiled->hostPasses.size())
        return fail("oneDNN schedule has out-of-range host pass index=" + std::to_string(step.index));
      auto& entry = compiled->hostPasses[step.index];
      // Every partition scheduled before the pass has finished writing what the pass reads.
      strm.wait();
      OneDnnHostPassIo io;
      io.readTensors = entry.readTensors;
      io.writeTensors = entry.writeTensors;
      for (const size_t tid : entry.pass.reads) io.reads.push_back(boundStorage(tid));
      for (const size_t tid : entry.pass.writes) io.writes.push_back(boundStorage(tid));
      for (void* storage : io.reads)
        if (storage == nullptr) return fail("oneDNN host pass '" + entry.pass.label + "' has a read with no storage");
      for (void* storage : io.writes)
        if (storage == nullptr) return fail("oneDNN host pass '" + entry.pass.label + "' has a write with no storage");
      try {
        entry.pass.run(io);
      } catch (const std::exception& e) {
        return fail("oneDNN host pass '" + entry.pass.label + "' threw: " + e.what());
      }
      continue;
    }
    const size_t partitionIndex = step.index;
    if (partitionIndex >= compiled->partitions.size()) {
      return fail("oneDNN partition schedule has out-of-range partition index=" +
                  std::to_string(partitionIndex));
    }
    auto& part = compiled->partitions[partitionIndex];

    std::vector<dg::tensor> inputTensors;
    inputTensors.reserve(part.inputTensorIds.size());
    for (size_t i = 0; i < part.inputTensorIds.size(); i++) {
      const size_t tid = part.inputTensorIds[i];
      if (!boundTensorMatches(tid, part.cachedInputTensors[i].lt)) {
        return fail("oneDNN partition input descriptor mismatch: tensorId=" + std::to_string(tid) +
                    ", storageId=" + std::to_string(storageIdOf(tid)) + ", partition=" +
                    std::to_string(partitionIndex));
      }
      void* storage = boundStorage(tid);
      if (storage == nullptr) {
        return fail("oneDNN partition input tensor has no slot/constant/intermediate/runtime-state mapping: tensorId=" +
                    std::to_string(tid) + ", partition=" + std::to_string(partitionIndex));
      }
      inputTensors.emplace_back(part.cachedInputTensors[i].lt, engine_, storage);
    }

    std::vector<dg::tensor> outputTensors;
    outputTensors.reserve(part.outputTensorIds.size());
    for (size_t i = 0; i < part.outputTensorIds.size(); i++) {
      const size_t tid = part.outputTensorIds[i];
      if (!bindsStorage(tid, /*writable=*/true) || !boundTensorMatches(tid, part.cachedOutputTensors[i].lt)) {
        return fail("oneDNN partition output descriptor mismatch: tensorId=" + std::to_string(tid) +
                    ", storageId=" + std::to_string(storageIdOf(tid)) + ", partition=" +
                    std::to_string(partitionIndex));
      }
      void* storage = boundStorage(tid);
      if (storage == nullptr) {
        return fail("oneDNN partition output tensor has no slot/intermediate mapping: tensorId=" +
                    std::to_string(tid) + ", partition=" + std::to_string(partitionIndex));
      }
      outputTensors.emplace_back(part.cachedOutputTensors[i].lt, engine_, storage);
    }

    try {
      part.compiledPartition.execute(strm, inputTensors, outputTensors);
    } catch (const std::exception& e) {
      DSP_DIAG(EXECUTE, "OneDnnGraphBackend: partition [%d-%d] execute failed: %s",
               part.startSlot, part.endSlot, e.what());
      return fail("oneDNN partition " + std::to_string(part.startSlot) + "-" +
                  std::to_string(part.endSlot) + " execution threw: " + e.what());
    }
  }

  strm.wait();
  // Every partition ran: publish the staged generator copies (RuntimeStateStaging::commit).
  staging.commit();
  compiled->evidence->publish(kernelspec::CentralLaneEvidenceStage::EXECUTED);
  return Status::OK;
}

// ─── Cache invalidation ─────────────────────────────────────────────────────

void OneDnnGraphBackend::invalidateCache() { compiledArtifacts_.invalidateAll(); }

}  // namespace graph
}  // namespace sd

#endif  // HAVE_ONEDNN
