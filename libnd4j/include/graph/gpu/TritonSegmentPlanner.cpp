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

//
// TritonSegmentPlanner.h's implementation. No CUDA/HIP/Level-Zero driver
// call, no MLIR/LLVM call and no op name/category read anywhere in this
// file -- see the header comment for exactly what stays behind the
// TritonPlanningTarget primitive boundary instead.
//

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonSegmentPlanner.h>

#include <array/NDArray.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackendCommon.h>
#include <graph/gpu/TritonCompileScope.h>
#include <graph/gpu/TritonKernelExprLane.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/dispatch/LaneSegmentAdmission.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace sd {
namespace kernelspec {
void beginBuildSegmentsShapeMemo(const graph::NativeSlot* slots);
void endBuildSegmentsShapeMemo();
void beginBuildSegmentsConstSourceMemo(const graph::NativeSlot* slots, int numSlots);
void endBuildSegmentsConstSourceMemo();
}  // namespace kernelspec

namespace graph {

namespace {

// Active-kind fast copy into a freshly default-constructed RowDispatch: RowDispatch holds
// 55+ inline contract structs (~20 KB, ~150 strings/vectors), of which only the active kind's
// contract is populated for common single-contract dispatches. Copying only the common header +
// active contract avoids ~140 redundant empty/undescribed string/vector allocations per memo hit.
void copyActiveRowDispatch_(const kernelspec::RowDispatch& src, kernelspec::RowDispatch& dst) {
  const bool fastKind =
      src.kind == kernelspec::RowProgramKind::CAST || src.kind == kernelspec::RowProgramKind::MAP ||
      src.kind == kernelspec::RowProgramKind::REDUCE || src.kind == kernelspec::RowProgramKind::NORM ||
      src.kind == kernelspec::RowProgramKind::LAYOUT || src.kind == kernelspec::RowProgramKind::ROTATION ||
      src.kind == kernelspec::RowProgramKind::ATTENTION || src.kind == kernelspec::RowProgramKind::KV_CACHE_UPDATE ||
      src.kind == kernelspec::RowProgramKind::KV_SCATTER ||
      src.kind == kernelspec::RowProgramKind::KV_SCATTER_DYNAMIC || src.kind == kernelspec::RowProgramKind::FILL ||
      src.kind == kernelspec::RowProgramKind::SCALAR_FILL ||
      src.kind == kernelspec::RowProgramKind::ARITHMETIC_SEQUENCE ||
      src.kind == kernelspec::RowProgramKind::SHAPE_METADATA ||
      src.kind == kernelspec::RowProgramKind::POSITION_BIAS ||
      (src.kind == kernelspec::RowProgramKind::MATMUL && !src.matmul.arguments.operandLists);
  const bool fastEligible =
      dst.row == nullptr && dst.kind == kernelspec::RowProgramKind::NATIVE && src.hasProgram() &&
      src.declinedFamily == kernelspec::RowProgramKind::NATIVE && src.matmulParts.empty() &&
      src.matmulCombines.empty() && src.matmulLoops.empty() && src.partMoreResultSinks.empty() &&
      src.partInputRoles.empty() && src.compaction.kind == kernelspec::KernelSpec::CompactionKind::NONE && fastKind;
  if (!fastEligible) {
    dst = src;
    return;
  }
  dst.slot = src.slot;
  dst.row = src.row;
  dst.kind = src.kind;
  dst.movementOverride = src.movementOverride;
  dst.programSpec = src.programSpec;
  dst.shiftedReads = src.shiftedReads;
  dst.nativeReason = src.nativeReason;
  dst.declinedFamily = src.declinedFamily;
  dst.compute = src.compute;
  dst.storage = src.storage;
  dst.scalars = src.scalars;
  dst.integralScalars = src.integralScalars;
  dst.integralScalarSources = src.integralScalarSources;
  dst.runtimeState = src.runtimeState;
  dst.runtimeStateContents = src.runtimeStateContents;
  dst.kernelStatus = src.kernelStatus;
  dst.kernelStatusCode = src.kernelStatusCode;
  dst.shapeTableIArgs = src.shapeTableIArgs;
  dst.mapReadsShapeTableExtents = src.mapReadsShapeTableExtents;
  dst.randomDrawCount = src.randomDrawCount;
  dst.randomStateSource = src.randomStateSource;
  dst.randomSeedArgument = src.randomSeedArgument;
  dst.randomStreamSource = src.randomStreamSource;
  dst.randomSeedValue = src.randomSeedValue;
  dst.partOutputScratch = src.partOutputScratch;
  dst.partArgumentBase = src.partArgumentBase;
  switch (src.kind) {
    case kernelspec::RowProgramKind::CAST:
      dst.castPairs = src.castPairs;
      dst.layout = src.layout;
      break;
    case kernelspec::RowProgramKind::MAP:
      dst.map = src.map;
      break;
    case kernelspec::RowProgramKind::REDUCE:
      dst.reduce = src.reduce;
      dst.reduceOutputs = src.reduceOutputs;
      dst.reduceProgram = src.reduceProgram;
      break;
    case kernelspec::RowProgramKind::NORM:
      dst.norm = src.norm;
      dst.normProgram = src.normProgram;
      break;
    case kernelspec::RowProgramKind::LAYOUT:
      dst.layout = src.layout;
      break;
    case kernelspec::RowProgramKind::ROTATION:
      dst.rotation = src.rotation;
      break;
    case kernelspec::RowProgramKind::ATTENTION:
      dst.attention = src.attention;
      break;
    case kernelspec::RowProgramKind::KV_CACHE_UPDATE:
      dst.kvCacheUpdate = src.kvCacheUpdate;
      break;
    case kernelspec::RowProgramKind::KV_SCATTER:
      dst.kvScatter = src.kvScatter;
      break;
    case kernelspec::RowProgramKind::KV_SCATTER_DYNAMIC:
      dst.kvScatterDynamic = src.kvScatterDynamic;
      break;
    case kernelspec::RowProgramKind::FILL:
      dst.fill = src.fill;
      break;
    case kernelspec::RowProgramKind::SCALAR_FILL:
      dst.scalarFill = src.scalarFill;
      break;
    case kernelspec::RowProgramKind::ARITHMETIC_SEQUENCE:
      dst.arithmeticSequence = src.arithmeticSequence;
      break;
    case kernelspec::RowProgramKind::SHAPE_METADATA:
      dst.shapeMetadata = src.shapeMetadata;
      break;
    case kernelspec::RowProgramKind::POSITION_BIAS:
      dst.positionBias = src.positionBias;
      break;
    case kernelspec::RowProgramKind::MATMUL:
      dst.matmul = src.matmul;
      dst.matmulProgram = src.matmulProgram;
      dst.matmulStrides = src.matmulStrides;
      dst.matmulMatrix = src.matmulMatrix;
      dst.matmulContraction = src.matmulContraction;
      dst.matmulAddressing = src.matmulAddressing;
      dst.matmulScratchElements = src.matmulScratchElements;
      dst.matmulScratchTypes = src.matmulScratchTypes;
      dst.matmulSequence = src.matmulSequence;
      break;
    default:
      dst = src;
      break;
  }
}

struct DispatchShapeMemoGuard {
  DispatchShapeMemoGuard(const NativeSlot* slots, int numSlots) {
    if (slots != nullptr) {
      kernelspec::beginBuildSegmentsShapeMemo(slots);
      shapeActive_ = true;
      if (numSlots > 0) {
        kernelspec::beginBuildSegmentsConstSourceMemo(slots, numSlots);
        constActive_ = true;
      }
    }
  }
  ~DispatchShapeMemoGuard() {
    if (constActive_) kernelspec::endBuildSegmentsConstSourceMemo();
    if (shapeActive_) kernelspec::endBuildSegmentsShapeMemo();
  }
  bool shapeActive_ = false;
  bool constActive_ = false;
};
}  // namespace

uint64_t buildSegmentsAdmissionMemoEpoch();
bool lookupBuildSegmentsInputShapeReachability(const NativeSlot* slots, const GraphBackendRequest& request,
                                               int minSlots, const std::vector<uint8_t>*& slotInputsShapedOut,
                                               const std::vector<std::pair<int, int>>*& slotFirstUnshapedInputOut);
const kernelspec::DeviceProfile* resolveBuildSegmentsDeviceProfile(const NativeSlot* slots, const char* engine,
                                                                   int slotDeviceId, std::string& errorOut,
                                                                   const std::string** profileKeyOut);
bool lookupBuildSegmentsMixedRange(const NativeSlot* slots, const char* engine,
                                   const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                   int start, int end, bool& resolvedOut, bool& admittedOut, int& nextSlotOut,
                                   std::string& firstRejectionOut);
void recordBuildSegmentsMixedRange(const NativeSlot* slots, const char* engine,
                                   const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                   int start, int checkedEnd, int admittedSlot, const std::string& firstRejection);

std::vector<LongType> rangeVisibleOutputs(const NativeSlot* slots, int first, int last, int totalSlots,
                                          NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                          int totalOutputSlots, const int* requested, int numRequested) {
  std::unordered_set<int> produced;
  for (int s = first; s <= last; ++s)
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) produced.insert(slots[s].wiring.outputSlotIndices[o]);
  std::unordered_set<int> consumedInside;
  std::unordered_set<int> visible;
  for (int s = 0; s < totalSlots; ++s) {
    const bool inside = s >= first && s <= last;
    for (int i = 0; i < slots[s].wiring.numInputs; ++i) {
      const int source = slots[s].wiring.inputSourceIndices[i];
      if (source < 0 || produced.count(source) == 0) continue;
      if (inside)
        consumedInside.insert(source);
      else
        visible.insert(source);
    }
  }
  if (requested != nullptr)
    for (int r = 0; r < numRequested; ++r)
      if (produced.count(requested[r]) != 0) visible.insert(requested[r]);
  // A member output nothing inside the range consumes is a terminal value:
  // either a real graph output, or a later consumer this range's own wiring
  // scan never inspects. Keep it visible either way (see the header
  // comment) rather than silently folding it away as dead -- unless the plan
  // elided it (ADR-0141), which no reader and no lane ever touches.
  for (int s = first; s <= last; ++s)
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
      const int id = slots[s].wiring.outputSlotIndices[o];
      if (consumedInside.count(id) != 0) continue;
      if (kernelspec::liveSlotOutputElided(slots[s], o, externalInputs, numExternalInputs, outputSlots,
                                           totalOutputSlots, "rangeVisibleOutputs"))
        continue;
      visible.insert(id);
    }
  std::vector<LongType> outputs(visible.begin(), visible.end());
  std::sort(outputs.begin(), outputs.end());
  return outputs;
}

// The shared check (LaneSegmentAdmission.h's rangeStorageHazard) with
// Triton's storage origin: every buffer in the one address space its kernels
// read through `target.storagePointer()` (device pointer on
// CUDA/HIP/Level-Zero, host pointer on triton-cpu) -- NDArray::specialBuffer()
// would migrate it.
std::string rangeStorageHazard(const kernelspec::DispatchRangePlan& plan, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                               TritonPlanningTarget& target,
                               const std::vector<kernelspec::RowDispatch>* members) {
  return rangeStorageHazard(plan, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                            StorageOriginOf([&target](DataBuffer* buffer, StorageOrigin& origin) {
                              void* storage = target.storagePointer(buffer);
                              if (storage == nullptr) return false;
                              origin.space = nullptr;
                              origin.base = reinterpret_cast<intptr_t>(storage);
                              return true;
                            }),
                            members);
}

std::string dispatchAndAdmitSlots(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                  NativeSlot* slots, int first, int last, int totalSlots, NDArray** compileSlots,
                                  int totalOutputSlots, NDArray** externalInputs, int numExternalInputs,
                                  TritonPlanningTarget& target, bool& admittedFailure, TritonDispatchAdmission& out) {
  DispatchShapeMemoGuard shapeMemoGuard(slots, totalSlots);
  admittedFailure = false;
  const size_t segmentOps = static_cast<size_t>(last - first + 1);
  out.dispatches.resize(segmentOps);
  out.rejections.resize(segmentOps);
  // The Triton scope knobs (compileAll / includeTypes), read once for the segment.
  const TritonScopePolicy scopePolicy = tritonLiveScopePolicy();
  // The default compile scope and the shape-control demotion below decide
  // whether Triton SHOULD take a slot it can translate rather than leave it to
  // native execution. A pinned segment (a setSegmentBackendOverride pin, or an
  // ADR-0167 rule that excludes native: GraphBackendRequest::explicitSegmentOverride)
  // has no native competitor, and its admission already answered on capability
  // alone (capabilityOnly), so both rules are lifted exactly as a per-slot
  // ADR-0167 preference lifts them. Otherwise the pin is admitted and the build
  // silently runs every slot natively, so what was admitted is not what runs.
  const bool scopeLiftedByPin = request.explicitSegmentOverride;
  kernelspec::RegisteredLaneTables tritonLaneEntry;
  const bool hasTritonLaneEntry = kernelspec::findLaneTables(kernelspec::kEngineTriton, tritonLaneEntry);
  std::vector<kernelspec::RowDispatch> singleMember(1);
  const std::vector<LongType> emptyVisible;
  // Per-segment combined structural memoization of kernelspec::dispatchSlot + single-member
  // Triton lane admission: transformer models repeat hundreds of structurally identical ops
  // (e.g. 426 casts, 187 matmuls, 66 adds) differing only in operand slot IDs. Alpha-renaming
  // operand IDs within SlotDescriptor preserves self-aliasing (mul(x, x) vs mul(x, y)) and
  // collapses both RowDispatchSelect (selectProgram/applyRowTyping/finishDispatch) and
  // admitRange to a single O(1) lookup, restoring only live operand IDs on hit.
  struct DispatchAdmitMemoEntry {
    kernelspec::RowDispatch dispatch;
    std::string rejection;
  };
  std::unordered_map<std::string, DispatchAdmitMemoEntry> dispatchAdmitMemo;
  dispatchAdmitMemo.reserve(64);
  std::string descKey;
  descKey.reserve(512);
  auto buildSlotDescKey = [&](const kernelspec::SlotDescriptor& sl, std::string& keyOut) -> bool {
    // Only fused_elementwise_chain dispatches read sl.fusedChain (RowDispatchSelect.cpp:726);
    // ordinary ops tagged by FusionPass ignore sl.fusedChain during dispatchSlot, and we restore
    // described.fusedChain verbatim on cache hit. Raw slot-index epilogue fields
    // (ltEpilogueBiasSourceIdx/ltEpilogueResidualSourceIdx) are only consumed by native/cuBLASLt
    // epilogue producers (ltEpilogueMember == 0); epilogue member ops (ltEpilogueMember > 0, e.g.
    // ALBERT add/precise_gelu/sigmoid/tanh) ignore them in dispatchSlot/Triton and safely share
    // memo/template entries across layers once ltEpilogueType/ltEpilogueMember are hashed.
    if (sl.opName == "fused_elementwise_chain" ||
        (sl.flags.ltEpilogueMember == 0 &&
         (sl.flags.ltEpilogueBiasSourceIdx >= 0 || sl.flags.ltEpilogueResidualSourceIdx >= 0)) ||
        !sl.rejection.empty()) {
      return false;
    }
    keyOut.clear();
    auto appendBytes = [&](const void* ptr, size_t n) {
      keyOut.append(static_cast<const char*>(ptr), n);
    };
    auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
    auto appendDouble = [&](double v) {
      uint64_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      appendPod(bits);
    };
    auto appendStr = [&](const std::string& str) {
      const size_t n = str.size();
      appendPod(n);
      if (n > 0) keyOut.append(str.data(), n);
    };
    LongType seenIds[16];
    int numSeen = 0;
    auto internId = [&](LongType id) -> int {
      for (int i = 0; i < numSeen; ++i)
        if (seenIds[i] == id) return i;
      if (numSeen >= 16) return -1;
      seenIds[numSeen] = id;
      return numSeen++;
    };
    auto appendOperand = [&](const kernelspec::SlotOperand& op) -> bool {
      const int cid = internId(op.id);
      if (cid < 0) return false;
      appendPod(cid);
      appendPod(op.role);
      appendPod(op.inputRole);
      appendPod(op.type);
      appendPod(op.liveType);
      appendPod(op.order);
      appendPod(op.quantFormat);
      appendPod(op.flaggedEmpty);
      const size_t nShape = op.shape.size();
      appendPod(nShape);
      if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
      const size_t nStrides = op.strides.size();
      appendPod(nStrides);
      if (nStrides > 0) appendBytes(op.strides.data(), nStrides * sizeof(LongType));
      appendPod(op.valuesKnown);
      appendPod(op.valuesKeyed);
      appendPod(op.valuesPending);
      const size_t nVals = op.values.size();
      appendPod(nVals);
      for (double v : op.values) appendDouble(v);
      appendPod(op.keyedRangeKnown);
      if (op.keyedRangeKnown) {
        appendDouble(op.keyedMin);
        appendDouble(op.keyedMax);
      }
      return true;
    };
    appendPod(sl.opHash);
    appendPod(sl.legacyFamily);
    appendPod(sl.legacyOpNum);
    appendPod(sl.resolvedRow);
    appendPod(sl.opTraits);
    appendStr(sl.opName);
    appendPod(sl.flags.isCustomOp);
    appendPod(sl.flags.inPlaceFused);
    appendPod(sl.flags.inPlaceFusedInputIdx);
    appendPod(sl.flags.ltEpilogueType);
    appendPod(sl.flags.ltEpilogueMember);
    appendPod(sl.flags.priorOutputInputs);
    appendPod(sl.flags.structuralIArgCount);
    const size_t nOpt = sl.optionalOutputs.size();
    appendPod(nOpt);
    if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
    const size_t nSame = sl.sameInputViews.size();
    appendPod(nSame);
    for (const auto& p : sl.sameInputViews) {
      appendPod(p.first);
      appendPod(p.second);
    }
    const size_t nI = sl.iArgs.size();
    appendPod(nI);
    if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
    const size_t nT = sl.tArgs.size();
    appendPod(nT);
    for (double tv : sl.tArgs) appendDouble(tv);
    const size_t nB = sl.bArgs.size();
    appendPod(nB);
    if (nB > 0) appendBytes(sl.bArgs.data(), nB);
    const size_t nD = sl.dArgs.size();
    appendPod(nD);
    if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
    const size_t nS = sl.sArgs.size();
    appendPod(nS);
    for (const std::string& sv : sl.sArgs) appendStr(sv);
    const size_t nIn = sl.inputs.size();
    appendPod(nIn);
    for (const kernelspec::SlotOperand& inOp : sl.inputs)
      if (!appendOperand(inOp)) return false;
    const size_t nOut = sl.outputs.size();
    appendPod(nOut);
    for (const kernelspec::SlotOperand& outOp : sl.outputs)
      if (!appendOperand(outOp)) return false;
    return true;
  };
  // Fallback single-member admission memo for slots not eligible for dispatchAdmitMemo.
  std::unordered_map<std::string, std::string> singleAdmitMemo;
  singleAdmitMemo.reserve(64);
  std::string admitKey;
  admitKey.reserve(512);
  auto buildSingleAdmitKey = [&](const kernelspec::RowDispatch& d, std::string& keyOut) -> bool {
    const kernelspec::SlotDescriptor& sl = d.slot;
    if (sl.opName == "fused_elementwise_chain" ||
        d.compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
      return false;
    }
    keyOut.clear();
    auto appendBytes = [&](const void* ptr, size_t n) {
      keyOut.append(static_cast<const char*>(ptr), n);
    };
    auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
    auto appendDouble = [&](double v) {
      uint64_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      appendPod(bits);
    };
    auto appendStr = [&](const std::string& str) {
      const size_t n = str.size();
      appendPod(n);
      if (n > 0) keyOut.append(str.data(), n);
    };
    LongType seenIds[16];
    int numSeen = 0;
    auto internId = [&](LongType id) -> int {
      for (int i = 0; i < numSeen; ++i)
        if (seenIds[i] == id) return i;
      if (numSeen >= 16) return -1;
      seenIds[numSeen] = id;
      return numSeen++;
    };
    auto appendOperand = [&](const kernelspec::SlotOperand& op) -> bool {
      const int cid = internId(op.id);
      if (cid < 0) return false;
      appendPod(cid);
      appendPod(op.role);
      appendPod(op.inputRole);
      appendPod(op.type);
      appendPod(op.liveType);
      appendPod(op.order);
      appendPod(op.quantFormat);
      appendPod(op.flaggedEmpty);
      const size_t nShape = op.shape.size();
      appendPod(nShape);
      if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
      const size_t nStrides = op.strides.size();
      appendPod(nStrides);
      if (nStrides > 0) appendBytes(op.strides.data(), nStrides * sizeof(LongType));
      appendPod(op.valuesKnown);
      appendPod(op.valuesKeyed);
      appendPod(op.valuesPending);
      const size_t nVals = op.values.size();
      appendPod(nVals);
      for (double v : op.values) appendDouble(v);
      appendPod(op.keyedRangeKnown);
      if (op.keyedRangeKnown) {
        appendDouble(op.keyedMin);
        appendDouble(op.keyedMax);
      }
      return true;
    };
    appendPod(d.row);
    appendPod(d.programSpec);
    appendPod(d.kind);
    appendPod(d.compute);
    appendPod(d.randomDrawCount);
    const size_t nRs = d.runtimeState.size();
    appendPod(nRs);
    for (const kernelspec::SlotOperand& st : d.runtimeState) {
      appendPod(st.role);
      appendPod(st.type);
      const size_t nStShape = st.shape.size();
      appendPod(nStShape);
      if (nStShape > 0) appendBytes(st.shape.data(), nStShape * sizeof(LongType));
      const size_t nStStrides = st.strides.size();
      appendPod(nStStrides);
      if (nStStrides > 0) appendBytes(st.strides.data(), nStStrides * sizeof(LongType));
    }
    appendPod(d.mapReadsShapeTableExtents);
    const size_t nStIArgs = d.shapeTableIArgs.size();
    appendPod(nStIArgs);
    if (nStIArgs > 0) appendBytes(d.shapeTableIArgs.data(), nStIArgs * sizeof(int));
    const size_t nIntSrc = d.integralScalarSources.size();
    appendPod(nIntSrc);
    for (const auto& src : d.integralScalarSources) {
      appendPod(src.op);
      appendPod(src.ordinal);
      appendPod(src.selector);
      appendPod(src.hasDefault);
      appendPod(src.defaultValue);
      appendPod(src.valueOnly);
      appendPod(src.part);
    }
    appendPod(sl.opHash);
    appendPod(sl.legacyFamily);
    appendPod(sl.legacyOpNum);
    appendPod(sl.opTraits);
    appendStr(sl.opName);
    appendPod(sl.flags.isCustomOp);
    appendPod(sl.flags.inPlaceFused);
    appendPod(sl.flags.inPlaceFusedInputIdx);
    appendPod(sl.flags.ltEpilogueType);
    appendPod(sl.flags.ltEpilogueMember);
    appendPod(sl.flags.priorOutputInputs);
    appendPod(sl.flags.structuralIArgCount);
    const size_t nOpt = sl.optionalOutputs.size();
    appendPod(nOpt);
    if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
    const size_t nSame = sl.sameInputViews.size();
    appendPod(nSame);
    for (const auto& p : sl.sameInputViews) {
      appendPod(p.first);
      appendPod(p.second);
    }
    const size_t nI = sl.iArgs.size();
    appendPod(nI);
    if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
    const size_t nT = sl.tArgs.size();
    appendPod(nT);
    for (double tv : sl.tArgs) appendDouble(tv);
    const size_t nB = sl.bArgs.size();
    appendPod(nB);
    if (nB > 0) appendBytes(sl.bArgs.data(), nB);
    const size_t nD = sl.dArgs.size();
    appendPod(nD);
    if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
    const size_t nS = sl.sArgs.size();
    appendPod(nS);
    for (const std::string& sv : sl.sArgs) appendStr(sv);
    const size_t nIn = sl.inputs.size();
    appendPod(nIn);
    for (const kernelspec::SlotOperand& inOp : sl.inputs)
      if (!appendOperand(inOp)) return false;
    const size_t nOut = sl.outputs.size();
    appendPod(nOut);
    for (const kernelspec::SlotOperand& outOp : sl.outputs)
      if (!appendOperand(outOp)) return false;
    return true;
  };
  const bool profTiming = DSP_DIAG_ENABLED(TIMING);
  using PlannerClock = std::chrono::steady_clock;
  double tScopeNs = 0.0, tDescNs = 0.0, tDescHitNs = 0.0, tDispMissNs = 0.0, tAdmitMissNs = 0.0;
  size_t cntScopeRej = 0, cntDescHit = 0, cntDescMiss = 0, cntSingleHit = 0, cntSingleMiss = 0;
  for (int s = first; s <= last; ++s) {
    const size_t at = static_cast<size_t>(s - first);
    const kernelspec::KernelSpec* quickRow = nullptr;
    PlannerClock::time_point t0;
    if (profTiming) t0 = PlannerClock::now();
    if (!scopeLiftedByPin) {
#if defined(SD_CUDA)
      // On CUDA, in-place quantized KV dot_product_attention_v2 (pastK/pastV stored as INT8 for
      // INT8/FP8_E4M3/FP8_E5M2/INT4) has fused capture-safe CUDA kernels (kvInPlaceWriteQuantised*
      // + fusedGQADecodeGqaSplitQuantisedKernel / fusedGQAPrefillQuantisedMmaKernel). Falling into
      // RowGraph.cpp's CallGraphBuilder decomposes every layer into ~2,000 Triton kernels that
      // materialize full float32 dequantized KV caches (+60 GB VRAM, ~140x slower / OOM). Keep it
      // native even when LLM presets include ATTENTION in tritonIncludeTypes; only an explicit
      // segment pin (scopeLiftedByPin) or ADR-0167 opBackendPriority routing policy lifts it.
      if (slots[s].ident.opName == "dot_product_attention_v2" &&
          slots[s].wiring.numInputs >= 8 && slots[s].wiring.inputSourceIndices != nullptr &&
          !tritonSlotLiftedByRoutingPolicy(slots[s], compileSlots, totalOutputSlots)) {
        auto resolveInDataType = [&](int idx) -> DataType {
          const int src = slots[s].wiring.inputSourceIndices[idx];
          if (src >= 0) {
            if (src < totalOutputSlots && compileSlots != nullptr && compileSlots[src] != nullptr)
              return compileSlots[src]->dataType();
            for (int si = 0; si < totalSlots; ++si) {
              const auto& producer = slots[si];
              if (producer.wiring.outputSlotIndices == nullptr) continue;
              for (int oi = 0; oi < producer.wiring.numOutputs; ++oi) {
                if (producer.wiring.outputSlotIndices[oi] == src &&
                    oi < static_cast<int>(producer.shapeCache.cachedOutputShapes.size()) &&
                    producer.shapeCache.cachedOutputShapes[oi] != nullptr) {
                  return ArrayOptions::dataType(producer.shapeCache.cachedOutputShapes[oi]);
                }
              }
            }
          }
          if (src < 0) {
            const int extIdx = -(src + 1);
            if (extIdx >= 0 && extIdx < numExternalInputs && externalInputs != nullptr &&
                externalInputs[extIdx] != nullptr)
              return externalInputs[extIdx]->dataType();
            if (extIdx >= 0 && extIdx < request.numExternalInputShapeInfos &&
                request.externalInputShapeInfos != nullptr &&
                request.externalInputShapeInfos[extIdx] != nullptr)
              return ArrayOptions::dataType(request.externalInputShapeInfos[extIdx]);
          }
          return DataType::UNKNOWN;
        };
        if (resolveInDataType(5) == DataType::INT8 && resolveInDataType(6) == DataType::INT8) {
          out.rejections[at] =
              "CUDA in-place quantized KV dot_product_attention_v2 stays native for fused FlashAttention";
          if (profTiming) {
            tScopeNs += std::chrono::duration<double, std::nano>(PlannerClock::now() - t0).count();
            ++cntScopeRej;
          }
          continue;
        }
      }
#endif
      // Fast-path compile-scope rejection BEFORE building a full SlotDescriptor
      // and running lane admission: on default-scope workloads (tritonCompileAll=false)
      // ~85-90% of transformer slots (MATMUL, ATTENTION, REDUCTION, LAYOUT, etc.)
      // are outside Triton's compile scope and can be rejected in O(1) via metaOpRow.
      quickRow = kernelspec::metaOpRow(slots[s]);
      if (quickRow != nullptr) {
        std::string scopeRej =
            tritonCompileScopeRejection(slots[s], quickRow, scopePolicy, compileSlots, totalOutputSlots);
        if (!scopeRej.empty()) {
          out.rejections[at] = std::move(scopeRej);
          if (profTiming) {
            tScopeNs += std::chrono::duration<double, std::nano>(PlannerClock::now() - t0).count();
            ++cntScopeRej;
          }
          continue;
        }
      }
    }
    PlannerClock::time_point t1;
    if (profTiming) {
      t1 = PlannerClock::now();
      tScopeNs += std::chrono::duration<double, std::nano>(t1 - t0).count();
    }
    kernelspec::SlotDescriptor described = describeLaneSlot(device, request, slots, s, totalSlots, compileSlots,
                                                            totalOutputSlots, externalInputs, numExternalInputs);
    PlannerClock::time_point t2;
    if (profTiming) {
      t2 = PlannerClock::now();
      tDescNs += std::chrono::duration<double, std::nano>(t2 - t1).count();
    }
    const bool descMemoEligible = hasTritonLaneEntry && buildSlotDescKey(described, descKey);
    if (descMemoEligible) {
      auto descIt = dispatchAdmitMemo.find(descKey);
      if (descIt != dispatchAdmitMemo.end()) {
        copyActiveRowDispatch_(descIt->second.dispatch, out.dispatches[at]);
        for (size_t i = 0; i < described.inputs.size(); ++i)
          out.dispatches[at].slot.inputs[i].id = described.inputs[i].id;
        for (size_t o = 0; o < described.outputs.size(); ++o)
          out.dispatches[at].slot.outputs[o].id = described.outputs[o].id;
        out.dispatches[at].slot.fusedChain = std::move(described.fusedChain);
        out.rejections[at] = descIt->second.rejection;
        if (out.rejections[at].empty() && !scopeLiftedByPin && out.dispatches[at].row != quickRow)
          out.rejections[at] =
              tritonCompileScopeRejection(slots[s], out.dispatches[at].row, scopePolicy, compileSlots, totalOutputSlots);
        if (profTiming) {
          tDescHitNs += std::chrono::duration<double, std::nano>(PlannerClock::now() - t2).count();
          ++cntDescHit;
        }
        continue;
      }
    }
    if (profTiming) ++cntDescMiss;
    out.dispatches[at] = kernelspec::dispatchSlot(described);
    PlannerClock::time_point t3;
    if (profTiming) {
      t3 = PlannerClock::now();
      tDispMissNs += std::chrono::duration<double, std::nano>(t3 - t2).count();
    }
    // Single-member admission via admitRange runs both admitDispatch(TritonExprLane,
    // tritonKernelLane(), member) AND dispatchWorkingSetRejection in one pass.
    // Reuse the resolved lane table, a single-element buffer via move/swap, and the
    // per-segment structural memo to avoid redundant expression-tree walks across
    // repeated transformer layers.
    if (hasTritonLaneEntry) {
      const bool memoEligible = buildSingleAdmitKey(out.dispatches[at], admitKey);
      if (memoEligible) {
        auto memoIt = singleAdmitMemo.find(admitKey);
        if (memoIt != singleAdmitMemo.end()) {
          out.rejections[at] = memoIt->second;
          if (profTiming) ++cntSingleHit;
        } else {
          singleMember[0] = std::move(out.dispatches[at]);
          out.rejections[at] = tritonLaneEntry.admitRange(tritonLaneEntry, singleMember, emptyVisible).text();
          out.dispatches[at] = std::move(singleMember[0]);
          singleAdmitMemo.emplace(admitKey, out.rejections[at]);
          if (profTiming) ++cntSingleMiss;
        }
      } else {
        singleMember[0] = std::move(out.dispatches[at]);
        out.rejections[at] = tritonLaneEntry.admitRange(tritonLaneEntry, singleMember, emptyVisible).text();
        out.dispatches[at] = std::move(singleMember[0]);
        if (profTiming) ++cntSingleMiss;
      }
      if (descMemoEligible && out.dispatches[at].matmulParts.empty() && out.dispatches[at].matmulCombines.empty() &&
          out.dispatches[at].compaction.kind == kernelspec::KernelSpec::CompactionKind::NONE &&
          out.dispatches[at].slot.inputs.size() == described.inputs.size() &&
          out.dispatches[at].slot.outputs.size() == described.outputs.size()) {
        // SHAPE_TABLE and BOUND_WORDS runtimeState entries depend only on shapes/strides/iArgs/tArgs
        // and carry fixed synthetic IDs (kUnwiredOperand + 1 + idx), never live operand IDs.
        bool pureRuntimeState = true;
        for (size_t rs = 0; rs < out.dispatches[at].runtimeState.size(); ++rs) {
          const auto content = kernelspec::runtimeStateContent(out.dispatches[at], rs);
          if (content != kernelspec::RuntimeStateContent::SHAPE_TABLE &&
              content != kernelspec::RuntimeStateContent::BOUND_WORDS) {
            pureRuntimeState = false;
            break;
          }
        }
        if (pureRuntimeState) {
          dispatchAdmitMemo.emplace(descKey, DispatchAdmitMemoEntry{out.dispatches[at], out.rejections[at]});
        }
      }
    } else {
      out.rejections[at] =
          kernelspec::admitRangeOnRegisteredLane(kernelspec::kEngineTriton, {out.dispatches[at]}, {}).text();
    }
    if (profTiming) {
      tAdmitMissNs += std::chrono::duration<double, std::nano>(PlannerClock::now() - t3).count();
    }
    // Keep the post-dispatch scope check if dispatchSlot resolved a different
    // row pointer than metaOpRow (defensive fallback; quickRow == row normally).
    if (out.rejections[at].empty() && !scopeLiftedByPin && out.dispatches[at].row != quickRow)
      out.rejections[at] =
          tritonCompileScopeRejection(slots[s], out.dispatches[at].row, scopePolicy, compileSlots, totalOutputSlots);
  }
  PlannerClock::time_point tDemote0;
  if (profTiming) tDemote0 = PlannerClock::now();
  // The small-integer shape-control heuristic is a property of runs of
  // still-admitted slots and of live array metadata, so it runs over the whole
  // range after every slot's own scope decision and before any runtime state is
  // bound -- a slot demoted to native here must never have been bound.
  if (!scopeLiftedByPin) {
    tritonDemoteShapeControlRuns(scopePolicy, slots, first, last, out.dispatches, out.rejections, compileSlots,
                                 totalOutputSlots, externalInputs, numExternalInputs);
#if defined(SD_CUDA)
    // On CUDA, a native MATMUL producer carrying a FusionPass epilogue offer
    // (ltEpilogueType > 0, ltEpilogueMember == 0) fuses its bias/activation chain
    // into one cuBLASLt call during warmup, capture, and replay — but only when
    // every member executes natively so epilogueMembersRunNatively() admits the
    // offer. Compiling the chain's trailing elementwise members in Triton steals
    // them from cuBLASLt, forces an extra kernel launch, and breaks warmup-vs-replay
    // bit identity. Keep those members native unless explicitly pinned by routing policy.
    for (int p = first; p <= last; ++p) {
      const NativeSlot& producer = slots[p];
      if (producer.flags.ltEpilogueType <= 0 || producer.flags.ltEpilogueMember != 0) continue;
      if (producer.flags.ltEpilogue.producer != static_cast<uint8_t>(kernelspec::EpilogueProducer::MATMUL)) continue;
      if (out.rejections[static_cast<size_t>(p - first)].empty()) continue;
      int chain = p;
      std::vector<int> chainMembers;
      bool canDemoteAll = true;
      while (true) {
        const NativeSlot& chainSlot = slots[chain];
        int next = -1;
        for (int s = chain + 1; s <= last && next < 0; ++s) {
          const NativeSlot& candidate = slots[s];
          if (candidate.flags.ltEpilogueType != producer.flags.ltEpilogueType ||
              candidate.flags.ltEpilogueMember <= 0)
            continue;
          const int source = candidate.inPlaceSourceSlot();
          if (source < 0) continue;
          for (int o = 0; o < chainSlot.wiring.numOutputs; ++o) {
            if (chainSlot.wiring.outputSlotIndices[o] == source) {
              next = s;
              break;
            }
          }
        }
        if (next < 0) break;
        if (tritonSlotLiftedByRoutingPolicy(slots[next], compileSlots, totalOutputSlots)) {
          canDemoteAll = false;
          break;
        }
        chainMembers.push_back(next);
        chain = next;
      }
      if (canDemoteAll && !chainMembers.empty()) {
        for (int memberSlot : chainMembers) {
          const size_t mAt = static_cast<size_t>(memberSlot - first);
          if (out.rejections[mAt].empty()) {
            out.rejections[mAt] =
                "producer epilogue member stays native for upstream fused matmul epilogue";
            DSP_DIAG(COMPILE, "TritonSegmentPlanner: slot %d '%s' %s", memberSlot,
                     slots[memberSlot].ident.opName.c_str(), out.rejections[mAt].c_str());
          }
        }
      }
    }
#endif
  }
  for (int s = first; s <= last; ++s) {
    const size_t at = static_cast<size_t>(s - first);
    if (!out.rejections[at].empty()) continue;
    const std::string bindingFailure = target.admitRuntimeState(out.dispatches[at], s);
    if (!bindingFailure.empty()) {
      admittedFailure = true;
      return "slot " + std::to_string(s) + " (" + slots[s].ident.opName +
             "): Triton cannot bind the runtime state: " + bindingFailure;
    }
  }
  if (profTiming) {
    const double tDemoteMs = std::chrono::duration<double, std::milli>(PlannerClock::now() - tDemote0).count();
    DSP_DIAG(TIMING,
             "triton_dispatch_subprofile seg=[%d-%d] scopeRej=%zu descHits=%zu descMiss=%zu singleHits=%zu singleMiss=%zu "
             "scope_ms=%.2f describe_ms=%.2f hitCopy_ms=%.2f dispMiss_ms=%.2f admitMiss_ms=%.2f demote_ms=%.2f",
             first, last, cntScopeRej, cntDescHit, cntDescMiss, cntSingleHit, cntSingleMiss,
             tScopeNs * 1e-6, tDescNs * 1e-6, tDescHitNs * 1e-6, tDispMissNs * 1e-6, tAdmitMissNs * 1e-6, tDemoteMs);
  }
  return "";
}

std::vector<TritonPlannedStep> planCompileSegment(NativeSlot* slots, int first, int last, int totalSlots,
                                                  const int* requestedOutputSlotIndices, int numRequestedOutputs,
                                                  NDArray** externalInputs, int numExternalInputs,
                                                  NDArray** compileSlots, int totalOutputSlots,
                                                  const TritonDispatchAdmission& admission,
                                                  const TritonRangeChainLimits& limits, TritonPlanningTarget& target) {
  // The shared greedy partition (LaneSegmentAdmission.h's planDispatchRuns)
  // over the slots' own dispatches, with Triton's chaining rules as its
  // hooks. Run indices are relative to `first`.
  std::vector<TritonPlannedStep> steps;
  const auto& rejections = admission.rejections;
  DispatchRunPolicy policy;
  policy.fuse = limits.fusionEnabled;
  policy.maxMembers = limits.maxOpsCap;
  // Precompute outputSlot -> consumer step indices as a flat CSR in O(totalSlots)
  // (2 allocations instead of safeOutSlots heap vectors) so policy.visibleOutputs
  // answers each candidate range in O(rangeOps * outDegree).
  const int safeOutSlots = std::max(0, totalOutputSlots);
  std::vector<int> consumerOffsets(static_cast<size_t>(safeOutSlots) + 1, 0);
  for (int s = 0; s < totalSlots; ++s) {
    const auto& w = slots[s].wiring;
    for (int i = 0; i < w.numInputs; ++i) {
      const int src = w.inputSourceIndices[i];
      if (src >= 0 && src < safeOutSlots) {
        consumerOffsets[static_cast<size_t>(src) + 1]++;
      }
    }
  }
  for (int id = 0; id < safeOutSlots; ++id) {
    consumerOffsets[static_cast<size_t>(id) + 1] += consumerOffsets[static_cast<size_t>(id)];
  }
  std::vector<int> consumerSteps(static_cast<size_t>(consumerOffsets[static_cast<size_t>(safeOutSlots)]));
  std::vector<int> consumerCursor(consumerOffsets.begin(), consumerOffsets.begin() + safeOutSlots);
  for (int s = 0; s < totalSlots; ++s) {
    const auto& w = slots[s].wiring;
    for (int i = 0; i < w.numInputs; ++i) {
      const int src = w.inputSourceIndices[i];
      if (src >= 0 && src < safeOutSlots) {
        consumerSteps[static_cast<size_t>(consumerCursor[static_cast<size_t>(src)]++)] = s;
      }
    }
  }
  std::vector<uint8_t> isRequestedSlot(static_cast<size_t>(safeOutSlots), 0);
  if (requestedOutputSlotIndices != nullptr) {
    for (int r = 0; r < numRequestedOutputs; ++r) {
      const int rid = requestedOutputSlotIndices[r];
      if (rid >= 0 && rid < safeOutSlots) isRequestedSlot[static_cast<size_t>(rid)] = 1;
    }
  }

  // Always computed, including for a single-member range (first == last):
  // see rangeVisibleOutputs' own header comment for why a one-op range's
  // real visible set, not an always-empty placeholder, is the one rule.
  policy.visibleOutputs = [&](int runFirst, int runLast) {
    const int rFirst = first + runFirst;
    const int rLast = first + runLast;
    std::vector<LongType> outputs;
    outputs.reserve(static_cast<size_t>(rLast - rFirst + 1));
    for (int s = rFirst; s <= rLast; ++s) {
      const auto& w = slots[s].wiring;
      for (int o = 0; o < w.numOutputs; ++o) {
        const int id = w.outputSlotIndices[o];
        if (id < 0 || id >= safeOutSlots) {
          // Out-of-bounds fallback to exact full scan if an output slot index ever exceeds safeOutSlots.
          return rangeVisibleOutputs(slots, rFirst, rLast, totalSlots, externalInputs, numExternalInputs,
                                     compileSlots, totalOutputSlots, requestedOutputSlotIndices,
                                     numRequestedOutputs);
        }
        bool consumedIn = false;
        bool consumedOut = false;
        const int cBeg = consumerOffsets[static_cast<size_t>(id)];
        const int cEnd = consumerOffsets[static_cast<size_t>(id) + 1];
        for (int ci = cBeg; ci < cEnd; ++ci) {
          const int cs = consumerSteps[static_cast<size_t>(ci)];
          if (cs >= rFirst && cs <= rLast)
            consumedIn = true;
          else
            consumedOut = true;
        }
        if (consumedOut || isRequestedSlot[static_cast<size_t>(id)] != 0) {
          outputs.push_back(static_cast<LongType>(id));
        } else if (!consumedIn) {
          if (!kernelspec::liveSlotOutputElided(slots[s], o, externalInputs, numExternalInputs, compileSlots,
                                                totalOutputSlots, "rangeVisibleOutputs")) {
            outputs.push_back(static_cast<LongType>(id));
          }
        }
      }
    }
    if (outputs.size() > 1) {
      std::sort(outputs.begin(), outputs.end());
      outputs.erase(std::unique(outputs.begin(), outputs.end()), outputs.end());
    }
    return outputs;
  };
  // Per-segment structural memo for tritonAdmittedRangeRejection across repeated transformer layers.
  // Alpha-renames operand IDs across all members and visible outputs so structurally identical ranges
  // reuse their admission verdict in O(1) without repeating dispatchRangeStages expression walks.
  std::unordered_map<std::string, std::string> rangeAdmitMemo;
  rangeAdmitMemo.reserve(64);
  std::string rangeAdmitKey;
  rangeAdmitKey.reserve(1024);
  auto buildRangeAdmitKey = [&](const std::vector<kernelspec::RowDispatch>& members,
                                const std::vector<LongType>& visible,
                                const kernelspec::DispatchRangePlan& plan,
                                std::string& keyOut) -> bool {
    if (members.size() < 2) return false;
    keyOut.clear();
    auto appendBytes = [&](const void* ptr, size_t n) {
      keyOut.append(static_cast<const char*>(ptr), n);
    };
    auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
    auto appendDouble = [&](double v) {
      uint64_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      appendPod(bits);
    };
    auto appendStr = [&](const std::string& str) {
      const size_t n = str.size();
      appendPod(n);
      if (n > 0) keyOut.append(str.data(), n);
    };
    LongType seenIds[160];
    int numSeen = 0;
    auto internId = [&](LongType id) -> int {
      for (int i = 0; i < numSeen; ++i)
        if (seenIds[i] == id) return i;
      if (numSeen >= 160) return -1;
      seenIds[numSeen] = id;
      return numSeen++;
    };
    auto appendOperand = [&](const kernelspec::SlotOperand& op) -> bool {
      const int cid = internId(op.id);
      if (cid < 0) return false;
      appendPod(cid);
      appendPod(op.role);
      appendPod(op.inputRole);
      appendPod(op.type);
      appendPod(op.liveType);
      appendPod(op.order);
      appendPod(op.quantFormat);
      appendPod(op.flaggedEmpty);
      const size_t nShape = op.shape.size();
      appendPod(nShape);
      if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
      const size_t nStrides = op.strides.size();
      appendPod(nStrides);
      if (nStrides > 0) appendBytes(op.strides.data(), nStrides * sizeof(LongType));
      appendPod(op.valuesKnown);
      appendPod(op.valuesKeyed);
      appendPod(op.valuesPending);
      const size_t nVals = op.values.size();
      appendPod(nVals);
      for (double v : op.values) appendDouble(v);
      appendPod(op.keyedRangeKnown);
      if (op.keyedRangeKnown) {
        appendDouble(op.keyedMin);
        appendDouble(op.keyedMax);
      }
      return true;
    };
    const size_t nMembers = members.size();
    appendPod(nMembers);
    appendPod(plan.producer);
    const bool planOk = plan.ok();
    appendPod(planOk);
    for (const kernelspec::RowDispatch& d : members) {
      const kernelspec::SlotDescriptor& sl = d.slot;
      if (sl.opName == "fused_elementwise_chain" ||
          d.compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
        return false;
      }
      appendPod(d.row);
      appendPod(d.programSpec);
      appendPod(d.kind);
      appendPod(d.compute);
      appendPod(d.randomDrawCount);
      const size_t nRs = d.runtimeState.size();
      appendPod(nRs);
      for (const kernelspec::SlotOperand& st : d.runtimeState) {
        appendPod(st.role);
        appendPod(st.type);
        const size_t nStShape = st.shape.size();
        appendPod(nStShape);
        if (nStShape > 0) appendBytes(st.shape.data(), nStShape * sizeof(LongType));
        const size_t nStStrides = st.strides.size();
        appendPod(nStStrides);
        if (nStStrides > 0) appendBytes(st.strides.data(), nStStrides * sizeof(LongType));
      }
      appendPod(d.mapReadsShapeTableExtents);
      const size_t nStIArgs = d.shapeTableIArgs.size();
      appendPod(nStIArgs);
      if (nStIArgs > 0) appendBytes(d.shapeTableIArgs.data(), nStIArgs * sizeof(int));
      const size_t nIntSrc = d.integralScalarSources.size();
      appendPod(nIntSrc);
      for (const auto& src : d.integralScalarSources) {
        appendPod(src.op);
        appendPod(src.ordinal);
        appendPod(src.selector);
        appendPod(src.hasDefault);
        appendPod(src.defaultValue);
        appendPod(src.valueOnly);
        appendPod(src.part);
      }
      appendPod(sl.opHash);
      appendPod(sl.legacyFamily);
      appendPod(sl.legacyOpNum);
      appendPod(sl.opTraits);
      appendStr(sl.opName);
      appendPod(sl.flags.isCustomOp);
      appendPod(sl.flags.inPlaceFused);
      appendPod(sl.flags.inPlaceFusedInputIdx);
      appendPod(sl.flags.ltEpilogueType);
      appendPod(sl.flags.ltEpilogueMember);
      appendPod(sl.flags.priorOutputInputs);
      appendPod(sl.flags.structuralIArgCount);
      const size_t nOpt = sl.optionalOutputs.size();
      appendPod(nOpt);
      if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
      const size_t nSame = sl.sameInputViews.size();
      appendPod(nSame);
      for (const auto& p : sl.sameInputViews) {
        appendPod(p.first);
        appendPod(p.second);
      }
      const size_t nI = sl.iArgs.size();
      appendPod(nI);
      if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
      const size_t nT = sl.tArgs.size();
      appendPod(nT);
      for (double tv : sl.tArgs) appendDouble(tv);
      const size_t nB = sl.bArgs.size();
      appendPod(nB);
      if (nB > 0) appendBytes(sl.bArgs.data(), nB);
      const size_t nD = sl.dArgs.size();
      appendPod(nD);
      if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
      const size_t nS = sl.sArgs.size();
      appendPod(nS);
      for (const std::string& sv : sl.sArgs) appendStr(sv);
      const size_t nIn = sl.inputs.size();
      appendPod(nIn);
      for (const kernelspec::SlotOperand& inOp : sl.inputs)
        if (!appendOperand(inOp)) return false;
      const size_t nOut = sl.outputs.size();
      appendPod(nOut);
      for (const kernelspec::SlotOperand& outOp : sl.outputs)
        if (!appendOperand(outOp)) return false;
    }
    const size_t nVis = visible.size();
    appendPod(nVis);
    for (LongType vid : visible) {
      const int cid = internId(vid);
      if (cid < 0) return false;
      appendPod(cid);
    }
    return true;
  };
  policy.beforePlan = [&](const std::vector<kernelspec::RowDispatch>& members, const std::vector<LongType>&,
                          int runFirst, int runLast, int next) -> std::string {
    // Cheap O(1) stateful-draw guard before structural range planning. Full
    // tritonRangeRejection runs in afterPlan only on structurally valid ranges
    // (plan.ok() == true), avoiding redundant admitDispatchRange + planDispatchRange
    // calls on the ~90% of adjacent op pairs that cannot structurally fuse.
    for (const kernelspec::RowDispatch& member : members) {
      if (kernelspec::dispatchDrawsRuntimeState(member)) {
        const std::string chainRejection = "a chained range carries no runtime state";
        DSP_DIAG(FUSION, "TritonSegmentPlanner: range [%d-%d] does not extend to slot %d: %s", first + runFirst,
                 first + runLast, first + next, chainRejection.c_str());
        return chainRejection;
      }
    }
    return "";
  };
  const bool profPlanTiming = DSP_DIAG_ENABLED(TIMING);
  using PlanClock = std::chrono::steady_clock;
  double tAfterKeyNs = 0.0, tAfterRejMissNs = 0.0, tHazardNs = 0.0;
  size_t cntRangeMemoHit = 0, cntRangeMemoMiss = 0, cntRangeNoKey = 0, cntAfterCalls = 0;
  policy.afterPlan = [&](const std::vector<kernelspec::RowDispatch>& members, const std::vector<LongType>& visible,
                         const kernelspec::DispatchRangePlan& plan, int runFirst, int runLast,
                         int next) -> std::string {
    // Full Triton range-level admission + dedicated serial-FMA matmul guard, reusing
    // single-member admission from dispatchAndAdmitSlots and the already-computed `plan`.
    PlanClock::time_point tp0;
    if (profPlanTiming) {
      tp0 = PlanClock::now();
      ++cntAfterCalls;
    }
    std::string chainRejection;
    if (buildRangeAdmitKey(members, visible, plan, rangeAdmitKey)) {
      if (profPlanTiming) {
        tAfterKeyNs += std::chrono::duration<double, std::nano>(PlanClock::now() - tp0).count();
      }
      auto memoIt = rangeAdmitMemo.find(rangeAdmitKey);
      if (memoIt != rangeAdmitMemo.end()) {
        chainRejection = memoIt->second;
        if (profPlanTiming) ++cntRangeMemoHit;
      } else {
        PlanClock::time_point tm0;
        if (profPlanTiming) tm0 = PlanClock::now();
        chainRejection = tritonAdmittedRangeRejection(members, visible, plan);
        rangeAdmitMemo.emplace(rangeAdmitKey, chainRejection);
        if (profPlanTiming) {
          tAfterRejMissNs += std::chrono::duration<double, std::nano>(PlanClock::now() - tm0).count();
          ++cntRangeMemoMiss;
        }
      }
    } else {
      PlanClock::time_point tm0;
      if (profPlanTiming) tm0 = PlanClock::now();
      chainRejection = tritonAdmittedRangeRejection(members, visible, plan);
      if (profPlanTiming) {
        tAfterRejMissNs += std::chrono::duration<double, std::nano>(PlanClock::now() - tm0).count();
        ++cntRangeNoKey;
      }
    }
    if (!chainRejection.empty()) {
      DSP_DIAG(FUSION, "TritonSegmentPlanner: range [%d-%d] does not extend to slot %d: %s", first + runFirst,
               first + runLast, first + next, chainRejection.c_str());
      return chainRejection;
    }
    // Always checked -- this is not an optional "GPU-only" extra. Skipping
    // it on a target that never had it (see the header comment) is
    // exactly the aliasing correctness gap this planner closes.
    PlanClock::time_point th0;
    if (profPlanTiming) th0 = PlanClock::now();
    const std::string hazard =
        rangeStorageHazard(plan, externalInputs, numExternalInputs, compileSlots, totalOutputSlots, target, &members);
    if (profPlanTiming) {
      tHazardNs += std::chrono::duration<double, std::nano>(PlanClock::now() - th0).count();
    }
    if (!hazard.empty()) {
      DSP_DIAG(FUSION, "TritonSegmentPlanner: range [%d-%d] does not extend to slot %d: %s", first + runFirst,
               first + runLast, first + next, hazard.c_str());
      return hazard;
    }
    if (limits.fusionScoring) {
      const double score = kernelspec::scoreDispatchRange(members, plan);
      if (score < limits.fusionMinScore) {
        DSP_DIAG(FUSION, "TritonSegmentPlanner: range [%d-%d] does not extend to slot %d (score=%.2f < min=%.2f)",
                 first + runFirst, first + runLast, first + next, score, limits.fusionMinScore);
        return "fusion score " + std::to_string(score) + " is below the minimum " +
               std::to_string(limits.fusionMinScore);
      }
    }
    return "";
  };
  // Emit native-stretch diagnostics during sweep order so they interleave cleanly with
  // chaining diagnostics, then move each run's members/visible into steps without deep copies.
  policy.emitted = [&](const DispatchRun& run) {
    if (!run.compiled) {
      DSP_DIAG(COMPILE, "TritonSegmentPlanner: slots [%d-%d] run natively: %s", first + run.first, first + run.last,
               rejections[static_cast<size_t>(run.first)].c_str());
    }
  };
  PlanClock::time_point tRuns0;
  if (profPlanTiming) tRuns0 = PlanClock::now();
  std::vector<DispatchRun> runs = planDispatchRuns(admission.dispatches, rejections, policy);
  if (profPlanTiming) {
    const double runsMs = std::chrono::duration<double, std::milli>(PlanClock::now() - tRuns0).count();
    DSP_DIAG(TIMING,
             "triton_plan_subprofile seg=[%d-%d] runs=%zu afterCalls=%zu rangeHits=%zu rangeMiss=%zu rangeNoKey=%zu "
             "runs_ms=%.2f key_ms=%.2f rejMiss_ms=%.2f hazard_ms=%.2f",
             first, last, runs.size(), cntAfterCalls, cntRangeMemoHit, cntRangeMemoMiss, cntRangeNoKey,
             runsMs, tAfterKeyNs * 1e-6, tAfterRejMissNs * 1e-6, tHazardNs * 1e-6);
  }
  steps.reserve(runs.size());
  for (DispatchRun& run : runs) {
    TritonPlannedStep step;
    step.first = first + run.first;
    step.last = first + run.last;
    if (!run.compiled) {
      step.native = true;
      step.nativeAudit.reserve(static_cast<size_t>(step.last - step.first + 1));
      for (int n = step.first; n <= step.last; ++n) {
        CompilationAuditEntry entry;
        entry.slotIndex = n;
        entry.opName = slots[n].ident.opName;
        entry.wasCompiled = false;
        entry.isNativeHandled = true;
        entry.reason = rejections[static_cast<size_t>(n - first)];
        step.nativeAudit.push_back(std::move(entry));
      }
    } else {
      step.native = false;
      step.range.first = step.first;
      step.range.last = step.last;
      step.range.members = std::move(run.members);
      step.range.memberSlots.reserve(static_cast<size_t>(step.last - step.first + 1));
      for (int n = step.first; n <= step.last; ++n) step.range.memberSlots.push_back(n);
      step.range.visibleOutputs = std::move(run.visible);
    }
    steps.push_back(std::move(step));
  }
  return steps;
}

std::string resolveSegmentCompileDevice(const NativeSlot* slots, int firstSlot, TritonPlanningTarget& target,
                                        int& compileDevice) {
  const int requestedDeviceId = (firstSlot >= 0) ? slots[firstSlot].targetDeviceId : -1;
  return target.resolveCompileDevice(requestedDeviceId, compileDevice);
}

std::string rebaseScratchAndBindRuntimeState(const std::vector<kernelspec::RowDispatch>& members, int scratchBase,
                                             size_t rangeScratchCount, std::vector<TritonKernelArg>& args,
                                             std::vector<int>& stateMembers,
                                             const kernelspec::DispatchKernel* rangeKernel,
                                             bool* hasRangeShapeTable) {
  stateMembers.clear();
  if (hasRangeShapeTable != nullptr) *hasRangeShapeTable = false;
  std::vector<std::vector<bool>> bound(members.size());
  for (size_t m = 0; m < members.size(); ++m) bound[m].assign(members[m].runtimeState.size(), false);
  std::vector<bool> memberRead(members.size(), false);
  size_t stateArguments = 0;
  size_t rangeTableArguments = 0;
  for (TritonKernelArg& argument : args) {
    if (argument.isScratch()) {
      if (argument.scratchIndex < 0 || static_cast<size_t>(argument.scratchIndex) >= rangeScratchCount)
        return "scratch argument " + std::to_string(argument.scratchIndex) + " is outside its range's " +
               std::to_string(rangeScratchCount) + " scratch buffer(s)";
      argument.scratchIndex += scratchBase;
    }
    if (!argument.isRuntimeState()) continue;
    if (argument.rangeShapeTable) {
      ++rangeTableArguments;
      if (rangeTableArguments > 1) return "stage binds more than one range SHAPE_TABLE argument";
      if (rangeKernel == nullptr || rangeKernel->shapeTableInput < 0 ||
          static_cast<size_t>(rangeKernel->shapeTableInput) >= rangeKernel->inputs.size())
        return "range SHAPE_TABLE argument has no central range kernel table descriptor";
      const auto& tableOperand = rangeKernel->inputs[static_cast<size_t>(rangeKernel->shapeTableInput)];
      if (argument.dtype != tableOperand.type || argument.shape != tableOperand.shape ||
          argument.strides != tableOperand.strides)
        return "range SHAPE_TABLE argument storage/layout differs from the central descriptor";
      continue;
    }
    // emitTritonStages names each argument's (member, state) from the dispatch
    // kernel's runtimeStateSources; never infer it from dtype/name/position.
    if (argument.runtimeMember < 0 || static_cast<size_t>(argument.runtimeMember) >= members.size())
      return "runtime-state argument names member " + std::to_string(argument.runtimeMember) +
             " outside its range's " + std::to_string(members.size());
    const size_t member = static_cast<size_t>(argument.runtimeMember);
    const auto& states = members[member].runtimeState;
    if (argument.runtimeStateIndex < 0 || static_cast<size_t>(argument.runtimeStateIndex) >= states.size())
      return "runtime-state argument ordinal is outside the central descriptor";
    const size_t index = static_cast<size_t>(argument.runtimeStateIndex);
    if (bound[member][index])
      return "runtime-state operand " + std::to_string(index) + " of range member " + std::to_string(member) +
             " is bound twice";
    bound[member][index] = true;
    memberRead[member] = true;
    ++stateArguments;
    const auto& state = states[index];
    if (argument.dtype != state.type || argument.shape != state.shape || argument.strides != state.strides)
      return "runtime-state argument storage/layout differs from the central descriptor";
  }
  const bool hasRangeTable = rangeTableArguments == 1;
  size_t declared = 0;
  for (const auto& member : members) {
    for (size_t s = 0; s < member.runtimeState.size(); ++s) {
      if (hasRangeTable &&
          kernelspec::runtimeStateContent(member, s) == kernelspec::RuntimeStateContent::SHAPE_TABLE)
        continue;
      ++declared;
    }
  }
  if (stateArguments != declared) return "runtime-state argument count differs from the central dispatch kernel ABI";
  if (hasRangeShapeTable != nullptr) *hasRangeShapeTable = hasRangeTable;
  for (size_t m = 0; m < members.size(); ++m)
    if (memberRead[m]) stateMembers.push_back(static_cast<int>(m));
  return {};
}

// ─── Segment admission ────────────────────────────────────────────────────
//
// See the header. Both Triton backends admit slot by slot again at compile
// time (dispatchAndAdmitSlots) and plan the compiled and native ranges from
// that (planCompileSegment), so this answer never stands in for a compile-time
// admission: it only says the segment is one the backend can build.

std::string tritonMixedSegmentRejection(GraphBackend& backend, const GraphBackendRequest& request,
                                        NativeSlot* slots, int start, int end) {
  if (start >= end) {
    return backend.laneSegmentRejection(request, slots, start, end, request.totalSlots);
  }
  if (request.explicitSegmentOverride) {
    // Triton partitions multi-slot segments into per-range kernels inside planCompileSegment
    // (e.g. a LAYOUT slot followed by a MAP slot). A pinned override requires every slot in
    // [start, end] to be admitted on the lane (no native substitution), not that the entire
    // multi-slot range collapse into one fused kernel.
    for (int s = start; s <= end; ++s) {
      const std::string slotWhy = backend.laneSegmentRejection(request, slots, s, s, request.totalSlots);
      if (!slotWhy.empty()) return slotWhy;
    }
    return "";
  }
  // Every member on the device profile of slots[start], as the central range
  // admission requires (laneSegmentAdmission): one segment runs on one device.
  const char* engineName = backend.kernelLaneEngine();
  std::string why;
  kernelspec::DeviceProfile localProfile;
  const kernelspec::DeviceProfile* profilePtr = nullptr;
  const std::string* startProfileKey = nullptr;
  if (engineName != nullptr && slots != nullptr && start >= 0 &&
      (request.totalSlots <= 0 || end < request.totalSlots)) {
    profilePtr = resolveBuildSegmentsDeviceProfile(slots, engineName, slots[start].targetDeviceId, why,
                                                   &startProfileKey);
    if (profilePtr == nullptr && !why.empty()) return why;
  }
  if (profilePtr == nullptr) {
    why = backend.slotDeviceProfile(request, slots, start, localProfile);
    if (!why.empty()) return why;
    profilePtr = &localProfile;
  }
  const kernelspec::DeviceProfile& profile = *profilePtr;
  const int startDevice = slots[start].targetDeviceId;
  for (int s = start + 1; s <= end; ++s) {
    if (slots[s].targetDeviceId == startDevice) continue;
    if (startProfileKey != nullptr) {
      const std::string* memberProfileKey = nullptr;
      const kernelspec::DeviceProfile* memberPtr =
          resolveBuildSegmentsDeviceProfile(slots, engineName, slots[s].targetDeviceId, why, &memberProfileKey);
      if (memberPtr == nullptr) return !why.empty() ? why : "the backend is not a KernelSpec lowering lane";
      if (memberPtr->ordinal != profile.ordinal || *memberProfileKey != *startProfileKey) {
        return "the range spans different device profiles";
      }
      continue;
    }
    kernelspec::DeviceProfile member;
    why = backend.slotDeviceProfile(request, slots, s, member);
    if (!why.empty()) return why;
    if (member.ordinal != profile.ordinal || member.profileKey() != profile.profileKey()) {
      return "the range spans different device profiles";
    }
  }
  bool memoActive = false;
  bool memoResolved = false;
  bool memoAdmitted = false;
  int checkFrom = start;
  std::string firstRejection;
  if (engineName != nullptr) {
    memoActive = lookupBuildSegmentsMixedRange(slots, engineName, profile, request, start, end, memoResolved,
                                               memoAdmitted, checkFrom, firstRejection);
    if (memoResolved) {
      if (memoAdmitted) return "";
      return "the lane admits no slot in [" + std::to_string(start) + "-" + std::to_string(end) +
             "] (first: " + firstRejection + ")";
    }
  }
  // Exact O(N) input-shape reachability fast-path: any slot whose inputs cannot resolve
  // a shape from (externalInputShapeInfos, liveOutputSlots, cachedOutputShapes,
  // staticOutputShapeInfos, or non-value-dependent shape inference) is guaranteed to fail
  // describeSlot with "has no recorded shape". Reuses the shared buildSegments memo table
  // across Triton, oneDNN Graph, and OpenVINO for both provisional=1 and post-prepass
  // provisional=0 builds (cutting place_ms on Kokoro/Piper from 30-71 ms to <1 ms).
  const std::vector<uint8_t>* slotInputsShapedPtr = nullptr;
  const std::vector<std::pair<int, int>>* slotFirstUnshapedInputPtr = nullptr;
  std::vector<uint8_t> localSlotInputsShaped;
  std::vector<std::pair<int, int>> localSlotFirstUnshapedInput;
  if (end > start) {
    const int nSlots = request.totalSlots > 0 ? request.totalSlots : (end + 1);
    const bool sharedHit =
        memoActive &&
        lookupBuildSegmentsInputShapeReachability(slots, request, nSlots, slotInputsShapedPtr,
                                                  slotFirstUnshapedInputPtr);
    if (!sharedHit && request.externalInputShapeInfos == nullptr && request.liveOutputSlots == nullptr) {
      int maxOutSlot = -1;
      for (int s = 0; s < nSlots; ++s) {
        const auto& w = slots[s].wiring;
        if (w.outputSlotIndices == nullptr) continue;
        for (int o = 0; o < w.numOutputs; ++o) {
          if (w.outputSlotIndices[o] > maxOutSlot) maxOutSlot = w.outputSlotIndices[o];
        }
      }
      std::vector<uint8_t> outHasShape(static_cast<size_t>(maxOutSlot + 1), 0);
      localSlotInputsShaped.assign(static_cast<size_t>(nSlots), 0);
      localSlotFirstUnshapedInput.assign(static_cast<size_t>(nSlots), {-1, 0});
      for (int s = 0; s < nSlots; ++s) {
        const NativeSlot& sl = slots[s];
        bool allIn = true;
        int badIn = -1;
        int badSrc = 0;
        for (int i = 0; i < sl.wiring.numInputs; ++i) {
          const int src = sl.wiring.inputSourceIndices != nullptr ? sl.wiring.inputSourceIndices[i] : 0;
          if (src < 0 || src > maxOutSlot || !outHasShape[static_cast<size_t>(src)]) {
            allIn = false;
            badIn = i;
            badSrc = src;
            break;
          }
        }
        localSlotInputsShaped[static_cast<size_t>(s)] = allIn ? 1 : 0;
        localSlotFirstUnshapedInput[static_cast<size_t>(s)] = {badIn, badSrc};
        if (sl.wiring.outputSlotIndices != nullptr) {
          const bool hasStaticAll =
              sl.shapeCache.staticOutputShapeInfos.size() >= static_cast<size_t>(sl.wiring.numOutputs);
          const bool canInfer = allIn && sl.ident.op != nullptr && !sl.hasValueDependentShape();
          for (int o = 0; o < sl.wiring.numOutputs; ++o) {
            const int outId = sl.wiring.outputSlotIndices[o];
            if (outId < 0 || outId > maxOutSlot) continue;
            const bool hasCached = static_cast<size_t>(o) < sl.shapeCache.cachedOutputShapes.size() &&
                                   sl.shapeCache.cachedOutputShapes[static_cast<size_t>(o)] != nullptr;
            const bool hasStatic = hasStaticAll && !sl.shapeCache.staticOutputShapeInfos[static_cast<size_t>(o)].empty();
            if (hasCached || hasStatic || canInfer) outHasShape[static_cast<size_t>(outId)] = 1;
          }
        }
      }
      slotInputsShapedPtr = &localSlotInputsShaped;
      slotFirstUnshapedInputPtr = &localSlotFirstUnshapedInput;
    }
  }
  DispatchShapeMemoGuard shapeMemoGuard(slots, request.totalSlots);
  for (int s = checkFrom; s <= end; ++s) {
    if (slotInputsShapedPtr != nullptr && static_cast<size_t>(s) < slotInputsShapedPtr->size() &&
        !(*slotInputsShapedPtr)[static_cast<size_t>(s)]) {
      if (firstRejection.empty()) {
        const auto bad = (*slotFirstUnshapedInputPtr)[static_cast<size_t>(s)];
        firstRejection = "slot " + std::to_string(s) + ": input " + std::to_string(bad.first) + " (source " +
                         std::to_string(bad.second) + ") has no recorded shape";
      }
      continue;
    }
    // First checked slot goes through backend.laneSlotRejection so recordLaneBackendName runs once;
    // subsequent same-device slots reuse the already-resolved profile directly.
    const std::string slotWhy =
        (s > checkFrom && engineName != nullptr && slots[s].targetDeviceId == startDevice)
            ? kernelLaneSlotRejection(engineName, profile, request, slots, s)
            : backend.laneSlotRejection(request, slots, s);
    if (slotWhy.empty()) {
      if (memoActive) recordBuildSegmentsMixedRange(slots, engineName, profile, request, start, s, s, firstRejection);
      return "";
    }
    if (firstRejection.empty()) firstRejection = "slot " + std::to_string(s) + ": " + slotWhy;
  }
  if (memoActive) recordBuildSegmentsMixedRange(slots, engineName, profile, request, start, end, -1, firstRejection);
  return "the lane admits no slot in [" + std::to_string(start) + "-" + std::to_string(end) +
         "] (first: " + firstRejection + ")";
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
