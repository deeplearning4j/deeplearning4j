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
// Shared dispatch / module / launch / cache logic for JIT graph backends
// (NVRTC, PTX). See JitGraphBackendCommon.h for the generated-kernel ABI.
//


#include <graph/gpu/JitGraphBackendCommon.h>
#include <graph/gpu/CapturedModuleRegistry.h>
#include <graph/CanonicalBindingLayout.h>
#include <array/ArrayOptions.h>
#include <array/DataBuffer.h>
#include <array/DataTypeUtils.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackendCommon.h>
#include <graph/profiling/OpTimingTracker.h>
#include <graph/gpu/GpuRuntimeStateBinding.h>
#include <graph/kernelspec/CompactionTemplates.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/kernelspec/StageLaunchSchedule.h>
#include <graph/kernelspec/StageSchedule.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <execution/KernelStatusRecord.h>
#include <execution/LaunchContext.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/common.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>

namespace sd {
namespace graph {

namespace {

NDArray* resolveBinding(int binding, NDArray** externalInputs, int numExternalInputs,
                        NDArray** outputSlots, int totalOutputSlots) {
  return planSourceArray(binding, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
}

std::vector<LongType> shapeOf(NDArray* array) {
  const int rank = array->rankOf();
  std::vector<LongType> shape(static_cast<size_t>(rank));
  for (int d = 0; d < rank; ++d) shape[d] = array->sizeAt(d);
  return shape;
}

std::string shapeString(const std::vector<LongType>& shape) {
  std::string s = "[";
  for (size_t d = 0; d < shape.size(); ++d) {
    if (d) s += ",";
    s += std::to_string(shape[d]);
  }
  return s + "]";
}

// Byte range [lo, hi) an array's own layout touches. The element-level low/high reach is
// kernelspec::stridedSpanOf (ADR-0141's StridedSpan, VendorTensorLayout.h) -- the same checked
// per-axis sum FusedKernelAbi's addressedElementSpan reads, instead of a second, unchecked private
// sum here. An extent-0 axis still means "touches nothing": that check runs first and stays local.
void byteRange(NDArray* array, uintptr_t& lo, uintptr_t& hi) {
  const auto base = reinterpret_cast<uintptr_t>(array->specialBuffer());
  const int rank = array->rankOf();
  for (int k = 0; k < rank; ++k) {
    if (array->sizeAt(k) <= 0) {
      lo = hi = base;
      return;
    }
  }
  const LongType* shapeOf = array->shapeOf();
  const LongType* stridesOf = array->stridesOf();
  const std::vector<LongType> shapeVec(shapeOf, shapeOf + rank);
  const std::vector<LongType> stridesVec(stridesOf, stridesOf + rank);
  const kernelspec::StridedSpan reach = kernelspec::stridedSpanOf(shapeVec, stridesVec);
  if (!reach.valid || reach.high == std::numeric_limits<LongType>::max())
    THROW_EXCEPTION("JitGraphBackendCommon: byteRange's strided span overflows a 64-bit element offset");
  const auto elem = static_cast<LongType>(array->sizeOfT());
  lo = base + static_cast<uintptr_t>(reach.low * elem);
  hi = base + static_cast<uintptr_t>((reach.high + 1) * elem);
}

// Same buffer, shape and strides: every element is the same element of both.
bool sameLayout(NDArray* a, NDArray* b) {
  if (a->specialBuffer() != b->specialBuffer() || a->rankOf() != b->rankOf()) return false;
  for (int d = 0; d < a->rankOf(); ++d)
    if (a->sizeAt(d) != b->sizeAt(d) || a->strideAt(d) != b->strideAt(d)) return false;
  return true;
}

bool hasZeroStride(NDArray* array) {
  for (int d = 0; d < array->rankOf(); ++d)
    if (array->sizeAt(d) > 1 && array->strideAt(d) == 0) return true;
  return false;
}

// The sealed view-producing slot of [start, end] that writes output binding
// `output`, or null.
const NativeSlot* sealedViewProducerOf(const NativeSlot* slots, int start, int end, int output) {
  for (int s = start; s <= end; ++s) {
    const NativeSlot& slot = slots[s];
    if (!slot.isViewCapableOp() || !slot.slotPhase.isSealed() || slot.wiring.inputSourceIndices == nullptr ||
        slot.wiring.outputSlotIndices == nullptr)
      continue;
    for (int o = 0; o < slot.wiring.numOutputs; ++o)
      if (slot.wiring.outputSlotIndices[o] == output) return &slot;
  }
  return nullptr;
}

// Output argument `o` is the view its sealed view-producing slot installed
// over one of that slot's own input arguments (its bytes lie inside that
// input's): the view places out[c] at in[g(c)]'s bytes, the element the
// slot's program reads for c, so every write rewrites the value it read.
bool identityViewWrite(const NativeSlot* slots, int start, int end, const std::vector<JitCompiledKernel::ArgMapping>& argMap,
                       const std::vector<NDArray*>& arrays, size_t o) {
  const NativeSlot* producer = sealedViewProducerOf(slots, start, end, argMap[o].slotIndex);
  if (producer == nullptr) return false;
  uintptr_t oLo = 0, oHi = 0;
  byteRange(arrays[o], oLo, oHi);
  for (size_t a = 0; a < argMap.size(); ++a) {
    if (a == o || argMap[a].isOutput || arrays[a] == nullptr) continue;
    bool ownInput = false;
    for (int i = 0; i < producer->wiring.numInputs; ++i)
      ownInput = ownInput || producer->wiring.inputSourceIndices[i] == argMap[a].slotIndex;
    if (!ownInput) continue;
    uintptr_t aLo = 0, aHi = 0;
    byteRange(arrays[a], aLo, aHi);
    if (aLo <= oLo && oHi <= aHi) return true;
  }
  return false;
}

}  // namespace

size_t jitKernelParamBytes(size_t tensorArguments, size_t scratchArguments) {
  return (tensorArguments + scratchArguments) * sizeof(void*) +
         tensorArguments * sizeof(LongType) * static_cast<size_t>(JIT_MAX_RANK);
}

// ---- Devices ----

int jitSlotDevice(const NativeSlot* slots, int slotIndex) {
  if (slots != nullptr && slotIndex >= 0 && slots[slotIndex].targetDeviceId >= 0) return slots[slotIndex].targetDeviceId;
  int device = -1;
  cudaError_t slotDeviceErr = cudaGetDevice(&device);
  if (slotDeviceErr != cudaSuccess) {
    // jitSlotDevice is only called from PtxGraphBackend/NvrtcGraphBackend::compileSegment,
    // both compile-time only (async precompile threads); never reached during capture.
    DebugHelper::clearExpectedCudaError(slotDeviceErr,
        "JitGraphBackendCommon.cu: jitSlotDevice cudaGetDevice failed");
    return -1;
  }
  return device;
}

int jitSmVersion(int deviceId) {
  if (deviceId < 0) return 0;
  int major = 0;
  int minor = 0;
  const cudaError_t majErr = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, deviceId);
  const cudaError_t minErr = majErr == cudaSuccess
      ? cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, deviceId)
      : cudaSuccess;
  if (majErr != cudaSuccess || minErr != cudaSuccess) {
    // jitSmVersion is only reached from compile-time/probe paths (PtxGraphBackend
    // compileSegment, NvrtcGraphBackend's post-capture-guard probe); never during capture.
    DebugHelper::clearExpectedCudaError(majErr != cudaSuccess ? majErr : minErr,
        "JitGraphBackendCommon.cu: jitSmVersion cudaDeviceGetAttribute failed");
    return 0;
  }
  return major * 10 + minor;
}

// Mapping sourced from LLVM NVPTX getMinPTXVersionForSM() (2026).
// NOTE: Blackwell numbering is non-monotonic in PTX requirements:
//   sm_110 (11.0 family, Jetson Thor) needs PTX 9.0
//   sm_120/121 (12.x family, RTX 50xx) needs PTX 8.7/8.8
//   sm_100/103 (10.x family, B100/B200/B300) needs PTX 8.6/8.8
// So we switch on the major version first, then the minor.
const char* jitPtxIsaForSm(int smVersion) {
  const int smMajor = smVersion / 10;
  const int smMinor = smVersion % 10;
  switch (smMajor) {
    case 12:  // Blackwell consumer (RTX 50xx): sm_120->8.7, sm_121->8.8
      return (smMinor >= 1) ? "8.8" : "8.7";
    case 11:  // Jetson Thor: sm_110->9.0
      return "9.0";
    case 10:  // Blackwell datacenter (B100/B200/B300): sm_100/101->8.6, sm_103->8.8
      return (smMinor >= 3) ? "8.8" : "8.6";
    case 9:   // Hopper: sm_90->7.8 (sm_90a needs 8.0 but we emit base sm_90)
      return "7.8";
    case 8:   // Ampere/Ada: sm_80->7.0, sm_86->7.1, sm_87->7.4, sm_88->9.0, sm_89->7.8
      if (smMinor >= 9) return "7.8";
      if (smMinor == 8) return "9.0";  // sm_88 (future arch, per LLVM)
      if (smMinor >= 7) return "7.4";
      if (smMinor >= 6) return "7.1";
      return "7.0";
    case 7:   // Volta/Turing: sm_70->6.0, sm_72->6.1, sm_75->6.3
      if (smMinor >= 5) return "6.3";
      if (smMinor >= 2) return "6.1";
      return "6.0";
    case 6:   // Pascal: sm_60/61/62->5.0
      return "5.0";
    default:  // Maxwell and older: sm_53->4.2, sm_50/52->4.1
      return (smMinor >= 3) ? "4.2" : "4.1";
  }
}

std::string jitDeviceProfile(const char* engine, int deviceId, kernelspec::DeviceProfile& out) {
  if (engine == nullptr) return "JIT device profile requested for no engine";
  if (deviceId < 0) return std::string(engine) + " lane: the slot has no CUDA device (no placement, no current device)";

  static std::mutex profilesMtx;
  static std::map<std::pair<std::string, int>, kernelspec::DeviceProfile> profiles;
  const std::pair<std::string, int> key{std::string(engine), deviceId};
  {
    std::lock_guard<std::mutex> lock(profilesMtx);
    auto it = profiles.find(key);
    if (it != profiles.end()) {
      out = it->second;
      return "";
    }
  }

  // A host-side property query (no stream or device synchronization).
  cudaDeviceProp props;
  const cudaError_t status = cudaGetDeviceProperties(&props, deviceId);
  if (status != cudaSuccess) {
    // jitDeviceProfile is reachable from PtxGraphBackend::isAvailable (no explicit
    // streamIsBeingCaptured guard there, unlike NvrtcGraphBackend); record rather than throw.
    DebugHelper::clearExpectedCudaErrorNoexcept(status,
        "JitGraphBackendCommon.cu: jitDeviceProfile cudaGetDeviceProperties failed");
    return std::string(engine) + " lane: cudaGetDeviceProperties(" + std::to_string(deviceId) +
           ") failed: " + cudaGetErrorString(status);
  }
  kernelspec::DeviceProfile profile;
  profile.engine = engine;
  profile.ordinal = deviceId;
  const int sm = props.major * 10 + props.minor;
  // The ONE sm -> capability derivation shared with the Triton lane's
  // NVIDIA-target case (TritonGraphBackend.cpp's tritonDeviceProfile); see
  // DeviceProfile.h. Sets deviceId to the bare "cuda:sm_<NN>" form; the PTX
  // engine appends its ":ptxX.X" ISA suffix below.
  kernelspec::applyCudaSmCapabilities(props.major, props.minor, profile);
  if (profile.engine == kernelspec::kEnginePtx) profile.deviceId += std::string(":ptx") + jitPtxIsaForSm(sm);
  profile.acceleratorName = props.name;
  profile.subgroupSize = props.warpSize;
  profile.maxWorkgroupSize = props.maxThreadsPerBlock;
  // The device's real grid-dim-x ceiling (kernelspec::ScheduleLimits::maxGroupCountX,
  // StageSchedule.h's stageGeometry/stageSchedule): previously left at the struct's 0
  // ("not queried") default, which StageSchedule.h's own callers treat as "unknown" and clamp
  // to a floor of 1 -- correct for Vulkan/SPIR-V's conservative fallback, but 1 would silently
  // serialize every CUDA JIT launch onto a single block if ever read that way. jitExecuteSegment
  // now reads this field (ADR-0162), so it must be the device's own value, not left unqueried.
  profile.maxGroupCountX = static_cast<LongType>(props.maxGridSize[0]);
  // 32-bit registers available to one block (DeviceProfile::registerFileBytes).
  profile.registerFileBytes = static_cast<LongType>(props.regsPerBlock) * 4;
  // Prefer the opt-in shared-memory ceiling (the device's actual capability
  // once a kernel requests cudaFuncAttributeMaxDynamicSharedMemorySize),
  // matching the Triton lane's tritonDeviceProfile; cudaDeviceProp::
  // sharedMemPerBlock alone under-reports this for sm_80+ (e.g. Ampere's
  // static default is 48 KiB, but opt-in is up to ~163 KiB).
  // kernelspec::applyCudaSharedMemoryBudget (DeviceProfile.h/.cpp) is the shared
  // query this lane and any future CUDA-only caller can reuse; see its own doc
  // comment for why the Triton lane keeps its own tritonCudaDeviceGetAttribute-
  // based version instead. Falls back to props.sharedMemPerBlock (already in
  // hand) only if that helper's own two-tier query both fail.
  kernelspec::applyCudaSharedMemoryBudget(deviceId, profile);
  if (profile.sharedMemoryBytes <= 0) {
    profile.sharedMemoryBytes = static_cast<LongType>(props.sharedMemPerBlock);
  }

  std::lock_guard<std::mutex> lock(profilesMtx);
  profiles.emplace(key, profile);
  out = profile;
  return "";
}

void jitRegisterDeviceProfiles(const char* engine) {
  if (engine == nullptr) return;
  static std::mutex registeredMtx;
  static std::unordered_set<std::string> registeredEngines;
  std::lock_guard<std::mutex> lock(registeredMtx);
  if (registeredEngines.count(engine) != 0) return;
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) {
    // Same reachability as jitDeviceProfile above (PtxGraphBackend::isAvailable calls
    // jitRegisterDeviceProfiles with no streamIsBeingCaptured guard); record rather than throw.
    DebugHelper::clearExpectedCudaErrorNoexcept(status,
        "JitGraphBackendCommon.cu: jitRegisterDeviceProfiles cudaGetDeviceCount failed");
    DSP_DIAG(BACKEND, "%s lane: no CUDA device enumerated: %s", engine, cudaGetErrorString(status));
    return;
  }
  // One profile per ordinal, each from that device's own properties, so a
  // heterogeneous machine (different sm per ordinal) admits per device. A
  // failed query must remain retryable: sealing the engine before every
  // ordinal succeeded permanently removes that device from admission.
  bool complete = count > 0;
  for (int device = 0; device < count; ++device) {
    kernelspec::DeviceProfile profile;
    const std::string reason = jitDeviceProfile(engine, device, profile);
    if (!reason.empty()) {
      DSP_DIAG(BACKEND, "%s lane: device %d has no profile: %s", engine, device, reason.c_str());
      complete = false;
      continue;
    }
    kernelspec::registerDeviceProfile(profile.engine, profile);
  }
  if (complete) registeredEngines.insert(engine);
}

void jitAppendIeeeCompileOptions(std::vector<const char*>& options) {
  options.push_back("--ftz=false");
  options.push_back("--prec-div=true");
  options.push_back("--prec-sqrt=true");
  // libdevice is compiled with native CUDA's contraction policy, which is
  // --fmad=false (CudaConfiguration.cmake; ADR-0141 NativeFmaPolicy SEPARATE):
  // the same flag gives libdevice's polynomial evaluation (POW, EXP, ...) the
  // roundings native's own kernels get. The ExprOp lane's authored arithmetic
  // is explicit *_rn instructions either way.
  options.push_back("--fmad=false");
}

std::string jitGetComputeArch() {
  int device = 0;
  cudaError_t computeArchErr = cudaGetDevice(&device);
  if (computeArchErr != cudaSuccess) {
    // jitGetComputeArch is only reached from compile-time/probe paths (same call
    // graph as jitSmVersion above); never during capture.
    DebugHelper::clearExpectedCudaError(computeArchErr,
        "JitGraphBackendCommon.cu: jitGetComputeArch cudaGetDevice failed");
    return "";
  }
  const int sm = jitSmVersion(device);
  // Use sm_XX (not compute_XX) so NVRTC generates CUBIN directly.
  // This avoids PTX version mismatch between toolkit and driver
  // (e.g., NVRTC 12.9 emits PTX 8.8 but driver 570.x only JITs PTX <= 8.7).
  return sm == 0 ? std::string() : "sm_" + std::to_string(sm);
}

// ---- Segments ----

std::string jitDispatchSegment(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                               NativeSlot* slots, int start, int end, int totalSlots, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                               const int* requestedOutputSlotIndices, int numRequestedOutputs,
                               std::vector<kernelspec::RowDispatch>& members,
                               std::vector<LongType>& publishedOutputs) {
  members.clear();
  publishedOutputs.clear();
  if (slots == nullptr || start < 0 || end < start) return "JIT dispatch requires concrete segment wiring";
  // Consumers outside the segment decide which outputs must be written; an
  // unknown slot count could drop an output a later op reads.
  if (totalSlots <= end)
    return "JIT dispatch requires the plan's total slot count (got " + std::to_string(totalSlots) +
           " for a segment ending at slot " + std::to_string(end) + ")";
  for (int si = start; si <= end; ++si) {
    members.push_back(dispatchLaneSlot(device, request, slots, si, totalSlots, outputSlots, totalOutputSlots,
                                       externalInputs, numExternalInputs));
    const kernelspec::RowDispatch& dispatch = members.back();
    if (!dispatch.hasProgram())
      return "slot " + std::to_string(si) + " ('" + slots[si].ident.opName + "') runs native: " +
             (dispatch.nativeReason.empty() ? std::string("no primitive program") : dispatch.nativeReason);
  }

  std::unordered_set<int> requested;
  if (requestedOutputSlotIndices != nullptr)
    for (int r = 0; r < numRequestedOutputs; ++r) requested.insert(requestedOutputSlotIndices[r]);
  for (int si = start; si <= end; ++si) {
    const auto& wiring = slots[si].wiring;
    if (wiring.outputSlotIndices == nullptr) continue;
    for (int o = 0; o < wiring.numOutputs; ++o) {
      const int out = wiring.outputSlotIndices[o];
      if (out < 0) continue;
      bool consumedAnywhere = false;
      bool consumedOutside = false;
      for (int j = 0; j < totalSlots && !consumedOutside; ++j) {
        const auto& reader = slots[j].wiring;
        if (reader.inputSourceIndices == nullptr) continue;
        for (int k = 0; k < reader.numInputs; ++k) {
          if (reader.inputSourceIndices[k] != out) continue;
          consumedAnywhere = true;
          if (j < start || j > end) {
            consumedOutside = true;
            break;
          }
        }
      }
      // A terminal output is published unless the plan elided it (ADR-0141, kernelspec::liveSlotOutputElided).
      const bool terminal = !consumedAnywhere &&
                            !kernelspec::liveSlotOutputElided(slots[si], o, externalInputs, numExternalInputs,
                                                              outputSlots, totalOutputSlots, "jitDispatchSegment");
      if (requested.count(out) != 0 || consumedOutside || terminal)
        publishedOutputs.push_back(static_cast<LongType>(out));
    }
  }
  if (publishedOutputs.empty()) return "segment produces no externally visible output";
  return "";
}

// Control-flow and identity producers forward a value unchanged, so the shape
// info of their output is that of the value they forward. Neither carries a
// shape-cache entry of its own (the shape pre-pass computes no shape function
// for them), and a Switch's untaken output is nulled every iteration
// ("cf-switch-dead"); after a loop exits, the true-branch output a body op
// reads is null. Without following the forwarded value, a body op reading a
// Switch output has no resolvable dtype at compile time, although that dtype
// is fixed for the whole loop.
//   Switch:               input 0 is the data, input 1 the predicate.
//   Merge:                every input is an alternative of the same value.
//   Enter, Exit, NextIteration, LoopCond, identity: input 0.
// visitedSteps breaks the Merge <- NextIteration <- ... <- Switch <- Merge
// loop-carried cycle.
static const LongType* jitResolveBindingShapeInfoFrom(int binding, NativeSlot* slots, int numSlots,
                                                      NDArray** externalInputs, int numExternalInputs,
                                                      NDArray** outputSlots, int totalOutputSlots,
                                                      std::vector<char>& visitedSteps) {
  NDArray* array = resolveBinding(binding, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  if (array != nullptr) return array->shapeInfo();
  // External inputs are caller-owned arrays with no producing slot: a missing
  // one has no fallback.
  if (binding < 0 || slots == nullptr || numSlots <= 0) return nullptr;
  const int producerStep = dsp::findProducingStepForOutputSlot(slots, numSlots, binding);
  if (producerStep < 0) return nullptr;
  const NativeSlot& producer = slots[producerStep];
  const auto& producerWiring = producer.wiring;
  const auto& cache = producer.shapeCache;
  for (int o = 0; o < producerWiring.numOutputs; ++o) {
    if (producerWiring.outputSlotIndices[o] != binding) continue;
    if (o < static_cast<int>(cache.cachedOutputShapes.size()) && cache.cachedOutputShapes[o] != nullptr)
      return cache.cachedOutputShapes[o];
    break;
  }
  if (producer.cf.controlFlowType == CF_NONE && !producer.isIdentityOp()) return nullptr;
  if (visitedSteps[static_cast<size_t>(producerStep)] != 0) return nullptr;
  visitedSteps[static_cast<size_t>(producerStep)] = 1;
  const int forwardedInputs =
      producer.cf.controlFlowType == CF_MERGE ? producerWiring.numInputs : (producerWiring.numInputs > 0 ? 1 : 0);
  for (int i = 0; i < forwardedInputs; ++i) {
    const LongType* forwarded =
        jitResolveBindingShapeInfoFrom(producerWiring.inputSourceIndices[i], slots, numSlots, externalInputs,
                                       numExternalInputs, outputSlots, totalOutputSlots, visitedSteps);
    if (forwarded != nullptr) return forwarded;
  }
  return nullptr;
}

static const LongType* jitResolveBindingShapeInfo(int binding, NativeSlot* slots, int numSlots,
                                                  NDArray** externalInputs, int numExternalInputs,
                                                  NDArray** outputSlots, int totalOutputSlots) {
  std::vector<char> visitedSteps(static_cast<size_t>(slots != nullptr && numSlots > 0 ? numSlots : 0), 0);
  return jitResolveBindingShapeInfoFrom(binding, slots, numSlots, externalInputs, numExternalInputs, outputSlots,
                                        totalOutputSlots, visitedSteps);
}

bool jitResolveBindingDtype(int binding, NativeSlot* slots, int numSlots, NDArray** externalInputs,
                            int numExternalInputs, NDArray** outputSlots, int totalOutputSlots, DataType& outDtype) {
  const LongType* shapeInfo = jitResolveBindingShapeInfo(binding, slots, numSlots, externalInputs, numExternalInputs,
                                                         outputSlots, totalOutputSlots);
  if (shapeInfo == nullptr) return false;
  outDtype = ArrayOptions::dataType(shapeInfo);
  return true;
}

std::vector<int> JitCompiledKernel::bakedRowBindings() const {
  std::vector<int> rows;
  rows.reserve(argMap.size());
  for (const ArgMapping& am : argMap)
    rows.push_back(am.runtimeStateIndex >= 0 || am.rangeShapeTable || am.statusRecord ? kNoPlanBinding : am.slotIndex);
  return rows;
}

LongType jitSegmentBindingFingerprint(NativeSlot* slots, int start, int end, NDArray** externalInputs,
                                      int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                      int numSlots, const std::string& deviceProfileKey,
                                      const std::vector<kernelspec::RowDispatch>* compilationContext,
                                      const JitCompiledKernel* bakedBy) {
  // Order-dependent FNV-1a fold over everything the module text bakes.
  LongType h = 1469598103934665603LL;  // FNV-1a 64-bit offset basis
  auto append = [&](uint64_t word) {
    h = static_cast<LongType>((static_cast<uint64_t>(h) ^ word) * 1099511628211ULL);
  };
  for (char c : deviceProfileKey) append(static_cast<uint64_t>(static_cast<unsigned char>(c)));
  // ADR-0194 R4: each extent folds as canonicalExtent under the module's own record. Null or
  // every() folds every extent as itself: the fingerprint before R4, bit for bit.
  const bool projects = bakedBy != nullptr && !bakedBy->baked.everyExtent;
  const std::vector<int> rowBindings = projects ? bakedBy->bakedRowBindings() : std::vector<int>();
  auto foldShape = [&](const LongType* shapeInfo, int binding) {
    if (shapeInfo == nullptr) {
      append(0);
      return;
    }
    append(static_cast<uint64_t>(ArrayOptions::dataType(shapeInfo)) + 1);
    const int rank = shape::rank(shapeInfo);
    append(static_cast<uint64_t>(rank));
    const LongType* extents = shape::shapeOf(shapeInfo);
    for (int d = 0; d < rank; ++d) {
      const LongType extent =
          projects ? canonicalExtent(extents[d], bindingBakes(bakedBy->baked, rowBindings, binding,
                                                              static_cast<size_t>(d), BakedExtentDeclaration::kExtent))
                   : extents[d];
      append(static_cast<uint64_t>(extent));
    }
  };
  auto fold = [&](int binding) {
    foldShape(jitResolveBindingShapeInfo(binding, slots, numSlots, externalInputs, numExternalInputs, outputSlots,
                                         totalOutputSlots),
              binding);
  };
  if (!slots || start < 0 || end < start) return h;
  for (int si = start; si <= end; ++si) {
    // The kernel text bakes each slot's op and frozen arguments (KernelSpec
    // scalar params, contract constants), while the backend cache is shared by
    // every plan: the slot range and shape key alone name neither.
    append(static_cast<uint64_t>(slots[si].ident.opHash));
    append(static_cast<uint64_t>(slots[si].legacy.legacyOpType));
    append(static_cast<uint64_t>(slots[si].legacy.legacyOpNum));
    const auto& args = slots[si].args;
    std::vector<LongType> liveIArgs;
    if (args.numIArgs > 0) liveIArgs.assign(args.iArgs, args.iArgs + args.numIArgs);
    std::vector<double> liveTArgs;
    if (args.numTArgs > 0) liveTArgs.assign(args.tArgs, args.tArgs + args.numTArgs);
    if (compilationContext != nullptr && static_cast<size_t>(si - start) < compilationContext->size()) {
      auto dispatch = compilationContext->at(static_cast<size_t>(si - start));
      dispatch.slot.iArgs = liveIArgs;
      dispatch.slot.tArgs = liveTArgs;
      // ADR-0194: runtime IArgs and BOUND_WORDS tArgs enter as their compilation classes only.
      const kernelspec::SlotDescriptor compiled = kernelspec::compilationSlotDescriptor(dispatch);
      liveIArgs = compiled.iArgs;
      liveTArgs = compiled.tArgs;
    }
    append(static_cast<uint64_t>(liveIArgs.size()));
    for (LongType arg : liveIArgs) append(static_cast<uint64_t>(arg));
    append(static_cast<uint64_t>(liveTArgs.size()));
    for (const double value : liveTArgs) {
      uint64_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      append(bits);
    }
    append(static_cast<uint64_t>(args.numBArgs));
    for (int i = 0; i < args.numBArgs; ++i) append(args.bArgs[i] ? 1u : 0u);
    append(static_cast<uint64_t>(args.numDArgs));
    for (int i = 0; i < args.numDArgs; ++i) append(static_cast<uint64_t>(args.dArgs[i]));
    const auto& wiring = slots[si].wiring;
    append(static_cast<uint64_t>(wiring.numInputs));
    if (wiring.inputSourceIndices != nullptr)
      for (int i = 0; i < wiring.numInputs; ++i) {
        append(static_cast<uint64_t>(wiring.inputSourceIndices[i]));
        fold(wiring.inputSourceIndices[i]);
      }
    append(static_cast<uint64_t>(wiring.numOutputs));
    // A data-dependent output folds the shape its program is built at
    // (kernelspec::dataDependentOutputProgramShapeInfo, the shape describeSlot
    // bound): its live array is absent before the first launch and holds the
    // previous execution's count after a shrink, so compile and execution
    // would never fold one shape for it.
    std::vector<NDArray*> inputArrays;
    std::vector<const LongType*> inputShapes;
    if (slots[si].hasDynamicOutputSize() && wiring.inputSourceIndices != nullptr) {
      for (int i = 0; i < wiring.numInputs; ++i) {
        const int src = wiring.inputSourceIndices[i];
        inputArrays.push_back(resolveBinding(src, externalInputs, numExternalInputs, outputSlots, totalOutputSlots));
        inputShapes.push_back(jitResolveBindingShapeInfo(src, slots, numSlots, externalInputs, numExternalInputs,
                                                         outputSlots, totalOutputSlots));
      }
    }
    if (wiring.outputSlotIndices != nullptr)
      for (int o = 0; o < wiring.numOutputs; ++o) {
        append(static_cast<uint64_t>(wiring.outputSlotIndices[o]));
        const LongType* programShape = nullptr;
        if (slots[si].hasDynamicOutputSize()) {
          std::string reason;
          programShape = kernelspec::dataDependentOutputProgramShapeInfo(slots[si], inputArrays, inputShapes, o,
                                                                         reason);
        }
        if (programShape != nullptr) foldShape(programShape, wiring.outputSlotIndices[o]);
        else fold(wiring.outputSlotIndices[o]);
      }
  }
  return h;
}

// ---- Stage launch list ----

std::string jitStageLaunchList(const std::vector<JitStageKernel>& kernels,
                               const std::vector<kernelspec::KernelStageLoop>& loops, size_t declaredStages,
                               std::vector<JitStageKernel>& launchList) {
  launchList.clear();
  if (kernels.size() != declaredStages)
    return "the module holds " + std::to_string(kernels.size()) + " stage kernels for " +
           std::to_string(declaredStages) + " declared stages";
  kernelspec::KernelStages program;
  program.stages.reserve(kernels.size());
  for (const JitStageKernel& kernel : kernels) program.stages.push_back(kernel.stage);
  program.loops = loops;
  std::vector<size_t> order;
  const std::string nesting = kernelspec::stageLaunchOrder(program, order);
  if (!nesting.empty()) return nesting;
  launchList.reserve(order.size());
  for (const size_t k : order) {
    if (k >= kernels.size())
      return "the stage launch order names kernel " + std::to_string(k) + " of " + std::to_string(kernels.size());
    launchList.push_back(kernels[k]);
  }
  return "";
}

// ---- Module arguments and scratch ----

std::string jitBindModuleArguments(JitCompiledKernel& kernel, const std::vector<kernelspec::SlotOperand>& inputs,
                                   const std::vector<kernelspec::SlotOperand>& outputs,
                                   const std::vector<kernelspec::KernelScratch>& scratch,
                                   const std::vector<kernelspec::DispatchKernel::RuntimeStateSource>& runtimeStateSources) {
  kernel.argMap.clear();
  size_t runtimeStateArgument = 0;
  auto bind = [&](const kernelspec::SlotOperand& operand, bool isOutput, size_t ordinal) -> std::string {
    const std::string which = std::string(isOutput ? "output " : "input ") + std::to_string(ordinal);
    if (operand.shape.size() > static_cast<size_t>(JIT_MAX_RANK))
      return "kernel " + which + " has rank " + std::to_string(operand.shape.size()) + "; the JIT ABI holds " +
             std::to_string(JIT_MAX_RANK) + " strides";
    if (operand.role == kernelspec::OperandRole::RUNTIME_STATE) {
      if (isOutput) return "kernel " + which + " is a runtime state operand; runtime state is read-only";
      if (operand.strides.size() != operand.shape.size())
        return "kernel " + which + " has no complete runtime-state stride descriptor";
      const size_t source = runtimeStateArgument++;
      if (source >= runtimeStateSources.size())
        return "kernel " + which + " is a runtime state operand the dispatch kernel names no source for";
      JitCompiledKernel::ArgMapping am;
      if (runtimeStateSources[source].rangeShapeTable()) {
        am.rangeShapeTable = true;
      } else {
        am.runtimeMember = runtimeStateSources[source].member;
        am.runtimeStateIndex = runtimeStateSources[source].state;
      }
      am.dtype = operand.type;
      am.shape = operand.shape;
      am.runtimeStrides = operand.strides;
      kernel.argMap.push_back(std::move(am));
      return "";
    }
    // The kernel status record (RowDispatch::kernelStatus): no plan array, so
    // its operand id never becomes a binding.
    if (operand.role == kernelspec::OperandRole::STATUS_RECORD) {
      if (isOutput) return "kernel " + which + " is a kernel status record; the record is a kernel input";
      if (operand.strides.size() != operand.shape.size())
        return "kernel " + which + " has no complete kernel status record stride descriptor";
      JitCompiledKernel::ArgMapping am;
      am.statusRecord = true;
      am.dtype = operand.type;
      am.shape = operand.shape;
      am.runtimeStrides = operand.strides;
      kernel.argMap.push_back(std::move(am));
      return "";
    }
    if (operand.id == kernelspec::SlotOperand::kUnwiredOperand) return "kernel " + which + " is not wired to the plan";
    JitCompiledKernel::ArgMapping am;
    am.slotIndex = static_cast<int>(operand.id);
    am.isOutput = isOutput;
    am.dtype = operand.type;
    am.liveType = operand.liveType;
    am.shape = operand.shape;
    kernel.argMap.push_back(std::move(am));
    return "";
  };
  for (size_t i = 0; i < inputs.size(); ++i) {
    const std::string reason = bind(inputs[i], false, i);
    if (!reason.empty()) return reason;
  }
  for (size_t k = 0; k < outputs.size(); ++k) {
    const std::string reason = bind(outputs[k], true, k);
    if (!reason.empty()) return reason;
  }
  if (runtimeStateArgument != runtimeStateSources.size())
    return "the dispatch kernel names " + std::to_string(runtimeStateSources.size()) +
           " runtime state sources; the module binds " + std::to_string(runtimeStateArgument);
  kernel.scratch = scratch;
  return "";
}

// ADR-0144/G1: shared by NvrtcGraphBackend.cu and PtxGraphBackend.cu's
// compileSegment, mirroring TritonGraphBackend_compile.cu's identical
// single-member compactionTotalScratch computation exactly -- one
// computation, not two per-lane copies.
void jitRecordCompactionTotalScratch(JitCompiledKernel& kernel, const std::vector<kernelspec::RowDispatch>& members,
                                     const std::vector<kernelspec::KernelScratch>& scratch) {
  kernel.compactionTotalScratch = -1;
  kernel.compactionTotalByteOffset = 0;
  if (members.size() != 1 || members.front().compaction.kind == kernelspec::KernelSpec::CompactionKind::NONE) return;
  const kernelspec::CompactionTotalScratch total = kernelspec::compactionTotalScratch(members.front().compaction);
  if (!total.valid || total.buffer < 0 || total.buffer >= static_cast<int>(scratch.size())) return;
  kernel.compactionTotalScratch = total.buffer;
  kernel.compactionTotalByteOffset =
      static_cast<size_t>(total.element) * DataTypeUtils::sizeOfElement(scratch[static_cast<size_t>(total.buffer)].type);
}

// jitLookupCompactionTotalScratch (declared in JitGraphBackendCommon.h) is
// defined further below, right after the JitScratchOwner struct it reads --
// that type is only forward-declared up here.

// ADR-0144 (coordinator review FIX 2, reused verbatim from Triton's own
// per-device-event design): one event PER DEVICE, lazily created while that
// device is current, reused for every later data-dependent-extent count
// readback this thread performs against that same device. The pinned host
// word stays single per thread (pinned memory is valid as a cudaMemcpyAsync
// destination from any device's stream under CUDA's Unified Virtual
// Addressing); never freed, matching this translation unit's existing
// shutdown-ordering posture for other persistent device/host caches.
namespace {
thread_local LongType* tl_jitCompactionCountHostPinned = nullptr;
thread_local std::vector<cudaEvent_t> tl_jitCompactionCountEventsByDevice;

bool ensureJitCompactionCountStaging(int device, cudaEvent_t& outEvent) {
  outEvent = nullptr;
  if (device < 0) {
    DSP_DIAG(EXECUTE, "ADR-0144 count readback: cudaGetDevice reported a negative device");
    return false;
  }
  if (tl_jitCompactionCountHostPinned == nullptr) {
    cudaError_t allocErr = cudaHostAlloc(reinterpret_cast<void**>(&tl_jitCompactionCountHostPinned),
                                         sizeof(LongType), cudaHostAllocDefault);
    if (allocErr != cudaSuccess) {
      DSP_DIAG(EXECUTE, "ADR-0144 count readback: cudaHostAlloc failed: %s", cudaGetErrorString(allocErr));
      tl_jitCompactionCountHostPinned = nullptr;
      return false;
    }
  }
  if (tl_jitCompactionCountEventsByDevice.size() <= static_cast<size_t>(device)) {
    tl_jitCompactionCountEventsByDevice.resize(static_cast<size_t>(device) + 1, nullptr);
  }
  if (tl_jitCompactionCountEventsByDevice[device] == nullptr) {
    cudaEvent_t created = nullptr;
    cudaError_t eventErr = cudaEventCreateWithFlags(&created, cudaEventDisableTiming);
    if (eventErr != cudaSuccess) {
      DSP_DIAG(EXECUTE, "ADR-0144 count readback: cudaEventCreate failed on device %d: %s", device,
               cudaGetErrorString(eventErr));
      return false;
    }
    tl_jitCompactionCountEventsByDevice[device] = created;
  }
  outEvent = tl_jitCompactionCountEventsByDevice[device];
  return true;
}
}  // namespace

// NativeDynamicShapePlan_cuda.cu: counts a host wait against the executing plan.
void noteActivePlanHostWait();

bool jitReadBackCompactionCount(const void* deviceCountWord, void* stream, LongType& outCount, std::string& reason) {
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    reason = "ADR-0144 count readback: cudaGetDevice failed";
    return false;
  }
  cudaEvent_t event = nullptr;
  if (!ensureJitCompactionCountStaging(device, event)) {
    reason = "ADR-0144 count readback: could not stage the pinned host word/event for device " +
             std::to_string(device);
    return false;
  }
  cudaStream_t cudaStream = reinterpret_cast<cudaStream_t>(stream);
  cudaError_t copyErr = cudaMemcpyAsync(tl_jitCompactionCountHostPinned, deviceCountWord, sizeof(LongType),
                                        cudaMemcpyDeviceToHost, cudaStream);
  if (copyErr != cudaSuccess) {
    reason = std::string("ADR-0144 count readback: cudaMemcpyAsync failed: ") + cudaGetErrorString(copyErr);
    return false;
  }
  cudaError_t recordErr = cudaEventRecord(event, cudaStream);
  if (recordErr != cudaSuccess) {
    reason = std::string("ADR-0144 count readback: cudaEventRecord failed: ") + cudaGetErrorString(recordErr);
    return false;
  }
  noteActivePlanHostWait();
  cudaError_t syncErr = cudaEventSynchronize(event);
  if (syncErr != cudaSuccess) {
    reason = std::string("ADR-0144 count readback: cudaEventSynchronize failed: ") + cudaGetErrorString(syncErr);
    return false;
  }
  outCount = *tl_jitCompactionCountHostPinned;
  return true;
}

void jitDiagModuleText(const char* backend, int start, int end, const std::string& text) {
  if (!DSP_DIAG_ENABLED(JIT) || DspDiagnostics::getInstance().getLevel() < DSP_LEVEL_FULL) return;
  size_t from = 0;
  int line = 1;
  while (from < text.size()) {
    size_t to = text.find('\n', from);
    if (to == std::string::npos) to = text.size();
    DSP_DIAG(JIT, "%s: segment [%d-%d] text %4d| %s", backend, start, end, line++,
             text.substr(from, to - from).c_str());
    from = to + 1;
  }
}

std::string jitBindRuntimeState(JitCompiledKernel& kernel, const std::vector<kernelspec::RowDispatch>& members,
                                int startSlot, int deviceId,
                                const kernelspec::DispatchKernel* dispatchKernel) {
  if (!kernel.runtime.empty() || kernel.rangeShapeTable.storage != nullptr)
    return "the module's runtime state is already bound";
  size_t rangeTableArguments = 0;
  for (const auto& am : kernel.argMap)
    if (am.rangeShapeTable) ++rangeTableArguments;
  if (rangeTableArguments > 1) return "the module binds more than one range SHAPE_TABLE argument";
  const bool hasRangeTable = rangeTableArguments == 1;

  std::vector<JitCompiledKernel::RuntimeMember> runtime(members.size());
  std::vector<std::vector<bool>> bound(members.size());
  size_t declared = 0;
  for (size_t m = 0; m < members.size(); ++m) {
    const auto& dispatch = members[m];
    const std::string slotName = "slot " + std::to_string(startSlot + static_cast<int>(m));
    if (!dispatch.runtimeState.empty()) {
      if (dispatch.runtimeStateContents.size() != dispatch.runtimeState.size())
        return slotName + ": runtime-state operands and central content descriptors differ";
      if (members.size() != 1 && kernelspec::dispatchDrawsRuntimeState(dispatch))
        return "a stateful draw needs its own dispatch; the module holds " + std::to_string(members.size()) +
               " members";
    }
    GpuRuntimeStateBinding binding;
    const std::string reason = gpuResolveRuntimeStateBinding(dispatch, binding);
    if (!reason.empty()) return slotName + ": " + reason;
    if (dispatch.runtimeState.empty()) continue;
    size_t memberDeclared = 0;
    for (size_t s = 0; s < dispatch.runtimeState.size(); ++s) {
      if (hasRangeTable &&
          kernelspec::runtimeStateContent(dispatch, s) == kernelspec::RuntimeStateContent::SHAPE_TABLE)
        continue;
      ++memberDeclared;
    }
    if (memberDeclared == 0) continue;
    declared += memberDeclared;
    bound[m].assign(dispatch.runtimeState.size(), false);
    runtime[m].binding = binding;
    runtime[m].slot = startSlot + static_cast<int>(m);
  }
  // Every module runtime argument reads either the unified range SHAPE_TABLE
  // (ADR-0194 R1) or one declared non-table operand of its member, with that
  // operand's central dtype/shape/strides, and every declared operand is read
  // exactly once.
  size_t stateArguments = 0;
  for (const auto& am : kernel.argMap) {
    if (am.rangeShapeTable) {
      if (dispatchKernel == nullptr || dispatchKernel->shapeTableInput < 0 ||
          static_cast<size_t>(dispatchKernel->shapeTableInput) >= dispatchKernel->inputs.size())
        return "module binds a range SHAPE_TABLE argument without a range kernel table descriptor";
      const auto& operand = dispatchKernel->inputs[static_cast<size_t>(dispatchKernel->shapeTableInput)];
      if (operand.role != kernelspec::OperandRole::RUNTIME_STATE || am.dtype != operand.type ||
          am.shape != operand.shape || am.runtimeStrides != operand.strides)
        return "module range SHAPE_TABLE argument differs from its central descriptor";
      continue;
    }
    if (am.runtimeStateIndex < 0) continue;
    ++stateArguments;
    if (am.runtimeMember < 0 || static_cast<size_t>(am.runtimeMember) >= members.size())
      return "module runtime-state argument names member " + std::to_string(am.runtimeMember) +
             " outside the module's " + std::to_string(members.size());
    const size_t member = static_cast<size_t>(am.runtimeMember);
    const auto& dispatch = members[member];
    const size_t index = static_cast<size_t>(am.runtimeStateIndex);
    if (index >= dispatch.runtimeState.size())
      return dispatch.runtimeState.empty() ? "the module binds a runtime state argument no member declares"
                                           : "module runtime-state ordinal is outside the central dispatch";
    if (bound[member].empty() || bound[member][index])
      return "module binds runtime-state operand " + std::to_string(index) + " of member " + std::to_string(member) +
             " twice";
    bound[member][index] = true;
    const auto& operand = dispatch.runtimeState[index];
    if (operand.role != kernelspec::OperandRole::RUNTIME_STATE || am.dtype != operand.type ||
        am.shape != operand.shape || am.runtimeStrides != operand.strides)
      return "module runtime-state argument " + std::to_string(index) + " differs from its central descriptor";
  }
  if (stateArguments != declared) return "module runtime-state argument count differs from the central dispatch";
  if (declared == 0 && !hasRangeTable) return "";
  if (declared > 0) {
    for (auto& member : runtime) {
      if (member.slot < 0) continue;
      const std::string prepared = gpuPrepareRuntimeStateBinding(member.binding, deviceId);
      if (!prepared.empty()) {
        for (auto& done : runtime) gpuReleaseRuntimeStateBinding(done.binding);
        return prepared;
      }
    }
  }
  if (hasRangeTable) {
    std::vector<int> memberSlots;
    memberSlots.reserve(members.size());
    for (size_t m = 0; m < members.size(); ++m) memberSlots.push_back(startSlot + static_cast<int>(m));
    const std::string prepared =
        gpuPrepareRangeShapeTable(kernel.rangeShapeTable, members, *dispatchKernel, memberSlots, deviceId);
    if (!prepared.empty()) {
      for (auto& done : runtime) gpuReleaseRuntimeStateBinding(done.binding);
      return prepared;
    }
  }
  if (declared > 0) kernel.runtime = std::move(runtime);
  return "";
}

struct JitScratchOwner {
  std::vector<JitScratchSet> sets;
};

// ADR-0144/G1: the device-specific seam NVRTC's and PTX's
// DynamicExtentCountReader implementations need -- given the already-cached
// compiled kernel for a data-dependent-extent slot's segment, the device
// pointer and byte offset of its recorded compaction-total scratch element
// (jitRecordCompactionTotalScratch, at compile time). Mirrors
// TritonGraphBackend::lookupCompiledSegmentGenericScratch's own failure set:
// no cached entry, no recorded compaction-total scratch (not a compaction
// dispatch, or CompactionTotalScratch was invalid), no scratch prepared at
// all, or no prepared set bound to this exact stream.
bool jitLookupCompactionTotalScratch(const JitSegmentCacheKey& key, JitKernelCache& cache, std::mutex& cacheMtx,
                                     void* stream, int slotIndex, void*& outScratchDevice, size_t& outScratchBytes,
                                     size_t& outByteOffset, std::string& reason) {
  outScratchDevice = nullptr;
  outScratchBytes = 0;
  outByteOffset = 0;
  std::lock_guard<std::mutex> lock(cacheMtx);
  auto it = cache.find(key);
  if (it == cache.end()) {
    reason = "no cached compiled kernel for data-dependent slot " + std::to_string(slotIndex);
    return false;
  }
  JitCompiledKernel& kernel = it->second;
  if (kernel.compactionTotalScratch < 0 || kernel.compactionTotalScratch >= static_cast<int>(kernel.scratch.size())) {
    reason = "compiled kernel has no recorded compaction-total scratch offset for slot " + std::to_string(slotIndex);
    return false;
  }
  if (kernel.scratchOwner == nullptr) {
    reason = "compiled kernel has no prepared scratch for slot " + std::to_string(slotIndex);
    return false;
  }
  for (JitScratchSet& set : kernel.scratchOwner->sets) {
    if (set.stream != stream) continue;
    if (static_cast<size_t>(kernel.compactionTotalScratch) >= set.buffers.size()) {
      reason = "prepared scratch set is smaller than the recorded compaction-total index for slot " +
               std::to_string(slotIndex);
      return false;
    }
    outScratchDevice = set.buffers[static_cast<size_t>(kernel.compactionTotalScratch)];
    outScratchBytes = static_cast<size_t>(kernel.scratch[static_cast<size_t>(kernel.compactionTotalScratch)].elements) *
                      DataTypeUtils::sizeOfElement(kernel.scratch[static_cast<size_t>(kernel.compactionTotalScratch)].type);
    outByteOffset = kernel.compactionTotalByteOffset;
    if (outScratchDevice == nullptr) {
      reason = "prepared scratch buffer for slot " + std::to_string(slotIndex) + " is null";
      return false;
    }
    return true;
  }
  reason = "no prepared scratch set bound to this stream for slot " + std::to_string(slotIndex);
  return false;
}

std::string jitPrepareScratch(JitCompiledKernel& kernel, void* stream, int deviceId) {
  if (kernel.scratch.empty()) return "";
  if (kernel.scratchOwner != nullptr)
    for (const JitScratchSet& set : kernel.scratchOwner->sets)
      if (set.stream == stream && set.deviceId == deviceId) return "";
  cudaStream_t cuStream = static_cast<cudaStream_t>(stream);
  if (DebugHelper::streamIsBeingCaptured(&cuStream))
    return "the module's scratch for this stream was not prepared before capture; scratch is never allocated "
           "inside a capture region";
  if (kernel.scratchOwner == nullptr) kernel.scratchOwner = new JitScratchOwner();
  JitScratchSet set;
  set.stream = stream;
  set.deviceId = deviceId;
  auto& pool = memory::CudaMemoryPool::getInstance();
  struct ScratchCleanup {
    JitScratchSet& set;
    memory::CudaMemoryPool& pool;
    bool published = false;
    ~ScratchCleanup() {
      if (!published)
        for (void* buffer : set.buffers)
          if (buffer != nullptr) pool.free(buffer, set.deviceId, cudaStreamPerThread);
      if (!published && set.directUseCompletion != nullptr)
        cudaEventDestroy(static_cast<cudaEvent_t>(set.directUseCompletion));
    }
  } cleanup{set, pool};
  cudaEvent_t completion = nullptr;
  const cudaError_t created = cudaEventCreateWithFlags(&completion, cudaEventDisableTiming);
  if (created != cudaSuccess)
    return std::string("scratch completion allocation failed: ") + cudaGetErrorString(created);
  set.directUseCompletion = static_cast<void*>(completion);
  set.buffers.reserve(kernel.scratch.size());
  for (const kernelspec::KernelScratch& scratch : kernel.scratch) {
    const size_t elementBytes = DataTypeUtils::sizeOfElement(scratch.type);
    if (scratch.elements < 0 || elementBytes == 0 ||
        static_cast<uint64_t>(scratch.elements) > std::numeric_limits<size_t>::max() / elementBytes)
      return "scratch extent or byte size is invalid";
    const size_t bytes = static_cast<size_t>(scratch.elements) * elementBytes;
    void* buffer = bytes > 0 ? pool.allocateDirect(bytes, deviceId) : nullptr;
    if (bytes > 0 && buffer == nullptr) {
      return "scratch allocation of " + std::to_string(bytes) + " bytes on device " + std::to_string(deviceId) +
             " failed";
    }
    set.buffers.push_back(buffer);
  }
  kernel.scratchOwner->sets.push_back(std::move(set));
  cleanup.published = true;
  DSP_DIAG_DEV(MEMORY, deviceId, "JIT scratch prepared: owner=%p module=%p stream=%p buffers=%zu",
               static_cast<void*>(kernel.scratchOwner), kernel.gpuModule, stream, kernel.scratch.size());
  return "";
}

namespace {

// Every captured holder drains its successful graph launches BEFORE dropping
// its module retain. Uncaptured stage launches need their separate completion
// event: preparation streams may already be destroyed when the last holder dies.
// The free stream (a live per-device stream, never a stale key) waits for that
// event on the GPU; CudaMemoryPool::free carries the order to the allocation stream.
void requireScratchRetirement(cudaError_t status, int deviceId) {
  if (status != cudaSuccess) {
    DSP_DIAG_DEV(MEMORY, deviceId, "JIT scratch retirement failed: %s", cudaGetErrorString(status));
    // The registry cleanup callback cannot throw. Failure to establish lifetime
    // ordering must not unwind into module unload or silently skip the free.
    std::terminate();
  }
}

void releaseScratch(void* resource) {
  auto* owner = static_cast<JitScratchOwner*>(resource);
  if (owner == nullptr) return;
  auto& pool = memory::CudaMemoryPool::getInstance();
  int previousDevice = -1;
  requireScratchRetirement(cudaGetDevice(&previousDevice), -1);
  for (JitScratchSet& set : owner->sets) {
    requireScratchRetirement(cudaSetDevice(set.deviceId), set.deviceId);
    auto completion = static_cast<cudaEvent_t>(set.directUseCompletion);
    if (set.directUseRecorded)
      requireScratchRetirement(cudaStreamWaitEvent(cudaStreamPerThread, completion, 0), set.deviceId);
    if (completion != nullptr)
      requireScratchRetirement(cudaEventDestroy(completion), set.deviceId);
    if (set.directUseUnordered) {
      DSP_DIAG_DEV(MEMORY, set.deviceId, "JIT scratch retained: owner=%p buffers=%zu (a stage completion was never published)",
                   static_cast<void*>(owner), set.buffers.size());
      continue;
    }
    for (void* buffer : set.buffers)
      if (buffer != nullptr) pool.free(buffer, set.deviceId, cudaStreamPerThread);
    DSP_DIAG_DEV(MEMORY, set.deviceId, "JIT scratch retirement queued: owner=%p stream=%p buffers=%zu",
                 static_cast<void*>(owner), set.stream, set.buffers.size());
  }
  requireScratchRetirement(cudaSetDevice(previousDevice), previousDevice);
  delete owner;
}

void releaseModule(JitCompiledKernel& kernel) {
  // Captures retain the module through the existing TLS -> replay-handle
  // lifecycle. Scratch baked by those same nodes must follow that exact
  // aggregate ownership, not die at the cache's first invalidation.
  gpuArtifactRelease(kernel.evidence, kernel.gpuModule);
  for (auto& member : kernel.runtime) gpuReleaseRuntimeStateBinding(member.binding, kernel.gpuModule);
  gpuReleaseRangeShapeTable(kernel.rangeShapeTable, kernel.gpuModule);
  if (modreg::releaseFromOwner(kernel.gpuModule, kernel.scratchOwner, releaseScratch))
    GpuKernelLauncher::unloadModule(kernel.gpuModule);
  kernel.gpuModule = nullptr;
  kernel.scratchOwner = nullptr;
}

// Per-(segment,shape,device) CUDA event timer for the JIT kernel launches in jitExecuteSegment
// below, active only while DSP_DIAG_TIMING is enabled. One CudaEventTimer is created lazily per
// cache key and reused across replay calls to avoid create/destroy churn in the hot loop.
//
// CudaEventTimer (graph/profiling/OpTimingTracker.h, helpers/cuda/OpTimingTracker_cuda.cu)
// supplies the actual record/drain contract: start(stream)/stop(stream)/tryElapsedMillis() are a
// lock-free CAS state machine on the timer instance itself, never block, and are skipped entirely
// under DebugHelper::streamIsBeingCaptured(); tryElapsedMillis() polls with cudaEventQuery and returns
// true -- only once, even if called concurrently -- after the stop event it was given actually
// completes. This file keeps only the per-segment registry (which timer belongs to which cache
// key) and the loop that polls them.
//
// g_jitTimingMtx guards ONLY the unordered_map's own structure. It is never held across a
// start()/stop()/tryElapsedMillis() call. Every acquisition is a try_lock that skips its work on
// contention rather than blocking the replay/launch path; a skipped drain or start is simply
// retried on the next call.
std::mutex g_jitTimingMtx;
std::unordered_map<JitSegmentCacheKey, CudaEventTimer*, JitSegmentCacheHash> g_jitTimingTimers;

void drainReadyJitTimingEvents(const char* backendName) {
  std::unique_lock<std::mutex> lock(g_jitTimingMtx, std::try_to_lock);
  if (!lock.owns_lock()) return;  // contended: skip this drain, retried on the next call
  for (auto& kv : g_jitTimingTimers) {
    float ms = 0.0f;
    if (!kv.second->tryElapsedMillis(ms)) continue;
    const JitSegmentCacheKey& key = kv.first;
    const int64_t us = static_cast<int64_t>(ms * 1000.0f + 0.5f);
    DSP_DIAG_TIMED(TIMING, key.startSlot, -1, backendName, us,
                   "%s JIT segment [%d-%d] device=%d kernelUs=%lld", backendName,
                   key.startSlot, key.endSlot, key.deviceId, static_cast<long long>(us));
  }
}

}  // namespace

void jitReleaseCompiledKernel(JitCompiledKernel& kernel) {
  releaseModule(kernel);
}

JitSegmentCacheKey jitExecutionCacheKey(const char* engine, const GraphSegment& seg) {
  int deviceId = -1;
  if (cudaGetDevice(&deviceId) != cudaSuccess)
    THROW_EXCEPTION("JIT execution device query failed");
  kernelspec::DeviceProfile device;
  const std::string reason = kernelspec::findDeviceProfile(engine, deviceId, device);
  if (!reason.empty()) THROW_EXCEPTION(reason.c_str());
  JitSegmentCacheKey key{seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey};
  key.deviceProfileKey = device.profileKey();
  key.deviceId = deviceId;
  key.segmentInstance = &seg;
  return key;
}

void jitPrepareSegmentForCapture(const JitSegmentCacheKey& key, JitKernelCache& cache,
                                 std::mutex& cacheMtx, void* stream) {
  void* actualStream = stream != nullptr ? *static_cast<void**>(stream) : nullptr;
  std::lock_guard<std::mutex> lock(cacheMtx);
  auto it = cache.find(key);
  if (it == cache.end()) THROW_EXCEPTION("JIT pre-capture artifact is absent from the shape/device cache");
  const std::string reason = jitPrepareScratch(it->second, actualStream, key.deviceId);
  if (!reason.empty()) THROW_EXCEPTION(reason.c_str());
}

Status jitRefreshSegmentRuntimeValues(const JitSegmentCacheKey& key, JitKernelCache& cache,
                                       std::mutex& cacheMtx, NativeSlot* slots, void* stream) {
  std::lock_guard<std::mutex> lock(cacheMtx);
  auto found = cache.find(key);
  if (found == cache.end()) THROW_EXCEPTION("JIT replay artifact is absent from the live segment cache");
  auto& kernel = found->second;
  gpuArtifactPoll(kernel.evidence);
  void* actual = stream == nullptr ? nullptr : *static_cast<void**>(stream);
  for (auto& member : kernel.runtime) {
    if (member.slot < 0) continue;
    if (slots == nullptr) THROW_EXCEPTION("JIT replay has no current plan slots");
    const auto live = slots[member.slot].args.runtimeIArgs();
    const std::string why =
        gpuRefreshRuntimeStateValues(member.binding, live, slots[member.slot].args.runtimeTArgs(), actual);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
  }
  if (kernel.rangeShapeTable.storage != nullptr) {
    if (slots == nullptr) THROW_EXCEPTION("JIT replay has no current plan slots");
    std::vector<std::vector<LongType>> memberIArgs;
    memberIArgs.reserve(kernel.rangeShapeTable.memberSlots.size());
    for (int slot : kernel.rangeShapeTable.memberSlots) memberIArgs.push_back(slots[slot].args.runtimeIArgs());
    const std::string why = gpuRefreshRangeShapeTable(kernel.rangeShapeTable, memberIArgs, actual);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
  }
  return Status::OK;
}

void jitRecordSegmentReplay(const JitSegmentCacheKey& key, JitKernelCache& cache,
                            std::mutex& cacheMtx, void* stream) {
  std::lock_guard<std::mutex> lock(cacheMtx);
  auto found = cache.find(key);
  if (found == cache.end()) THROW_EXCEPTION("JIT replay completion has no retained artifact");
  void* actual = stream == nullptr ? nullptr : *static_cast<void**>(stream);
  for (const auto& member : found->second.runtime) {
    const std::string why = gpuRuntimeStateValuesUsed(member.binding, actual);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
  }
  {
    const std::string why = gpuRangeShapeTableUsed(found->second.rangeShapeTable, actual);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
  }
  gpuArtifactLaunched(found->second.evidence, actual);
}

void jitPublishCompiledKernel(const JitSegmentCacheKey& key, JitKernelCache& cache, std::mutex& cacheMtx,
                              JitCompiledKernel& kernel, const char* engine,
                              const std::vector<kernelspec::RowDispatch>& members) {
  std::lock_guard<std::mutex> lock(cacheMtx);
  for (const auto& member : kernel.runtime)
    if (member.slot >= 0)
      DSP_DIAG(COMPILE, "GPU_RUNTIME_ARTIFACT: engine=%s module=%p scalarOwner=%p segment=%p slot=%d",
               engine, kernel.gpuModule, static_cast<void*>(member.binding.values),
               static_cast<const void*>(key.segmentInstance), member.slot);
  auto it = cache.find(key);
  if (it != cache.end()) {
    if (it->second.bindingFingerprint == kernel.bindingFingerprint && it->second.totalSlots == kernel.totalSlots) {
      releaseModule(kernel);
      gpuArtifactCacheReused(it->second.evidence);
      return;
    }
    releaseModule(it->second);
    it->second = std::move(kernel);
    gpuArtifactCompiled(it->second.evidence, engine, members);
    return;
  }
  auto published = cache.emplace(key, std::move(kernel));
  gpuArtifactCompiled(published.first->second.evidence, engine, members);
}

Status jitExecuteSegment(const JitSegmentCacheKey& key, JitKernelCache& cache, std::mutex& cacheMtx,
                         const char* backendName, NativeSlot* slots, NDArray** externalInputs, int numExternalInputs,
                         NDArray** outputSlots, int totalOutputSlots, void* stream) {
  auto failSegment = [&](const std::string& reason) {
    const std::string message = reason + " [" + backendName + " JIT segment " + std::to_string(key.startSlot) + "-" +
                                std::to_string(key.endSlot) + ", DSP status=KERNEL_FAILURE (50)]";
    DSP_DIAG(EXECUTE, "%s: %s", backendName, message.c_str());
    auto* errorReference = LaunchContext::defaultContext()->errorReference();
    errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    errorReference->setErrorMessage(message);
    return Status::KERNEL_FAILURE;
  };

  // Dereference stream pointer (NativeDynamicShapePlan passes void* to cudaStream_t)
  void* actualStream = (stream != nullptr) ? *static_cast<void**>(stream) : nullptr;
  cudaStream_t cuStream = static_cast<cudaStream_t>(actualStream);

  // Keep the cache entry, its module and its per-stream scratch alive until
  // every launch has been enqueued. An unlocked pointer into the cache can
  // be erased by plan teardown or replaced by a concurrent compiler.
  std::unique_lock<std::mutex> launchLock(cacheMtx);
  JitCompiledKernel* compiled = nullptr;
  JitScratchSet* scratchSet = nullptr;
  std::vector<void*> scratch;
  {
    auto it = cache.find(key);
    if (it == cache.end()) return failSegment("compiled kernel is absent from the shape/device cache");
    JitCompiledKernel& entry = it->second;
    if (entry.totalSlots <= key.endSlot)
      return failSegment("compiled module has no complete plan binding context");
    const LongType fingerprint = jitSegmentBindingFingerprint(slots, key.startSlot, key.endSlot, externalInputs,
                                                              numExternalInputs, outputSlots, totalOutputSlots,
                                                              entry.totalSlots, key.deviceProfileKey, &entry.evidence.members,
                                                              &entry);
    if (fingerprint != entry.bindingFingerprint)
      return failSegment("compiled module's semantic binding fingerprint changed before execution");
    const std::string scratchReason = jitPrepareScratch(entry, actualStream, key.deviceId);
    if (!scratchReason.empty()) return failSegment(scratchReason);
    if (entry.scratchOwner != nullptr)
      for (JitScratchSet& set : entry.scratchOwner->sets)
        if (set.stream == actualStream && set.deviceId == key.deviceId) {
          scratch = set.buffers;
          scratchSet = &set;
        }
    compiled = &entry;
  }
  // A captured graph bakes these functions into its kernel nodes. Transfer
  // one retain to the same TLS capture owner used by the plan's other GPU
  // backends; capture abort and replay-handle destruction release it there.
  if (compiled->gpuModule != nullptr && DebugHelper::streamIsBeingCaptured(&cuStream) &&
      std::find(tl_capturedModules.begin(), tl_capturedModules.end(), compiled->gpuModule) ==
          tl_capturedModules.end()) {
    tl_capturedModules.reserve(tl_capturedModules.size() + 1);
    modreg::retainForHandle(compiled->gpuModule);
    tl_capturedModules.push_back(compiled->gpuModule);
  }

  // Resolve and validate the cached module's arguments against the live
  // arrays: the module bakes each argument's dtype and shape.
  const size_t numArgs = compiled->argMap.size();
  std::vector<NDArray*> arrays(numArgs, nullptr);
  for (size_t a = 0; a < numArgs; ++a) {
    const auto& am = compiled->argMap[a];
    if (am.runtimeStateIndex >= 0 || am.rangeShapeTable || am.statusRecord)
      continue;  // runtime storage / range shape table / the status record, never an NDArray
    NDArray* arr = resolveBinding(am.slotIndex, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    if (arr == nullptr)
      return failSegment("kernel argument resolved to a null array: binding=" + std::to_string(am.slotIndex) +
                         (am.slotIndex < 0 ? ", externalIndex=" + std::to_string(-(am.slotIndex + 1)) : std::string()));
    // A storage-view argument is compiled over the view dtype and bound to an
    // array of its live dtype, so the compare goes through the predicate.
    kernelspec::SlotOperand compiledOperand;
    compiledOperand.type = am.dtype;
    compiledOperand.liveType = am.liveType;
    if (!kernelspec::operandBindsLive(compiledOperand, arr->dataType()))
      return failSegment("JIT cached argument dtype mismatch: binding=" + std::to_string(am.slotIndex) +
                         ", compiledDtype=" + DataTypeUtils::asString(am.dtype) +
                         ", liveDtype=" + DataTypeUtils::asString(arr->dataType()));
    // ADR-0194 R4: the extents through the module's record (every(): the exact shape, as before).
    const auto liveShape = shapeOf(arr);
    if (!sameCanonicalExtents(am.shape, liveShape, compiled->baked, a))
      return failSegment("JIT cached argument shape mismatch: binding=" + std::to_string(am.slotIndex) +
                         ", compiledShape=" + shapeString(am.shape) + ", liveShape=" + shapeString(liveShape));
    arrays[a] = arr;
  }

  // Aliasing. An output may share storage with another argument only when
  // both address every element identically, the output broadcasts nothing,
  // and the module is one positions stage (each position reads before it
  // stores its own element). Any other overlap is a cross-thread race.
  // A sealed view producer's output is the exception: it rewrites, at every
  // position, the bytes of its own input it read there, so it races nothing
  // that only reads. So is an input naming the output's own binding: a range
  // re-reads its published intermediate (planDispatchRange), at the
  // producer's position (identityRead) in the region that stored it.
  const bool onePositionsStage = compiled->stages.size() == 1 && compiled->stages[0].stage.lanes == 0;
  // An array with no storage occupies no bytes, so it can alias nothing. That is a zero
  // extent, and also an ARRAY_EMPTY array whose shape keeps its logical extents: the plan's
  // optional-output placeholder (NativeDynamicShapePlan_slotexec.cpp's
  // makeOptionalOutputPlaceholder) for an output admission elided and no stage writes --
  // lengthOf() still reports the logical count, but specialBuffer() is null, so byteRange
  // would otherwise invent a range on a null base for every such placeholder.
  const auto storageless = [](NDArray* array) { return array->lengthOf() == 0 || array->isEmpty(); };
  for (size_t o = 0; o < numArgs; ++o) {
    if (!compiled->argMap[o].isOutput || storageless(arrays[o])) continue;
    // A zero-stride (broadcast) output never reaches the a==o comparison
    // below, so without this check it would sail through unexamined: every
    // lane along the size>1, stride-0 axis addresses the SAME element and
    // writes to it independently. This JIT path has no serialization for
    // that (no atomics, no single-writer reduction), so it is a genuine race
    // this admission must decline rather than let produce a nondeterministic
    // last-writer-wins result. Fail closed with a DSP_DIAG reason (via
    // failSegment) instead of silently racing. dispatchSlot already refuses
    // such a slot once, for every lane (broadcastOutputRejection, ADR-0141,
    // RowDispatchSelect.cpp); this stays as the JIT path's own independent,
    // execute-time backstop.
    if (hasZeroStride(arrays[o]))
      return failSegment("output binding " + std::to_string(compiled->argMap[o].slotIndex) +
                         " has a zero stride on an axis with more than one element; every lane along "
                         "that axis would race to write the same broadcast element nondeterministically");
    uintptr_t oLo = 0, oHi = 0;
    byteRange(arrays[o], oLo, oHi);
    const bool identityWrite =
        !hasZeroStride(arrays[o]) && identityViewWrite(slots, key.startSlot, key.endSlot, compiled->argMap, arrays, o);
    for (size_t a = 0; a < numArgs; ++a) {
      if (a == o || arrays[a] == nullptr || storageless(arrays[a])) continue;
      uintptr_t aLo = 0, aHi = 0;
      byteRange(arrays[a], aLo, aHi);
      if (oLo >= aHi || aLo >= oHi) continue;
      const bool input = !compiled->argMap[a].isOutput;
      const bool publishedRead = arrays[a] == arrays[o] && compiled->argMap[a].slotIndex == compiled->argMap[o].slotIndex;
      const bool inPlace =
          input && (publishedRead || identityWrite ||
                    (onePositionsStage && sameLayout(arrays[a], arrays[o]) && !hasZeroStride(arrays[o])));
      if (!inPlace)
        return failSegment("output binding " + std::to_string(compiled->argMap[o].slotIndex) + " overlaps " +
                           (compiled->argMap[a].isOutput ? "output" : "input") + " binding " +
                           std::to_string(compiled->argMap[a].slotIndex) +
                           " with a different element mapping; the module would race");
    }
  }

  std::vector<NDArray*> reads;
  std::vector<NDArray*> writes;
  std::unordered_set<NDArray*> seen;
  for (size_t a = 0; a < numArgs; ++a)
    if (compiled->argMap[a].isOutput && arrays[a]->lengthOf() > 0 && seen.insert(arrays[a]).second)
      writes.push_back(arrays[a]);
  // Read and write membership are independent. An in-place input must still
  // enter prepareSpecialUse's read list, which makes host writes current on
  // the device before the kernel reads them.
  seen.clear();
  for (size_t a = 0; a < numArgs; ++a)
    if (!compiled->argMap[a].isOutput && arrays[a] != nullptr && arrays[a]->lengthOf() > 0 &&
        seen.insert(arrays[a]).second)
      reads.push_back(arrays[a]);
  // Device copies must be current before their pointers are read.
  if (!reads.empty() || !writes.empty()) NDArray::prepareSpecialUse(writes, reads);

  // RUNTIME_STATE: lease the device copy the stateful dispatch reads before
  // its launches and advance the plan-bound generator after them, both on this
  // stream (GpuRuntimeStateLaunch) -- nodes of an active capture, so every
  // replay draws fresh state; nothing is staged from the host at replay. A
  // failed execution releases the leases without advancing.
  // One launch sequence per member that declares runtime state; runtimeStates[m]
  // pairs with compiled->runtime[m].
  std::vector<GpuRuntimeStateLaunch> runtimeStates(compiled->runtime.size());
  for (size_t m = 0; m < compiled->runtime.size(); ++m) {
    auto& member = compiled->runtime[m];
    if (member.slot < 0) continue;
    if (slots == nullptr) return failSegment("the runtime state binding names no live plan slots");
    const auto iArgs = slots[member.slot].args.runtimeIArgs();
    const std::string refreshed =
        gpuRefreshRuntimeStateValues(member.binding, iArgs, slots[member.slot].args.runtimeTArgs(), actualStream);
    if (!refreshed.empty()) return failSegment(refreshed);
    const std::string leased =
        runtimeStates[m].acquire(member.binding, slots[member.slot].runtimeRandomGenerator, actualStream);
    if (!leased.empty()) return failSegment(leased);
  }
  if (compiled->rangeShapeTable.storage != nullptr) {
    if (slots == nullptr) return failSegment("the range shape table binding names no live plan slots");
    std::vector<std::vector<LongType>> memberIArgs;
    memberIArgs.reserve(compiled->rangeShapeTable.memberSlots.size());
    for (int slot : compiled->rangeShapeTable.memberSlots) memberIArgs.push_back(slots[slot].args.runtimeIArgs());
    const std::string refreshed = gpuRefreshRangeShapeTable(compiled->rangeShapeTable, memberIArgs, actualStream);
    if (!refreshed.empty()) return failSegment(refreshed);
  }

  // cuLaunchKernel expects kernelParams[i] to POINT TO the i-th parameter
  // value; JitDims parameters point at JIT_MAX_RANK contiguous LongType values.
  std::vector<void*> pointers(numArgs, nullptr);
  std::vector<std::array<LongType, JIT_MAX_RANK>> strides(numArgs);
  for (size_t a = 0; a < numArgs; ++a) {
    strides[a].fill(0);
    const auto& am = compiled->argMap[a];
    if (am.rangeShapeTable) {
      pointers[a] = gpuRangeShapeTableDevice(compiled->rangeShapeTable);
      if (pointers[a] == nullptr)
        return failSegment("kernel argument " + std::to_string(a) + " reads range SHAPE_TABLE the module did not bind");
      std::copy(am.runtimeStrides.begin(), am.runtimeStrides.end(), strides[a].begin());
      continue;
    }
    if (am.runtimeStateIndex >= 0) {
      const size_t member = static_cast<size_t>(am.runtimeMember);
      if (am.runtimeMember < 0 || member >= compiled->runtime.size() || compiled->runtime[member].slot < 0)
        return failSegment("kernel argument " + std::to_string(a) + " reads runtime state of an unbound member");
      pointers[a] = gpuRuntimeStateDevice(compiled->runtime[member].binding,
                                          static_cast<size_t>(am.runtimeStateIndex), runtimeStates[member].device());
      if (pointers[a] == nullptr)
        return failSegment("kernel argument " + std::to_string(a) + " reads runtime state the module did not bind");
      std::copy(am.runtimeStrides.begin(), am.runtimeStrides.end(), strides[a].begin());
      continue;
    }
    if (am.statusRecord) {
      // The launching device's kernel status record: the current device's
      // default LaunchContext owns it (defaultContext follows cudaGetDevice),
      // and its address is fixed for the device's life.
      pointers[a] = kernelStatusDeviceWords(LaunchContext::defaultContext());
      if (pointers[a] == nullptr)
        return failSegment("kernel argument " + std::to_string(a) + " is a status record the device does not have");
      std::copy(am.runtimeStrides.begin(), am.runtimeStrides.end(), strides[a].begin());
      continue;
    }
    pointers[a] = arrays[a]->specialBuffer();
    for (int d = 0; d < arrays[a]->rankOf(); ++d) strides[a][static_cast<size_t>(d)] = arrays[a]->strideAt(d);
  }

  // Zero-cost when DSP_DIAG_TIMING is off: DSP_DIAG_ENABLED is a single
  // bitmask check. Never records under stream capture. `timerArmed` is this
  // call's own record of whether ITS start() won the timer; only that caller
  // may stop() it, so concurrent replays of one key never mismatch.
  CudaEventTimer* timer = nullptr;
  bool timerArmed = false;
  struct StopTiming {
    CudaEventTimer*& timer;
    bool& armed;
    void* stream;
    ~StopTiming() { if (armed) timer->stop(stream); }
  } stopTiming{timer, timerArmed, actualStream};
  if (DSP_DIAG_ENABLED(TIMING) && !DebugHelper::streamIsBeingCaptured(&cuStream)) {
    drainReadyJitTimingEvents(backendName);
    {
      std::unique_lock<std::mutex> timingLock(g_jitTimingMtx, std::try_to_lock);
      if (timingLock.owns_lock()) {
        CudaEventTimer*& slot = g_jitTimingTimers[key];
        if (slot == nullptr) slot = new CudaEventTimer();
        timer = slot;
      }
    }
    if (timer != nullptr) timerArmed = timer->start(actualStream);
  }

  // Broad capture TLS spans live gaps as well; only the stream tells whether
  // these stages really execute and therefore need a direct-use completion.
  const bool capturingStages = DebugHelper::streamIsBeingCaptured(&cuStream);

  // jit_elementwise's launch geometry (ADR-0162), resolved once per segment execution and
  // reused by every stage below instead of recomputed per stage.
  kernelspec::DeviceProfile jitProfile;
  dim3 jitNamedDims;
  kernelspec::ScheduleLimits jitLimits;
  try {
    // jitExecuteSegment serves both JIT lanes through one shared launch path and is handed only
    // backendName ("NvrtcGraphBackend" / "PtxGraphBackend", the literal strings
    // NvrtcGraphBackend.cu / PtxGraphBackend.cu each pass at their one call site) as lane
    // identity, so that is what selects kEngineNvrtc/kEnginePtx for the SAME jitDeviceProfile
    // both lanes already call at compile time. This hits that function's own (engine, deviceId)
    // cache (populated during warmup, well before any graph capture begins), so it is a mutex +
    // map lookup here, never a second cudaGetDeviceProperties query on the replay path.
    const char* jitEngine =
        std::string(backendName) == "PtxGraphBackend" ? kernelspec::kEnginePtx : kernelspec::kEngineNvrtc;
    const std::string jitProfileReason = jitDeviceProfile(jitEngine, key.deviceId, jitProfile);
    if (!jitProfileReason.empty()) return failSegment("jit_elementwise launch geometry: " + jitProfileReason);

    // Reads (and validates, via the existing gatherLaunchCheck) BLOCK_SIZE_JIT_ELEMENTWISE and
    // SHARED_MEM_SIZE_JIT_ELEMENTWISE exactly as before; .x (the degenerate ceil(1/block)) is
    // unused -- grid/block geometry below comes from the same kernelspec::StageSchedule contract
    // Vulkan (VulkanRowSchedule.h) and Level Zero (LevelZeroReplayHandle.cpp) already launch
    // through, instead of this lane's own per-branch getGridStrideLaunchDims(...) arithmetic.
    jitNamedDims = getGridStrideLaunchDims("jit_elementwise", 1);

    // The same ScheduleLimits shape Level Zero builds from its DeviceProfile
    // (LevelZeroReplayHandle.cpp): positionsPerProgram stays 0 because this lane packs positions
    // into workgroups like Vulkan/Level Zero -- the generated CUDA C / PTX text's grid-stride
    // loop (NvrtcKernelExprLane.h) assumes exactly this packing, never Triton's fixed-tile-per-
    // program model. preferredWorkgroupSize keeps BLOCK_SIZE_JIT_ELEMENTWISE's existing default
    // so a lanes==0 stage's grid/block are unchanged unless the device's own limits force a
    // smaller block.
    jitLimits.maxGroupCountX = static_cast<int64_t>(jitProfile.maxGroupCountX);
    jitLimits.maxWorkgroupSize = static_cast<int64_t>(kernelspec::stageLaunchMaxLanes(jitProfile));
    jitLimits.preferredWorkgroupSize = static_cast<int64_t>(jitNamedDims.y);
    jitLimits.positionsPerProgram = 0;
  } catch (const std::exception& e) {
    return failSegment(std::string("jit_elementwise launch dimensions rejected: ") + e.what());
  }

  for (size_t s = 0; s < compiled->stages.size(); ++s) {
    const JitStageKernel& kernel = compiled->stages[s];
    const kernelspec::KernelStage& stage = kernel.stage;
    if (stage.rows <= 0) continue;
    std::vector<void*> argPtrs;
    argPtrs.reserve(2 * numArgs + stage.scratch.size());
    for (size_t a = 0; a < numArgs; ++a) argPtrs.push_back(&pointers[a]);
    std::vector<void*> stageScratch(stage.scratch.size(), nullptr);
    for (size_t j = 0; j < stage.scratch.size(); ++j) {
      const int index = stage.scratch[j];
      if (index < 0 || static_cast<size_t>(index) >= scratch.size())
        return failSegment("stage " + std::to_string(s) + " binds scratch " + std::to_string(index) +
                           " the module did not prepare");
      stageScratch[j] = scratch[static_cast<size_t>(index)];
    }
    for (size_t j = 0; j < stageScratch.size(); ++j) argPtrs.push_back(&stageScratch[j]);
    for (size_t a = 0; a < numArgs; ++a) argPtrs.push_back(strides[a].data());

    // Compile time already refuses a lanes>0 module whose fold width exceeds this same device's
    // maxWorkgroupSize (JIT_MAX_STAGE_LANES's own doc comment in JitGraphBackendCommon.h); this
    // re-checks the stage against the resolved device (jitProfile above), which needs no stored
    // field on JitCompiledKernel.
    const std::string lanesReason = kernelspec::stageLanesExceedDeviceLimit(stage.lanes, jitProfile);
    if (!lanesReason.empty()) return failSegment("jit_elementwise launch geometry: " + lanesReason);

    // One position per invocation (lanes == 0, packed into workgroups of jitLimits'
    // preferredWorkgroupSize) or one row per block of stage.lanes cooperating threads (lanes >
    // 0) -- both branches of the old getGridStrideLaunchDims-based code above collapse into this
    // one kernelspec::stageSchedule call, exactly as Vulkan (VulkanRowSchedule.h) and Level Zero
    // (LevelZeroReplayHandle.cpp) already launch through it.
    const kernelspec::StageGeometry geometry = kernelspec::stageGeometry(stage.rows, stage.lanes, jitLimits);
    const dim3 grid(static_cast<unsigned int>(geometry.gridX));
    const unsigned int block = static_cast<unsigned int>(geometry.blockSize);
    const unsigned int sharedBytes = static_cast<unsigned int>(jitNamedDims.z);

    const bool ok = GpuKernelLauncher::launchKernel(kernel.function, grid.x, 1, 1, block, 1, 1, sharedBytes,
                                                    actualStream, argPtrs.data(), static_cast<int>(argPtrs.size()));
    if (!ok)
      return failSegment("GpuKernelLauncher::launchKernel failed: stage=" + std::to_string(s) + " (" + kernel.entry +
                         "), grid=" + std::to_string(grid.x) + ", block=" + std::to_string(block) +
                         ", args=" + std::to_string(argPtrs.size()) + ", rows=" + std::to_string(stage.rows));
    if (scratchSet != nullptr && !capturingStages) {
      // Record each successful stage, including partial submissions followed by
      // a later validation/launch failure. This fixed-size token only covers
      // direct uses; CUDA graph launches publish their own actual-stream tail.
      const cudaError_t recorded =
          cudaEventRecord(static_cast<cudaEvent_t>(scratchSet->directUseCompletion), cuStream);
      if (recorded != cudaSuccess) {
        // This stage is in flight with no completion to order the scratch free after: retirement
        // keeps the buffers (releaseScratch) rather than host-waiting here.
        cudaGetLastError();
        scratchSet->directUseUnordered = true;
        return failSegment(std::string("scratch completion publication failed: ") + cudaGetErrorString(recorded));
      }
      scratchSet->directUseRecorded = true;
    }
  }

  // The plan-bound generator advances by runtimeStateAdvanceSteps after the
  // stages that read it, on this stream.
  for (size_t m = 0; m < runtimeStates.size(); ++m) {
    if (compiled->runtime[m].slot < 0) continue;
    const std::string advanced = runtimeStates[m].complete();
    if (!advanced.empty()) return failSegment(advanced);
  }
  {
    const std::string tableUsed = gpuRangeShapeTableUsed(compiled->rangeShapeTable, actualStream);
    if (!tableUsed.empty()) return failSegment(tableUsed);
  }

  NDArray::registerSpecialUse(writes, reads);
  gpuArtifactLaunched(compiled->evidence, actualStream);
  return Status::OK;
}

std::mutex& jitCompilationAuditMutex() {
  static std::mutex mutex;
  return mutex;
}

void jitInvalidateCache(JitKernelCache& cache, std::mutex& cacheMtx, std::vector<CompilationAuditEntry>& lastAudit) {
  std::lock_guard<std::mutex> lock(cacheMtx);
  std::lock_guard<std::mutex> timingLock(g_jitTimingMtx);
  for (auto& entry : cache) {
    releaseModule(entry.second);
    auto timer = g_jitTimingTimers.find(entry.first);
    if (timer != g_jitTimingTimers.end()) {
      delete timer->second;
      g_jitTimingTimers.erase(timer);
    }
  }
  cache.clear();
  std::lock_guard<std::mutex> auditLock(jitCompilationAuditMutex());
  lastAudit.clear();
}

void jitInvalidateCacheForSegment(JitKernelCache& cache, std::mutex& cacheMtx, const void* segmentInstance) {
  if (segmentInstance == nullptr) return;
  std::lock_guard<std::mutex> lock(cacheMtx);
  auto it = cache.begin();
  while (it != cache.end()) {
    if (it->first.segmentInstance != segmentInstance) {
      ++it;
      continue;
    }
    releaseModule(it->second);
    it = cache.erase(it);
  }
  // The TIMING diagnostic's per-key timers share the cache key, so a torn-down
  // segment's timers would otherwise stay resident for the life of the process
  // (and be inherited by an unrelated segment allocated at the same address).
  std::lock_guard<std::mutex> timingLock(g_jitTimingMtx);
  auto timerIt = g_jitTimingTimers.begin();
  while (timerIt != g_jitTimingTimers.end()) {
    if (timerIt->first.segmentInstance != segmentInstance) {
      ++timerIt;
      continue;
    }
    delete timerIt->second;
    timerIt = g_jitTimingTimers.erase(timerIt);
  }
}

}  // namespace graph
}  // namespace sd
