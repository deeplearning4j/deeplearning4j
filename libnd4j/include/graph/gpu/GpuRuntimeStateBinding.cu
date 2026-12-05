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
// The shared GPU RUNTIME_STATE binding (GpuRuntimeStateBinding.h).
//

#include <graph/gpu/GpuRuntimeStateBinding.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/RandomGenerationContract.h>
#include <execution/cuda/LaunchDims.h>
#include <system/common.h>

#include <cuda_runtime.h>
#include <cuda.h>
#include <graph/gpu/CapturedModuleRegistry.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <helpers/DebugHelper.h>
#include <array/DataTypeUtils.h>

#include <exception>
#include <atomic>
#include <algorithm>
#include <string>
#include <vector>

namespace sd {
namespace graph {

struct GpuRuntimeValueStorage {
  int device = -1;
  std::vector<void*> pointers;
  std::vector<std::vector<uint8_t>> bytes;
  std::vector<size_t> extents;
  cudaEvent_t lastUse = nullptr;
  void* lastStream = nullptr;
  bool used = false;
};

namespace {

void releaseRuntimeValues(void* resource) {
  auto* values = static_cast<GpuRuntimeValueStorage*>(resource);
  if (values == nullptr) return;
  int previous = -1;
  if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(values->device) != cudaSuccess)
    std::terminate();
  // Only owner retirement drains; normal refresh/replay never synchronizes.
  if (values->used && cudaEventSynchronize(values->lastUse) != cudaSuccess) std::terminate();
  if (values->lastUse != nullptr && cudaEventDestroy(values->lastUse) != cudaSuccess) std::terminate();
  for (void* pointer : values->pointers)
    if (pointer != nullptr) memory::CudaMemoryPool::getInstance().free(pointer, values->device, cudaStreamPerThread);
  if (cudaSetDevice(previous) != cudaSuccess) std::terminate();
  delete values;
}

std::string prepareRuntimeValues(GpuRuntimeStateBinding& binding, int device) {
  if (binding.values != nullptr || binding.descriptor.runtimeState.empty()) return "";
  const auto& dispatch = binding.descriptor;
  bool hasScalar = false;
  for (size_t i = 0; i < dispatch.runtimeState.size(); ++i)
    hasScalar |= kernelspec::runtimeStateContent(dispatch, i) != kernelspec::RuntimeStateContent::GENERATOR;
  if (!hasScalar) return "";
  auto* values = new GpuRuntimeValueStorage();
  values->device = device;
  struct Cleanup {
    GpuRuntimeValueStorage* values;
    ~Cleanup() { if (values != nullptr) releaseRuntimeValues(values); }
  } cleanup{values};
  values->pointers.resize(dispatch.runtimeState.size(), nullptr);
  values->bytes.resize(dispatch.runtimeState.size());
  values->extents.resize(dispatch.runtimeState.size(), 0);
  if (cudaEventCreateWithFlags(&values->lastUse, cudaEventDisableTiming) != cudaSuccess)
    return "runtime scalar completion event allocation failed";
  for (size_t i = 0; i < dispatch.runtimeState.size(); ++i) {
    if (kernelspec::runtimeStateContent(dispatch, i) == kernelspec::RuntimeStateContent::GENERATOR) continue;
    const auto bytes = kernelspec::runtimeStateBytes(dispatch, i, nullptr, dispatch.slot.iArgs, dispatch.slot.tArgs);
    // Any element width: the refresh writes whole 32-bit words, then a 16- and
    // an 8-bit tail (a HALF / BF16 or INT8 / UINT8 runtime operand).
    if (bytes.empty()) return "central runtime scalar storage holds no bytes";
    values->extents[i] = bytes.size();
    values->pointers[i] = memory::CudaMemoryPool::getInstance().allocateDirect(bytes.size(), device);
    if (values->pointers[i] == nullptr) return "runtime scalar device storage allocation failed";
  }
  binding.values = values;
  // Initial compiler-context values make the first capture safe; every live
  // dispatch/replay resolves the current plan values again on its bound stream.
  // The completion event orders this initialization against that actual stream.
  const std::string initialized = gpuRefreshRuntimeStateValues(binding, dispatch.slot.iArgs, dispatch.slot.tArgs,
                                                                static_cast<void*>(cudaStreamPerThread));
  if (!initialized.empty()) {
    binding.values = nullptr;
    return initialized;
  }
  cleanup.values = nullptr;
  return "";
}

// DERIVED binding with an unseeded node: the draw's generator is
// RandomGenerator(root, live.nodeState()) (kernelspec::runtimeStateGenerator).
// setNodeSeed applies that constructor's node rule to the plan-bound
// generator's current device node, on the launch stream, so a capture records
// it and every replay re-derives it. One generator: thread 0 of block 0 writes
// it, so an environment override of random_derive_node's dimensions cannot race.
SD_KERNEL void gpuDeriveRandomNode(RandomGenerator* derived, const RandomGenerator* live) {
  if (blockIdx.x == 0 && threadIdx.x == 0) derived->setNodeSeed(live->nodeState());
}

std::string deriveNodeOnDevice(RandomGenerator* derived, const RandomGenerator* live, void* stream) {
  dim3 dims;
  try {
    dims = getLaunchDims("random_derive_node");
  } catch (const std::exception& error) {
    return std::string("random_derive_node launch dimensions rejected: ") + error.what();
  }
  if (dims.x == 0 || dims.y == 0) return "random_derive_node launch dimensions are empty";
  gpuDeriveRandomNode<<<dims.x, dims.y, dims.z, static_cast<cudaStream_t>(stream)>>>(derived, live);
  const cudaError_t launched = cudaGetLastError();
  if (launched != cudaSuccess)
    return std::string("the derived runtime state's node derivation failed: ") + cudaGetErrorString(launched);
  return "";
}

}  // namespace

void gpuArtifactPoll(GpuArtifactEvidence& evidence) {
  if (!evidence.submitted || evidence.executed) return;
  const auto status = cudaEventQuery(static_cast<cudaEvent_t>(evidence.completion));
  if (status == cudaErrorNotReady) return;
  if (status != cudaSuccess) THROW_EXCEPTION("GPU artifact completion failed; execution evidence not published");
  for (const auto& dispatch : evidence.members)
    kernelspec::recordCentralLaneEvidence(evidence.engine, dispatch, kernelspec::CentralLaneEvidenceStage::EXECUTED,
                                           evidence.artifact);
  evidence.executed = true;
}

void gpuArtifactCompiled(GpuArtifactEvidence& evidence, const char* engine,
                          const std::vector<kernelspec::RowDispatch>& members) {
  if (members.empty()) return;  // native SUPPLY/ranges are not generated artifacts
  static std::atomic<uint64_t> next{1};
  evidence.engine = engine;
  evidence.artifact = evidence.engine + ":gpu-artifact:" + std::to_string(next.fetch_add(1));
  evidence.members = members;
  cudaEvent_t event = nullptr;
  if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess)
    THROW_EXCEPTION("GPU artifact completion event allocation failed");
  evidence.completion = event;
  for (const auto& dispatch : evidence.members)
    kernelspec::recordCentralLaneEvidence(evidence.engine, dispatch, kernelspec::CentralLaneEvidenceStage::COMPILED,
                                           evidence.artifact);
}

void gpuArtifactCacheReused(GpuArtifactEvidence& evidence) {
  gpuArtifactPoll(evidence);
  if (evidence.reused || evidence.artifact.empty()) return;
  for (const auto& dispatch : evidence.members)
    kernelspec::recordCentralLaneEvidence(evidence.engine, dispatch, kernelspec::CentralLaneEvidenceStage::CACHE_REUSED,
                                           evidence.artifact);
  evidence.reused = true;
}

void gpuArtifactLaunched(GpuArtifactEvidence& evidence, void* stream) {
  gpuArtifactPoll(evidence);
  if (evidence.executed || evidence.submitted || evidence.artifact.empty()) return;
  auto cudaStream = static_cast<cudaStream_t>(stream);
  if (DebugHelper::streamIsBeingCaptured(&cudaStream)) return;  // recording is not execution
  if (cudaEventRecord(static_cast<cudaEvent_t>(evidence.completion), cudaStream) != cudaSuccess)
    THROW_EXCEPTION("GPU artifact completion publication failed");
  evidence.submitted = true;
}

void gpuArtifactRelease(GpuArtifactEvidence& evidence, void* capturedModule) {
  gpuArtifactRelease(evidence, std::vector<void*>{capturedModule});
}

void gpuArtifactRelease(GpuArtifactEvidence& evidence, const std::vector<void*>& capturedModules) {
  if (evidence.artifact.empty() && evidence.completion == nullptr) return;
  struct RetainedEvidence {
    GpuArtifactEvidence evidence;
    std::atomic<size_t> references;
    RetainedEvidence(GpuArtifactEvidence&& value, size_t refs) : evidence(std::move(value)), references(refs) {}
  };
  std::vector<void*> modules;
  for (void* module : capturedModules)
    if (std::find(modules.begin(), modules.end(), module) == modules.end()) modules.push_back(module);
  if (modules.empty()) modules.push_back(nullptr);
  auto* retired = new RetainedEvidence(std::move(evidence), modules.size());
  evidence = GpuArtifactEvidence{};
  auto release = [](void* resource) {
    auto* owner = static_cast<RetainedEvidence*>(resource);
    if (owner->references.fetch_sub(1) != 1) return;
    auto* retained = &owner->evidence;
    try {
      // This is artifact retirement, never normal replay. Retain exact central
      // identity/layout descriptors until capture handles and submitted work
      // drain, including the asynchronous first-success completion receipt.
      if (retained->submitted && !retained->executed &&
          cudaEventSynchronize(static_cast<cudaEvent_t>(retained->completion)) != cudaSuccess)
        std::terminate();
      gpuArtifactPoll(*retained);
      if (retained->completion != nullptr &&
          cudaEventDestroy(static_cast<cudaEvent_t>(retained->completion)) != cudaSuccess) std::terminate();
      delete owner;
    } catch (...) { std::terminate(); }
  };
  for (void* module : modules) modreg::retireResource(module, retired, release);
}

std::string gpuResolveRuntimeStateBinding(const kernelspec::RowDispatch& dispatch, GpuRuntimeStateBinding& out) {
  if (out.derived != nullptr || out.values != nullptr)
    return "release the prepared runtime state binding before resolving it again";
  out = GpuRuntimeStateBinding();
  const kernelspec::RandomBindingWords words = kernelspec::randomBindingWords(dispatch);
  if (!words.ok()) return words.reason;
  GpuRuntimeStateBinding resolved;
  resolved.descriptor = dispatch;
  for (size_t index = 0; index < dispatch.runtimeState.size(); ++index) {
    if (kernelspec::runtimeStateContent(dispatch, index) != kernelspec::RuntimeStateContent::GENERATOR) continue;
    if (resolved.generatorIndex >= 0) return "one dispatch declares multiple generator operands";
    if (dispatch.runtimeState[index].strides != std::vector<LongType>{1})
      return "the runtime state operand is not the central dense UINT32[4] generator";
    resolved.generatorIndex = static_cast<int>(index);
  }
  resolved.source = words.source;
  resolved.seed = words.resetSeed;
  resolved.root = static_cast<LongType>(words.root);
  resolved.node = static_cast<LongType>(words.node);
  resolved.nodeLive = words.source == GpuRuntimeStateBinding::Source::DERIVED && words.nodeLive;
  resolved.advanceSteps = words.advanceSteps;
  out = resolved;
  return "";
}

std::string gpuPrepareRuntimeStateBinding(GpuRuntimeStateBinding& binding, int deviceId) {
  const std::string valuesPrepared = prepareRuntimeValues(binding, deviceId);
  if (!valuesPrepared.empty()) return valuesPrepared;
  if (binding.source != GpuRuntimeStateBinding::Source::DERIVED || binding.derived != nullptr) return "";
  if (binding.root == 0) {
    gpuReleaseRuntimeStateBinding(binding);
    return "a DERIVED runtime state needs a nonzero root seed";
  }
  // kernelspec::runtimeStateGenerator's DERIVED construction; a live node is
  // replaced on the device every launch (gpuDeriveRandomNode).
  RandomGenerator* derived = new RandomGenerator(binding.root, binding.nodeLive ? 1 : binding.node);
  try {
    randomStatePrepareOnDevice(derived, deviceId);
  } catch (const std::exception& error) {
    randomStateRelease(derived);
    delete derived;
    gpuReleaseRuntimeStateBinding(binding);
    return std::string("the derived runtime state's device copy could not be prepared: ") + error.what();
  }
  binding.derived = derived;
  return "";
}

void gpuReleaseRuntimeStateBinding(GpuRuntimeStateBinding& binding, void* capturedModule) {
  if (binding.values != nullptr) {
    modreg::retireResource(capturedModule, binding.values, releaseRuntimeValues);
    binding.values = nullptr;
  }
  if (binding.derived == nullptr) return;
  randomStateRelease(binding.derived);
  delete binding.derived;
  binding.derived = nullptr;
}

namespace {

std::string writeDeviceBytesStreamOrdered(void* devicePtr, const std::vector<uint8_t>& bytes, void* stream) {
  // Driver word writes enqueue their value by value, unlike H2D from a
  // borrowed host vector. No host snapshot becomes a replay node. Whole
  // 32-bit words first, then a 16-bit and an 8-bit tail, so an operand of
  // any element width (a HALF / BF16 word, an INT8 word) binds exactly.
  for (size_t offset = 0; offset < bytes.size();) {
    const size_t remaining = bytes.size() - offset;
    const size_t width =
        remaining >= sizeof(uint32_t) ? sizeof(uint32_t) : remaining >= sizeof(uint16_t) ? sizeof(uint16_t) : 1;
    uint32_t word = 0;
    for (size_t byte = 0; byte < width; ++byte)
      word |= static_cast<uint32_t>(bytes[offset + byte]) << (8 * byte);
    if (offset % width != 0) return "runtime scalar word write is not aligned to its own width";
    const CUdeviceptr target = reinterpret_cast<CUdeviceptr>(devicePtr) + offset;
    const CUresult written =
        width == sizeof(uint32_t)   ? cuMemsetD32Async(target, word, 1, static_cast<CUstream>(stream))
        : width == sizeof(uint16_t) ? cuMemsetD16Async(target, static_cast<unsigned short>(word), 1,
                                                       static_cast<CUstream>(stream))
                                    : cuMemsetD8Async(target, static_cast<unsigned char>(word), 1,
                                                      static_cast<CUstream>(stream));
    offset += width;
    if (written != CUDA_SUCCESS)
      return "runtime scalar stream word write failed: " + std::to_string(static_cast<int>(written));
  }
  return "";
}

std::string refreshRuntimeStateValuesOf(GpuRuntimeStateBinding& binding, const std::vector<LongType>& liveIArgs,
                                        const std::vector<double>* liveTArgs, void* stream) {
  const std::string why = liveTArgs != nullptr
                              ? kernelspec::runtimeStateBindingRejection(binding.descriptor, liveIArgs, *liveTArgs)
                              : kernelspec::runtimeStateBindingRejection(binding.descriptor, liveIArgs);
  if (!why.empty()) return why;
  auto* values = binding.values;
  if (values == nullptr) return "";
  auto cudaStream = static_cast<cudaStream_t>(stream);
  const bool capturing = DebugHelper::streamIsBeingCaptured(&cudaStream);
  if (!capturing && values->used && values->lastStream != stream) {
    const auto waited = cudaStreamWaitEvent(cudaStream, values->lastUse, 0);
    if (waited != cudaSuccess) return std::string("runtime scalar stream ordering failed: ") + cudaGetErrorString(waited);
  }
  for (size_t i = 0; i < binding.descriptor.runtimeState.size(); ++i) {
    if (kernelspec::runtimeStateContent(binding.descriptor, i) == kernelspec::RuntimeStateContent::GENERATOR) continue;
    const auto bytes = liveTArgs != nullptr
                           ? kernelspec::runtimeStateBytes(binding.descriptor, i, nullptr, liveIArgs, *liveTArgs)
                           : kernelspec::runtimeStateBytes(binding.descriptor, i, nullptr, liveIArgs);
    if (bytes.size() != values->extents[i])
      return "runtime scalar byte extent differs from its prepared central descriptor";
    if (bytes == values->bytes[i]) continue;  // live resolution is never skipped
    if (capturing) return "runtime scalar values were not refreshed before capture";
    const std::string writeErr = writeDeviceBytesStreamOrdered(values->pointers[i], bytes, stream);
    if (!writeErr.empty()) {
      values->bytes[i].clear();
      const std::string retired = gpuRuntimeStateValuesUsed(binding, stream);
      if (!retired.empty()) std::terminate();
      return writeErr;
    }
    values->bytes[i] = bytes;
  }
  return gpuRuntimeStateValuesUsed(binding, stream);
}
}  // namespace

std::string gpuRefreshRuntimeStateValues(GpuRuntimeStateBinding& binding,
                                         const std::vector<LongType>& liveIArgs, void* stream) {
  return refreshRuntimeStateValuesOf(binding, liveIArgs, nullptr, stream);
}

std::string gpuRefreshRuntimeStateValues(GpuRuntimeStateBinding& binding, const std::vector<LongType>& liveIArgs,
                                         const std::vector<double>& liveTArgs, void* stream) {
  return refreshRuntimeStateValuesOf(binding, liveIArgs, &liveTArgs, stream);
}

void* gpuRuntimeStateDevice(const GpuRuntimeStateBinding& binding, size_t index, void* generatorDevice) {
  if (index >= binding.descriptor.runtimeState.size()) return nullptr;
  if (kernelspec::runtimeStateContent(binding.descriptor, index) == kernelspec::RuntimeStateContent::GENERATOR)
    return static_cast<int>(index) == binding.generatorIndex ? generatorDevice : nullptr;
  return binding.values == nullptr ? nullptr : binding.values->pointers.at(index);
}

std::string gpuRuntimeStateValuesUsed(const GpuRuntimeStateBinding& binding, void* stream) {
  auto* values = binding.values;
  if (values == nullptr) return "";
  auto cudaStream = static_cast<cudaStream_t>(stream);
  if (DebugHelper::streamIsBeingCaptured(&cudaStream)) return "";  // handle drains before resource release
  const auto recorded = cudaEventRecord(values->lastUse, cudaStream);
  if (recorded != cudaSuccess) return std::string("runtime scalar use publication failed: ") + cudaGetErrorString(recorded);
  values->used = true;
  values->lastStream = stream;
  return "";
}

std::string gpuPrepareRangeShapeTable(GpuRangeShapeTableBinding& binding,
                                      const std::vector<kernelspec::RowDispatch>& members,
                                      const kernelspec::DispatchKernel& kernel,
                                      const std::vector<int>& memberSlots, int deviceId) {
  if (binding.storage != nullptr) return "release the prepared range shape table before preparing it again";
  if (members.empty() || members.size() != memberSlots.size())
    return "range shape table requires one plan slot per range member";
  if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size())
    return "range shape table kernel names no SHAPE_TABLE input";
  std::vector<std::vector<LongType>> described;
  described.reserve(members.size());
  for (const auto& member : members) described.push_back(member.slot.iArgs);
  const auto initialBytes = kernelspec::rangeShapeTableBytes(members, kernel, described);
  if (initialBytes.empty()) return "central range shape table holds no bytes";

  auto* storage = new GpuRuntimeValueStorage();
  storage->device = deviceId;
  struct Cleanup {
    GpuRuntimeValueStorage* storage;
    ~Cleanup() { if (storage != nullptr) releaseRuntimeValues(storage); }
  } cleanup{storage};
  storage->pointers.resize(1, nullptr);
  storage->bytes.resize(1);
  storage->extents.resize(1, initialBytes.size());
  if (cudaEventCreateWithFlags(&storage->lastUse, cudaEventDisableTiming) != cudaSuccess)
    return "range shape table completion event allocation failed";
  storage->pointers[0] = memory::CudaMemoryPool::getInstance().allocateDirect(initialBytes.size(), deviceId);
  if (storage->pointers[0] == nullptr) return "range shape table device storage allocation failed";

  binding.members = members;
  binding.kernel = kernel;
  binding.memberSlots = memberSlots;
  binding.storage = storage;
  const std::string initialized =
      gpuRefreshRangeShapeTable(binding, described, static_cast<void*>(cudaStreamPerThread));
  if (!initialized.empty()) {
    binding.storage = nullptr;
    binding.members.clear();
    binding.memberSlots.clear();
    binding.kernel = kernelspec::DispatchKernel{};
    return initialized;
  }
  cleanup.storage = nullptr;
  return "";
}

void gpuReleaseRangeShapeTable(GpuRangeShapeTableBinding& binding, void* capturedModule) {
  if (binding.storage != nullptr) {
    modreg::retireResource(capturedModule, binding.storage, releaseRuntimeValues);
    binding.storage = nullptr;
  }
  binding.members.clear();
  binding.memberSlots.clear();
  binding.kernel = kernelspec::DispatchKernel{};
}

std::string gpuRefreshRangeShapeTable(GpuRangeShapeTableBinding& binding,
                                      const std::vector<std::vector<LongType>>& liveIArgs, void* stream) {
  auto* storage = binding.storage;
  if (storage == nullptr) return "";
  if (liveIArgs.size() != binding.members.size())
    return "range shape table refresh requires one iArg list per range member";
  for (size_t m = 0; m < binding.members.size(); ++m) {
    if (binding.members[m].runtimeState.empty()) continue;
    const std::string why = kernelspec::runtimeStateBindingRejection(binding.members[m], liveIArgs[m]);
    if (!why.empty()) return why;
  }
  auto cudaStream = static_cast<cudaStream_t>(stream);
  const bool capturing = DebugHelper::streamIsBeingCaptured(&cudaStream);
  if (!capturing && storage->used && storage->lastStream != stream) {
    const auto waited = cudaStreamWaitEvent(cudaStream, storage->lastUse, 0);
    if (waited != cudaSuccess)
      return std::string("range shape table stream ordering failed: ") + cudaGetErrorString(waited);
  }
  const auto bytes = kernelspec::rangeShapeTableBytes(binding.members, binding.kernel, liveIArgs);
  if (bytes.size() != storage->extents[0])
    return "range shape table byte extent differs from its prepared central descriptor";
  if (bytes != storage->bytes[0]) {
    if (capturing) return "range shape table was not refreshed before capture";
    const std::string writeErr = writeDeviceBytesStreamOrdered(storage->pointers[0], bytes, stream);
    if (!writeErr.empty()) {
      storage->bytes[0].clear();
      const std::string retired = gpuRangeShapeTableUsed(binding, stream);
      if (!retired.empty()) std::terminate();
      return writeErr;
    }
    storage->bytes[0] = bytes;
  }
  return gpuRangeShapeTableUsed(binding, stream);
}

void* gpuRangeShapeTableDevice(const GpuRangeShapeTableBinding& binding) {
  if (binding.storage == nullptr || binding.storage->pointers.empty()) return nullptr;
  return binding.storage->pointers[0];
}

std::string gpuRangeShapeTableUsed(const GpuRangeShapeTableBinding& binding, void* stream) {
  auto* storage = binding.storage;
  if (storage == nullptr) return "";
  auto cudaStream = static_cast<cudaStream_t>(stream);
  if (DebugHelper::streamIsBeingCaptured(&cudaStream)) return "";  // handle drains before resource release
  const auto recorded = cudaEventRecord(storage->lastUse, cudaStream);
  if (recorded != cudaSuccess)
    return std::string("range shape table use publication failed: ") + cudaGetErrorString(recorded);
  storage->used = true;
  storage->lastStream = stream;
  return "";
}

GpuRuntimeStateLaunch::~GpuRuntimeStateLaunch() { releaseUncompleted(); }

void GpuRuntimeStateLaunch::releaseUncompleted() {
  // Release independently: a failure retiring one lease must not strand the
  // other lease's scratch allocation or stream-use event.
  auto release = [&](RandomGenerator*& generator, const RandomStateLease& lease) {
    if (generator == nullptr) return;
    RandomGenerator* owned = generator;
    generator = nullptr;
    try {
      randomStateAdvance(owned, lease, stream_, 0, 0);
    } catch (const std::exception& error) {
      DSP_DIAG(EXECUTE, "GPU runtime state lease release failed: %s", error.what());
    }
  };
  release(derived_, derivedLease_);
  release(live_, liveLease_);
  device_ = nullptr;
  if (binding_ != nullptr) {
    const std::string why = gpuRuntimeStateValuesUsed(*binding_, stream_);
    if (!why.empty()) std::terminate();
    binding_ = nullptr;
  }
}

std::string GpuRuntimeStateLaunch::acquire(const GpuRuntimeStateBinding& binding, RandomGenerator* live,
                                           void* stream) {
  if (acquired_) return "the runtime state launch was already acquired";
  acquired_ = true;
  binding_ = &binding;
  stream_ = stream;
  if (binding.source == GpuRuntimeStateBinding::Source::NONE) return "";  // scalar-only, no generator lease
  if (live == nullptr && (binding.source != GpuRuntimeStateBinding::Source::DERIVED || binding.nodeLive))
    return "compiled RNG has no execution generator binding";
  stream_ = stream;
  advanceSteps_ = binding.advanceSteps;
  try {
    switch (binding.source) {
      case GpuRuntimeStateBinding::Source::LIVE:
        liveLease_ = randomStateAcquire(live, stream);
        live_ = live;
        device_ = liveLease_.device;
        break;
      case GpuRuntimeStateBinding::Source::RESET:
        // Native's per-execution reset persists (kernelspec::advanceRuntimeState).
        // The host write makes the host value newest, so the acquire refreshes
        // the device copy as a node of this launch: every replay rewrites it.
        kernelspec::applyRandomSeedArgument(*live, binding.seed);
        liveLease_ = randomStateAcquire(live, stream);
        live_ = live;
        device_ = liveLease_.device;
        break;
      case GpuRuntimeStateBinding::Source::DERIVED: {
        if (binding.derived == nullptr) return "the derived runtime state has no generator";
        // A seeded local stream never reads or advances the plan-bound
        // generator, so it is not leased (nor recorded as a graph dependency).
        if (binding.nodeLive) {
          liveLease_ = randomStateAcquire(live, stream);
          live_ = live;
        }
        derivedLease_ = randomStateAcquire(binding.derived, stream);
        derived_ = binding.derived;
        if (binding.nodeLive) {
          const std::string derivation = deriveNodeOnDevice(derivedLease_.device, liveLease_.device, stream);
          if (!derivation.empty()) return derivation;
        }
        device_ = derivedLease_.device;
        break;
      }
      case GpuRuntimeStateBinding::Source::NONE:
        break;
    }
  } catch (const std::exception& error) {
    return std::string("runtime state lease failed: ") + error.what();
  }
  return "";
}

std::string GpuRuntimeStateLaunch::complete() {
  std::string reason;
  if (live_ != nullptr) {
    RandomGenerator* live = live_;
    live_ = nullptr;
    try {
      if (advanceSteps_ == 0)
        randomStateAdvance(live, liveLease_, stream_, 0, 0);
      else
        randomStateAdvance(live, liveLease_, stream_, advanceSteps_);
    } catch (const std::exception& error) {
      reason = std::string("runtime state advance failed: ") + error.what();
    }
  }
  if (derived_ != nullptr) {
    RandomGenerator* derived = derived_;
    derived_ = nullptr;
    try {
      randomStateAdvance(derived, derivedLease_, stream_, 0, 0);
    } catch (const std::exception& error) {
      if (reason.empty()) reason = std::string("derived runtime state release failed: ") + error.what();
    }
  }
  if (binding_ != nullptr) {
    const std::string used = gpuRuntimeStateValuesUsed(*binding_, stream_);
    binding_ = nullptr;
    if (reason.empty()) reason = used;
  }
  return reason;
}

}  // namespace graph
}  // namespace sd
