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

#ifdef SD_TPU

#include <graph/tpu/TpuReplayHandle.h>

#include <graph/DspDiagnostics.h>
#include <graph/tpu/PjrtClientManager.h>

#include <cstdlib>
#include <vector>

namespace sd {
namespace graph {

namespace {
// The transfer type of boundary value `index`: the program's carried element
// type, or UNKNOWN (PJRT then uses the array's own dtype) when none was set.
DataType boundaryTypeAt(const std::vector<DataType>& types, size_t index) {
  return index < types.size() ? types[index] : DataType::UNKNOWN;
}
}  // namespace

TpuReplayHandle::TpuReplayHandle(int deviceId) : deviceId_(deviceId) {}

TpuReplayHandle::~TpuReplayHandle() {
  clearBindings();
  releaseRetainedInputs();
  cleanupExecutable();
  releaseWorkspace();
  freeHostPointers();
}

bool TpuReplayHandle::beginCapture(void* stream) {
  (void)stream;
  if (state_ != ReplayState::EMPTY && state_ != ReplayState::ERRORED) {
    DSP_DIAG(EXECUTE, "TpuReplayHandle::beginCapture invalid state=%d",
             static_cast<int>(state_));
    return false;
  }
  if (program_.empty()) {
    state_ = ReplayState::ERRORED;
    DSP_DIAG(COMPILE, "TpuReplayHandle::beginCapture has no PJRT program");
    return false;
  }
  state_ = ReplayState::CAPTURING;
  return true;
}

bool TpuReplayHandle::endCapture(void* stream) {
  (void)stream;
  if (state_ != ReplayState::CAPTURING) return false;
  state_ = ReplayState::CAPTURED;
  return true;
}

bool TpuReplayHandle::finalize() {
  if (state_ != ReplayState::CAPTURED || program_.empty()) {
    state_ = ReplayState::ERRORED;
    return false;
  }

  cleanupExecutable();
  auto& manager = PjrtClientManager::getInstance();
  compiledExecutable_ = manager.compile(program_.data(), program_.size(),
                                        programFormat_.c_str(), deviceId_);
  if (compiledExecutable_ == nullptr) {
    state_ = ReplayState::ERRORED;
    DSP_DIAG(COMPILE, "TpuReplayHandle::finalize failed: %s",
             manager.getLastError().c_str());
    return false;
  }
  state_ = ReplayState::READY;
  DspDiagnostics::getInstance().recordStructuredArtifact(
      diagnosticEpoch_, planSegmentIdentity_, startSlot_, endSlot_, deviceId_, shapeKey_, programFormat_, program_);
  return true;
}

bool TpuReplayHandle::replay(void* stream) {
  (void)stream;
  if (state_ != ReplayState::READY || compiledExecutable_ == nullptr) return false;
  if (boundInputArrays_.size() != inputSourceIndices_.size() + runtimeInputCount_ ||
      boundOutputArrays_.size() != outputSlotIndices_.size()) {
    DSP_DIAG(EXECUTE,
             "TpuReplayHandle::replay binding mismatch inputs=%d/%d outputs=%d/%d",
             static_cast<int>(boundInputArrays_.size()),
             static_cast<int>(inputSourceIndices_.size() + runtimeInputCount_),
             static_cast<int>(boundOutputArrays_.size()),
             static_cast<int>(outputSlotIndices_.size()));
    return false;
  }

  auto& manager = PjrtClientManager::getInstance();
  std::vector<void*> inputBuffers;
  std::vector<void*> transientInputs;
  std::vector<int64_t> retainedPositions;
  std::vector<void*> outputBuffers;
  inputBuffers.reserve(boundInputArrays_.size());
  bool success = true;
  for (size_t i = 0; i < boundInputArrays_.size(); ++i) {
    NDArray* input = boundInputArrays_[i];
    const bool immutable = i < inputIsImmutable_.size() && inputIsImmutable_[i];
    void* buffer = immutable ? retainedInputBuffer(i, input)
                             : manager.createBuffer(input, deviceId_, boundaryTypeAt(inputElementTypes_, i));
    if (buffer == nullptr) {
      success = false;
      break;
    }
    if (immutable) {
      retainedPositions.push_back(static_cast<int64_t>(i));
    } else {
      transientInputs.push_back(buffer);
    }
    inputBuffers.push_back(buffer);
  }

  if (success) {
    success = manager.execute(
        compiledExecutable_, inputBuffers.empty() ? nullptr : inputBuffers.data(),
        static_cast<int>(inputBuffers.size()), deviceId_, outputBuffers, retainedPositions);
  }
  if (success && outputBuffers.size() != boundOutputArrays_.size()) {
    DSP_DIAG(EXECUTE,
             "TpuReplayHandle::replay output count mismatch runtime=%d expected=%d",
             static_cast<int>(outputBuffers.size()),
             static_cast<int>(boundOutputArrays_.size()));
    success = false;
  }
  if (success) {
    for (size_t i = 0; i < outputBuffers.size(); ++i) {
      if (!manager.bufferToArray(outputBuffers[i], boundOutputArrays_[i], boundaryTypeAt(outputElementTypes_, i))) {
        success = false;
        break;
      }
    }
  }

  for (auto* output : outputBuffers) manager.destroyBuffer(output);
  for (auto* input : transientInputs) manager.destroyBuffer(input);

  if (!success) {
    // Read the runtime's reason before the releases below can replace it.
    const std::string reason = manager.getLastError();
    // A failed execution leaves no proof the retained buffers are intact; the
    // next replay uploads them again.
    releaseRetainedInputs();
    DSP_DIAG(EXECUTE, "TpuReplayHandle::replay failed: %s", reason.c_str());
    return false;
  }
  ++replayCount_;
  return true;
}

ReplayState TpuReplayHandle::getState() const { return state_; }

ReplayStatistics TpuReplayHandle::getStatistics() const {
  ReplayStatistics statistics;
  statistics.numOperations = numOperations_;
  statistics.numMemoryOps = static_cast<int>(inputSourceIndices_.size() +
                                              outputSlotIndices_.size());
  statistics.estimatedMemory = captureWorkspaceBytes_;
  statistics.captureTimeMs = 0.0;
  statistics.lastReplayTimeMs = 0.0;
  statistics.replayCount = replayCount_;
  return statistics;
}

bool TpuReplayHandle::allocateWorkspace(size_t bytes, int deviceId,
                                        void* registryPtr, int segIdx) {
  (void)deviceId;
  (void)registryPtr;
  (void)segIdx;
  if (captureWorkspacePtr_ != nullptr || bytes == 0) return true;
  void* allocation = std::calloc(1, bytes);
  if (allocation == nullptr) return false;
  captureWorkspacePtr_ = allocation;
  captureWorkspaceBytes_ = bytes;
  workspaceIsExternal_ = false;
  return true;
}

void TpuReplayHandle::releaseWorkspace(void* registryPtr, int segIdx) {
  (void)registryPtr;
  (void)segIdx;
  if (captureWorkspacePtr_ == nullptr) return;
  if (!workspaceIsExternal_) std::free(captureWorkspacePtr_);
  captureWorkspacePtr_ = nullptr;
  captureWorkspaceBytes_ = 0;
  workspaceIsExternal_ = false;
}

void TpuReplayHandle::freeHostPointers() {
  GraphReplayHandle::freeHostPointers();
}

void TpuReplayHandle::setProgram(
    const std::string& program, const std::string& format,
    const std::vector<int>& inputSourceIndices,
    const std::vector<int>& outputSlotIndices,
    int numOperations, uint64_t diagnosticEpoch, uint64_t planSegmentIdentity,
    int startSlot, int endSlot, LongType shapeKey) {
  cleanupExecutable();
  clearBindings();
  // A new program has a new boundary: nothing retained for the old one, and
  // no immutability flag of it, describes the new inputs.
  releaseRetainedInputs();
  inputIsImmutable_.clear();
  inputElementTypes_.clear();
  outputElementTypes_.clear();
  runtimeMembers_.clear();
  runtimeInputCount_ = 0;
  program_ = program;
  programFormat_ = format;
  inputSourceIndices_ = inputSourceIndices;
  outputSlotIndices_ = outputSlotIndices;
  numOperations_ = numOperations;
  diagnosticEpoch_ = diagnosticEpoch;
  planSegmentIdentity_ = planSegmentIdentity;
  startSlot_ = startSlot;
  endSlot_ = endSlot;
  shapeKey_ = shapeKey;
  state_ = ReplayState::EMPTY;
}

void TpuReplayHandle::bindArrays(NDArray** inputArrays, int numInputs,
                                 NDArray** outputArrays, int numOutputs) {
  clearBindings();
  if (inputArrays != nullptr && numInputs > 0) {
    boundInputArrays_.assign(inputArrays, inputArrays + numInputs);
  }
  if (outputArrays != nullptr && numOutputs > 0) {
    boundOutputArrays_.assign(outputArrays, outputArrays + numOutputs);
  }
}

void TpuReplayHandle::cleanupExecutable() {
  if (compiledExecutable_ != nullptr) {
    PjrtClientManager::getInstance().destroyExecutable(compiledExecutable_);
    compiledExecutable_ = nullptr;
  }
}

void TpuReplayHandle::clearBindings() {
  boundInputArrays_.clear();
  boundOutputArrays_.clear();
}

void TpuReplayHandle::setImmutableInputs(const std::vector<bool>& immutable) {
  releaseRetainedInputs();
  inputIsImmutable_ = immutable;
}

void TpuReplayHandle::setRuntimeMembers(const std::vector<StableHloRuntimeMember>& members) {
  runtimeMembers_ = members;
  runtimeInputCount_ = 0;
  for (const StableHloRuntimeMember& member : runtimeMembers_) runtimeInputCount_ += member.dispatch.runtimeState.size();
}

void TpuReplayHandle::setBoundaryElementTypes(const std::vector<DataType>& inputs,
                                              const std::vector<DataType>& outputs) {
  releaseRetainedInputs();
  inputElementTypes_ = inputs;
  outputElementTypes_ = outputs;
}

void TpuReplayHandle::releaseRetainedInputs() {
  auto& manager = PjrtClientManager::getInstance();
  for (RetainedInput& retained : retainedInputs_) {
    if (retained.deviceBuffer != nullptr) manager.destroyBuffer(retained.deviceBuffer);
  }
  retainedInputs_.clear();
}

void* TpuReplayHandle::retainedInputBuffer(size_t index, NDArray* input) {
  if (input == nullptr) return nullptr;
  if (retainedInputs_.size() < boundInputArrays_.size()) retainedInputs_.resize(boundInputArrays_.size());
  if (index >= retainedInputs_.size()) return nullptr;
  RetainedInput& retained = retainedInputs_[index];
  const DataBuffer* storage = input->dataBuffer();
  const uint64_t generation = storage != nullptr ? storage->contentGeneration() : 0;
  const LongType writeTick = storage != nullptr ? storage->lastWriteTick() : 0;
  if (retained.deviceBuffer != nullptr && retained.array == input && retained.hostBuffer == input->buffer() &&
      retained.shapeInfo == input->shapeInfo() && retained.contentGeneration == generation &&
      retained.lastWriteTick == writeTick) {
    return retained.deviceBuffer;
  }

  auto& manager = PjrtClientManager::getInstance();
  if (retained.deviceBuffer != nullptr) manager.destroyBuffer(retained.deviceBuffer);
  retained = RetainedInput();
  void* uploaded = manager.createBuffer(input, deviceId_, boundaryTypeAt(inputElementTypes_, index));
  if (uploaded == nullptr) return nullptr;
  // Recorded after the upload: createBuffer brings the host side current
  // first, and that is the storage the device buffer was copied from.
  storage = input->dataBuffer();
  retained.deviceBuffer = uploaded;
  retained.array = input;
  retained.hostBuffer = input->buffer();
  retained.shapeInfo = input->shapeInfo();
  retained.contentGeneration = storage != nullptr ? storage->contentGeneration() : 0;
  retained.lastWriteTick = storage != nullptr ? storage->lastWriteTick() : 0;
  DSP_DIAG(EXECUTE, "TpuReplayHandle: seg[%d-%d] retained device buffer for immutable input %zu (%lld elements)",
           startSlot_, endSlot_, index, static_cast<long long>(input->lengthOf()));
  return uploaded;
}

}  // namespace graph
}  // namespace sd

#endif  // SD_TPU
