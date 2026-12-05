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

#ifndef LIBND4J_TPU_REPLAY_HANDLE_H
#define LIBND4J_TPU_REPLAY_HANDLE_H

#include <system/common.h>

#ifdef SD_TPU

#include <array/NDArray.h>
#include <graph/GraphReplayHandle.h>
#include <graph/tpu/StableHloGraphLowering.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * PJRT replay handle for one compiled StableHLO segment.
 *
 * The handle owns the loaded executable. NDArray bindings are borrowed only for
 * the duration of segment execution; every replay uploads its mutable boundary
 * inputs, executes PJRT, downloads exact boundary outputs, and destroys the
 * transient PJRT buffers and completion events.
 *
 * A boundary input the plan wires as a SOURCE_CONSTANT external
 * (setImmutableInputs) is uploaded once and its device buffer retained: the
 * same immutability contract the OpenVINO lane's staged-input cache holds.
 * The retained buffer carries no staleness state of its own -- every replay
 * re-derives its validity from the live bound array (the array, its host
 * storage, its DataBuffer content generation and its shape descriptor) and
 * re-uploads on any difference, so an allocator-reused address never matches.
 * It is passed to PJRT as non-donatable.
 *
 * Mutable operand bindings are re-established fresh on every replay rather
 * than cached here, so TpuGraphBackend's own compiled-artifact cache (keyed
 * on shapeKey, see TpuGraphBackend.cpp's compileSegment/executeSegment) never
 * needs to track operand addresses. Any future cross-execution cache of a
 * mutable operand added to either file must gate on
 * seg.exec.needsArgRefresh() (GraphSegmentExec, NativeDynamicShapePlan.h
 * ~1426-1486) rather than inventing a parallel staleness flag.
 */
class SD_LIB_EXPORT TpuReplayHandle : public GraphReplayHandle {
 public:
  explicit TpuReplayHandle(int deviceId = 0);
  ~TpuReplayHandle() override;

  TpuReplayHandle(const TpuReplayHandle&) = delete;
  TpuReplayHandle& operator=(const TpuReplayHandle&) = delete;

  bool beginCapture(void* stream) override;
  bool endCapture(void* stream) override;
  bool finalize() override;
  bool replay(void* stream) override;

  ReplayState getState() const override;
  ReplayStatistics getStatistics() const override;
  const char* backendName() const override { return "TPU (PJRT)"; }

  bool allocateWorkspace(size_t bytes, int deviceId = 0,
                         void* registryPtr = nullptr, int segIdx = 0) override;
  void releaseWorkspace(void* registryPtr = nullptr, int segIdx = 0) override;
  void freeHostPointers() override;

  void setProgram(const std::string& program, const std::string& format,
                  const std::vector<int>& inputSourceIndices,
                  const std::vector<int>& outputSlotIndices,
                  int numOperations, uint64_t diagnosticEpoch = 0,
                  uint64_t planSegmentIdentity = 0, int startSlot = -1,
                  int endSlot = -1, LongType shapeKey = 0);

  void bindArrays(NDArray** inputArrays, int numInputs,
                  NDArray** outputArrays, int numOutputs);

  // One flag per inputSourceIndices() entry: true for a boundary input every
  // member reads as a SOURCE_CONSTANT external. Replaces the previous flags
  // and releases every retained device buffer.
  void setImmutableInputs(const std::vector<bool>& immutable);

  // The element type the program carries for each boundary input and output,
  // in inputSourceIndices() / outputSlotIndices() order
  // (StableHloLoweringResult::boundaryInputTypes / boundaryOutputTypes): a
  // storage view's same-width integer where an operand reads or writes the
  // array through one (ADR-0141), otherwise the array's own dtype. Every PJRT
  // upload and download transfers the buffer at this type, byte for byte.
  // setProgram clears it; an absent entry means the array's own dtype. Releases
  // every retained device buffer, which was uploaded at the previous types.
  void setBoundaryElementTypes(const std::vector<DataType>& inputs, const std::vector<DataType>& outputs);

  // The members whose RUNTIME_STATE operands the program takes as parameters
  // after the boundary inputs (StableHloLoweringResult::runtimeMembers). Their
  // element types follow the boundary inputs' in setBoundaryElementTypes, and
  // bindArrays then takes the boundary inputs followed by one array per such
  // operand (StableHloRuntimeInputs::arrays). setProgram clears them.
  void setRuntimeMembers(const std::vector<StableHloRuntimeMember>& members);
  const std::vector<StableHloRuntimeMember>& runtimeMembers() const { return runtimeMembers_; }

  const std::vector<int>& inputSourceIndices() const {
    return inputSourceIndices_;
  }
  const std::vector<int>& outputSlotIndices() const {
    return outputSlotIndices_;
  }
  int getDeviceId() const { return deviceId_; }
  int getReplayCount() const { return replayCount_; }

 private:
  // The device buffer of one immutable boundary input and the identity of the
  // host contents it was uploaded from.
  struct RetainedInput {
    void* deviceBuffer = nullptr;
    const NDArray* array = nullptr;
    const void* hostBuffer = nullptr;
    const LongType* shapeInfo = nullptr;
    uint64_t contentGeneration = 0;
    LongType lastWriteTick = 0;
  };

  void cleanupExecutable();
  void clearBindings();
  void releaseRetainedInputs();
  // The retained device buffer of immutable input `index`, uploading it when
  // none is held or the bound array no longer matches what was uploaded.
  void* retainedInputBuffer(size_t index, NDArray* input);

  ReplayState state_ = ReplayState::EMPTY;
  int deviceId_ = 0;
  void* compiledExecutable_ = nullptr;

  std::string program_;
  std::string programFormat_ = "mlir";
  std::vector<int> inputSourceIndices_;
  std::vector<int> outputSlotIndices_;
  std::vector<NDArray*> boundInputArrays_;
  std::vector<NDArray*> boundOutputArrays_;
  std::vector<bool> inputIsImmutable_;
  std::vector<RetainedInput> retainedInputs_;
  std::vector<DataType> inputElementTypes_;
  std::vector<DataType> outputElementTypes_;
  std::vector<StableHloRuntimeMember> runtimeMembers_;
  // The RUNTIME_STATE parameters after the boundary inputs: every runtime
  // member's operand count, summed.
  size_t runtimeInputCount_ = 0;

  int numOperations_ = 0;
  uint64_t diagnosticEpoch_ = 0;
  uint64_t planSegmentIdentity_ = 0;
  int startSlot_ = -1;
  int endSlot_ = -1;
  LongType shapeKey_ = 0;
  int replayCount_ = 0;
};

}  // namespace graph
}  // namespace sd

#endif  // SD_TPU
#endif  // LIBND4J_TPU_REPLAY_HANDLE_H
