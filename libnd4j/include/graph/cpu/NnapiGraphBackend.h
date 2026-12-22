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

#ifndef LIBND4J_NNAPI_GRAPH_BACKEND_H
#define LIBND4J_NNAPI_GRAPH_BACKEND_H

#include <config.h>

#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/CompiledSegmentRegistry.h>
#include <graph/NativeDynamicShapePlan.h>

#if HAVE_NNAPI

#include <android/NeuralNetworks.h>
#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <graph/cpu/NnapiKernelExprLane.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/RowDispatch.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

/**
 * Android NNAPI graph backend for the native plan executor.
 *
 * Routes DSP segments through Android's Neural Networks API (NNAPI) to
 * leverage hardware accelerators available on the device:
 *   - Qualcomm Hexagon DSP
 *   - ARM Mali / Qualcomm Adreno GPU
 *   - Dedicated NPU (Neural Processing Unit)
 *
 * Every compilation targets one explicitly selected device (API 29+): the
 * named accelerator in accelerator-only builds, otherwise the first
 * ACCELERATOR-type device, else the first GPU-type device. A CPU device
 * (including NNAPI's reference implementation) is never selected, so NNAPI
 * provides no CPU fallback; the native CPU path is the fallback.
 *
 * NNAPI translates the high-level operation graph into vendor-specific
 * accelerator code at model compilation time. The compiled model is then
 * executed repeatedly with near-zero dispatch overhead.
 *
 * Op mapping: nd4j ops are mapped to NNAPI operation codes
 * (ANEURALNETWORKS_*). Per-op capability is exposed to the shared resolver,
 * which partitions segments when the ordered capable-backend set changes.
 *
 * API level requirements:
 *   - API 27 (NNAPI 1.0): add, sub, mul, div, relu, sigmoid, tanh, softmax,
 *     conv2d, pooling, fully_connected, reshape, concatenation, lrn
 *   - API 29 (NNAPI 1.2): comparison, logical, reduce_*, argmax/argmin, cast,
 *     pow, select, resize, abs, exp, log, neg, sqrt, sin, squeeze, expand_dims,
 *     pad, tile, split, gather, transpose, space_to_batch, batch_to_space
 *   - API 30 (NNAPI 1.3): batch_matmul, quantized signed ops
 *
 * Resolution, lifecycle hints, and segment admission are exposed through the
 * shared GraphBackend contract.
 */
class NnapiGraphBackend : public GraphBackend {
 public:
  NnapiGraphBackend();
  ~NnapiGraphBackend() override;

  const char* name() const override { return "Android NNAPI"; }
  bool isAvailable() const override;
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;
  GraphBackendPlanningPolicy planningPolicy(
      const GraphBackendRequest& request) const override;
  GraphBackendCompilationReadiness compilationReadiness(
      const GraphBackendRequest& request, NativeSlot* slots, int start,
      int end) const override;
  // canResolveSlot / slotRejection / slotDeviceProfile keep GraphBackend's own
  // defaults now that kernelLaneEngine() is non-null: they route through
  // laneSlotRejection (kernelspec/RowDispatch.h) to the central dispatcher, and
  // slotDeviceProfile's own default resolves from kernelspec::
  // findDeviceProfile() against whatever this backend registered at device
  // enumeration (populateNnapiDeviceProfile). A calibrated quantized
  // contraction (CALIBRATED_CONTRACT/1, the lane's CONV_2D delegation) is
  // admitted centrally too: kernelspec::resolveProgramMapping resolves that
  // region against this lane's registered mappings. NNAPI overrides only which
  // engine's registry to read. Range admission is GraphBackend's default too:
  // the lane does not declare LaneTableTraits::retypesStorageViewsInRange
  // (NNAPI has no bit-reinterpret operation and a model operand carries one
  // type), so central admitDispatchRange refuses a range holding a value at two
  // storage types (ADR-0141 "A storage-view operand") and the planner cuts the
  // segment before the reader; the value crosses the cut through the
  // boundary's view binding, bit-exact.
  const char* kernelLaneEngine() const override;

  bool compileSegment(GraphSegment& seg, NativeSlot* slots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots,
                      LongType shapeKey,
                      int totalSlots = 0,
                      int* requestedOutputSlotIndices = nullptr,
                      int numRequestedOutputs = 0) override;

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

  void invalidateCache() override;

  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override;

  static NnapiGraphBackend& getInstance();

  /// Set preferred execution preference (default: PREFER_SUSTAINED_SPEED)
  void setPreference(int preference) { preference_ = preference; }

 private:
  bool compileSegmentImpl(const GraphBackendRequest* request,
                          GraphSegment& seg, NativeSlot* slots,
                          NDArray** externalInputs, int numExternalInputs,
                          NDArray** outputSlots, int totalOutputSlots,
                          LongType shapeKey, int totalSlots,
                          int* requestedOutputSlotIndices,
                          int numRequestedOutputs);

  bool nnapiAvailable_ = false;
  int apiLevel_ = 0;
  int preference_ = ANEURALNETWORKS_PREFER_SUSTAINED_SPEED;
  const ANeuralNetworksDevice* requiredDevice_ = nullptr;
  int selectedDeviceIndex_ = -1;
  std::string requiredDeviceName_;
  std::string selectedDeviceName_;
  std::string selectedDeviceVersion_;
  int32_t selectedDeviceType_ = ANEURALNETWORKS_DEVICE_UNKNOWN;
  int64_t selectedDeviceFeatureLevel_ = 0;

  // Select the one device every compilation is pinned to before the backend is
  // admitted: the named accelerator for accelerator-only builds (Tensor G3 must
  // bind google-edgetpu), otherwise the first ACCELERATOR, else GPU, device and
  // never a CPU one. Unpinned compilation is not proof of placement because
  // Android may otherwise partition onto CPU. False (NNAPI unavailable) when no
  // device qualifies or the target API is below 29.
  bool resolveRequiredAcceleratorDevice();

  // Builds nnapiDeviceProfile_ from the selected device and registers it with
  // kernelspec::registerDeviceProfile(). Called from every
  // resolveRequiredAcceleratorDevice() return path.
  void populateNnapiDeviceProfile();

  // NNAPI operand type from nd4j DataType. Returns -1 if unsupported.
  static int32_t toNnapiOperandType(DataType dt);

  // Check if a DataType can be represented in NNAPI
  static bool isNnapiSupportedType(DataType dt);

  // Compiled NNAPI model for a segment
  struct CompiledModel {
    enum class BoundaryTransform : uint8_t {
      NONE = 0,
      INT64_TO_INT32 = 1,
      QUANTIZE_ASYMM_SIGNED = 2,
      DEQUANTIZE_ASYMM_SIGNED = 3,
    };

    // The converted-constant record type is owned by the lane
    // (NnapiKernelExprLane.h) and shared with buildModel's emission; this
    // artifact holds the vector that keeps every bound constant's bytes alive
    // past the model (and frees them only after ANeuralNetworksModel_free).
    // The emitter reserves it to the segment's slot count BEFORE the first
    // emission, so a record's retained pointer never moves.
    std::vector<QuantizedQ4KConstant> q4kConstants;

    ANeuralNetworksModel* model = nullptr;
    ANeuralNetworksCompilation* compilation = nullptr;
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
    // Persistent burst object (FMQ fast path, API 29+) eliminating per-segment Binder IPC.
    // Guarded by executionMutex; always freed before compilation in invalidate().
    ANeuralNetworksBurst* burst = nullptr;
    bool burstInitAttempted = false;
#endif
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 31
    // Persistent reusable execution (API 31+) when all input/output buffers remain stable.
    // Guarded by executionMutex; always freed before burst and compilation in invalidate().
    ANeuralNetworksExecution* reusableExecution = nullptr;
    bool reusableExecutionDisabled = false;
#endif
    int startSlot = -1;
    int endSlot = -1;
    LongType shapeKey = 0;
    int compilationPreference = ANEURALNETWORKS_PREFER_SUSTAINED_SPEED;
    bool valid = false;

    // Persistent aligned staging buffer reused across executions under executionMutex.
    struct PersistentStagingBuffer {
      std::vector<uint8_t> storage;
      size_t dataOffset = 0;
      size_t rawBytes = 0;
      size_t boundBytes = 0;
      uint32_t alignment = 1;
      uint32_t padding = 1;
      bool layoutQueried = false;
      bool guarded = false;

      uint8_t* data() { return storage.data() + dataOffset; }
      const uint8_t* data() const { return storage.data() + dataOffset; }
    };
    std::vector<PersistentStagingBuffer> inputStaging;
    std::vector<PersistentStagingBuffer> outputStaging;
    std::vector<const void*> reusableBoundInputPtrs;
    std::vector<size_t> reusableBoundInputSizes;
    std::vector<const void*> scratchBoundInputPtrs;
    std::vector<size_t> scratchBoundInputSizes;

#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
    // Single ashmem/ANeuralNetworksMemory arena holding all aligned+padded input and
    // output slices for this compiled segment. Binding via setInputFromMemory /
    // setOutputFromMemory lets ANeuralNetworksBurst cache the memory slot inside the
    // EdgeTPU HAL across decode steps (true zero-copy FMQ fast path).
    struct SharedMemoryArena {
      int fd = -1;
      uint8_t* mapped = nullptr;
      size_t totalBytes = 0;
      ANeuralNetworksMemory* memory = nullptr;
      std::vector<size_t> inputOffsets;
      std::vector<size_t> inputRawBytes;
      std::vector<size_t> inputBoundBytes;
      std::vector<size_t> outputOffsets;
      std::vector<size_t> outputRawBytes;
      std::vector<size_t> outputBoundBytes;
      bool initAttempted = false;
      bool valid = false;

      void release() {
        if (memory != nullptr) {
          ANeuralNetworksMemory_free(memory);
          memory = nullptr;
        }
        if (mapped != nullptr && mapped != MAP_FAILED) {
          munmap(mapped, totalBytes);
        }
        mapped = nullptr;
        if (fd >= 0) {
          close(fd);
          fd = -1;
        }
        totalBytes = 0;
        inputOffsets.clear();
        inputRawBytes.clear();
        inputBoundBytes.clear();
        outputOffsets.clear();
        outputRawBytes.clear();
        outputBoundBytes.clear();
        initAttempted = false;
        valid = false;
      }
    };
    SharedMemoryArena sharedArena;
#endif

    // Operand index mapping: maps external input/output source indices
    // to NNAPI operand indices within the model
    struct OperandMapping {
      int sourceIndex;   // nd4j source index (<0 = external, >=0 = outputSlot)
      uint32_t operand;  // NNAPI operand index
      bool isOutput;
      DataType sourceDataType;
      DataType bindingDataType;
      std::vector<LongType> dimensions;
      BoundaryTransform boundaryTransform = BoundaryTransform::NONE;
      float quantizationScale = 0.0f;
      int32_t quantizationZeroPoint = 0;
      // Maximum absolute framework value admitted by the frozen calibration
      // contract. Negative disables the additional range check for ordinary
      // non-quantized bindings.
      float calibrationAbsoluteMaximum = -1.0f;
      // Non-owning framework-buffer identity for plan-scoped boundary reuse.
      // sourceIndex alone is not unique across plans in this singleton backend.
      DataBuffer* sourceBufferIdentity = nullptr;
    };
    std::vector<OperandMapping> inputMappings;
    std::vector<OperandMapping> outputMappings;

    // Backend-owned lowering state. NNAPI retains pointers for constants larger
    // than its immediate-copy threshold, so these buffers must outlive both the
    // model and every execution created from its compilation.
    std::vector<std::vector<int32_t>> int32Constants;
    std::vector<std::vector<float>> floatConstants;
    std::vector<std::vector<uint8_t>> boolConstants;
    // The central calibrated-contraction identity (kernelspec::
    // CalibratedContractionContract::identity) of the row this model's Q4_K
    // CONV_2D was emitted for, empty for a segment with none. Reuse and the
    // audit compare it against the segment's CURRENT identity, so a
    // labelled-but-failed emission can never masquerade as a compiled one.
    std::string emittedCalibratedIdentity;
    std::string sourceWeightIdentity;
    std::string sourceLoweringIdentity;
    std::string loweringCacheIdentity;
    std::string backendCacheAbi;
    std::string requestedOutputIdentity;
    std::string modelIoIdentity;
    std::string deviceProfileIdentity;
    std::string compilationIdentity;
    std::string evidenceIdentity;
    struct CentralMember {
      int slotIndex = -1;
      kernelspec::RowDispatch dispatch;
      kernelspec::SlotDescriptor compilationDescriptor;
    };
    struct RuntimeBinding {
      size_t member = 0;
      size_t state = 0;
      uint32_t operand = 0;
    };
    std::vector<CentralMember> centralMembers;
    std::vector<RuntimeBinding> runtimeBindings;
    std::once_flag generatedEvidence, compiledEvidence, executedEvidence, reusedEvidence;
    bool executedSuccessfully = false;  // guarded by executionMutex
    void publish(kernelspec::CentralLaneEvidenceStage stage);
    bool matchesArguments(const NativeSlot* slots) const;

    // Successfully emitted semantic programs (including pure forwarding).
    std::vector<int> emittedSourceSlots;
    // Compilation audit
    std::vector<CompilationAuditEntry> compilationAudit;
    std::mutex executionMutex;

    size_t ownedBytes() const {
      size_t total = 0;
      for (const auto& constant : q4kConstants) {
        total += constant.ownedBytes();
      }
      for (const auto& values : int32Constants) total += values.size() * sizeof(int32_t);
      for (const auto& values : floatConstants) total += values.size() * sizeof(float);
      for (const auto& values : boolConstants) total += values.size();
      return total;
    }

    void invalidate() {
      std::lock_guard<std::mutex> lock(executionMutex);
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 31
      if (reusableExecution) {
        ANeuralNetworksExecution_free(reusableExecution);
        reusableExecution = nullptr;
      }
      reusableExecutionDisabled = false;
#endif
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
      if (burst) {
        ANeuralNetworksBurst_free(burst);
        burst = nullptr;
      }
      burstInitAttempted = false;
#endif
      if (compilation) {
        ANeuralNetworksCompilation_free(compilation);
        compilation = nullptr;
      }
      if (model) {
        ANeuralNetworksModel_free(model);
        model = nullptr;
      }
#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
      sharedArena.release();
#endif
      // Large operand buffers must outlive the NNAPI model, but not the model
      // itself. Release their capacity immediately after model teardown so a
      // cache invalidation does not retain dense INT8 copies until plan deletion.
      std::vector<QuantizedQ4KConstant>().swap(q4kConstants);
      std::vector<std::vector<int32_t>>().swap(int32Constants);
      std::vector<std::vector<float>>().swap(floatConstants);
      std::vector<std::vector<uint8_t>>().swap(boolConstants);
      std::vector<PersistentStagingBuffer>().swap(inputStaging);
      std::vector<PersistentStagingBuffer>().swap(outputStaging);
      reusableBoundInputPtrs.clear();
      reusableBoundInputSizes.clear();
      scratchBoundInputPtrs.clear();
      scratchBoundInputSizes.clear();
      emittedCalibratedIdentity.clear();
      sourceWeightIdentity.clear();
      sourceLoweringIdentity.clear();
      loweringCacheIdentity.clear();
      backendCacheAbi.clear();
      requestedOutputIdentity.clear();
      modelIoIdentity.clear();
      deviceProfileIdentity.clear();
      compilationIdentity.clear();
      evidenceIdentity.clear();
      centralMembers.clear();
      runtimeBindings.clear();
      valid = false;
    }

    ~CompiledModel() { invalidate(); }

    // Address-stable: NNAPI can retain pointers into this artifact's constants.
    CompiledModel() = default;
    CompiledModel(const CompiledModel&) = delete;
    CompiledModel& operator=(const CompiledModel&) = delete;
    CompiledModel(CompiledModel&&) = delete;
    CompiledModel& operator=(CompiledModel&&) = delete;
  };

  // Non-owning registry used only by invalidateCache(). The plan's GraphSegment
  // owns each compiled artifact, so destroying a context releases its NNAPI
  // model/compilation instead of retaining it in this process-wide singleton.
  CompiledSegmentRegistry<CompiledModel> compiledArtifacts_;
  CompilationAuditStore lastCompilationAudit_;

  // Build the NNAPI model for a segment — adds operands and operations
  bool buildModel(ANeuralNetworksModel* model, CompiledModel& compiled,
                  NativeSlot* slots, int startSlot, int endSlot,
                  NDArray** externalInputs, int numExternalInputs,
                  NDArray** outputSlots, int totalOutputSlots,
                  int totalSlots,
                  const int* requestedOutputSlotIndices,
                  int numRequestedOutputs,
                  std::vector<int>& operationSourceSlots,
                  std::vector<ANeuralNetworksOperationType>* operationTypes = nullptr,
                  std::string* failureReason = nullptr,
                  int* failureSlot = nullptr);

  // Add an NDArray's tensor descriptor as an NNAPI operand, returning its
  // operand index in *outIdx. Metadata-only: never reads or duplicates the
  // array's backing storage (executeSegment handles live contiguity staging).
  // Unsupported floating/non-floating types fail the model build cleanly so
  // the segment is declined instead of computing on silently converted values.
  bool addOperand(ANeuralNetworksModel* model, NDArray* arr, uint32_t& nextOperand,
                  uint32_t* outIdx);

  // The capability profile of the device resolveRequiredAcceleratorDevice()
  // selected, registered with kernelspec::registerDeviceProfile() and
  // returned by slotDeviceProfile() for every slot this backend admits.
  kernelspec::DeviceProfile nnapiDeviceProfile_;
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_NNAPI
#endif  // LIBND4J_NNAPI_GRAPH_BACKEND_H
