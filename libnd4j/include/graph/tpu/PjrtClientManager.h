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

#ifndef LIBND4J_PJRT_CLIENT_MANAGER_H
#define LIBND4J_PJRT_CLIENT_MANAGER_H

#include <system/common.h>

#ifdef SD_TPU

#include <array/NDArray.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * Process-wide owner of the runtime-loaded PJRT plugin and client.
 *
 * The PJRT C API header defines the ABI, but the plugin remains a runtime
 * dependency: libnd4jtpu never links libtpu (or another PJRT plugin). All
 * public handles are opaque so PJRT types do not leak through the graph API.
 */
class SD_LIB_EXPORT PjrtClientManager {
 public:
  /**
   * Process-lifetime singleton. Native plan shutdown deliberately leaves
   * backend runtimes alive until process exit, matching the plan-cache shutdown
   * contract and avoiding static-destruction order races with replay handles.
   */
  static PjrtClientManager& getInstance();

  /** Initialize the selected plugin and client. Safe to call repeatedly. */
  bool initialize();

  /** True when a client with at least one addressable device is ready. */
  bool isAvailable() const;

  /** True only when the loaded PJRT client reports a TPU platform. */
  bool isTpuPlatform() const;

  /**
   * True when the PJRT CPU oracle target is selected: Environment's pjrt().cpuPlugin()
   * (nd4j.environment.pjrtCpuPlugin / ND4J_PJRT_CPU_PLUGIN) was non-empty when the manager initialized,
   * or, before it has initialized, is non-empty now. The oracle loads exactly that plugin and requires
   * its client to report the "cpu" platform: no other plugin is probed and nothing falls back to libtpu.
   */
  bool isCpuOracleTarget() const;

  /**
   * True when the loaded client is the process's execution target: a TPU platform (the TPU target),
   * or the "cpu" client the configured plugin created (the oracle target). This is the one availability
   * verdict every consumer asks (TpuGraphBackend::isAvailable, the NativeOps device queries); a CPU
   * client the oracle option did not select is not a target.
   */
  bool isExecutionTarget() const;

  /**
   * The target in words, for diagnostics and unavailable reasons: what is loaded and why it is or is
   * not usable ("PJRT CPU oracle (plugin ..., platform 'cpu', 1 device(s))", "TPU (platform 'tpu')",
   * or the reason no target exists).
   */
  std::string describeTarget() const;

  /**
   * The failure text of a module PJRT_Client_Compile rejected: `diagnostic` (getLastError(), read right
   * after the failed compile) followed by the module itself, so an emitter defect the compiler found
   * is read from one message instead of being rebuilt from a diagnostic that names no op.
   */
  static std::string describeRejectedProgram(const std::string& diagnostic, const std::string& program,
                                             const std::string& format);

  std::string getPlatformName() const;
  int getDeviceCount() const;
  std::vector<void*> getDevices() const;
  std::string getDeviceName(int deviceIdx) const;
  // The vendor-reported device kind PJRT_DeviceDescription_Kind returned for
  // device deviceIdx (e.g. a libtpu "v5e-8" or "v4-8" chip string), empty
  // when the plugin did not provide one. The StableHLO device profile names
  // it in deviceId/acceleratorName, so the offline coverage samples'
  // "tpu:v4"/"tpu:v5e" ids and the live registration are checkable against
  // each other instead of two uncorrelated names.
  std::string getDeviceKind(int deviceIdx) const;
  LongType getDeviceTotalMemory(int deviceIdx) const;
  LongType getDeviceFreeMemory(int deviceIdx) const;
  bool setCurrentDevice(int deviceIdx);
  int getCurrentDevice() const;

  /**
   * Upload an NDArray value to one addressable PJRT device.
   *
   * `elementType` is the element type the device buffer carries. DataType::UNKNOWN
   * (the default) is the array's own dtype, which is every caller that holds no
   * storage view. A storage-view operand (ADR-0141 "A storage-view operand") reads
   * the array's bytes as the same-width integer of its storage, so a module
   * parameter of that operand is uploaded as that type: the host bytes cross
   * unchanged, never converted (a BOOL array read as INT8 uploads as s8, every
   * byte exact, which pred could not keep). A type that is not a same-width
   * reinterpretation of the array's dtype is refused, never converted.
   *
   * The buffer holds the type's CARRIER (stableHloCarrierType, ADR-0184), the type
   * the lowered module's parameters are spelled with: an FP8 array is its UINT8 code
   * and a DOUBLE array is its UINT64 pattern -- the device has no f64, so the module
   * computes on the host's 64 bits exactly (the soft binary64, FP64_SOFT_EXACT). Both
   * cross as the same bytes: nothing is rounded or widened here.
   */
  void* createBuffer(NDArray* array, int deviceIdx = 0, DataType elementType = DataType::UNKNOWN);

  /** Destroy a PJRT_Buffer returned by createBuffer() or execute(). */
  void destroyBuffer(void* buffer);

  /**
   * Copy one PJRT output buffer into a dense C-order NDArray.
   *
   * `elementType` is the element type the device buffer must carry, with the
   * same meaning as createBuffer(): UNKNOWN (the default) is the destination's own
   * dtype, a storage-view output names its integer view type, and the bytes land
   * in `destination` unchanged. The buffer's element type is checked against it,
   * so a module whose result type disagrees with its operand fails here, loudly.
   * The buffer is the type's carrier, as in createBuffer(): a DOUBLE destination
   * receives the module's UINT64 patterns, the same bytes.
   */
  bool bufferToArray(void* buffer, NDArray* destination, DataType elementType = DataType::UNKNOWN);

  /** Compile an MLIR/StableHLO program for the selected device. */
  void* compile(const void* programBytes, size_t programSize,
                const char* programFormat = "mlir", int deviceIdx = 0);

  /**
   * Execute a loaded executable on one addressable device. Returned output
   * buffers are owned by the caller and must be destroyed with destroyBuffer().
   * `retainedInputs` names the argument positions whose buffers the caller
   * keeps for later executions; the runtime is told not to donate them.
   */
  bool execute(void* executable, void** inputBuffers, int numInputs,
               int deviceIdx, std::vector<void*>& outputBuffers,
               const std::vector<int64_t>& retainedInputs = std::vector<int64_t>());

  /** Release a loaded executable. */
  void destroyExecutable(void* executable);

  /** Monotonically invalidate backend compilation state. */
  void invalidateCompilationCache();
  uint64_t compilationGeneration() const;

  /** Thread-safe error snapshot. */
  std::string getLastError() const;

 private:
  PjrtClientManager();
  ~PjrtClientManager();

  PjrtClientManager(const PjrtClientManager&) = delete;
  PjrtClientManager& operator=(const PjrtClientManager&) = delete;

  static PjrtClientManager* instance_;
  static std::once_flag instanceOnce_;
  static thread_local int currentDevice_;

  bool loadLibrary();
  bool initClient();
  void shutdownUnlocked();
  bool consumeError(void* error, const char* operation);
  bool awaitAndDestroyEvent(void* event, const char* operation);
  void setLastError(const std::string& message);
  bool validDeviceIndex(int deviceIdx) const;

  void* libHandle_ = nullptr;
  void* pjrtApi_ = nullptr;
  void* client_ = nullptr;
  std::vector<void*> devices_;
  std::vector<std::string> deviceNames_;
  std::vector<std::string> deviceKinds_;
  std::string platformName_;
  // The PJRT CPU plugin path the current (or last) initialize() attempt selected from
  // Environment's pjrt().cpuPlugin(); empty selects the TPU target. Guarded by initMutex_.
  std::string cpuOraclePlugin_;

  mutable std::mutex initMutex_;
  mutable std::mutex errorMutex_;
  mutable std::mutex executionMutex_;
  bool initialized_ = false;
  uint64_t compilationGeneration_ = 1;
  std::string lastError_;
};

}  // namespace graph
}  // namespace sd

#endif  // SD_TPU
#endif  // LIBND4J_PJRT_CLIENT_MANAGER_H
