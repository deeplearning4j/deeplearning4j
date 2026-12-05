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

// The one Level Zero device runtime every lane of the Level Zero chip addresses (ADR-0193 section 3): the driver
// enumerateLevelZeroDevices lists, ONE process-wide context on it, and per device ordinal its handle, compute queue
// group and measured properties. LevelZeroReplayHandle, LevelZeroKernelProducer and TritonTargetDispatch use it
// instead of opening contexts of their own, so a module, an allocation and a command list of any of them live in the
// same context and can be combined.
//
// LevelZeroBufferMirrors is the chip's device-memory model for CPU-tree arrays. The CPU tree's DataBuffer has no
// device side (setSpecial/allocateSpecial are no-ops, special() is nullptr), so a lane that runs kernels on an array
// owns a device copy of its host buffer. Around each submission the lane stages the host contents its kernels read
// into USM host memory (stageIn), the submission itself copies staging -> device before its kernels and device ->
// staging after them (appendUploads / appendDownloads, in the lane's own command list), and once the submission
// completed the lane copies what the kernels wrote back to the arrays (stageOut). The command list only ever copies
// between Level Zero allocations, never from pageable memory. Coherence lives only at that lane boundary; no helper
// copies or syncs on its own.

#ifndef LIBND4J_LEVELZERO_DEVICE_RUNTIME_H
#define LIBND4J_LEVELZERO_DEVICE_RUNTIME_H

#include <system/common.h>

#ifdef HAVE_LEVELZERO

#include <level_zero/ze_api.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace graph {

// One Level Zero GPU as every lane on the chip addresses it. The handles are owned by LevelZeroDeviceRuntime and
// live for the process; the property structs are the driver's own answers, queried once.
struct LevelZeroDeviceHandles {
  ze_driver_handle_t driver = nullptr;
  ze_context_handle_t context = nullptr;
  ze_device_handle_t device = nullptr;
  // The command queue group a compute queue / command list is created on (levelZeroComputeQueueGroup).
  uint32_t computeQueueOrdinal = 0;
  ze_device_properties_t deviceProps{};
  ze_device_compute_properties_t computeProps{};
  ze_device_module_properties_t moduleProps{};
};

class SD_LIB_EXPORT LevelZeroDeviceRuntime {
 public:
  static LevelZeroDeviceRuntime& getInstance();

  // The handles of GPU `ordinal` (the enumerateLevelZeroDevices order every lane and the device-profile report
  // share). Empty when `*out` is set; otherwise why there is no such device (an enumeration, context or property
  // query failure, named with its ze_result_t, or an ordinal out of range). Thread-safe; the first call per ordinal
  // queries the driver, later calls return the cached handles.
  std::string device(int ordinal, const LevelZeroDeviceHandles** out);

  // How many GPUs the driver lists; 0 when the host has no Level Zero GPU.
  int deviceCount();

  LevelZeroDeviceRuntime(const LevelZeroDeviceRuntime&) = delete;
  LevelZeroDeviceRuntime& operator=(const LevelZeroDeviceRuntime&) = delete;

 private:
  LevelZeroDeviceRuntime() = default;
  ~LevelZeroDeviceRuntime();
  // Enumerates once and creates the process-wide context. Caller holds mutex_.
  std::string initializeLocked();

  std::mutex mutex_;
  bool initialized_ = false;
  std::string initFailure_;
  ze_driver_handle_t driver_ = nullptr;
  ze_context_handle_t context_ = nullptr;
  std::vector<ze_device_handle_t> devices_;
  // Filled per ordinal on first use; `measured_[i]` says whether `handles_[i]` holds the queried properties.
  std::vector<LevelZeroDeviceHandles> handles_;
  std::vector<bool> measured_;
};

// Device copies of the host buffers one lane's recorded work reads and writes (ADR-0193 section 3). Owned by the lane
// (a replay handle, a compiled Triton segment); every Level Zero allocation is freed when the owner is. A host range
// is mirrored once: asking again for the same base and length returns the same device pointer, so a re-recorded
// command list rebinds nothing. Not thread-safe: one lane records and submits from one thread.
class SD_LIB_EXPORT LevelZeroBufferMirrors {
 public:
  // What the lane's kernels do with the range. A range a kernel writes is mirrored READ_WRITE by its owner unless
  // the kernel provably writes every byte: a partial write (a scatter, an accumulation) must not replace the bytes
  // it left alone with device garbage on the way back.
  enum class Access { READ, WRITE, READ_WRITE };

  explicit LevelZeroBufferMirrors(int deviceOrdinal);
  ~LevelZeroBufferMirrors();

  LevelZeroBufferMirrors(const LevelZeroBufferMirrors&) = delete;
  LevelZeroBufferMirrors& operator=(const LevelZeroBufferMirrors&) = delete;

  // The device copy of the `bytes`-long host range at `host`, registered for `access`. A null `host` or a zero
  // length is rejected (a lane never binds an address it cannot back), and so is a range that overlaps an already
  // mirrored one without being it (two device copies of one host byte could not both be written back). Empty when
  // `*device` is set; otherwise why. Registering the same range again widens its access (READ + WRITE ->
  // READ_WRITE) and returns the same pointer.
  std::string mirror(const void* host, size_t bytes, Access access, void** device);

  // The device copy of an already mirrored range whose recorded staging covers `access`, without registering
  // anything: empty when `*device` is set, otherwise why not (the range was never mirrored, or it is not staged in
  // the direction `access` needs). A recorded submission copies only the ranges, and only the directions, mirrored
  // when it was recorded, so a lane whose operand moved to another host buffer must re-record rather than bind it.
  std::string find(const void* host, size_t bytes, Access access, void** device) const;

  // Host side, before the submission: copies every range its kernels read (READ, READ_WRITE) into its staging.
  void stageIn() const;
  // Host side, after the submission completed: copies every range its kernels write (WRITE, READ_WRITE) from its
  // staging back to the host buffer.
  void stageOut() const;

  // Appends to `list` the staging -> device copy of every range its kernels read, then a barrier so the kernels
  // appended after it see them. Empty on success; otherwise the failing call.
  std::string appendUploads(ze_command_list_handle_t list) const;

  // Appends to `list` a barrier after the kernels, then the device -> staging copy of every range they write.
  std::string appendDownloads(ze_command_list_handle_t list) const;

  // Following operands to new host buffers between submissions. The recorded submission copies fixed staging and
  // device buffers, so a mirror follows its operand to another host buffer of the same size by changing only the host
  // address stageIn/stageOut copy: no command and no kernel argument changes. beginRetarget opens one refresh pass.
  // retarget binds the mirror whose device copy is `device` to `host`; it fails when the size differs, when
  // `access` is not staged, or when another operand already bound that mirror to a different host buffer in this
  // pass (operands recorded on one buffer that now live on two need their own copies: re-record). endRetarget fails
  // when two mirrors now cover overlapping host ranges. Empty on success; otherwise why.
  void beginRetarget();
  std::string retarget(void* device, const void* host, size_t bytes, Access access);
  std::string endRetarget() const;

  // Releases every mirror (device and staging memory freed); the lane re-registers what it records next. Only
  // between submissions: nothing may still be executing on the copies.
  void clear();

  bool empty() const { return entries_.empty(); }
  int deviceOrdinal() const { return deviceOrdinal_; }

 private:
  struct Entry {
    void* host = nullptr;
    size_t bytes = 0;
    void* staging = nullptr;
    void* device = nullptr;
    bool read = false;
    bool write = false;
    // Bound by an operand in the open retarget pass.
    bool retargeted = false;
  };
  int deviceOrdinal_ = 0;
  std::vector<Entry> entries_;
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO

#endif  // LIBND4J_LEVELZERO_DEVICE_RUNTIME_H
