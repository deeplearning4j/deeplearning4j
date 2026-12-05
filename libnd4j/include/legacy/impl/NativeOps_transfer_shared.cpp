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

/**
 * NativeOps test hooks for the DataTransferManager, so platform-tests can drive it on every backend.
 *
 * Provides:
 *   - dtmTransfer / dtmCopyArray / dtmControl: one manager call, optionally inside a stream capture or a DSP
 *     replay scope, plus the raw copy and runtime queries the tests check the manager against
 *   - dtmAllocate / dtmRelease: the manager's pinned, device and staging memory, and raw runtime allocations
 * The operation codes are documented in NativeOps.h. What differs per backend lives behind
 * legacy/NativeOpsTransferHooks.h.
 */

#include <execution/AffinityManager.h>
#include <execution/DataTransferManager.h>
#include <execution/DeviceManager.h>
#include <graph/DspThreadState.h>
#include <legacy/NativeOps.h>
#include <legacy/NativeOpsTransferHooks.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

using sd::modelparallel::AsyncTransfer;
using sd::modelparallel::DataTransferManager;
using sd::modelparallel::TransferDirection;
using sd::modelparallel::TransferRequest;
using sd::modelparallel::TransferResult;
using sd::modelparallel::TransferStats;
using sd::modelparallel::TransferStatus;

namespace {

constexpr int kResultSlots = 16;

// The returned message must outlive the call; JavaCPP copies it into a Java string before this thread
// makes another hook call.
thread_local std::string tl_hookMessage;

// Runs `body` inside `scope`: 0 = none, 1 = a stream capture, 2 = a DSP replay.
void runInScope(const char* hook, int scope, const std::function<void()>& body) {
  switch (scope) {
    case 0:
      body();
      return;
    case 1:
      sd::transferhooks::runInStreamCapture(hook, body);
      return;
    case 2: {
      sd::graph::DspReplayGuard replay(true);
      body();
      return;
    }
    default: {
      const std::string message = std::string(hook) + ": scope must be 0 (none), 1 (stream capture) or 2 (DSP " +
                                  "replay), got " + std::to_string(scope);
      THROW_EXCEPTION(message.c_str());
    }
  }
}

void clearResult(double* result) {
  if (result != nullptr) std::fill(result, result + kResultSlots, 0.0);
}

const char* report(const TransferResult& transfer, double* result) {
  if (result != nullptr) {
    result[0] = transfer.success ? 1.0 : 0.0;
    result[1] = static_cast<double>(transfer.transferId);
    result[2] = transfer.durationMs;
    result[3] = transfer.bandwidthGBps;
  }
  tl_hookMessage = transfer.errorMessage;
  return tl_hookMessage.c_str();
}

const char* reportSuccess() {
  tl_hookMessage.clear();
  return tl_hookMessage.c_str();
}

void writeStats(const TransferStats& stats, double* out) {
  out[0] = static_cast<double>(stats.totalTransfers);
  out[1] = static_cast<double>(stats.successfulTransfers);
  out[2] = static_cast<double>(stats.failedTransfers);
  out[3] = static_cast<double>(stats.totalBytesTransferred);
  out[4] = stats.totalTimeMs;
  out[5] = stats.averageBandwidthGBps;
  out[6] = stats.peakBandwidthGBps;
  const TransferDirection directions[] = {TransferDirection::HOST_TO_DEVICE, TransferDirection::DEVICE_TO_HOST,
                                          TransferDirection::DEVICE_TO_DEVICE, TransferDirection::HOST_TO_HOST};
  for (int i = 0; i < 4; i++) {
    const auto transfers = stats.transfersByDirection.find(directions[i]);
    out[7 + i] = transfers == stats.transfersByDirection.end() ? 0.0 : static_cast<double>(transfers->second);
    const auto bytes = stats.bytesByDirection.find(directions[i]);
    out[11 + i] = bytes == stats.bytesByDirection.end() ? 0.0 : static_cast<double>(bytes->second);
  }
}

// What a submitted request's callback saw. Shared with the callback, which the manager keeps until waitFor
// collects the request.
struct CallbackRecord {
  std::atomic<int> calls{0};
  std::atomic<uint64_t> transferId{0};
  std::atomic<int> status{-1};
};

}  // namespace

const char* dtmTransfer(sd::Pointer src, sd::Pointer dst, sd::LongType bytes, int srcDevice, int dstDevice,
                        int operation, int scope, double* result) {
  clearResult(result);
  if (bytes < 0) THROW_EXCEPTION("dtmTransfer: the byte count is negative");
  const auto size = static_cast<size_t>(bytes);
  auto& manager = DataTransferManager::getInstance();
  TransferResult transfer;

  switch (operation) {
    case 0:
    case 1:
      runInScope("dtmTransfer", scope,
                 [&]() { transfer = manager.transfer(src, dst, size, srcDevice, dstDevice, operation == 1); });
      return report(transfer, result);
    case 2:
    case 3:
      runInScope("dtmTransfer", scope,
                 [&]() { transfer = manager.p2pTransfer(src, dst, size, srcDevice, dstDevice, operation == 3); });
      return report(transfer, result);
    case 4: {
      auto record = std::make_shared<CallbackRecord>();
      uint64_t id = 0;
      runInScope("dtmTransfer", scope, [&]() {
        TransferRequest request;
        request.srcPtr = src;
        request.dstPtr = dst;
        request.bytes = size;
        request.srcDevice = srcDevice;
        request.dstDevice = dstDevice;
        request.callback = [record](uint64_t transferId, TransferStatus status) {
          record->transferId.store(transferId);
          record->status.store(static_cast<int>(status));
          record->calls.fetch_add(1);
        };
        id = manager.submitAsync(request);
      });
      if (result != nullptr) {
        // Submitted; waitFor reports how the transfer ended.
        result[0] = 1.0;
        result[1] = static_cast<double>(id);
        result[4] = record->calls.load();
        result[5] = static_cast<double>(record->transferId.load());
        result[6] = record->status.load();
        result[7] = manager.isComplete(id) ? 1.0 : 0.0;
      }
      return reportSuccess();
    }
    case 5: {
      bool completeBeforeWait = false;
      runInScope("dtmTransfer", scope, [&]() {
        AsyncTransfer async(src, dst, size, srcDevice, dstDevice);
        completeBeforeWait = async.isComplete();
        transfer = async.wait();
      });
      if (result != nullptr) result[7] = completeBeforeWait ? 1.0 : 0.0;
      return report(transfer, result);
    }
    case 6:
      runInScope("dtmTransfer", scope, [&]() { sd::transferhooks::rawCopy(srcDevice, dst, src, size); });
      if (result != nullptr) result[0] = 1.0;
      return reportSuccess();
    default:
      THROW_EXCEPTION("dtmTransfer: operation must be 0 to 6");
      return nullptr;
  }
}

const char* dtmCopyArray(OpaqueNDArray src, OpaqueNDArray dst, int srcDevice, int dstDevice, int operation,
                         bool async, int scope, double* result) {
  clearResult(result);
  if (src == nullptr || dst == nullptr) THROW_EXCEPTION("dtmCopyArray: the source or destination array is null");
  auto& manager = DataTransferManager::getInstance();
  TransferResult transfer;
  std::function<void()> call;
  switch (operation) {
    case 0:
      call = [&]() { transfer = manager.copyToDevice(src, dst, dstDevice, async); };
      break;
    case 1:
      call = [&]() { transfer = manager.copyToHost(src, dst, async); };
      break;
    case 2:
      call = [&]() { transfer = manager.copyFromHost(src, dst, dstDevice, async); };
      break;
    case 3:
      call = [&]() { transfer = manager.p2pCopy(src, dst, srcDevice, dstDevice, async); };
      break;
    default:
      THROW_EXCEPTION("dtmCopyArray: operation must be 0 to 3");
      return nullptr;
  }
  runInScope("dtmCopyArray", scope, call);
  return report(transfer, result);
}

const char* dtmControl(int operation, sd::LongType idOrBytes, int device, int otherDevice, int scope,
                       double* result) {
  clearResult(result);
  double scratch[kResultSlots] = {};
  double* out = result != nullptr ? result : scratch;
  auto& manager = DataTransferManager::getInstance();
  const auto id = static_cast<uint64_t>(idOrBytes);
  TransferResult transfer;
  bool collected = false;
  std::function<void()> call;
  switch (operation) {
    case 0:
      call = [&]() {
        transfer = manager.waitFor(id);
        collected = true;
      };
      break;
    case 1:
      call = [&]() { out[0] = manager.isComplete(id) ? 1.0 : 0.0; };
      break;
    case 2:
      call = [&]() { out[0] = manager.cancel(id) ? 1.0 : 0.0; };
      break;
    case 3:
      call = [&]() { out[0] = manager.getPendingCount(); };
      break;
    case 4:
      call = [&]() { manager.waitAll(); };
      break;
    case 5:
      call = [&]() { manager.synchronizeDevice(device); };
      break;
    case 6:
      call = [&]() { manager.synchronizeAll(); };
      break;
    case 7:
      call = [&]() { writeStats(manager.getStats(), out); };
      break;
    case 8:
      call = [&]() { manager.resetStats(); };
      break;
    case 9:
      call = [&]() { manager.setBandwidthTracking(idOrBytes != 0); };
      break;
    case 10:
      call = [&]() {
        sd::modelparallel::ModelParallelConfig config;
        out[0] = manager.initialize(config) ? 1.0 : 0.0;
        out[1] = config.enableP2P ? 1.0 : 0.0;
        out[2] = config.asyncCommunication ? 1.0 : 0.0;
      };
      break;
    case 11:
      call = [&]() { out[0] = manager.isInitialized() ? 1.0 : 0.0; };
      break;
    case 12:
      call = [&]() { out[0] = static_cast<double>(reinterpret_cast<uintptr_t>(&manager)); };
      break;
    case 13:
      call = [&]() { out[0] = manager.isP2PAvailable(device, otherDevice) ? 1.0 : 0.0; };
      break;
    case 14:
      call = [&]() {
        sd::transferhooks::takeRuntimeError();
        out[0] = manager.enableP2P(device, otherDevice) ? 1.0 : 0.0;
        out[1] = sd::transferhooks::takeRuntimeError();
      };
      break;
    case 15:
      call = [&]() { out[0] = manager.estimateTransferTime(static_cast<size_t>(idOrBytes), device, otherDevice); };
      break;
    case 16:
      call = [&]() {
        out[0] = idOrBytes > 0 ? manager.benchmarkBandwidth(device, otherDevice, static_cast<size_t>(idOrBytes))
                               : manager.benchmarkBandwidth(device, otherDevice);
      };
      break;
    case 17:
      call = [&]() {
        int type = 0;
        int owner = -1;
        sd::transferhooks::pointerAttributes(reinterpret_cast<const void*>(idOrBytes), &type, &owner);
        out[0] = type;
        out[1] = owner;
      };
      break;
    case 18:
      call = [&]() { sd::transferhooks::synchronizeDevice(device); };
      break;
    case 19:
      call = [&]() {
        out[0] = sd::transferhooks::currentRuntimeDevice();
        out[1] = sd::AffinityManager::currentDeviceId();
      };
      break;
    case 20:
      call = [&]() { out[0] = sd::modelparallel::DeviceManager::getInstance().initialize() ? 1.0 : 0.0; };
      break;
    case 21:
      call = [&]() {
        sd::transferhooks::takeRuntimeError();
        manager.disableP2P(device, otherDevice);
        out[1] = sd::transferhooks::takeRuntimeError();
      };
      break;
    case 22:
      call = [&]() { out[0] = manager.getP2PBandwidth(device, otherDevice); };
      break;
    case 23:
      call = [&]() { sd::transferhooks::poolCaptureHold(device, static_cast<int>(idOrBytes), out); };
      break;
    default:
      THROW_EXCEPTION("dtmControl: operation must be 0 to 23");
      return nullptr;
  }
  runInScope("dtmControl", scope, call);
  return collected ? report(transfer, result) : reportSuccess();
}

sd::Pointer dtmAllocate(int kind, int deviceId, sd::LongType bytes) {
  if (bytes < 0) THROW_EXCEPTION("dtmAllocate: the byte count is negative");
  const auto size = static_cast<size_t>(bytes);
  auto& manager = DataTransferManager::getInstance();
  switch (kind) {
    case 0:
      return manager.allocatePinnedMemory(size);
    case 1:
      return manager.allocateDeviceMemory(deviceId, size);
    case 2:
      return manager.getStagingBuffer(size, deviceId);
    case 3:
      return sd::transferhooks::rawAllocate(deviceId, size);
    default:
      THROW_EXCEPTION("dtmAllocate: kind must be 0 to 3");
      return nullptr;
  }
}

void dtmRelease(int kind, int deviceId, sd::Pointer pointer) {
  auto& manager = DataTransferManager::getInstance();
  switch (kind) {
    case 0:
      manager.freePinnedMemory(pointer);
      return;
    case 1:
      manager.freeDeviceMemory(deviceId, pointer);
      return;
    case 2:
      manager.releaseStagingBuffer(pointer);
      return;
    case 3:
      sd::transferhooks::rawRelease(deviceId, pointer);
      return;
    default:
      THROW_EXCEPTION("dtmRelease: kind must be 0 to 3");
  }
}
