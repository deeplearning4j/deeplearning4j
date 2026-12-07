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
// @author raver119@gmail.com
//
#include "../MemoryCounter.h"

#include <execution/AffinityManager.h>
#include <helpers/logger.h>
#include <memory/MemoryUtils.h>
#include <mutex>
#include <limits>
#include <sstream>
#include <system/Environment.h>

namespace sd {
namespace memory {

MemoryCounter::MemoryCounter() {
  auto numDevices = AffinityManager::numberOfDevices();

  // setting default 0s
  for (int e = 0; e < numDevices; e++) {
    _deviceLimits[e] = 0;
    _deviceCounters[e] = 0;
  }

  // setting initial values for limits
  _groupLimits[HOST] = Environment::getInstance().maxPrimaryMemory();
  _groupLimits[DEVICE] = Environment::getInstance().maxSpecialMemory();

  // setting initial counter values
  _groupCounters[HOST] = 0;
  _groupCounters[DEVICE] = 0;

  // init soft limit from Environment (reads SD_CPU_SOFT_LIMIT_PERCENT env var)
  int softLimit = Environment::getInstance().cpuSoftLimitPercent();
  if (softLimit > 0 && softLimit <= 100) {
    _softLimitPercent.store(softLimit, std::memory_order_relaxed);
  }
}

MemoryCounter& MemoryCounter::getInstance() {
  static MemoryCounter* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new MemoryCounter();
  });
  return *instance;
}

void MemoryCounter::countIn(int deviceId, LongType numBytes) {
  std::lock_guard<std::mutex> lock(_locker);
  _deviceCounters[deviceId] += numBytes;
}

void MemoryCounter::countIn(MemoryType group, LongType numBytes) {
  std::lock_guard<std::mutex> lock(_locker);
  _groupCounters[group] += numBytes;
}

void MemoryCounter::countOut(int deviceId, LongType numBytes) {
  std::lock_guard<std::mutex> lock(_locker);
  _deviceCounters[deviceId] -= numBytes;
}

void MemoryCounter::countOut(MemoryType group, LongType numBytes) {
  std::lock_guard<std::mutex> lock(_locker);
  _groupCounters[group] -= numBytes;
}

bool MemoryCounter::validate(LongType numBytes) {
  auto deviceId = AffinityManager::currentDeviceId();
  return validateDevice(deviceId, numBytes);
}

bool MemoryCounter::validateDevice(int deviceId, LongType numBytes) {
  std::lock_guard<std::mutex> lock(_locker);
  auto dLimit = _deviceLimits[deviceId];
  if (dLimit <= 0) return true;

  auto dAlloc = _deviceCounters[deviceId];

  return numBytes + dAlloc <= dLimit;
}

bool MemoryCounter::validateGroup(MemoryType group, LongType numBytes) {
  std::lock_guard<std::mutex> lock(_locker);
  auto gLimit = _groupLimits[group];
  if (gLimit <= 0) return true;

  auto gAlloc = _groupCounters[group];

  return numBytes + gAlloc <= gLimit;
}

bool MemoryCounter::transferDeviceAllocation(int fromDevice, LongType fromBytes,
                                             int toDevice, LongType toBytes, bool commit) {
  if (fromBytes < 0 || toBytes < 0 || (fromBytes > 0 && fromDevice < 0) ||
      (toBytes > 0 && toDevice < 0)) {
    THROW_EXCEPTION("MemoryCounter::transferDeviceAllocation: invalid allocation charge or device");
  }

  std::lock_guard<std::mutex> lock(_locker);
  // Resolve all map entries before changing any counter (insertion can throw).
  LongType* source = fromBytes > 0 ? &_deviceCounters[fromDevice] : nullptr;
  LongType* target = toBytes > 0 ? &_deviceCounters[toDevice] : nullptr;
  LongType& group = _groupCounters[DEVICE];
  const LongType targetLimit = toBytes > 0 ? _deviceLimits[toDevice] : 0;
  const LongType groupLimit = _groupLimits[DEVICE];
  const LongType groupDelta = toBytes - fromBytes;
  const bool sameDevice = source != nullptr && target != nullptr && fromDevice == toDevice;
  const LongType targetDelta = toBytes - (sameDevice ? fromBytes : 0);

  // Corrupt accounting is not an ordinary capacity refusal. Validate the full
  // outgoing charge even for net-neutral/same-device transfers, before limits
  // or mutation: a negative balance must never become apparent free capacity.
  auto invalidAccounting = [&](const char* reason) {
    std::ostringstream message;
    message << "MemoryCounter::transferDeviceAllocation: accounting invariant violated (" << reason
            << ") fromDevice=" << fromDevice << " fromBytes=" << fromBytes
            << " toDevice=" << toDevice << " toBytes=" << toBytes
            << " sourceCounter=" << (source ? *source : 0)
            << " targetCounter=" << (target ? *target : 0)
            << " groupCounter=" << group << " targetLimit=" << targetLimit
            << " groupLimit=" << groupLimit << " commit=" << commit;
    THROW_EXCEPTION(message.str().c_str());
  };
  if (source != nullptr && *source < 0) invalidAccounting("negative source");
  if (target != nullptr && *target < 0) invalidAccounting("negative target");
  if (group < 0) invalidAccounting("negative DEVICE group");
  if (source != nullptr && *source < fromBytes) invalidAccounting("source debit exceeds charge");
  if (group < fromBytes) invalidAccounting("DEVICE group debit exceeds charge");
  if (target != nullptr && targetDelta > 0 &&
      *target > std::numeric_limits<LongType>::max() - targetDelta)
    invalidAccounting("target overflow");
  if (groupDelta > 0 && group > std::numeric_limits<LongType>::max() - groupDelta)
    invalidAccounting("DEVICE group overflow");

  auto acceptsDelta = [](LongType allocated, LongType delta, LongType limit) {
    return delta <= 0 || limit <= 0 || allocated + delta <= limit;
  };
  auto reject = [&](const char* reason) {
    sd_printf("MEMORY_TRANSFER_REJECT reason=%s fromDevice=%d fromBytes=%lld toDevice=%d toBytes=%lld sourceCounter=%lld targetCounter=%lld targetDelta=%lld targetLimit=%lld groupCounter=%lld groupDelta=%lld groupLimit=%lld commit=%d\n",
              reason, fromDevice, static_cast<long long>(fromBytes), toDevice,
              static_cast<long long>(toBytes), static_cast<long long>(source ? *source : 0),
              static_cast<long long>(target ? *target : 0), static_cast<long long>(targetDelta),
              static_cast<long long>(targetLimit), static_cast<long long>(group),
              static_cast<long long>(groupDelta), static_cast<long long>(groupLimit), static_cast<int>(commit));
    return false;
  };
  if (target != nullptr && !acceptsDelta(*target, targetDelta, targetLimit)) return reject("target");
  if (!acceptsDelta(group, groupDelta, groupLimit)) return reject("group");

  if (commit) {
    // Do not call countIn/countOut/validate here: _locker is nonrecursive.
    if (sameDevice) {
      *target += targetDelta;
    } else {
      if (source != nullptr) *source -= fromBytes;
      if (target != nullptr) *target += toBytes;
    }
    group += groupDelta;
  }
  return true;
}

namespace {

bool validateSoftLimitWithHostUsage(int softLimit, LongType ourUsage, LongType numBytes) {
  if (softLimit <= 0) return true;  // disabled

  size_t freeBytes = MemoryUtils::getSystemFreeMemoryBytes();
  if (freeBytes == 0) return true;  // query failed, don't block

  // Estimate total system RAM from free + our tracked allocations.
  // Include the pending request (numBytes) in the projected usage so a single
  // large allocation cannot blow past the soft limit while current usage is
  // slightly below the threshold.
  size_t estimatedTotal = freeBytes + static_cast<size_t>(ourUsage > 0 ? ourUsage : 0);
  if (estimatedTotal == 0) return true;

  const size_t requested = numBytes > 0 ? static_cast<size_t>(numBytes) : 0;
  const size_t projectedFree = freeBytes > requested ? freeBytes - requested : 0;
  double usagePercent = 100.0 * (1.0 - static_cast<double>(projectedFree) / static_cast<double>(estimatedTotal));

  if (usagePercent >= static_cast<double>(softLimit)) {
    if (sd::Environment::getInstance().isVerbose()) {
      sd_debug("MemoryCounter: CPU soft limit hit — projected %.1f%% usage "
                "(soft limit %d%%), free: %zu MB, rejecting %lld bytes\n",
                usagePercent, softLimit, freeBytes / (1024 * 1024), (long long)numBytes);
    }
    return false;
  }

  return true;
}

}  // namespace

bool MemoryCounter::reserveHostGrowth(LongType ownedBytes, LongType growth, bool commit) {
  if (ownedBytes < 0 || growth < 0)
    THROW_EXCEPTION("MemoryCounter::reserveHostGrowth: invalid HOST charge or growth");
  std::lock_guard<std::mutex> lock(_locker);
  LongType& allocated = _groupCounters.at(HOST);
  const LongType limit = _groupLimits.at(HOST);
  if (allocated < 0 || allocated < ownedBytes ||
      allocated > std::numeric_limits<LongType>::max() - growth)
    THROW_EXCEPTION("MemoryCounter::reserveHostGrowth: HOST accounting invariant violated");
  // Keep both admission checks and publication in this same critical section
  // without re-entering _locker.
  const int softLimit = _softLimitPercent.load(std::memory_order_relaxed);
  if (growth > 0 && (!validateSoftLimitWithHostUsage(softLimit, allocated, growth) ||
                     (limit > 0 && allocated + growth > limit)))
    return false;
  if (commit) allocated += growth;
  return true;
}

void MemoryCounter::releaseHostGrowth(LongType bytes) {
  if (bytes < 0) THROW_EXCEPTION("MemoryCounter::releaseHostGrowth: invalid HOST debit");
  std::lock_guard<std::mutex> lock(_locker);
  LongType& allocated = _groupCounters.at(HOST);
  if (allocated < 0 || allocated < bytes)
    THROW_EXCEPTION("MemoryCounter::releaseHostGrowth: HOST accounting invariant violated");
  allocated -= bytes;
}

LongType MemoryCounter::allocatedDevice(int deviceId) {
  std::lock_guard<std::mutex> lock(_locker);
  return _deviceCounters[deviceId];
}

LongType MemoryCounter::allocatedGroup(MemoryType group) {
  std::lock_guard<std::mutex> lock(_locker);
  return _groupCounters[group];
}

void MemoryCounter::setDeviceLimit(int deviceId, LongType numBytes) {
  std::lock_guard<std::mutex> lock(_locker);
  _deviceLimits[deviceId] = numBytes;
}

void MemoryCounter::setGroupLimit(MemoryType group, LongType numBytes) {
  std::lock_guard<std::mutex> lock(_locker);
  _groupLimits[group] = numBytes;
}

LongType MemoryCounter::deviceLimit(int deviceId) {
  std::lock_guard<std::mutex> lock(_locker);
  return _deviceLimits[deviceId];
}

LongType MemoryCounter::groupLimit(MemoryType group) {
  std::lock_guard<std::mutex> lock(_locker);
  return _groupLimits[group];
}

void MemoryCounter::setSoftLimitPercent(int percent) {
  if (percent < 0) percent = 0;
  if (percent > 100) percent = 100;
  _softLimitPercent.store(percent, std::memory_order_relaxed);
}

int MemoryCounter::getSoftLimitPercent() {
  return _softLimitPercent.load(std::memory_order_relaxed);
}

bool MemoryCounter::validateSoftLimit(LongType numBytes) {
  const int softLimit = _softLimitPercent.load(std::memory_order_relaxed);
  if (softLimit <= 0) return true;  // disabled

  LongType ourUsage = 0;
  {
    std::lock_guard<std::mutex> lock(_locker);
    ourUsage = _groupCounters[HOST];
  }
  return validateSoftLimitWithHostUsage(softLimit, ourUsage, numBytes);
}

}  // namespace memory
}  // namespace sd
