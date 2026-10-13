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

#include <graph/ModuleResidencyWarning.h>
#include <graph/DspDiagnostics.h>
#include <helpers/logger.h>
#include <system/Environment.h>

namespace sd {
namespace graph {

bool ModuleResidencyWarnLatch::check(const char* backend, int deviceId,
                                     int64_t residentBytes, int64_t budgetBytes,
                                     const char* remedy) {
  auto& knobs = sd::Environment::getInstance().triton();
  const int64_t warnBytes = knobs.moduleResidencyWarnBytes();
  if (warnBytes <= 0 || residentBytes <= warnBytes) return false;

  const int64_t epoch = knobs.moduleResidencyWarnEpoch();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = firedEpoch_.find(deviceId);
    if (it != firedEpoch_.end() && it->second == epoch) return false;
    firedEpoch_[deviceId] = epoch;
  }

  // sd_printf writes to native fd 1, which Java cannot intercept; the fire
  // counter is the observable contract for callers and tests.
  knobs.incrementModuleResidencyWarnFireCount();
  sd_printf("%s: module residency on device %d (%lld bytes) exceeds warn threshold "
            "(%lld bytes). %s\n",
            backend, deviceId, static_cast<long long>(residentBytes),
            static_cast<long long>(warnBytes), remedy != nullptr ? remedy : "");
  DSP_DIAG(MEMORY,
           "%s: residency warn threshold crossed on device %d "
           "(used=%lld warn=%lld budget=%lld epoch=%lld)",
           backend, deviceId, static_cast<long long>(residentBytes),
           static_cast<long long>(warnBytes), static_cast<long long>(budgetBytes),
           static_cast<long long>(epoch));
  return true;
}

bool ModuleResidencyWarnLatch::checkPinnedOverBudget(const char* backend,
                                                     int deviceId,
                                                     int64_t pinnedBytes,
                                                     int64_t budgetBytes,
                                                     const char* remedy) {
  if (budgetBytes <= 0 || pinnedBytes <= budgetBytes) return false;
  auto& knobs = sd::Environment::getInstance().triton();
  const int64_t epoch = knobs.moduleResidencyWarnEpoch();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = pinnedFiredEpoch_.find(deviceId);
    if (it != pinnedFiredEpoch_.end() && it->second == epoch) return false;
    pinnedFiredEpoch_[deviceId] = epoch;
  }

  knobs.incrementModulePinnedOverBudgetCount();
  sd_printf("%s: pinned module residency on device %d (%lld bytes) exceeds the "
            "residency budget (%lld bytes); every resident module is in use by a "
            "live capture/recording, so nothing can be evicted. %s\n",
            backend, deviceId, static_cast<long long>(pinnedBytes),
            static_cast<long long>(budgetBytes), remedy != nullptr ? remedy : "");
  DSP_DIAG(MEMORY,
           "%s: pinned residency over budget on device %d (pinned=%lld "
           "budget=%lld epoch=%lld)",
           backend, deviceId, static_cast<long long>(pinnedBytes),
           static_cast<long long>(budgetBytes), static_cast<long long>(epoch));
  return true;
}

}  // namespace graph
}  // namespace sd
