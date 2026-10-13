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

#ifndef LIBND4J_MODULE_RESIDENCY_WARNING_H
#define LIBND4J_MODULE_RESIDENCY_WARNING_H

#include <system/common.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace sd {
namespace graph {

/**
 * Backend-neutral module-residency warning latch.
 *
 * Every compiled-kernel backend keeps device-resident compiled modules: Triton
 * holds CUmodules, Vulkan holds VkPipelines built from SPIR-V. The warn
 * threshold, the fire counter and its re-arm epoch live in the process-wide
 * module-residency knobs (Environment::triton(): moduleResidencyWarnBytes,
 * moduleResidencyWarnFireCount, moduleResidencyWarnEpoch), so one Java
 * setting governs every backend.
 *
 * The latch fires at most once per device per warn epoch for its owner (one
 * TritonGraphBackend, one per-device VulkanPipelineCache). Clearing the fire
 * counter starts a new epoch, re-arming every latch so the next crossing is
 * reported again. All checks short-circuit on a single atomic load while the
 * threshold is disabled (warn bytes == 0) or not crossed; the latch mutex is
 * taken only on an actual crossing.
 */
class SD_LIB_EXPORT ModuleResidencyWarnLatch {
 public:
  ModuleResidencyWarnLatch() = default;
  ModuleResidencyWarnLatch(const ModuleResidencyWarnLatch&) = delete;
  ModuleResidencyWarnLatch& operator=(const ModuleResidencyWarnLatch&) = delete;

  /**
   * Report `residentBytes` of compiled modules resident on `deviceId`.
   *
   * @param backend       Backend name used in the diagnostic line.
   * @param deviceId      Device the modules are resident on.
   * @param residentBytes Bytes of compiled modules currently resident there.
   * @param budgetBytes   The backend's residency budget (0 = none / unlimited),
   *                      reported in the diagnostic.
   * @param remedy        Backend-specific remediation hint for the log line.
   * @return true when this call crossed the threshold and fired the warning.
   */
  bool check(const char* backend, int deviceId, int64_t residentBytes,
             int64_t budgetBytes, const char* remedy);

  /**
   * Report that the residency LRU on `deviceId` could not get back under its
   * budget because every remaining resident module is pinned (referenced by a
   * live captured graph / recorded command buffer / in-flight recording).
   * Fires at most once per device per warn epoch, independent of check():
   * increments TritonConfig::modulePinnedOverBudgetCount and logs. No-op when
   * the budget is 0 (unlimited) or not exceeded.
   *
   * @param pinnedBytes Bytes still resident after evicting everything evictable.
   * @return true when this call fired the warning.
   */
  bool checkPinnedOverBudget(const char* backend, int deviceId,
                             int64_t pinnedBytes, int64_t budgetBytes,
                             const char* remedy);

 private:
  std::mutex mutex_;
  // deviceId -> warn epoch the warning last fired in.
  std::unordered_map<int, int64_t> firedEpoch_;
  // deviceId -> warn epoch the pinned-over-budget warning last fired in.
  std::unordered_map<int, int64_t> pinnedFiredEpoch_;
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_MODULE_RESIDENCY_WARNING_H
