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
// Native disk-cache report and purge entry points (graph/DiskCacheInventory.h).
// One implementation for every backend: the inventory itself decides which
// tiers this artifact owns.
//

#include <legacy/NativeOps.h>
#include <graph/DiskCacheInventory.h>

#include <string>

SD_LIB_EXPORT const char* nativeDiskCacheReport(int topOps) {
  static thread_local std::string report;
  report = sd::graph::formatNativeDiskCacheReport(topOps);
  return report.c_str();
}

SD_LIB_EXPORT sd::LongType purgeNativeDiskCache(const char* tier, const char* scope, const char* opName) {
  return static_cast<sd::LongType>(sd::graph::purgeNativeDiskCache(
      tier == nullptr ? std::string() : std::string(tier), scope == nullptr ? std::string() : std::string(scope),
      opName == nullptr ? std::string() : std::string(opName)));
}
