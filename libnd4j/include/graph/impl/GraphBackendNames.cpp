/* ******************************************************************************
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

#include <graph/GraphBackendNames.h>

namespace sd {
namespace graph {

// Derived from the one catalog table (graphBackendCatalogEntries(), defined with
// NativeDynamicShapePlan::getGraphBackendCandidates() in
// NativeDynamicShapePlan_segments.cpp). It reads only the rows' name strings and never
// calls `instance`: TritonCpuGraphBackend::getInstance() runs an availability self-check
// (and may self-compile a kernel) as it constructs, which must not happen as a side effect
// of validating a rule string at Environment construction. There is no guard list here to
// keep in sync -- a backend added to, removed from or re-gated in the catalog changes this
// result with no edit to this file.
std::vector<std::string> compiledInGraphBackendNames() {
  std::vector<std::string> names;
  for (const GraphBackendCatalogEntry& entry : graphBackendCatalogEntries()) {
    names.push_back(entry.name);
  }
  return names;
}

}  // namespace graph
}  // namespace sd
