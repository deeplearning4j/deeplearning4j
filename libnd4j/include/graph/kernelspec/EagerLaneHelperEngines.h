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

#ifndef LIBND4J_GRAPH_KERNELSPEC_EAGERLANEHELPERENGINES_H
#define LIBND4J_GRAPH_KERNELSPEC_EAGERLANEHELPERENGINES_H

#include <execution/Engine.h>
#include <system/common.h>

#include <string>

namespace sd {
namespace kernelspec {

// A helper engine whose platform helpers execute a registered KernelSpec lane eagerly, not a vendor library:
// ops/declarable/platform/mlir registers one ENGINE_MLIR helper per row the CPU-MLIR lane admits, and each runs
// that row's central program through the lane. Its arithmetic is the lane's (laneContractionOrder, the lane parity
// suite), never a vendor's. The relation is recorded once, where the helpers register, and read by every consumer:
// the catalog inventory's HELPER_ENGINE_LANE lines, the reference harness and the stage hooks.
SD_LIB_EXPORT bool registerEagerLaneHelperEngine(samediff::Engine helperEngine, const char* laneEngine);

// The lane engine `helperEngine` executes eagerly, or "" when that engine's helpers are no lane's eager form.
SD_LIB_EXPORT std::string eagerLaneOfHelperEngine(samediff::Engine helperEngine);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNELSPEC_EAGERLANEHELPERENGINES_H
