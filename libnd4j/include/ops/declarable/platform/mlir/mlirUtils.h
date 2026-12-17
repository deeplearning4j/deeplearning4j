/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef SD_OPS_DECLARABLE_PLATFORM_MLIR_MLIRUTILS_H
#define SD_OPS_DECLARABLE_PLATFORM_MLIR_MLIRUTILS_H

#include <config.h>
#include <array/NDArray.h>
#include <graph/Context.h>
#include <graph/dispatch/EagerDispatch.h>
#include <system/BackendNamespace.h>

#include <vector>

#if defined(HAVE_MLIR) && HAVE_MLIR
namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// The CPU-MLIR eager platform helpers (ENGINE_MLIR).
//
// There is no backend-owned op list. mlirUtils.cpp registers, from its own
// static initializer, a deferred helper provider (PlatformHelperProviders.h);
// on the first helper lookup the provider enumerates the central KernelSpec
// rows (kernelspec::eagerRowsAdmittedOnLane) and registers one ENGINE_MLIR
// helper per canonical row, and one legacy helper per native legacy tuple of
// a hooked family (TRANSFORM_SAME/FLOAT/STRICT, REDUCE3), whose program the
// CPU-MLIR lane (kernelspec::kEngineCpuMlir) admits. Every call is still
// admitted per call by the same lane over the bound slot (PLATFORM_CHECK ->
// mlirHelperUsable); a call the lane declines runs the native op.

// The eager profitability floor plus the lane's own analysis/compile of the
// bound invocation (the same admission/build path as a DSP CPU-MLIR segment).
bool mlirHelperUsable(const kernelspec::EagerIdentity& identity, graph::Context& block,
                      const std::vector<NDArray*>& outputs);
// Executes an invocation mlirHelperUsable admitted; a failure after
// admission throws (no post-start fallback).
Status executeMlirHelper(const kernelspec::EagerIdentity& identity, graph::Context& block,
                         const std::vector<NDArray*>& outputs);

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
} // namespace platforms
} // namespace ops
} // namespace sd
#endif // HAVE_MLIR
#endif // SD_OPS_DECLARABLE_PLATFORM_MLIR_MLIRUTILS_H
