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

#ifndef SD_LEGACY_HELPER_ROUTING_H
#define SD_LEGACY_HELPER_ROUTING_H

// ADR-0167, eager level, legacy entry points. A native legacy op (a transform,
// a reduce3) reaches a platform helper through a hook NativeOpExecutioner
// calls first: OpRegistrator::tryInvokeHelperLegacy / tryInvokeHelperLegacyReduce3.
// Those two hooks honor an nd4j.helpers.opPriority rule (ordered choices,
// `native`, fail-closed) exactly as custom-op dispatch does.
//
// A legacy family whose executioner calls no hook has nowhere to honor a rule,
// so a rule naming one of its ops would do nothing. eagerLegacyHelperHookExists
// is the one statement of which families have a hook on this artifact; the rule
// parser (kernelspec::routingKeyRejection) refuses an eager rule for any other.
//
// Leaf header: defined in impl/OpRegistrator.cpp beside the hooks themselves.

#include <system/BackendNamespace.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// True when this artifact's NativeOpExecutioner calls an eager legacy helper
// hook for the legacy family `legacyFamilyCode` (a graph::LEGACY_* code):
// the transform families on the CPU and CUDA artifacts, REDUCE3 on the CPU
// artifact only. Device-only artifacts call none.
SD_LIB_EXPORT bool eagerLegacyHelperHookExists(int legacyFamilyCode);

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_LEGACY_HELPER_ROUTING_H
