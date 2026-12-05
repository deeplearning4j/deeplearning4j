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

#ifndef LIBND4J_KERNELSPEC_DELEGATIONCOMPLETION_H
#define LIBND4J_KERNELSPEC_DELEGATIONCOMPLETION_H

#include <array/NDArray.h>
#include <graph/kernelspec/KernelLaneTables.h>

#include <string>
#include <vector>

// ADR-0155 ("Derived registration for delegation backends") +
// ADR-0157 ("Delegation completions", its parity bound classes withdrawn by
// ADR-0184 decision 5): the central registry a DerivedDelegationHelper
// (DerivedDelegationHelper.h) consults around a vendor primitive's own call,
// keyed by the resolved call's own policy-literal attributes
// (RowDispatch.h's own policy constants once a family registers one here too).
// This header is deliberately generic over ResolvedProgramCall /
// ProgramAttribute -- it has no dependency on any region header, so any
// present or future region (NORM/1, REDUCE/1, ELEMENTWISE_BINARY/1, ...) can
// register a completion without this file growing a case for it.
//
// Delegation is the vendor's op list plus the translation of an op call to the
// vendor call. A vendor result is never repaired by native code, and a vendor
// call that cannot return a region's every output has no mapping for it. A
// call the vendor implements always runs: operand values on which the vendor's
// result differs from the region's own policy (a softmax row with a non-finite
// element, say) are the vendor's accuracy, a parity-test tolerance
// (NumericsPermission.h), never a decline.
//
// A COMPLETION is the output-contract fill the central registry runs after the
// vendor call because the region defines the output without any vendor
// computing it (a constant-zero output).
namespace sd {
namespace kernelspec {

// ── Runtime completions ────────────────────────────────────────────────────

// One completion function: "" on success, otherwise why the completion
// itself failed (never silently skipped -- a registered completion that
// cannot run is a defect, not a decline).
using DelegationCompletionFn = std::string (*)(const ResolvedProgramCall& call,
                                               const std::vector<NDArray*>& apiInputs,
                                               std::vector<NDArray*>& apiOutputs);

// After the vendor primitive has run successfully: runs every registered
// completion whose attribute/value is present on `call.attributes`, in
// registration order. "" when every matched completion (there may be zero)
// succeeded. Call exactly once per DerivedDelegationHelper::invokeHelper
// (and its legacy counterpart) AFTER executeMappedCall returns Status::OK,
// never before.
std::string applyDelegationCompletions(const ResolvedProgramCall& call, const std::vector<NDArray*>& apiInputs,
                                       std::vector<NDArray*>& apiOutputs);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DELEGATIONCOMPLETION_H
