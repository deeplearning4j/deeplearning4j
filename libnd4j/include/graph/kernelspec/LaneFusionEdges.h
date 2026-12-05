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

#ifndef LIBND4J_KERNELSPEC_LANEFUSIONEDGES_H
#define LIBND4J_KERNELSPEC_LANEFUSIONEDGES_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/VendorEdgeFacts.h>

#include <string>
#include <vector>

// The declared vendor edges of a lane's fusion rule (ADR-0184 decision 2: a fused opset op is a lowering rule the lane
// applies over the central composition, never a ProgramApiMapping). A DELEGATE mapping states its edges on the mapping
// (ProgramApiMapping::vendorEdges); a fusion rule has no mapping, so it states them here, and the catalog prints both
// on the one COVERAGE_DELEGATION_EDGE line (KernelSpecConsistency.cpp, device = the lane's engine). The facts and what
// each kind accepts are VendorEdgeFacts.h's, unchanged: this is where a rule's facts come from, nothing else.
//
// A rule names no row. `reachesRow` says, from the row's structure alone (its category and ABI), whether a dispatch of
// the row can reach the rule. The catalog prints the rule's facts for every such row; which dispatches the rule
// actually takes stays its contract's decision, and a comparator applies a fact only to a call the rule took.

namespace sd {
namespace kernelspec {

struct LaneFusionEdges {
  // The kEngineXxx constant of the lane whose rule this is (KernelExprEmitter.h).
  std::string engine;
  // The rule's name in its lane's fusion-rule list, one token ("SDPA").
  std::string rule;
  // Whether a dispatch of `row` can reach the rule.
  bool (*reachesRow)(const KernelSpec& row) = nullptr;
  std::vector<VendorEdgeFact> facts;
};

// Adds `entry` to the one registry (function-local static storage, so a lane TU can register from a namespace-scope
// `static const bool` initializer whatever the static-init order). A second registration of one (engine, rule)
// replaces the first. Returns true.
bool registerLaneFusionEdges(const LaneFusionEdges& entry);

// Every registered rule, in registration order.
std::vector<LaneFusionEdges> registeredLaneFusionEdges();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LANEFUSIONEDGES_H
