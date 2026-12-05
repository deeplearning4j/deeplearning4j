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

#ifndef LIBND4J_GRAPH_REGISTRATION_PROBE_DIAGNOSTICS_SCOPE_H
#define LIBND4J_GRAPH_REGISTRATION_PROBE_DIAGNOSTICS_SCOPE_H

namespace sd {
namespace graph {

// ── helper-registration probe: diagnostics only ────────────────────────────
// ADR-0155 resolves a vendor's derived helpers per op, on the first helper lookup that names the op
// (DerivedDelegationHelper.cpp's resolveDelegationRow -> sampleResolvesMapping). Each probe describes and dispatches
// a throwaway sample at every declared dtype. It runs inside whichever call first looked the helper up -- often a
// plan's first execute -- so its DSP_DIAG events (the sample's DataBuffer churn, any admission line) are not events
// of that plan. While a thread holds this scope, DspDiagnostics::recordEventV withholds that thread's events from
// the plan-execution ring and its category stats, counts them ("registrationProbeEventsWithheld" in the JSON report)
// and echoes them tagged REGISTRATION_PROBE at FULL level. The probe's answer has its own channels: whether the
// helper registered, the registration's unresolved rows and defects, and the RegistrationProbeRssScope markers, which
// stay in the ring.
//
// Diagnostics only, unlike KernelSpecCensusProbeScope (kernelspec/CensusProbeScope.h): an admission defect inside
// a registration probe still throws, and no evidence store changes behaviour. The depth is thread-local, so a
// production compile on any other thread records as before.
//
// Defined in graph/impl/DspDiagnostics.cpp.
class RegistrationProbeDiagnosticsScope {
 public:
  RegistrationProbeDiagnosticsScope();
  ~RegistrationProbeDiagnosticsScope();
  RegistrationProbeDiagnosticsScope(const RegistrationProbeDiagnosticsScope&) = delete;
  RegistrationProbeDiagnosticsScope& operator=(const RegistrationProbeDiagnosticsScope&) = delete;
};
// True while the calling thread holds a RegistrationProbeDiagnosticsScope (nestable).
bool registrationProbeDiagnosticsActive();

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_REGISTRATION_PROBE_DIAGNOSTICS_SCOPE_H
