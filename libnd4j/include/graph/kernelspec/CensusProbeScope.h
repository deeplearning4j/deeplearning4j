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

#ifndef LIBND4J_KERNELSPEC_CENSUS_PROBE_SCOPE_H
#define LIBND4J_KERNELSPEC_CENSUS_PROBE_SCOPE_H

namespace sd {
namespace kernelspec {

// ── census self-probe scope ─────────────────────────────────────────────────
// The catalog report's own admission walk is NOT a pure table lookup for
// every lane: a lane that implements probeEmission (EmissionProbe.h) dry-runs
// its real emission entry point (e.g. CpuKernelExprLane.cpp's CpuExprLane::
// probeEmission calling the SAME kernelspec::emitDispatch production
// template a real compiled segment uses) against a throwaway, never-executed
// context. emitDispatch's shared proof-line helper (row_dispatch::
// logGenerated, RowDispatchTemplates.h) cannot tell that throwaway context
// apart from a real one and unconditionally calls recordCentralEmissionWitness.
// Likewise, the report's reference-lane cells run each row's real
// DeclarableOp::execute (ReferenceLaneHarness.cpp's runNative) to compare
// against the reference oracle, and a real op execution asks every
// registered platform helper's isUsable() -- which, on decline, calls
// DerivedDelegationHelper.cpp's recordDelegationDecline. Both stores are
// process-wide and read back into the very same report (COVERAGE_OBSERVED /
// COVERAGE_DELEGATION_DECLINE), so the census was attesting its own probing
// as production evidence.
//
// The report entry points (NativeOps_dsp_shared.cpp's runKernelSpecCatalogCheck
// and its siblings) hold exactly one of these for their entire run. While held
// on a thread, recordCentralLaneEvidence/recordCentralEmissionWitness and
// DerivedDelegationHelper.cpp's recordDelegationDecline silently decline to
// publish on THAT thread. Every known report-internal probe (the coverage
// admission sweep's cachedEngineLaneCoverage, the reference-lane harness's
// runNative/evaluateLane, and the eager delegation census) runs synchronously
// on the calling thread -- none of them hands work to a samediff::Threads
// worker or any other thread -- so a thread_local depth counter is exactly
// the right mechanism: it reaches every probe call made while the scope is
// held, through however many stack frames, with no explicit plumbing, and it
// cannot suppress a real production emission or decline recorded concurrently
// on any OTHER thread (that thread's own thread_local counter stays zero).
//
// The same scope decides what an admission defect is. A lane whose real
// emission fails after its predicates answered legal (EmissionProbe.h's
// EMISSION_DEFECT), or an exception escaping admission or central dispatch
// (RowDispatchTemplates.h's admitDispatch / admitDispatchRange,
// RowDispatchBackend.cpp, RowDispatchSelect.cpp's part dispatch), is a bug
// in that code, never a reason for another engine to run the slot. Outside
// the scope it propagates and fails the plan; inside it the census records it
// as that cell's answer, so every defect is reported per row and dtype
// instead of aborting the whole report.
//
// Defined in graph/dispatch/impl/KernelLaneCoverage.cpp.
class KernelSpecCensusProbeScope {
 public:
  KernelSpecCensusProbeScope();
  ~KernelSpecCensusProbeScope();
  KernelSpecCensusProbeScope(const KernelSpecCensusProbeScope&) = delete;
  KernelSpecCensusProbeScope& operator=(const KernelSpecCensusProbeScope&) = delete;
};
// True while the calling thread holds a KernelSpecCensusProbeScope (nestable).
bool kernelSpecCensusProbeActive();
// The one question a frame that catches a defect asks before swallowing it (`if (!kernelSpecCensusAbsorbsDefect())
// throw;`): kernelSpecCensusProbeActive(), and when it is, the absorbed defect is counted on the calling thread. The
// census reads the count around a cell's runtime ask (ADR-0200 WU-0.3): a cell whose answer production would have
// thrown is a census-vs-runtime disagreement by definition, never an ordinary decline. False outside the scope: the
// caller rethrows.
bool kernelSpecCensusAbsorbsDefect();
// How many defects kernelSpecCensusAbsorbsDefect has absorbed on the calling thread (monotonic).
unsigned long long kernelSpecCensusAbsorbedDefects();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CENSUS_PROBE_SCOPE_H
