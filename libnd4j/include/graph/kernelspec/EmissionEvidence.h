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

// The emitter's observation sink (ADR-0192). Emission code reports what it
// generated, compiled, executed or reused through these functions; nothing it
// emits depends on them. The evidence store behind recordCentralLaneEvidence
// resolves census identities through the op registry, so its definitions live
// with the coverage census in graph/dispatch/impl/KernelLaneCoverage.cpp. The
// per-(dispatch, stage) primitive slots (rememberEmittedStage) are emitter-side,
// in graph/kernelspec/impl/EmittedPrimitives.cpp, beside KernelExpr.h's
// noteEmitted* recorder they file.

#ifndef LIBND4J_KERNELSPEC_EMISSION_EVIDENCE_H
#define LIBND4J_KERNELSPEC_EMISSION_EVIDENCE_H

#include <array/DataType.h>
#include <graph/kernelspec/RowDispatch.h>

#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

// ── observed central program evidence ──────────────────────────────────────
// Admission is never emission. Source generation, successful compilation,
// successful execution and cache reuse are independent facts. In particular,
// logGenerated runs BEFORE the device compiler and cannot attest to its success.
enum class CentralLaneEvidenceStage : uint8_t { GENERATED = 1, COMPILED = 2, EXECUTED = 4, CACHE_REUSED = 8 };
struct CentralLaneEvidence {
  std::string engine, identity, row;
  DataType dtype = DataType::UNKNOWN;  // native input 0, or output 0 for a generator
  DataType compute = DataType::UNKNOWN;
  std::vector<DataType> inputs, outputs;  // actual bound storage, not a swept sample
  std::string artifact;  // successful compiler/cache artifact identity, when known
  uint8_t stages = 0;
};
// Only the production path calls this -- never a report-internal probe: this
// function itself declines to publish while kernelSpecCensusProbeActive()
// (graph/dispatch/KernelLaneCoverage.h) is true on the calling thread.
// COMPILED / EXECUTED require a nonempty artifact identity and must be called
// AFTER success. Failed compiles/launches must not publish either fact. No
// backend op probes or synthetic callbacks.
void recordCentralLaneEvidence(const std::string& engine, const RowDispatch& dispatch,
                               CentralLaneEvidenceStage stage, const std::string& artifact = "");
void recordCentralEmissionWitness(const std::string& engine, const RowDispatch& dispatch);
// ── per-(dispatch, stage) emitted-primitive slots ──────────────────────────
// Every stage an emission path generates starts the emitting thread's record
// afresh (KernelExpr.h's clearEmittedPrimitives) and, when the stage ends,
// files it -- ExprOp bits and counts, TensorOp records -- into the dispatch's
// slot for that stage, replacing only that slot. A stage that throws files
// nothing. A looped stage's later emission replaces its earlier one: one
// stage, one body. A lane that caches and reuses stages independently
// (Vulkan's per-stage pipelines) therefore publishes a dispatch's record only
// when every stage was emitted in this process: the union of its slots (expr
// bits OR'd and exprCount summed per ordinal; tensor bits OR'd and counts
// summed per name, in first-reached order with stage 0 first), else a typed
// "UNWITNESSED stage k (reused from <tier>, not emitted in this process)"
// line per stage that was not. The store has its own mutex and is touched at
// compile time only. Observation only: never read by emission, never part of
// an artifact or cache identity.
//
// `program` names the kernel the stages belong to: kEmittedDispatchProgram for
// a dispatch's own program, emittedRangeProgram(...) for a multi-member
// range's (each member files the range's stages under its own identity). A
// dispatch filed under another program or stage count than its slots hold
// starts over with every slot empty.
inline constexpr const char* kEmittedDispatchProgram = "dispatch";
std::string emittedRangeProgram(const std::string& engine, const std::vector<RowDispatch>& members);
// Files the emitting thread's record of the stage just emitted. THROWs when `stage` >= `stageCount`.
void rememberEmittedStage(const std::string& engine, const RowDispatch& dispatch, const std::string& program,
                          size_t stage, size_t stageCount);
struct EmittedWitness {
  bool known = false;  // the dispatch has slots under the program asked for
  std::string program;
  size_t stageCount = 0;
  std::vector<size_t> unwitnessed;  // stages with no filed slot, ascending
  std::string primitives;  // the union, emittedPrimitivesText's form; set only when complete()
  std::string counts;      // the union, emittedCountsText's form; set only when complete()
  bool complete() const { return known && stageCount > 0 && unwitnessed.empty(); }
};
// The union of `dispatch`'s slots. An empty `program` reads the program the
// dispatch last filed under, at its own stage count (`stageCount` is then
// ignored; no slots at all is unknown with nothing unwitnessed). Otherwise
// the slots must have been filed under `program` and `stageCount`; when they
// were not, every stage 0..stageCount-1 is unwitnessed.
EmittedWitness emittedWitness(const std::string& engine, const RowDispatch& dispatch, const std::string& program,
                              size_t stageCount);
// Publishes emittedWitness under COMPILE diagnostics (nothing when they are
// off): "<lane>: <op> emitted primitives <union>" and "<lane>: <op>
// EMITTED_COUNTS <union>", each with " (cached)" when `cached`; or, for each
// unwitnessed stage k, "<lane>: <op> emitted primitives UNWITNESSED stage k
// (reused from <tier>, not emitted in this process)", <tier> being
// stageTiers[k] ("a lane cache" when the caller names none). A null
// `laneName` -- a caller bug -- publishes "<unnamed lane>: <op> emitted
// primitives UNWITNESSED (no lane name)", never nothing.
void logEmittedWitness(const char* laneName, const RowDispatch& dispatch, const std::string& program,
                       size_t stageCount, const std::vector<std::string>& stageTiers, bool cached);
// Every dispatch's slots, gone (NativeOps forgetEmittedWitnesses): a stage
// reused afterwards publishes UNWITNESSED.
void forgetEmittedPrimitiveSlots();
// Open on the thread that drives a lane's per-stage compilation and publishes
// the witness itself once every stage is resolved, with each stage's cache
// tier (VulkanSegmentRecorder): while open, the last stage's proof line
// (RowDispatchTemplates.h's logGenerated) leaves the witness lines to it. A
// dry-run probe nested inside still publishes its own.
void beginLaneEmittedWitness();
void endLaneEmittedWitness();
bool laneEmittedWitnessOpen();
struct LaneEmittedWitnessScope {
  LaneEmittedWitnessScope() { beginLaneEmittedWitness(); }
  ~LaneEmittedWitnessScope() { endLaneEmittedWitness(); }
  LaneEmittedWitnessScope(const LaneEmittedWitnessScope&) = delete;
  LaneEmittedWitnessScope& operator=(const LaneEmittedWitnessScope&) = delete;
};
std::vector<CentralLaneEvidence> centralLaneEvidence();
// Compatibility row projection of observed source/compiled/executed evidence;
// the census uses the full identity x dtype records above, never this projection.
std::vector<std::pair<std::string, std::set<std::string>>> centralEmissionWitnesses();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EMISSION_EVIDENCE_H
