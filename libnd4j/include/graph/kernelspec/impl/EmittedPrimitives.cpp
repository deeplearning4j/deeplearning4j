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

// The emitter-side primitive record: KernelExpr.h's noteEmitted* recorder and
// EmissionEvidence.h's per-(dispatch, stage) slots of it (ADR-0192). Observation
// only; nothing emitted reads it back.

#include <graph/DspDiagnosticsCore.h>
#include <graph/kernelspec/EmissionEvidence.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/RowDispatch.h>
#include <system/common.h>

#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {
// KernelExpr.h's noteEmitted*: one record per emitting thread, cleared when each
// stage of a dispatch begins and filed into that stage's slot
// (rememberEmittedStage) when the stage ends.
// One TensorOp the kernel reached: the same two bits as an ExprOp's, and how many times it was reached
// (emittedCountsText, INC-831c17766a23's node-count witness). The count is observation only: nothing
// emitted, compiled or cached reads it, and it is never part of an artifact or cache identity.
struct EmittedTensorRecord {
  std::string name;
  uint8_t how = 0;
  uint64_t count = 0;
};
struct EmittedPrimitives {
  // Per ExprOp: bit 0 emitted by the lane's own statement, bit 1 reached
  // through a shared composition.
  std::vector<uint8_t> expr = std::vector<uint8_t>(static_cast<size_t>(kExprOpCount), 0);
  // Per ExprOp: how many times it was reached (INC-831c17766a23 / INC-18b184531d33 node-count witness).
  std::vector<uint64_t> exprCount = std::vector<uint64_t>(static_cast<size_t>(kExprOpCount), 0);
  // TensorOp name -> the same two bits and the application count, in first-reached order.
  std::vector<EmittedTensorRecord> tensor;
};
thread_local EmittedPrimitives tlEmittedPrimitives;
// The records of the emissions a nested one interrupted on this thread, innermost last.
thread_local std::vector<EmittedPrimitives> tlSuspendedEmittedPrimitives;

void appendEmitted(std::string& text, const char* name, uint8_t how) {
  if (!text.empty() && text.back() != '[') text += ",";
  text += name;
  if (how == 2) text += "~expanded";
  else if (how == 3) text += "~both";
}

// "expr=[add,min~expanded] tensor=[WIDEN,READ~expanded]"
std::string primitivesTextOf(const EmittedPrimitives& record) {
  std::string text = "expr=[";
  for (size_t op = 0; op < record.expr.size(); ++op)
    if (record.expr[op] != 0) appendEmitted(text, exprOpName(static_cast<ExprOp>(op)), record.expr[op]);
  text += "] tensor=[";
  for (const auto& entry : record.tensor) appendEmitted(text, entry.name.c_str(), entry.how);
  text += "]";
  return text;
}

// "expr=[add:40,max:2] tensor=[RESHAPE:3,HALVES:12]": every ExprOp the kernel reached and how many times, in
// ExprOp order, then every TensorOp, in first-reached order.
std::string countsTextOf(const EmittedPrimitives& record) {
  std::string text = "expr=[";
  bool first = true;
  for (size_t op = 0; op < record.exprCount.size(); ++op) {
    if (record.exprCount[op] == 0) continue;
    if (!first) text += ",";
    first = false;
    text += exprOpName(static_cast<ExprOp>(op));
    text += ":";
    text += std::to_string(record.exprCount[op]);
  }
  text += "] tensor=[";
  first = true;
  for (const auto& entry : record.tensor) {
    if (!first) text += ",";
    first = false;
    text += entry.name;
    text += ":";
    text += std::to_string(entry.count);
  }
  text += "]";
  return text;
}

// One ExprOp a filed stage reached: its ordinal, its two bits and its count.
struct EmittedExprRecord {
  size_t op = 0;
  uint8_t how = 0;
  uint64_t count = 0;
};
// One stage's filed record, sparse: only what the stage reached, so a slot costs what its stage emitted.
struct EmittedStageRecord {
  std::vector<EmittedExprRecord> expr;  // ExprOp order
  std::vector<EmittedTensorRecord> tensor;  // first-reached order
};

EmittedStageRecord stageRecordOf(const EmittedPrimitives& record) {
  EmittedStageRecord stage;
  for (size_t op = 0; op < record.expr.size() && op < record.exprCount.size(); ++op) {
    if (record.expr[op] == 0 && record.exprCount[op] == 0) continue;
    EmittedExprRecord entry;
    entry.op = op;
    entry.how = record.expr[op];
    entry.count = record.exprCount[op];
    stage.expr.push_back(entry);
  }
  stage.tensor = record.tensor;
  return stage;
}

// The union rule (80b555f5 msg 50903432): expr bits OR'd and exprCount summed per ordinal; tensor bits OR'd and
// counts summed per name, a name new to `into` appended, so names keep first-reached order with stage 0 first.
void mergeStage(EmittedPrimitives& into, const EmittedStageRecord& stage) {
  for (const EmittedExprRecord& entry : stage.expr) {
    if (entry.op >= into.expr.size() || entry.op >= into.exprCount.size()) continue;
    into.expr[entry.op] |= entry.how;
    into.exprCount[entry.op] += entry.count;
  }
  for (const EmittedTensorRecord& entry : stage.tensor) {
    bool merged = false;
    for (auto& existing : into.tensor) {
      if (existing.name != entry.name) continue;
      existing.how |= entry.how;
      existing.count += entry.count;
      merged = true;
      break;
    }
    if (!merged) into.tensor.push_back(entry);
  }
}
}  // namespace

void noteEmittedExprOp(ExprOp op, bool expanded) {
  const size_t at = static_cast<size_t>(op);
  if (at >= tlEmittedPrimitives.expr.size()) return;
  tlEmittedPrimitives.expr[at] |= expanded ? 2 : 1;
  ++tlEmittedPrimitives.exprCount[at];
}

// Every application counts: TensorLaneTable::apply notes each token it dispatches, and every central expansion notes
// the token it composes, so one hook counts every lane's emission alike.
void noteEmittedTensorOp(const char* name, bool expanded) {
  const uint8_t how = expanded ? 2 : 1;
  for (auto& entry : tlEmittedPrimitives.tensor) {
    if (entry.name != name) continue;
    entry.how |= how;
    ++entry.count;
    return;
  }
  EmittedTensorRecord record;
  record.name = name;
  record.how = how;
  record.count = 1;
  tlEmittedPrimitives.tensor.push_back(std::move(record));
}

void clearEmittedPrimitives() { tlEmittedPrimitives = EmittedPrimitives(); }

void suspendEmittedPrimitives() {
  tlSuspendedEmittedPrimitives.push_back(std::move(tlEmittedPrimitives));
  tlEmittedPrimitives = EmittedPrimitives();
}

void resumeEmittedPrimitives() {
  if (tlSuspendedEmittedPrimitives.empty()) return;
  tlEmittedPrimitives = std::move(tlSuspendedEmittedPrimitives.back());
  tlSuspendedEmittedPrimitives.pop_back();
}

// The emitting thread's record of the stage being emitted (since its entry), in the proof line's text form.
std::string emittedPrimitivesText() { return primitivesTextOf(tlEmittedPrimitives); }

std::string emittedCountsText() { return countsTextOf(tlEmittedPrimitives); }

namespace {
// A dispatch's identity in the slot store: the same native identity and bound storage signature on every path that
// emits or reuses its stages, so a reuse finds the slots its emission filed.
std::string emittedPrimitivesKey(const std::string& engine, const RowDispatch& dispatch) {
  std::ostringstream key;
  const KernelSpec* spec = dispatch.programSpec != nullptr ? dispatch.programSpec : dispatch.row;
  key << engine << '|' << (spec != nullptr ? spec->name : std::string()) << '|' << dispatch.slot.opHash << '|'
      << static_cast<int>(dispatch.slot.legacyFamily) << ':' << dispatch.slot.legacyOpNum << '|'
      << static_cast<int>(dispatch.compute);
  for (const auto* operands : {&dispatch.slot.inputs, &dispatch.slot.outputs}) {
    key << '|';
    for (const auto& operand : *operands) {
      key << static_cast<int>(operand.type) << '[';
      for (LongType dim : operand.shape) key << dim << ',';
      key << ']';
    }
  }
  return key.str();
}

// RowDispatchTemplates.h's row_dispatch::memberName, the op naming every proof line uses.
std::string witnessMemberName(const RowDispatch& dispatch) {
  if (!dispatch.slot.opName.empty()) return dispatch.slot.opName;
  return dispatch.row != nullptr ? dispatch.row->name : std::string("the op");
}

// One dispatch's slots: the program they belong to and one filed record per stage.
struct EmittedProgramSlots {
  std::string program;
  std::vector<EmittedStageRecord> stages;
  std::vector<uint8_t> filed;
};
struct RememberedPrimitives {
  std::mutex mutex;
  std::unordered_map<std::string, EmittedProgramSlots> byDispatch;
};
RememberedPrimitives& rememberedPrimitives() {
  static RememberedPrimitives store;
  return store;
}

// LaneEmittedWitnessScopes open on this thread.
thread_local int tlLaneEmittedWitnessDepth = 0;
}  // namespace

std::string emittedRangeProgram(const std::string& engine, const std::vector<RowDispatch>& members) {
  std::string program = "range";
  for (const RowDispatch& member : members) {
    program += '#';
    program += emittedPrimitivesKey(engine, member);
  }
  return program;
}

void rememberEmittedStage(const std::string& engine, const RowDispatch& dispatch, const std::string& program,
                          size_t stage, size_t stageCount) {
  if (stage >= stageCount) THROW_EXCEPTION("rememberEmittedStage: the stage is not one of the program's");
  EmittedStageRecord record = stageRecordOf(tlEmittedPrimitives);
  // The restated-leaf witness (ruling 0795b8ba): every INPUT_EXTENT / ARG_PARAM of the dispatch's row reaches the lanes
  // as SCALAR_INTEGRAL (RowDispatchSelect.cpp's resolveCallScalars; RowDispatch::integralScalarSources is the restated
  // list, one source per slot). A stage that read a SCALAR_INTEGRAL therefore reached each restated leaf through that
  // expansion, which its record states as the leaf's own op with the expanded bit -- as composeExprGraphWith notes a
  // composed op where it rewrites it. Added to this dispatch's filed record only: one thread record serves every member
  // of a range program, and a member never takes another member's sources.
  if (!dispatch.integralScalarSources.empty()) {
    bool readScalar = false;
    for (const EmittedExprRecord& entry : record.expr)
      readScalar = readScalar || entry.op == static_cast<size_t>(ExprOp::SCALAR_INTEGRAL);
    if (readScalar) {
      for (const RowDispatch::IntegralScalarSource& source : dispatch.integralScalarSources) {
        const size_t op = static_cast<size_t>(source.op);
        bool merged = false;
        for (EmittedExprRecord& entry : record.expr) {
          if (entry.op != op) continue;
          entry.how |= 2;
          ++entry.count;
          merged = true;
          break;
        }
        if (merged) continue;
        EmittedExprRecord entry;
        entry.op = op;
        entry.how = 2;
        entry.count = 1;
        record.expr.push_back(entry);
      }
    }
  }
  std::string key = emittedPrimitivesKey(engine, dispatch);
  auto& store = rememberedPrimitives();
  std::lock_guard<std::mutex> lock(store.mutex);
  EmittedProgramSlots& slots = store.byDispatch[std::move(key)];
  if (slots.program != program || slots.stages.size() != stageCount) {
    slots.program = program;
    slots.stages.assign(stageCount, EmittedStageRecord());
    slots.filed.assign(stageCount, 0);
  }
  // Replaces only this stage's slot: a looped stage keeps its last emission (one stage, one body).
  slots.stages[stage] = std::move(record);
  slots.filed[stage] = 1;
}

EmittedWitness emittedWitness(const std::string& engine, const RowDispatch& dispatch, const std::string& program,
                              size_t stageCount) {
  EmittedWitness witness;
  witness.program = program;
  witness.stageCount = stageCount;
  const std::string key = emittedPrimitivesKey(engine, dispatch);
  EmittedPrimitives merged;
  {
    auto& store = rememberedPrimitives();
    std::lock_guard<std::mutex> lock(store.mutex);
    const auto found = store.byDispatch.find(key);
    const bool matches = found != store.byDispatch.end() &&
                         (program.empty() ||
                          (found->second.program == program && found->second.stages.size() == stageCount));
    if (matches) {
      const EmittedProgramSlots& slots = found->second;
      witness.known = true;
      witness.program = slots.program;
      witness.stageCount = slots.stages.size();
      for (size_t s = 0; s < slots.stages.size(); ++s) {
        if (slots.filed[s] == 0) witness.unwitnessed.push_back(s);
        else mergeStage(merged, slots.stages[s]);
      }
    } else {
      for (size_t s = 0; s < stageCount; ++s) witness.unwitnessed.push_back(s);
    }
  }
  if (witness.complete()) {
    witness.primitives = primitivesTextOf(merged);
    witness.counts = countsTextOf(merged);
  }
  return witness;
}

void logEmittedWitness(const char* laneName, const RowDispatch& dispatch, const std::string& program,
                       size_t stageCount, const std::vector<std::string>& stageTiers, bool cached) {
  if (!DSP_DIAG_ENABLED(COMPILE)) return;
  const std::string member = witnessMemberName(dispatch);
  // A caller that names no lane filed no slot under one: a caller bug, published typed, never dropped.
  if (laneName == nullptr) {
    DSP_DIAG(COMPILE, "<unnamed lane>: %s emitted primitives UNWITNESSED (no lane name)", member.c_str());
    return;
  }
  const EmittedWitness witness = emittedWitness(laneName, dispatch, program, stageCount);
  if (witness.complete()) {
    const char* suffix = cached ? " (cached)" : "";
    DSP_DIAG(COMPILE, "%s: %s emitted primitives %s%s", laneName, member.c_str(), witness.primitives.c_str(), suffix);
    // How many times each of those primitives was reached (INC-831c17766a23's node-count witness), on its own line so
    // the proof line above and every reader of it are unchanged.
    DSP_DIAG(COMPILE, "%s: %s EMITTED_COUNTS %s%s", laneName, member.c_str(), witness.counts.c_str(), suffix);
    return;
  }
  for (size_t stage : witness.unwitnessed) {
    const char* tier = stage < stageTiers.size() && !stageTiers[stage].empty() ? stageTiers[stage].c_str()
                                                                               : "a lane cache";
    DSP_DIAG(COMPILE, "%s: %s emitted primitives UNWITNESSED stage %zu (reused from %s, not emitted in this process)",
             laneName, member.c_str(), stage, tier);
  }
}

void forgetEmittedPrimitiveSlots() {
  auto& store = rememberedPrimitives();
  std::lock_guard<std::mutex> lock(store.mutex);
  store.byDispatch.clear();
}

void beginLaneEmittedWitness() { ++tlLaneEmittedWitnessDepth; }

void endLaneEmittedWitness() {
  if (tlLaneEmittedWitnessDepth > 0) --tlLaneEmittedWitnessDepth;
}

// A dry-run probe nested inside the scope (EmissionProbe.h's probeDepth) publishes its own lines, as everywhere else.
bool laneEmittedWitnessOpen() { return tlLaneEmittedWitnessDepth > 0 && probeDepth() == 0; }

}  // namespace kernelspec
}  // namespace sd
