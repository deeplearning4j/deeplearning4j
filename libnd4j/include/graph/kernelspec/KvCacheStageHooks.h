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

// The FamilyStageDispatch.h hooks of the KV-cache position family:
// RowProgramKind::KV_CACHE_UPDATE and RowProgramKind::KV_SCATTER
// (KvCachePositionTemplates.h's admitKvCacheUpdate/admitKvScatter). Both are
// an owner-computes-its-own-position MAP, modeled on updater_stage::Walk
// (UpdaterStageHooks.h): every output element reads its own coordinate's
// cache/static value through INPUT_GATHER and the candidate value at a second,
// explicitly built coordinate (kv_cache_update: the fresh row shifted by
// -startPosition along axis 1; kv_scatter: present's own last row, a plain
// shape-derived constant), then ExprOp::SELECTs between them on a window
// predicate over ExprOp::OUTPUT_COORD. One graph per stage, built fresh by
// admitFamilyStage/emitFamilyStage (never cached across calls): the SAME
// graph is admitted (kernel_templates::admitGraph) and emitted
// (kernel_templates::Emitter<Lane>::map), through row_dispatch's own
// whole-space/position-based Lane split -- this family never special-cases
// a Lane kind itself.
//
// Both families' one dynamic scalar (kv_cache_update's startPosition,
// kv_scatter's cachePos) is read fresh from d.slot.iArgs on every call --
// the same source UpdaterStageHooks.h's Walk reads d_.slot.iArgs[0] from for
// Adam's iteration, and for the same reason: d.slot is this call's live
// binding, never a value this family snapshots into the dispatch's own
// static contract (KvCacheUpdateProgram/KvScatterProgram, populated once by
// RowDispatchSelect.cpp's describeKvCacheUpdate/describeKvScatter), which
// would otherwise go stale across later calls of the same admitted plan --
// the exact failure class this tree calls out elsewhere as a frozen,
// decode-step-stale gather coordinate. present's own last row (kv_scatter)
// and the per-copy cacheSteps/newSteps (kv_cache_update) are plain shape
// facts, read from that static contract and baked as real ExprGraph
// constants: the shape-keyed plan cache already recompiles when those
// change, so they carry no staleness risk.
//
// Included only from FamilyStageHooks.h, inside RowDispatch.h's context.

#ifndef LIBND4J_KERNELSPEC_KV_CACHE_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_KV_CACHE_STAGE_HOOKS_H

#include <graph/kernelspec/KvCachePositionTemplates.h>

#include <functional>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace kv_cache_stage {

// IArg `index` of the dispatch's own slot, 0 when absent: the same native fallback kv_cache_update/kv_scatter apply
// themselves (llm_ops.cpp:607, kv_scatter.cpp:38). Read fresh every call -- d.slot is this call's live binding, never
// snapshotted into the dispatch's own static contract. The one definition Walk::freshIArg, the stage graph builders'
// callers and the program-primitive table all read.
inline LongType freshIArgOf(const RowDispatch& d, size_t index) {
  return d.slot.iArgs.size() > index ? static_cast<LongType>(d.slot.iArgs[index]) : 0;
}

// kv_scatter_dynamic's mode (IArg 0, 0 when absent): 1 is the advance, anything else the scatter.
inline LongType scatterDynamicModeOf(const RowDispatch& d) { return freshIArgOf(d, 0); }

// The three kinds of stage a kv_scatter_dynamic plan holds (familyStages' own numbering): mode 1 is one ADVANCE stage;
// mode 0 is one GROUP stage per group (stage index [0, groups)), then the two STATUS stages (payload, then code).
// admitFamilyStage and emitFamilyStage both select the Walk method through this function, by the stage's index in the
// plan.
enum class ScatterDynamicStage { ADVANCE, GROUP, STATUS };

inline ScatterDynamicStage scatterDynamicStageOf(const RowDispatch& d, size_t stageIndex) {
  if (scatterDynamicModeOf(d) == 1) return ScatterDynamicStage::ADVANCE;
  if (static_cast<int>(stageIndex) < d.kvScatterDynamic.groups) return ScatterDynamicStage::GROUP;
  return ScatterDynamicStage::STATUS;
}

}  // namespace kv_cache_stage

inline KernelStages familyStages(FamilyTag<RowProgramKind::KV_CACHE_UPDATE>, const RowDispatch& d,
                                  const LaneTableTraits&) {
  return kvCacheUpdateStagesOf(d.kvCacheUpdate);
}

inline KernelStages familyStages(FamilyTag<RowProgramKind::KV_SCATTER>, const RowDispatch& d, const LaneTableTraits&) {
  KernelStages plan;
  plan.staged = d.slot.inputs.size() > 2;
  for (size_t pair = 0; pair < d.slot.inputs.size() / 2; ++pair) {
    const auto& shape = d.slot.inputs[2 * pair].shape;
    plan.stages.push_back(KernelStage{static_cast<int>(pair), -1,
                                      kernel_templates::elementsOf(shape), 0, {}, shape});
  }
  return plan;
}

// kv_scatter_dynamic: mode 1 (advance) is exactly one stage (part 0, writes the shared position
// input in place). Mode 0 (scatter) is one stage per group (parts [0, groups), each writes that
// group's static input in place) plus two status stages (payload, then sticky code)
// writing declared output 0. mode is read from d.slot.iArgs[0] the same way every other field this
// family reads fresh rather than snapshots (top-of-file comment).
inline KernelStages familyStages(FamilyTag<RowProgramKind::KV_SCATTER_DYNAMIC>, const RowDispatch& d,
                                  const LaneTableTraits& traits) {
  KernelStages plan;
  plan.staged = true;
  const LongType mode = kv_cache_stage::scatterDynamicModeOf(d);
  if (mode == 1) {
    plan.stages.push_back(KernelStage{0, -1, 1, 0, {}, {1}});
  } else {
    for (int part = 0; part < d.kvScatterDynamic.groups; ++part) {
      const auto& shape = d.slot.inputs.at(static_cast<size_t>(3 * part)).shape;
      plan.stages.push_back(KernelStage{part, -1, kernel_templates::elementsOf(shape), 0, {}, shape});
    }
    if (mode == 0) {
      // Publish the payload before its code, so every payload reader observes
      // the same previous sticky code without a device-wide barrier.
      plan.stages.push_back(KernelStage{d.kvScatterDynamic.groups, -1, traits.wholeSpace ? 5 : 4,
                                       0, {}, {traits.wholeSpace ? 5 : 4}});
      plan.stages.push_back(KernelStage{d.kvScatterDynamic.groups + 1, -1, traits.wholeSpace ? 5 : 1,
                                       0, {}, {traits.wholeSpace ? 5 : 1}});
    }
  }
  return plan;
}

// Reuse the central position-span rule for static geometry. A 64-bit
// integer payload also retains its full width through the selection.
inline DataType kvPositionType(const RowDispatch& d) {
  if (d.kind == RowProgramKind::KV_SCATTER_DYNAMIC || d.storage == DataType::INT64 ||
      d.storage == DataType::UINT64) return DataType::INT64;
  return row_dispatch::positionIndexType(PositionProgram{}, d);
}

inline void familyLaneTypes(FamilyTag<RowProgramKind::KV_CACHE_UPDATE>, const RowDispatch& d,
                             const KernelStage& stage, LaneTypes& types) {
  types.row = nullptr;
  types.compute = kvPositionType(d);
  types.storage = d.kvCacheUpdate.copies.at(static_cast<size_t>(stage.part)).outputType;
}
inline void familyLaneTypes(FamilyTag<RowProgramKind::KV_SCATTER>, const RowDispatch& d,
                             const KernelStage&, LaneTypes& types) {
  types.row = nullptr;
  types.compute = kvPositionType(d);
}
inline void familyLaneTypes(FamilyTag<RowProgramKind::KV_SCATTER_DYNAMIC>, const RowDispatch& d,
                             const KernelStage& stage, LaneTypes& types) {
  types.row = nullptr;
  types.compute = DataType::INT64;
  if (stage.part >= d.kvScatterDynamic.groups) {
    types.storage = DataType::FLOAT32;
    return;
  }
  // A scatter group's stage moves that group's own cache: the native op requires one storage type
  // within a group, not across groups. The advance stage keeps the dispatch's INT64 position.
  const LongType mode = kv_cache_stage::scatterDynamicModeOf(d);
  const size_t cache = static_cast<size_t>(3 * (stage.part < 0 ? 0 : stage.part));
  if ((mode == 0 || mode == 2) && cache < d.slot.inputs.size()) types.storage = d.slot.inputs[cache].type;
}

namespace kv_cache_stage {

// One ExprGraph a stage of this family maps, with what its admission states for it: the operand count and boolean-root
// flag kernel_templates::admitGraph is asked, and the compute type the stage's lane is bound to while it is mapped.
// Walk::runGraph admits and emits exactly this record, so the graph admission walks IS the graph emission maps, and
// the program-primitive table (programExprSources) reads the very same record through the builders below.
struct StageGraph {
  ExprGraph graph;
  int inputs = 0;
  bool predicate = false;
  DataType compute = DataType::UNKNOWN;
};

// The coordinates of a one-element position operand: one zero per axis of its own rank (none for a scalar, one for
// [1]) -- native kv_scatter_dynamic accepts either (kv_scatter.cpp: position->lengthOf() == 1).
inline std::vector<Expr> positionCoordinates(const RowDispatch& d, ExprGraph& g, int ordinal) {
  return std::vector<Expr>(d.slot.inputs.at(static_cast<size_t>(ordinal)).shape.size(), g.c(0.0));
}

// kv_cache_update's stage stage.part (0 key, 1 value): out = cache everywhere, except rows [startPosition,
// startPosition + newSteps) of the sequence axis (axis 1), which instead come from fresh's own rows [0, newSteps)
// (same batch/head/head-dim coordinate). `startPosition` is freshIArgOf(d, 0), already validated by the caller.
inline StageGraph kvCacheUpdateGraphOf(const RowDispatch& d, const KernelStage& stage, LongType startPosition) {
  const auto part = static_cast<size_t>(stage.part);
  const KvCacheUpdateCopy& copy = d.kvCacheUpdate.copies.at(part);
  const int cacheOrdinal = static_cast<int>(part);
  const int freshOrdinal = static_cast<int>(part) + 2;
  ExprGraph g;
  std::vector<Expr> coords(4);
  for (int axis = 0; axis < 4; ++axis) coords[static_cast<size_t>(axis)] = g.outputCoord(axis);
  const Expr cached = g.inputGather(cacheOrdinal, coords);
  const Expr windowed = logicalAnd(coords[1] >= g.c(static_cast<double>(startPosition)),
                                    coords[1] < g.c(static_cast<double>(startPosition + copy.newSteps)));
  // Out-of-window, the shifted coordinate can land anywhere in
  // [-startPosition, cacheSteps - 1 - startPosition]: always clamp to a
  // safe in-range row (0) there, never feed inputGather a coordinate the
  // window predicate alone happens not to select (ADR-0134/0141:
  // out-of-range coordinates are the caller's responsibility).
  coords[1] = select(windowed, coords[1] - static_cast<double>(startPosition), g.c(0.0));
  Expr fresh = g.inputGather(freshOrdinal, coords);
  if (copy.freshType != copy.outputType) fresh = g.convert(fresh, copy.outputType);
  g.setRoot(select(windowed, fresh, cached));
  StageGraph built;
  built.graph = std::move(g);
  built.inputs = static_cast<int>(d.slot.inputs.size());
  built.predicate = false;
  built.compute = dispatchLaneTypes(d, stage).compute;
  return built;
}

// kv_scatter's stage stage.part (one per (static, present) pair): out[b, h, s, d] = present[b, h, lastPresentPos, d]
// when s == cachePos, else static[b, h, s, d]. `cachePos` is freshIArgOf(d, 0), already validated by the caller.
inline StageGraph kvScatterGraphOf(const RowDispatch& d, const KernelStage& stage, LongType cachePos) {
  const int pair = stage.part;
  const int staticOrdinal = 2 * pair;
  const int presentOrdinal = staticOrdinal + 1;
  ExprGraph g;
  const Expr axisCoord = g.outputCoord(2);
  const Expr windowed = eq(axisCoord, g.c(static_cast<double>(cachePos)));
  const std::vector<Expr> coords{g.outputCoord(0), g.outputCoord(1),
                                 g.c(static_cast<double>(d.slot.inputs[presentOrdinal].shape[2] - 1)),
                                 g.outputCoord(3)};
  g.setRoot(select(windowed, g.inputGather(presentOrdinal, coords),
                   g.inputGather(staticOrdinal,
                                 {g.outputCoord(0), g.outputCoord(1), axisCoord, g.outputCoord(3)})));
  StageGraph built;
  built.graph = std::move(g);
  built.inputs = static_cast<int>(d.slot.inputs.size());
  built.predicate = false;
  built.compute = dispatchLaneTypes(d, stage).compute;
  return built;
}

// kv_scatter_dynamic group `group`'s stage (mode 0): statics[group][b,h,s,d] =
// presents[group][b,h,lastPresentPos,d] when s == pos else statics[group][b,h,s,d] unchanged.
// pos is read through ExprOp::INPUT_GATHER on the group's own position operand -- a per-decode-
// step device value under CUDA-graph replay (ADR-0089/0106), never baked as a constant the way
// kv_scatter's cachePos iArg safely is (top-of-file comment).
inline StageGraph kvScatterDynamicGroupGraphOf(const RowDispatch& d, const KernelStage& stage, int group) {
  const int staticOrdinal = 3 * group;
  const int presentOrdinal = 3 * group + 1;
  const int positionOrdinal = 3 * group + 2;
  const LongType lastPresentPos = d.kvScatterDynamic.lastPresentPos.at(static_cast<size_t>(group));
  ExprGraph g;
  // Every gather uses the kernel's real operand ordinal, including later
  // groups whose cache, present and position begin at 3 * group.
  const Expr pos = g.inputGather(positionOrdinal, positionCoordinates(d, g, positionOrdinal));
  if (scatterDynamicModeOf(d) == 2) {
    // Mode 2: BSHD window scatter along axis 1 (rank 3 [B, S, kvH] or rank 4 [B, S, kvH, D]).
    const std::vector<LongType>& stShape = d.slot.inputs.at(static_cast<size_t>(staticOrdinal)).shape;
    const LongType winLen = lastPresentPos + 1;
    const Expr axisCoord = g.outputCoord(1);
    const Expr windowed = logicalAnd(axisCoord >= pos, axisCoord < pos + g.c(static_cast<double>(winLen)));
    const Expr srcRow = select(windowed, axisCoord - pos, g.c(0.0));
    std::vector<Expr> srcCoords;
    std::vector<Expr> dstCoords;
    srcCoords.reserve(stShape.size());
    dstCoords.reserve(stShape.size());
    for (size_t ax = 0; ax < stShape.size(); ++ax) {
      const Expr c = g.outputCoord(static_cast<int>(ax));
      dstCoords.push_back(c);
      srcCoords.push_back(ax == 1 ? srcRow : c);
    }
    g.setRoot(select(windowed, g.inputGather(presentOrdinal, srcCoords), g.inputGather(staticOrdinal, dstCoords)));
  } else {
    const Expr axisCoord = g.outputCoord(2);
    const Expr windowed = eq(axisCoord, pos);
    const std::vector<Expr> coords{g.outputCoord(0), g.outputCoord(1), g.c(static_cast<double>(lastPresentPos)),
                                   g.outputCoord(3)};
    g.setRoot(select(windowed, g.inputGather(presentOrdinal, coords),
                     g.inputGather(staticOrdinal,
                         {g.outputCoord(0), g.outputCoord(1), axisCoord, g.outputCoord(3)})));
  }
  StageGraph built;
  built.graph = std::move(g);
  built.inputs = static_cast<int>(d.slot.inputs.size());
  built.predicate = false;
  built.compute = dispatchLaneTypes(d, stage).compute;
  return built;
}

// kv_scatter_dynamic's advance stage (mode 1): the shared position input (ordinal 2) becomes position + 1.
inline StageGraph kvScatterDynamicAdvanceGraphOf(const RowDispatch& d, const KernelStage& stage) {
  const int positionOrdinal = 2;
  ExprGraph g;
  g.setRoot(g.inputGather(positionOrdinal, positionCoordinates(d, g, positionOrdinal)) + g.c(1.0));
  StageGraph built;
  built.graph = std::move(g);
  built.inputs = static_cast<int>(d.slot.inputs.size());
  built.predicate = false;
  built.compute = dispatchLaneTypes(d, stage).compute;
  return built;
}

// The graphs of one kv_scatter_dynamic status stage (mode 0's trailing parts groups and groups + 1), in the order the
// stage maps them:
//  - word: the status word (INT64 compute, every operand);
//  - failure: the first-failure flag (the same nodes, rooted at the flag);
//  - decode: a stored status word, the record's FLOAT32 element reinterpreted as the INT32 it holds (FLOAT32 compute,
//    one operand, one BITCAST);
//  - preserve: the write-once select (INT32 compute, four operands: the old code, the failure flag, the new word, the
//    old word -- every operand and the result an INT32, no BITCAST);
//  - encode: the selected INT32 word reinterpreted as the FLOAT32 element the record stores (INT32 compute, one
//    operand, one BITCAST).
// The record's words are raw int32 bits held in FLOAT32 storage, so the only two places a word changes representation
// are the stage boundaries: decode on the way in, encode on the way out. Each is a BITCAST over the graph's own INPUT
// in the compute domain that INPUT is held in, so the operand's held type IS the bound compute and every lane agrees on
// the direction (ExprOp::BITCAST: a lane that reads the operand's own type, an MLIR lane, and a lane that reads the
// bound compute, NVRTC, differ only on a graph whose operand is held in another domain than it computes in). Between
// them every value is an INT32 held in INT32 compute, so no lane ever compares or selects a float.
struct StatusGraphs {
  StageGraph word;
  StageGraph failure;
  StageGraph decode;
  StageGraph preserve;
  StageGraph encode;
};

// kv_scatter_dynamic's status stage: the real declared output 0, a FLOAT32 [5] record whose words are raw int32 bits
// (kv_scatter.h:83-93 kvCheckedScatterHost/kvRecordOutOfRange), computed in INTEGRAL compute. The record's stored words
// are bit-cast to INT32 on the way in (decode) and the selected word back to the declared FLOAT32 storage on the way
// out (encode), each one ExprOp::BITCAST -- no numeric conversion -- and every value between them is an INT32 in INT32
// compute (StatusGraphs). groups/staticLimit are compile-time
// facts for this admitted instance; position is the one dynamic value, read fresh through INPUT_GATHER like every other
// stage in this family. The sticky-first-failure fold over `groups` is unrolled at admission time (groups is small and
// static here), not a runtime loop -- mirroring kvCheckedScatterHost's own sequential first-failure-wins scan exactly.
// `wholeSpace` is the lane's presentation: a whole-space lane indexes the status record by its own output coordinate,
// a streamed lane by the stage's row (word index + 1 for the payload stage, 0 for the code stage).
inline StatusGraphs kvScatterDynamicStatusGraphsOf(const RowDispatch& d, const KernelStage& stage, bool wholeSpace) {
  const int groups = d.kvScatterDynamic.groups;
  ExprGraph g;
  const Expr position = g.inputGather(2, positionCoordinates(d, g, 2));
  Expr anyFail = g.c(0.0);
  Expr failLimit = g.c(0.0);
  for (int gi = 0; gi < groups; ++gi) {
    const double limit = static_cast<double>(d.kvScatterDynamic.staticLimit.at(static_cast<size_t>(gi)));
    const Expr outOfRange = logicalOr(position < g.c(0.0), position >= g.c(limit));
    const Expr isFirstFail = logicalAnd(outOfRange, eq(anyFail, g.c(0.0)));
    failLimit = select(isFirstFail, g.c(limit), failLimit);
    anyFail = select(logicalOr(ne(anyFail, g.c(0.0)), outOfRange), g.c(1.0), g.c(0.0));
  }
  const Expr mask32 = g.c(static_cast<double>(0xffffffffLL));
  const Expr posLow = bitAnd(position, mask32);
  const Expr posHigh = shiftRight(position, g.c(32.0));
  const Expr limLow = bitAnd(failLimit, mask32);
  const Expr limHigh = shiftRight(failLimit, g.c(32.0));
  const bool codeStage = stage.part == groups + 1;
  const Expr wordIdx = wholeSpace ? g.outputCoord(0)
                       : codeStage ? g.c(0.0) : g.outputCoord(0) + g.c(1.0);
  const Expr value = select(eq(wordIdx, g.c(0.0)), anyFail,
                     select(eq(wordIdx, g.c(1.0)), posLow,
                     select(eq(wordIdx, g.c(2.0)), posHigh,
                     select(eq(wordIdx, g.c(3.0)), limLow, limHigh))));
  const int operands = static_cast<int>(d.slot.inputs.size());
  StatusGraphs built;
  g.setRoot(value);
  built.word.graph = g;
  g.setRoot(anyFail);
  built.failure.graph = std::move(g);
  built.word.inputs = operands;
  built.failure.inputs = operands;
  built.word.compute = DataType::INT64;
  built.failure.compute = DataType::INT64;

  // The record boundary (StatusGraphs): decode reads a stored FLOAT32 word as the INT32 bits it holds, in FLOAT32
  // compute over a FLOAT32 operand.
  ExprGraph decode;
  decode.setRoot(bitcast(decode.input(0)));
  built.decode.graph = std::move(decode);
  built.decode.inputs = 1;
  built.decode.compute = DataType::FLOAT32;

  // The write-once select, wholly INT32: the record keeps its first failure, so a word is replaced only while the old
  // code is still 0 and this call failed (and, whole-space, only the element this stage owns: the code stage owns
  // word 0, the payload stage words 1..4). The operands are the decoded old code, the failure flag, the new word and
  // the decoded old word, so the comparison, the logic and the select all run over INT32 values in INT32 compute.
  ExprGraph preserve;
  Expr writable = logicalAnd(eq(preserve.input(0), preserve.c(0.0)), ne(preserve.input(1), preserve.c(0.0)));
  if (wholeSpace) {
    const Expr target = codeStage ? eq(preserve.outputCoord(0), preserve.c(0.0))
                                 : ne(preserve.outputCoord(0), preserve.c(0.0));
    writable = logicalAnd(writable, target);
  }
  preserve.setRoot(select(writable, preserve.input(2), preserve.input(3)));
  built.preserve.graph = std::move(preserve);
  built.preserve.inputs = 4;
  built.preserve.compute = DataType::INT32;

  // encode stores the selected INT32 word as the FLOAT32 element of the record, the one reinterpretation on the way out.
  ExprGraph encode;
  encode.setRoot(bitcast(encode.input(0)));
  built.encode.graph = std::move(encode);
  built.encode.inputs = 1;
  built.encode.compute = DataType::INT32;
  return built;
}

template <typename Lane, bool Emitting>
class Walk {
 public:
  using Value = typename Lane::Value;

  Walk(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
       DispatchIO<Lane>* io)
      : lane_(lane), tables_(tables), d_(d), stage_(stage), io_(io), emitter_{lane, tables} {}

  const RouteVerdict& refusal() const { return refusal_; }

  // kv_cache_update's stage stage_.part (0 key, 1 value): out = cache
  // everywhere, except rows [startPosition, startPosition + newSteps) of
  // the sequence axis (axis 1), which instead come from fresh's own rows
  // [0, newSteps) (same batch/head/head-dim coordinate).
  void runCacheUpdate(const std::function<void()>& epilogue = {}) {
    if (!requireIndexBridge("kv_cache_update")) return;
    const auto part = static_cast<size_t>(stage_.part);
    const KvCacheUpdateCopy& copy = d_.kvCacheUpdate.copies.at(part);
    const LongType startPosition = freshIArg(0);
    if (startPosition < 0 || startPosition + copy.newSteps > copy.cacheSteps) {
      refuse("kv_cache_update: start position " + std::to_string(startPosition) +
             " is invalid for this call's cache/new-rows extents");
      return;
    }
    if (!bindStorage()) return;

    const StageGraph built = kvCacheUpdateGraphOf(d_, stage_, startPosition);
    const Value out = runGraph(built, readInputs());
    writeOutput(static_cast<int>(part), d_.slot.outputs.at(part).shape, out, epilogue);
  }

  // kv_scatter's single stage: out[b, h, s, d] = present[b, h, lastPresentPos, d]
  // when s == cachePos, else static[b, h, s, d].
  void runScatter(const std::function<void()>& epilogue = {}) {
    if (!requireIndexBridge("kv_scatter")) return;
    const int pair = stage_.part;
    const int staticOrdinal = 2 * pair;
    const bool batched = d_.slot.inputs.size() > 2;
    if (batched && !requireInputWrite("kv_scatter")) return;
    const std::vector<LongType>& outputShape = d_.slot.inputs.at(staticOrdinal).shape;
    const LongType cachePos = freshIArg(0);
    if (cachePos < 0 || cachePos >= outputShape.at(2)) {
      refuse("kv_scatter: cachePos " + std::to_string(cachePos) +
             " is outside the static buffer's sequence extent");
      return;
    }
    if (!bindStorage()) return;

    const StageGraph built = kvScatterGraphOf(d_, stage_, cachePos);
    const Value out = runGraph(built, readInputs());
    if (batched) writeInputTarget(staticOrdinal, outputShape, out, {});
    if (pair == 0) writeOutput(0, outputShape, out, epilogue);
    else if (epilogue) epilogue();
  }

  // kv_scatter_dynamic group `group`'s stage (mode 0): statics[group][b,h,s,d] =
  // presents[group][b,h,lastPresentPos,d] when s == pos else statics[group][b,h,s,d] unchanged.
  // pos is read through ExprOp::INPUT_GATHER on the group's own position operand -- a per-decode-
  // step device value under CUDA-graph replay (ADR-0089/0106), never baked as a constant the way
  // kv_scatter's cachePos iArg safely is (top-of-file comment). The result is written back
  // through the STATIC operand as an in-place-written INPUT (writeInputTarget), never a declared
  // output -- kv_scatter_dynamic's only declared output is the unrelated status record.
  void runKvScatterDynamicGroup(int group, const std::function<void()>& epilogue = {}) {
    if (!requireIndexBridge("kv_scatter_dynamic") || !requireInputWrite("kv_scatter_dynamic")) return;
    const int staticOrdinal = 3 * group;
    const std::vector<LongType>& staticShape = d_.slot.inputs.at(static_cast<size_t>(staticOrdinal)).shape;
    if (scatterDynamicModeOf(d_) == 2) {
      if constexpr (LaneWholeSpace<Lane>::value) {
        refuse("kv_scatter_dynamic mode 2 requires a streamed lane");
        return;
      } else {
        const int presentOrdinal = 3 * group + 1;
        const int positionOrdinal = 3 * group + 2;
        const DataType cacheType = d_.slot.inputs.at(static_cast<size_t>(staticOrdinal)).type;
        const DataType valueCompute =
            DataTypeUtils::isR(cacheType)
                ? floatAccumulatorOf(cacheType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32)
                : DataType::INT64;
        const LongType winLen = d_.kvScatterDynamic.lastPresentPos.at(static_cast<size_t>(group)) + 1;

        ExprGraph winG;
        winG.setRoot(logicalAnd(winG.input(1) >= winG.input(0),
                                winG.input(1) < winG.input(0) + winG.c(static_cast<double>(winLen))));
        ExprGraph srcG;
        srcG.setRoot(select(logicalAnd(srcG.input(1) >= srcG.input(0),
                                       srcG.input(1) < srcG.input(0) + srcG.c(static_cast<double>(winLen))),
                            srcG.input(1) - srcG.input(0), srcG.c(0.0)));
        ExprGraph pickG;
        pickG.setRoot(select(truthy(pickG.input(2)), pickG.input(0), pickG.input(1)));
        const ExprRawInputs pickRaw{DataType::UNKNOWN, DataType::UNKNOWN, DataType::BOOL};

        if (!bindStorage()) return;
        LaneTypes valTypes = dispatchLaneTypes(d_, stage_);
        valTypes.row = nullptr;
        valTypes.compute = valueCompute;
        valTypes.storage = cacheType;
        valTypes.scalars.clear();

        if constexpr (!Emitting) {
          RouteVerdict why = kernel_templates::admitGraph(lane_, tables_.exprs, winG, 2, true);
          if (why.empty()) why = kernel_templates::admitGraph(lane_, tables_.exprs, srcG, 2, false);
          if (!why.empty()) { refuse(why); return; }
          if (!row_dispatch::admissionDevice(d_).computesIn(valueCompute)) {
            refuse("kv_scatter_dynamic mode 2: device lacks value compute type " +
                   DataTypeUtils::asString(valueCompute));
            return;
          }
          if (cacheType != valueCompute) {
            why = kernel_templates::requireTokens(tables_.tensors, {TensorOp::WIDEN, TensorOp::NARROW});
            if (why.empty()) why = tables_.tensors.conversionRejection(TensorOp::WIDEN, cacheType, valueCompute);
            if (why.empty()) why = tables_.tensors.conversionRejection(TensorOp::NARROW, valueCompute, cacheType);
            if (!why.empty()) { refuse(why); return; }
          }
          why = bindLaneTypes(lane_, valTypes);
          if (!why.empty()) { refuse(why); return; }
          why = kernel_templates::admitGraph(lane_, tables_.exprs, pickG, 3);
          if (!why.empty()) { refuse(why); return; }
          const RouteVerdict restore = bindLaneTypes(lane_, dispatchLaneTypes(d_, stage_));
          if (!restore.empty()) refuse(restore);
          return;
        } else {
          if constexpr (LaneIndexBridge<Lane>::available && LaneInputWrite<Lane>::available) {
            const auto dstCoords = row_dispatch::coordinatesOf(staticShape, io_->row(), 'c', *io_);
            const std::vector<typename Lane::Index> posCoords(
                d_.slot.inputs.at(static_cast<size_t>(positionOrdinal)).shape.size(), io_->constant(0));
            const Value posVal = io_->read(positionOrdinal, posCoords);
            const Value axis1Val = LaneIndexBridge<Lane>::value(lane_, dstCoords.at(1));
            const Value windowed = emitter_.map(winG, {posVal, axis1Val}, {});
            const Value srcRowVal = emitter_.map(srcG, {posVal, axis1Val}, {});
            const auto srcRowIdx = LaneIndexBridge<Lane>::index(lane_, srcRowVal);
            auto srcCoords = dstCoords;
            srcCoords[1] = srcRowIdx;

            const RouteVerdict bindV = bindLaneTypes(lane_, valTypes);
            if (!bindV.empty()) THROW_EXCEPTION(bindV.c_str());
            Value presentVal = io_->read(presentOrdinal, srcCoords);
            Value staticVal = io_->read(staticOrdinal, dstCoords);
            if (cacheType != valueCompute) {
              presentVal = emitter_.widen(presentVal, cacheType);
              staticVal = emitter_.widen(staticVal, cacheType);
            }
            Value chosen = emitter_.map(pickG, {presentVal, staticVal, windowed}, {}, &pickRaw);
            if (cacheType != valueCompute) chosen = emitter_.narrow(chosen, cacheType, valueCompute);
            row_dispatch::storeMemberRegion(stage_, *io_, [&]() {
              io_->writeInput(staticOrdinal, dstCoords, chosen);
            }, epilogue);
            const RouteVerdict restore = bindLaneTypes(lane_, dispatchLaneTypes(d_, stage_));
            if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
          }
          return;
        }
      }
    }
    if (!bindStorage()) return;
    const StageGraph built = kvScatterDynamicGroupGraphOf(d_, stage_, group);
    const Value out = runGraph(built, readInputs());
    writeInputTarget(staticOrdinal, staticShape, out, epilogue);
  }

  // kv_scatter_dynamic's advance stage (mode 1): the shared position input becomes position + 1,
  // written back in place through the same in-place-written-INPUT path as the scatter groups.
  // Native leaves the declared status output entirely untouched in this mode
  // (kv_scatter.cpp:169-173 returns right after kvScatterAdvance) -- not writing output 0 here
  // reproduces that exactly, rather than inventing a value native never produces.
  void runKvScatterDynamicAdvance(const std::function<void()>& epilogue = {}) {
    if (!requireInputWrite("kv_scatter_dynamic")) return;
    const int positionOrdinal = 2;
    const std::vector<LongType>& positionShape = d_.slot.inputs.at(static_cast<size_t>(positionOrdinal)).shape;
    if (!bindStorage()) return;
    const StageGraph built = kvScatterDynamicAdvanceGraphOf(d_, stage_);
    const Value out = runGraph(built, readInputs());
    writeInputTarget(positionOrdinal, positionShape, out, epilogue);
  }

  // kv_scatter_dynamic's status stage (mode 0's trailing part == groups): the real declared
  // output 0, a FLOAT32 [5] record whose words are raw int32 bits (kv_scatter.h:83-93
  // kvCheckedScatterHost/kvRecordOutOfRange), computed in INTEGRAL compute (bindStatusStorage).
  // The record's stored words are bit-cast to INT32 on the way in (the decode graph) and the
  // selected word back to the declared FLOAT32 storage on the way out (the encode graph), each
  // one ExprOp::BITCAST -- no numeric conversion -- over an operand held in the compute type the
  // graph is bound to; every value between the two is an INT32 in INT32 compute (StatusGraphs).
  // groups/staticLimit are compile-time facts for this admitted instance (safe to
  // bake, same reasoning as kv_scatter's lastPresentPos); position is the one dynamic value,
  // read fresh through INPUT_GATHER like every other stage in this family. The sticky-first-
  // failure fold over `groups` is unrolled at admission time (groups is small and static here),
  // not a runtime loop -- mirroring kvCheckedScatterHost's own sequential first-failure-wins scan
  // exactly, just evaluated once per admitted plan instead of once per native call.
  void runKvScatterDynamicStatus(const std::function<void()>& epilogue = {}) {
    if (!requireIndexBridge("kv_scatter_dynamic")) return;
    const int groups = d_.kvScatterDynamic.groups;
    const auto tokens = kernel_templates::requireTokens(tables_.tensors, {TensorOp::NARROW});
    if (!tokens.empty()) { refuse(tokens); return; }
    // The stage's graphs and the compute type each is mapped in (kvScatterDynamicStatusGraphsOf): the word
    // arithmetic extracts in INT64; the record's words are decoded in FLOAT32; the write-once select and the
    // encoding run in INT32. Each graph is bound to its own record's compute before it is mapped.
    const StatusGraphs built = kvScatterDynamicStatusGraphsOf(d_, stage_, LaneWholeSpace<Lane>::value);
    if (!bindStatusStorage(built.word.compute)) return;
    const bool codeStage = stage_.part == groups + 1;
    const auto inputs = readInputs();
    Value word = runGraph(built.word, inputs);
    Value failure = runGraph(built.failure, inputs);
    if constexpr (Emitting) {
      word = emitter_.narrow(word, built.preserve.compute, built.word.compute);
      failure = emitter_.narrow(failure, built.preserve.compute, built.failure.compute);
    }
    // The old record: its stored FLOAT32 words (the code, and the word this stage owns) reinterpreted as the INT32
    // they hold, so nothing downstream compares or selects a float.
    if (!bindStatusStorage(built.decode.compute)) return;
    Value storedCode{}, storedWord{};
    if constexpr (Emitting && LaneInputWrite<Lane>::available) {
      storedCode = io_->readOutput(0, {io_->constant(0)});
      if constexpr (LaneWholeSpace<Lane>::value) storedWord = io_->readOutput(0, {});
      else {
        const auto at = codeStage ? io_->constant(0) : io_->add(io_->row(), io_->constant(1));
        storedWord = io_->readOutput(0, {at});
      }
    }
    const Value oldCode = runGraph(built.decode, {storedCode});
    const Value oldWord = runGraph(built.decode, {storedWord});
    if (!bindStatusStorage(built.preserve.compute)) return;
    const Value kept = runGraph(built.preserve, {oldCode, failure, word, oldWord});
    if (!bindStatusStorage(built.encode.compute)) return;
    const Value out = runGraph(built.encode, {kept});
    if constexpr (Emitting) {
      row_dispatch::storeMemberRegion(stage_, *io_, [&]() {
        if constexpr (LaneWholeSpace<Lane>::value) io_->write(0, {}, out);
        else {
          const auto at = codeStage ? io_->constant(0) : io_->add(io_->row(), io_->constant(1));
          io_->write(0, {at}, out);
        }
      }, epilogue);
    }
    const RouteVerdict why = bindLaneTypes(lane_, dispatchLaneTypes(d_, stage_));
    if (!why.empty()) refuse(why);
  }

 private:
  Lane& lane_;
  const KernelLane<Lane>& tables_;
  const RowDispatch& d_;
  const KernelStage& stage_;
  DispatchIO<Lane>* io_;
  kernel_templates::Emitter<Lane> emitter_;
  RouteVerdict refusal_;

  void refuse(const RouteVerdict& why) {
    if constexpr (Emitting) THROW_EXCEPTION(why.c_str());
    if (refusal_.empty()) refusal_ = why;
  }

  bool requireIndexBridge(const char* opName) {
    if constexpr (!LaneWholeSpace<Lane>::value && !LaneIndexBridge<Lane>::available) {
      refuse(std::string(opName) + ": this program's scalar index/value bridge is unavailable on this lane");
      return false;
    }
    return true;
  }

  // IArg `index`, defaulting to 0 when absent (freshIArgOf): read fresh every call -- d_.slot is this call's live
  // binding, never snapshotted into the dispatch's own static contract.
  LongType freshIArg(size_t index) const { return freshIArgOf(d_, index); }

  bool bindStorage() {
    LaneTypes types = dispatchLaneTypes(d_, stage_);
    types.row = nullptr;
    if constexpr (!Emitting) {
      if (!row_dispatch::admissionDevice(d_).computesIn(types.compute)) {
        refuse("kv cache position: device lacks compute type " + DataTypeUtils::asString(types.compute));
        return false;
      }
    }
    // The storage is the stage's own (familyLaneTypes): the part's output for kv_cache_update, the
    // group's cache for a kv_scatter_dynamic scatter, the dispatch's otherwise.
    types.scalars.clear();
    const RouteVerdict why = bindLaneTypes(lane_, types);
    if (!why.empty()) {
      refuse(why);
      return false;
    }
    return true;
  }

  // The status record is FLOAT32 storage whatever the cache holds; `compute` is the domain one status graph is mapped
  // in (StatusGraphs): INT64 extracts the words, FLOAT32 reads the record's stored words, INT32 selects and encodes
  // them. Cache payloads retain their own storage (bindStorage).
  bool bindStatusStorage(DataType compute) {
    if constexpr (!Emitting) {
      if (!row_dispatch::admissionDevice(d_).computesIn(compute)) {
        refuse("kv_scatter_dynamic status: device lacks the status arithmetic type");
        return false;
      }
    }
    LaneTypes types = dispatchLaneTypes(d_, stage_);
    types.row = nullptr;
    types.compute = compute;
    types.storage = DataType::FLOAT32;
    types.scalars.clear();
    const RouteVerdict why = bindLaneTypes(lane_, types);
    if (!why.empty()) {
      refuse(why);
      return false;
    }
    return true;
  }

  // Gate for every stage that calls writeInputTarget: a lane without
  // LaneInputWrite<Lane>::available declines here, before any write is attempted.
  bool requireInputWrite(const char* opName) {
    if constexpr (!LaneInputWrite<Lane>::available) {
      refuse(std::string(opName) + ": this lane has no in-place-written-input write primitive");
      return false;
    }
    return true;
  }

  // Writes `value` to in-place-written INPUT ordinal `input`, the DispatchIO::writeInput mirror
  // of writeOutput above. The LaneInputWrite<Lane>::available check is `if constexpr`, not a
  // runtime guard: an unconditional io_->writeInput(...) call would be a hard compile error for a
  // Lane with no storeInputTensor, since emitFamilyStage is instantiated for every lane that
  // reaches this RowProgramKind through the central dispatcher, not only the ones that admit it.
  //
  // The walk reads an integer or BOOL operand widened into the stage's integral compute
  // (ExprGatherSources::gatherWidening), so the value written back to such an operand is narrowed
  // to the operand's own stored type here, as writeOutput narrows a declared output. A floating
  // operand is read as stored, and an operand already stored in the compute type converts nothing.
  void writeInputTarget(int input, const std::vector<LongType>& shape, const Value& value,
                        const std::function<void()>& epilogue) {
    Value stored = value;
    const DataType target = d_.slot.inputs.at(static_cast<size_t>(input)).type;
    const DataType compute = dispatchLaneTypes(d_, stage_).compute;
    if ((DataTypeUtils::isZ(target) || target == DataType::BOOL) && target != compute) {
      RouteVerdict why = kernel_templates::requireTokens(tables_.tensors, {TensorOp::NARROW});
      if (why.empty()) why = tables_.tensors.conversionRejection(TensorOp::NARROW, compute, target);
      if (!why.empty()) { refuse(why); return; }
      if constexpr (Emitting) stored = emitter_.narrow(value, target, compute);
    }
    if constexpr (Emitting) {
      if constexpr (LaneInputWrite<Lane>::available) {
        row_dispatch::storeMemberRegion(stage_, *io_, [&]() {
          if constexpr (LaneWholeSpace<Lane>::value) {
            io_->writeInput(input, {}, stored);
          } else {
            io_->writeInput(input, row_dispatch::coordinatesOf(shape, io_->row(), 'c', *io_), stored);
          }
        }, epilogue);
      }
    }
    const RouteVerdict why = bindLaneTypes(lane_, dispatchLaneTypes(d_, stage_));
    if (!why.empty()) refuse(why);
  }

  std::vector<Value> readInputs() {
    std::vector<Value> values(d_.slot.inputs.size());
    if constexpr (Emitting) {
      for (size_t input = 0; input < values.size(); ++input) {
        std::vector<typename Lane::Index> origin;
        if constexpr (!LaneWholeSpace<Lane>::value)
          origin.assign(d_.slot.inputs[input].shape.size(), io_->constant(0));
        values[input] = io_->read(static_cast<int>(input), origin);
      }
    }
    return values;
  }

  std::vector<LongType> presented() const {
    if constexpr (LaneWholeSpace<Lane>::value)
      return stage_.spaceIsStated() ? stage_.space : d_.slot.outputs[0].shape;
    else return {};
  }

  // Admits or emits one builder record. The operand count and the boolean-root flag admission states are the record's
  // own (StageGraph); the operands the Walk read must be exactly that many, so a drift between a builder and its
  // caller fails loudly instead of admitting a different graph than the one emitted.
  Value runGraph(const StageGraph& built, const std::vector<Value>& inputs) {
    if (static_cast<size_t>(built.inputs) != inputs.size())
      THROW_EXCEPTION("kv stage: the graph's operand count differs from the operands the stage read");
    if constexpr (Emitting) {
      return emitter_.map(built.graph, inputs, presented());
    } else {
      const RouteVerdict why =
          kernel_templates::admitGraph(lane_, tables_.exprs, built.graph, built.inputs, built.predicate);
      if (!why.empty()) refuse(why);
      return Value{};
    }
  }

  void writeOutput(int role, const std::vector<LongType>& outputShape, const Value& value,
                   const std::function<void()>& epilogue) {
    Value stored = value;
    if (DataTypeUtils::isZ(d_.storage) || d_.storage == DataType::BOOL) {
      const auto why = kernel_templates::requireTokens(tables_.tensors, {TensorOp::NARROW});
      if (!why.empty()) { refuse(why); return; }
      if constexpr (Emitting)
        stored = emitter_.narrow(value, d_.storage, dispatchLaneTypes(d_, stage_).compute);
    }
    if constexpr (Emitting) {
      row_dispatch::storeMemberRegion(stage_, *io_, [&]() {
        if constexpr (LaneWholeSpace<Lane>::value) {
          io_->write(role, {}, stored);
        } else {
          io_->write(role, row_dispatch::coordinatesOf(outputShape, io_->row(), 'c', *io_), stored);
        }
      }, epilogue);
    }
    const RouteVerdict why = bindLaneTypes(lane_, dispatchLaneTypes(d_, stage_));
    if (!why.empty()) refuse(why);
  }
};

}  // namespace kv_cache_stage

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::KV_CACHE_UPDATE>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  kv_cache_stage::Walk<Lane, false> walk(lane, tables, d, stages.stages.at(s), nullptr);
  walk.runCacheUpdate();
  return walk.refusal();
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::KV_CACHE_UPDATE>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  kv_cache_stage::Walk<Lane, true> walk(lane, tables, d, stages.stages.at(s), &io);
  walk.runCacheUpdate(epilogue);
}

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::KV_SCATTER>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  kv_cache_stage::Walk<Lane, false> walk(lane, tables, d, stages.stages.at(s), nullptr);
  walk.runScatter();
  return walk.refusal();
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::KV_SCATTER>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  kv_cache_stage::Walk<Lane, true> walk(lane, tables, d, stages.stages.at(s), &io);
  walk.runScatter(epilogue);
}

// kv_scatter_dynamic: stage `s` dispatches to one of the three Walk methods above by mode and
// part (familyStages' own part numbering: mode 1 is always part 0/advance; mode 0 is parts
// [0, groups) per-group scatter writes, then payload and code stages). A lane without
// LaneInputWrite<Lane>::available declines the WHOLE row here (every stage of this family writes
// through writeInputTarget except the status stage, and a row that cannot write even one of its
// stages cannot admit at all -- ADR-0141's admission == build rule).
template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::KV_SCATTER_DYNAMIC>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& d, const KernelStages& stages, size_t s) {
  if constexpr (!LaneInputWrite<Lane>::available) {
    return std::string(tables.tensors.laneName()) +
           ": kv_scatter_dynamic writes an in-place-written input; this lane has no storeInputTensor";
  } else {
    kv_cache_stage::Walk<Lane, false> walk(lane, tables, d, stages.stages.at(s), nullptr);
    switch (kv_cache_stage::scatterDynamicStageOf(d, s)) {
      case kv_cache_stage::ScatterDynamicStage::ADVANCE: walk.runKvScatterDynamicAdvance(); break;
      case kv_cache_stage::ScatterDynamicStage::GROUP: walk.runKvScatterDynamicGroup(static_cast<int>(s)); break;
      case kv_cache_stage::ScatterDynamicStage::STATUS: walk.runKvScatterDynamicStatus(); break;
    }
    return walk.refusal();
  }
}
template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::KV_SCATTER_DYNAMIC>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& d, const KernelStages& stages, size_t s, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (LaneInputWrite<Lane>::available) {
    kv_cache_stage::Walk<Lane, true> walk(lane, tables, d, stages.stages.at(s), &io);
    switch (kv_cache_stage::scatterDynamicStageOf(d, s)) {
      case kv_cache_stage::ScatterDynamicStage::ADVANCE: walk.runKvScatterDynamicAdvance(epilogue); break;
      case kv_cache_stage::ScatterDynamicStage::GROUP:
        walk.runKvScatterDynamicGroup(static_cast<int>(s), epilogue);
        break;
      case kv_cache_stage::ScatterDynamicStage::STATUS: walk.runKvScatterDynamicStatus(epilogue); break;
    }
  } else {
    THROW_EXCEPTION("RowDispatch: kv_scatter_dynamic reached emission on a lane with no storeInputTensor");
  }
}

}  // namespace kernelspec
}  // namespace sd
#endif  // LIBND4J_KERNELSPEC_KV_CACHE_STAGE_HOOKS_H
