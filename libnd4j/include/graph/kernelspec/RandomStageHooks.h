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

// RowProgramKind::RANDOM_GENERATION's family stage hooks (FamilyStageDispatch.h).
//
// Every random dispatch runs as ONE positions stage over output 0: each
// position draws from the generator words its RUNTIME_STATE operand holds
// (RowDispatch.h section 2b: root lo, root hi, node lo, node hi, already the
// draw's generator -- LIVE, RESET or DERIVED -- as runtimeStateGenerator
// resolves it), at the counter native draws at, and runs the program the
// shared RandomGenerationContract.h describers own:
//   MAP              describeRandomGenerationMap (one draw at the position);
//   INTEGER_UNIFORM  integerRandomUniformProgram (randomuniform, integer z);
//   SCHEDULE         describeRandomGenerationSchedule (paired, search,
//                    redraw, trial and attempt programs);
//   DROPOUT          describeDropoutFamilyProgram (custom dropout family);
//   BIAS_SUM         describeStochasticBiasSumProgram.
// The Philox words come from emitRandomRelativeDraw, the integer range from
// emitIntegerRandomUniform; a lane supplies only its tables: OFFSET / TAKE /
// FILL / BROADCAST / SELECT / LOOP / WIDEN / NARROW (value-converting, never a
// bitcast) and its ExprLaneTable statements. Admission walks the very same
// program against the tables (no IR, no device, no generator), so admission
// is the build. A program no lane table translates declines with the reason,
// and the op runs native.
//
// PERMUTATION (random_shuffle) is the one program that is not a single positions
// stage: a row permutation whose draws pick the scratch slots it swaps, run as
// stages over one INT64 index scratch (randomPermutationStages): an iota stage, the
// level passes of PermutationTemplates.h (each loop split into slices of at most
// PermutationPlan::kSliceRounds rounds, one stage per slice), a snapshot of the
// input and the gather of the snapshot's rows in the permuted order. Its
// scratch is addressed at calculated slots (LaneComputedScratch.h), its swaps
// run under per-lane predicates (WHEN) and its loops are bounded by the plan.
// A whole-space lane carries the permutation as one loop-carried index tensor
// (TensorizedPermutationRegion.h) and runs the same level passes as the slices
// randomPermutationSlices plans for the trace extent its provider declares
// (TensorizedCarriedRegion.h): a slice traces at most that many rounds of a loop
// body, and the extent never caps or declines the rows.
//
// Included only from FamilyStageHooks.h, after every RowDispatch.h type and
// the row_dispatch helpers up to admitStage.

#ifndef LIBND4J_KERNELSPEC_RANDOM_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_RANDOM_STAGE_HOOKS_H

#ifndef LIBND4J_KERNELSPEC_FAMILY_STAGE_DISPATCH_H
#error "RandomStageHooks.h is included only from FamilyStageHooks.h (via RowDispatchTemplates.h)"
#endif

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/CarriedStageHooks.h>
#include <graph/kernelspec/LaneComputedScratch.h>
#include <graph/kernelspec/PermutationTemplates.h>
#include <graph/kernelspec/RandomGenerationContract.h>
#include <graph/kernelspec/TensorizedPermutationRegion.h>

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// ── RUNTIME_STATE binding words, from the dispatch's fields alone ──────────
//
// RandomBindingWords / randomBindingWords are runtime-state vocabulary,
// declared in RowDispatch.h section 2b (ADR-0126) with runtimeStateGenerator
// and advanceRuntimeState; defined in impl/RandomStageHooks.cpp.

// ── The family's program, decided once per dispatch ────────────────────────

enum class RandomFamilyProgram : uint8_t {
  NONE = 0, MAP, INTEGER_UNIFORM, SCHEDULE, DROPOUT, BIAS_SUM, PERMUTATION, BERNOULLI_WORDS
};

// An integer uniform bound: element 0 of tensor input `input` (in the output
// storage), or the exact constant `bits`.
struct RandomFamilyBound {
  int input = -1;
  int64_t bits = 0;
};

struct RandomFamilyPlan {
  RandomFamilyProgram program = RandomFamilyProgram::NONE;
  std::string reason;
  bool ok() const { return reason.empty() && program != RandomFamilyProgram::NONE; }
  // Output 0: the index space every position of the stage addresses.
  std::vector<LongType> shape;
  LongType elements = 0;
  DataType storage = DataType::UNKNOWN;
  // The value arithmetic type: AggregateType of a floating storage, the
  // storage itself for an integer uniform.
  DataType compute = DataType::UNKNOWN;
  // The type a drawn value is held in until the store (native's T): the storage,
  // except for a MAP / SCHEDULE draw into storage native's draw loops do not
  // instantiate (BOOL, INT*, UINT*, FP8), which is randomFamilyDrawStorage's
  // floating type. The program's value arithmetic binds (compute, drawStorage),
  // so a body's storageRound rounds where native rounds; the one conversion
  // into `storage` is the store.
  DataType drawStorage = DataType::UNKNOWN;
  // Position / counter arithmetic: INT32 when every index value the program
  // forms is provably below 2^31, else INT64.
  DataType index = DataType::INT64;
  // Member input index of the RUNTIME_STATE operand; -1 when nothing draws.
  int stateInput = -1;
  bool draws = false;
  // Scalar argument ordinal -> the value native holds it as (drawStorage's
  // rounding of the double tArg).
  std::vector<double> arguments;
  RandomGenerationMap map;
  // BERNOULLI_WORDS: a DOUBLE-held Bernoulli trial with a scalar p, as integer words (compute FLOAT32 holds its 0 / 1).
  RandomBernoulliWordsProgram bernoulliWords;
  IntegerRandomUniformProgram integer;
  // INTEGER_UNIFORM over INT64 / UINT64 storage: the exact word program (storage UNKNOWN for a narrower storage).
  WideIntegerRandomUniformProgram wideInteger;
  RandomFamilyBound low;
  RandomFamilyBound high;
  RandomGenerationSchedule schedule;
  int noiseRank = 0;       // DROPOUT: the noise-shape vector's entries
  LongType features = 0;   // BIAS_SUM: the input's last extent
  // PERMUTATION: the rows the input is permuted along (its leading extent; 1 for a scalar), the
  // PermutationPlan's chunk power (0 and rows < 2 draw nothing) and the elements of one row.
  LongType permutationRows = 0;
  int permutationPower = 0;
  LongType permutationTrailing = 0;
};
RandomFamilyPlan randomFamilyPlanOf(const RowDispatch& dispatch);

// One stage of the PERMUTATION program (random_shuffle), in launch order.
//   COPY      output = input, element by element (fewer than two rows: nothing to permute);
//   IOTA      scratch[row] = row;
//   CHUNK     rounds [first, first + rounds) of every level-0 chunk's Fisher-Yates;
//   MERGE     rounds [first, first + rounds) of every merge unit's coin flips at `level`;
//   TAIL      rounds [first, first + rounds) of the Fisher-Yates range ending each merge unit of `level`;
//   SNAPSHOT  snapshot = input, so the gather reads what the output may overwrite (input == output);
//   GATHER    output[row, :] = snapshot[scratch[row], :].
// `positions` is the stage's invocation count: one per unit for CHUNK / MERGE / TAIL, per row for IOTA, per
// element otherwise. KernelStage::part is the stage's index in randomPermutationStages.
enum class RandomPermutationPhase : uint8_t { COPY = 0, IOTA, CHUNK, MERGE, TAIL, SNAPSHOT, GATHER };
struct RandomPermutationStage {
  RandomPermutationPhase phase = RandomPermutationPhase::COPY;
  int level = 0;
  LongType first = 0;
  LongType rounds = 0;
  LongType positions = 0;
};
std::vector<RandomPermutationStage> randomPermutationStages(const RandomFamilyPlan& plan);

// Whether a stage runs over a flat space of its own rather than over the output's elements: IOTA runs over the rows and
// CHUNK / MERGE / TAIL over the units of a level, one position each in a space that is not the output's; COPY, SNAPSHOT
// and GATHER have one position per output element.
inline bool randomPermutationOwnSpace(const RandomPermutationStage& stage) {
  return stage.phase != RandomPermutationPhase::COPY && stage.phase != RandomPermutationPhase::SNAPSHOT &&
         stage.phase != RandomPermutationPhase::GATHER;
}

// The space a stage's values are declared in, for a permuted output of shape `output`: [positions] for a stage over a
// space of its own, the output's shape for a stage over the elements -- the space familyStages gives the stage as
// KernelStage::space (empty stands for the output's shape). A lane that holds declared shapes as tensors holds a value
// of that space as one per position (heldPerPosition), so every index, merge-state word and constant of the stage pairs
// with the stage's position index; a value declared in the output's shape for a stage over units is a tile of that
// shape beside it. The plan-level self-check (ProgramPrimitives.cpp, PERMUTATION_STAGE_SPACES) holds heldPerPosition over
// this space for every stage of several output shapes.
inline std::vector<LongType> randomPermutationStageSpace(const RandomPermutationStage& stage,
                                                         const std::vector<LongType>& output) {
  if (randomPermutationOwnSpace(stage)) return std::vector<LongType>{stage.positions};
  return output;
}

// The level passes of a permutation of `rows` rows (two or more) cut into slices of at most `extent` rounds of a loop:
// the CHUNK, MERGE and TAIL stages in launch order, `positions` the units of the slice's level, the loops of each
// level running from its first round in consecutive slices. A slice has no more than `extent` rounds and no loop is shortened,
// so a permutation of any rows is a run of slices whose extent is the lane's: randomPermutationStages runs them at
// PermutationPlan::kSliceRounds, one stage each, and a whole-space lane runs them at the trace extent its provider
// declares (TensorizedCarriedRegion.h TensorizedTraceRounds). Fewer than two rows have none.
std::vector<RandomPermutationStage> randomPermutationSlices(LongType rows, LongType extent);

// The loop of PermutationTemplates.h a CHUNK, MERGE or TAIL stage runs.
inline PermutationPhase permutationPhaseOf(RandomPermutationPhase phase) {
  return phase == RandomPermutationPhase::CHUNK ? PermutationPhase::CHUNK
       : phase == RandomPermutationPhase::MERGE ? PermutationPhase::MERGE
                                                : PermutationPhase::TAIL;
}

// The slice report (impl/RandomStageHooks.cpp): permutations of more rows than a trace extent holds, cut into slices for
// the extent MLX's provider declares, for the unbounded extent and for the streamed stage, each run slice by slice over
// host memory with the merge state round-tripped between slices and compared element by element with the one-stage
// program native runs. One line per permutation and extent, then `PERMUTATION_SLICES_ISSUES count=<n>`.
std::string formatPermutationSliceReport();

// The plan scratch of the PERMUTATION program (KernelStages::scratch, in this order; the state scratch exists only
// when power >= 1): the INT64 row permutation, the input snapshot in the output's storage, and the merge units'
// states (PermutationPlan's kPermutationMergeFields INT64 per unit of level 1).
enum RandomPermutationScratch : int { kPermutationScratchRows = 0, kPermutationScratchSnapshot = 1, kPermutationScratchState = 2 };

// randomFamilyComputeType(storage) -- the draw's value arithmetic type -- is declared in
// RandomGenerationContract.h (included above), beside the native legacy random op that shares it.

// dispatchLaneTypes(dispatch, stage) rebound to one typed region of the
// program (no row body, no scalars).
LaneTypes randomFamilyRegionTypes(const RowDispatch& dispatch, const KernelStage& stage, DataType compute,
                                  DataType storage);

// The family's own index / predicate arithmetic, as shared graphs.
enum class RandomFamilyGraph : uint8_t {
  COUNTER_WORDS,      // INT64 counter -> its low and high 32-bit words (two outputs)
  OWN_POSITION_WORDS, // output flat C-order position -> its low and high UINT32 POSITION_WORDs (two outputs)
  ADD,
  SUBTRACT,
  MULTIPLY,
  DIVIDE,         // C's truncating quotient under integral compute
  REMAINDER,      // a - (a / b) * b
  LESS,           // boolean a < b
  COMPLEMENT,     // 1 - a, a numeric 0 / 1 predicate
  NONZERO,        // boolean truthy(a): a 0 / 1 predicate's truth (ExprOp::TRUTH)
  SHIFT_LEFT,     // a << b under integral compute
  SHIFT_RIGHT,    // a >> b under integral compute (arithmetic for a signed type; every value shifted is non-negative)
  BIT_AND,        // a & b under integral compute
  BIT_OR,         // a | b under integral compute
  EQUAL           // boolean a == b
};
const ExprGraph& randomFamilyGraph(RandomFamilyGraph graph);

// The kinds of a schedule instruction's outputs from its inputs' kinds: the
// one rule both the stage walk and the index-width analysis read.
std::vector<RandomScheduleType> randomScheduleOutputKinds(const RandomScheduleInstruction& instruction,
                                                          const std::vector<RandomScheduleType>& inputs);

KernelStages familyStages(FamilyTag<RowProgramKind::RANDOM_GENERATION>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
void familyLaneTypes(FamilyTag<RowProgramKind::RANDOM_GENERATION>, const RowDispatch& dispatch,
                     const KernelStage& stage, LaneTypes& types);

// One expression ask the ADMITTING random walk makes of the lane (Walk<Lane, false>), recorded in the order it
// makes it when an ask sink is set (Walk::recordAsksTo): a graph through mapAll (`graph`, its INPUT count, whether
// output 0 is boolean, which is the `predicate` admitGraph is handed) or an OFFSET through admitOffset (`shape`,
// `scales`, `bound`). `compute` / `storage` are the region types the walk had bound when it asked
// (randomFamilyRegionTypes(dispatch, stage, compute, storage) is the LaneTypes the lane is bound to). The list is the
// walk's own, the walk that admission runs, so it states exactly what admission asks; it does not depend on the lane
// (a lane's refusal gates the ask, never the order or the content of the walk).
struct RandomExprAsk {
  bool offset = false;
  ExprGraph graph;
  int inputs = 0;
  bool predicate = false;
  std::vector<LongType> shape;
  std::vector<LongType> scales;
  LongType bound = 0;
  DataType compute = DataType::UNKNOWN;
  DataType storage = DataType::UNKNOWN;
};

namespace random_family {

// A schedule value and the kind it holds: INDEX in plan.index, COUNT in INT32,
// COMPUTE in plan.compute, PREDICATE as a numeric 0 / 1 in plan.compute, VALUE
// in plan.storage under the central compute-type rule (an exact copy of a
// loaded tensor element -- FLOAT32 over HALF/BFLOAT16 -- never converted
// through compute; CHOICE's chosen source value).
template <typename V>
struct TypedValue {
  V value{};
  RandomScheduleType kind = RandomScheduleType::COMPUTE;
};

// One walk of a dispatch's random program. Without `io` it admits: every
// token, type binding and graph is checked against the lane's tables and the
// first refusal is kept; values are placeholders and nothing is emitted. With
// `io` it emits the identical walk, and a refusal is a lane defect (THROW).
// Admission-only lanes do not provide invocation indices or output stores.
// Emission bodies are instantiated only for a producing lane.
template <typename Lane, bool Emitting>
class Walk {
 public:
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  using Typed = TypedValue<Value>;
  using Kind = RandomScheduleType;

  Walk(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch, const KernelStage& stage,
       const RandomFamilyPlan& plan, DispatchIO<Lane>* io)
      : lane_(lane), tables_(tables), dispatch_(dispatch), stage_(stage), plan_(plan), io_(io),
        emitter_{lane, tables}, domain_(plan.shape) {}

  const RouteVerdict& refusal() const { return refusal_; }

  // Appends every expression ask of an admitting walk to `sink` (nullptr: none), in ask order, before the lane
  // sees it. Only the admitting instantiation records.
  void recordAsksTo(std::vector<RandomExprAsk>* sink) { asks_ = sink; }

  void run(const std::function<void()>& epilogue) {
    std::vector<Value> outputs;
    switch (plan_.program) {
      case RandomFamilyProgram::MAP: outputs = {mapProgram()}; break;
      case RandomFamilyProgram::INTEGER_UNIFORM: outputs = {integerProgram()}; break;
      case RandomFamilyProgram::SCHEDULE: outputs = {scheduleProgram()}; break;
      case RandomFamilyProgram::DROPOUT: outputs = dropoutProgram(); break;
      case RandomFamilyProgram::BIAS_SUM: outputs = {biasSumProgram()}; break;
      case RandomFamilyProgram::BERNOULLI_WORDS: outputs = {bernoulliWordsProgram()}; break;
      // A permutation stage stores what it computes itself (scratch, then the output's rows).
      case RandomFamilyProgram::PERMUTATION:
        permutationProgram(epilogue);
        restoreTypes();
        return;
      case RandomFamilyProgram::NONE:
        refuse(plan_.reason.empty() ? std::string("the dispatch has no random program") : plan_.reason);
        return;
    }
    if constexpr (Emitting) {
      DispatchIO<Lane>& io = *io_;
      const std::vector<SlotOperand>& targets = dispatch_.slot.outputs;
      row_dispatch::storeMemberRegion(stage_, io, [&]() {
        for (size_t k = 0; k < outputs.size(); ++k) {
          if constexpr (LaneWholeSpace<Lane>::value) {
            io.write(static_cast<int>(k), {}, outputs[k]);
          } else {
            io.write(static_cast<int>(k), row_dispatch::coordinatesOf(targets.at(k).shape, io.row(), 'c', io),
                     outputs[k]);
          }
        }
      }, epilogue);
    }
    restoreTypes();
  }

 private:
  Lane& lane_;
  const KernelLane<Lane>& tables_;
  const RowDispatch& dispatch_;
  const KernelStage& stage_;
  const RandomFamilyPlan& plan_;
  DispatchIO<Lane>* io_;
  const kernel_templates::Emitter<Lane> emitter_;
  RouteVerdict refusal_;
  std::vector<int> streams_;
  Value state_[4] = {};
  std::optional<RandomRelativeDrawProgram> nativeDraw_;
  std::optional<RandomRelativeDrawProgram> floatDraw_;
  std::vector<RandomExprAsk>* asks_ = nullptr;
  DataType boundCompute_ = DataType::UNKNOWN;
  DataType boundStorage_ = DataType::UNKNOWN;
  // The shape the program declares its values in (Emitter::mapAll, take): the output's, except in a permutation stage
  // over a space of its own (randomPermutationStageSpace) and in the loop of one level of a whole-space permutation,
  // whose values are those of the level's units.
  std::vector<LongType> domain_;

  static constexpr bool admitting() { return !Emitting; }

  void refuse(const RouteVerdict& why) {
    if constexpr (Emitting) {
      const std::string message = "RowDispatch: random generation of " + row_dispatch::memberName(dispatch_) +
                                  " reached emission unadmitted: " + why.text();
      THROW_EXCEPTION(message.c_str());
    }
    if (refusal_.empty()) refusal_ = why;
  }

  // The lane's resting binding again, once the program's own region bindings are done.
  void restoreTypes() {
    const RouteVerdict restore = bindLaneTypes(lane_, dispatchLaneTypes(dispatch_, stage_));
    if (!restore.empty()) refuse(restore);
  }

  void token(TensorOp op) {
    if (!admitting() || !refusal_.empty()) return;
    const RouteVerdict why = kernel_templates::requireTokens(tables_.tensors, {op});
    if (!why.empty()) refuse(why);
  }

  void bind(DataType compute, DataType storage) {
    boundCompute_ = compute;
    boundStorage_ = storage;
    if (admitting() && refusal_.empty()) {
      const DeviceProfile& device = row_dispatch::admissionDevice(dispatch_);
      const bool computes = device.computesIn(compute) &&
                            !((compute == DataType::INT64 || compute == DataType::UINT64) &&
                              !device.hasOrLegalizes(DeviceCapability::INT64));
      // A hardware limit: on a lane that supplies uncomputable precision the
      // slot runs as a native region (suppliedTokenOf reads this sentinel).
      if (!computes && tables_.exprs.suppliesUncomputablePrecision())
        refuse(admissionSuppliesComputeType(tables_.exprs.laneName(), compute));
      else if (!device.computesIn(compute))
        refuse("device " + device.deviceId + " does not compute in " + DataTypeUtils::asString(compute));
      else if (!computes)
        refuse("device " + device.deviceId + " has no 64-bit integer arithmetic for " +
               DataTypeUtils::asString(compute) + " random indices");
    }
    const RouteVerdict why = bindLaneTypes(lane_, randomFamilyRegionTypes(dispatch_, stage_, compute, storage));
    if (!why.empty()) refuse(why);
  }

  // ── tokens, in the bound type ──
  std::vector<LongType> presented() const {
    if constexpr (LaneWholeSpace<Lane>::value) return domain_;
    else return {};
  }
  Value fill(double constant) {
    token(TensorOp::FILL);
    if (admitting()) return Value{};
    return emitter_.fill(presented(), constant);
  }
  Value broadcast(const Value& value) {
    token(TensorOp::BROADCAST);
    if (admitting()) return value;
    return emitter_.broadcast(value, domain_);
  }
  Value select(const Value& mask, const Value& a, const Value& b) {
    token(TensorOp::SELECT);
    if (admitting()) return a;
    return emitter_.select(mask, a, b);
  }
  Value widen(const Value& value, DataType storage) {
    token(TensorOp::WIDEN);
    if (admitting()) return value;
    return emitter_.widen(value, storage);
  }
  Value narrow(const Value& value, DataType to, DataType from = DataType::UNKNOWN) {
    token(TensorOp::NARROW);
    if (admitting()) return value;
    return emitter_.narrow(value, to, from);
  }
  std::vector<Value> mapAll(const ExprGraph& graph, const std::vector<Value>& inputs, std::vector<uint8_t>& boolean) {
    if (admitting()) {
      const auto outputs = static_cast<size_t>(graph.outputCount());
      boolean.assign(outputs, 0);
      const ExprWalkPlan walk = planExprWalk(graph);
      if (!walk.ok()) {
        refuse(walk.error);
        return std::vector<Value>(outputs);
      }
      for (size_t k = 0; k < outputs; ++k)
        boolean[k] = walk.booleanValue[static_cast<size_t>(graph.outputIndex(static_cast<int32_t>(k)))];
      if (asks_ != nullptr) {
        RandomExprAsk ask;
        ask.graph = graph;
        ask.inputs = static_cast<int>(inputs.size());
        ask.predicate = outputs > 0 && boolean[0] != 0;
        ask.compute = boundCompute_;
        ask.storage = boundStorage_;
        asks_->push_back(std::move(ask));
      }
      if (refusal_.empty()) {
        const RouteVerdict why = kernel_templates::admitGraph(lane_, tables_.exprs, graph,
                                                             static_cast<int>(inputs.size()), boolean[0] != 0);
        if (!why.empty()) refuse(why);
      }
      return std::vector<Value>(outputs);
    }
    return emitter_.mapAll(graph, inputs, domain_, boolean);
  }
  std::vector<Value> mapAll(const ExprGraph& graph, const std::vector<Value>& inputs) {
    std::vector<uint8_t> boolean;
    return mapAll(graph, inputs, boolean);
  }
  Value map(RandomFamilyGraph graph, const std::vector<Value>& inputs) {
    return mapAll(randomFamilyGraph(graph), inputs).at(0);
  }
  std::vector<Value> loop(LongType rounds, std::vector<Value> carried,
                          const std::function<std::vector<Value>(const std::vector<Value>&)>& body) {
    token(TensorOp::LOOP);
    if (admitting()) {
      body(carried);
      return carried;
    }
    return emitter_.loop(rounds, std::move(carried),
                         [&](const std::vector<Value>& state, const Value&) { return body(state); });
  }

  // static_cast<to>(value) of a value held in type `from`; `to` stays bound.
  // NARROW ends in storage `to`; the walk keeps computing on the result in the
  // newly bound `to`, and a storage value enters compute only through WIDEN
  // (identity where a lane holds both in one representation; onto the
  // integral carrier where a lane computes integers on one, as OpenVINO does).
  Value convert(const Value& value, DataType from, DataType to) {
    if (from == to) return value;
    bind(from, from);
    const Value stored = narrow(value, to, from);
    bind(to, to);
    return widen(stored, to);
  }
  // The store of a drawn value: the one conversion from the draw's type into
  // the output storage (native converts its draw buffer once, on store).
  Value store(const Value& drawn) {
    bind(plan_.compute, plan_.storage);
    return narrow(drawn, plan_.storage);
  }

  // ── positions and operand reads ──
  // The invocation's flat position in a stage whose positions form `shape` (the output's for a stage over its
  // elements; a stage over units or rows declares its own space).
  Value positionOver(const std::vector<LongType>& shape) {
    bind(plan_.index, plan_.index);
    token(TensorOp::OFFSET);
    const std::vector<LongType> scales = kernelspec::denseOffsetScales(shape);
    admitOffset(shape, scales, 0);
    if (admitting()) return Value{};
    return emitter_.offset(shape, scales, 0);
  }
  Value position() { return positionOver(plan_.shape); }
  // A position-INDEPENDENT absolute index `at` -- unlike position() (every
  // caller's own per-row offset), every fixedPosition() caller (loadState's
  // 4 generator-state words, a scalar tensor operand, a fixed noise
  // dimension) reads the SAME element `at` of its target for every output
  // row. Routing this through emitter_.offset({}, {}, at) is wrong: OFFSET's
  // shared OFFSET/kspecReadPosition contract treats an empty shape/scales
  // pair as "no varying axes, fold away to the index operand itself"
  // (kernelExprPosition's atIndex fast path: scales.size() == space.size()
  // == 0 is trivially true), so every lane's OFFSET implementation returns
  // the CURRENT row's position plus `at`, not `at` alone -- e.g. loadState's
  // 4-word generator state buffer is read at (position + word) mod 4 instead
  // of word, rotating which physical word lands in which of root0/root1/
  // node0/node1 for every row whose position is not a multiple of 4, feeding
  // Philox a scrambled key/counter for every such row (bit-exact only at
  // position 0, 4, 8, ...; silently a different, still-deterministic stream
  // everywhere else). fill() is the primitive that already ignores the
  // current position (a plain constant, broadcast to the lane's own
  // whole-row/scalar-row shape), so it is the correct carrier for an
  // absolute index.
  Value fixedPosition(LongType at) {
    bind(plan_.index, plan_.index);
    token(TensorOp::FILL);
    if (admitting()) return Value{};
    return emitter_.fill({}, static_cast<double>(at));
  }
  // The OFFSET's central admission (kernel_templates::admitOffset) in the
  // index type bound for it, so Emitter::offset's span check is unreachable.
  void admitOffset(const std::vector<LongType>& shape, const std::vector<LongType>& scales, LongType bound) {
    if (!admitting()) return;
    if (asks_ != nullptr) {
      RandomExprAsk ask;
      ask.offset = true;
      ask.shape = shape;
      ask.scales = scales;
      ask.bound = bound;
      ask.compute = boundCompute_;
      ask.storage = boundStorage_;
      asks_->push_back(std::move(ask));
    }
    if (!refusal_.empty()) return;
    const RouteVerdict why = kernel_templates::admitOffset(lane_, tables_, shape, scales, bound, plan_.index);
    if (!why.empty()) refuse(why);
  }
  const SlotOperand& operandOf(int input) const {
    const size_t tensors = dispatch_.slot.inputs.size();
    const auto at = static_cast<size_t>(input);
    return at < tensors ? dispatch_.slot.inputs.at(at) : dispatch_.runtimeState.at(at - tensors);
  }
  void bindStream(int input) {
    for (int bound : streams_)
      if (bound == input) return;
    streams_.push_back(input);
    DispatchIO<Lane>* pio = io_;
    const std::vector<LongType> shape = operandOf(input).shape;
    lane_.bindStream(input, [pio, input, shape](Index at, char order) -> Value {
      if constexpr (LaneWholeSpace<Lane>::value) return pio->read(input, {});
      else return pio->read(input, row_dispatch::coordinatesOf(shape, at, order, *pio));
    });
  }
  // Input `input`'s element at `at` (a position in plan.index), converted to
  // `compute` from its own storage; `scalar` spreads one element over the output.
  Value load(int input, const Value& at, bool scalar, DataType compute, DataType storage) {
    const SlotOperand& operand = operandOf(input);
    bind(plan_.index, plan_.index);
    token(TensorOp::TAKE);
    if (admitting() && refusal_.empty() &&
        !tables_.tensors.coversType(TensorOp::TAKE, operand.type, operand.quantFormat))
      refuse(std::string(tables_.tensors.laneName()) + " TAKE does not translate input " + std::to_string(input) +
             "'s storage " + DataTypeUtils::asString(operand.type));
    Value raw{};
    if constexpr (Emitting) {
      bindStream(input);
      raw = emitter_.take(input, at, scalar ? std::vector<LongType>{} : domain_, operand.type);
    }
    bind(compute, storage);
    const Value value = widen(raw, operand.type);
    return scalar ? broadcast(value) : value;
  }
  // Input `input`'s element at `at` as its storage bits, the integer `bits` of the storage's width, widened into
  // `compute` (a zero-extension for an unsigned `bits` narrower than it): a TAKE of storage bits (Emitter::takeBits,
  // admitTakeBits), never a value conversion.
  Value loadBits(int input, const Value& at, bool scalar, DataType bits, DataType compute) {
    const SlotOperand& operand = operandOf(input);
    bind(plan_.index, plan_.index);
    token(TensorOp::TAKE);
    if (admitting() && refusal_.empty()) {
      if (!tables_.tensors.coversType(TensorOp::TAKE, operand.type, operand.quantFormat)) {
        refuse(std::string(tables_.tensors.laneName()) + " TAKE does not translate input " + std::to_string(input) +
               "'s storage " + DataTypeUtils::asString(operand.type));
      } else {
        const RouteVerdict why = kernel_templates::admitTakeBits(tables_.tensors, operand.type, bits);
        if (!why.empty()) refuse(why);
      }
    }
    Value raw{};
    if constexpr (Emitting) {
      bindStream(input);
      raw = emitter_.takeBits(input, at, scalar ? std::vector<LongType>{} : domain_, operand.type, bits);
    }
    bind(compute, bits);
    const Value value = widen(raw, bits);
    return scalar ? broadcast(value) : value;
  }

  // ── the draw ──
  void loadState() {
    for (int word = 0; word < 4; ++word)
      state_[word] = load(plan_.stateInput, fixedPosition(word), true, DataType::UINT32, DataType::UINT32);
  }
  const RandomRelativeDrawProgram& drawProgram(DataType compute, bool floatDraw) {
    std::optional<RandomRelativeDrawProgram>& program = floatDraw ? floatDraw_ : nativeDraw_;
    if (!program.has_value() || program->resultType != compute) program = relativeRandomDrawProgram(compute, floatDraw);
    return *program;
  }
  // The counter, node and root words of a draw at the counter `counter` (in plan.index), in the draw
  // program's input order.
  std::vector<Value> drawInputs(const Value& counter) {
    Value low, high;
    if (plan_.index == DataType::INT64) {
      bind(DataType::INT64, DataType::INT64);
      const std::vector<Value> words = mapAll(randomFamilyGraph(RandomFamilyGraph::COUNTER_WORDS), {counter});
      low = convert(words.at(0), DataType::INT64, DataType::UINT32);
      high = convert(words.at(1), DataType::INT64, DataType::UINT32);
    } else {
      low = convert(counter, plan_.index, DataType::UINT32);
      high = fill(0.0);
    }
    // Counter, node, root: the draw program's input order; the operand holds root then node.
    return std::vector<Value>{low, high, state_[2], state_[3], state_[0], state_[1]};
  }
  // relativeT at the counter `counter` (in plan.index), in program.resultType.
  Value draw(const Value& counter, const RandomRelativeDrawProgram& program) {
    return emitRandomRelativeDraw(
        program, drawInputs(counter),
        [this](const ExprGraph& graph, DataType compute, DataType storage, const std::vector<Value>& inputs) {
          bind(compute, storage);
          return mapAll(graph, inputs);
        },
        [this](const Value& value, DataType from, DataType to) { return convert(value, from, to); });
  }
  // The UINT32 words program.words computes at the counter `counter`, before any bridge into a float.
  std::vector<Value> drawWords(const Value& counter, const RandomRelativeDrawProgram& program) {
    return emitRandomDrawWords(
        program, drawInputs(counter),
        [this](const ExprGraph& graph, DataType compute, DataType storage, const std::vector<Value>& inputs) {
          bind(compute, storage);
          return mapAll(graph, inputs);
        });
  }

  // The counter, node and root words of a draw at the output's own flat C-order position
  // (ExprOp::POSITION_WORD 0 and 1 in UINT32), avoiding 64-bit OFFSET and COUNTER_WORDS past 2^31 elements.
  std::vector<Value> drawInputsAtOwnPosition() {
    bind(DataType::UINT32, DataType::UINT32);
    const std::vector<Value> words = mapAll(randomFamilyGraph(RandomFamilyGraph::OWN_POSITION_WORDS), {});
    return std::vector<Value>{words.at(0), words.at(1), state_[2], state_[3], state_[0], state_[1]};
  }
  Value drawAtOwnPosition(const RandomRelativeDrawProgram& program) {
    return emitRandomRelativeDraw(
        program, drawInputsAtOwnPosition(),
        [this](const ExprGraph& graph, DataType compute, DataType storage, const std::vector<Value>& inputs) {
          bind(compute, storage);
          return mapAll(graph, inputs);
        },
        [this](const Value& value, DataType from, DataType to) { return convert(value, from, to); });
  }
  std::vector<Value> drawWordsAtOwnPosition(const RandomRelativeDrawProgram& program) {
    return emitRandomDrawWords(
        program, drawInputsAtOwnPosition(),
        [this](const ExprGraph& graph, DataType compute, DataType storage, const std::vector<Value>& inputs) {
          bind(compute, storage);
          return mapAll(graph, inputs);
        });
  }

  // ── BERNOULLI_WORDS ──
  // randomBernoulliWordsProgram's integer trial on the DOUBLE draw's two words; its 0 / 1 converts to
  // plan.compute (FLOAT32) and the store converts it once into the storage. No DOUBLE arithmetic runs.
  Value bernoulliWordsProgram() {
    const RandomBernoulliWordsProgram& program = plan_.bernoulliWords;
    loadState();
    const std::vector<Value> words = plan_.index == DataType::INT64
                                         ? drawWordsAtOwnPosition(drawProgram(DataType::DOUBLE, false))
                                         : drawWords(position(), drawProgram(DataType::DOUBLE, false));
    const std::vector<Value> threshold = bernoulliThreshold(program);
    bind(DataType::UINT32, DataType::UINT32);
    const Value trial =
        mapAll(program.body, std::vector<Value>{words.at(0), words.at(1), threshold.at(0), threshold.at(1)}).at(0);
    return store(convert(trial, DataType::UINT32, plan_.compute));
  }
  // The trial's (thresholdHigh, thresholdLow) words: a tArg's constants from the host, or a scalar p tensor's computed
  // in-kernel by program.threshold (randomBernoulliWordsTensorProgram). A floating p is a TAKE of its storage bits, an
  // integer / BOOL p a load of its value. An INT64 hold enters as two words -- its high word through HIGH_WORD_64, its
  // low word through INT64's own wrap into UINT32 (boundWords' pattern) -- and a UINT32 hold as one.
  std::vector<Value> bernoulliThreshold(const RandomBernoulliWordsProgram& program) {
    if (program.input < 0) {
      bind(DataType::UINT32, DataType::UINT32);
      return {fill(static_cast<double>(program.thresholdHigh)), fill(static_cast<double>(program.thresholdLow))};
    }
    const Value at = fixedPosition(0);
    const Value held = program.bits != DataType::UNKNOWN
                           ? loadBits(program.input, at, true, program.bits, program.wordsCompute)
                           : load(program.input, at, true, program.wordsCompute, operandOf(program.input).type);
    std::vector<Value> words{held};
    if (program.wordsCompute == DataType::INT64) {
      bind(DataType::INT64, DataType::INT64);
      const Value high = mapAll(program.high, std::vector<Value>{held}).at(0);
      words = {convert(held, DataType::INT64, DataType::UINT32), convert(high, DataType::INT64, DataType::UINT32)};
    }
    bind(DataType::UINT32, DataType::UINT32);
    return mapAll(program.threshold, words);
  }

  // ── MAP ──
  Value mapProgram() {
    if (plan_.draws) loadState();
    bool needsPosition = plan_.index != DataType::INT64;
    if (!needsPosition) {
      for (const RandomGenerationMapInput& input : plan_.map.inputs)
        if (input.source == RandomGenerationMapInput::Source::TENSOR && !input.scalar) needsPosition = true;
    }
    const Value at = needsPosition ? position() : Value{};
    std::vector<Value> inputs;
    for (const RandomGenerationMapInput& input : plan_.map.inputs) {
      switch (input.source) {
        case RandomGenerationMapInput::Source::DRAW:
          inputs.push_back(plan_.index == DataType::INT64 ? drawAtOwnPosition(drawProgram(plan_.compute, false))
                                                          : draw(at, drawProgram(plan_.compute, false)));
          break;
        case RandomGenerationMapInput::Source::ARGUMENT:
          bind(plan_.compute, plan_.drawStorage);
          inputs.push_back(fill(plan_.arguments.at(static_cast<size_t>(input.ordinal))));
          break;
        case RandomGenerationMapInput::Source::TENSOR:
          inputs.push_back(load(input.ordinal, input.scalar ? fixedPosition(0) : at, input.scalar, plan_.compute,
                                plan_.storage));
          break;
        case RandomGenerationMapInput::Source::CONSTANT:
          bind(plan_.compute, plan_.drawStorage);
          inputs.push_back(fill(input.constant));
          break;
      }
    }
    bind(plan_.compute, plan_.drawStorage);
    return store(mapAll(plan_.map.body, inputs).at(0));
  }

  // ── INTEGER_UNIFORM ──
  Value bound(const RandomFamilyBound& bound) {
    if (bound.input >= 0) return load(bound.input, fixedPosition(0), true, plan_.storage, plan_.storage);
    bind(plan_.storage, plan_.storage);
    return fill(static_cast<double>(bound.bits));
  }
  // ── INTEGER_UNIFORM over 64-bit storage ──
  // A bound's (low, high) UINT32 words: a constant's from the host; a tensor's high word through HIGH_WORD_64 and its
  // low word through the storage's own wrap into UINT32.
  std::vector<Value> boundWords(const RandomFamilyBound& bound) {
    if (bound.input < 0) {
      bind(DataType::UINT32, DataType::UINT32);
      const auto bits = static_cast<uint64_t>(bound.bits);
      return {fill(static_cast<double>(bits & 0xFFFFFFFFull)), fill(static_cast<double>(bits >> 32))};
    }
    const Value value = load(bound.input, fixedPosition(0), true, plan_.storage, plan_.storage);
    bind(plan_.storage, plan_.storage);
    const Value high = mapAll(plan_.wideInteger.high, std::vector<Value>{value}).at(0);
    return {convert(value, plan_.storage, DataType::UINT32), convert(high, plan_.storage, DataType::UINT32)};
  }
  // wideIntegerRandomUniformProgram on the DOUBLE draw's words and the bounds' words, then the two result words
  // joined into the storage (WORDS_TO_64). No DOUBLE and no 64-bit arithmetic runs.
  Value wideIntegerProgram() {
    const WideIntegerRandomUniformProgram& program = plan_.wideInteger;
    loadState();
    const std::vector<Value> draw = plan_.index == DataType::INT64
                                        ? drawWordsAtOwnPosition(drawProgram(DataType::DOUBLE, false))
                                        : drawWords(position(), drawProgram(DataType::DOUBLE, false));
    const std::vector<Value> low = boundWords(plan_.low);
    const std::vector<Value> high = boundWords(plan_.high);
    bind(DataType::UINT32, DataType::UINT32);
    const std::vector<Value> words = mapAll(
        program.words, std::vector<Value>{draw.at(0), draw.at(1), low.at(0), low.at(1), high.at(0), high.at(1)});
    const Value lowWord = convert(words.at(0), DataType::UINT32, plan_.storage);
    const Value highWord = convert(words.at(1), DataType::UINT32, plan_.storage);
    bind(plan_.storage, plan_.storage);
    const Value value = mapAll(program.join, std::vector<Value>{lowWord, highWord}).at(0);
    return narrow(value, plan_.storage);
  }
  Value integerProgram() {
    if (plan_.wideInteger.storage != DataType::UNKNOWN) return wideIntegerProgram();
    loadState();
    const Value unit = plan_.index == DataType::INT64
                           ? drawAtOwnPosition(drawProgram(plan_.integer.compute, false))
                           : draw(position(), drawProgram(plan_.integer.compute, false));
    const Value low = bound(plan_.low);
    const Value high = bound(plan_.high);
    const Value value = emitIntegerRandomUniform(
        plan_.integer, unit, low, high,
        [this](const ExprGraph& graph, DataType compute, DataType storage, const std::vector<Value>& inputs) {
          bind(compute, storage);
          return mapAll(graph, inputs);
        },
        [this](const Value& v, DataType from, DataType to) { return convert(v, from, to); });
    bind(plan_.storage, plan_.storage);
    return narrow(value, plan_.storage);
  }

  // ── DROPOUT ──
  std::vector<Value> dropoutProgram() {
    const DropoutFamilyProgram& program = dispatch_.dropout;
    loadState();
    const Value at = position();
    Value counter = at;
    if (program.noiseInput >= 0) {
      const std::vector<LongType>& shape = dispatch_.slot.inputs.at(0).shape;
      counter = emitDropoutNoiseIndex(
          at, std::vector<int64_t>(shape.begin(), shape.end()), plan_.noiseRank,
          [&](int dim) {
            return load(program.noiseInput, fixedPosition(dim), true, DataType::INT64, DataType::INT64);
          },
          [&](int64_t extent) {
            bind(DataType::INT64, DataType::INT64);
            return fill(static_cast<double>(extent));
          },
          [this](const ExprGraph& graph, DataType compute, DataType storage, const std::vector<Value>& inputs) {
            bind(compute, storage);
            return mapAll(graph, inputs);
          });
    }
    const Value keepDraw =
        convert(draw(counter, drawProgram(DataType::FLOAT32, true)), DataType::FLOAT32, plan_.compute);
    const Value x = load(0, at, false, plan_.compute, plan_.storage);
    bind(plan_.compute, plan_.storage);
    const std::vector<Value> values = mapAll(program.body, {keepDraw, x});
    // program.body is built once in describeDropoutFamilyProgram with exactly
    // (writesMask ? 2 : 1) outputs (RandomGenerationContract.cpp's g.setRoot +
    // the conditional g.addOutput), and dispatch_.slot.outputs is sized from
    // the same row's real output arity (RowDispatchDescribe.cpp's describeSlot,
    // one push per slot.wiring.numOutputs). Both are therefore expected to
    // agree with each other here; fail closed with a precise diagnostic
    // instead of letting values.at(1)/outputs.at(1) throw an opaque
    // vector::_M_range_check when they do not -- the same once-up-front-size,
    // hard-throw-on-mismatch discipline beginKernel's kernelOutputs sizing
    // (MlxKernelExprLane.cpp) and emitRandomRelativeDraw's own word/result
    // arity checks (RandomGenerationContract.h) already use.
    const size_t expectedOutputs = program.writesMask ? 2 : 1;
    if (values.size() != expectedOutputs || dispatch_.slot.outputs.size() < expectedOutputs) {
      const std::string message = "dropout emitted " + std::to_string(values.size()) +
                                  " value(s) for a " + std::to_string(expectedOutputs) +
                                  "-output row (" + std::to_string(dispatch_.slot.outputs.size()) +
                                  " slot output(s) bound)";
      THROW_EXCEPTION(message.c_str());
    }
    std::vector<Value> outputs{narrow(values[0], dispatch_.slot.outputs[0].type)};
    if (program.writesMask) outputs.push_back(narrow(values[1], dispatch_.slot.outputs[1].type));
    return outputs;
  }

  // ── BIAS_SUM ──
  Value biasSumProgram() {
    const StochasticBiasSumProgram& program = dispatch_.stochasticBiasSum;
    if (program.applyDropout) loadState();
    const Value at = position();
    bind(plan_.index, plan_.index);
    const Value features = fill(static_cast<double>(plan_.features));
    const Value biasAt = map(RandomFamilyGraph::REMAINDER, {at, features});
    Value keepDraw;
    if (program.applyDropout) {
      keepDraw = convert(draw(at, drawProgram(DataType::FLOAT32, true)), DataType::FLOAT32, plan_.compute);
    } else {
      bind(plan_.compute, plan_.drawStorage);
      keepDraw = fill(0.0);
    }
    // x, bias and residual share native's T (drawStorage, biasSumPlan); the
    // sum rounds to T, then converts into the output's storage at the store.
    const Value x = load(0, at, false, plan_.compute, plan_.drawStorage);
    const Value bias = load(1, biasAt, false, plan_.compute, plan_.drawStorage);
    const Value residual = load(2, at, false, plan_.compute, plan_.drawStorage);
    bind(plan_.compute, plan_.drawStorage);
    const Value staged = narrow(mapAll(program.body, {keepDraw, x, bias, residual}).at(0), plan_.drawStorage);
    return plan_.drawStorage == plan_.storage ? staged : narrow(staged, plan_.storage, plan_.drawStorage);
  }

  // ── SCHEDULE ──
  DataType typeOf(Kind kind) const {
    switch (kind) {
      case Kind::INDEX: return plan_.index;
      case Kind::COUNT: return DataType::INT32;
      case Kind::COMPUTE:
      case Kind::PREDICATE: return plan_.compute;
      // A carried value holds the central compute-type rule's type over its
      // storage (ADR-0154 addendum): HALF/BFLOAT16 widen exactly to FLOAT32 and
      // NARROW back at the store; every other storage is itself.
      case Kind::VALUE: return floatAccumulatorOf(plan_.storage, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
    }
    return plan_.compute;
  }
  // COMPUTE / PREDICATE are the draw's own values, held in drawStorage; a
  // VALUE is a tensor element, held in the storage it was loaded from.
  void bindKind(Kind kind) {
    const DataType type = typeOf(kind);
    if (kind == Kind::COMPUTE || kind == Kind::PREDICATE) bind(type, plan_.drawStorage);
    else bind(type, kind == Kind::VALUE ? plan_.storage : type);
  }
  // `value` in kind `kind`'s type.
  Value as(const Typed& value, Kind kind) {
    if (value.kind == Kind::COUNT && (kind == Kind::COMPUTE || kind == Kind::PREDICATE)) return countToCompute(value.value);
    return convert(value.value, typeOf(value.kind), typeOf(kind));
  }
  // Native converts a completed count to the type it draws in exactly once.
  Value countToCompute(const Value& count) {
    if (plan_.drawStorage == plan_.compute) return convert(count, DataType::INT32, plan_.compute);
    bind(DataType::INT32, DataType::INT32);
    const Value stored = narrow(count, plan_.drawStorage, DataType::INT32);
    bind(plan_.compute, plan_.drawStorage);
    return widen(stored, plan_.drawStorage);
  }
  Value mask(const Typed& predicate) {
    const Value numeric = as(predicate, Kind::PREDICATE);
    bindKind(Kind::PREDICATE);
    return map(RandomFamilyGraph::NONZERO, {numeric});
  }
  Value predicateOf(const Value& boolean) {
    bindKind(Kind::PREDICATE);
    const Value one = fill(1.0);
    const Value zero = fill(0.0);
    return select(boolean, one, zero);
  }
  static RandomFamilyGraph arithmeticOf(RandomScheduleOp op) {
    switch (op) {
      case RandomScheduleOp::ADD: return RandomFamilyGraph::ADD;
      case RandomScheduleOp::SUBTRACT: return RandomFamilyGraph::SUBTRACT;
      case RandomScheduleOp::MULTIPLY: return RandomFamilyGraph::MULTIPLY;
      case RandomScheduleOp::DIVIDE: return RandomFamilyGraph::DIVIDE;
      default: return RandomFamilyGraph::REMAINDER;
    }
  }

  std::vector<Typed> primitive(const RandomScheduleInstruction& instruction, const std::vector<Typed>& inputs) {
    using Op = RandomScheduleOp;
    std::vector<Kind> inputKinds;
    for (const Typed& input : inputs) inputKinds.push_back(input.kind);
    const std::vector<Kind> kinds = randomScheduleOutputKinds(instruction, inputKinds);
    switch (instruction.op) {
      case Op::CONSTANT: {
        bindKind(instruction.type);
        double constant = instruction.constant;
        if (instruction.type == Kind::PREDICATE) constant = instruction.integer != 0 ? 1.0 : 0.0;
        else if (instruction.type != Kind::COMPUTE) constant = static_cast<double>(instruction.integer);
        return {Typed{fill(constant), kinds.at(0)}};
      }
      case Op::POSITION: return {Typed{position(), kinds.at(0)}};
      case Op::ARGUMENT:
        bindKind(Kind::COMPUTE);
        return {Typed{fill(plan_.arguments.at(static_cast<size_t>(instruction.ordinal))), kinds.at(0)}};
      case Op::LOAD: {
        const Value at = as(inputs.at(0), Kind::INDEX);
        const Kind kind = kinds.at(0);
        // VALUE loads in its own kind's type (typeOf: the storage, widened
        // exactly under the central compute-type rule), never the
        // always-floating plan_.compute; every other kind keeps the original
        // compute binding unchanged.
        const DataType compute = kind == Kind::VALUE ? typeOf(Kind::VALUE) : plan_.compute;
        return {Typed{load(instruction.ordinal, at, false, compute, plan_.storage), kind}};
      }
      case Op::DRAW: {
        const Value counter = as(inputs.at(0), Kind::INDEX);
        return {Typed{draw(counter, drawProgram(plan_.compute, instruction.floatDraw)), kinds.at(0)}};
      }
      case Op::EXPRESSION: {
        std::vector<Value> values;
        for (const Typed& input : inputs) values.push_back(as(input, Kind::COMPUTE));
        bindKind(Kind::COMPUTE);
        const std::vector<Value> results = mapAll(instruction.expression, values);
        std::vector<Typed> typed;
        for (size_t k = 0; k < results.size(); ++k)
          typed.push_back(Typed{kinds.at(k) == Kind::PREDICATE ? predicateOf(results[k]) : results[k], kinds.at(k)});
        return typed;
      }
      case Op::ADD:
      case Op::SUBTRACT:
      case Op::MULTIPLY:
      case Op::DIVIDE:
      case Op::REMAINDER: {
        const Kind kind = kinds.at(0);
        if (instruction.op == Op::REMAINDER && (kind == Kind::COMPUTE || kind == Kind::PREDICATE))
          refuse("a random schedule REMAINDER is defined over integral values only");
        const Value a = as(inputs.at(0), kind);
        const Value b = as(inputs.at(1), kind);
        bindKind(kind);
        return {Typed{map(arithmeticOf(instruction.op), {a, b}), kind}};
      }
      case Op::LESS: {
        const Kind kind = inputs.at(0).kind;
        const Value a = as(inputs.at(0), kind);
        const Value b = as(inputs.at(1), kind);
        bindKind(kind);
        return {Typed{predicateOf(map(RandomFamilyGraph::LESS, {a, b})), kinds.at(0)}};
      }
      case Op::SELECT: {
        const Value condition = mask(inputs.at(0));
        const Value a = as(inputs.at(1), kinds.at(0));
        const Value b = as(inputs.at(2), kinds.at(0));
        // mask() left the bind state at (plan_.compute, plan_.drawStorage); the
        // as() calls above only rebind when an actual conversion happens, so
        // a same-kind pair (e.g. VALUE/VALUE) would otherwise emit select()
        // under mask()'s stale binding. Rebind explicitly to the output kind.
        bindKind(kinds.at(0));
        return {Typed{select(condition, a, b), kinds.at(0)}};
      }
      case Op::AND: {
        const Value a = as(inputs.at(0), Kind::PREDICATE);
        const Value b = as(inputs.at(1), Kind::PREDICATE);
        bindKind(Kind::PREDICATE);
        return {Typed{map(RandomFamilyGraph::MULTIPLY, {a, b}), kinds.at(0)}};
      }
      case Op::NOT: {
        const Value a = as(inputs.at(0), Kind::PREDICATE);
        bindKind(Kind::PREDICATE);
        return {Typed{map(RandomFamilyGraph::COMPLEMENT, {a}), kinds.at(0)}};
      }
      case Op::TO_COMPUTE: return {Typed{as(inputs.at(0), Kind::COMPUTE), kinds.at(0)}};
      case Op::TO_COUNT: return {Typed{as(inputs.at(0), Kind::COUNT), kinds.at(0)}};
      case Op::REPEAT: break;
    }
    refuse("a random schedule REPEAT reached the primitive table");
    return std::vector<Typed>(kinds.size());
  }

  // `limit - first` rounds of `body`; the last carried value is the active
  // predicate, and an inactive position keeps every carried value.
  std::vector<Typed> repeat(int64_t first, int64_t limit, const std::vector<Typed>& initial,
                            const typename RandomGenerationScheduleLane<Typed>::Body& body) {
    if (limit <= first || initial.empty()) return initial;
    std::vector<Kind> kinds;
    std::vector<Value> carried;
    for (const Typed& value : initial) {
      kinds.push_back(value.kind);
      carried.push_back(value.value);
    }
    bindKind(Kind::INDEX);
    carried.push_back(fill(static_cast<double>(first)));
    const std::vector<Value> results = loop(limit - first, carried, [&](const std::vector<Value>& state) {
      std::vector<Typed> typed;
      for (size_t i = 0; i < kinds.size(); ++i) typed.push_back(Typed{state.at(i), kinds[i]});
      const std::vector<Typed> yields = body(Typed{state.back(), Kind::INDEX}, typed);
      if (yields.size() != kinds.size()) refuse("a random schedule REPEAT yields a different carry count");
      const Value active = mask(typed.back());
      std::vector<Value> next;
      for (size_t i = 0; i < kinds.size() && i < yields.size(); ++i) {
        // Explicit rebind per slot: as() only rebinds on an actual
        // conversion, so a same-kind carry (e.g. VALUE) would otherwise
        // reuse mask()'s leftover (plan_.compute, plan_.drawStorage) binding.
        bindKind(kinds[i]);
        next.push_back(select(active, as(yields[i], kinds[i]), state.at(i)));
      }
      while (next.size() < kinds.size()) next.push_back(state.at(next.size()));
      bindKind(Kind::INDEX);
      const Value one = fill(1.0);
      next.push_back(map(RandomFamilyGraph::ADD, {state.back(), one}));
      return next;
    });
    std::vector<Typed> outputs;
    for (size_t i = 0; i < kinds.size(); ++i) outputs.push_back(Typed{results.at(i), kinds[i]});
    return outputs;
  }

  Value scheduleProgram() {
    if (plan_.draws) loadState();
    RandomGenerationScheduleLane<Typed> lane;
    lane.primitive = [this](const RandomScheduleInstruction& instruction, const std::vector<Typed>& inputs) {
      return primitive(instruction, inputs);
    };
    lane.repeat = [this](int64_t first, int64_t limit, const std::vector<Typed>& initial,
                         const typename RandomGenerationScheduleLane<Typed>::Body& body) {
      return repeat(first, limit, initial, body);
    };
    const Typed result = emitRandomGenerationSchedule(plan_.schedule, lane);
    if (result.kind == Kind::VALUE) {
      // CHOICE's chosen source element, held in VALUE's own type -- never
      // converted through COMPUTE (the floating round-trip this kind exists
      // to avoid). Where that type is the storage the value is the exact copy
      // and is stored as is; over HALF/BFLOAT16 it is the exact FLOAT32 widening
      // and NARROWs back to the storage it was loaded from.
      bindKind(Kind::VALUE);
      const DataType held = typeOf(Kind::VALUE);
      if (held == plan_.storage) return result.value;
      return narrow(result.value, plan_.storage, held);
    }
    return store(as(result, Kind::COMPUTE));
  }

  // ── PERMUTATION ──
  //
  // One stage of the permutation program (randomPermutationStages). The stage's part names its phase and loop
  // slice, and PermutationTemplates.h's shared programs run over this walk as their lane (PermutationWalkLane):
  // one INT64 Value per invocation, the row permutation in stage scratch at calculated slots, the swap under a
  // per-lane predicate, the rounds as a bounded LOOP.

  // The stage-local ordinal of plan scratch `global` among the scratch this stage binds (-1: it binds none).
  int localScratch(int global) const {
    for (size_t i = 0; i < stage_.scratch.size(); ++i)
      if (stage_.scratch[i] == global) return static_cast<int>(i);
    return -1;
  }

  void bindIndex() { bind(plan_.index, plan_.index); }

  // The 0 / 1 INT64 predicate `numeric` as the boolean a SELECT / WHEN tests.
  Value truth(const Value& numeric) {
    bindKind(Kind::PREDICATE);
    return map(RandomFamilyGraph::NONZERO, {numeric});
  }

  // `body` in the invocations whose `condition` (a boolean) holds: a masked side-effect region.
  void whenPerLane(const Value& condition, const std::function<void()>& body) {
    token(TensorOp::WHEN);
    if (admitting()) {
      if (refusal_.empty()) {
        const auto why = tables_.tensors.predicateRejection(PredicateScope::PER_LANE);
        if (!why.empty()) refuse(why);
      }
      body();
      return;
    }
    emitter_.when(condition, {}, [&](const std::vector<Value>&, const Value&) {
      body();
      return std::vector<Value>{};
    }, PredicateScope::PER_LANE);
  }

  // Stage scratch `local` at the calculated element `address`, in its physical type `physical`, widened into
  // `compute`; and the store back, narrowed from `compute` to `physical`.
  Value scratchLoad(int local, const Value& address, DataType physical, DataType compute) {
    Value raw{};
    if constexpr (Emitting) raw = LaneComputedScratch<Lane>::load(lane_, io_->scratchBase + local, address);
    bind(compute, physical);
    return widen(raw, physical);
  }
  void scratchStore(int local, const Value& address, const Value& value, DataType physical, DataType compute) {
    bind(compute, physical);
    const Value stored = narrow(value, physical, compute);
    if constexpr (Emitting) LaneComputedScratch<Lane>::store(lane_, io_->scratchBase + local, address, stored);
  }

  // A VALUE held in `held` (typeOf(Kind::VALUE)) narrowed into the storage it was read from.
  Value heldToStorage(const Value& value, DataType held) {
    if (held == plan_.storage) return value;
    bind(held, plan_.storage);
    return narrow(value, plan_.storage, held);
  }

  // Output 0's element at this invocation's position; a whole-space lane's, the whole output.
  void storeOutput(const Value& value, const std::function<void()>& epilogue) {
    if constexpr (Emitting) {
      DispatchIO<Lane>& io = *io_;
      row_dispatch::storeMemberRegion(stage_, io, [&]() {
        if constexpr (LaneWholeSpace<Lane>::value) {
          io.write(0, {}, value);
        } else {
          io.write(0, row_dispatch::coordinatesOf(dispatch_.slot.outputs.at(0).shape, io.row(), 'c', io), value);
        }
      }, epilogue);
    }
  }

  // The value operations of PermutationTemplates.h's Lane over this walk, shared by the streamed and the whole-space
  // lane. Every Value is INT64 (plan.index); a predicate is a 0 / 1 INT64 (the schedule's PREDICATE kind), so a loop
  // carries it. On a whole-space lane every Value is a tensor over the walk's domain.
  class PermutationValues {
   public:
    using Value = typename Lane::Value;

    explicit PermutationValues(Walk& walk) : walk_(walk) {}

    Value constant(LongType n) {
      walk_.bindIndex();
      return walk_.fill(static_cast<double>(n));
    }
    Value add(Value a, Value b) { return arithmetic(RandomFamilyGraph::ADD, a, b); }
    Value sub(Value a, Value b) { return arithmetic(RandomFamilyGraph::SUBTRACT, a, b); }
    Value mul(Value a, Value b) { return arithmetic(RandomFamilyGraph::MULTIPLY, a, b); }
    Value divUI(Value a, Value b) { return arithmetic(RandomFamilyGraph::DIVIDE, a, b); }
    Value remUI(Value a, Value b) { return arithmetic(RandomFamilyGraph::REMAINDER, a, b); }
    Value bitAnd(Value a, Value b) { return arithmetic(RandomFamilyGraph::BIT_AND, a, b); }
    Value bitOr(Value a, Value b) { return arithmetic(RandomFamilyGraph::BIT_OR, a, b); }
    Value shiftLeft(Value a, Value b) { return arithmetic(RandomFamilyGraph::SHIFT_LEFT, a, b); }
    Value shiftRight(Value a, Value b) { return arithmetic(RandomFamilyGraph::SHIFT_RIGHT, a, b); }
    Value eq(Value a, Value b) { return predicate(RandomFamilyGraph::EQUAL, a, b); }
    Value lt(Value a, Value b) { return predicate(RandomFamilyGraph::LESS, a, b); }
    // The conjunction of two 0 / 1 predicates is their product.
    Value both(Value a, Value b) { return arithmetic(RandomFamilyGraph::MULTIPLY, a, b); }
    Value select(Value condition, Value a, Value b) {
      const Value boolean = walk_.truth(condition);
      walk_.bindIndex();
      return walk_.select(boolean, a, b);
    }

    // RandomGenerator::relativeLong at `counter`.
    Value draw(Value counter) { return walk_.draw(counter, walk_.drawProgram(DataType::INT64, false)); }

   protected:
    Value arithmetic(RandomFamilyGraph graph, const Value& a, const Value& b) {
      walk_.bindIndex();
      return walk_.map(graph, {a, b});
    }
    Value predicate(RandomFamilyGraph graph, const Value& a, const Value& b) {
      walk_.bindIndex();
      return walk_.predicateOf(walk_.map(graph, {a, b}));
    }

    Walk& walk_;
  };

  // The lane of a streamed program: one invocation per unit, the permutation and the merge states in stage scratch at
  // calculated slots, the swap under a PER_LANE predicate, the rounds a bounded LOOP.
  class PermutationWalkLane : public PermutationValues {
   public:
    // PermutationValues is a member of the class template Walk, so its members are not found by unqualified lookup.
    using PermutationValues::walk_;
    using PermutationValues::constant;
    using PermutationValues::add;
    using PermutationValues::mul;
    using PermutationValues::lt;
    using PermutationValues::both;
    using PermutationValues::select;

    PermutationWalkLane(Walk& walk, int rows, int states) : PermutationValues(walk), rows_(rows), states_(states) {}

    void swap(Value a, Value b) {
      const Value x = loadScratchIndex(a);
      const Value y = loadScratchIndex(b);
      storeScratchIndex(a, y);
      storeScratchIndex(b, x);
    }
    Value loadScratchIndex(Value row) { return walk_.scratchLoad(rows_, row, DataType::INT64, DataType::INT64); }
    void storeScratchIndex(Value row, Value value) {
      walk_.scratchStore(rows_, row, value, DataType::INT64, DataType::INT64);
    }

    // The merge state of `unit` between the stages that continue its loop.
    Value loadState(Value unit, int field) {
      return walk_.scratchLoad(states_, stateAddress(unit, field), DataType::INT64, DataType::INT64);
    }
    void storeState(Value unit, int field, Value value) {
      walk_.scratchStore(states_, stateAddress(unit, field), value, DataType::INT64, DataType::INT64);
    }

    // `bound` rounds of `body`, the first `count` of them live: the round index is carried and each round's side
    // effects run under the PER_LANE predicate `round < count`.
    template <typename Body>
    void loop(Value count, LongType bound, Body body) {
      if (bound <= 0) return;
      walk_.bindIndex();
      walk_.loop(bound, std::vector<Value>{walk_.fill(0.0)}, [&](const std::vector<Value>& carried) {
        const Value round = carried.at(0);
        when(lt(round, count), [&]() { body(round); });
        return std::vector<Value>{add(round, constant(1))};
      });
    }
    template <typename Body>
    void when(Value condition, Body body) {
      walk_.whenPerLane(walk_.truth(condition), body);
    }
    // `bound` rounds of `body`. The shared merge round masks itself by the state's `active`, so every round is
    // run and a finished state passes through unchanged: the condition is only a native lane's loop test.
    template <typename State, typename Condition, typename Body>
    State whileLoop(State state, LongType bound, Condition, Body body) {
      if (bound <= 0) return state;
      const std::vector<Value> last = walk_.loop(
          bound, std::vector<Value>{state.begin, state.middle, state.draw, state.active},
          [&](const std::vector<Value>& carried) {
            const State next = body(State{carried.at(0), carried.at(1), carried.at(2), carried.at(3)});
            return std::vector<Value>{next.begin, next.middle, next.draw, next.active};
          });
      return State{last.at(0), last.at(1), last.at(2), last.at(3)};
    }

   private:
    Value stateAddress(Value unit, int field) {
      return add(mul(unit, constant(kPermutationMergeFields)), constant(field));
    }

    int rows_;    // the stage-local ordinal of the row permutation scratch
    int states_;  // the stage-local ordinal of the merge states scratch (-1: this stage has none)
  };

  // The lane of a whole-space program (TensorizedPermutationRegion.h): every unit of a level runs together as the
  // tensors of one [units] domain (the walk's domain_), and the row permutation is a [rows] INT64 tensor carried
  // through every loop. A swap is two gathers and two unique scatters. A unit the program's active predicate
  // excludes names its own first slot for both ends of its swap, so its destinations stay in range and unique and
  // the slot is written back what it held. The loops of a level run in the slices randomPermutationSlices plans for
  // the provider's trace extent: the merge state of the level's units crosses from a slice to the next as this lane's
  // own tensors (loadState / storeState), and a lane with a finite extent realizes what crosses (endSlice).
  class PermutationTensorLane : public PermutationValues {
   public:
    // PermutationValues is a member of the class template Walk, so its members are not found by unqualified lookup.
    using PermutationValues::walk_;
    using PermutationValues::constant;
    using PermutationValues::add;
    using PermutationValues::mul;
    using PermutationValues::lt;
    using PermutationValues::both;
    using PermutationValues::select;

    // The provider calls exist only on a lane that declares a carried region and only where a program is emitted;
    // a lane without one is refused where the program starts.
    static constexpr bool kCarries = carried::HasTensorizedCarriedRegion<Lane>::value;
    // A lane with a finite trace extent (TensorizedCarriedRegion.h) ends each slice with the provider's tensorizedRealize.
    static constexpr bool kBounded = TensorizedTraceRounds<Lane>::bounded;

    PermutationTensorLane(Walk& walk, LongType rows) : PermutationValues(walk), region_(walk.lane_, rows) {}

    // The permutation before any level ran: the identity, one position per row.
    void start(const Value& identity) { rows_ = identity; }
    // A level's own slots: each unit's first slot, a tensor of the level's domain.
    void beginLevel(const Value& firstSlots) {
      safe_ = firstSlots;
      masked_ = false;
      statesLive_ = false;
    }

    // The merge state of the level's units between the slices that continue its loops (PermutationMergeField): the
    // tensors the slice before left, held by this lane, not scratch.
    Value loadState(Value, int field) { return states_.at(static_cast<size_t>(field)); }
    void storeState(Value, int field, Value value) {
      states_.at(static_cast<size_t>(field)) = value;
      statesLive_ = true;
    }

    // The end of a slice, before the next one: on a lane with a finite trace extent the permutation, and the merge state
    // when the next slice continues the same level, are realized by the provider so the next slice traces from values
    // and not from this slice's rounds. A lane with an unbounded extent traces the whole level as one graph.
    void endSlice(bool continuesLevel) {
      if (!continuesLevel) statesLive_ = false;
      if constexpr (kBounded && kCarries && Emitting) {
        std::vector<Value> crossing;
        crossing.push_back(rows_);
        if (statesLive_) crossing.insert(crossing.end(), states_.begin(), states_.end());
        crossing = region_.realize(std::move(crossing));
        rows_ = crossing.at(0);
        if (statesLive_)
          for (size_t field = 0; field < states_.size(); ++field) states_[field] = crossing.at(1 + field);
      }
    }

    // The slot a unit's permutation row names: permutation[row] over the domain.
    Value loadScratchIndex(Value row) {
      if constexpr (kCarries && Emitting) return region_.gather(rows_, row, walk_.domain_);
      else return Value{};
    }

    // The generator-state word `word`, a rank-0 tensor of the state operand.
    Value stateWord(int word) {
      if constexpr (kCarries && Emitting) {
        const SlotOperand& operand = walk_.operandOf(walk_.plan_.stateInput);
        return region_.element(walk_.io_->read(walk_.plan_.stateInput, {}), operand.shape, operand.type, word);
      } else {
        return Value{};
      }
    }

    void swap(Value a, Value b) {
      if constexpr (kCarries && Emitting) {
        const Value from = masked_ ? select(active_, a, safe_) : a;
        const Value to = masked_ ? select(active_, b, safe_) : b;
        const Value x = region_.gather(rows_, from, walk_.domain_);
        const Value y = region_.gather(rows_, to, walk_.domain_);
        rows_ = region_.scatter(rows_, from, y, walk_.domain_);
        rows_ = region_.scatter(rows_, to, x, walk_.domain_);
      }
    }

    // `body` where `condition` holds, in every unit's own invocation: the effects of the units it excludes are void.
    template <typename Body>
    void when(Value condition, Body body) {
      const bool wasMasked = masked_;
      const Value was = active_;
      active_ = wasMasked ? both(active_, condition) : condition;
      masked_ = true;
      body();
      masked_ = wasMasked;
      active_ = was;
    }

    // `bound` rounds of `body`, the first `count` of them live in each unit: the round index is carried beside the
    // permutation and each round's effects run where `round < count` holds.
    template <typename Body>
    void loop(Value count, LongType bound, Body body) {
      if (bound <= 0) return;
      const std::vector<Value> last = walk_.loop(
          bound, std::vector<Value>{rows_, constant(0)}, [&](const std::vector<Value>& carried) {
            rows_ = carried.at(0);
            const Value round = carried.at(1);
            when(lt(round, count), [&]() { body(round); });
            return std::vector<Value>{rows_, add(round, constant(1))};
          });
      rows_ = last.at(0);
    }

    // `bound` rounds of `body`; the shared merge round masks itself by the state's `active`, so every round is run.
    template <typename State, typename Condition, typename Body>
    State whileLoop(State state, LongType bound, Condition, Body body) {
      if (bound <= 0) return state;
      const std::vector<Value> last = walk_.loop(
          bound, std::vector<Value>{rows_, state.begin, state.middle, state.draw, state.active},
          [&](const std::vector<Value>& carried) {
            rows_ = carried.at(0);
            const State next = body(State{carried.at(1), carried.at(2), carried.at(3), carried.at(4)});
            return std::vector<Value>{rows_, next.begin, next.middle, next.draw, next.active};
          });
      rows_ = last.at(0);
      return State{last.at(1), last.at(2), last.at(3), last.at(4)};
    }

   private:
    TensorizedPermutationRegion<Lane> region_;
    Value rows_{};    // the row permutation, a [rows] INT64 tensor
    Value safe_{};    // each unit's first slot, a tensor of the level's domain
    Value active_{};  // the predicate the effects run under; meaningful while masked_
    bool masked_ = false;
    // The merge state of the level's units (PermutationMergeField), each a tensor of the level's domain; meaningful
    // while statesLive_, from the merge slice that stores it to the last slice of the level.
    std::vector<Value> states_ = std::vector<Value>(static_cast<size_t>(kPermutationMergeFields));
    bool statesLive_ = false;
  };

  // Fewer than two rows: the output is the input, element by element.
  void permutationCopy(const std::function<void()>& epilogue) {
    const DataType held = typeOf(Kind::VALUE);
    const Value at = position();
    const Value value = load(0, at, false, held, plan_.storage);
    storeOutput(heldToStorage(value, held), epilogue);
  }

  void permutationStage(const RandomPermutationStage& part, const std::function<void()>& epilogue) {
    PermutationWalkLane permutation(*this, localScratch(kPermutationScratchRows),
                                    localScratch(kPermutationScratchState));
    const DataType held = typeOf(Kind::VALUE);
    // Every value of the stage is declared in the space the stage presents, as tensorizedPermutation declares each
    // level's in its units: IOTA one position per row, CHUNK / MERGE / TAIL one per unit, SNAPSHOT / GATHER one per
    // element (randomPermutationStageSpace). The stage's state words, index arithmetic and constants are then each one
    // value per position wherever declared shapes are tensors, and pair with the position index of the stage.
    domain_ = randomPermutationStageSpace(part, plan_.shape);
    switch (part.phase) {
      case RandomPermutationPhase::IOTA:
        emitPermutationIota(permutation, positionOver({part.positions}));
        break;
      case RandomPermutationPhase::CHUNK:
      case RandomPermutationPhase::MERGE:
      case RandomPermutationPhase::TAIL: {
        loadState();
        const Value unit = positionOver({part.positions});
        emitPermutationSlice(permutation, PermutationPlan(plan_.permutationRows), permutationPhaseOf(part.phase),
                             part.level, unit, part.first, part.rounds);
        break;
      }
      case RandomPermutationPhase::SNAPSHOT: {
        const Value at = position();
        const Value value = load(0, at, false, held, plan_.storage);
        scratchStore(localScratch(kPermutationScratchSnapshot), at, value, plan_.storage, held);
        break;
      }
      case RandomPermutationPhase::GATHER: {
        const Value at = position();
        bindIndex();
        const Value trailing = fill(static_cast<double>(plan_.permutationTrailing));
        const Value source = permutationGatherSource(permutation, at, trailing);
        const Value value = scratchLoad(localScratch(kPermutationScratchSnapshot), source, plan_.storage, held);
        storeOutput(heldToStorage(value, held), epilogue);
        break;
      }
      case RandomPermutationPhase::COPY: break;
    }
  }

  // The generator's four state words as tensors of the current domain: each is read from the state operand by the
  // carried region and spread over the domain by BROADCAST, as a streamed lane's one-element TAKE is.
  void loadTensorizedState(PermutationTensorLane& permutation) {
    const SlotOperand& operand = operandOf(plan_.stateInput);
    for (int word = 0; word < 4; ++word) {
      bind(DataType::UINT32, DataType::UINT32);
      const Value element = permutation.stateWord(word);
      state_[word] = broadcast(widen(element, operand.type));
    }
  }

  // A whole-space lane's program, its one kernel stage: the row permutation is a tensor threaded through the loops of
  // every level, a level's units are the tensors of one [units] domain, and the output is the input's rows gathered in
  // the permutation's order. The input a gather reads is an immutable value, so an output that is the input needs
  // no snapshot. The loops are cut into the slices randomPermutationSlices plans for the lane's trace extent
  // (TensorizedTraceRounds): a slice traces at most that many rounds of a loop body, the permutation and the merge
  // state it leaves are what the next slice continues from (a lane with a finite extent realizes them between slices,
  // PermutationTensorLane::endSlice), and a lane whose loop is a device loop runs each loop as one slice. No loop is
  // shortened, so a permutation of any number of rows is the same program.
  void tensorizedPermutation(const std::function<void()>& epilogue) {
    const LongType rows = plan_.permutationRows;
    if (rows < 2) {
      // Fewer than two rows: the output is the input, which needs no carried region.
      if constexpr (Emitting) {
        DispatchIO<Lane>& io = *io_;
        row_dispatch::storeMemberRegion(stage_, io, [&]() { io.write(0, {}, io.read(0, {})); }, epilogue);
      }
      return;
    }
    if constexpr (!PermutationTensorLane::kCarries) {
      refuse(carried::carriedReason(RowProgramKind::RANDOM_GENERATION,
                                    std::string(tables_.tensors.laneName()) +
                                        " declares no tensorized carried region to carry a permutation's index tensor"));
    }
    const PermutationPlan plan(rows);
    const DataType held = typeOf(Kind::VALUE);
    PermutationTensorLane permutation(*this, rows);
    domain_ = {rows};
    permutation.start(positionOver(domain_));
    constexpr LongType extent = TensorizedTraceRounds<Lane>::value;
    int level = -1;
    Value unit{};
    [[maybe_unused]] bool interiorWalked = false;
    for (const RandomPermutationStage& slice : randomPermutationSlices(rows, extent)) {
      const bool newLevel = slice.level != level;
      if constexpr (!Emitting) {
        // Admission walks each distinct slice program once: the slices of a loop after its first that run a full extent
        // differ only in the constant of the round they start at, so one walk of them answers for all of them.
        if (slice.first == 0) interiorWalked = false;
        const bool interior = slice.first > 0 && slice.rounds == extent;
        if (interior && interiorWalked) continue;
        interiorWalked = interiorWalked || interior;
      }
      if (level >= 0) permutation.endSlice(!newLevel);
      if (newLevel) {
        level = slice.level;
        domain_ = {plan.units(level)};
        loadTensorizedState(permutation);
        unit = positionOver(domain_);
        permutation.beginLevel(permutationUnitOffset(permutation, plan, permutation.constant(level), unit));
      }
      emitPermutationSlice(permutation, plan, permutationPhaseOf(slice.phase), slice.level, unit, slice.first,
                           slice.rounds);
    }
    domain_ = plan_.shape;
    const Value at = position();
    const Value trailing = permutation.constant(plan_.permutationTrailing);
    const Value source = permutationGatherSource(permutation, at, trailing);
    const Value value = load(0, source, false, held, plan_.storage);
    storeOutput(heldToStorage(value, held), epilogue);
  }

  void permutationProgram(const std::function<void()>& epilogue) {
    // A whole-space presentation plans the one stage that carries the whole permutation.
    if (stage_.part < 0) {
      tensorizedPermutation(epilogue);
      return;
    }
    if constexpr (LaneWholeSpace<Lane>::value) {
      refuse("a whole-space lane runs the permutation as its one stage");
    } else {
      const std::vector<RandomPermutationStage> stages = randomPermutationStages(plan_);
      if (static_cast<size_t>(stage_.part) >= stages.size()) {
        refuse("the permutation program has no such stage");
        return;
      }
      const RandomPermutationStage& part = stages[static_cast<size_t>(stage_.part)];
      if (part.phase == RandomPermutationPhase::COPY) {
        permutationCopy(epilogue);
      } else if constexpr (!LaneComputedScratch<Lane>::available) {
        refuse(carried::carriedReason(RowProgramKind::RANDOM_GENERATION,
                                      std::string(tables_.tensors.laneName()) +
                                          " has no exact scalar index/value bridge, so a permutation's drawn scratch "
                                          "slots have no address"));
      } else {
        if (admitting() && refusal_.empty() && !tables_.tensors.coversType(TensorOp::TAKE, plan_.storage))
          refuse(std::string(tables_.tensors.laneName()) + " TAKE does not translate the permuted storage " +
                 DataTypeUtils::asString(plan_.storage));
        permutationStage(part, epilogue);
      }
    }
  }
};

}  // namespace random_family

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::RANDOM_GENERATION>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& dispatch, const KernelStages& stages, size_t stage) {
  const RandomFamilyPlan plan = randomFamilyPlanOf(dispatch);
  if (!plan.ok()) return plan.reason;
  if (plan.elements == 0) return "";
  random_family::Walk<Lane, false> walk(lane, tables, dispatch, stages.stages.at(stage), plan, nullptr);
  walk.run(std::function<void()>());
  return walk.refusal();
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::RANDOM_GENERATION>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& dispatch, const KernelStages& stages, size_t stage, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  const RandomFamilyPlan plan = randomFamilyPlanOf(dispatch);
  if (!plan.ok()) {
    const std::string message = "RowDispatch: " + plan.reason;
    THROW_EXCEPTION(message.c_str());
  }
  // An empty output draws nothing and stores nothing, as a position program's.
  if (plan.elements == 0) return;
  random_family::Walk<Lane, true> walk(lane, tables, dispatch, stages.stages.at(stage), plan, &io);
  walk.run(epilogue);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RANDOM_STAGE_HOOKS_H
