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

// RowProgramKind::RANDOM_GENERATION's plain hooks and its program decision
// (RandomStageHooks.h). The stage templates live in the header.

#include <array/DataTypeUtils.h>
#include <graph/RandomGenerator.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/RandomStageHooks.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>

namespace sd {
namespace kernelspec {
namespace {

using Kind = RandomScheduleType;

constexpr double kExactFillBound = 9007199254740992.0;  // 2^53: every integer up to it is an exact FILL constant
constexpr double kIndexOverflowBound = 4611686018427387904.0;  // 2^62: past it an index range is not tracked

// The narrowest exact index type for values of magnitude up to `largest`.
DataType indexTypeFor(double largest) {
  return largest <= static_cast<double>(std::numeric_limits<int32_t>::max()) ? DataType::INT32 : DataType::INT64;
}

std::vector<int64_t> extentsOf(const std::vector<LongType>& shape) {
  return std::vector<int64_t>(shape.begin(), shape.end());
}

// ── the schedule's index width ──────────────────────────────────────────────

// The integer range of a schedule value; `known` is false for a value no
// integer range is tracked for (a draw, a compute result).
struct IndexRange {
  double lo = 0;
  double hi = 0;
  bool known = false;
};

IndexRange hull(const IndexRange& a, const IndexRange& b) {
  if (!a.known || !b.known) return {};
  return {std::min(a.lo, b.lo), std::max(a.hi, b.hi), true};
}

IndexRange tracked(double lo, double hi) {
  if (!(std::fabs(lo) <= kIndexOverflowBound && std::fabs(hi) <= kIndexOverflowBound)) return {};
  return {lo, hi, true};
}

IndexRange corners(const IndexRange& a, const IndexRange& b, double (*op)(double, double)) {
  if (!a.known || !b.known) return {};
  const double values[] = {op(a.lo, b.lo), op(a.lo, b.hi), op(a.hi, b.lo), op(a.hi, b.hi)};
  return tracked(*std::min_element(values, values + 4), *std::max_element(values, values + 4));
}

double multiplied(double a, double b) { return a * b; }
double quotient(double a, double b) { return std::trunc(a / b); }

// Interval analysis over a schedule's integral values: the largest index
// magnitude any INDEX value (positions, counters, addresses, loop counters)
// reaches, plus the facts a plan validates before admitting the schedule.
class ScheduleFacts {
 public:
  ScheduleFacts(const RandomGenerationSchedule& schedule, LongType elements)
      : elements_(elements), range_(static_cast<size_t>(schedule.values)),
        kind_(static_cast<size_t>(schedule.values), Kind::COMPUTE) {
    walk(schedule.instructions);
  }

  bool unbounded = false;
  bool inexactConstant = false;
  bool draws = false;
  double largest = 0;
  int maxArgument = -1;
  std::vector<int> loads;

 private:
  LongType elements_;
  std::vector<IndexRange> range_;
  std::vector<Kind> kind_;

  void note(int id) {
    if (kind_.at(static_cast<size_t>(id)) != Kind::INDEX) return;
    const IndexRange& r = range_.at(static_cast<size_t>(id));
    if (!r.known) unbounded = true;
    else largest = std::max(largest, std::max(std::fabs(r.lo), std::fabs(r.hi)));
  }

  IndexRange rangeOf(const RandomScheduleInstruction& instruction) const {
    const auto in = [&](size_t i) { return range_.at(static_cast<size_t>(instruction.inputs.at(i))); };
    switch (instruction.op) {
      case RandomScheduleOp::CONSTANT:
        if (instruction.type == Kind::PREDICATE) return {0, 1, true};
        if (instruction.type == Kind::COMPUTE) return {};
        return tracked(static_cast<double>(instruction.integer), static_cast<double>(instruction.integer));
      case RandomScheduleOp::POSITION: return {0, static_cast<double>(std::max<LongType>(0, elements_ - 1)), true};
      case RandomScheduleOp::ADD: {
        const IndexRange a = in(0), b = in(1);
        return a.known && b.known ? tracked(a.lo + b.lo, a.hi + b.hi) : IndexRange{};
      }
      case RandomScheduleOp::SUBTRACT: {
        const IndexRange a = in(0), b = in(1);
        return a.known && b.known ? tracked(a.lo - b.hi, a.hi - b.lo) : IndexRange{};
      }
      case RandomScheduleOp::MULTIPLY: return corners(in(0), in(1), multiplied);
      case RandomScheduleOp::DIVIDE: {
        const IndexRange a = in(0), b = in(1);
        if (!a.known || !b.known) return {};
        if (b.lo > 0) return corners(a, b, quotient);
        const double magnitude = std::max(std::fabs(a.lo), std::fabs(a.hi));
        return tracked(-magnitude, magnitude);
      }
      case RandomScheduleOp::REMAINDER: {
        const IndexRange a = in(0), b = in(1);
        if (!a.known || !b.known) return {};
        const double magnitude = std::max(std::fabs(a.lo), std::fabs(a.hi));
        const double bound = b.lo > 0 ? std::min(magnitude, b.hi - 1) : magnitude;
        return tracked(a.lo < 0 ? -bound : 0, a.hi > 0 ? bound : 0);
      }
      case RandomScheduleOp::SELECT: return hull(in(1), in(2));
      case RandomScheduleOp::LESS:
      case RandomScheduleOp::AND:
      case RandomScheduleOp::NOT: return {0, 1, true};
      default: return {};
    }
  }

  void walk(const std::vector<RandomScheduleInstruction>& code) {
    for (const RandomScheduleInstruction& instruction : code) {
      std::vector<Kind> inputs;
      for (int id : instruction.inputs) inputs.push_back(kind_.at(static_cast<size_t>(id)));
      if (instruction.op == RandomScheduleOp::DRAW) draws = true;
      if (instruction.op == RandomScheduleOp::ARGUMENT) maxArgument = std::max(maxArgument, instruction.ordinal);
      if (instruction.op == RandomScheduleOp::LOAD) loads.push_back(instruction.ordinal);
      if (instruction.op == RandomScheduleOp::CONSTANT && instruction.type != Kind::COMPUTE &&
          std::fabs(static_cast<double>(instruction.integer)) > kExactFillBound)
        inexactConstant = true;
      if (instruction.op == RandomScheduleOp::REPEAT) {
        repeat(instruction, inputs);
        continue;
      }
      const std::vector<Kind> kinds = randomScheduleOutputKinds(instruction, inputs);
      const IndexRange r = rangeOf(instruction);
      for (size_t k = 0; k < instruction.outputs.size(); ++k) {
        const int id = instruction.outputs[k];
        kind_.at(static_cast<size_t>(id)) = kinds.at(k);
        range_.at(static_cast<size_t>(id)) = instruction.outputs.size() == 1 ? r : IndexRange{};
        note(id);
      }
    }
  }

  // The loop counter runs first .. limit; each carried value's range is the
  // hull of every round's state.
  void repeat(const RandomScheduleInstruction& instruction, const std::vector<Kind>& inputs) {
    const int iteration = instruction.iteration;
    kind_.at(static_cast<size_t>(iteration)) = Kind::INDEX;
    range_.at(static_cast<size_t>(iteration)) =
        tracked(static_cast<double>(instruction.first), static_cast<double>(std::max(instruction.first, instruction.limit)));
    note(iteration);
    for (size_t i = 0; i < instruction.carried.size(); ++i) {
      const auto carried = static_cast<size_t>(instruction.carried[i]);
      kind_.at(carried) = inputs.at(i);
      range_.at(carried) = range_.at(static_cast<size_t>(instruction.inputs.at(i)));
    }
    const int64_t rounds = std::max<int64_t>(0, instruction.limit - instruction.first);
    constexpr int64_t kTrackedRounds = 4096;
    for (int64_t round = 0; round < rounds; ++round) {
      walk(instruction.body);
      bool changed = false;
      for (size_t i = 0; i < instruction.carried.size(); ++i) {
        IndexRange& carried = range_.at(static_cast<size_t>(instruction.carried[i]));
        const IndexRange next = hull(carried, range_.at(static_cast<size_t>(instruction.yields.at(i))));
        if (next.known != carried.known || next.lo != carried.lo || next.hi != carried.hi) changed = true;
        carried = next;
      }
      if (!changed) break;
      if (round + 1 >= kTrackedRounds) {
        for (int id : instruction.carried) range_.at(static_cast<size_t>(id)) = IndexRange{};
        walk(instruction.body);
        break;
      }
    }
    for (size_t i = 0; i < instruction.outputs.size(); ++i) {
      const auto output = static_cast<size_t>(instruction.outputs[i]);
      kind_.at(output) = inputs.at(i);
      range_.at(output) = range_.at(static_cast<size_t>(instruction.carried.at(i)));
      note(instruction.outputs[i]);
    }
  }
};

// ── per-program plans ───────────────────────────────────────────────────────

RandomFamilyPlan& refuse(RandomFamilyPlan& plan, const std::string& why) {
  plan.program = RandomFamilyProgram::NONE;
  plan.reason = why;
  return plan;
}

// The drawing program reads the RUNTIME_STATE generator operand, wherever it
// sits among the dispatch's runtime state operands (they follow the slot's
// inputs in the operand list, in central order).
std::string requireState(const RowDispatch& d, RandomFamilyPlan& plan) {
  const RandomBindingWords binding = randomBindingWords(d);
  if (!binding.ok()) return binding.reason;
  int generator = -1;
  for (size_t i = 0; i < d.runtimeState.size(); ++i)
    if (runtimeStateContent(d, i) == RuntimeStateContent::GENERATOR) generator = static_cast<int>(i);
  if (generator < 0 || binding.source == RowDispatch::RandomStateSource::NONE)
    return "the drawing random program of " + row_dispatch::memberName(d) +
           " binds no RUNTIME_STATE generator operand";
  plan.stateInput = static_cast<int>(d.slot.inputs.size()) + generator;
  plan.draws = true;
  return "";
}

std::string sameStorage(const SlotOperand& operand, DataType storage, const std::string& what) {
  if (operand.type == storage) return "";
  return what + " holds " + DataTypeUtils::asString(operand.type) + ", and the program reads it in the output storage " +
         DataTypeUtils::asString(storage);
}

// BOOL/INT*/UINT*/floating: every dtype the schedule's shared TAKE -> WIDEN
// path (Walk::load, RandomStageHooks.h) can read and promote, regardless of
// the output's own storage. Excludes quantized/string/sentinel types the
// element table (ElementTypeTable.h) does not know, and the two FP8 formats,
// which no lane table declares TAKE/WIDEN coverage for.
bool commonRandomStorage(DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  return info.known() && !(info.isFloat() && info.storageBits == 8);
}

// A random schedule LOAD may read a tensor whose storage differs from the
// output's (e.g. CHOICE's floating probabilities against a BOOL/INT* output):
// Walk::load always TAKEs in the operand's own storage and WIDENs from
// there, never from plan.storage, so only the dtype itself -- not a match
// against the output -- gates whether any lane can load and convert it.
std::string loadableStorage(const SlotOperand& operand, const std::string& what) {
  if (commonRandomStorage(operand.type)) return "";
  return what + " holds " + DataTypeUtils::asString(operand.type) +
         ", which no random schedule lane can load and convert";
}

std::vector<double> storageArguments(const SlotDescriptor& slot, DataType storage) {
  std::vector<double> arguments;
  for (double argument : slot.tArgs) arguments.push_back(randomGenerationScalar(argument, storage));
  return arguments;
}

// The largest value DataTypeUtils::max<T>() holds for an integer storage, as its bits: an exact FILL constant below
// 64 bits, the words wideIntegerRandomUniformProgram reads at 64.
bool integerStorageMaximum(DataType storage, int64_t& bits) {
  switch (storage) {
    case DataType::INT64: bits = std::numeric_limits<int64_t>::max(); return true;
    case DataType::UINT64: bits = static_cast<int64_t>(std::numeric_limits<uint64_t>::max()); return true;
    case DataType::INT8: bits = std::numeric_limits<int8_t>::max(); return true;
    case DataType::UINT8: bits = std::numeric_limits<uint8_t>::max(); return true;
    case DataType::INT16: bits = std::numeric_limits<int16_t>::max(); return true;
    case DataType::UINT16: bits = std::numeric_limits<uint16_t>::max(); return true;
    case DataType::INT32: bits = std::numeric_limits<int32_t>::max(); return true;
    case DataType::UINT32: bits = std::numeric_limits<uint32_t>::max(); return true;
    default: return false;
  }
}

RandomFamilyPlan& dropoutPlan(const RowDispatch& d, RandomFamilyPlan& plan) {
  const DropoutFamilyProgram& program = d.dropout;
  if (!program.ok()) return refuse(plan, program.reason);
  const SlotDescriptor& s = d.slot;
  if (s.inputs.empty()) return refuse(plan, "dropout reads its input");
  const SlotOperand& x = s.inputs[0];
  std::string why = sameStorage(x, plan.storage, "the dropout input");
  if (!why.empty()) return refuse(plan, why);
  if (x.shape != plan.shape) return refuse(plan, "dropout's output has its input's extents");
  if (program.writesMask) {
    if (s.outputs.size() < 2 || s.outputs[1].shape != x.shape)
      return refuse(plan, "dropout's mask output has its input's extents");
  }
  plan.program = RandomFamilyProgram::DROPOUT;
  plan.compute = randomFamilyComputeType(plan.storage);
  if (program.noiseInput >= 0) {
    const SlotOperand& noise = s.inputs.at(static_cast<size_t>(program.noiseInput));
    if (!DataTypeUtils::isZ(noise.type) || noise.type == DataType::BOOL)
      return refuse(plan, "dropout's noise shape is an integer vector");
    const LongType entries = noise.elements();
    if (entries < 0 || entries > static_cast<LongType>(x.shape.size()))
      return refuse(plan, "dropout's noise shape has more entries than its input has axes");
    plan.noiseRank = static_cast<int>(entries);
    // dropoutNoiseIndexGraph addresses in INT64.
    plan.index = DataType::INT64;
  } else {
    plan.index = indexTypeFor(static_cast<double>(std::max<LongType>(plan.elements - 1, 3)));
  }
  why = requireState(d, plan);
  if (!why.empty()) return refuse(plan, why);
  return plan;
}

RandomFamilyPlan& biasSumPlan(const RowDispatch& d, RandomFamilyPlan& plan) {
  const StochasticBiasSumProgram& program = d.stochasticBiasSum;
  if (!program.ok()) return refuse(plan, program.reason);
  const SlotDescriptor& s = d.slot;
  if (s.inputs.size() != 3 || s.outputs.size() != 1)
    return refuse(plan, "the stochastic bias sum reads x, bias and residual and writes one output");
  if (!isNativeFloatStorage(plan.storage)) return refuse(plan, "the stochastic bias sum writes floating storage");
  // Native's T is x's type: fusedBiasDropoutResidual sums in AggregateType<T>,
  // stages T densely and assigns it into an output of any float type, so the
  // value is held in T (drawStorage) and converts into the output's storage
  // once, at the store (StagedFloatOutputSignature.h's contract).
  const DataType value = s.inputs[0].type;
  if (!isNativeFloatStorage(value)) return refuse(plan, "the stochastic bias sum reads floating storage");
  const char* names[] = {"x", "the bias", "the residual"};
  for (size_t i = 0; i < 3; ++i) {
    const std::string why = sameStorage(s.inputs[i], value, names[i]);
    if (!why.empty()) return refuse(plan, why);
  }
  plan.drawStorage = value;
  const SlotOperand& x = s.inputs[0];
  if (x.shape != plan.shape || s.inputs[2].shape != x.shape)
    return refuse(plan, "the stochastic bias sum's output and residual have x's extents");
  if (x.shape.empty()) return refuse(plan, "the stochastic bias sum adds its bias along x's last axis");
  plan.features = x.shape.back();
  if (plan.elements > 0 && (plan.features <= 0 || s.inputs[1].elements() < plan.features))
    return refuse(plan, "the bias holds fewer elements than x's last extent");
  plan.program = RandomFamilyProgram::BIAS_SUM;
  plan.compute = randomFamilyComputeType(value);
  plan.index = indexTypeFor(static_cast<double>(std::max<LongType>({plan.elements - 1, plan.features, 3})));
  if (program.applyDropout) {
    const std::string why = requireState(d, plan);
    if (!why.empty()) return refuse(plan, why);
  }
  return plan;
}

// randomuniform's bounds (generic/random/uniform.cpp): T-arguments 0 and 1
// when no bound tensor is given or two T-arguments are; otherwise element 0
// of min (input 1) and of max (input 2), max defaulting to the type's maximum.
RandomFamilyPlan& integerUniformPlan(const RowDispatch& d, RandomFamilyPlan& plan) {
  const SlotDescriptor& s = d.slot;
  // random/UniformDistribution (LEGACY) declares .inputs(0): the same "no bound tensor, two
  // T-arguments" layout randomuniform (modern) already uses below, so the legacy row reaches the
  // exact same bit-exact integer draw (RandomGenerator::relativeT's integer specializations via
  // integerRandomUniformProgram) instead of being refused.
  plan.integer = integerRandomUniformProgram(plan.storage);
  plan.compute = plan.storage;
  // INT64 / UINT64: the exact word program; its bounds are filled as words, so no 2^53 FILL bound applies.
  const bool wide = DataTypeUtils::sizeOfElement(plan.storage) == 8;
  if (wide) plan.wideInteger = wideIntegerRandomUniformProgram(plan.storage);
  const int dataInputs = static_cast<int>(s.inputs.size()) - 1;
  const int minInput = dataInputs >= 1 ? 1 : -1;
  const int maxInput = dataInputs >= 2 ? 2 : -1;
  const bool fromArguments = (minInput < 0 && maxInput < 0) || s.tArgs.size() >= 2;
  const auto exact = [&](RandomFamilyBound& bound, const IntegerRandomUniformBound& value, const char* which) {
    if (!value.ok) return std::string("the uniform ") + which + " bound is not a value of " +
                          DataTypeUtils::asString(plan.storage);
    if (!wide && std::fabs(static_cast<double>(value.bits)) > kExactFillBound)
      return std::string("the uniform ") + which + " bound has no exact FILL constant";
    bound.bits = value.bits;
    return std::string();
  };
  std::string why;
  if (fromArguments) {
    if (s.tArgs.size() < 2) return refuse(plan, "randomuniform takes min and max as T-arguments 0 and 1");
    why = exact(plan.low, integerRandomUniformBound(s.tArgs[0], plan.storage), "low");
    if (why.empty()) why = exact(plan.high, integerRandomUniformBound(s.tArgs[1], plan.storage), "high");
  } else {
    plan.low.input = minInput;
    why = sameStorage(s.inputs[static_cast<size_t>(minInput)], plan.storage, "the uniform minimum");
    if (why.empty() && s.inputs[static_cast<size_t>(minInput)].elements() < 1) why = "the uniform minimum is empty";
    if (why.empty() && maxInput >= 0) {
      plan.high.input = maxInput;
      why = sameStorage(s.inputs[static_cast<size_t>(maxInput)], plan.storage, "the uniform maximum");
      if (why.empty() && s.inputs[static_cast<size_t>(maxInput)].elements() < 1) why = "the uniform maximum is empty";
    } else if (why.empty() && !integerStorageMaximum(plan.storage, plan.high.bits)) {
      why = "the default uniform maximum of " + DataTypeUtils::asString(plan.storage) + " has no exact FILL constant";
    }
  }
  if (!why.empty()) return refuse(plan, why);
  plan.program = RandomFamilyProgram::INTEGER_UNIFORM;
  plan.index = indexTypeFor(static_cast<double>(std::max<LongType>(plan.elements - 1, 3)));
  why = requireState(d, plan);
  if (!why.empty()) return refuse(plan, why);
  return plan;
}

// The storage native draws and accumulates in: the output's, unless the op's native ABI names a
// data operand it draws in instead (RandomGenerationOperands::drawnInput).
DataType drawnStorageOf(const RowDispatch& d, DataType outputStorage) {
  if (d.row == nullptr) return outputStorage;
  const auto operands = describeRandomGenerationOperands(d.randomGeneration.nativeAbi);
  if (!operands || operands->drawnInput < 0) return outputStorage;
  // A custom row's input 0 is the output shape; a legacy row's inputs are its data operands.
  const size_t input =
      static_cast<size_t>(operands->drawnInput + (d.row->identity == KernelIdentityKind::LEGACY ? 0 : 1));
  return input < d.slot.inputs.size() ? d.slot.inputs[input].type : outputStorage;
}

// random_shuffle (generic/random/random_shuffle.cpp): the output has its input's shape and storage, and its rows
// are the input's rows in the order PermutationPlan(rows) draws. Fewer than two rows (or no element) is a copy that
// draws nothing; otherwise the permutation draws from the RUNTIME_STATE generator.
RandomFamilyPlan& permutationPlan(const RowDispatch& d, RandomFamilyPlan& plan) {
  const SlotDescriptor& s = d.slot;
  if (s.inputs.size() != 1) return refuse(plan, "random_shuffle permutes its one input");
  const SlotOperand& input = s.inputs[0];
  std::string why = sameStorage(input, plan.storage, "the shuffled input");
  if (!why.empty()) return refuse(plan, why);
  if (input.shape != plan.shape) return refuse(plan, "random_shuffle's output has its input's extents");
  if (!commonRandomStorage(plan.storage))
    return refuse(plan, "the shuffled storage " + DataTypeUtils::asString(plan.storage) +
                            " is one no permutation lane can read and convert");
  plan.program = RandomFamilyProgram::PERMUTATION;
  // The row indices, counters and predicates are INT64; the elements move as exact copies of the storage.
  plan.compute = DataType::INT64;
  plan.drawStorage = DataType::INT64;
  plan.index = DataType::INT64;
  plan.permutationRows = plan.shape.empty() ? 1 : plan.shape[0];
  if (plan.elements == 0 || plan.permutationRows < 2) return plan;
  // PermutationPlan::kRowLimit: the rows its two-word offset product keeps inside signed INT64.
  // The native helpers construct the same PermutationPlan and THROW at that size.
  if (plan.permutationRows >= PermutationPlan::kRowLimit)
    return refuse(plan, "a permutation of " + std::to_string(plan.permutationRows) +
                            " rows leaves the signed INT64 offset arithmetic of its units");
  plan.permutationTrailing = plan.elements / plan.permutationRows;
  plan.permutationPower = PermutationPlan(plan.permutationRows).power;
  why = requireState(d, plan);
  if (!why.empty()) return refuse(plan, why);
  return plan;
}

RandomFamilyPlan& drawPlan(const RowDispatch& d, RandomFamilyPlan& plan) {
  const RandomGenerationProgram& program = d.randomGeneration;
  if (!program.ok()) return refuse(plan, program.reason);
  if (isRandomPermutationRow(d.row)) return permutationPlan(d, plan);
  const SlotDescriptor& s = d.slot;
  if (program.kind == ConstantGenRngKind::UNIFORM && DataTypeUtils::isZ(plan.storage) &&
      plan.storage != DataType::BOOL)
    return integerUniformPlan(d, plan);
  // Non-floating storage (BOOL/INT*/UINT*) draws in randomFamilyComputeType's floating compute
  // type below, exactly like native's execRandom (SD_FLOAT_TYPES-only selector); there is no
  // separate "has no shared program" gap left to refuse once compute is always floating.
  // The storage the op draws in: the output's, or that of the operand the native ABI names
  // (drawnStorageOf: choice walks its CDF in the probabilities' type).
  const DataType drawn = drawnStorageOf(d, plan.storage);
  plan.compute = randomFamilyComputeType(drawn);
  // The draw's values, and with them every storageRound of the shared bodies, are held in the
  // type native draws in until the store converts them once: bound to the integer storage instead,
  // each rounded step truncates (a keep probability of 0.5 becomes 0, pi becomes 3).
  plan.drawStorage = randomFamilyDrawStorage(drawn);
  // Scalars round in that same type (native's T).
  plan.arguments = storageArguments(s, plan.drawStorage);
  // describeRandomGenerationMap/describeRandomGenerationSchedule's "storage" parameter is native's
  // T, the type it draws in (plan.drawStorage): the programs range the exponential draw by that
  // type's min_positive<T>, round the binomial trial count as a T and tell a 16-bit float's own
  // native branch apart. It is always a floating type, so a non-floating plan.storage still builds
  // a floating program; the tensor-operand checks right below this call compare against
  // plan.storage directly (every operand of a transform-style row shares the output's real
  // storage dtype).
  const bool legacyPerElementBernoulli =
      d.row->identity == KernelIdentityKind::LEGACY &&
      program.kind == ConstantGenRngKind::BERNOULLI &&
      s.inputs.size() == 1 && DataTypeUtils::isR(operandLiveType(s.inputs[0]));
  plan.map = describeRandomGenerationMap(
      d.row, static_cast<int>(s.inputs.size()),
      legacyPerElementBernoulli ? std::max(1, static_cast<int>(s.tArgs.size()))
                                : static_cast<int>(s.tArgs.size()),
      plan.drawStorage);
  if (legacyPerElementBernoulli && plan.map.ok() && plan.map.inputs.size() == 2 &&
      plan.map.inputs[1].source == RandomGenerationMapInput::Source::ARGUMENT) {
    plan.map.inputs[1] = RandomGenerationMapInput{RandomGenerationMapInput::Source::TENSOR, 0, false};
  }
  if (plan.map.ok()) {
    for (const RandomGenerationMapInput& input : plan.map.inputs) {
      if (input.source == RandomGenerationMapInput::Source::DRAW) plan.draws = true;
      if (input.source != RandomGenerationMapInput::Source::TENSOR) continue;
      if (input.ordinal < 0 || static_cast<size_t>(input.ordinal) >= s.inputs.size())
        return refuse(plan, "the random program reads a tensor input the slot does not have");
      const SlotOperand& operand = s.inputs[static_cast<size_t>(input.ordinal)];
      // A data operand shares the output's storage (the transform contract). A scalar parameter tensor is native's
      // arg->e<T>(0) (LegacyRandomOp.cpp): read in its own storage, widened into the compute type and rounded once
      // into T by the body's parameter barrier (buildRandomGenerationPostprocess), so any storage a lane loads and
      // converts serves. Uniform's bounds meet no such barrier, and its custom op requires them in the output's dtype
      // (uniform.cpp:84-86): they keep the output's storage.
      const std::string what = "random tensor input " + std::to_string(input.ordinal);
      const bool bernoulliWordsParam = program.kind == ConstantGenRngKind::BERNOULLI &&
                                       plan.drawStorage == DataType::DOUBLE && plan.map.inputs.size() == 2 &&
                                       input.scalar && randomBernoulliWordsReadsTensor(operandLiveType(operand));
      const bool convertsOnce = input.scalar && program.kind != ConstantGenRngKind::UNIFORM;
      const std::string why = bernoulliWordsParam
                                  ? std::string()
                                  : (convertsOnce ? loadableStorage(operand, what)
                                                  : sameStorage(operand, plan.storage, what));
      if (!why.empty()) return refuse(plan, why);
      if (input.scalar ? operand.elements() < 1 : operand.elements() != plan.elements)
        return refuse(plan, "random tensor input " + std::to_string(input.ordinal) + " holds " +
                                std::to_string(operand.elements()) + " elements, and the program reads " +
                                (input.scalar ? std::string("one") : std::to_string(plan.elements)));
    }
    plan.program = RandomFamilyProgram::MAP;
    // A Bernoulli trial held in DOUBLE with a scalar p is an integer test on the draw's two words
    // (randomBernoulliWordsProgram), exact on every lane, including one that computes no DOUBLE.
    // A scalar p tensor of any storage native's arg->e<double>(0) reads states the same threshold in-kernel, exactly
    // (randomBernoulliWordsTensorProgram: a floating p's storage bits, an integer / BOOL p's value).
    if (program.kind == ConstantGenRngKind::BERNOULLI && plan.drawStorage == DataType::DOUBLE &&
        plan.map.inputs.size() == 2) {
      const RandomGenerationMapInput& p = plan.map.inputs[1];
      const bool argument = p.source == RandomGenerationMapInput::Source::ARGUMENT;
      const bool tensor = p.source == RandomGenerationMapInput::Source::TENSOR && p.scalar &&
                          randomBernoulliWordsReadsTensor(operandLiveType(s.inputs[static_cast<size_t>(p.ordinal)]));
      if (argument || tensor) {
        plan.bernoulliWords =
            argument ? randomBernoulliWordsProgram(plan.arguments.at(static_cast<size_t>(p.ordinal)))
                     : randomBernoulliWordsTensorProgram(
                           p.ordinal, operandLiveType(s.inputs[static_cast<size_t>(p.ordinal)]));
        plan.program = RandomFamilyProgram::BERNOULLI_WORDS;
        plan.compute = DataType::FLOAT32;
      }
    }
    plan.index = indexTypeFor(static_cast<double>(std::max<LongType>(plan.elements - 1, 3)));
  } else {
    std::vector<std::vector<int64_t>> inputShapes;
    for (const SlotOperand& input : s.inputs) inputShapes.push_back(extentsOf(input.shape));
    const bool legacyPerElementParams =
        d.row->identity == KernelIdentityKind::LEGACY &&
        (program.kind == ConstantGenRngKind::POISSON || program.kind == ConstantGenRngKind::GAMMA ||
         program.kind == ConstantGenRngKind::BINOMIAL || program.kind == ConstantGenRngKind::GAUSSIAN ||
         program.kind == ConstantGenRngKind::LOG_NORMAL ||
         program.kind == ConstantGenRngKind::TRUNCATED_NORMAL) &&
        !s.inputs.empty() && DataTypeUtils::isR(operandLiveType(s.inputs[0]));
    plan.schedule = describeRandomGenerationSchedule(d.row, inputShapes, s.tArgs, extentsOf(plan.shape),
                                                     plan.drawStorage, legacyPerElementParams);
    if (!plan.schedule.ok())
      return refuse(plan, "single-draw program: " + plan.map.reason + "; scheduled program: " + plan.schedule.reason);
    const ScheduleFacts facts(plan.schedule, plan.elements);
    if (facts.inexactConstant) return refuse(plan, "a random schedule index constant has no exact FILL constant");
    if (facts.maxArgument >= static_cast<int>(s.tArgs.size()))
      return refuse(plan, "the random schedule reads a scalar argument the slot does not have");
    for (int load : facts.loads) {
      if (load < 0 || static_cast<size_t>(load) >= s.inputs.size())
        return refuse(plan, "the random schedule loads a tensor input the slot does not have");
      // Unlike MAP's transform-style operands (checked above via sameStorage,
      // all sharing the output's own storage by contract), a SCHEDULE load
      // may legitimately differ from the output storage -- e.g. CHOICE's
      // floating probabilities against a BOOL/INT*/UINT* source/output.
      const std::string why = loadableStorage(s.inputs[static_cast<size_t>(load)],
                                              "random parameter tensor " + std::to_string(load));
      if (!why.empty()) return refuse(plan, why);
    }
    plan.program = RandomFamilyProgram::SCHEDULE;
    plan.draws = facts.draws;
    plan.index = facts.unbounded ? DataType::INT64 : indexTypeFor(std::max(facts.largest, 3.0));
  }
  if (plan.draws) {
    const std::string why = requireState(d, plan);
    if (!why.empty()) return refuse(plan, why);
  }
  return plan;
}

ExprGraph counterWordsGraph() {
  ExprGraph g;
  const Expr counter = g.input(0);
  g.setRoot(bitAnd(counter, g.c(4294967295.0)));
  g.addOutput(shiftRight(counter, g.c(32.0)));
  return g;
}

ExprGraph ownPositionWordsGraph() {
  ExprGraph g;
  g.setRoot(g.positionWord(0));
  g.addOutput(g.positionWord(1));
  return g;
}

}  // namespace

RandomBindingWords randomBindingWords(const RowDispatch& dispatch) {
  using Source = RowDispatch::RandomStateSource;
  RandomBindingWords out;
  out.source = dispatch.randomStateSource;
  const auto fail = [&](const std::string& why) {
    out.reason = why;
    return out;
  };
  if (dispatch.runtimeState.empty()) {
    if (dispatch.randomStateSource != Source::NONE)
      return fail("the dispatch declares a random stream but binds no runtime state operand");
    return out;
  }
  // A dispatch's RUNTIME_STATE operands are the generator (RuntimeStateContent::GENERATOR) and any
  // scalar values (a token sampler's STEP_SEED / GENERATED_OFFSET), which runtimeStateBytes owns.
  // The stream binding below is the generator's alone: at most one, found by content.
  int generator = -1;
  for (size_t i = 0; i < dispatch.runtimeState.size(); ++i) {
    if (runtimeStateContent(dispatch, i) != RuntimeStateContent::GENERATOR) continue;
    if (generator >= 0) return fail("a random dispatch binds more than one runtime state generator");
    generator = static_cast<int>(i);
  }
  if (generator < 0) {
    if (dispatch.randomStateSource != Source::NONE)
      return fail("the dispatch declares a random stream but binds no runtime state generator");
    return out;
  }
  const SlotOperand& operand = dispatch.runtimeState[static_cast<size_t>(generator)];
  if (operand.role != OperandRole::RUNTIME_STATE || operand.type != DataType::UINT32 ||
      operand.shape != std::vector<LongType>{4})
    return fail("the runtime state generator is not the central UINT32[4] generator");
  if (dispatch.randomDrawCount < 0) return fail("the dispatch's random draw count is negative");
  const RandomStreamSource& stream = dispatch.randomStreamSource;
  const bool seeded = dispatch.randomSeedValue != 0;
  switch (dispatch.randomStateSource) {
    case Source::LIVE:
      if (stream.isLocalRootSeed) return fail("a LIVE draw names a local root-seed stream");
      if (dispatch.randomSeedArgument.present && seeded) return fail("a LIVE draw carries a nonzero seed argument");
      out.rootLive = true;
      out.nodeLive = true;
      break;
    case Source::RESET: {
      if (stream.isLocalRootSeed || !dispatch.randomSeedArgument.present || !seeded)
        return fail("a RESET draw needs a nonzero seed argument on the context stream");
      // applySeedArgument's setStates(seed, seed ^ 0xdeadbeef), as the constructor maps it.
      const graph::RandomGenerator reset(static_cast<LongType>(dispatch.randomSeedValue),
                                         static_cast<LongType>(dispatch.randomSeedValue ^ 0xdeadbeef));
      out.root = static_cast<uint64_t>(reset.rootState());
      out.node = static_cast<uint64_t>(reset.nodeState());
      out.resetSeed = dispatch.randomSeedValue;
      break;
    }
    case Source::DERIVED: {
      // A zero root would make the constructor read the clock; the row never declares one.
      if (!stream.isLocalRootSeed || stream.rootSeed == 0) return fail("a DERIVED draw needs a nonzero local root seed");
      const graph::RandomGenerator derived(static_cast<LongType>(stream.rootSeed),
                                           static_cast<LongType>(dispatch.randomSeedValue));
      out.root = static_cast<uint64_t>(derived.rootState());
      if (seeded) out.node = static_cast<uint64_t>(derived.nodeState());
      else out.nodeLive = true;
      break;
    }
    case Source::NONE:
      return fail("the runtime state operand has no central stream source");
  }
  out.advanceSteps = runtimeStateAdvanceSteps(dispatch);
  return out;
}

DataType randomFamilyComputeType(DataType storage) {
  // Every float (HALF/BFLOAT16/FLOAT32/DOUBLE, and -- same held-as answer,
  // FLOAT32 -- the two FP8 formats) takes the NATIVE_FLOAT held-as type
  // (ElementTypeTable.h) instead of a hand-listed case per float.
  if (elementTypeInfo(storage).isFloat()) return elementTypeInfo(storage).heldAs;
  // Non-floating storage (BOOL/INT*/UINT*): native's execRandom selector only ever
  // instantiates RandomFunction for SD_FLOAT_TYPES (legacy/cpu/NativeOpExecutioner_random.cpp),
  // so the op's own draw always happens in a floating type; the shared program draws here the
  // same way, then the generic compute->storage store cast (DispatchIO::write, the same path
  // every other row's compute/storage pair already goes through) converts the result the exact
  // way a native `(StorageT)computedValue` store would (Bernoulli's 0.0f/1.0f survive the cast
  // unchanged; the rest round/truncate like any other numeric cast). 8-byte storage keeps
  // DOUBLE's own precision instead of narrowing through FLOAT32 first.
  return DataTypeUtils::sizeOfElement(storage) > 4 ? DataType::DOUBLE : DataType::FLOAT32;
}

DataType randomFamilyDrawStorage(DataType storage) {
  // SD_FLOAT_TYPES, the types the draw loops instantiate. The FP8 formats are floats the loops do
  // not instantiate, so they take the converted-on-store path too.
  return isNativeFloatStorage(storage) ? storage : randomFamilyComputeType(storage);
}

LaneTypes randomFamilyRegionTypes(const RowDispatch& dispatch, const KernelStage& stage, DataType compute,
                                  DataType storage) {
  LaneTypes types = dispatchLaneTypes(dispatch, stage);
  types.row = nullptr;
  types.compute = compute;
  types.storage = storage;
  types.scalars.clear();
  return types;
}

const ExprGraph& randomFamilyGraph(RandomFamilyGraph graph) {
  static const ExprGraph counterWords = counterWordsGraph();
  static const ExprGraph ownPositionWords = ownPositionWordsGraph();
  static const ExprGraph add = exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
  static const ExprGraph subtract = exprGraphOf([](ExprGraph& g) { return g.input(0) - g.input(1); });
  static const ExprGraph multiply = exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1); });
  static const ExprGraph divide = exprGraphOf([](ExprGraph& g) { return g.input(0) / g.input(1); });
  static const ExprGraph remainder =
      exprGraphOf([](ExprGraph& g) { return g.input(0) - (g.input(0) / g.input(1)) * g.input(1); });
  static const ExprGraph less = exprGraphOf([](ExprGraph& g) { return g.input(0) < g.input(1); });
  static const ExprGraph complement = exprGraphOf([](ExprGraph& g) { return 1.0 - g.input(0); });
  // A numeric 0 / 1 predicate back to a truth value: truthiness, not a
  // comparison (RandomScheduleLane::mask).
  static const ExprGraph nonzero = exprGraphOf([](ExprGraph& g) { return truthy(g.input(0)); });
  // The permutation's unit arithmetic (PermutationTemplates.h): shifts by a runtime amount, bit masks, equality.
  static const ExprGraph shiftedLeft = exprGraphOf([](ExprGraph& g) { return shiftLeft(g.input(0), g.input(1)); });
  static const ExprGraph shiftedRight = exprGraphOf([](ExprGraph& g) { return shiftRight(g.input(0), g.input(1)); });
  static const ExprGraph masked = exprGraphOf([](ExprGraph& g) { return bitAnd(g.input(0), g.input(1)); });
  static const ExprGraph merged = exprGraphOf([](ExprGraph& g) { return bitOr(g.input(0), g.input(1)); });
  static const ExprGraph equal = exprGraphOf([](ExprGraph& g) { return eq(g.input(0), g.input(1)); });
  switch (graph) {
    case RandomFamilyGraph::COUNTER_WORDS: return counterWords;
    case RandomFamilyGraph::OWN_POSITION_WORDS: return ownPositionWords;
    case RandomFamilyGraph::ADD: return add;
    case RandomFamilyGraph::SUBTRACT: return subtract;
    case RandomFamilyGraph::MULTIPLY: return multiply;
    case RandomFamilyGraph::DIVIDE: return divide;
    case RandomFamilyGraph::REMAINDER: return remainder;
    case RandomFamilyGraph::LESS: return less;
    case RandomFamilyGraph::COMPLEMENT: return complement;
    case RandomFamilyGraph::NONZERO: return nonzero;
    case RandomFamilyGraph::SHIFT_LEFT: return shiftedLeft;
    case RandomFamilyGraph::SHIFT_RIGHT: return shiftedRight;
    case RandomFamilyGraph::BIT_AND: return masked;
    case RandomFamilyGraph::BIT_OR: return merged;
    case RandomFamilyGraph::EQUAL: return equal;
  }
  THROW_EXCEPTION("randomFamilyGraph: unknown random family graph");
}

std::vector<RandomScheduleType> randomScheduleOutputKinds(const RandomScheduleInstruction& instruction,
                                                          const std::vector<RandomScheduleType>& inputs) {
  const auto input = [&](size_t i) {
    if (i >= inputs.size()) THROW_EXCEPTION("random schedule instruction is missing an input");
    return inputs[i];
  };
  const auto numeric = [](Kind kind) { return kind == Kind::COMPUTE || kind == Kind::PREDICATE; };
  switch (instruction.op) {
    case RandomScheduleOp::CONSTANT: return {instruction.type};
    case RandomScheduleOp::POSITION: return {Kind::INDEX};
    case RandomScheduleOp::ARGUMENT:
    case RandomScheduleOp::DRAW: return {Kind::COMPUTE};
    // LOAD's own declared kind (COMPUTE by default -- RandomScheduleBuilder::
    // load's default argument -- or VALUE for CHOICE's exact source load);
    // unlike every other op here, LOAD does not derive its kind from inputs.
    case RandomScheduleOp::LOAD: return {instruction.type};
    case RandomScheduleOp::EXPRESSION: {
      const ExprWalkPlan walk = planExprWalk(instruction.expression);
      if (!walk.ok()) {
        const std::string message = "random schedule expression: " + walk.error;
        THROW_EXCEPTION(message.c_str());
      }
      std::vector<Kind> kinds;
      for (int32_t k = 0; k < instruction.expression.outputCount(); ++k)
        kinds.push_back(walk.booleanValue[static_cast<size_t>(instruction.expression.outputIndex(k))] != 0
                            ? Kind::PREDICATE
                            : Kind::COMPUTE);
      return kinds;
    }
    case RandomScheduleOp::ADD:
    case RandomScheduleOp::SUBTRACT:
    case RandomScheduleOp::MULTIPLY:
    case RandomScheduleOp::DIVIDE:
    case RandomScheduleOp::REMAINDER: return {input(0)};
    case RandomScheduleOp::LESS:
    case RandomScheduleOp::AND:
    case RandomScheduleOp::NOT: return {Kind::PREDICATE};
    case RandomScheduleOp::SELECT: {
      const Kind a = input(1), b = input(2);
      if (a == b) return {a};
      return {numeric(a) && numeric(b) ? Kind::COMPUTE : a};
    }
    case RandomScheduleOp::TO_COMPUTE: return {Kind::COMPUTE};
    case RandomScheduleOp::TO_COUNT: return {Kind::COUNT};
    case RandomScheduleOp::REPEAT: return inputs;
  }
  THROW_EXCEPTION("random schedule instruction has an unknown operation");
}

RandomFamilyPlan randomFamilyPlanOf(const RowDispatch& d) {
  RandomFamilyPlan plan;
  try {
    if (d.kind != RowProgramKind::RANDOM_GENERATION || d.row == nullptr)
      return refuse(plan, "the dispatch is not a random generation program");
    if (!d.hasProgram()) return refuse(plan, d.nativeReason.empty() ? "the dispatch has no program" : d.nativeReason);
    const SlotDescriptor& s = d.slot;
    if (s.outputs.empty()) return refuse(plan, "a random generation program writes an output");
    plan.shape = s.outputs[0].shape;
    plan.elements = s.outputs[0].elements();
    plan.storage = s.outputs[0].type;
    // Every program holds its values in the storage; drawPlan's MAP / SCHEDULE draw restates it.
    plan.drawStorage = plan.storage;
    // A zero-element output is planned like any other (every family planner
    // below already bounds its index type with max(elements - 1, ...) and
    // reads no tensor parameter it would not read for a nonempty output). It
    // is a device no-op, never a native substitution (ADR-0141 "Empty outputs
    // remain device no-ops"; ADR-0126: a zero-extent output draws nothing and
    // leaves the generator as it was): admitFamilyStage admits it without a
    // walk, emitFamilyStage emits nothing for it (both RandomStageHooks.h),
    // familyStages gives it a zero-position stage, and the plan-bound
    // generator is not advanced (runtimeStateAdvanceSteps: rewindH(0) is
    // skipped). A lane that cannot hold an empty output declines that in its
    // own admission, not here for every lane.
    if (isDropoutFamilyRow(d.row)) return dropoutPlan(d, plan);
    if (d.row->stochasticBiasSum) return biasSumPlan(d, plan);
    return drawPlan(d, plan);
  } catch (const std::exception& e) {
    return refuse(plan, std::string("the random program could not be planned: ") + e.what());
  }
}

std::vector<RandomPermutationStage> randomPermutationSlices(LongType rows, LongType extent) {
  std::vector<RandomPermutationStage> slices;
  if (rows < 2) return slices;
  if (extent < 1) THROW_EXCEPTION("a permutation slice holds at least one round of a loop");
  const PermutationPlan schedule(rows);
  // One slice per `extent` rounds of a loop of `total` rounds: no slice runs more than `extent` of them.
  const auto sliced = [&](RandomPermutationPhase phase, int level, LongType total) {
    for (LongType first = 0; first < total; first += extent)
      slices.push_back(RandomPermutationStage{phase, level, first, std::min<LongType>(extent, total - first),
                                              schedule.units(level)});
  };
  // Level 0 runs each chunk's Fisher-Yates (one swap fewer than its length). A merge flips at most one coin per element
  // of the unit and one more to end it, and the Fisher-Yates range its last coin leaves follows as the tail.
  sliced(RandomPermutationPhase::CHUNK, 0, schedule.maxUnitLength(0) - 1);
  for (int level = 1; level <= schedule.power; ++level) {
    sliced(RandomPermutationPhase::MERGE, level, schedule.maxUnitLength(level) + 1);
    sliced(RandomPermutationPhase::TAIL, level, schedule.maxUnitLength(level));
  }
  return slices;
}

std::vector<RandomPermutationStage> randomPermutationStages(const RandomFamilyPlan& plan) {
  std::vector<RandomPermutationStage> stages;
  if (plan.program != RandomFamilyProgram::PERMUTATION || plan.elements == 0) return stages;
  const auto add = [&](RandomPermutationPhase phase, LongType positions) {
    stages.push_back(RandomPermutationStage{phase, 0, 0, 0, positions});
  };
  if (plan.permutationRows < 2) {
    add(RandomPermutationPhase::COPY, plan.elements);
    return stages;
  }
  add(RandomPermutationPhase::IOTA, plan.permutationRows);
  // The level passes, one stage per slice of at most kSliceRounds rounds of a loop.
  for (const RandomPermutationStage& slice : randomPermutationSlices(plan.permutationRows, PermutationPlan::kSliceRounds))
    stages.push_back(slice);
  add(RandomPermutationPhase::SNAPSHOT, plan.elements);
  add(RandomPermutationPhase::GATHER, plan.elements);
  return stages;
}

namespace {

// A compiled lane's permutation program over host memory: PermutationTemplates.h's programs with the semantics a
// compiled stage gives them. Every loop runs exactly its plan-time `bound` rounds and the rounds past the live count run
// under a false predicate; the merge state of a unit round-trips through memory between the slices that continue its
// loop (PermutationMergeField). The arithmetic, the draw and the swap are NativePermutationLane's.
struct SlicedPermutationLane : NativePermutationLane {
  SlicedPermutationLane(graph::RandomGenerator& generator, LongType* indices, LongType* mergeStates)
      : NativePermutationLane{generator, indices}, states(mergeStates) {}

  template <typename Body>
  void loop(Value count, LongType bound, Body body) {
    for (Value round = 0; round < bound; ++round)
      if (round < count) body(round);
  }
  template <typename State, typename Condition, typename Body>
  State whileLoop(State state, LongType bound, Condition, Body body) {
    for (LongType round = 0; round < bound; ++round) state = body(state);
    return state;
  }
  Value loadState(Value unit, int field) { return states[unit * kPermutationMergeFields + field]; }
  void storeState(Value unit, int field, Value value) { states[unit * kPermutationMergeFields + field] = value; }

  LongType* states;
};

// A trace extent the slice report cuts a permutation for, and the provider or stage it stands for.
struct SliceExtent {
  LongType rounds;
  const char* source;
};

// A permutation of `rows` rows (two or more), run as the one-stage program (emitPermutationUnit over every unit of every
// level, as native runs it) and, for each extent, as the slices randomPermutationSlices plans over host memory.
// Appends one line per extent to `report` and returns the issues found: a slice with more rounds than the extent, composed
// slices that differ from the one-stage permutation in any element, or a one-stage result that is not a permutation.
int checkPermutationSlices(LongType rows, const std::vector<SliceExtent>& extents, std::string& report) {
  const PermutationPlan plan(rows);
  graph::RandomGenerator generator(0x1f2e3d4c5b6aLL, 0x0123456789abLL);
  const size_t count = static_cast<size_t>(rows);
  const size_t stateCount = static_cast<size_t>(plan.power >= 1 ? kPermutationMergeFields * plan.units(1) : 0);

  std::vector<LongType> expected(count);
  for (LongType row = 0; row < rows; ++row) expected[static_cast<size_t>(row)] = row;
  NativePermutationLane native{generator, expected.data()};
  for (int level = 0; level <= plan.power; ++level)
    for (LongType unit = 0; unit < plan.units(level); ++unit) emitPermutationUnit(native, plan, level, unit);

  bool permuted = true;
  std::vector<char> seen(count, 0);
  for (LongType value : expected) {
    if (value < 0 || value >= rows || seen[static_cast<size_t>(value)]) {
      permuted = false;
      break;
    }
    seen[static_cast<size_t>(value)] = 1;
  }
  int issues = permuted ? 0 : 1;

  for (const SliceExtent& extent : extents) {
    const std::vector<RandomPermutationStage> slices = randomPermutationSlices(rows, extent.rounds);
    LongType longest = 0;
    for (const RandomPermutationStage& slice : slices) longest = std::max(longest, slice.rounds);

    std::vector<LongType> actual(count);
    for (LongType row = 0; row < rows; ++row) actual[static_cast<size_t>(row)] = row;
    std::vector<LongType> states(stateCount, 0);
    SlicedPermutationLane lane(generator, actual.data(), states.data());
    for (const RandomPermutationStage& slice : slices)
      for (LongType unit = 0; unit < slice.positions; ++unit)
        emitPermutationSlice(lane, plan, permutationPhaseOf(slice.phase), slice.level, unit, slice.first, slice.rounds);

    const bool fits = longest <= extent.rounds;
    const bool composed = actual == expected;
    issues += (fits ? 0 : 1) + (composed ? 0 : 1);
    const std::string extentName =
        extent.rounds == kTensorizedUnboundedRounds ? std::string("unbounded") : std::to_string(extent.rounds);
    report += "PERMUTATION_SLICES rows=" + std::to_string(rows) + " power=" + std::to_string(plan.power) +
              " extent=" + extentName + " source=" + extent.source + " slices=" + std::to_string(slices.size()) +
              " longest=" + std::to_string(longest) + " fits=" + (fits ? "1" : "0") +
              " permutation=" + (permuted ? "1" : "0") + " composed=" + (composed ? "1" : "0") + "\n";
  }
  return issues;
}

}  // namespace

std::string formatPermutationSliceReport() {
  std::string report;
  int issues = 0;
  try {
    // The extent MLX's provider declares, the extent of a lane whose loop is a device loop, and the streamed stage's.
    const SliceExtent mlx{kTensorizedUnrolledRounds, "MLX provider"};
    const SliceExtent deviceLoop{kTensorizedUnboundedRounds, "StableHLO and OpenVINO providers"};
    const SliceExtent streamed{PermutationPlan::kSliceRounds, "streamed stage"};
    // More rows than the MLX extent holds rounds: one chunk of 5 * 256 + 7 rows, whose 1286 rounds are six slices there.
    issues += checkPermutationSlices(5 * kTensorizedUnrolledRounds + 7, {mlx, deviceLoop, streamed}, report);
    // Power 2 (2^23 + 3 rows): two merge units at level 1, merge states and tails carried across slices.
    issues += checkPermutationSlices((LongType(1) << 23) + 3, {mlx, deviceLoop}, report);
    // The row limit every backend shares: the largest supported plan builds within the offset arithmetic's bound
    // (power <= 18), and one more row THROWs naming the limit instead of computing wrapped offsets.
    const PermutationPlan largest(PermutationPlan::kRowLimit - 1);
    const bool largestBuilds = largest.power <= 18;
    bool limitThrows = false;
    std::string limitMessage;
    try {
      const PermutationPlan beyond(PermutationPlan::kRowLimit);
      (void)beyond;
    } catch (const std::exception& e) {
      limitMessage = e.what();
      limitThrows = limitMessage.find("rows are supported") != std::string::npos;
    }
    issues += (largestBuilds ? 0 : 1) + (limitThrows ? 0 : 1);
    report += "PERMUTATION_ROW_LIMIT limit=" + std::to_string(PermutationPlan::kRowLimit) +
              " largestPower=" + std::to_string(largest.power) + " largestBuilds=" + (largestBuilds ? "1" : "0") +
              " beyondThrows=" + (limitThrows ? "1" : "0") + " message=\"" + limitMessage + "\"\n";
  } catch (const std::exception& e) {
    report += std::string("PERMUTATION_SLICES_ERROR ") + e.what() + "\n";
    ++issues;
  }
  report += "PERMUTATION_SLICES_ISSUES count=" + std::to_string(issues) + "\n";
  return report;
}

KernelStages familyStages(FamilyTag<RowProgramKind::RANDOM_GENERATION>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits) {
  KernelStages result;
  const RandomFamilyPlan plan = randomFamilyPlanOf(dispatch);
  if (!plan.ok()) {
    result.rejection = plan.reason;
    return result;
  }
  // A permutation on a streamed lane is the stages of randomPermutationStages over three plan scratches: the INT64
  // row permutation, the input's snapshot and (past one chunk) the merge units' states.
  if (plan.program == RandomFamilyProgram::PERMUTATION && !traits.wholeSpace && plan.elements > 0 &&
      plan.permutationRows >= 2) {
    const PermutationPlan schedule(plan.permutationRows);
    result.staged = true;
    result.scratch.push_back(KernelScratch{plan.permutationRows, DataType::INT64});
    result.scratch.push_back(KernelScratch{plan.elements, plan.storage});
    if (schedule.power >= 1)
      result.scratch.push_back(KernelScratch{kPermutationMergeFields * schedule.units(1), DataType::INT64});
    const std::vector<RandomPermutationStage> parts = randomPermutationStages(plan);
    for (size_t part = 0; part < parts.size(); ++part) {
      const RandomPermutationStage& stage = parts[part];
      std::vector<int> scratch;
      switch (stage.phase) {
        case RandomPermutationPhase::IOTA:
        case RandomPermutationPhase::CHUNK: scratch = {kPermutationScratchRows}; break;
        case RandomPermutationPhase::MERGE:
        case RandomPermutationPhase::TAIL: scratch = {kPermutationScratchRows, kPermutationScratchState}; break;
        case RandomPermutationPhase::SNAPSHOT: scratch = {kPermutationScratchSnapshot}; break;
        case RandomPermutationPhase::GATHER: scratch = {kPermutationScratchRows, kPermutationScratchSnapshot}; break;
        case RandomPermutationPhase::COPY: break;
      }
      // The stages over rows or units form their own flat space; the stages over the elements address the output's
      // (randomPermutationStageSpace, the space the walk declares the stage's values in).
      const bool own = randomPermutationOwnSpace(stage);
      result.stages.push_back(KernelStage{static_cast<int>(part), -1, stage.positions, 0, scratch,
                                          own ? std::vector<LongType>{stage.positions} : std::vector<LongType>{}});
    }
    return result;
  }
  // Every position draws on its own: one positions stage over output 0 (a permutation of fewer than two rows is
  // its stage 0, the element copy; a whole-space lane runs the whole permutation as that one stage).
  KernelStage stage{plan.program == RandomFamilyProgram::PERMUTATION && !traits.wholeSpace &&
                        plan.elements > 0 ? 0 : -1,
                    -1, plan.elements, 0, {}};
  if (plan.program != RandomFamilyProgram::PERMUTATION && traits.stageRowsFromShapeTable && plan.elements > 0 &&
      !dispatch.slot.outputs.empty()) {
    bool hasShapeTable = false;
    for (size_t state = 0; state < dispatch.runtimeState.size(); ++state) {
      if (runtimeStateContent(dispatch, state) == RuntimeStateContent::SHAPE_TABLE) {
        hasShapeTable = true;
        break;
      }
    }
    if (hasShapeTable) {
      const int spaceArgument = static_cast<int>(dispatch.slot.inputs.size() + dispatch.runtimeState.size());
      for (size_t axis = 0; axis < dispatch.slot.outputs[0].shape.size(); ++axis) {
        stage.rowExtents.push_back(KernelStageExtent{spaceArgument, static_cast<int>(axis)});
      }
    }
  }
  result.stages.push_back(std::move(stage));
  return result;
}

void familyLaneTypes(FamilyTag<RowProgramKind::RANDOM_GENERATION>, const RowDispatch& dispatch,
                     const KernelStage& stage, LaneTypes& types) {
  if (isRandomPermutationRow(dispatch.row)) {
    const RandomFamilyPlan plan = randomFamilyPlanOf(dispatch);
    if (plan.program == RandomFamilyProgram::PERMUTATION) {
      // The stages over rows and units compute INT64 indices; the stages over the elements hold the storage's exact
      // copy type (FLOAT32 over HALF / BFLOAT16, the storage itself otherwise).
      const std::vector<RandomPermutationStage> parts = randomPermutationStages(plan);
      const bool indices = stage.part >= 0 && static_cast<size_t>(stage.part) < parts.size() &&
                           parts[static_cast<size_t>(stage.part)].phase != RandomPermutationPhase::COPY &&
                           parts[static_cast<size_t>(stage.part)].phase != RandomPermutationPhase::SNAPSHOT &&
                           parts[static_cast<size_t>(stage.part)].phase != RandomPermutationPhase::GATHER;
      types.storage = indices ? DataType::INT64 : plan.storage;
      types.compute = indices ? DataType::INT64
                              : floatAccumulatorOf(plan.storage, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
      return;
    }
  }
  // A 64-bit integer uniform computes on UINT32 words and moves 64-bit values only through CONVERT, WORDS_TO_64 and
  // HIGH_WORD_64 (wideIntegerRandomUniformProgram): its resting compute is the storage, never DOUBLE.
  if (dispatch.randomGeneration.ok() && dispatch.randomGeneration.kind == ConstantGenRngKind::UNIFORM &&
      !isRandomPermutationRow(dispatch.row) && DataTypeUtils::isZ(types.storage) && types.storage != DataType::BOOL &&
      DataTypeUtils::sizeOfElement(types.storage) == 8) {
    types.compute = types.storage;
    return;
  }
  // A DOUBLE-held Bernoulli trial with a scalar p computes on integer words and holds its 0 / 1 in
  // FLOAT32 (randomBernoulliWordsProgram): the lane binds no DOUBLE compute for it.
  if (dispatch.randomGeneration.ok() && dispatch.randomGeneration.kind == ConstantGenRngKind::BERNOULLI) {
    const RandomFamilyPlan plan = randomFamilyPlanOf(dispatch);
    if (plan.program == RandomFamilyProgram::BERNOULLI_WORDS) {
      types.compute = plan.compute;
      return;
    }
  }
  types.compute = randomFamilyComputeType(drawnStorageOf(dispatch, types.storage));
}

}  // namespace kernelspec
}  // namespace sd
