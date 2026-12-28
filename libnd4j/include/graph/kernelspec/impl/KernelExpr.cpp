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

#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ExprNodeCopy.h>
#include <graph/kernelspec/KernelExpr.h>
#include <array/DataTypeUtils.h>
#include <system/common.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <map>
#include <mutex>
#include <tuple>
#include <sstream>

namespace sd {
namespace kernelspec {

// The expression ordinal is part of the authored graph's identity. Extensions
// must not renumber any existing primitive, even when inserting a related op.
static_assert(
    static_cast<uint8_t>(ExprOp::INPUT) == 0 &&
    static_cast<uint8_t>(ExprOp::SCALAR_PARAM) == 1 &&
    static_cast<uint8_t>(ExprOp::CONST_F) == 2 &&
    static_cast<uint8_t>(ExprOp::NEG) == 3 &&
    static_cast<uint8_t>(ExprOp::ABS) == 4 &&
    static_cast<uint8_t>(ExprOp::EXP) == 5 &&
    static_cast<uint8_t>(ExprOp::LOG) == 6 &&
    static_cast<uint8_t>(ExprOp::SQRT) == 7 &&
    static_cast<uint8_t>(ExprOp::TANH) == 8 &&
    static_cast<uint8_t>(ExprOp::SIN) == 9 &&
    static_cast<uint8_t>(ExprOp::COS) == 10 &&
    static_cast<uint8_t>(ExprOp::ERF) == 11 &&
    static_cast<uint8_t>(ExprOp::FLOOR) == 12 &&
    static_cast<uint8_t>(ExprOp::CEIL) == 13 &&
    static_cast<uint8_t>(ExprOp::ROUND) == 14 &&
    static_cast<uint8_t>(ExprOp::NOT) == 15 &&
    static_cast<uint8_t>(ExprOp::ADD) == 16 &&
    static_cast<uint8_t>(ExprOp::SUB) == 17 &&
    static_cast<uint8_t>(ExprOp::MUL) == 18 &&
    static_cast<uint8_t>(ExprOp::DIV) == 19 &&
    static_cast<uint8_t>(ExprOp::POW) == 20 &&
    static_cast<uint8_t>(ExprOp::MIN) == 21 &&
    static_cast<uint8_t>(ExprOp::MAX) == 22 &&
    static_cast<uint8_t>(ExprOp::CMP_LT) == 23 &&
    static_cast<uint8_t>(ExprOp::CMP_LE) == 24 &&
    static_cast<uint8_t>(ExprOp::CMP_GT) == 25 &&
    static_cast<uint8_t>(ExprOp::CMP_GE) == 26 &&
    static_cast<uint8_t>(ExprOp::CMP_EQ) == 27 &&
    static_cast<uint8_t>(ExprOp::CMP_NE) == 28 &&
    static_cast<uint8_t>(ExprOp::AND) == 29 &&
    static_cast<uint8_t>(ExprOp::OR) == 30 &&
    static_cast<uint8_t>(ExprOp::SELECT) == 31 &&
    static_cast<uint8_t>(ExprOp::STORAGE_ROUND) == 32 &&
    static_cast<uint8_t>(ExprOp::EXPM1) == 33 &&
    static_cast<uint8_t>(ExprOp::LOG1P) == 34,
    "KernelExpr published primitive ordinals must remain stable");

int exprOpArity(ExprOp op) {
  switch (op) {
    case ExprOp::INPUT:
    case ExprOp::SCALAR_PARAM:
    case ExprOp::CONST_F:
    case ExprOp::POSITION_WORD:
    case ExprOp::BOUNDED_LOOP:
    case ExprOp::LOOP_CARRIED:
    case ExprOp::INPUT_SHIFTED:
    case ExprOp::OUTPUT_COORD:
    case ExprOp::OUTPUT_EXTENT:
    case ExprOp::INPUT_GATHER:
    case ExprOp::REDUCE_POSITION:
    case ExprOp::INPUT_EXTENT:
    case ExprOp::ARG_PARAM:
    case ExprOp::SCALAR_INTEGRAL:
      return 0;
    case ExprOp::NEG:
    case ExprOp::ABS:
    case ExprOp::EXP:
    case ExprOp::FAST_EXP:
    case ExprOp::FAST_EXP_APPROX:
    case ExprOp::LOG:
    case ExprOp::SQRT:
    case ExprOp::TANH:
    case ExprOp::SIN:
    case ExprOp::COS:
    case ExprOp::ERF:
    case ExprOp::FLOOR:
    case ExprOp::CEIL:
    case ExprOp::ROUND:
    case ExprOp::STORAGE_ROUND:
    case ExprOp::NOT:
    case ExprOp::EXPM1:
    case ExprOp::LOG1P:
    case ExprOp::ERFC:
    case ExprOp::RINT:
    case ExprOp::ASIN:
    case ExprOp::ACOS:
    case ExprOp::ATAN:
    case ExprOp::SINH:
    case ExprOp::COSH:
    case ExprOp::ASINH:
    case ExprOp::ACOSH:
    case ExprOp::ATANH:
    case ExprOp::TRUNC:
    case ExprOp::TAN:
    case ExprOp::BIT_NOT:
    case ExprOp::LGAMMA:
    case ExprOp::DIGAMMA:
    case ExprOp::LOOP_RESULT:
    case ExprOp::BITCAST:
    case ExprOp::TRUTH:
    case ExprOp::CONVERT:
    case ExprOp::SQRT_SEED:
    case ExprOp::LOG10:
    case ExprOp::LOG2:
    case ExprOp::INPUT_LAST_AXIS_AT:
    case ExprOp::HIGH_WORD_64:
      return 1;
    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::MUL:
    case ExprOp::DIV:
    case ExprOp::POW:
    case ExprOp::MIN:
    case ExprOp::MAX:
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
    case ExprOp::AND:
    case ExprOp::OR:
    case ExprOp::ATAN2:
    case ExprOp::FMOD:
    case ExprOp::BIT_AND:
    case ExprOp::BIT_OR:
    case ExprOp::BIT_XOR:
    case ExprOp::SHL:
    case ExprOp::SHR:
    case ExprOp::MUL_HI:
    case ExprOp::REMAINDER:
    case ExprOp::ROTL:
    case ExprOp::ROTR:
    case ExprOp::POLYGAMMA:
    case ExprOp::IGAMMA:
    case ExprOp::IGAMMAC:
    case ExprOp::EXP_SCALED:
    case ExprOp::WORDS_TO_64:
      return 2;
    case ExprOp::SELECT:
    case ExprOp::FMA:
      return 3;
  }
  return -1;
}

namespace {
// EmittingPrimitiveScope's record: the innermost primitive open when the
// exception now unwinding was thrown. `unwinding` is set by the first scope
// an exception leaves and cleared when the next primitive opens, so an outer
// scope the same exception leaves afterwards does not replace the innermost
// one, and an exception a lane caught and recovered from is not taken for the
// site of a later one.
struct EmissionFailurePrimitive {
  std::string text;
  bool unwinding = false;
};
// Single TLS block for KernelExpr emission scopes: collapses 3 separate
// __emutls_get_address lookups on Android (minSdk=28) into one anchor, and
// relaxed atomic counters bypass TLS altogether on the hot non-throwing,
// non-census EmittingPrimitiveScope path.
struct KernelExprTls {
  EmissionFailurePrimitive failure;
  // formatPrimitiveBindingReport's record. The engine is the probing lane's own
  // name, a string with static storage; null outside a probe.
  const char* emittingEngine = nullptr;
  bool operandCensusPhase = false;
};
std::atomic<int> g_activeEmittingEngineCount{0};
std::atomic<int> g_unwindingFailureCount{0};
KernelExprTls& kernelExprTls() {
  static thread_local KernelExprTls tls;
  return tls;
}
struct PrimitiveBindingCount {
  uint64_t operandCensus = 0;
  uint64_t elsewhere = 0;
};
// (engine, family, primitive, compute type)
using PrimitiveBindingKey = std::tuple<std::string, std::string, std::string, int>;
struct PrimitiveBindings {
  std::mutex mutex;
  std::map<PrimitiveBindingKey, PrimitiveBindingCount> counts;
};
PrimitiveBindings& primitiveBindings() {
  static PrimitiveBindings* bindings = new PrimitiveBindings();
  return *bindings;
}

void countPrimitiveBinding(const char* emittingEngine, bool operandCensusPhase, const char* family, const char* name,
                           DataType compute) {
  PrimitiveBindings& bindings = primitiveBindings();
  PrimitiveBindingKey key(emittingEngine, family, name, static_cast<int>(compute));
  std::lock_guard<std::mutex> lock(bindings.mutex);
  PrimitiveBindingCount& count = bindings.counts[std::move(key)];
  if (operandCensusPhase) ++count.operandCensus;
  else ++count.elsewhere;
}
}  // namespace

EmittingPrimitiveScope::EmittingPrimitiveScope(const char* family, const char* name, DataType compute,
                                               int integerWidth) noexcept
    : family_(family),
      name_(name),
      compute_(compute),
      integerWidth_(integerWidth),
      uncaught_(std::uncaught_exceptions()) {
  if (g_unwindingFailureCount.load(std::memory_order_relaxed) == 0 &&
      g_activeEmittingEngineCount.load(std::memory_order_relaxed) == 0) {
    return;
  }
  auto& tls = kernelExprTls();
  if (tls.failure.unwinding) {
    tls.failure.unwinding = false;
    g_unwindingFailureCount.fetch_sub(1, std::memory_order_relaxed);
  }
  if (tls.emittingEngine == nullptr) return;
  // A count is a diagnostic: failing to record one never fails the emission.
  try {
    countPrimitiveBinding(tls.emittingEngine, tls.operandCensusPhase, family, name, compute);
  } catch (...) {
  }
}

EmittingEngineScope::EmittingEngineScope(const char* engine) noexcept : previous_(kernelExprTls().emittingEngine) {
  if (previous_ == nullptr && engine != nullptr) {
    g_activeEmittingEngineCount.fetch_add(1, std::memory_order_relaxed);
  } else if (previous_ != nullptr && engine == nullptr) {
    g_activeEmittingEngineCount.fetch_sub(1, std::memory_order_relaxed);
  }
  kernelExprTls().emittingEngine = engine;
}
EmittingEngineScope::~EmittingEngineScope() {
  auto& tls = kernelExprTls();
  const char* cur = tls.emittingEngine;
  if (cur != nullptr && previous_ == nullptr) {
    g_activeEmittingEngineCount.fetch_sub(1, std::memory_order_relaxed);
  } else if (cur == nullptr && previous_ != nullptr) {
    g_activeEmittingEngineCount.fetch_add(1, std::memory_order_relaxed);
  }
  tls.emittingEngine = previous_;
}

OperandCensusPhaseScope::OperandCensusPhaseScope() noexcept : previous_(kernelExprTls().operandCensusPhase) {
  kernelExprTls().operandCensusPhase = true;
}
OperandCensusPhaseScope::~OperandCensusPhaseScope() { kernelExprTls().operandCensusPhase = previous_; }

std::string formatPrimitiveBindingReport() {
  PrimitiveBindings& bindings = primitiveBindings();
  std::ostringstream out;
  size_t operandCensusOnly = 0;
  uint64_t operandCensusEmissions = 0, elsewhereEmissions = 0;
  std::lock_guard<std::mutex> lock(bindings.mutex);
  for (const auto& entry : bindings.counts) {
    const PrimitiveBindingCount& count = entry.second;
    out << "PRIMITIVE_BINDING " << std::get<0>(entry.first) << ' ' << std::get<1>(entry.first) << ' '
        << std::get<2>(entry.first) << " compute="
        << DataTypeUtils::asString(static_cast<DataType>(std::get<3>(entry.first)))
        << " operandCensus=" << count.operandCensus << " elsewhere=" << count.elsewhere << '\n';
    if (count.elsewhere == 0) ++operandCensusOnly;
    operandCensusEmissions += count.operandCensus;
    elsewhereEmissions += count.elsewhere;
  }
  out << "PRIMITIVE_BINDING_TOTAL bindings=" << bindings.counts.size() << " operandCensusOnly=" << operandCensusOnly
      << " operandCensusEmissions=" << operandCensusEmissions << " elsewhereEmissions=" << elsewhereEmissions << '\n';
  return out.str();
}

EmittingPrimitiveScope::~EmittingPrimitiveScope() {
  if (std::uncaught_exceptions() <= uncaught_) return;
  auto& tls = kernelExprTls();
  if (tls.failure.unwinding) return;
  tls.failure.unwinding = true;
  g_unwindingFailureCount.fetch_add(1, std::memory_order_relaxed);
  // The record is a diagnostic: an allocation failure while building it is
  // dropped, never thrown from a destructor during unwinding.
  try {
    std::string text = std::string(family_) + " " + name_ + " compute=" + DataTypeUtils::asString(compute_);
    if (integerWidth_ != 0) text += " integral";
    tls.failure.text = std::move(text);
  } catch (...) {
  }
}

std::string takeEmissionFailurePrimitive() {
  auto& tls = kernelExprTls();
  std::string text = std::move(tls.failure.text);
  if (tls.failure.unwinding) {
    tls.failure.unwinding = false;
    g_unwindingFailureCount.fetch_sub(1, std::memory_order_relaxed);
  }
  tls.failure.text.clear();
  return text;
}

const char* exprOpName(ExprOp op) {
  switch (op) {
    case ExprOp::INPUT: return "input";
    case ExprOp::SCALAR_PARAM: return "scalar";
    case ExprOp::CONST_F: return "const";
    case ExprOp::NEG: return "neg";
    case ExprOp::ABS: return "abs";
    case ExprOp::EXP: return "exp";
    case ExprOp::FAST_EXP: return "fast_exp";
    case ExprOp::FAST_EXP_APPROX: return "fast_exp_approx";
    case ExprOp::LOG: return "log";
    case ExprOp::SQRT: return "sqrt";
    case ExprOp::TANH: return "tanh";
    case ExprOp::SIN: return "sin";
    case ExprOp::COS: return "cos";
    case ExprOp::ERF: return "erf";
    case ExprOp::FLOOR: return "floor";
    case ExprOp::CEIL: return "ceil";
    case ExprOp::ROUND: return "round";
    case ExprOp::STORAGE_ROUND: return "storage_round";
    case ExprOp::EXPM1: return "expm1";
    case ExprOp::LOG1P: return "log1p";
    case ExprOp::ERFC: return "erfc";
    case ExprOp::ATAN2: return "atan2";
    case ExprOp::FMOD: return "fmod";
    case ExprOp::RINT: return "rint";
    case ExprOp::ASIN: return "asin";
    case ExprOp::ACOS: return "acos";
    case ExprOp::ATAN: return "atan";
    case ExprOp::SINH: return "sinh";
    case ExprOp::COSH: return "cosh";
    case ExprOp::ASINH: return "asinh";
    case ExprOp::ACOSH: return "acosh";
    case ExprOp::ATANH: return "atanh";
    case ExprOp::TRUNC: return "trunc";
    case ExprOp::TAN: return "tan";
    case ExprOp::BIT_AND: return "bit_and";
    case ExprOp::BIT_OR: return "bit_or";
    case ExprOp::BIT_XOR: return "bit_xor";
    case ExprOp::BIT_NOT: return "bit_not";
    case ExprOp::SHL: return "shl";
    case ExprOp::SHR: return "shr";
    case ExprOp::MUL_HI: return "mul_hi";
    case ExprOp::POSITION_WORD: return "position_word";
    case ExprOp::OUTPUT_COORD: return "output_coord";
    case ExprOp::REMAINDER: return "remainder";
    case ExprOp::ROTL: return "rotl";
    case ExprOp::ROTR: return "rotr";
    case ExprOp::LGAMMA: return "lgamma";
    case ExprOp::DIGAMMA: return "digamma";
    case ExprOp::POLYGAMMA: return "polygamma";
    case ExprOp::IGAMMA: return "igamma";
    case ExprOp::IGAMMAC: return "igammac";
    case ExprOp::BOUNDED_LOOP: return "bounded_loop";
    case ExprOp::LOOP_RESULT: return "loop_result";
    case ExprOp::LOOP_CARRIED: return "loop_carried";
    case ExprOp::INPUT_SHIFTED: return "input_shifted";
    case ExprOp::INPUT_GATHER: return "input_gather";
    case ExprOp::REDUCE_POSITION: return "reduce_position";
    case ExprOp::BITCAST: return "bitcast";
    case ExprOp::TRUTH: return "truth";
    case ExprOp::NOT: return "not";
    case ExprOp::ADD: return "add";
    case ExprOp::SUB: return "sub";
    case ExprOp::MUL: return "mul";
    case ExprOp::DIV: return "div";
    case ExprOp::POW: return "pow";
    case ExprOp::MIN: return "min";
    case ExprOp::MAX: return "max";
    case ExprOp::CMP_LT: return "lt";
    case ExprOp::CMP_LE: return "le";
    case ExprOp::CMP_GT: return "gt";
    case ExprOp::CMP_GE: return "ge";
    case ExprOp::CMP_EQ: return "eq";
    case ExprOp::CMP_NE: return "ne";
    case ExprOp::AND: return "and";
    case ExprOp::OR: return "or";
    case ExprOp::SELECT: return "select";
    case ExprOp::EXP_SCALED: return "exp_scaled";
    case ExprOp::FMA: return "fma";
    case ExprOp::CONVERT: return "convert";
    case ExprOp::SQRT_SEED: return "sqrt_seed";
    case ExprOp::OUTPUT_EXTENT: return "output_extent";
    case ExprOp::LOG10: return "log10";
    case ExprOp::LOG2: return "log2";
    case ExprOp::INPUT_LAST_AXIS_AT: return "input_last_axis_at";
    case ExprOp::INPUT_EXTENT: return "input_extent";
    case ExprOp::ARG_PARAM: return "arg_param";
    case ExprOp::SCALAR_INTEGRAL: return "scalar_integral";
    case ExprOp::WORDS_TO_64: return "words_to_64";
    case ExprOp::HIGH_WORD_64: return "high_word_64";
  }
  return "?";
}

bool exprOpIsBooleanProducing(ExprOp op) {
  switch (op) {
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
    case ExprOp::AND:
    case ExprOp::OR:
    case ExprOp::NOT:
    case ExprOp::TRUTH:
      return true;
    case ExprOp::ERFC:
    case ExprOp::ATAN2:
    case ExprOp::FMOD:
    case ExprOp::RINT:
    case ExprOp::ASIN:
    case ExprOp::ACOS:
    case ExprOp::ATAN:
    case ExprOp::SINH:
    case ExprOp::COSH:
    case ExprOp::ASINH:
    case ExprOp::ACOSH:
    case ExprOp::ATANH:
    case ExprOp::TRUNC:
    case ExprOp::TAN:
    case ExprOp::REMAINDER:
    case ExprOp::ROTL:
    case ExprOp::ROTR:
      return false;
    default:
      return false;
  }
}

bool exprOpIsIntegralOnly(ExprOp op) {
  switch (op) {
    case ExprOp::BIT_AND:
    case ExprOp::BIT_OR:
    case ExprOp::BIT_XOR:
    case ExprOp::BIT_NOT:
    case ExprOp::SHL:
    case ExprOp::SHR:
    case ExprOp::MUL_HI:
    case ExprOp::POSITION_WORD:
    case ExprOp::ROTL:
    case ExprOp::ROTR:
    case ExprOp::WORDS_TO_64:
    case ExprOp::HIGH_WORD_64:
      return true;
    default:
      return false;
  }
}

bool exprOpHasIntegralMeaning(ExprOp op) {
  if (exprOpIsIntegralOnly(op)) return true;
  switch (op) {
    case ExprOp::INPUT:
    case ExprOp::INPUT_SHIFTED:
    case ExprOp::OUTPUT_COORD:
    case ExprOp::OUTPUT_EXTENT:
    case ExprOp::INPUT_GATHER:
    case ExprOp::INPUT_LAST_AXIS_AT:
    case ExprOp::INPUT_EXTENT:
    case ExprOp::ARG_PARAM:
    case ExprOp::SCALAR_INTEGRAL:
    case ExprOp::REDUCE_POSITION:
    case ExprOp::BITCAST:
    case ExprOp::CONVERT:
    case ExprOp::TRUTH:
    case ExprOp::SCALAR_PARAM:
    case ExprOp::CONST_F:
    case ExprOp::NEG:
    case ExprOp::ABS:
    case ExprOp::FLOOR:
    case ExprOp::CEIL:
    case ExprOp::ROUND:
    case ExprOp::RINT:
    case ExprOp::TRUNC:
    case ExprOp::STORAGE_ROUND:
    case ExprOp::NOT:
    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::MUL:
    case ExprOp::DIV:
    case ExprOp::FMOD:
    case ExprOp::REMAINDER:
    case ExprOp::MIN:
    case ExprOp::MAX:
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
    case ExprOp::AND:
    case ExprOp::OR:
    case ExprOp::SELECT:
      return true;
    default:
      return false;
  }
}

Expr ExprGraph::push(ExprNode node) {
  nodes_.push_back(node);
  return Expr(this, static_cast<int32_t>(nodes_.size()) - 1);
}

Expr ExprGraph::input(int32_t i) {
  ExprNode n;
  n.op = ExprOp::INPUT;
  n.index = i;
  return push(n);
}

Expr ExprGraph::inputShifted(int32_t i, int32_t offset) {
  ExprNode n;
  n.op = ExprOp::INPUT_SHIFTED;
  n.index = i;
  n.f = static_cast<double>(offset);
  return push(n);
}

std::vector<std::pair<int32_t, int64_t>> collectInputShiftedUses(const ExprGraph& body) {
  std::vector<std::pair<int32_t, int64_t>> uses;
  for (const ExprNode& n : body.nodes()) {
    if (n.op != ExprOp::INPUT_SHIFTED) continue;
    const std::pair<int32_t, int64_t> use{n.index, static_cast<int64_t>(n.f)};
    if (std::find(uses.begin(), uses.end(), use) == uses.end()) uses.push_back(use);
  }
  return uses;
}

Expr ExprGraph::scalarParam(int32_t i) {
  ExprNode n;
  n.op = ExprOp::SCALAR_PARAM;
  n.index = i;
  return push(n);
}

Expr ExprGraph::c(double value) {
  ExprNode n;
  n.op = ExprOp::CONST_F;
  n.f = value;
  return push(n);
}

Expr ExprGraph::positionWord(int32_t word) {
  ExprNode n;
  n.op = ExprOp::POSITION_WORD;
  n.index = word;
  return push(n);
}

Expr ExprGraph::outputCoord(int32_t axis) {
  ExprNode n;
  n.op = ExprOp::OUTPUT_COORD;
  n.index = axis;
  return push(n);
}

Expr ExprGraph::outputExtent(int32_t axis) {
  ExprNode n;
  n.op = ExprOp::OUTPUT_EXTENT;
  n.index = axis;
  return push(n);
}

Expr ExprGraph::reducePosition() {
  ExprNode n;
  n.op = ExprOp::REDUCE_POSITION;
  return push(n);
}

Expr ExprGraph::inputLastAxisAt(int32_t i, Expr lastCoordinate) {
  if (lastCoordinate.graph() != this) {
    THROW_EXCEPTION("kernelspec: input_last_axis_at coordinate belongs to a different ExprGraph");
    return {};
  }
  ExprNode n;
  n.op = ExprOp::INPUT_LAST_AXIS_AT;
  n.index = i;
  n.a = lastCoordinate.index();
  return push(n);
}

Expr ExprGraph::inputExtent(int32_t i, int32_t axis) {
  ExprNode n;
  n.op = ExprOp::INPUT_EXTENT;
  n.index = i;
  n.f = static_cast<double>(axis);
  return push(n);
}

Expr ExprGraph::argParam(ExprArgSource source, int32_t k) {
  ExprNode n;
  n.op = ExprOp::ARG_PARAM;
  n.index = k;
  n.f = static_cast<double>(static_cast<int32_t>(source));
  return push(n);
}

Expr ExprGraph::scalarIntegral(int32_t j) {
  ExprNode n;
  n.op = ExprOp::SCALAR_INTEGRAL;
  n.index = j;
  return push(n);
}

Expr ExprGraph::inputGather(int32_t inputOrdinal, const std::vector<Expr>& axisCoords) {
  for (const Expr& e : axisCoords) {
    if (e.graph() != this) {
      THROW_EXCEPTION("kernelspec: input_gather axis coordinate belongs to a different ExprGraph");
      return {};
    }
  }
  ExprGather gather;
  gather.inputOrdinal = inputOrdinal;
  gather.axisValues.reserve(axisCoords.size());
  for (const Expr& e : axisCoords) gather.axisValues.push_back(e.index());
  ExprNode n;
  n.op = ExprOp::INPUT_GATHER;
  n.index = static_cast<int32_t>(gathers_.size());
  gathers_.push_back(std::move(gather));
  return push(n);
}

Expr ExprGraph::convert(Expr a, DataType to) {
  if (a.graph() != this) {
    THROW_EXCEPTION("kernelspec: operand belongs to a different ExprGraph");
    return {};
  }
  ExprNode n;
  n.op = ExprOp::CONVERT;
  n.a = a.index();
  n.index = static_cast<int32_t>(to);
  return push(n);
}

Expr ExprGraph::unary(ExprOp op, Expr a) {
  if (a.graph() != this) {
    THROW_EXCEPTION("kernelspec: operand belongs to a different ExprGraph");
    return {};
  }
  ExprNode n;
  n.op = op;
  n.a = a.index();
  return push(n);
}

Expr ExprGraph::binary(ExprOp op, Expr a, Expr b) {
  if (a.graph() != this || b.graph() != this) {
    THROW_EXCEPTION("kernelspec: operand belongs to a different ExprGraph");
    return {};
  }
  ExprNode n;
  n.op = op;
  n.a = a.index();
  n.b = b.index();
  return push(n);
}

Expr ExprGraph::ternary(ExprOp op, Expr a, Expr b, Expr c) {
  if (a.graph() != this || b.graph() != this || c.graph() != this) {
    THROW_EXCEPTION("kernelspec: operand belongs to a different ExprGraph");
    return {};
  }
  ExprNode n;
  n.op = op;
  n.a = a.index();
  n.b = b.index();
  n.c = c.index();
  return push(n);
}

Expr ExprGraph::boundedLoop(int64_t cap, const std::vector<Expr>& initial, ExprGraph&& body) {
  for (const Expr& e : initial) {
    if (e.graph() != this) {
      THROW_EXCEPTION("kernelspec: bounded_loop initial value belongs to a different ExprGraph");
      return {};
    }
  }
  auto loop = std::make_shared<ExprLoopBody>();
  loop->cap = cap;
  loop->initialValues.reserve(initial.size());
  for (const Expr& e : initial) loop->initialValues.push_back(e.index());
  loop->body = std::move(body);
  ExprNode n;
  n.op = ExprOp::BOUNDED_LOOP;
  n.index = static_cast<int32_t>(loops_.size());
  loops_.push_back(std::move(loop));
  return push(n);
}

Expr ExprGraph::loopResult(Expr loop, int32_t slot) {
  if (loop.graph() != this) {
    THROW_EXCEPTION("kernelspec: loop_result operand belongs to a different ExprGraph");
    return {};
  }
  ExprNode n;
  n.op = ExprOp::LOOP_RESULT;
  n.a = loop.index();
  n.index = slot;
  return push(n);
}

Expr ExprGraph::loopCarried(int32_t slot, bool isBoolean) {
  if (slot >= 0) {
    if (static_cast<size_t>(slot) >= loopCarriedBoolean_.size()) loopCarriedBoolean_.resize(static_cast<size_t>(slot) + 1, 0);
    loopCarriedBoolean_[static_cast<size_t>(slot)] = isBoolean ? 1 : 0;
  }
  ExprNode n;
  n.op = ExprOp::LOOP_CARRIED;
  n.index = slot;
  return push(n);
}

const ExprLoopBody& ExprGraph::loopBody(int32_t boundedLoopNodeIndex) const {
  const ExprNode& n = nodes_[static_cast<size_t>(boundedLoopNodeIndex)];
  return *loops_[static_cast<size_t>(n.index)];
}

const ExprGather& ExprGraph::gatherInfo(int32_t inputGatherNodeIndex) const {
  const ExprNode& n = nodes_[static_cast<size_t>(inputGatherNodeIndex)];
  return gathers_[static_cast<size_t>(n.index)];
}

Expr copyExprNode(ExprGraph& out, const ExprGraph& src, int32_t i, const std::function<Expr(int32_t)>& operand,
                  const std::function<ExprGraph(const ExprGraph&)>& loopBody,
                  const std::function<int32_t(int32_t)>& inputOf) {
  const ExprNode& node = src.nodes()[static_cast<size_t>(i)];
  const auto tensorInput = [&inputOf](int32_t ordinal) { return inputOf ? inputOf(ordinal) : ordinal; };
  switch (node.op) {
    case ExprOp::INPUT: return out.input(tensorInput(node.index));
    case ExprOp::INPUT_SHIFTED: return out.inputShifted(tensorInput(node.index), static_cast<int32_t>(node.f));
    case ExprOp::SCALAR_PARAM: return out.scalarParam(node.index);
    case ExprOp::CONST_F: {
      Expr e = out.c(node.f);
      if (node.positionCarrierConst) out.markPositionCarrierConst(e);  // part of the literal
      if (node.computeCastConst) out.markComputeCastConst(e);          // so is its compute-type cast
      return e;
    }
    case ExprOp::POSITION_WORD: return out.positionWord(node.index);
    case ExprOp::OUTPUT_COORD: return out.outputCoord(node.index);
    case ExprOp::OUTPUT_EXTENT: return out.outputExtent(node.index);
    case ExprOp::REDUCE_POSITION: return out.reducePosition();
    case ExprOp::INPUT_LAST_AXIS_AT: return out.inputLastAxisAt(tensorInput(node.index), operand(node.a));
    case ExprOp::INPUT_EXTENT: return out.inputExtent(tensorInput(node.index), exprInputExtentSelector(node));
    case ExprOp::ARG_PARAM: return out.argParam(exprArgSource(node), node.index);
    case ExprOp::SCALAR_INTEGRAL: return out.scalarIntegral(node.index);
    case ExprOp::INPUT_GATHER: {
      const ExprGather& gather = src.gatherInfo(i);
      std::vector<Expr> axisCoords;
      axisCoords.reserve(gather.axisValues.size());
      for (int32_t axisNode : gather.axisValues) axisCoords.push_back(operand(axisNode));
      return out.inputGather(tensorInput(gather.inputOrdinal), axisCoords);
    }
    case ExprOp::BOUNDED_LOOP: {
      const ExprLoopBody& loopDef = src.loopBody(i);
      std::vector<Expr> initial;
      initial.reserve(loopDef.initialValues.size());
      for (int32_t srcIndex : loopDef.initialValues) initial.push_back(operand(srcIndex));
      return out.boundedLoop(loopDef.cap, initial, loopBody(loopDef.body));
    }
    case ExprOp::LOOP_RESULT: return out.loopResult(operand(node.a), node.index);
    case ExprOp::LOOP_CARRIED: return out.loopCarried(node.index, src.loopCarriedIsBoolean(node.index));
    case ExprOp::CONVERT: return out.convert(operand(node.a), exprConvertTarget(node));
    default: break;
  }
  // Every op with a payload is handled above; an unhandled one would be
  // rebuilt without it, so it fails closed instead.
  if (node.index >= 0 || node.f != 0.0) {
    const std::string message =
        std::string("kernelspec: copyExprNode has no payload copy for ") + exprOpName(node.op);
    THROW_EXCEPTION(message.c_str());
  }
  switch (exprOpArity(node.op)) {
    case 1: return out.unary(node.op, operand(node.a));
    case 2: return out.binary(node.op, operand(node.a), operand(node.b));
    case 3: return out.ternary(node.op, operand(node.a), operand(node.b), operand(node.c));
    default: {
      const std::string message = std::string("kernelspec: copyExprNode: unexpected arity for ") + exprOpName(node.op);
      THROW_EXCEPTION(message.c_str());
    }
  }
  return {};
}

ExprGraph copyLoopBodyVerbatim(const ExprGraph& body) { return body; }

ExprGraph renumberExprInputs(const ExprGraph& src, const std::function<int32_t(int32_t)>& inputOf) {
  ExprGraph out;
  const auto& nodes = src.nodes();
  std::vector<Expr> mapped(nodes.size());
  const auto operand = [&mapped](int32_t k) { return mapped[static_cast<size_t>(k)]; };
  const auto loopBody = [&inputOf](const ExprGraph& body) { return renumberExprInputs(body, inputOf); };
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    mapped[i] = copyExprNode(out, src, static_cast<int32_t>(i), operand, loopBody, inputOf);
    out.setNodePolicy(mapped[i], node.computeType, node.noContraction);
  }
  if (src.outputCount() == 0) return out;
  out.setRoot(mapped[static_cast<size_t>(src.rootIndex())]);
  for (int32_t k = 1; k < src.outputCount(); ++k) out.addOutput(mapped[static_cast<size_t>(src.outputIndex(k))]);
  return out;
}

bool exprGraphReadsOperands(const ExprGraph& graph) {
  const auto& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    switch (nodes[i].op) {
      case ExprOp::INPUT:
      case ExprOp::INPUT_SHIFTED:
      case ExprOp::INPUT_GATHER:
      case ExprOp::INPUT_LAST_AXIS_AT:
      case ExprOp::SCALAR_PARAM:
      // Values of the call, like SCALAR_PARAM: never a constant of the graph.
      case ExprOp::INPUT_EXTENT:
      case ExprOp::ARG_PARAM:
      case ExprOp::SCALAR_INTEGRAL:
        return true;
      case ExprOp::BOUNDED_LOOP:
        if (exprGraphReadsOperands(graph.loopBody(static_cast<int32_t>(i)).body)) return true;
        break;
      default: break;
    }
  }
  return false;
}

void ExprGraph::setRoot(Expr root) {
  if (root.graph() != this) {
    THROW_EXCEPTION("kernelspec: root belongs to a different ExprGraph");
    return;
  }
  root_ = root.index();
}

void ExprGraph::setNodePolicy(Expr node, DataType computeType, bool noContraction) {
  if (node.graph() != this || node.index() < 0 || static_cast<size_t>(node.index()) >= nodes_.size() ||
      (computeType != DataType::UNKNOWN && !elementTypeInfo(computeType).known()))
    THROW_EXCEPTION("kernelspec: invalid expression primitive policy");
  auto& target = nodes_[static_cast<size_t>(node.index())];
  target.computeType = computeType;
  target.noContraction = noContraction;
}

void ExprGraph::markPositionCarrierConst(Expr node) {
  if (node.graph() != this || node.index() < 0 || static_cast<size_t>(node.index()) >= nodes_.size() ||
      nodes_[static_cast<size_t>(node.index())].op != ExprOp::CONST_F)
    THROW_EXCEPTION("kernelspec: markPositionCarrierConst needs this graph's own CONST_F node");
  nodes_[static_cast<size_t>(node.index())].positionCarrierConst = true;
}

void ExprGraph::markComputeCastConst(Expr node) {
  if (node.graph() != this || node.index() < 0 || static_cast<size_t>(node.index()) >= nodes_.size() ||
      nodes_[static_cast<size_t>(node.index())].op != ExprOp::CONST_F)
    THROW_EXCEPTION("kernelspec: markComputeCastConst needs this graph's own CONST_F node");
  nodes_[static_cast<size_t>(node.index())].computeCastConst = true;
}

void ExprGraph::addOutput(Expr output) {
  if (output.graph() != this) {
    THROW_EXCEPTION("kernelspec: output belongs to a different ExprGraph");
    return;
  }
  if (root_ < 0) {
    THROW_EXCEPTION("kernelspec: set the root (output 0) before further outputs");
    return;
  }
  extraOutputs_.push_back(output.index());
}

int32_t ExprGraph::inputArity() const {
  int32_t arity = 0;
  for (const auto& n : nodes_)
    if (n.op == ExprOp::INPUT && n.index + 1 > arity) arity = n.index + 1;
  return arity;
}

int32_t ExprGraph::scalarArity() const {
  int32_t arity = 0;
  for (const auto& n : nodes_)
    if (n.op == ExprOp::SCALAR_PARAM && n.index + 1 > arity) arity = n.index + 1;
  return arity;
}

std::string ExprGraph::validate() const {
  if (nodes_.empty()) return "expression graph is empty";
  if (root_ < 0 || root_ >= static_cast<int32_t>(nodes_.size())) return "root is unset or out of range";
  for (size_t k = 0; k < extraOutputs_.size(); k++)
    if (extraOutputs_[k] < 0 || extraOutputs_[k] >= static_cast<int32_t>(nodes_.size()))
      return "output " + std::to_string(k + 1) + " is out of range";

  // A node's value is boolean when its op produces one, or when it is a select
  // between two boolean branches (the type the emitter plan gives it).
  // Stack-allocate for graphs <= 64 nodes (99.9% of built-in KernelSpec bodies)
  // to avoid heap malloc/free on every ExprGraph::validate() call.
  constexpr size_t kInlineBooleanNodes = 64;
  uint8_t inlineBoolean[kInlineBooleanNodes]{};
  std::vector<uint8_t> heapBoolean;
  uint8_t* const boolean =
      nodes_.size() <= kInlineBooleanNodes
          ? inlineBoolean
          : (heapBoolean.assign(nodes_.size(), 0), heapBoolean.data());
  for (size_t i = 0; i < nodes_.size(); i++) {
    const auto& n = nodes_[i];
    const int arity = exprOpArity(n.op);
    if (arity < 0) return "node " + std::to_string(i) + ": unknown op";
    if (n.computeType != DataType::UNKNOWN && !elementTypeInfo(n.computeType).known())
      return "node " + std::to_string(i) + ": invalid compute scope";

    const int32_t children[3] = {n.a, n.b, n.c};
    for (int k = 0; k < 3; k++) {
      if (k < arity) {
        if (children[k] < 0 || children[k] >= static_cast<int32_t>(i))
          return "node " + std::to_string(i) + " (" + exprOpName(n.op) +
                 "): child " + std::to_string(k) + " is unset or a forward reference";
      } else if (children[k] != -1) {
        return "node " + std::to_string(i) + " (" + exprOpName(n.op) + "): too many operands";
      }
    }

    switch (n.op) {
      case ExprOp::INPUT:
      case ExprOp::SCALAR_PARAM:
        if (n.index < 0)
          return "node " + std::to_string(i) + ": negative " + std::string(exprOpName(n.op)) + " ordinal";
        break;
      case ExprOp::INPUT_SHIFTED:
        if (n.index < 0)
          return "node " + std::to_string(i) + ": negative " + std::string(exprOpName(n.op)) + " ordinal";
        if (std::isnan(n.f))
          return "node " + std::to_string(i) + ": NaN input_shifted offset";
        break;
      case ExprOp::INPUT_LAST_AXIS_AT:
        if (n.index < 0)
          return "node " + std::to_string(i) + ": negative " + std::string(exprOpName(n.op)) + " ordinal";
        if (boolean[static_cast<size_t>(n.a)])
          return "node " + std::to_string(i) + ": input_last_axis_at coordinate must be numeric";
        break;
      case ExprOp::INPUT_EXTENT:
        if (n.index < 0)
          return "node " + std::to_string(i) + ": negative " + std::string(exprOpName(n.op)) + " ordinal";
        if (std::isnan(n.f) || n.f != std::floor(n.f) || n.f < static_cast<double>(INT32_MIN) ||
            n.f > static_cast<double>(INT32_MAX))
          return "node " + std::to_string(i) + ": input_extent selector must be an axis, numel or rank";
        break;
      case ExprOp::ARG_PARAM:
        if (n.index < 0)
          return "node " + std::to_string(i) + ": negative " + std::string(exprOpName(n.op)) + " ordinal";
        if (n.f != static_cast<double>(static_cast<int32_t>(ExprArgSource::IARG)) &&
            n.f != static_cast<double>(static_cast<int32_t>(ExprArgSource::BARG)) &&
            !(n.f == std::floor(n.f) && exprArgSourceIsSliceWindow(static_cast<int32_t>(n.f))))
          return "node " + std::to_string(i) + ": arg_param source must be IARG, BARG or a SLICE_WINDOW value";
        break;
      case ExprOp::SCALAR_INTEGRAL:
        if (n.index < 0)
          return "node " + std::to_string(i) + ": negative " + std::string(exprOpName(n.op)) + " ordinal";
        if (n.f != 0.0)
          return "node " + std::to_string(i) + ": scalar_integral carries no payload beyond its slot";
        break;
      case ExprOp::POSITION_WORD:
        if (n.index < 0 || n.index > 1)
          return "node " + std::to_string(i) + ": position_word index must be 0 (low) or 1 (high)";
        break;
      case ExprOp::CONST_F:
        if (std::isnan(n.f))
          return "node " + std::to_string(i) + ": NaN constant";
        break;
      case ExprOp::STORAGE_ROUND:
        if (boolean[n.a])
          return "storage_round requires a numeric operand";
        break;
      case ExprOp::AND:
      case ExprOp::OR:
        if (!boolean[n.a] || !boolean[n.b])
          return "node " + std::to_string(i) + " (" + exprOpName(n.op) + "): operands must be boolean";
        break;
      case ExprOp::NOT:
        if (!boolean[n.a])
          return "node " + std::to_string(i) + " (not): operand must be boolean";
        break;
      case ExprOp::TRUTH:
        if (boolean[n.a])
          return "node " + std::to_string(i) + " (truth): operand must be numeric";
        break;
      case ExprOp::SELECT:
        if (!boolean[n.a]) return "node " + std::to_string(i) + " (select): condition must be boolean";
        if (boolean[n.b] != boolean[n.c])
          return "node " + std::to_string(i) + " (select): one boolean and one numeric branch";
        break;
      case ExprOp::BOUNDED_LOOP: {
        if (n.index < 0 || static_cast<size_t>(n.index) >= loops_.size())
          return "node " + std::to_string(i) + ": bounded_loop index is out of range";
        const ExprLoopBody& loop = *loops_[static_cast<size_t>(n.index)];
        if (loop.cap <= 0) return "node " + std::to_string(i) + ": bounded_loop cap must be positive";
        const int32_t carried = static_cast<int32_t>(loop.initialValues.size());
        if (loop.body.outputCount() != carried + 1)
          return "node " + std::to_string(i) +
                 ": bounded_loop body must produce one output per carried value plus a trailing "
                 "boolean continue flag";
        for (int32_t v : loop.initialValues)
          if (v < 0 || v >= static_cast<int32_t>(i))
            return "node " + std::to_string(i) + ": bounded_loop initial value is unset or a forward reference";
        for (const ExprNode& bn : loop.body.nodes())
          if (bn.op == ExprOp::LOOP_CARRIED && (bn.index < 0 || bn.index >= carried))
            return "node " + std::to_string(i) + ": bounded_loop body loop_carried slot is out of range";
        const std::string bodyError = loop.body.validate();
        if (!bodyError.empty()) return "node " + std::to_string(i) + ": bounded_loop body: " + bodyError;
        break;
      }
      case ExprOp::LOOP_RESULT: {
        const ExprNode& loopNode = nodes_[static_cast<size_t>(n.a)];
        if (loopNode.op != ExprOp::BOUNDED_LOOP)
          return "node " + std::to_string(i) + ": loop_result's operand must be a bounded_loop node";
        const ExprLoopBody& loop = *loops_[static_cast<size_t>(loopNode.index)];
        if (n.index < 0 || static_cast<size_t>(n.index) >= loop.initialValues.size())
          return "node " + std::to_string(i) + ": loop_result slot is out of range";
        break;
      }
      case ExprOp::INPUT_GATHER: {
        if (n.index < 0 || static_cast<size_t>(n.index) >= gathers_.size())
          return "node " + std::to_string(i) + ": input_gather index is out of range";
        const ExprGather& gather = gathers_[static_cast<size_t>(n.index)];
        if (gather.inputOrdinal < 0)
          return "node " + std::to_string(i) + ": input_gather has a negative input ordinal";
        for (int32_t v : gather.axisValues) {
          if (v < 0 || v >= static_cast<int32_t>(i))
            return "node " + std::to_string(i) + ": input_gather axis coordinate is unset or a forward reference";
          if (boolean[static_cast<size_t>(v)])
            return "node " + std::to_string(i) + ": input_gather axis coordinate must be numeric";
        }
        break;
      }
      case ExprOp::LOOP_CARRIED:
        if (n.index < 0)
          return "node " + std::to_string(i) + ": negative loop_carried slot";
        break;
      default:
        break;
    }

    if (exprOpIsIntegralOnly(n.op)) {
      for (int k = 0; k < arity; k++) {
        if (boolean[children[k]])
          return "node " + std::to_string(i) + " (" + exprOpName(n.op) + "): operands must be integers";
      }
    }

    // A carried slot (and the loop result read from it) has the type its
    // loopCarried(slot, isBoolean) declaration gave it, exactly as the
    // emitter plan types it (KernelExprEmitter.cpp's booleanValue pass).
    if (n.op == ExprOp::LOOP_CARRIED) {
      boolean[i] = loopCarriedIsBoolean(n.index) ? 1 : 0;
    } else if (n.op == ExprOp::LOOP_RESULT) {
      boolean[i] = loops_[static_cast<size_t>(nodes_[static_cast<size_t>(n.a)].index)]->body.loopCarriedIsBoolean(n.index)
                       ? 1 : 0;
    } else {
      boolean[i] = n.op == ExprOp::SELECT
                       ? boolean[n.b]
                       : n.op == ExprOp::CONVERT
                             ? (exprConvertTarget(n) == DataType::BOOL ? 1 : 0)
                             : exprOpIsBooleanProducing(n.op) ? 1 : 0;
    }
  }
  return "";
}

namespace {
bool isCompositeNode(const ExprNode& n) {
  switch (n.op) {
    case ExprOp::INPUT:
    case ExprOp::SCALAR_PARAM:
    case ExprOp::CONST_F:
    case ExprOp::POSITION_WORD:
    case ExprOp::OUTPUT_COORD:
    case ExprOp::OUTPUT_EXTENT:
    case ExprOp::LOOP_CARRIED:
    case ExprOp::BOUNDED_LOOP:
    case ExprOp::INPUT_GATHER:
    case ExprOp::REDUCE_POSITION:
    case ExprOp::INPUT_EXTENT:
    case ExprOp::ARG_PARAM:
    case ExprOp::SCALAR_INTEGRAL:
      return false;
    case ExprOp::INPUT_LAST_AXIS_AT:
      return true;
    default:
      return exprOpArity(n.op) > 0;
  }
}

void countReachableUses(const std::vector<ExprNode>& nodes, int32_t idx, std::vector<int>& uses,
                        std::vector<char>& visited) {
  if (idx < 0 || idx >= static_cast<int32_t>(nodes.size())) return;
  ++uses[idx];
  if (visited[idx]) return;
  visited[idx] = 1;
  const auto& n = nodes[idx];
  if (n.op == ExprOp::INPUT_LAST_AXIS_AT) {
    countReachableUses(nodes, n.a, uses, visited);
    return;
  }
  if (!isCompositeNode(n)) return;
  const int arity = exprOpArity(n.op);
  const int32_t children[3] = {n.a, n.b, n.c};
  for (int k = 0; k < arity; k++) countReachableUses(nodes, children[k], uses, visited);
}

void printNode(const std::vector<ExprNode>& nodes, int32_t idx, const std::vector<int>& uses,
               std::vector<char>& printed, std::ostringstream& out) {
  const auto& n = nodes[idx];
  const bool sharedComposite = isCompositeNode(n) && uses[idx] > 1;
  if (sharedComposite) {
    if (printed[idx]) {
      out << "#" << idx;
      return;
    }
    printed[idx] = 1;
    out << "#" << idx << "=";
  }
  if (n.computeType != DataType::UNKNOWN) out << "ct:" << elementTypeInfo(n.computeType).name << ":";
  if (n.noContraction) out << "rn:";
  if (n.computeCastConst) out << "cc:";
  switch (n.op) {
    case ExprOp::INPUT:
      out << "in" << n.index;
      return;
    case ExprOp::SCALAR_PARAM:
      out << "s" << n.index;
      return;
    case ExprOp::CONST_F:
      out << n.f;
      return;
    case ExprOp::POSITION_WORD:
      out << "pos" << n.index;
      return;
    case ExprOp::OUTPUT_COORD:
      out << "coord" << n.index;
      return;
    case ExprOp::OUTPUT_EXTENT:
      out << "extent" << n.index;
      return;
    case ExprOp::LOOP_CARRIED:
      out << "carried" << n.index;
      return;
    case ExprOp::BOUNDED_LOOP:
      // printNode has no ExprGraph reference (only the flat node vector), so
      // it cannot resolve this node's ExprLoopBody; print the loop-table
      // ordinal only.
      out << "loop" << n.index;
      return;
    case ExprOp::INPUT_GATHER:
      // Same reason as BOUNDED_LOOP above: no ExprGraph reference here, so
      // this cannot resolve the gather-table entry's input ordinal/axis
      // coordinates; print the gather-table ordinal only.
      out << "gather" << n.index;
      return;
    case ExprOp::REDUCE_POSITION:
      out << "redpos";
      return;
    case ExprOp::INPUT_EXTENT:
      out << "extentof" << n.index << ":" << exprInputExtentSelector(n);
      return;
    case ExprOp::ARG_PARAM:
      switch (exprArgSource(n)) {
        case ExprArgSource::BARG: out << "barg"; break;
        case ExprArgSource::SLICE_WINDOW_BEGIN: out << "windowbegin"; break;
        case ExprArgSource::SLICE_WINDOW_STRIDE: out << "windowstride"; break;
        case ExprArgSource::SLICE_WINDOW_COUNT: out << "windowcount"; break;
        default: out << "iarg"; break;
      }
      out << n.index;
      return;
    case ExprOp::SCALAR_INTEGRAL:
      out << "si" << n.index;
      return;
    case ExprOp::INPUT_LAST_AXIS_AT:
      // The input ordinal is part of the node's identity: two reads of different operands at the same coordinate
      // must not print alike.
      out << "lastat" << n.index << "(";
      printNode(nodes, n.a, uses, printed, out);
      out << ")";
      return;
    default:
      break;
  }
  out << exprOpName(n.op) << "(";
  const int arity = exprOpArity(n.op);
  const int32_t children[3] = {n.a, n.b, n.c};
  for (int k = 0; k < arity; k++) {
    if (k > 0) out << ", ";
    printNode(nodes, children[k], uses, printed, out);
  }
  out << ")";
}
}  // namespace

std::string ExprGraph::toString() const {
  if (nodes_.empty()) return "<empty>";
  std::ostringstream out;
  const int32_t idx = (root_ >= 0 && root_ < static_cast<int32_t>(nodes_.size()))
                          ? root_
                          : static_cast<int32_t>(nodes_.size()) - 1;
  std::vector<int> uses(nodes_.size(), 0);
  std::vector<char> visited(nodes_.size(), 0);
  countReachableUses(nodes_, idx, uses, visited);
  for (const int32_t extra : extraOutputs_) {
    if (extra >= 0 && extra < static_cast<int32_t>(nodes_.size())) countReachableUses(nodes_, extra, uses, visited);
  }
  std::vector<char> printed(nodes_.size(), 0);
  printNode(nodes_, idx, uses, printed, out);
  for (const int32_t extra : extraOutputs_) {
    out << "; ";
    if (extra >= 0 && extra < static_cast<int32_t>(nodes_.size())) printNode(nodes_, extra, uses, printed, out);
  }
  return out.str();
}

// ── sugar implementations ───────────────────────────────────────────────────

namespace {
ExprGraph* graphOf(Expr a) {
  if (!a.valid()) {
    THROW_EXCEPTION("kernelspec: invalid Expr handle");
    return nullptr;
  }
  return a.graph();
}
Expr lift(ExprGraph* g, double v) { return g->c(v); }
}  // namespace

Expr operator+(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::ADD, a, b); }
Expr operator-(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::SUB, a, b); }
Expr operator*(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::MUL, a, b); }
Expr operator/(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::DIV, a, b); }
Expr operator-(Expr a) { return graphOf(a)->unary(ExprOp::NEG, a); }

Expr operator+(Expr a, double b) { return a + lift(graphOf(a), b); }
Expr operator+(double a, Expr b) { return lift(graphOf(b), a) + b; }
Expr operator-(Expr a, double b) { return a - lift(graphOf(a), b); }
Expr operator-(double a, Expr b) { return lift(graphOf(b), a) - b; }
Expr operator*(Expr a, double b) { return a * lift(graphOf(a), b); }
Expr operator*(double a, Expr b) { return lift(graphOf(b), a) * b; }
Expr operator/(Expr a, double b) { return a / lift(graphOf(a), b); }
Expr operator/(double a, Expr b) { return lift(graphOf(b), a) / b; }

Expr operator<(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::CMP_LT, a, b); }
Expr operator<=(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::CMP_LE, a, b); }
Expr operator>(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::CMP_GT, a, b); }
Expr operator>=(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::CMP_GE, a, b); }
Expr eq(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::CMP_EQ, a, b); }
Expr ne(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::CMP_NE, a, b); }

Expr operator<(Expr a, double b) { return a < lift(graphOf(a), b); }
Expr operator<=(Expr a, double b) { return a <= lift(graphOf(a), b); }
Expr operator>(Expr a, double b) { return a > lift(graphOf(a), b); }
Expr operator>=(Expr a, double b) { return a >= lift(graphOf(a), b); }

Expr exp(Expr x) { return graphOf(x)->unary(ExprOp::EXP, x); }
Expr fastExp(Expr x) { return graphOf(x)->unary(ExprOp::FAST_EXP, x); }
Expr fastExpApprox(Expr x) { return graphOf(x)->unary(ExprOp::FAST_EXP_APPROX, x); }
Expr expScaled(Expr x, Expr scale) { return graphOf(x)->binary(ExprOp::EXP_SCALED, x, scale); }
Expr log(Expr x) { return graphOf(x)->unary(ExprOp::LOG, x); }
Expr expm1(Expr x) { return graphOf(x)->unary(ExprOp::EXPM1, x); }
Expr log1p(Expr x) { return graphOf(x)->unary(ExprOp::LOG1P, x); }
Expr sqrt(Expr x) { return graphOf(x)->unary(ExprOp::SQRT, x); }
Expr sqrtSeed(Expr x) { return graphOf(x)->unary(ExprOp::SQRT_SEED, x); }
Expr tanh(Expr x) { return graphOf(x)->unary(ExprOp::TANH, x); }
Expr sin(Expr x) { return graphOf(x)->unary(ExprOp::SIN, x); }
Expr cos(Expr x) { return graphOf(x)->unary(ExprOp::COS, x); }
Expr erf(Expr x) { return graphOf(x)->unary(ExprOp::ERF, x); }
Expr abs(Expr x) { return graphOf(x)->unary(ExprOp::ABS, x); }
Expr floor(Expr x) { return graphOf(x)->unary(ExprOp::FLOOR, x); }
Expr ceil(Expr x) { return graphOf(x)->unary(ExprOp::CEIL, x); }
Expr round(Expr x) { return graphOf(x)->unary(ExprOp::ROUND, x); }
Expr storageRound(Expr x) { return graphOf(x)->unary(ExprOp::STORAGE_ROUND, x); }
Expr pow(Expr base, Expr e) { return graphOf(base)->binary(ExprOp::POW, base, e); }
Expr pow(Expr base, double e) { return pow(base, lift(graphOf(base), e)); }
Expr min(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::MIN, a, b); }
Expr max(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::MAX, a, b); }
Expr min(Expr a, double b) { return min(a, lift(graphOf(a), b)); }
Expr max(Expr a, double b) { return max(a, lift(graphOf(a), b)); }

Expr logicalAnd(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::AND, a, b); }
Expr logicalOr(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::OR, a, b); }
Expr logicalNot(Expr a) { return graphOf(a)->unary(ExprOp::NOT, a); }
Expr truthy(Expr x) { return graphOf(x)->unary(ExprOp::TRUTH, x); }
Expr select(Expr cond, Expr onTrue, Expr onFalse) {
  return graphOf(cond)->ternary(ExprOp::SELECT, cond, onTrue, onFalse);
}
Expr fma(Expr a, Expr b, Expr c) { return graphOf(a)->ternary(ExprOp::FMA, a, b, c); }

Expr bitAnd(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::BIT_AND, a, b); }
Expr bitOr(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::BIT_OR, a, b); }
Expr bitXor(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::BIT_XOR, a, b); }
Expr bitNot(Expr a) { return graphOf(a)->unary(ExprOp::BIT_NOT, a); }
Expr shiftLeft(Expr a, Expr n) { return graphOf(a)->binary(ExprOp::SHL, a, n); }
Expr shiftRight(Expr a, Expr n) { return graphOf(a)->binary(ExprOp::SHR, a, n); }
Expr mulHi(Expr a, Expr b) { return graphOf(a)->binary(ExprOp::MUL_HI, a, b); }
Expr wordsTo64(Expr low, Expr high) { return graphOf(low)->binary(ExprOp::WORDS_TO_64, low, high); }
Expr highWord64(Expr x) { return graphOf(x)->unary(ExprOp::HIGH_WORD_64, x); }
Expr bitcast(Expr a) { return graphOf(a)->unary(ExprOp::BITCAST, a); }

// sd_exp / sd_expm1 clamp the argument to [-88, 88] with ordered compares, so
// NaN passes through (clamp is the same select chain). The float16
// result clamp to 65504 is not applied here: no current composite reaches it
// (sigmoid evaluates in float for 16-bit T, softplus feeds exp(-|x|) <= 1, and
// elu / selu / celu take the expm1 arm only for x < 0).
Expr sdExp(Expr x) { return exp(clamp(x, -88.0, 88.0)); }
Expr sdExpm1(Expr x) { return expm1(clamp(x, -88.0, 88.0)); }
Expr sdLog1p(Expr x) {
  auto* g = graphOf(x);
  // sd_log1p's pole: p_log<T>(0) substitutes SD_EPSILON as a T (half-rounded
  // for 16-bit storage; identity rounding for F32/F64), then logs it in the
  // compute type (logf for float compute, log for double).
  auto pole = log(storageRound(g->c(static_cast<double>(SD_EPSILON))));
  return select(eq(x, g->c(-1.0)), pole, log1p(x));
}
Expr sdMax(Expr a, Expr b) { return select(a > b, a, b); }
Expr sdMin(Expr a, Expr b) { return select(a < b, a, b); }

SelectCompareIdiom classifySelectCompareIdiom(const ExprGraph& graph, int32_t selectIndex, int32_t& xIndex,
                                               int32_t& yIndex, DataType walkComputeType) {
  xIndex = -1;
  yIndex = -1;
  const std::vector<ExprNode>& nodes = graph.nodes();
  if (selectIndex < 0 || static_cast<size_t>(selectIndex) >= nodes.size()) return SelectCompareIdiom::NONE;
  // A scope naming the emitting walk's own compute type is not a boundary
  // (KernelExpr.h); with no walk (UNKNOWN) every scope is one.
  const auto scoped = [walkComputeType](const ExprNode& node) {
    return node.computeType != DataType::UNKNOWN && node.computeType != walkComputeType;
  };
  const ExprNode& sel = nodes[static_cast<size_t>(selectIndex)];
  if (sel.op != ExprOp::SELECT || scoped(sel) || sel.noContraction)
    return SelectCompareIdiom::NONE;
  const int32_t condIndex = sel.a;
  if (condIndex < 0 || static_cast<size_t>(condIndex) >= nodes.size()) return SelectCompareIdiom::NONE;
  const ExprNode& cond = nodes[static_cast<size_t>(condIndex)];
  if (cond.op != ExprOp::CMP_GT && cond.op != ExprOp::CMP_LT) return SelectCompareIdiom::NONE;
  // Folding removes the comparison statement. Its own precision/contraction
  // boundary must therefore survive even when the parent SELECT is unannotated.
  if (scoped(cond) || cond.noContraction) return SelectCompareIdiom::NONE;
  // A raw idiom call also bypasses the unannotated comparison/SELECT's
  // incoming-edge policy. Scoped numeric children may require conversion back
  // to the parent's compute type, so retain the normal walk at that boundary.
  // A structural caller may look through an operand, so its noContraction is a
  // boundary there; an emitting walk runs the operand's own statement.
  for (int32_t operand : {cond.a, cond.b}) {
    if (operand < 0 || static_cast<size_t>(operand) >= nodes.size()) return SelectCompareIdiom::NONE;
    const auto& child = nodes[static_cast<size_t>(operand)];
    if (scoped(child) || (child.noContraction && walkComputeType == DataType::UNKNOWN)) return SelectCompareIdiom::NONE;
  }
  // Direct pairing, same order as sdMax/sdMin above: select(a>b,a,b) (MAX)
  // or select(a<b,a,b) (MIN). Operand-index identity, not op name.
  if (cond.a == sel.b && cond.b == sel.c) {
    xIndex = cond.a;
    yIndex = cond.b;
    return cond.op == ExprOp::CMP_GT ? SelectCompareIdiom::MAX : SelectCompareIdiom::MIN;
  }
  // Reversed pairing of CMP_LT only: select(a<b,b,a) (MAX_SWAPPED, reached by
  // reluEquation's select(x<threshold,threshold,x) -- see the enum comment
  // in KernelExpr.h for why this is a distinct idiom kind from MAX/MIN
  // rather than an alternate match for either, and why a reversed CMP_GT
  // pairing (select(a>b,b,a)) has no idiom kind here: nothing reaches it).
  if (cond.op == ExprOp::CMP_LT && cond.a == sel.c && cond.b == sel.b) {
    xIndex = cond.a;
    yIndex = cond.b;
    return SelectCompareIdiom::MAX_SWAPPED;
  }
  return SelectCompareIdiom::NONE;
}

LogisticIdiom classifyLogisticIdiom(const ExprGraph& graph, int32_t rootIndex, int32_t& xIndex) {
  xIndex = -1;
  const std::vector<ExprNode>& nodes = graph.nodes();
  auto at = [&](int32_t index) -> const ExprNode* {
    return index >= 0 && static_cast<size_t>(index) < nodes.size() ? &nodes[static_cast<size_t>(index)] : nullptr;
  };
  const ExprNode* div = at(rootIndex);
  if (div == nullptr || div->op != ExprOp::DIV || div->computeType != DataType::UNKNOWN || div->noContraction)
    return LogisticIdiom::NONE;
  const ExprNode* one = at(div->a);
  const ExprNode* add = at(div->b);
  if (one == nullptr || one->op != ExprOp::CONST_F || one->f != 1.0 || one->computeType != DataType::UNKNOWN ||
      one->noContraction)
    return LogisticIdiom::NONE;
  if (add == nullptr || add->op != ExprOp::ADD || add->computeType != DataType::UNKNOWN || add->noContraction)
    return LogisticIdiom::NONE;
  const ExprNode* addOne = at(add->a);
  const ExprNode* exp = at(add->b);
  if (addOne == nullptr || addOne->op != ExprOp::CONST_F || addOne->f != 1.0 ||
      addOne->computeType != DataType::UNKNOWN || addOne->noContraction)
    return LogisticIdiom::NONE;
  if (exp == nullptr || exp->op != ExprOp::EXP || exp->computeType != DataType::UNKNOWN || exp->noContraction)
    return LogisticIdiom::NONE;
  const ExprNode* neg = at(exp->a);
  if (neg == nullptr || neg->op != ExprOp::NEG || neg->computeType != DataType::UNKNOWN || neg->noContraction)
    return LogisticIdiom::NONE;
  xIndex = neg->a;
  return LogisticIdiom::SIGMOID;
}

Expr sigmoid(Expr x) {
  auto* g = graphOf(x);
  return g->c(1.0) / (g->c(1.0) + sdExp(-x));
}
Expr swish(Expr x, Expr beta) {
  // Native Swish (params[0] = beta, ops.h) uses sd_exp, whose input contract clamps to [-88, 88].
  return x * (1.0 / (1.0 + exp(clamp(-(beta * x), -88.0, 88.0))));
}
Expr silu(Expr x) {
  // Native Swish uses sd_exp, whose input contract clamps to [-88, 88].
  return x * (1.0 / (1.0 + exp(clamp(-x, -88.0, 88.0))));
}
// scalar::RELU (ops.h): xt < xf ? xf : xt. -0 and NaN pass through.
Expr relu(Expr x) {
  auto zero = graphOf(x)->c(0.0);
  return select(x < zero, zero, x);
}
Expr softplus(Expr x) {
  // sd_softplus<T, T>: every intermediate is a T (sd_exp<T, T> and
  // sd_log1p<T, T> each round to T once; the final add rounds to T).
  auto* g = graphOf(x);
  auto zero = g->c(0.0);
  auto absX = select(x < zero, -x, x);
  auto maxVal = select(x > zero, x, zero);
  auto tail = storageRound(sdLog1p(storageRound(sdExp(-absX))));
  return storageRound(maxVal + tail);
}
// sd_tanh<T, T> (templatemath.h): p_tanh, the compute type's tanh (tanhf for
// HALF / BFLOAT16 / FLOAT32, tanh for DOUBLE) rounded to T.
Expr sdTanh(Expr x) { return storageRound(tanh(x)); }

// Mish (ops.h): d1 * sd_tanh<X, X>(sd_softplus<X, X>(d1)).
Expr mish(Expr x) { return x * sdTanh(softplus(x)); }
// ClipByValue / clipByValue_ / sd_exp's argument clamp: x > hi ? hi : x < lo ? lo : x.
// NaN and -0 pass through.
Expr clamp(Expr x, Expr lo, Expr hi) { return select(x > hi, hi, select(x < lo, lo, x)); }
Expr clamp(Expr x, double lo, double hi) {
  auto* g = graphOf(x);
  return clamp(x, g->c(lo), g->c(hi));
}
Expr hardSigmoid(Expr x) {
  // sd_min<X>(1, sd_max<X>(0, (X)0.2f * d1 + (X)0.5f)): 0.2f and the product
  // are X; 0.5 is exact in every X, so only the sum needs another round. The
  // constant is the float literal 0.2f converted to X, so DOUBLE storage sees
  // 0.20000000298023224, not the double 0.2.
  auto* g = graphOf(x);
  auto scaled = storageRound(storageRound(g->c(static_cast<double>(0.2f))) * x);
  auto y = storageRound(scaled + 0.5);
  return sdMin(g->c(1.0), sdMax(g->c(0.0), y));
}

}  // namespace kernelspec
}  // namespace sd
