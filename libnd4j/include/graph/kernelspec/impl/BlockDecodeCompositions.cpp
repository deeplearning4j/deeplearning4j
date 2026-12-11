/* SPDX-License-Identifier: Apache-2.0 */
// Central quantized-block decode compositions (ADR-0184). See BlockDecodeCompositions.h.

#include <graph/kernelspec/BlockDecodeCompositions.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <system/common.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

[[noreturn]] void blockDecodeFail(const std::string& message) {
  THROW_EXCEPTION(message.c_str());
  std::abort();
}

}  // namespace

// ── ExprGraphConversionLane ────────────────────────────────────────────────────────────────────────────────────────

Expr ExprGraphConversionLane::handle(const Value& value) const {
  if (value.node < 0) blockDecodeFail("ExprGraphConversionLane: a value that is not a node of the graph");
  return Expr(graph_, value.node);
}

ExprGraphConversionLane::Value ExprGraphConversionLane::find(const Key& key, bool* found) const {
  const auto existing = nodes_.find(key);
  *found = existing != nodes_.end();
  return *found ? existing->second : Value();
}

ExprGraphConversionLane::Value ExprGraphConversionLane::remember(const Key& key, const Value& value) {
  nodes_[key] = value;
  return value;
}

ExprGraphConversionLane::Value ExprGraphConversionLane::scoped(Expr node, DataType type, bool noContraction, DataType held) {
  graph_->setNodePolicy(node, type, noContraction);
  Value value;
  value.node = node.index();
  value.type = held;
  value.scoped = true;
  return value;
}

void ExprGraphConversionLane::requireScoped(const Value& value, const char* what) const {
  if (!value.scoped)
    blockDecodeFail(std::string("ExprGraphConversionLane::") + what +
                    ": the operand node has no computeType scope of its own and is not a CONVERT, so the typed walk "
                    "would read it in the walk's compute type, which this composition cannot name");
}

ExprGraphConversionLane::Value ExprGraphConversionLane::constant(double value, DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (!info.known()) blockDecodeFail("ExprGraphConversionLane::constant: unknown element type");
  if (info.isFloat()) {
    if (type == DataType::FLOAT32)
      value = static_cast<double>(static_cast<float>(value));
    else if (type != DataType::DOUBLE)
      blockDecodeFail("ExprGraphConversionLane::constant: float constants are FLOAT32 or DOUBLE scoped");
  } else if (std::floor(value) != value) {
    blockDecodeFail("ExprGraphConversionLane::constant: an integer-typed constant must be integral");
  }
  int64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const Key key = {static_cast<int64_t>(ExprOp::CONST_F), -1, -1, -1, -1, bits, static_cast<int64_t>(type), 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  return remember(key, scoped(graph_->c(value), type, false, type));
}

ExprGraphConversionLane::Value ExprGraphConversionLane::bitsConstant(uint64_t bits, DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (info.isInteger()) return constant(static_cast<double>(bits), type);
  if (type != DataType::FLOAT32) blockDecodeFail("ExprGraphConversionLane::bitsConstant: only FLOAT32 floats carry exact bits");
  const uint32_t pattern = static_cast<uint32_t>(bits);
  float decoded;
  std::memcpy(&decoded, &pattern, sizeof(decoded));
  // A finite pattern is its literal; a NaN or infinity cannot be a CONST_F, so it is the same bits reinterpreted.
  if (std::isfinite(decoded)) return constant(static_cast<double>(decoded), type);
  return bitcast(constant(static_cast<double>(pattern), DataType::UINT32), DataType::UINT32, DataType::FLOAT32);
}

ExprGraphConversionLane::Value ExprGraphConversionLane::convert(const Value& x, DataType from, DataType to) {
  if (from == to) return x;
  if (x.type != DataType::UNKNOWN && x.type != from)
    blockDecodeFail("ExprGraphConversionLane::convert: the operand holds a different type than the composition says");
  requireScoped(x, "convert");
  const Key key = {static_cast<int64_t>(ExprOp::CONVERT), x.node, -1, -1, static_cast<int64_t>(to), 0, 0, 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  Value value;
  value.node = graph_->convert(handle(x), to).index();
  value.type = to;
  value.scoped = true;
  return remember(key, value);
}

ExprGraphConversionLane::Value ExprGraphConversionLane::convertLoaded(const Value& x, DataType to) {
  const Key key = {static_cast<int64_t>(ExprOp::CONVERT), x.node, -1, -1, static_cast<int64_t>(to), 1, 0, 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  Value value;
  value.node = graph_->convert(handle(x), to).index();
  value.type = to;
  value.scoped = true;
  return remember(key, value);
}

ExprGraphConversionLane::Value ExprGraphConversionLane::bitcast(const Value& x, DataType from, DataType to) {
  const ElementTypeInfo& source = elementTypeInfo(from);
  const ElementTypeInfo& target = elementTypeInfo(to);
  if (source.isInteger() && target.isInteger()) return convert(x, from, to);
  if (source.storageBits != target.storageBits || source.isFloat() == target.isFloat())
    blockDecodeFail("ExprGraphConversionLane::bitcast: not a same-width float <-> integer reinterpretation");
  const DataType held = kspecBitcastResultType(from);
  if (held == DataType::UNKNOWN) blockDecodeFail("ExprGraphConversionLane::bitcast: the operand type has no same-width pattern");
  if (source.isInteger() && held != to)
    blockDecodeFail("ExprGraphConversionLane::bitcast: an integer reaches only its IEEE float of the same width");
  const Key key = {static_cast<int64_t>(ExprOp::BITCAST), x.node, -1, -1, -1, 0, 0, 0};
  bool found = false;
  const Value existing = find(key, &found);
  Value value;
  if (found) {
    value = existing;
  } else {
    value.node = graph_->unary(ExprOp::BITCAST, handle(x)).index();
    value.scoped = false;
    remember(key, value);
  }
  // The node holds the typed plan's pattern type (a float's signed integer); a composition that asks for the unsigned
  // pattern gets its claimed type here, and every consumer is a scoped node that reads it in its own scope.
  value.type = to;
  return value;
}

ExprGraphConversionLane::Value ExprGraphConversionLane::unary(ExprOp op, const Value& x, DataType type) {
  const bool floatScope = elementTypeInfo(type).isFloat();
  const Key key = {static_cast<int64_t>(op), x.node, -1, -1, -1, 0, static_cast<int64_t>(type), floatScope ? 1 : 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  return remember(key, scoped(graph_->unary(op, handle(x)), type, floatScope, type));
}

ExprGraphConversionLane::Value ExprGraphConversionLane::binary(ExprOp op, const Value& a, const Value& b, DataType type) {
  const bool floatScope = elementTypeInfo(type).isFloat();
  const Key key = {static_cast<int64_t>(op), a.node, b.node, -1, -1, 0, static_cast<int64_t>(type),
                   floatScope ? 1 : 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  return remember(key, scoped(graph_->binary(op, handle(a), handle(b)), type, floatScope, type));
}

ExprGraphConversionLane::Value ExprGraphConversionLane::compare(ExprOp op, const Value& a, const Value& b, DataType type) {
  const Key key = {static_cast<int64_t>(op), a.node, b.node, -1, -1, 0, static_cast<int64_t>(type), 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  Value value = scoped(graph_->binary(op, handle(a), handle(b)), type, false, DataType::BOOL);
  // A truth value: its node's scope is the type its OPERANDS are read in, never a type a CONVERT may read.
  value.scoped = false;
  return remember(key, value);
}

ExprGraphConversionLane::Value ExprGraphConversionLane::select(const Value& p, const Value& a, const Value& b, DataType type) {
  if (type == DataType::BOOL) blockDecodeFail("ExprGraphConversionLane::select: a select of truth values is not built here");
  const Key key = {static_cast<int64_t>(ExprOp::SELECT), p.node, a.node, b.node, -1, 0, static_cast<int64_t>(type), 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  return remember(key, scoped(graph_->ternary(ExprOp::SELECT, handle(p), handle(a), handle(b)), type, false, type));
}

ExprGraphConversionLane::Value ExprGraphConversionLane::logical(ExprOp op, const Value& a, const Value& b) {
  if (op != ExprOp::AND && op != ExprOp::OR) blockDecodeFail("ExprGraphConversionLane::logical: AND / OR only");
  const Key key = {static_cast<int64_t>(op), a.node, b.node, -1, -1, 0, 0, 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  Value value;
  value.node = graph_->binary(op, handle(a), handle(b)).index();
  value.type = DataType::BOOL;
  value.scoped = false;
  return remember(key, value);
}

ExprGraphConversionLane::Value ExprGraphConversionLane::position() {
  const auto word = [&](int32_t index) {
    const Key key = {static_cast<int64_t>(ExprOp::POSITION_WORD), -1, -1, -1, index, 0,
                     static_cast<int64_t>(DataType::INT64), 0};
    bool found = false;
    const Value existing = find(key, &found);
    if (found) return existing;
    return remember(key, scoped(graph_->positionWord(index), DataType::INT64, false, DataType::INT64));
  };
  const Value low = word(0);
  const Value high = word(1);
  const Value shifted = binary(ExprOp::SHL, high, constant(32.0, DataType::INT64), DataType::INT64);
  return binary(ExprOp::BIT_OR, low, shifted, DataType::INT64);
}

ExprGraphConversionLane::Value ExprGraphConversionLane::input(int32_t ordinal) {
  const Key key = {static_cast<int64_t>(ExprOp::INPUT), -1, -1, -1, ordinal, 0, 0, 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  Value value;
  value.node = graph_->input(ordinal).index();
  return remember(key, value);
}

ExprGraphConversionLane::Value ExprGraphConversionLane::gather(int32_t ordinal, const std::vector<Value>& coordinates) {
  if (coordinates.empty() || coordinates.size() > 3)
    blockDecodeFail("ExprGraphConversionLane::gather: one to three axis coordinates");
  Key key = {static_cast<int64_t>(ExprOp::INPUT_GATHER), -1, -1, -1, ordinal, 0, 0, 0};
  std::vector<Expr> axes;
  for (size_t axis = 0; axis < coordinates.size(); ++axis) {
    key[1 + axis] = coordinates[axis].node;
    axes.push_back(handle(coordinates[axis]));
  }
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  Value value;
  value.node = graph_->inputGather(ordinal, axes).index();
  return remember(key, value);
}

ExprGraphConversionLane::Value ExprGraphConversionLane::outputCoord(int32_t axis) {
  const Key key = {static_cast<int64_t>(ExprOp::OUTPUT_COORD), -1, -1, -1, axis, 0, 0, 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  Value value;
  value.node = graph_->outputCoord(axis).index();
  return remember(key, value);
}

ExprGraphConversionLane::Value ExprGraphConversionLane::outputExtent(int32_t axis) {
  const Key key = {static_cast<int64_t>(ExprOp::OUTPUT_EXTENT), -1, -1, -1, axis, 0, 0, 0};
  bool found = false;
  const Value existing = find(key, &found);
  if (found) return existing;
  Value value;
  value.node = graph_->outputExtent(axis).index();
  return remember(key, value);
}

void ExprGraphConversionLane::setRoot(const Value& value) { graph_->setRoot(handle(value)); }

void ExprGraphConversionLane::addOutput(const Value& value) { graph_->addOutput(handle(value)); }

// ── the symbolic block-decode adapter ──────────────────────────────────────────────────────────────────────────────
//
// ggml::decode<Access> reads the packed block through its Access and computes with the Access's own Index / Real
// types. Here Index is a symbolic INT64 value (a constant folded on the host, or a scoped INT64 node) and Real a
// symbolic FLOAT32 value (a noContraction FLOAT32 node), so the one decode program of GgmlBlockDecodeTemplates.h builds
// the row's graph. Every read is an INPUT_GATHER at a computed byte offset; the bit layout and the equations stay
// that header's.

namespace {

constexpr DataType kInt = DataType::INT64;
constexpr DataType kFloat = DataType::FLOAT32;

using Value = ExprGraphConversionLane::Value;

class SymI {
 public:
  SymI() = default;
  SymI(int64_t value) : value_(value), constant_(true) {}
  SymI(ExprGraphConversionLane* lane, int32_t node) : lane_(lane), node_(node), constant_(false) {}
  bool isConstant() const { return constant_; }
  int64_t constantValue() const { return value_; }
  ExprGraphConversionLane* lane() const { return lane_; }
  Value value(ExprGraphConversionLane* lane) const {
    if (!constant_) {
      Value v;
      v.node = node_;
      v.type = kInt;
      v.scoped = true;
      return v;
    }
    return lane->constant(static_cast<double>(value_), kInt);
  }

 private:
  ExprGraphConversionLane* lane_ = nullptr;
  int32_t node_ = -1;
  int64_t value_ = 0;
  bool constant_ = true;
};

class SymB {
 public:
  SymB() = default;
  explicit SymB(bool value) : value_(value), constant_(true) {}
  SymB(ExprGraphConversionLane* lane, const Value& value) : lane_(lane), node_(value), constant_(false) {}
  bool isConstant() const { return constant_; }
  bool constantValue() const { return value_; }
  ExprGraphConversionLane* lane() const { return lane_; }
  const Value& value() const { return node_; }

 private:
  ExprGraphConversionLane* lane_ = nullptr;
  Value node_;
  bool value_ = false;
  bool constant_ = true;
};

class SymF {
 public:
  SymF() = default;
  SymF(ExprGraphConversionLane* lane, const Value& value) : lane_(lane), value_(value) {}
  ExprGraphConversionLane* lane() const { return lane_; }
  const Value& value() const { return value_; }

 private:
  ExprGraphConversionLane* lane_ = nullptr;
  Value value_;
};

int64_t foldInteger(ExprOp op, int64_t a, int64_t b) {
  const uint64_t ua = static_cast<uint64_t>(a);
  const uint64_t ub = static_cast<uint64_t>(b);
  switch (op) {
    case ExprOp::ADD: return static_cast<int64_t>(ua + ub);
    case ExprOp::SUB: return static_cast<int64_t>(ua - ub);
    case ExprOp::MUL: return static_cast<int64_t>(ua * ub);
    case ExprOp::BIT_AND: return a & b;
    case ExprOp::BIT_OR: return a | b;
    case ExprOp::BIT_XOR: return a ^ b;
    case ExprOp::SHL: return b < 0 || b >= 64 ? 0 : static_cast<int64_t>(ua << b);
    case ExprOp::SHR: return b < 0 || b >= 64 ? (a < 0 ? -1 : 0) : (a >> b);
    default: break;
  }
  blockDecodeFail("block decode: no integer fold for the requested operation");
}

ExprGraphConversionLane* laneOf(const SymI& a, const SymI& b) { return a.lane() != nullptr ? a.lane() : b.lane(); }

SymI integerBinary(ExprOp op, const SymI& a, const SymI& b) {
  if (a.isConstant() && b.isConstant()) return SymI(foldInteger(op, a.constantValue(), b.constantValue()));
  if (b.isConstant()) {
    const int64_t k = b.constantValue();
    const bool identityAtZero = op == ExprOp::ADD || op == ExprOp::SUB || op == ExprOp::BIT_OR ||
                                op == ExprOp::BIT_XOR || op == ExprOp::SHL || op == ExprOp::SHR;
    if (identityAtZero && k == 0) return a;
    if (op == ExprOp::MUL && k == 1) return a;
    if (op == ExprOp::BIT_AND && k == -1) return a;
  }
  if (a.isConstant()) {
    const int64_t k = a.constantValue();
    if ((op == ExprOp::ADD || op == ExprOp::BIT_OR || op == ExprOp::BIT_XOR) && k == 0) return b;
    if (op == ExprOp::MUL && k == 1) return b;
  }
  ExprGraphConversionLane* lane = laneOf(a, b);
  return SymI(lane, lane->binary(op, a.value(lane), b.value(lane), kInt).node);
}

SymI operator+(const SymI& a, const SymI& b) { return integerBinary(ExprOp::ADD, a, b); }
SymI operator-(const SymI& a, const SymI& b) { return integerBinary(ExprOp::SUB, a, b); }
SymI operator*(const SymI& a, const SymI& b) { return integerBinary(ExprOp::MUL, a, b); }
SymI operator&(const SymI& a, const SymI& b) { return integerBinary(ExprOp::BIT_AND, a, b); }
SymI operator|(const SymI& a, const SymI& b) { return integerBinary(ExprOp::BIT_OR, a, b); }
SymI operator^(const SymI& a, const SymI& b) { return integerBinary(ExprOp::BIT_XOR, a, b); }
SymI operator<<(const SymI& a, const SymI& b) { return integerBinary(ExprOp::SHL, a, b); }
SymI operator>>(const SymI& a, const SymI& b) { return integerBinary(ExprOp::SHR, a, b); }

bool powerOfTwo(int64_t value, int64_t* exponent) {
  if (value <= 0 || (value & (value - 1)) != 0) return false;
  int64_t log = 0;
  while ((int64_t{1} << log) < value) ++log;
  *exponent = log;
  return true;
}

// A quotient by a positive constant. The packed layouts only divide by block geometry (powers of two), where a
// non-negative operand's quotient is a shift; any other positive divisor is the lane's truncating integer DIV.
SymI operator/(const SymI& a, const SymI& b) {
  if (a.isConstant() && b.isConstant()) return SymI(b.constantValue() == 0 ? 0 : a.constantValue() / b.constantValue());
  if (!b.isConstant() || b.constantValue() <= 0)
    blockDecodeFail("block decode: a divisor is a positive constant");
  int64_t exponent = 0;
  if (powerOfTwo(b.constantValue(), &exponent)) return a >> SymI(exponent);
  ExprGraphConversionLane* lane = a.lane();
  return SymI(lane, lane->binary(ExprOp::DIV, a.value(lane), b.value(lane), kInt).node);
}

SymI operator%(const SymI& a, const SymI& b) {
  if (a.isConstant() && b.isConstant()) return SymI(b.constantValue() == 0 ? 0 : a.constantValue() % b.constantValue());
  if (!b.isConstant() || b.constantValue() <= 0)
    blockDecodeFail("block decode: a modulus is a positive constant");
  int64_t exponent = 0;
  if (powerOfTwo(b.constantValue(), &exponent)) return a & SymI(b.constantValue() - 1);
  return a - (a / b) * b;
}

SymB integerCompare(ExprOp op, const SymI& a, const SymI& b) {
  if (a.isConstant() && b.isConstant()) {
    const int64_t x = a.constantValue();
    const int64_t y = b.constantValue();
    switch (op) {
      case ExprOp::CMP_LT: return SymB(x < y);
      case ExprOp::CMP_LE: return SymB(x <= y);
      case ExprOp::CMP_GT: return SymB(x > y);
      case ExprOp::CMP_GE: return SymB(x >= y);
      case ExprOp::CMP_EQ: return SymB(x == y);
      case ExprOp::CMP_NE: return SymB(x != y);
      default: blockDecodeFail("block decode: not a comparison");
    }
  }
  ExprGraphConversionLane* lane = laneOf(a, b);
  return SymB(lane, lane->compare(op, a.value(lane), b.value(lane), kInt));
}

SymB operator<(const SymI& a, const SymI& b) { return integerCompare(ExprOp::CMP_LT, a, b); }
SymB operator<=(const SymI& a, const SymI& b) { return integerCompare(ExprOp::CMP_LE, a, b); }
SymB operator>(const SymI& a, const SymI& b) { return integerCompare(ExprOp::CMP_GT, a, b); }
SymB operator>=(const SymI& a, const SymI& b) { return integerCompare(ExprOp::CMP_GE, a, b); }
SymB operator==(const SymI& a, const SymI& b) { return integerCompare(ExprOp::CMP_EQ, a, b); }
SymB operator!=(const SymI& a, const SymI& b) { return integerCompare(ExprOp::CMP_NE, a, b); }

SymI pickInteger(const SymB& condition, const SymI& onTrue, const SymI& onFalse) {
  if (condition.isConstant()) return condition.constantValue() ? onTrue : onFalse;
  if (onTrue.isConstant() && onFalse.isConstant() && onTrue.constantValue() == onFalse.constantValue()) return onTrue;
  ExprGraphConversionLane* lane = condition.lane();
  return SymI(lane, lane->select(condition.value(), onTrue.value(lane), onFalse.value(lane), kInt).node);
}

SymF floatBinary(ExprOp op, const SymF& a, const SymF& b) {
  ExprGraphConversionLane* lane = a.lane();
  return SymF(lane, lane->binary(op, a.value(), b.value(), kFloat));
}

SymF operator+(const SymF& a, const SymF& b) { return floatBinary(ExprOp::ADD, a, b); }
SymF operator-(const SymF& a, const SymF& b) { return floatBinary(ExprOp::SUB, a, b); }
SymF operator*(const SymF& a, const SymF& b) { return floatBinary(ExprOp::MUL, a, b); }
SymF operator+(const SymF& a, float b) { return a + SymF(a.lane(), a.lane()->constant(b, kFloat)); }
SymF operator*(const SymF& a, float b) { return a * SymF(a.lane(), a.lane()->constant(b, kFloat)); }

SymF pickFloat(const SymB& condition, const SymF& onTrue, const SymF& onFalse) {
  ExprGraphConversionLane* lane = onTrue.lane();
  return SymF(lane, lane->select(condition.value(), onTrue.value(), onFalse.value(), kFloat));
}

// The Access ggml::decode reads a block through. `base` is the byte offset of the block in the packed input.
class SymAccess {
 public:
  using Index = SymI;
  using Real = SymF;

  SymAccess(ExprGraphConversionLane* lane, const SymI& base) : lane_(lane), base_(base) {}

  // One packed byte, as 0..255: INPUT_GATHER at base + at (the lane widens the loaded element to its compute type),
  // converted to INT64 and masked, so an INT8 element and a UINT8 element are the same byte.
  SymI u8(const SymI& at) const {
    const SymI coordinate = base_ + at;
    const Value loaded = lane_->gather(0, {coordinate.value(lane_)});
    const Value integer = lane_->convertLoaded(loaded, kInt);
    return SymI(lane_, lane_->binary(ExprOp::BIT_AND, integer, lane_->constant(255.0, kInt), kInt).node);
  }
  SymI u16(const SymI& at) const { return u8(at) | (u8(at + SymI(1)) << SymI(8)); }
  SymI u32(const SymI& at) const { return u16(at) | (u16(at + SymI(2)) << SymI(16)); }
  // The two's-complement byte: (x ^ 128) - 128.
  SymI s8(const SymI& at) const { return (u8(at) ^ SymI(128)) - SymI(128); }

  SymF real(const SymI& x) const {
    if (x.isConstant()) return SymF(lane_, lane_->constant(static_cast<double>(static_cast<float>(x.constantValue())), kFloat));
    return SymF(lane_, lane_->convert(x.value(lane_), kInt, kFloat));
  }

  // The FLOAT32 whose bit pattern is the 32-bit little-endian word at `at` (ScalarAccess::f32).
  SymF f32(const SymI& at) const {
    const Value word = u32(at).value(lane_);
    const Value pattern = lane_->convert(word, kInt, DataType::UINT32);
    return SymF(lane_, lane_->bitcast(pattern, DataType::UINT32, DataType::FLOAT32));
  }

  // ScalarAccess::halfBits: an IEEE binary16 pattern widened exactly to FLOAT32. A subnormal is mantissa * 2^-24
  // (exact), with the sign applied by negation (so -0 stays -0); every other pattern is the same bits re-biased into
  // the FLOAT32 layout, a binary16 infinity or NaN (exponent 31) keeping its payload.
  SymF halfBits(const SymI& h) const {
    const SymI sign = (h & SymI(0x8000)) << SymI(16);
    const SymI exponent = (h >> SymI(10)) & SymI(31);
    const SymI mantissa = h & SymI(1023);
    const SymI exponentBits = pickInteger(exponent == SymI(31), SymI(255), exponent + SymI(112)) << SymI(23);
    const SymI normalBits = sign | exponentBits | (mantissa << SymI(13));
    const Value normalPattern = lane_->convert(normalBits.value(lane_), kInt, DataType::UINT32);
    const SymF normal(lane_, lane_->bitcast(normalPattern, DataType::UINT32, DataType::FLOAT32));
    const SymF magnitude = real(mantissa) * 5.9604644775390625e-08f;  // 2^-24
    const SymF negated(lane_, lane_->unary(ExprOp::NEG, magnitude.value(), kFloat));
    const SymF subnormal = pickFloat(sign != SymI(0), negated, magnitude);
    return pickFloat(exponent == SymI(0), subnormal, normal);
  }
  SymF half(const SymI& at) const { return halfBits(u16(at)); }

  SymI pick(const SymB& condition, const SymI& a, const SymI& b) const { return pickInteger(condition, a, b); }

  // One byte of an IQ codebook, from the central table (ggml::gridByte). IQ4_NL is a 16-entry value table; every
  // other grid is `rows` rows of `width` bytes drawn from a small alphabet, so a row is one packed word of
  // ceil(log2 |alphabet|)-bit symbols (generated from the table here, never copied), selected by a binary SELECT tree
  // over the row index, and the column picks the symbol out of the word.
  SymI grid(ggml::Grid id, const SymI& row, const SymI& column) const {
    const int rows = ggml::gridRows(id);
    const int width = ggml::gridWidth(id);
    if (id == ggml::Grid::IQ4_NL) {
      std::vector<int64_t> values(static_cast<size_t>(rows));
      for (int r = 0; r < rows; ++r) values[static_cast<size_t>(r)] = ggml::gridByte(id, r, 0);
      return lookup(row, values);
    }
    std::set<int> distinct;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < width; ++c) distinct.insert(ggml::gridByte(id, r, c));
    const std::vector<int> alphabet(distinct.begin(), distinct.end());
    int bits = 1;
    while ((size_t{1} << bits) < alphabet.size()) ++bits;
    std::vector<int64_t> words(static_cast<size_t>(rows), 0);
    for (int r = 0; r < rows; ++r) {
      int64_t word = 0;
      for (int c = 0; c < width; ++c) {
        const int byte = ggml::gridByte(id, r, c);
        const int64_t symbol = std::lower_bound(alphabet.begin(), alphabet.end(), byte) - alphabet.begin();
        word |= symbol << (bits * c);
      }
      words[static_cast<size_t>(r)] = word;
    }
    const SymI word = lookup(row, words);
    const SymI symbol = (word >> (column * SymI(bits))) & SymI((int64_t{1} << bits) - 1);
    SymI value(static_cast<int64_t>(alphabet.back()));
    for (size_t k = alphabet.size() - 1; k-- > 0;)
      value = pickInteger(symbol == SymI(static_cast<int64_t>(k)), SymI(static_cast<int64_t>(alphabet[k])), value);
    return value;
  }

 private:
  // values[row & (n - 1)] for a power-of-two n: a balanced SELECT tree over the row's low bits, one shared condition
  // per bit, a constant subtree where every entry agrees.
  SymI lookup(const SymI& row, const std::vector<int64_t>& values) const {
    int bits = 0;
    while ((size_t{1} << bits) < values.size()) ++bits;
    std::vector<SymB> bitSet;
    for (int bit = 0; bit < bits; ++bit) bitSet.push_back(((row >> SymI(bit)) & SymI(1)) != SymI(0));
    return tree(values, 0, values.size(), bits - 1, bitSet);
  }

  static SymI tree(const std::vector<int64_t>& values, size_t low, size_t high, int bit, const std::vector<SymB>& bitSet) {
    bool uniform = true;
    for (size_t i = low + 1; i < high && uniform; ++i) uniform = values[i] == values[low];
    if (uniform) return SymI(values[low]);
    const size_t middle = (low + high) / 2;
    return pickInteger(bitSet[static_cast<size_t>(bit)], tree(values, middle, high, bit - 1, bitSet),
                       tree(values, low, middle, bit - 1, bitSet));
  }

  ExprGraphConversionLane* lane_;
  SymI base_;
};

}  // namespace

bool ggmlBlockDecodeSupported(int format) { return format >= 0 && format <= 22; }

int64_t ggmlDequantizeMinPackedBytes(int format, int64_t outputElements) {
  if (!ggmlBlockDecodeSupported(format) || outputElements < 0) return -1;
  const int64_t elements = ggml::blockElements(format);
  const int64_t packed = ggml::blockBytes(format);
  // helpers/cpu/ggml_dequantize.cpp:48-51: blocks = length / elements + (length % elements != 0), and a buffer holding
  // fewer than `blocks` whole blocks (lengthOf() / packed) is a THROW.
  const int64_t blocks = outputElements / elements + (outputElements % elements != 0);
  if (blocks > std::numeric_limits<int64_t>::max() / packed) return -1;
  return blocks * packed;
}

ExprGraph ggmlDequantizeBody(int format) {
  if (!ggmlBlockDecodeSupported(format))
    blockDecodeFail("ggmlDequantizeBody: unknown GGML format " + std::to_string(format));
  ExprGraph graph;
  ExprGraphConversionLane lane(graph);
  const int elements = ggml::blockElements(format);
  const int packed = ggml::blockBytes(format);
  const SymI position(&lane, lane.position().node);
  const SymI block = position / SymI(elements);
  const SymI inBlock = position % SymI(elements);
  SymAccess access(&lane, block * SymI(packed));
  const SymF decoded = ggml::decode(access, format, inBlock);
  lane.setRoot(decoded.value());
  return graph;
}

namespace {

// The raw byte (0..255) element `byte` of a loaded INT8 / UINT8 value: the loaded value is held in the walk's compute
// type, converted to INT64 and masked, so a signed and an unsigned storage type name the same eight bits.
Value rawByte(ExprGraphConversionLane& lane, const Value& loaded) {
  const Value widened = lane.convertLoaded(loaded, kInt);
  return lane.binary(ExprOp::BIT_AND, widened, lane.constant(255.0, kInt), kInt);
}

// The FLOAT32 value of the FP8 code INPUT(0) holds: the byte handed to the central FP8 decode as the UINT8 code it is.
Value fp8CodeValue(ExprGraphConversionLane& lane, bool e4m3) {
  const Value code = lane.convert(rawByte(lane, lane.input(0)), kInt, DataType::UINT8);
  return composeFp8BitsToFloat(lane, code, e4m3 ? DataType::FLOAT8 : DataType::FLOAT8_E5M2);
}

// The code INPUT(0) holds as native's `reinterpret_cast<const int8_t*>` reads it: the byte sign-extended from bit 7
// ((byte ^ 128) - 128), exact in FLOAT32.
Value int8CodeValue(ExprGraphConversionLane& lane) {
  const Value flipped = lane.binary(ExprOp::BIT_XOR, rawByte(lane, lane.input(0)), lane.constant(128.0, kInt), kInt);
  const Value code = lane.binary(ExprOp::SUB, flipped, lane.constant(128.0, kInt), kInt);
  return lane.convert(code, kInt, kFloat);
}

// The INT4 code of the output element at flat position q of a [..., rowLen] tensor of ANY rank >= 1: the rows run along the
// last axis, a row being one C-order enumerated index of every other axis (a rank-1 output is one row), as native's
// kvCacheDequantize takes them. A row packs element 2j in the low nibble and 2j + 1 in the high nibble of byte j, each
// nibble holding its code + 8 (kv_cache_quantize.h kvUnpackInt4), into B = (rowLen + 1) >> 1 bytes (kvRowCodeBytes), and
// the packed codes are a dense stream of those rows, so byte (row, column >> 1) is at position row * B + (column >> 1)
// of the codes' C-order stream, with row = q / rowLen and column the last output coordinate. The gather names that ONE
// position (KernelOperandAlignment::GATHERED_FLAT: the dispatcher restates it over the codes' own axes) and the extents
// are OUTPUT_EXTENT leaves, so one body serves every rank; the nibble is ((byte >> 4 * (column & 1)) & 15), the code
// nibble - 8.
Value int4CodeValue(ExprGraphConversionLane& lane) {
  const Value zero = lane.constant(0.0, kInt);
  const Value one = lane.constant(1.0, kInt);
  const Value rowLength = lane.binary(ExprOp::ADD, lane.outputExtent(-1), zero, kInt);
  const Value column = lane.binary(ExprOp::ADD, lane.outputCoord(-1), zero, kInt);
  const Value row = lane.binary(ExprOp::DIV, lane.position(), rowLength, kInt);
  const Value rowBytes = lane.binary(ExprOp::SHR, lane.binary(ExprOp::ADD, rowLength, one, kInt), one, kInt);
  const Value packedColumn = lane.binary(ExprOp::SHR, column, one, kInt);
  const Value stream = lane.binary(ExprOp::ADD, lane.binary(ExprOp::MUL, row, rowBytes, kInt), packedColumn, kInt);
  const Value byte = rawByte(lane, lane.gather(0, {stream}));
  const Value odd = lane.binary(ExprOp::BIT_AND, column, one, kInt);
  const Value shift = lane.binary(ExprOp::SHL, odd, lane.constant(2.0, kInt), kInt);
  const Value nibble =
      lane.binary(ExprOp::BIT_AND, lane.binary(ExprOp::SHR, byte, shift, kInt), lane.constant(15.0, kInt), kInt);
  const Value code = lane.binary(ExprOp::SUB, nibble, lane.constant(8.0, kInt), kInt);
  return lane.convert(code, kInt, kFloat);
}

}  // namespace

ExprGraph fp8DequantizeBody(bool e4m3) {
  ExprGraph graph;
  ExprGraphConversionLane lane(graph);
  // fp8_dequantize: reproducible::multiply<float>(decode(code), scale) -- one FLOAT32 product, stored to the output.
  lane.setRoot(lane.binary(ExprOp::MUL, fp8CodeValue(lane, e4m3), lane.input(1), kFloat));
  return graph;
}

bool kvCacheDequantizeFormatSupported(int format) { return format >= 0 && format <= 3; }

ExprGraph kvCacheDequantizeBody(int format) {
  if (!kvCacheDequantizeFormatSupported(format))
    blockDecodeFail("kvCacheDequantizeBody: unknown KVQuantFormat " + std::to_string(format));
  ExprGraph graph;
  ExprGraphConversionLane lane(graph);
  // KVQuantFormat: INT8 = 0, FP8_E4M3 = 1, FP8_E5M2 = 2, INT4 = 3.
  const Value code = format == 0   ? int8CodeValue(lane)
                     : format == 3 ? int4CodeValue(lane)
                                   : fp8CodeValue(lane, format == 1);
  // zRow[i] = static_cast<T>(AccT(code) * AccT(scale)), AccT = AggregateType<T>: the product is the walk's own compute
  // type (OUTPUT_AGGREGATE), formed from the FLOAT32-exact code and the loaded scale, and the store narrows it to T.
  const Expr product = Expr(&graph, code.node) * Expr(&graph, lane.input(1).node);
  graph.setRoot(product);
  return graph;
}

// ── quantize_q4_0 / quantize_q8_0 ──────────────────────────────────────────────────────────────────────────────────────

namespace {

// helpers/cpu/ggml_quantize.cpp: QK, Q4_0_BYTES (2 + 16), Q8_0_BYTES (2 + 32).
constexpr int kQuantElements = kGgmlQuantizeBlockElements;
constexpr int kQ4_0Bytes = 18;
constexpr int kQ8_0Bytes = 34;

Value floatLiteral(ExprGraphConversionLane& lane, double value) { return lane.constant(value, kFloat); }

// Element `index` of the input as native reads it after `input->cast(FLOAT32)` (ggml_quantize_ops.cpp:45): INPUT_GATHER at
// the element, converted to FLOAT32 -- exact for a narrower float, one round-to-nearest-even for a DOUBLE. `index` is the
// element's position in the input's C-order stream and the gather names that one coordinate whatever the input's rank
// (KernelOperandAlignment::GATHERED_FLAT: the dispatcher restates it over the input's own axes), because native takes
// the input as one flat buffer of lengthOf() floats.
Value quantInput(ExprGraphConversionLane& lane, const SymI& index) {
  return lane.convertLoaded(lane.gather(0, {index.value(&lane)}), kFloat);
}

// `d != 0.0f ? 1.0f / d : 0.0f`.
Value reciprocalOrZero(ExprGraphConversionLane& lane, const Value& d) {
  const Value zero = floatLiteral(lane, 0.0);
  const Value reciprocal = lane.binary(ExprOp::DIV, floatLiteral(lane, 1.0), d, kFloat);
  return lane.select(lane.compare(ExprOp::CMP_NE, d, zero, kFloat), reciprocal, zero, kFloat);
}

// Byte `which` (0 low, 1 high) of the little-endian IEEE binary16 pattern native stores for the block scale `d`
// (`float16 h = d`, `__float2half(d)`): the central FLOAT32 -> HALF narrowing (round to nearest even, canonical NaN) and
// the 16-bit BITCAST to its pattern; the byte is masked from the sign-extended pattern.
SymI halfByte(ExprGraphConversionLane& lane, const Value& d, int which) {
  const Value half = lane.convert(d, kFloat, DataType::HALF);
  const Value pattern = lane.bitcast(half, DataType::HALF, DataType::UINT16);
  const Value shifted = which == 0 ? pattern : lane.binary(ExprOp::SHR, pattern, lane.constant(8.0, kInt), kInt);
  return SymI(&lane, lane.binary(ExprOp::BIT_AND, shifted, lane.constant(255.0, kInt), kInt).node);
}

// native's `if (q > high) q = high; else if (q < low) q = low;`.
Value clampInteger(ExprGraphConversionLane& lane, const Value& x, int64_t low, int64_t high) {
  const Value lowValue = lane.constant(static_cast<double>(low), kInt);
  const Value highValue = lane.constant(static_cast<double>(high), kInt);
  const Value lifted = lane.select(lane.compare(ExprOp::CMP_LT, x, lowValue, kInt), lowValue, x, kInt);
  return lane.select(lane.compare(ExprOp::CMP_GT, lifted, highValue, kInt), highValue, lifted, kInt);
}

// Q4_0 block 32 elements -> d = max / -8 where max is the signed value of the FIRST element of largest magnitude
// (`if (a > amax) { amax = a; max = v; }`), the same fold in the same order, every step a separately rounded node.
Value q4_0Scale(ExprGraphConversionLane& lane, const SymI& base) {
  Value amax = floatLiteral(lane, 0.0);
  Value largest = floatLiteral(lane, 0.0);
  for (int j = 0; j < kQuantElements; ++j) {
    const Value x = quantInput(lane, base + SymI(j));
    const Value a = lane.unary(ExprOp::ABS, x, kFloat);
    const Value takes = lane.compare(ExprOp::CMP_GT, a, amax, kFloat);
    amax = lane.select(takes, a, amax, kFloat);
    largest = lane.select(takes, x, largest, kFloat);
  }
  return lane.binary(ExprOp::DIV, largest, floatLiteral(lane, -8.0), kFloat);
}

// Q8_0 block 32 elements -> d = max |x| / 127, `amax = std::max(amax, std::fabs(x))` in order (the running maximum
// is kept where the new magnitude is not larger, so a NaN element never enters it).
Value q8_0Scale(ExprGraphConversionLane& lane, const SymI& base) {
  Value amax = floatLiteral(lane, 0.0);
  for (int j = 0; j < kQuantElements; ++j) {
    const Value a = lane.unary(ExprOp::ABS, quantInput(lane, base + SymI(j)), kFloat);
    amax = lane.select(lane.compare(ExprOp::CMP_LT, amax, a, kFloat), a, amax, kFloat);
  }
  return lane.binary(ExprOp::DIV, amax, floatLiteral(lane, 127.0), kFloat);
}

}  // namespace

bool ggmlQuantizeSupported(int quantType) { return quantType == 0 || quantType == 4; }

ExprGraph ggmlQuantizeBody(int quantType) {
  if (!ggmlQuantizeSupported(quantType))
    blockDecodeFail("ggmlQuantizeBody: unsupported quantType " + std::to_string(quantType));
  const bool q4 = quantType == 0;
  ExprGraph graph;
  ExprGraphConversionLane lane(graph);
  const int blockBytes = q4 ? kQ4_0Bytes : kQ8_0Bytes;
  const SymI position(&lane, lane.position().node);
  const SymI block = position / SymI(blockBytes);
  const SymI offset = position % SymI(blockBytes);
  const SymI base = block * SymI(kQuantElements);
  const Value d = q4 ? q4_0Scale(lane, base) : q8_0Scale(lane, base);
  const Value id = reciprocalOrZero(lane, d);

  // The byte after the two scale bytes: j = offset - 2 (0 under the two scale bytes, whose branch is not selected, so the
  // gather coordinate stays inside the block either way).
  const SymI element = pickInteger(offset >= SymI(2), offset - SymI(2), SymI(0));
  SymI payload;
  if (q4) {
    // qs[j] = xi0 | (xi1 << 4), xi = clamp(sd_cast<float, int>(x * id + 8.5f), 0, 15) for elements j and j + 16
    // (GGML split-half packing matching GgmlBlockDecodeTemplates.h / ggml_dequantize).
    const auto nibble = [&](int which) {
      const Value x = quantInput(lane, base + element + SymI(which * (kQuantElements / 2)));
      const Value scaled = lane.binary(ExprOp::MUL, x, id, kFloat);
      const Value shifted = lane.binary(ExprOp::ADD, scaled, floatLiteral(lane, 8.5), kFloat);
      return clampInteger(lane, lane.convert(shifted, kFloat, kInt), 0, 15);
    };
    const Value high = lane.binary(ExprOp::SHL, nibble(1), lane.constant(4.0, kInt), kInt);
    payload = SymI(&lane, lane.binary(ExprOp::BIT_OR, nibble(0), high, kInt).node);
  } else {
    // qs[j] = int8(clamp(lround(x[j] * id), -128, 127)): roundf is half away from zero, the saturating convert of the
    // rounded value is exact for every finite quotient, and the byte is the two's-complement pattern.
    const Value scaled = lane.binary(ExprOp::MUL, quantInput(lane, base + element), id, kFloat);
    const Value rounded = lane.unary(ExprOp::ROUND, scaled, kFloat);
    const Value q = clampInteger(lane, lane.convert(rounded, kFloat, kInt), -128, 127);
    payload = SymI(&lane, lane.binary(ExprOp::BIT_AND, q, lane.constant(255.0, kInt), kInt).node);
  }
  const SymI byte = pickInteger(offset == SymI(0), halfByte(lane, d, 0),
                                pickInteger(offset == SymI(1), halfByte(lane, d, 1), payload));
  lane.setRoot(lane.convert(byte.value(&lane), kInt, DataType::UINT8));
  return graph;
}

}  // namespace kernelspec
}  // namespace sd
