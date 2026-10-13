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

#include <graph/kernelspec/KernelExpr.h>
#include <system/common.h>

#include <cmath>
#include <sstream>
#include <stdexcept>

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
      return 0;
    case ExprOp::NEG:
    case ExprOp::ABS:
    case ExprOp::EXP:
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
      return 2;
    case ExprOp::SELECT:
      return 3;
  }
  return -1;
}

const char* exprOpName(ExprOp op) {
  switch (op) {
    case ExprOp::INPUT: return "input";
    case ExprOp::SCALAR_PARAM: return "scalar";
    case ExprOp::CONST_F: return "const";
    case ExprOp::NEG: return "neg";
    case ExprOp::ABS: return "abs";
    case ExprOp::EXP: return "exp";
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
      return false;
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

Expr ExprGraph::unary(ExprOp op, Expr a) {
  if (a.graph() != this) throw std::invalid_argument("kernelspec: operand belongs to a different ExprGraph");
  ExprNode n;
  n.op = op;
  n.a = a.index();
  return push(n);
}

Expr ExprGraph::binary(ExprOp op, Expr a, Expr b) {
  if (a.graph() != this || b.graph() != this)
    throw std::invalid_argument("kernelspec: operand belongs to a different ExprGraph");
  ExprNode n;
  n.op = op;
  n.a = a.index();
  n.b = b.index();
  return push(n);
}

Expr ExprGraph::ternary(ExprOp op, Expr a, Expr b, Expr c) {
  if (a.graph() != this || b.graph() != this || c.graph() != this)
    throw std::invalid_argument("kernelspec: operand belongs to a different ExprGraph");
  ExprNode n;
  n.op = op;
  n.a = a.index();
  n.b = b.index();
  n.c = c.index();
  return push(n);
}

void ExprGraph::setRoot(Expr root) {
  if (root.graph() != this) throw std::invalid_argument("kernelspec: root belongs to a different ExprGraph");
  root_ = root.index();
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

  for (size_t i = 0; i < nodes_.size(); i++) {
    const auto& n = nodes_[i];
    const int arity = exprOpArity(n.op);
    if (arity < 0) return "node " + std::to_string(i) + ": unknown op";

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

    if ((n.op == ExprOp::INPUT || n.op == ExprOp::SCALAR_PARAM) && n.index < 0)
      return "node " + std::to_string(i) + ": negative " + std::string(exprOpName(n.op)) + " ordinal";

    if (n.op == ExprOp::CONST_F && std::isnan(n.f))
      return "node " + std::to_string(i) + ": NaN constant";

    if (n.op == ExprOp::STORAGE_ROUND && exprOpIsBooleanProducing(nodes_[n.a].op))
      return "storage_round requires a numeric operand";

    // Boolean-typed positions must be fed by boolean-producing nodes.
    if (n.op == ExprOp::AND || n.op == ExprOp::OR) {
      if (!exprOpIsBooleanProducing(nodes_[n.a].op) || !exprOpIsBooleanProducing(nodes_[n.b].op))
        return "node " + std::to_string(i) + " (" + exprOpName(n.op) + "): operands must be boolean";
    }
    if (n.op == ExprOp::NOT && !exprOpIsBooleanProducing(nodes_[n.a].op))
      return "node " + std::to_string(i) + " (not): operand must be boolean";
    if (n.op == ExprOp::SELECT && !exprOpIsBooleanProducing(nodes_[n.a].op))
      return "node " + std::to_string(i) + " (select): condition must be boolean";
  }
  return "";
}

namespace {
void printNode(const std::vector<ExprNode>& nodes, int32_t idx, std::ostringstream& out) {
  const auto& n = nodes[idx];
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
    default:
      break;
  }
  out << exprOpName(n.op) << "(";
  const int arity = exprOpArity(n.op);
  const int32_t children[3] = {n.a, n.b, n.c};
  for (int k = 0; k < arity; k++) {
    if (k > 0) out << ", ";
    printNode(nodes, children[k], out);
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
  printNode(nodes_, idx, out);
  return out.str();
}

// ── sugar implementations ───────────────────────────────────────────────────

namespace {
ExprGraph* graphOf(Expr a) {
  if (!a.valid()) throw std::invalid_argument("kernelspec: invalid Expr handle");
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
Expr log(Expr x) { return graphOf(x)->unary(ExprOp::LOG, x); }
Expr expm1(Expr x) { return graphOf(x)->unary(ExprOp::EXPM1, x); }
Expr log1p(Expr x) { return graphOf(x)->unary(ExprOp::LOG1P, x); }
Expr sqrt(Expr x) { return graphOf(x)->unary(ExprOp::SQRT, x); }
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
Expr select(Expr cond, Expr onTrue, Expr onFalse) {
  return graphOf(cond)->ternary(ExprOp::SELECT, cond, onTrue, onFalse);
}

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
Expr sigmoid(Expr x) {
  auto* g = graphOf(x);
  return g->c(1.0) / (g->c(1.0) + sdExp(-x));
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
namespace {
// The two arms of the generic sd_tanh<T, T> (templatemath.h). Each T operation
// (the product, sd_pow, the sum/difference, the quotient) rounds to T:
//   neg_tanh: p = sd_pow((T)M_E, x * 2);  (p - 1) / (p + 1)
//   pos_tanh: p = sd_pow((T)M_E, x * -2); (1 - p) / (1 + p)
// sd_pow<T, T, T> is powf on float operands for HALF / BFLOAT16 / FLOAT32 and
// pow for DOUBLE, i.e. POW in the compute type followed by a T rounding.
constexpr double kNativeE = 2.718281828459045235360287;  // M_E, rounded to T below
Expr sdNegTanhArm(Expr x) {
  auto* g = graphOf(x);
  auto e = storageRound(g->c(kNativeE));
  auto p = storageRound(pow(e, storageRound(x * 2.0)));
  return storageRound(storageRound(p - 1.0) / storageRound(p + 1.0));
}
Expr sdPosTanhArm(Expr x) {
  auto* g = graphOf(x);
  auto e = storageRound(g->c(kNativeE));
  auto p = storageRound(pow(e, storageRound(x * -2.0)));
  return storageRound(storageRound(1.0 - p) / storageRound(1.0 + p));
}

// True exactly when the op's storage dtype is FLOAT32. STORAGE_ROUND is the
// DSL's only dtype-aware node, and the contract requires the compute type to be
// at least as wide as the storage type. 1 + 2^-20 needs 20 fraction bits: it
// survives a FLOAT32 or DOUBLE round but becomes 1 for HALF (10 bits) and
// BFLOAT16 (7 bits). 1 + 2^-30 survives only a DOUBLE round; with FLOAT32
// storage it is already 1 as an f32 compute constant, or becomes 1 at the round.
Expr storageIsFloat32(ExprGraph* g) {
  auto one = g->c(1.0);
  auto keeps20Bits = ne(storageRound(g->c(1.0 + std::ldexp(1.0, -20))), one);
  auto keeps30Bits = ne(storageRound(g->c(1.0 + std::ldexp(1.0, -30))), one);
  return logicalAnd(keeps20Bits, logicalNot(keeps30Bits));
}
}  // namespace

// sd_tanh<T, T>. The specialization is chosen by T at compile time:
// - T = float (FLOAT32 storage) takes `template <> float sd_tanh(float)`:
//   sign = copysignfk(1, x); p = powf((float)M_E, -(sign * x) * 2);
//   sign * ((1 - p) / (1 + p)).
// - HALF, BFLOAT16 and DOUBLE take the generic x <= 0 ? neg_tanh : pos_tanh.
// The two agree everywhere except at -0. Round-to-nearest is sign-symmetric,
// so for x != 0 the float form equals the generic arm for x's sign. NaN fails
// x <= 0 and both forms then give NaN. At -0, the float form returns -0 (sign
// times +0) and the generic form returns +0 (neg_tanh: (1 - 1) / 2). So the
// FLOAT32 zero case passes x through and keeps its sign, and every other
// storage type uses the generic arms.
Expr sdTanh(Expr x) {
  auto* g = graphOf(x);
  auto generic = select(x <= 0.0, sdNegTanhArm(x), sdPosTanhArm(x));
  auto float32Zero = logicalAnd(storageIsFloat32(g), eq(x, g->c(0.0)));
  return select(float32Zero, x, generic);
}

// Mish (ops.h): d1 * sd_tanh<X, X>(sd_softplus<X, X>(d1)). softplus is
// max(x, 0) + log1p(exp(-|x|)) >= +0 (NaN for NaN; +0 once a 16-bit exp tail
// underflows), never -0. On that domain sd_tanh is pos_tanh for every T. The
// float form's sign is +1, and at +0 neg_tanh and pos_tanh both give +0, so
// this path needs neither the zero case nor the arm select.
Expr mish(Expr x) { return x * sdPosTanhArm(softplus(x)); }
// ClipByValue / clipByValue_ / sd_exp's argument clamp: x > hi ? hi : x < lo ? lo : x.
// NaN and -0 pass through.
Expr clamp(Expr x, Expr lo, Expr hi) { return select(x > hi, hi, select(x < lo, lo, x)); }
Expr clamp(Expr x, double lo, double hi) {
  auto* g = graphOf(x);
  return clamp(x, g->c(lo), g->c(hi));
}
Expr hardSigmoid(Expr x) {
  // sd_min<X>(1, sd_max<X>(0, (X)0.2f * d1 + (X)0.5f)): 0.2f and the product
  // are X; 0.5 is exact in every X, so only the sum needs another round.
  auto* g = graphOf(x);
  auto scaled = storageRound(storageRound(g->c(0.2)) * x);
  auto y = storageRound(scaled + 0.5);
  return sdMin(g->c(1.0), sdMax(g->c(0.0), y));
}

}  // namespace kernelspec
}  // namespace sd
