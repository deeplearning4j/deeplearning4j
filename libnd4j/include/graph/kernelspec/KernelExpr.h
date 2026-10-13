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

#ifndef LIBND4J_KERNELSPEC_KERNELEXPR_H
#define LIBND4J_KERNELSPEC_KERNELEXPR_H

#include <cstdint>
#include <string>
#include <vector>

// Kernel expression DSL (ADR-0116). A tiny, dependency-free scalar expression
// AST used to author an op's elementwise math (or a reduction's
// init/combine/finalize triple) exactly once. Backend emitters interpret the
// AST into their own IR (Triton TTIR, CPU MLIR, Vulkan linalg bodies, MLX).
//
// StableHLO consumes this AST in production; the shared MLIR interpreter is
// available to other emitters. CUDA Triton currently uses its category emitters.
//
// Semantics contract for interpreters:
// - All INPUT values are assumed pre-promoted to one common float compute type
//   by the caller (mirrors the existing category emitters' promoteToFloat /
//   commonFloatType behavior).
// - STORAGE_ROUND narrows to the declared op storage dtype and re-promotes;
//   emitters must receive that dtype separately from the compute values.
// - Comparison / logical nodes produce boolean values; they may only feed
//   AND / OR / NOT / SELECT-condition positions.
// - SCALAR_PARAM(i) is the op's i-th declared scalar (tArgs-backed); v1
//   interpreters bake the resolved value as a constant, matching today's
//   Triton and Vulkan behavior.

namespace sd {
namespace kernelspec {

enum class ExprOp : uint8_t {
  // leaves
  INPUT = 0,
  SCALAR_PARAM,
  CONST_F,
  // unary
  NEG,
  ABS,
  EXP,
  LOG,
  SQRT,
  TANH,
  SIN,
  COS,
  ERF,
  FLOOR,
  CEIL,
  ROUND,
  NOT,
  // binary
  ADD,
  SUB,
  MUL,
  DIV,
  POW,
  MIN,
  MAX,
  CMP_LT,
  CMP_LE,
  CMP_GT,
  CMP_GE,
  CMP_EQ,
  CMP_NE,
  AND,
  OR,
  // ternary
  SELECT,
  // Round to the op's declared storage dtype, then return to compute dtype.
  // This is a semantic conversion barrier, not round-to-integer arithmetic.
  STORAGE_ROUND,
  // unary, appended after STORAGE_ROUND so existing ordinals stay stable.
  // True e^x - 1 / log(1 + x) (no cancellation near 0); interpreters must
  // lower them to an accurate primitive, never exp(x) - 1 / log(1 + x).
  EXPM1,
  LOG1P,
  // ADR-0123 I2 primitives. Append only: the published 0..34 ordinals are stable.
  ERFC,
  ATAN2,
  FMOD,  // Dividend-sign floating remainder, not floor modulus.
  RINT,  // Round to nearest, ties to even; distinct from ROUND.
  ASIN,
  ACOS,
  ATAN,
  SINH,
  COSH,
  ASINH,
  ACOSH,
  ATANH,
  TRUNC  // Truncate toward zero; distinct from STORAGE_ROUND.
};

int exprOpArity(ExprOp op);
const char* exprOpName(ExprOp op);
// True for ops whose result is boolean (comparisons and logical ops).
bool exprOpIsBooleanProducing(ExprOp op);

struct ExprNode {
  ExprOp op;
  int32_t a = -1;      // first child index
  int32_t b = -1;      // second child index
  int32_t c = -1;      // third child index
  double f = 0.0;      // CONST_F payload
  int32_t index = -1;  // INPUT / SCALAR_PARAM ordinal
};

class ExprGraph;

// Lightweight authoring handle. Valid only while its ExprGraph is alive and
// has not been moved; handles are never stored in a KernelSpec.
class Expr {
 public:
  Expr() = default;
  Expr(ExprGraph* g, int32_t idx) : graph_(g), idx_(idx) {}
  int32_t index() const { return idx_; }
  ExprGraph* graph() const { return graph_; }
  bool valid() const { return graph_ != nullptr && idx_ >= 0; }

 private:
  ExprGraph* graph_ = nullptr;
  int32_t idx_ = -1;
};

// Arena of expression nodes. Nodes are appended in construction order, so
// every child index is strictly smaller than its parent's index (the graph is
// topologically ordered by construction).
class ExprGraph {
 public:
  Expr input(int32_t i);
  Expr scalarParam(int32_t i);
  Expr c(double value);

  Expr unary(ExprOp op, Expr a);
  Expr binary(ExprOp op, Expr a, Expr b);
  Expr ternary(ExprOp op, Expr a, Expr b, Expr c);

  void setRoot(Expr root);
  int32_t rootIndex() const { return root_; }
  const std::vector<ExprNode>& nodes() const { return nodes_; }
  bool empty() const { return nodes_.empty(); }

  // Highest referenced INPUT / SCALAR_PARAM ordinal + 1 (0 when none).
  int32_t inputArity() const;
  int32_t scalarArity() const;

  // Empty string when structurally valid, otherwise a description of the
  // first problem found (bad arity, forward reference, non-boolean operand in
  // a boolean position, NaN constant, unset root, ...).
  std::string validate() const;
  std::string toString() const;

 private:
  Expr push(ExprNode node);

  std::vector<ExprNode> nodes_;
  int32_t root_ = -1;
};

// ── arithmetic sugar ────────────────────────────────────────────────────────
Expr operator+(Expr a, Expr b);
Expr operator-(Expr a, Expr b);
Expr operator*(Expr a, Expr b);
Expr operator/(Expr a, Expr b);
Expr operator-(Expr a);

Expr operator+(Expr a, double b);
Expr operator+(double a, Expr b);
Expr operator-(Expr a, double b);
Expr operator-(double a, Expr b);
Expr operator*(Expr a, double b);
Expr operator*(double a, Expr b);
Expr operator/(Expr a, double b);
Expr operator/(double a, Expr b);

// ── comparisons (produce boolean values) ────────────────────────────────────
Expr operator<(Expr a, Expr b);
Expr operator<=(Expr a, Expr b);
Expr operator>(Expr a, Expr b);
Expr operator>=(Expr a, Expr b);
Expr eq(Expr a, Expr b);
Expr ne(Expr a, Expr b);

Expr operator<(Expr a, double b);
Expr operator<=(Expr a, double b);
Expr operator>(Expr a, double b);
Expr operator>=(Expr a, double b);

// ── named math helpers ──────────────────────────────────────────────────────
Expr exp(Expr x);
Expr log(Expr x);
Expr expm1(Expr x);               // raw e^x - 1 primitive (see sdExpm1)
Expr log1p(Expr x);               // raw log(1 + x) primitive (see sdLog1p)
Expr sqrt(Expr x);
Expr tanh(Expr x);
Expr sin(Expr x);
Expr cos(Expr x);
Expr erf(Expr x);
Expr abs(Expr x);
Expr floor(Expr x);
Expr ceil(Expr x);
Expr round(Expr x);
Expr storageRound(Expr x);
Expr pow(Expr base, Expr e);
Expr pow(Expr base, double e);
Expr min(Expr a, Expr b);
Expr max(Expr a, Expr b);
Expr min(Expr a, double b);
Expr max(Expr a, double b);

// ── logical / selection ─────────────────────────────────────────────────────
Expr logicalAnd(Expr a, Expr b);
Expr logicalOr(Expr a, Expr b);
Expr logicalNot(Expr a);
Expr select(Expr cond, Expr onTrue, Expr onFalse);

// ── composite helpers (expand into primitive nodes) ─────────────────────────
// Native sd::math contracts (math/templatemath.h):
//   sdExp   = exp(clamp(x, -88, 88))                       (sd_exp)
//   sdExpm1 = expm1(clamp(x, -88, 88))                     (sd_expm1)
//   sdLog1p = x == -1 ? log(SD_EPSILON) : log1p(x)         (sd_log1p; the pole
//             is sd_log(0), which substitutes SD_EPSILON for the zero)
//   sdMax   = a > b ? a : b                                (sd_max)
//   sdMin   = a < b ? a : b                                (sd_min)
// MIN / MAX nodes propagate NaN and order -0 < +0; sd_max / sd_min return b
// for a NaN in either compare and keep the operand order on +-0 ties. Native
// pairwise, scalar-threshold and clip ops are these selects, not MIN / MAX.
Expr sdExp(Expr x);
Expr sdExpm1(Expr x);
Expr sdLog1p(Expr x);
Expr sdMax(Expr a, Expr b);
Expr sdMin(Expr a, Expr b);
Expr sigmoid(Expr x);              // 1 / (1 + sdExp(-x))
Expr silu(Expr x);                 // x * sigmoid(x)
Expr relu(Expr x);                 // x < 0 ? 0 : x (scalar::RELU, threshold 0)
// sd_softplus<T, T>: max(x, 0) + sdLog1p(sdExp(-|x|)), with the native
// storage-type rounding of each T-typed intermediate (identity for F32/F64).
Expr softplus(Expr x);
// sd_tanh<T, T> with its own pow formula, T-rounded like native. The FLOAT32
// specialization (copysign form, -0 -> -0) and the generic HALF / BFLOAT16 /
// DOUBLE form (-0 -> +0) are told apart through STORAGE_ROUND. This is not the
// TANH node, which interpreters lower to their own tanh.
Expr sdTanh(Expr x);
// Mish: x * sd_tanh(softplus(x)) using sd_tanh's own pow formula (exact on
// softplus's non-negative range), T-rounded like native Mish. Not the TANH node.
Expr mish(Expr x);
Expr clamp(Expr x, Expr lo, Expr hi);
Expr clamp(Expr x, double lo, double hi);
// HardSigmoid (ops.h): sd_min(1, sd_max(0, 0.2 * x + 0.5)), each T-typed
// product/sum rounded to storage (identity for F32/F64).
Expr hardSigmoid(Expr x);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNELEXPR_H
