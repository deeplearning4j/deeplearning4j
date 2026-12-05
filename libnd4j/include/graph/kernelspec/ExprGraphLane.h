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

#ifndef LIBND4J_KERNELSPEC_EXPRGRAPHLANE_H
#define LIBND4J_KERNELSPEC_EXPRGRAPHLANE_H

#include <graph/kernelspec/KernelExpr.h>

#include <limits>

// ADR-0141: the lane a `template <typename Lane>` kernel template runs on when
// a contract states its math as an ExprGraph (a NormProgram pass, a map, an
// epilogue). Each primitive appends the one node the scalar lanes' C++
// operator computes, so the graph a template builds here is the math the
// native kernels instantiating the same template run, and every compiled lane
// emits it from the graph. Host only: KernelExpr.h is.

namespace sd {
namespace kernelspec {

struct ExprGraphLane {
  using Value = Expr;
  ExprGraph& graph;

  Expr constant(double v) const { return graph.c(v); }
  Expr negativeInfinity() const { return graph.c(-std::numeric_limits<double>::infinity()); }
  Expr positiveInfinity() const { return graph.c(std::numeric_limits<double>::infinity()); }
  Expr add(Expr a, Expr b) const { return a + b; }
  Expr subtract(Expr a, Expr b) const { return a - b; }
  Expr multiply(Expr a, Expr b) const { return a * b; }
  Expr divide(Expr a, Expr b) const { return a / b; }
  Expr absolute(Expr x) const { return sd::kernelspec::abs(x); }
  Expr greater(Expr a, Expr b) const { return a > b; }
  Expr less(Expr a, Expr b) const { return a < b; }
  // ConvolutionTemplates.h's window formulas (inWindowRange, backwardTapPosition) over an integral
  // position graph: DIV there is C's truncating quotient, and the remainder is its FMOD expansion.
  Expr greaterOrEqual(Expr a, Expr b) const { return a >= b; }
  Expr lessThan(Expr a, Expr b) const { return a < b; }
  Expr divideSigned(Expr a, Expr b) const { return a / b; }
  Expr remainderSigned(Expr a, Expr b) const { return a - (a / b) * b; }
  Expr equal(Expr a, Expr b) const { return eq(a, b); }
  Expr notEqual(Expr a, Expr b) const { return ne(a, b); }
  Expr logicalOr(Expr a, Expr b) const { return sd::kernelspec::logicalOr(a, b); }
  Expr logicalAnd(Expr a, Expr b) const { return sd::kernelspec::logicalAnd(a, b); }
  Expr select(Expr condition, Expr onTrue, Expr onFalse) const {
    return sd::kernelspec::select(condition, onTrue, onFalse);
  }
  Expr sdExp(Expr x) const { return sd::kernelspec::sdExp(x); }
  Expr logarithm(Expr x) const { return sd::kernelspec::log(x); }
  Expr squareRoot(Expr x) const { return sd::kernelspec::sqrt(x); }
  Expr storageRound(Expr x) const { return sd::kernelspec::storageRound(x); }
  // The sum of a product; the compiled lanes contract it into one rounding.
  Expr multiplyAdd(Expr a, Expr b, Expr c) const { return a * b + c; }
  // A compiled lane drops the STORAGE_ROUND when the storage type is the
  // accumulator, leaving the sum of a product it contracts.
  Expr roundedMultiplyAdd(Expr a, Expr b, Expr c) const { return sd::kernelspec::storageRound(a * b) + c; }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EXPRGRAPHLANE_H
