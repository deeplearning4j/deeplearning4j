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

#ifndef LIBND4J_KERNELSPEC_EXPRNODECOPY_H
#define LIBND4J_KERNELSPEC_EXPRNODECOPY_H

#include <graph/kernelspec/KernelExpr.h>

#include <cstdint>
#include <functional>

// The one structural copy of an ExprGraph node into another graph. Every pass
// that rebuilds a body (composition, integral promotion, the unsigned range
// fold, reduce-step extraction, fused-chain inlining, INPUT_SHIFTED / last-axis
// resolution) used to carry its own switch over the ops whose payload is not
// an operand -- CONVERT's target dtype, LOOP_RESULT's slot, LOOP_CARRIED's
// boolean tag, INPUT_GATHER's table, BOUNDED_LOOP's body, INPUT_SHIFTED's
// offset, a CONST_F's position-carrier tag -- and each switch dropped a
// different subset of them through the generic unary/binary/ternary builders.
// This copy reproduces every payload; callers decide only what is theirs to
// decide: how an operand is remapped, how a loop body is rebuilt, and (by
// handling those ops before calling here) how INPUT / SCALAR_PARAM leaves are
// renumbered. Node policy (computeType / noContraction) stays with the caller.

namespace sd {
namespace kernelspec {

// Copies node `i` of `src` into `out`. `operand` maps a `src` node index (an
// a / b / c child, a gather axis coordinate, a loop initial value) to its
// already-copied Expr in `out`. `loopBody` rebuilds a BOUNDED_LOOP's
// standalone body graph; pass `copyLoopBodyVerbatim` when the pass does not
// rewrite loop bodies. `inputOf`, when set, renumbers every tensor-input
// ordinal a leaf reads (INPUT, INPUT_SHIFTED, INPUT_GATHER) -- a renumbering
// pass must also renumber loop bodies, which `renumberExprInputs` does.
Expr copyExprNode(ExprGraph& out, const ExprGraph& src, int32_t i, const std::function<Expr(int32_t)>& operand,
                  const std::function<ExprGraph(const ExprGraph&)>& loopBody,
                  const std::function<int32_t(int32_t)>& inputOf = nullptr);

ExprGraph copyLoopBodyVerbatim(const ExprGraph& body);

// The whole of `src` -- every node with its policy, the root and extra
// outputs, loop bodies recursively -- with every tensor-input ordinal i a
// leaf reads renumbered to inputOf(i).
ExprGraph renumberExprInputs(const ExprGraph& src, const std::function<int32_t(int32_t)>& inputOf);

// Whether `graph` or any loop body nested in it reads an operand leaf (INPUT,
// INPUT_SHIFTED, INPUT_GATHER or SCALAR_PARAM).
bool exprGraphReadsOperands(const ExprGraph& graph);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EXPRNODECOPY_H
