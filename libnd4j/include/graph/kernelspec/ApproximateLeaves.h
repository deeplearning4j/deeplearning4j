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

#ifndef LIBND4J_KERNELSPEC_APPROXIMATELEAVES_H
#define LIBND4J_KERNELSPEC_APPROXIMATELEAVES_H

#include <array/DataType.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/TranscendentalUlpBounds.h>

#include <cstdint>
#include <vector>

// The declared-approximate leaves of an ExprGraph: the nodes whose op declares
// a nonzero exprCompositionApproximateUlpBound (KernelExprMath.h) and that the
// lane in question composes. This is the one definition of "declared and
// composed". Both row-level bound models read it: the flat sensitivity walk
// (KernelSpecConsistency.cpp's composedTranscendentalUlpBound overloads, which
// scale each leaf's tolerance by a unit-gain path count) and the per-element
// leaf envelope (graph/reference/LeafEnvelope.h, which replays the row's graph
// with each leaf moved across its tolerance).
//
// A second kind of leaf is declared beside it: a node a lane evaluates with its
// target's own library, under the lane's registered transcendental evaluator
// (TranscendentalUlpBounds.h). That bound depends on the output dtype, so it is
// read through the overloads that take one and is kept in vendorUlpBound, never
// folded into the dtype-free ulpBound the composed walk and CONTRACT_ROW_ULP
// state.

namespace sd {
namespace kernelspec {

struct ApproximateLeaf {
  // Index into ExprGraph::nodes() of the graph the leaf was found in.
  int32_t node = -1;
  ExprOp op = ExprOp::INPUT;
  // The op's declared tolerance, in ULP of the compute type, against native's
  // single call (exprCompositionApproximateUlpBound). For a leaf returned by the
  // output-dtype overload of declaredApproximateLeaves this already includes
  // vendorUlpBound, so a displacement radius read from it covers both.
  double ulpBound = 0.0;
  // The share of ulpBound that the lane's transcendental evaluator declares
  // (declaredTranscendentalUlp), in ULP of the output dtype; 0.0 for a leaf the
  // lane does not evaluate with its target's own library.
  double vendorUlpBound = 0.0;
  // True when the vendor share comes from primitives a composition of `op`
  // reaches (the lane composes `op` over its own vendor primitives), false when
  // the node itself is the lane's vendor primitive.
  bool vendorViaComposition = false;
};

// The transcendental evaluator `lane` declares in its registered traits
// (LaneTableTraits::transcendentalEvaluator); EXACT when it declares none or its
// traits cannot be read, which leaves every row of the lane bit-exact.
TranscendentalEvaluator laneTranscendentalEvaluator(const RegisteredLaneTables& lane);

// The vendor-evaluated leaves of `graph` on `lane` for an output of
// `outputType`, in ascending node order, with `evaluator` the lane's declared
// evaluator: a node whose op `lane` TRANSLATES and `evaluator` evaluates with its
// own primitive (transcendentalEvaluates), and a node `lane` COMPOSES whose
// composition reaches such a primitive (each distinct reached op counted once).
// Empty for EXACT and for an evaluator whose bound depends on the argument
// (transcendentalEvaluatorHasRowBound): such a lane stays on the strict path.
// Each leaf carries its share in vendorUlpBound and ulpBound alike.
std::vector<ApproximateLeaf> declaredVendorLeaves(const ExprGraph& graph, const RegisteredLaneTables& lane,
                                                  TranscendentalEvaluator evaluator, DataType outputType);

// Every node of `graph`, in ascending node order, whose op declares a nonzero
// approximate ULP tolerance and, when `lane` is given, that `lane`'s own
// registered table COMPOSES (RegisteredLaneTables::exprPrimitive reports
// PrimitiveTranslation::COMPOSED). A lane that translates the op exactly, or
// SUPPLIES it to native, contributes no leaf for it.
//
// `lane == nullptr` is the DELEGATE reading: one vendor call reproduces the
// row's entire central program, so there is no per-leaf "translated exactly"
// option and every declared node counts. A lane with no exprPrimitive
// accessor, or one whose accessor throws for an op, declares no leaf for that
// op: the under-counting default only ever leaves a row on the strict
// raw-bit-exact path, never admits one.
std::vector<ApproximateLeaf> declaredApproximateLeaves(const ExprGraph& graph, const RegisteredLaneTables* lane);

// The composed leaves above and the vendor leaves of `lane` for an output of
// `outputType`, merged by node: a node both composed-approximate and
// vendor-evaluated is one leaf whose ulpBound is the sum of the two and whose
// vendorUlpBound is the vendor share. `lane == nullptr` is the DELEGATE reading
// and carries no vendor leaf (a delegated call states its own bound).
std::vector<ApproximateLeaf> declaredApproximateLeaves(const ExprGraph& graph, const RegisteredLaneTables* lane,
                                                       DataType outputType);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_APPROXIMATELEAVES_H
