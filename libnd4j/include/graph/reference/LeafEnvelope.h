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

#ifndef LIBND4J_GRAPH_REFERENCE_LEAFENVELOPE_H
#define LIBND4J_GRAPH_REFERENCE_LEAFENVELOPE_H

#include <graph/dispatch/EagerDispatch.h>
#include <system/common.h>

#include <cstdint>
#include <string>

// The per-element leaf envelope of a row.
//
// A compiled lane may differ from the reference lane at a declared-approximate
// leaf (EXP, SIN, COS, ERF, ERFC) by that leaf's declared tolerance
// (exprCompositionApproximateUlpBound). What that costs at the row's output is
// not a fixed multiple of the tolerance: a sum that cancels downstream of the
// leaf turns one leaf ULP into several output ULP, and every downstream
// operation rounds again. The envelope measures it instead of modelling it:
// the row's own ExprGraph is replayed on the reference interpreter
// (ReferenceKernelLane.h) in the row's own compute type, once for every integer
// lattice displacement of the leaves that stays inside their declared
// tolerances (LeafDisplacement.h), and per output element
//
//   E_i = max over displacements d of |F_d,i - F_0,i|    (F_d,i finite)
//
// bounds how far any lane whose leaves lie within tolerance, and whose other
// operations round as IEEE operations in that compute type, can be from the
// undisplaced result F_0. The envelope contains no constant of its own; the only
// number is each leaf's declared tolerance.
//
// Scope. Only rows for which that claim holds are answered: a pointwise map
// (every output element depends on the operands at that element alone), with a
// floating output, where every leaf reaches that output through operations
// that are continuous in their operands. Anything else is declined by name and
// the caller keeps its own bound unchanged.
//
// One exception is answered through this same entry instead: a RowGraph row
// held to its composite error envelope -- a graph with a node that is not
// linear that contracts, or whose row declares no other bound
// (ReferenceLaneHarness.h's rowUsesCompositeEnvelope). Its envelope is the
// composite error envelope (compositeEnvelopeOfEagerCall): a radius propagated
// node by node through the row's own graph, centred on native's walk of it.
// That envelope never declines; a node it cannot bound returns
// "COMPOSITE_ENVELOPE_REJECTS:<node and reason>", which a caller surfaces as
// a failure.

namespace sd {
namespace kernelspec {
namespace reference {

// Budget on the joint displacement grid of one row: the product, over the
// declared-approximate leaves that reach the requested output, of
// (2 * floor(tolerance) + 1) lattice displacements per leaf. Cost model: one
// grid point is one evaluation on BOTH reference lanes over the row's real
// operands, and a row costs gridPoints + 2 such evaluations (the undisplaced
// evaluation twice, to prove it repeatable, every other grid point once, and a
// last undisplaced evaluation that leaves the caller's outputs holding F_0).
// The grid is joint rather than one leaf at a time so interacting leaves are
// covered (exp(a) - exp(b) is largest when the two move in opposite
// directions), and chained leaves are covered because a downstream leaf is
// recomputed from its displaced argument. 625 is five displacements (+-2
// around the declared 2 ULP) for each of four leaves; a row beyond it is
// declined and keeps its caller's bound, never a looser one.
constexpr int64_t kLeafEnvelopeMaxGridPoints = 625;

// Evaluates the leaf envelope of output `outputIndex` of `call` on the
// reference lane.
//
// laneEngine: the registered lane under test (RegisteredLaneTables::engine);
//   only the leaves that lane COMPOSES are displaced. nullptr is the DELEGATE
//   reading: one vendor call reproduces the whole row, so every declared leaf
//   counts.
// envelope: `length` doubles, one per element of the output in C order,
//   written only when the return value is empty. Each is the absolute
//   distance, in the output's value domain, that the displaced replays reach
//   from F_0.
//
// Returns "" on success; `call`'s outputs then hold F_0 exactly as
// evaluateEagerCallOnReferenceLane leaves them. Otherwise nothing is written to
// `envelope` and the result is either
//   "ENVELOPE_DECLINES:<reason>" -- the envelope does not apply to this call
//       (no declared-approximate leaf, not a pointwise map, a leaf feeding a
//       decision, a grid beyond kLeafEnvelopeMaxGridPoints, a reference
//       evaluation that is not repeatable, a row whose first undisplaced
//       evaluation the interpreter cannot run); the caller keeps its own
//       bound; or
//   the reference lane's own verdict for the evaluation
//       (evaluateEagerCallOnReferenceLane: "NO_PROGRAM",
//       "REFERENCE_DECLINES:<reason>", "CONTRACT_VIOLATION:<what>",
//       "MODE_DIVERGENCE", "LANE_THREW:<what>" from any later evaluation).
// Throws on a call that violates this function's own contract (no envelope
// buffer, an output index the call does not have, a length that differs from
// the output's).
std::string evaluateLeafEnvelopeOnReferenceLane(const EagerInvocation& call, const char* laneEngine, int outputIndex,
                                                double* envelope, LongType length);

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_LEAFENVELOPE_H
