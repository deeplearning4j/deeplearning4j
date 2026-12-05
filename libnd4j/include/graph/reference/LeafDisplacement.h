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

#ifndef LIBND4J_GRAPH_REFERENCE_LEAFDISPLACEMENT_H
#define LIBND4J_GRAPH_REFERENCE_LEAFDISPLACEMENT_H

#include <array/DataType.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/reference/ReferenceValue.h>

#include <cstddef>
#include <cstdint>
#include <vector>

// Moves one libm leaf of a reference-lane evaluation across the float lattice.
//
// The reference lanes (ReferenceKernelLane.h) evaluate a row's ExprGraph with
// real element bits. A declared-approximate leaf (EXP, SIN, COS, ERF, ERFC:
// ApproximateLeaves.h) is where a compiled lane's result may legitimately
// differ from the reference by its declared tolerance. A LeafDisplacementScope
// makes the reference interpreter's statement for chosen graph nodes return
// its libm result moved by an integer number of lattice steps, so a replay of
// the same graph under the same compute type shows exactly how every
// downstream operation (including each one's own rounding) carries that
// deviation to the output. LeafEnvelope.h drives the replays.
//
// Identity: a node is named by its address inside the graph the scope was
// constructed over. Both reference lanes call the same statement with the walk's
// own `const ExprNode&` for every chunk and occurrence, so the address is
// independent of chunking and of the lane. A graph the walk copies (a composed
// body) lies outside the scoped range and is never displaced; hit() reports
// which scoped nodes were reached so a caller can tell.
//
// Scope state is thread-local and restored on destruction. The interpreter
// walks on the calling thread, so a scope covers exactly the evaluations the
// constructing thread runs while it is alive; an evaluation on another thread
// sees no scope.

namespace sd {
namespace kernelspec {
namespace reference {

class LeafDisplacementScope {
 public:
  // `base`/`count`: the scoped graph's node array (ExprGraph::nodes().data(),
  // .size()). steps[k] is the displacement of node base+k in lattice steps
  // (positive toward +infinity, negative toward -infinity); 0 observes the node
  // without moving it. steps.size() must equal count.
  LeafDisplacementScope(const ExprNode* base, size_t count, std::vector<int> steps);
  ~LeafDisplacementScope();
  LeafDisplacementScope(const LeafDisplacementScope&) = delete;
  LeafDisplacementScope& operator=(const LeafDisplacementScope&) = delete;

  // Per scoped node: 1 once the interpreter's statement for it ran under this scope.
  const std::vector<uint8_t>& hit() const { return hit_; }

  // displaceDeclaredLeaf's work for the node range this scope covers.
  RefValue displace(RefValue result, const ExprNode& node, DataType compute);

 private:
  const ExprNode* base_;
  size_t count_;
  std::vector<int> steps_;
  std::vector<uint8_t> hit_;
  LeafDisplacementScope* previous_;
};

// The hook the interpreter's libm statement applies to its result. Without an
// active scope on this thread, for a node outside the scoped range, or for a
// node whose step is 0, `result` is returned unchanged. Otherwise each finite
// normal element moves by the node's step count in the compute type's lattice
// (FLOAT32 or DOUBLE; the interpreter evaluates a libm leaf in no other type).
// The move saturates at the normal range: no element is ever carried into
// infinity, zero, a subnormal or NaN, and an element that already is one of
// those is left as it is.
RefValue displaceDeclaredLeaf(RefValue result, const ExprNode& node, DataType compute);

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_LEAFDISPLACEMENT_H
