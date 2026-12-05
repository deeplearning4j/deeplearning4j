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

#ifndef LIBND4J_GRAPH_NATIVEREGIONSTAGING_H
#define LIBND4J_GRAPH_NATIVEREGIONSTAGING_H

#include <array/NDArray.h>
#include <graph/NativeSlotRegion.h>

#include <vector>

// ADR-0159 B7: NativeSlotRegionOperand's contract (NativeSlotRegion.h) is "a
// dense C-order host buffer" -- arr->buffer() of a strided or permuted view
// is NOT that. Every graph backend that marshals a NativeSlotRegion operand
// (oneDNN Graph's OneDnnGraphBackend.cpp, OpenVINO's regionOperand, ACL's
// AclNativeRegionFunction::run()) checked and staged this the same way, each
// in its own private, independently-maintained copy. This header is the ONE
// staging/writeback helper every one of them builds its operands through.
//
// This only answers "is this one NDArray's buffer already a dense C-order
// host buffer, and if not, how do I get one" -- resolving WHICH NDArray a
// wiring/plan source index names is a separate, already-shared concern
// (graph::planSourceArray, GraphBackendCommon.h); do not re-resolve a source
// index here.

namespace sd {
namespace graph {

// VendorTensorLayout::isDenseC (never shape::strideDescendingCAscendingF
// directly, AGENTS.md: that strict per-axis predicate is wrong on a view --
// it does not ignore size-1 axes the way every other vendor layout check,
// cuDNN/MPS/Accelerate included, already does).
bool isDenseCOrderOperand(NDArray* arr);

// One NativeSlotRegion INPUT operand for `arr`: zero-copy when `arr` is
// already dense C-order; otherwise staged through a fresh `arr->dup('c')`
// appended to `staging` (raw, caller-owned pointers -- delete every entry
// once the execute() call this operand serves has returned).
NativeSlotRegionOperand makeDenseNativeRegionInput(NDArray* arr, std::vector<NDArray*>& staging);

// A pending OUTPUT writeback: the region wrote into `scratch`'s dense
// buffer in place of `target`'s own (non-dense) one. The caller must call
// `target->assign(*scratch)` (NDArray::assign respects target's own
// strides) once execute() returns, then `delete scratch`.
struct NativeRegionOutputWriteback {
  NDArray* target = nullptr;
  NDArray* scratch = nullptr;
};

// One NativeSlotRegion OUTPUT operand for `arr`: zero-copy when `arr` is
// already dense C-order; otherwise a fresh dense scratch buffer (same
// shape/dtype, `arr`'s own context) and a writeback record pushed onto
// `writebacks`.
NativeSlotRegionOperand makeDenseNativeRegionOutput(NDArray* arr, std::vector<NativeRegionOutputWriteback>& writebacks);

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_NATIVEREGIONSTAGING_H
