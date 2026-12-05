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

#ifndef LIBND4J_ONEDNN_LAYOUT_PRIMITIVES_H
#define LIBND4J_ONEDNN_LAYOUT_PRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>

// ADR-0159 2026-10-30 follow-up: the LAYOUT/1 VendorPrimitive kind, sibling to
// onednnPrimitives.h's six kinds (eltwise/reduction/pooling/softmax/
// batchNorm/matmul/vmlErf) -- kept in its own file rather than added to that
// one so this migration does not need to lock a file another worker
// (delegationCore1) is actively editing for an unrelated fixup.
//
// This kind's `run()` is a DELIBERATE, behavior-preserving port of the
// existing hand-written PLATFORM_IMPL bodies it is meant to eventually
// replace (transpose.cpp/reshape.cpp), not a rewrite onto real oneDNN
// reorder calls: PERMUTE/TRANSPOSE still materializes via NDArray::permute +
// assign (never dnnl::reorder) because oneDNN's reorder primitive is the
// proven source of the SmolDocling patch-embed regression (see
// DelegationBackend.h's denseInDeclaredOrder() doc comment) and this file
// does not have build verification available to prove a real-oneDNN
// rewrite correct. SQUEEZE/FLATTEN/FLATTEN_2D keep reshape.cpp's existing
// flat dnnl::reorder copy, restricted to the exact same dense row-major
// admission reshape.cpp's own denseRowMajorPair already required (never
// widened to the broader C-or-F check denseInDeclaredOrder() uses --
// reshape.cpp's flat 1-D reorder assumes C-order element sequencing, so an
// F-order operand would silently copy the wrong element order).
namespace sd {
namespace ops {
namespace platforms {

kernelspec::VendorPrimitive& oneDnnLayoutPrimitive();

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ONEDNN_LAYOUT_PRIMITIVES_H
