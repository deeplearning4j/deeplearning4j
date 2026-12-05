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

#ifndef LIBND4J_ONEDNN_IDIOM_PRIMITIVES_H
#define LIBND4J_ONEDNN_IDIOM_PRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>

// ELEMENTWISE_BINARY/1 primitives (ADR-0159 G18 part 2) that live outside
// onednnPrimitives.cpp, sibling to onednnDenseRecurrencePrimitives.h: the
// exact binary arithmetic and the cast.
namespace sd {
namespace ops {
namespace platforms {

// ELEMENTWISE_BINARY/1 BINARY_OP ADD / SUB / MUL / DIV: one dnnl binary_add /
// binary_sub / binary_mul / binary_div, a single IEEE f32 operation per element,
// so exact. EITHER a or b may
// be FULL, BROADCAST (dense C-order at its right-aligned shape) or one
// broadcast element -- oneDNN's own binary primitive documents broadcast on
// either source; z may be a (in place on src0), never b, and only when a is
// FULL. FLOAT32, plus BFLOAT16 / HALF where the CPU computes them. Defined in
// onednnIdiomPrimitives.cpp.
kernelspec::VendorPrimitive& oneDnnBinaryArithmeticPrimitive();

// CAST/1: one dnnl::reorder per call, converting the forwarded input's
// storage into the output's storage at identical shape (projectCastRegion,
// RowDispatch.cpp -- a cast never broadcasts). Registered per (from, to) pair
// the reorder computes as native's function (castPairRejection); a pair it
// declines is a different function (float -> integer truncation, integer
// wrap), never an edge convention. Defined in onednnIdiomPrimitives.cpp.
kernelspec::VendorPrimitive& oneDnnCastPrimitive();

// ELEMENTWISE_BINARY/1 IDIOM PRELU: one dnnl::prelu_forward; x FULL, alpha
// FULL / BROADCAST / one element; z may be x. FLOAT32, plus BFLOAT16 / HALF
// where the CPU computes them. Defined in onednnIdiomPrimitives.cpp.
kernelspec::VendorPrimitive& oneDnnPreluPrimitive();

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ONEDNN_IDIOM_PRIMITIVES_H
