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

#ifndef LIBND4J_ONEDNN_DENSE_RECURRENCE_PRIMITIVES_H
#define LIBND4J_ONEDNN_DENSE_RECURRENCE_PRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>

// ADR-0159 item E (2026-10-30 follow-up): DENSE_RECURRENCE/1 VendorPrimitive kinds, sibling to
// onednnLayoutPrimitives.h's LAYOUT/1 kind -- kept in its own file for the same reason that one
// is: this migration should not need to lock onednnPrimitives.h/.cpp for an unrelated fixup.
//
// Both kinds are DELIBERATE, behavior-preserving ports of the existing hand-written
// PLATFORM_IMPL/PLATFORM_CHECK bodies they replace (lstmLayer.cpp, gru.cpp): capability() is the
// old PLATFORM_CHECK's admission, decline-for-decline; run() is the old PLATFORM_IMPL's call into
// the SAME vendor-call body (lstmLayerMKLDNN / gruMKLDNN, both pure functions over explicit role
// pointers, unchanged by this migration) with its operand/output roles and activation/layout facts
// read from kernelspec::decodeDenseRecurrenceRegion(call) instead of a local INT_ARG/T_ARG/B_ARG
// decode or a graph::Context.
namespace sd {
namespace ops {
namespace platforms {

kernelspec::VendorPrimitive& oneDnnLstmLayerPrimitive();
kernelspec::VendorPrimitive& oneDnnGruPrimitive();

// The one uniform storage dtype (every operand sharing it) these two rows are registered for
// (onednnOps.cpp's appendOneDnnOps). Both the registration call (which projects it into the
// mapping's own "dense_recurrence_x_storage" structural constraint, DenseRecurrenceRegionMapping.cpp)
// and each primitive's own capability() (lstmLayer.cpp's allFloat32, gru.cpp's FLOAT32 check) read
// this one constant instead of a second hand-typed DataType::FLOAT32 literal, so a registration can
// never again structurally admit a dtype its own capability() declines (KernelSpecCatalogConsistencyTest's
// DELEGATION_ROW_SAMPLE_DECLINED). lstmLayer.cpp's capability() additionally accepts HALF (ISA-gated)
// and a non-uniform quantized tuple; neither is registered below, so neither is reachable through this
// derived path today -- raising either to a real option means registering a second/third mapping in the
// same change, never a capability()-only one.
inline constexpr DataType kOneDnnDenseRecurrenceUniformStorage = DataType::FLOAT32;

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ONEDNN_DENSE_RECURRENCE_PRIMITIVES_H
