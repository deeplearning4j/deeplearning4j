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

#ifndef LIBND4J_KERNELSPEC_MLXELEMENTS_H
#define LIBND4J_KERNELSPEC_MLXELEMENTS_H

#include <config.h>

#if HAVE_MLX

#include <graph/kernelspec/ElementTypeTable.h>
#include <mlx/dtype.h>

// MLX's ONE storage table (ADR-0154 VendorElementMap): which mlx::core::Dtype
// holds each sd element kind. Shared by every MLX consumer in the tree, each
// with its own admission over this one table, never a second one:
//   - MlxIRBuilder.cpp's tensor-level `dtype()`: every MLX array materialized
//     from framework operand storage; throws on a miss.
//   - MlxKernelExprLane.cpp's storageOf: the reverse direction (dataTypeOf)
//     for every MLX dtype a value the lane holds can carry, DOUBLE included
//     (the lane's own exact-DOUBLE value-routing path puts mx::float64 on
//     lane.compute/lane.storage; MlxIRBuilder's tensor-level dtype() needs it
//     for the same reason).
//   - MlxKernelExprLane.cpp's resultDtype / integerDtype: the KernelExpr
//     lane's narrower compute/storage binding. Each keeps its own explicit
//     type-class guard ahead of the table lookup (resultDtype's HALF/
//     BFLOAT16/FLOAT32/BOOL whitelist, integerDtype's isInteger() check), so
//     DOUBLE still never admits through either -- the narrowing is that
//     admission guard, not a second, narrower table.
// BOOL, the four floats (HALF/BFLOAT16/FLOAT32/DOUBLE) and the eight integer
// widths are mapped; the two FLOAT8 kinds are not -- this MLX build has no
// FP8 dtype. mlx::core::Dtype is not default-constructible, so the map's
// "unmapped" slot is an existing value (float32) that never collides with a
// real lookup.
//
// Only TUs already compiled against MLX include this header; it pulls the
// lightweight dtype-only header, never mlx.h.

namespace sd {
namespace kernelspec {

const VendorElementMap<mlx::core::Dtype>& mlxStorageElements();

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLX

#endif  // LIBND4J_KERNELSPEC_MLXELEMENTS_H
