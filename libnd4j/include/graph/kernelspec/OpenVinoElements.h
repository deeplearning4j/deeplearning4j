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

#ifndef LIBND4J_KERNELSPEC_OPENVINOELEMENTS_H
#define LIBND4J_KERNELSPEC_OPENVINOELEMENTS_H

#include <config.h>

#if HAVE_OPENVINO

#include <graph/kernelspec/ElementTypeTable.h>
#include <openvino/core/type/element_type.hpp>

// OpenVINO's ONE storage table (ADR-0154 VendorElementMap): which
// ov::element::Type holds each sd element kind. Shared by every OpenVINO
// consumer in the tree, each with its own admission over this one table,
// never a second one:
//   - OpenVinoGraphBackend.cpp's mapDataType / its reverse lookup: every
//     Parameter / Result / Constant edge of the backend's ov::Model, which
//     is why F64 IS mapped here (a tensor-level fact, unlike the compute
//     lane below).
//   - OpenVinoKernelExprLane.cpp's resultDtype / integerType: the
//     KernelExpr lane's compute/storage binding. bindTypes rejects DOUBLE
//     compute before either function is consulted (OpenVINO CPU runs real
//     arithmetic only in FLOAT32 or an integer/BOOL carrier), and
//     resultDtype/integerType each keep their own explicit type-class
//     guard ahead of the table lookup, so DOUBLE still never admits through
//     either -- the narrowing is that admission guard, not a second,
//     narrower table.
//   - OpenVinoKernelExprLane.cpp's storageOf: the reverse direction
//     (dataTypeOf) for every OV element type a value the lane holds can
//     carry, F64 included (bindTypes having already foreclosed a live
//     value from ever actually holding f64 makes that entry unreachable in
//     practice, not wrong to state).
// BOOL, F16, BF16, F32, F64, S8/16/32/64, U8/16/32/64 are mapped; the FP8
// kinds are not -- no OpenVINO lane in this tree stores or computes either.
//
// Only TUs already compiled against OpenVINO include this header.

namespace sd {
namespace kernelspec {

const VendorElementMap<ov::element::Type>& openVinoStorageElements();

// Mapped by the storage table.
bool openVinoStorageMapped(DataType type);

// Mapped by the storage table and held in a oneDNN memory by the CPU plugin's data ports: the
// mapped types of at most 4 bytes (oneDNN memory descriptors spell no f64 / i64 / u64).
bool openVinoMemoryStorageMapped(DataType type);

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_OPENVINO

#endif  // LIBND4J_KERNELSPEC_OPENVINOELEMENTS_H
