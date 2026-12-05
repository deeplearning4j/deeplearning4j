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

#ifndef LIBND4J_KERNELSPEC_MPSELEMENTS_H
#define LIBND4J_KERNELSPEC_MPSELEMENTS_H

#include <array/DataType.h>
#include <graph/kernelspec/VendorAdmission.h>

// Metal Performance Shaders' ONE storage predicate (ADR-0154's VendorElementMap sibling for a
// vendor every eager helper (platform/mps) shares with every other delegation vendor (oneDNN, ACL,
// Accelerate, cuDNN, MIOpen): which sd element kind MPS stores. Unlike AclElements.h / OneDnnElements.h
// / CudnnElements.h, this is NOT a VendorElementMap<RealVendorEnum> keyed on the Apple SDK's
// MPSDataType: libnd4j/cmake/MainBuildFlow.cmake compiles every graph/kernelspec/impl/*.cpp
// translation unit (this one included) as plain C++ even on an Apple build -- only
// ops/declarable/platform/mps/*.mm and graph/metal/*.mm are switched to Objective-C++
// (LANGUAGE OBJCXX) there, by file extension. A plain-C++ TU cannot name MPSDataType (it lives in
// Metal.h, an Objective-C header), so this header states the one fact the real .mm helpers already
// enforce field-by-field (mpsConvPackedFloat, mps_blas.mm's dtype
// checks) without the Apple enum: every MPS helper in this codebase stages operands through a
// MPSMatrix / MPSGraph placeholder it builds as MPSDataTypeFloat32, and nothing else. A future MPS
// path that widens storage must widen this predicate (and prove the real .mm side maps the new kind
// to its own MPSDataType), not bypass it.
//
// Only TUs that build the central operand admission for MPS include this header; the real Apple
// enum is used only inside ops/declarable/platform/mps/*.mm, nowhere in graph/kernelspec.

namespace sd {
namespace kernelspec {

// True for the one sd::DataType every MPS helper's Metal buffer / MPSGraph placeholder actually
// stores (FLOAT32). No silent fallback: every other type is declined, never substituted.
bool mpsStorageMapped(DataType type);

// The operand rule every MPS eager helper (platform/mps) shares: storage-mapped (mpsStorageMapped),
// computeTypes narrowed to {FLOAT32} (MPS has no other compute path today), dense C-order strides
// (the row-major packed buffer every MPSMatrix / MPSGraph placeholder import assumes), no zero /
// negative stride. A call site overrides `layout` on the returned copy for an op whose kernel reads
// its operands in a different packing (batched_gemm's column-major MPSMatrix import).
VendorOperandRule mpsOperandRule(const char* vendor = "MPS");

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MPSELEMENTS_H
