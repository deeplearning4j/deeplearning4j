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

#ifndef LIBND4J_KERNELSPEC_NNAPIELEMENTS_H
#define LIBND4J_KERNELSPEC_NNAPIELEMENTS_H

#include <config.h>

#if HAVE_NNAPI

#include <android/NeuralNetworks.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/VendorAdmission.h>

#include <cstdint>

// NNAPI's ONE storage table (ADR-0154 VendorElementMap): which
// ANeuralNetworksOperandType code (a plain int32_t, not an enum class) holds
// each sd element kind. Shared by the NNAPI lane (NnapiKernelExprLane.cpp)
// and NnapiGraphBackend.cpp's own operand construction -- previously two
// hand-written, independently-maintained copies of the same four-entry
// table (toNnapiOperandType / nnapiElements()).
//
// INT8/UINT8 are deliberately not mapped: this backend has no quantization
// parameter plumbing (scale/zero-point), and declaring QUANT8 operands with
// scale = 0 would be an invalid model. BOOL is ANEURALNETWORKS_TENSOR_BOOL8.
// BFLOAT16 is not mapped either: NNAPI has no bfloat16 type. A BFLOAT16 input
// binds as its bytes (kNnapiBf16Bytes*, NnapiKernelExprLane.h) and the lane
// reads it as its exact FLOAT32 widen; no operand is ever stored as BFLOAT16.
//
// Only TUs already compiled against the Android NDK's NNAPI headers include
// this header.

namespace sd {
namespace kernelspec {

const VendorElementMap<int32_t>& nnapiStorageElements();
bool nnapiStorageMapped(DataType type);

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_NNAPI

#endif  // LIBND4J_KERNELSPEC_NNAPIELEMENTS_H
