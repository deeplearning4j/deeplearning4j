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

#ifndef LIBND4J_KERNELSPEC_MIOPENELEMENTS_H
#define LIBND4J_KERNELSPEC_MIOPENELEMENTS_H

#include <system/common.h>

// HAVE_MIOPEN is not a #cmakedefine01 macro in config.h.in (unlike
// HAVE_ONEDNN / HAVE_ARMCOMPUTE / HAVE_CUDNN): it may be undefined rather
// than 0, so this is guarded with #if defined(HAVE_MIOPEN), matching
// ops/declarable/platform/miopen/miopenUtils.h's own guard exactly.
#if defined(HAVE_MIOPEN)

#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/VendorAdmission.h>
#include <ops/declarable/platform/miopen/miopenBridge.h>

// MIOpen's ONE storage table (ADR-0154 VendorElementMap): which
// miopen_bridge::DataType holds each sd element kind. miopen_bridge::DataType
// (ops/declarable/platform/miopen/miopenBridge.h) is the ZLUDA bridge's own
// SDK-neutral enum, not a native ROCm/MIOpen header -- the actual MIOpen
// headers are isolated inside miopenBridge.cpp's translation unit, so this
// header (like miopenUtils.h) never sees them either. Shared by every eager
// MIOpen helper (platform/miopen, miopenBridgeDataType()).
//
// Only the scalar element types the bridge enum spells are mapped: FLOAT32,
// HALF -> FLOAT16, BFLOAT16, INT8, INT32, F64 -> DOUBLE (miopenDataType_t's
// own miopenDouble = 6, confirmed in the installed ROCm miopen.h; admission
// beyond this mapping is MIOpen's own solver/workspace probe, never a
// hardcoded exclusion here). An unmapped type is declined by admission,
// never substituted (the former miopenBridgeDataType() switch threw via its
// `default`; this preserves that -- no silent fallback).
//
// Only TUs already compiled with HAVE_MIOPEN include this header.

namespace sd {
namespace kernelspec {

const VendorElementMap<ops::platforms::miopen_bridge::DataType>& miopenStorageElements();

// Mapped by the storage table.
bool miopenStorageMapped(DataType type);

// The miopen_bridge::DataType that stores `type`; false when unmapped.
bool miopenMemoryStorage(DataType type, ops::platforms::miopen_bridge::DataType& out);

// The operand rule every eager MIOpen helper shares: storage-mapped,
// non-negative explicit strides with no zero stride on a size>1 axis, every
// dim / vendorStride representable as int32 (MIOpen's tensor descriptor
// fields are `int`). Mirrors cudnnOperandRule / aclOperandRule. Helpers
// narrow computeTypes (and layout) on a copy: conv2d/conv3dnew/
// depthwise_conv2d and pooling stage an arbitrary real layout through
// MIOpenOperand's packed device copy (miopenUtils.h) and therefore apply no
// layout admission at all to the operands it stages (miopenPackedInOrder
// handles any permuted-axis layout by copying, not by rejecting); this
// rule's layout clause is for the Tensor4D-only eager helpers (activation,
// softmax, batchnorm) that read or write the caller's buffer directly and so
// genuinely need the view itself to be representable.
VendorOperandRule miopenOperandRule(const char* vendor = "MIOpen");

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MIOPEN

#endif  // LIBND4J_KERNELSPEC_MIOPENELEMENTS_H
