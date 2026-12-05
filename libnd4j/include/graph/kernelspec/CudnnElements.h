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

#ifndef LIBND4J_KERNELSPEC_CUDNNELEMENTS_H
#define LIBND4J_KERNELSPEC_CUDNNELEMENTS_H

#include <config.h>

#if HAVE_CUDNN

#include <cudnn.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/VendorAdmission.h>

// cuDNN's ONE storage table (ADR-0154 VendorElementMap): which cudnnDataType_t
// holds each sd element kind. Shared by every eager cuDNN helper
// (platform/cudnn, cudnnDataType()). Only the five scalar element types the
// existing helpers ever store (FLOAT32, DOUBLE, HALF, INT32, INT8) are
// mapped: cuDNN's vectorized enumerators (INT8x4 / UINT8x4 / INT8x32) are
// packed storage formats, not scalar element kinds, and BFLOAT16 / INT64 /
// BOOLEAN / the FP8 formats have no consumer in this tree yet, so they stay
// unmapped rather than guessed version-gated. An unmapped type is declined
// by admission, never substituted (the former cudnnDataType() switch threw
// via its `default`; this preserves that).
//
// Only TUs already compiled against cuDNN include this header.

namespace sd {
namespace kernelspec {

const VendorElementMap<cudnnDataType_t>& cudnnStorageElements();

// Mapped by the storage table.
bool cudnnStorageMapped(DataType type);

// The cudnnDataType_t that stores `type`; false when unmapped.
bool cudnnMemoryStorage(DataType type, cudnnDataType_t& out);

// The operand rule every eager cuDNN helper shares: storage-mapped,
// non-negative explicit strides that fit a cuDNN Nd descriptor's `int` dims
// / strides, no zero stride on a size>1 axis. Helpers narrow computeTypes
// (and layout, for the DENSE_C packed buffers cuDNN requires for filters,
// RNN data and per-channel parameters) on a copy.
VendorOperandRule cudnnOperandRule(const char* vendor = "cuDNN");

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_CUDNN

#endif  // LIBND4J_KERNELSPEC_CUDNNELEMENTS_H
