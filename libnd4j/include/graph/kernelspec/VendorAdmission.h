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

#ifndef LIBND4J_KERNELSPEC_VENDORADMISSION_H
#define LIBND4J_KERNELSPEC_VENDORADMISSION_H

#include <array/DataType.h>
#include <array/NDArray.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <system/common.h>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

// The one operand admission every eager vendor delegation helper (oneDNN, ACL,
// Accelerate, cuDNN, MIOpen, MPS) asks in its PLATFORM_CHECK before it may
// replace the native kernel -- the helper-side sibling of RowDispatch.h's
// laneTypesRejection. It answers the boilerplate every helper used to spell
// inline (non-null, non-empty, uniform dtype, dtype in the vendor's element
// map, dtype in the helper's compute set, rank limit, layout) and returns the
// FIRST reason the operands are declined, or "" when they are admitted.
//
// Two separate facts decide a dtype:
//  - STORAGE: whether the vendor has an element type that holds the sd type
//    (the vendor's one VendorElementMap: OneDnnElements.h / AclElements.h).
//    `storageMapped` is that map's predicate; nullptr means the vendor takes
//    plain host pointers of the C type (Accelerate's vDSP/vForce/BLAS) and only
//    the compute set decides.
//  - COMPUTE: which of the mapped types this helper's primitive actually
//    computes in (`computeTypes`; empty = every mapped type). This is the
//    helper's admission, never a property of the map.
// An op-specific type rule that is not "every operand shares one type" (an
// integer index operand, a fixed BOOL output) is checked on its own operand
// group with its own rule (uniformType = false or a second call), not by
// widening the vendor map.
//
// Layout is decided from VendorTensorLayout (one computation per operand).

namespace sd {
namespace kernelspec {

enum class VendorLayoutRule : uint8_t {
  // Any non-negative strides: the helper builds an explicit-stride descriptor
  // from VendorTensorLayout::vendorStrides (oneDNN memory::desc with strides,
  // cuDNN Nd descriptors, MIOpen strided descriptors).
  STRIDED = 0,
  // Explicit strides with a unit innermost (C) stride: ACL's X dimension is
  // contiguous inside every kernel, higher dimensions may step.
  UNIT_INNER_C,
  // Canonical dense C strides (size-1 axes ignored): helpers that walk the
  // buffer linearly in C order or that hand it to a dense-only API.
  DENSE_C,
  // Dense in either C or F order: element-wise helpers whose operands are
  // walked linearly together. Every operand of the call must then share the
  // same traversal; vendorOperandRejection checks that across operands.
  DENSE_ANY_ORDER,
};

const char* vendorLayoutRuleName(VendorLayoutRule rule);

struct VendorOperandRule {
  const char* vendor = "vendor";
  // The vendor element map's predicate (see above); nullptr = host C types.
  bool (*storageMapped)(DataType) = nullptr;
  // The helper's compute admission; empty = every storage-mapped type.
  std::vector<DataType> computeTypes;
  // Every operand has operand 0's dtype.
  bool uniformType = true;
  int minRank = 0;
  int maxRank = SD_MAX_RANK;
  bool allowEmpty = false;
  VendorLayoutRule layout = VendorLayoutRule::STRIDED;
  // A size>1 axis with stride 0 (broadcast view). Never admitted for an
  // operand the vendor writes; a rule may permit it for read-only operands.
  bool allowZeroStride = false;
  // Every dim / vendorStride fits int32 (cuDNN, MIOpen, MPS descriptors).
  bool requireInt32Strides = false;
  // Every dim and byte stride fits this many bytes (ACL: uint32); 0 = none.
  uint64_t byteStrideLimit = 0;
  // Element count the vendor entry point can address; -1 = no limit
  // (Accelerate's int-count vDSP / vForce entry points).
  LongType maxLength = -1;
};

// "" when `layout` satisfies the rule's layout clauses (layout kind, zero /
// negative strides, int32 / byte-stride limits, rank, length); otherwise why
// not. Does not look at dtypes.
std::string vendorLayoutRejection(const VendorOperandRule& rule, const VendorTensorLayout& layout);

// "" when every operand is admitted; otherwise the first reason, naming the
// operand ordinal ("<vendor>: operand 1 ...").
std::string vendorOperandRejection(const VendorOperandRule& rule, NDArray* const* operands, size_t count);
inline std::string vendorOperandRejection(const VendorOperandRule& rule, std::initializer_list<NDArray*> operands) {
  return vendorOperandRejection(rule, operands.begin(), operands.size());
}
inline std::string vendorOperandRejection(const VendorOperandRule& rule, const std::vector<NDArray*>& operands) {
  return vendorOperandRejection(rule, operands.data(), operands.size());
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_VENDORADMISSION_H
