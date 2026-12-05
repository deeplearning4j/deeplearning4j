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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/VendorAdmission.h>

#include <algorithm>

namespace sd {
namespace kernelspec {

namespace {

std::string prefix(const VendorOperandRule& rule, size_t ordinal) {
  return std::string(rule.vendor) + ": operand " + std::to_string(ordinal) + " ";
}

}  // namespace

const char* vendorLayoutRuleName(VendorLayoutRule rule) {
  switch (rule) {
    case VendorLayoutRule::STRIDED:
      return "non-negative explicit strides";
    case VendorLayoutRule::UNIT_INNER_C:
      return "unit innermost stride";
    case VendorLayoutRule::DENSE_C:
      return "dense C strides";
    case VendorLayoutRule::DENSE_ANY_ORDER:
      return "dense C or F strides";
  }
  return "unknown layout rule";
}

std::string vendorLayoutRejection(const VendorOperandRule& rule, const VendorTensorLayout& layout) {
  if (layout.rank < rule.minRank || layout.rank > rule.maxRank)
    return "rank " + std::to_string(layout.rank) + " outside [" + std::to_string(rule.minRank) + ", " +
           std::to_string(rule.maxRank) + "]";
  if (rule.maxLength >= 0 && layout.length > rule.maxLength)
    return "length " + std::to_string(layout.length) + " exceeds the vendor's " + std::to_string(rule.maxLength);
  if (layout.hasNegativeStride()) return "has a negative stride";
  if (!rule.allowZeroStride && layout.hasZeroStride()) return "has a zero stride on a size>1 axis (broadcast view)";
  switch (rule.layout) {
    case VendorLayoutRule::STRIDED:
      break;
    case VendorLayoutRule::UNIT_INNER_C:
      if (!layout.unitInnerStrideC()) return std::string("is not ") + vendorLayoutRuleName(rule.layout);
      break;
    case VendorLayoutRule::DENSE_C:
      if (!layout.isDenseC()) return std::string("is not ") + vendorLayoutRuleName(rule.layout);
      break;
    case VendorLayoutRule::DENSE_ANY_ORDER:
      if (!layout.isDenseAnyOrder()) return std::string("is not ") + vendorLayoutRuleName(rule.layout);
      break;
  }
  if (rule.requireInt32Strides && !layout.stridesFitInt32()) return "has a dim or stride beyond int32";
  if (rule.byteStrideLimit != 0 && !layout.byteStridesFit(rule.byteStrideLimit))
    return "has a dim, byte stride or extent beyond " + std::to_string(rule.byteStrideLimit);
  return "";
}

std::string vendorOperandRejection(const VendorOperandRule& rule, NDArray* const* operands, size_t count) {
  if (count == 0 || operands == nullptr) return std::string(rule.vendor) + ": no operands";
  DataType uniform = DataType::UNKNOWN;
  // DENSE_ANY_ORDER: every operand that is not trivially both C- and F-dense
  // must share one traversal.
  bool anyC = false, anyFOnly = false;
  for (size_t i = 0; i < count; ++i) {
    NDArray* array = operands[i];
    if (array == nullptr) return prefix(rule, i) + "is null";
    if (array->isEmpty() && !rule.allowEmpty) return prefix(rule, i) + "is empty";
    const DataType type = array->dataType();
    if (i == 0) uniform = type;
    if (rule.uniformType && type != uniform)
      return prefix(rule, i) + "dtype " + DataTypeUtils::asString(type) + " differs from operand 0 dtype " +
             DataTypeUtils::asString(uniform);
    if (rule.storageMapped != nullptr && !rule.storageMapped(type))
      return prefix(rule, i) + "dtype " + DataTypeUtils::asString(type) + " has no vendor element type";
    if (!rule.computeTypes.empty() &&
        std::find(rule.computeTypes.begin(), rule.computeTypes.end(), type) == rule.computeTypes.end())
      return prefix(rule, i) + "dtype " + DataTypeUtils::asString(type) + " is outside the helper's compute types";
    if (array->isEmpty()) continue;
    const VendorTensorLayout layout = vendorTensorLayoutOf(*array);
    const std::string why = vendorLayoutRejection(rule, layout);
    if (!why.empty()) return prefix(rule, i) + why;
    if (rule.layout == VendorLayoutRule::DENSE_ANY_ORDER) {
      const bool c = layout.isDenseC(), f = layout.isDenseF();
      if (c && !f) anyC = true;
      if (f && !c) anyFOnly = true;
      if (anyC && anyFOnly) return prefix(rule, i) + "traverses in a different order than an earlier operand";
    }
  }
  return "";
}

}  // namespace kernelspec
}  // namespace sd
