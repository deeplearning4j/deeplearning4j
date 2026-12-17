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

#include <config.h>
#include <graph/kernelspec/AclElements.h>

#include <graph/kernelspec/ElementTypeTable.h>

namespace sd {
namespace kernelspec {

const std::vector<DataType>& aclStorageTypes() {
  using K = ElementKind;
  static const std::vector<DataType> types = {
      dataTypeOf(K::BOOL), dataTypeOf(K::F16), dataTypeOf(K::BF16), dataTypeOf(K::F32), dataTypeOf(K::F64),
      dataTypeOf(K::S8),   dataTypeOf(K::S16), dataTypeOf(K::S32),  dataTypeOf(K::S64), dataTypeOf(K::U8),
      dataTypeOf(K::U16),  dataTypeOf(K::U32), dataTypeOf(K::U64)};
  return types;
}

}  // namespace kernelspec
}  // namespace sd

#if HAVE_ARMCOMPUTE

#include <arm_compute/core/Dimensions.h>

#include <algorithm>
#include <string>

#include <system/common.h>

namespace sd {
namespace kernelspec {

namespace {

// The storage set is stated once, as aclStorageTypes(); the vendor table must map exactly those types.
void verifyStorageTypes(const VendorElementMap<arm_compute::DataType>& map) {
  const std::vector<DataType>& storageTypes = aclStorageTypes();
  for (int kind = 1; kind < kElementKindCount; ++kind) {
    const DataType type = dataTypeOf(static_cast<ElementKind>(kind));
    if (map.mapped(type) != (std::find(storageTypes.begin(), storageTypes.end(), type) != storageTypes.end()))
      THROW_EXCEPTION(
          (std::string("ACL storage table and aclStorageTypes() disagree on ") + elementTypeInfo(type).name).c_str());
  }
}

}  // namespace

const VendorElementMap<arm_compute::DataType>& aclStorageElements() {
  using K = ElementKind;
  using A = arm_compute::DataType;
  static const VendorElementMap<arm_compute::DataType> map(A::UNKNOWN, {{K::BOOL, A::U8},
                                                                        {K::F16, A::F16},
                                                                        {K::BF16, A::BFLOAT16},
                                                                        {K::F32, A::F32},
                                                                        {K::F64, A::F64},
                                                                        {K::S8, A::S8},
                                                                        {K::S16, A::S16},
                                                                        {K::S32, A::S32},
                                                                        {K::S64, A::S64},
                                                                        {K::U8, A::U8},
                                                                        {K::U16, A::U16},
                                                                        {K::U32, A::U32},
                                                                        {K::U64, A::U64}});
  static const bool verified = (verifyStorageTypes(map), true);
  (void)verified;
  return map;
}

bool aclStorageMapped(DataType type) { return aclStorageElements().mapped(type); }

VendorOperandRule aclOperandRule(const char* vendor) {
  VendorOperandRule rule;
  rule.vendor = vendor;
  rule.storageMapped = &aclStorageMapped;
  rule.maxRank = static_cast<int>(arm_compute::MAX_DIMS);
  rule.layout = VendorLayoutRule::UNIT_INNER_C;
  rule.allowZeroStride = false;
  rule.byteStrideLimit = std::numeric_limits<uint32_t>::max();
  return rule;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_ARMCOMPUTE
