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

#include <graph/kernelspec/MiopenElements.h>

#if defined(HAVE_MIOPEN)

namespace sd {
namespace kernelspec {

const VendorElementMap<ops::platforms::miopen_bridge::DataType>& miopenStorageElements() {
  using K = ElementKind;
  using M = ops::platforms::miopen_bridge::DataType;
  static const VendorElementMap<M> map(M::FLOAT32, {{K::F32, M::FLOAT32},
                                                     {K::F16, M::FLOAT16},
                                                     {K::BF16, M::BFLOAT16},
                                                     {K::S8, M::INT8},
                                                     {K::S32, M::INT32},
                                                     {K::F64, M::DOUBLE}});
  return map;
}

bool miopenStorageMapped(DataType type) { return miopenStorageElements().mapped(type); }

bool miopenMemoryStorage(DataType type, ops::platforms::miopen_bridge::DataType& out) {
  return miopenStorageElements().find(type, out);
}

VendorOperandRule miopenOperandRule(const char* vendor) {
  VendorOperandRule rule;
  rule.vendor = vendor;
  rule.storageMapped = &miopenStorageMapped;
  rule.layout = VendorLayoutRule::STRIDED;
  rule.allowZeroStride = false;
  rule.requireInt32Strides = true;
  return rule;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MIOPEN
