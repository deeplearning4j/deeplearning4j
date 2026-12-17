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
#include <graph/kernelspec/CudnnElements.h>

#if HAVE_CUDNN

namespace sd {
namespace kernelspec {

const VendorElementMap<cudnnDataType_t>& cudnnStorageElements() {
  using K = ElementKind;
  static const VendorElementMap<cudnnDataType_t> map(CUDNN_DATA_FLOAT, {{K::F16, CUDNN_DATA_HALF},
                                                                        {K::BF16, CUDNN_DATA_BFLOAT16},
                                                                        {K::F32, CUDNN_DATA_FLOAT},
                                                                        {K::F64, CUDNN_DATA_DOUBLE},
                                                                        {K::S8, CUDNN_DATA_INT8},
                                                                        {K::S32, CUDNN_DATA_INT32}});
  return map;
}

bool cudnnStorageMapped(DataType type) { return cudnnStorageElements().mapped(type); }

bool cudnnMemoryStorage(DataType type, cudnnDataType_t& out) { return cudnnStorageElements().find(type, out); }

VendorOperandRule cudnnOperandRule(const char* vendor) {
  VendorOperandRule rule;
  rule.vendor = vendor;
  rule.storageMapped = &cudnnStorageMapped;
  rule.layout = VendorLayoutRule::STRIDED;
  rule.allowZeroStride = false;
  rule.requireInt32Strides = true;
  return rule;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_CUDNN
