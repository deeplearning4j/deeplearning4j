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

#include <graph/kernelspec/MpsElements.h>

namespace sd {
namespace kernelspec {

bool mpsStorageMapped(DataType type) { return type == DataType::FLOAT32; }

VendorOperandRule mpsOperandRule(const char* vendor) {
  VendorOperandRule rule;
  rule.vendor = vendor;
  rule.storageMapped = &mpsStorageMapped;
  rule.computeTypes = {DataType::FLOAT32};
  rule.layout = VendorLayoutRule::DENSE_C;
  return rule;
}

}  // namespace kernelspec
}  // namespace sd
