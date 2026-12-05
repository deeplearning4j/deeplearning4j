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

#include <graph/kernelspec/KernelCategoryTokens.h>

#include <unordered_map>

namespace sd {
namespace kernelspec {

std::optional<KernelCategory> resolveKernelCategoryToken(const std::string& token) {
  for (int i = 0; i < kKernelCategoryCount; ++i) {
    const KernelCategory named = static_cast<KernelCategory>(i);
    if (token == kernelCategoryName(named)) return named;
  }
  // The pre-ADR-0141 section types: each resolves to the category its rows now carry (header comment).
  static const std::unordered_map<std::string, KernelCategory> kSectionTypes = {
      {"CONST_GEN", KernelCategory::CONSTANT_GENERATION},
      {"SHAPE_MANIP", KernelCategory::SHAPE_MANIPULATION},
      {"ATTENTION", KernelCategory::FUSED_ATTENTION},
      {"GATHER", KernelCategory::DATA_MOVEMENT},
      {"GATHER_ND", KernelCategory::DATA_MOVEMENT},
      {"CONCAT", KernelCategory::DATA_MOVEMENT},
      {"SPLIT", KernelCategory::DATA_MOVEMENT},
      {"SPLIT_V", KernelCategory::DATA_MOVEMENT},
      {"STACK", KernelCategory::DATA_MOVEMENT},
      {"TILE", KernelCategory::DATA_MOVEMENT},
      {"STRIDED_SLICE", KernelCategory::DATA_MOVEMENT},
      {"SCATTER_ND", KernelCategory::DATA_MOVEMENT},
      {"SCATTER_ND_UPDATE", KernelCategory::DATA_MOVEMENT},
  };
  const auto section = kSectionTypes.find(token);
  if (section == kSectionTypes.end()) return std::nullopt;
  return section->second;
}

}  // namespace kernelspec
}  // namespace sd
