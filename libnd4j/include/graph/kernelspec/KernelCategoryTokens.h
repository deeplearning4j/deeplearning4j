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

#ifndef LIBND4J_KERNELSPEC_KERNELCATEGORYTOKENS_H
#define LIBND4J_KERNELSPEC_KERNELCATEGORYTOKENS_H

#include <graph/kernelspec/KernelSpec.h>

#include <optional>
#include <string>

namespace sd {
namespace kernelspec {

// The KernelCategory a configuration token names: the one place a category token is read, so a lane that
// scopes what it compiles by category (Triton's tritonIncludeTypes list, TritonCompileScope.h) carries no
// vocabulary of its own. A token is a current kernelCategoryName(), or a pre-ADR-0141 fine-grained section
// type that real configs still write (TestSmolDoclingOptimizedPipeline.java, TestDspConfigurationMatrix.java):
// CONST_GEN, SHAPE_MANIP and ATTENTION name the category the section type became (CONSTANT_GENERATION,
// SHAPE_MANIPULATION, FUSED_ATTENTION), and the data-movement section types GATHER, GATHER_ND, CONCAT, SPLIT,
// SPLIT_V, STACK, TILE, STRIDED_SLICE, SCATTER_ND and SCATTER_ND_UPDATE all resolve to DATA_MOVEMENT. A token
// that names neither answers nullopt; it is never matched against a row or an op.
std::optional<KernelCategory> resolveKernelCategoryToken(const std::string& token);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNELCATEGORYTOKENS_H
