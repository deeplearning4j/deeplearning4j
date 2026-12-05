/* ******************************************************************************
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

#ifndef LIBND4J_OP_TRAIT_TABLE_H
#define LIBND4J_OP_TRAIT_TABLE_H

#include <string>
#include <system/common.h>
#include <ops/declarable/OpDescriptor.h>

namespace sd {
namespace ops {

/**
 * Look up op trait flags by op name. Returns 0 if the op is not found.
 *
 * This is the trait authority ONLY for legacy op names that have no
 * registered DeclarableOp descriptor (classic scalar/pairwise/transform/
 * reduce/broadcast names, and a few alternate-casing spellings). Declarable
 * ops carry their traits via their own addTraits() or constructor-derived
 * defaults; getOpTraitMask() (NativeOpsHelpers_Context.cpp) resolves the
 * registered descriptor for the exact queried name first and only falls
 * back to this lookup when no descriptor exists for that exact name.
 */
SD_LIB_EXPORT uint32_t getOpTraitsByName(const std::string& opName);

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OP_TRAIT_TABLE_H
