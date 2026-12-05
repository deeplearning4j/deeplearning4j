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

// The live-slot form of MatmulGemmFlags.h's decode, for the plan analyses
// (batched-GEMM grouping, the beta pre-zero) that hold a plan slot.

#ifndef LIBND4J_KERNELSPEC_MATMULGEMMFLAGSSLOT_H
#define LIBND4J_KERNELSPEC_MATMULGEMMFLAGSSLOT_H

#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/MatmulGemmFlags.h>

namespace sd {
namespace kernelspec {

// matmulGemmFlags over a live plan slot: the same decode over (row, iArgs,
// tArgs) as the descriptor form.
bool matmulGemmFlags(const graph::NativeSlot& slot, MatmulGemmFlags& flags);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MATMULGEMMFLAGSSLOT_H
