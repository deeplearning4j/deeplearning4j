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

#ifndef LIBND4J_HELPERS_SIMPO_LOSS_H
#define LIBND4J_HELPERS_SIMPO_LOSS_H

#include <system/op_boilerplate.h>
#include <array/NDArray.h>

namespace sd {
namespace ops {
namespace helpers {

// SimPO loss gradient (simpo_loss_bp). chosenLP (X) and rejectedLP (Y) are [batch]; gradOut (G) is the scalar
// upstream gradient (its element 0). dChosenLP has X's type, dRejectedLP Y's. Contract (the KernelSpec row
// simpo_loss_bp, KernelComputeType::PROMOTED):
//  - every operand widens from its own float type to DOUBLE when any of X, Y, G is DOUBLE, FLOAT32 otherwise;
//  - beta, gamma and the batch length are rounded to X (output 0's storage) first, then widened;
//  - diff = beta * ((chosen - rejected) - gamma), scale = (grad * beta) / batch,
//    s = diff >= 0 ? exp(-diff) / (1 + exp(-diff)) : 1 / (1 + exp(diff)),
//    dChosen = scale * s, dRejected = -dChosen, each rounded once to its own type.
SD_LIB_HIDDEN void simpoLossBp(NDArray* chosenLP, NDArray* rejectedLP, NDArray* gradOut, NDArray* dChosenLP,
                               NDArray* dRejectedLP, double beta, double gamma, LaunchContext* context);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
