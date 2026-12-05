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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_EPILOGUEPLANRECORD_H
#define LIBND4J_KERNELSPEC_EPILOGUEPLANRECORD_H

#include <climits>
#include <cstdint>
#include <limits>

// The plan-carried form of one producer epilogue chain's central
// EpilogueDescriptor (EpilogueDescriptor.h): every parameter the chain's
// members need -- the activation's scalar parameters (gelu scale, leaky relu /
// elu alpha, clamp bounds and NaN result), its numerics and ordered-pick rule,
// and the residual stage -- as plain data, so NativeSlot::flags carries the
// full epilogue rather than a bare family ordinal that cannot hold parameters.
// Kept free of every other header: NativeDynamicShapePlan.h embeds it.
//
// epiloguePlanRecord / epilogueOfPlanRecord (EpilogueDescriptor.h) convert
// both ways exactly; serializers (VulkanOpLowerings' slot descriptor) write
// every field.
namespace sd {
namespace kernelspec {

struct EpiloguePlanRecord {
  // Plan data beside the descriptor: the producer kind the offer is opened
  // for (EpilogueProducer, MatmulEpilogueBinding.h), resolved once at fusion.
  uint8_t producer = 0;
  uint8_t bias = 0;
  uint8_t activation = 0;  // EpilogueActivation
  uint8_t residual = 0;    // EpilogueResidual
  uint8_t clampNan = 0;    // EpilogueClampNaN
  double alpha = 1.0;
  uint8_t hasBetaTerm = 0;
  double betaTerm = 0.0;
  double activationScale = 0.0;
  double activationAlpha = 0.0;
  double clampLow = 0.0;
  double clampHigh = 0.0;
  // EpilogueDescriptor::clampLowCompare / clampHighCompare (NaN: compares against its value).
  double clampLowCompare = std::numeric_limits<double>::quiet_NaN();
  double clampHighCompare = std::numeric_limits<double>::quiet_NaN();
  uint32_t numerics = 0;
  uint32_t activationNumerics = 0;
  uint32_t residualNumerics = 0;
  uint32_t pickHazards = 0;
  int32_t pickNanWinner = -1;
  int32_t pickTieWinner = -1;

  // ── deferred activation completion (FusionPass.cpp's resolveProducerEpilogue) ──
  // 1 when `activation` above (and its parameters) were not classified at
  // fusion-detection time because the producer's real output dtype was not
  // yet known (detectFusions' ABI never inspects dtype -- the comment on
  // retainedOutputType in FusionPass.cpp -- so a tArg-bound activation row,
  // LeakyReLU's alpha or CLAMP's bounds, cannot round its bound constants to
  // a storage type that is not resolved yet). 0: `activation` is final and
  // these four fields are never read again for this record.
  uint8_t activationPending = 0;
  // The NativeSlot index of the pending activation member (meaningful only
  // when activationPending is set). MatmulEpilogueBinding.h's first offer --
  // where the producer's actual output NDArray, and so its real dtype,
  // exists -- completes classification from this slot's own row and tArgs
  // and bakes the result back onto every slot of the chain, then clears
  // activationPending so later executions of this plan never re-classify.
  int32_t activationPendingSlot = -1;
  // A residual-add member the chain detected structurally right after the
  // pending activation, which the same truncation would otherwise drop along
  // with it (-1: no such member). Its raw operand, in the inputSourceIndices
  // encoding FusionPass.cpp's epilogueMemberOperand uses (biasSourceIdx /
  // residualSourceIdx's own encoding), is resolved at detection time already
  // (residualPendingOperand) since it does not depend on dtype.
  int32_t residualPendingSlot = -1;
  int32_t residualPendingOperand = INT_MIN;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EPILOGUEPLANRECORD_H
