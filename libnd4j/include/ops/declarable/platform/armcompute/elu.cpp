/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/platform/legacy_transform_edges.h>
#include <system/platform_boilerplate.h>

#include "armcomputeUtils.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
// elu on ARM Compute, alpha = T_ARG(0) (default 1).
// Native (generic elu -> applyScalar(ELU)): x >= 0 ? x : alpha * sd_expm1(x), sd_expm1 the TRUE
// expm1 clamped to [-88, 88].
// ACL ELU: vbsl(x >= 0, x, alpha * (vexpq(x) - 1)), the naive form around the NEON exp (the same
// kernel the Exp helper trusts to <= 2 ulp on (-87, 88)).
//   x >= 0 (incl. +-0, subnormals and +inf): a bitwise select of x, identical to native.
//   -87 < x <= -0.25: the absolute exp error (2 ulp of e^x <= 1.19e-7) is carried into
//          |e^x - 1| >= 0.2212: <= 5.4e-7 relative, plus the shared alpha rounding and the 1-ulp
//          native expm1: < 7e-7 relative to native; below -17 both are exactly -alpha.
//   -0.25 < x < 0: exp(x) - 1 cancels (1.9e-6 relative at -1/16, vendor 0 vs native alpha * x
//          below 2^-25), and x <= -87 / NaN leave the trusted range of the NEON exp: recomputed
//          natively by the fix-up pass.
// Admission: fixupOperandsUsable (the fix-up re-reads x after ACL wrote z, so no in-place or
// aliased calls) and kArmLegacyTranscendentalMinLength, the break-even of the ACL setup plus the
// fix-up pass against the single native pass (armcomputeUtils.h).
PLATFORM_IMPL(elu, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // ELU alpha parameter, default is 1.0
  const float alpha = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 1.0f;

  arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::ELU, alpha);

  ArmFunction<arm_compute::NEActivationLayer> activation;
  activation.configure(input, output, Arm_DataLayout::UNKNOWN, info);
  activation.run();

  legacyedges::fixupEdges<float>(
      *input, *output, [](float v) { return v >= 0.0f || (v <= -0.25f && v > -87.0f); },
      [alpha](float v) { return sd::math::sd_elu<float, float>(v, alpha); });

  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(elu, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("ARMCOMPUTE ELU OP");
  req.expectEq(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT), DataType::FLOAT32) &&
      req.expectGreaterEq(makeInfoVariable(input->lengthOf(), "input#length"), kArmLegacyTranscendentalMinLength) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(input, output), "packedSameShapeNoOverlap"),
                     EXPECTED_TRUE) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT), arm_compute::MAX_DIMS) &&
      req.expectEq(makeInfoVariable(input->ordering(), ORDERING_MSG_INPUT), 'c') &&
      req.expectEq(makeInfoVariable(input->stridesOf()[input->rankOf() - 1], "input#lastStride"), 1) &&
      req.expectLessEq(makeInfoVariable(output->rankOf(), RANK_MSG_OUTPUT), arm_compute::MAX_DIMS) &&
      req.expectEq(makeInfoVariable(output->ordering(), ORDERING_MSG_OUTPUT), 'c') &&
      req.expectEq(makeInfoVariable(output->stridesOf()[output->rankOf() - 1], "output#lastStride"), 1);
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
