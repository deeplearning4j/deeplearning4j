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
// softplus on ARM Compute.
// Native (applyTransform(SoftPlus)): max(0, x) + sd_log1p(sd_exp(-|x|)), log1p TRUE: ~1 ulp
// relative at every x, including the e^x tail of negative x.
// ACL SOFT_RELU: vlogq(1 + vexpq(x)) (newer ACL returns x itself above a threshold of 12..16.6,
// where native x + log1p(e^-x) is within 5e-7 relative of x). Relative to the true softplus, the
// rounding of t = 1 + e^x (<= ulp(t) / 2) plus the 2-ulp exp error is an absolute error
// <= 1.2e-7 / t in the log:
//   -1 <= x < 88: t >= 1.3679, result >= 0.3133: <= 8.7e-8 / 0.3133 = 2.8e-7, plus ~3 ulp of
//          vlogq (2.9e-7) and the 1-ulp native: < 7e-7 relative to native, falling as x grows.
//   x < -1: t -> 1 and the result -> e^x: the rounding term grows like 6e-8 / e^x (4.1e-7 at
//          -2, 1.2e-6 at -3, before the vlogq error) and the result is 0 instead of e^x once
//          e^x < 2^-24 (x < -16.6). -1 keeps the total under 1e-6 with margin for the polynomial
//          vlogq/vexpq: recomputed natively below it.
//   x >= 88: the NEON exp overflows (older ACL returns inf where native returns x): native.
//   NaN, +-inf, subnormals: native.
// Admission: fixupOperandsUsable (the fix-up re-reads x after ACL wrote z) and
// kArmLegacyTranscendentalMinLength (ACL setup + fix-up pass break-even, armcomputeUtils.h).
PLATFORM_IMPL(softplus, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // ARM Compute SOFT_RELU is softplus: log(1 + exp(x))
  arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::SOFT_RELU);

  ArmFunction<arm_compute::NEActivationLayer> activation;
  activation.configure(input, output, Arm_DataLayout::UNKNOWN, info);
  activation.run();

  legacyedges::fixupEdges<float>(
      *input, *output,
      [](float v) { return v >= -1.0f && v < 88.0f && legacyedges::zeroOrNormalFinite(v); },
      [](float v) { return simdOps::SoftPlus<float>::op(v, nullptr); });

  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(softplus, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("ARMCOMPUTE SOFTPLUS OP");
  req.expectEq(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT), DataType::FLOAT32) &&
      req.expectGreaterEq(makeInfoVariable(input->lengthOf(), "input#length"), kArmLegacyTranscendentalMinLength) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(input, output), "packedSameShapeNoOverlap"),
                     EXPECTED_TRUE) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT), arm_compute::MAX_DIMS) &&
      req.expectGreater(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT), 0) &&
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
