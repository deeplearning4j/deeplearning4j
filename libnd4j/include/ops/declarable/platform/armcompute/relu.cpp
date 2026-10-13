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

#include <limits>

#include "armcomputeUtils.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
// relu (generic/nn/activations/relu.cpp): z = scalar::RELU(x, cutoff) = x < cutoff ? cutoff : x, with
// cutoff = T_ARG(0) (default 0). The cutoff is a lower clamp: NaN stays NaN and -0 stays -0 at cutoff 0.
// Vendor: ARM Compute's RELU is max(0, x) whatever its a/b parameters, so the cutoff goes through
// LU_BOUNDED_RELU = min(a, max(x, b)) with b = cutoff and a = FLT_MAX. For a normal finite x that is the
// max of two distinct non-NaN values, x or the cutoff, both exact in f32, so it equals native.
// Recomputed natively: NaN, zeros (the NEON max of two zeros returns +0 where native keeps -0),
// subnormals (NEON may flush them) and +-inf (the FLT_MAX bound clamps +inf). The CHECK admits only a
// cutoff exact in f32, neither NaN nor subnormal, and at most FLT_MAX (a +inf cutoff would come back
// as FLT_MAX for every element).
static double armReluCutoff(graph::Context& block) { return block.numT() > 0 ? T_ARG(0) : 0.0; }

PLATFORM_IMPL(relu, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  const float cutoff = static_cast<float>(armReluCutoff(block));

  arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::LU_BOUNDED_RELU,
                                        std::numeric_limits<float>::max(), cutoff);

  ArmFunction<arm_compute::NEActivationLayer> activation;
  activation.configure(input, output, Arm_DataLayout::UNKNOWN, info);
  activation.run();

  legacyedges::fixupEdges<float>(
      *input, *output,
      [](float v) {
        const float a = v < 0.f ? -v : v;
        return a >= std::numeric_limits<float>::min() && a <= std::numeric_limits<float>::max();
      },
      [cutoff](float v) { return simdOps::RELU<float, float, float>::op(v, cutoff, nullptr); });
  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(relu, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  const double cutoff = armReluCutoff(block);

  Requirements req("ARMCOMPUTE RELU OP");
  req.expectEq(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT), DataType::FLOAT32) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT), arm_compute::MAX_DIMS) &&
      req.expectEq(makeInfoVariable(input->ordering(), ORDERING_MSG_INPUT), 'c') &&
      req.expectEq(makeInfoVariable(input->stridesOf()[input->rankOf() - 1], "input#lastStride"), 1) &&
      req.expectLessEq(makeInfoVariable(output->rankOf(), RANK_MSG_OUTPUT), arm_compute::MAX_DIMS) &&
      req.expectEq(makeInfoVariable(output->ordering(), ORDERING_MSG_OUTPUT), 'c') &&
      req.expectEq(makeInfoVariable(output->stridesOf()[output->rankOf() - 1], "output#lastStride"), 1) &&
      req.expectTrue(makeInfoVariable(legacyedges::exactInStorage(DataType::FLOAT32, cutoff), "cutoffExactInStorage"),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::vendorScalarUsable(static_cast<float>(cutoff)) &&
                                          cutoff <= std::numeric_limits<float>::max(),
                                      "cutoffNotNanSubnormalNorPositiveInf"),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(input, output), "packedSameShapeNoOverlap"),
                     EXPECTED_TRUE);
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
