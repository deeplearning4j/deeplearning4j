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
// relu6 (generic/nn/activations/relu6.cpp): z = scalar::RELU6(x, cutoff): r = x < cutoff ? cutoff : x,
// then r < 6 ? r : 6, with the required cutoff T_ARG(0) (native reports the missing argument, so the
// CHECK declines without it). NaN gives 6.
// Vendor: LU_BOUNDED_RELU = min(a, max(x, b)) with a = 6 and b = cutoff, the same two selections for any
// x that is neither NaN, zero nor subnormal (+-inf included): the NEON max returns NaN for NaN (native
// 6) and +0 for two zeros (native keeps -0), and subnormals may be flushed, so those are recomputed
// natively. The CHECK admits only a cutoff exact in f32 that is neither NaN nor subnormal.
PLATFORM_IMPL(relu6, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  const float cutoff = static_cast<float>(T_ARG(0));

  arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::LU_BOUNDED_RELU, 6.0f,
                                        cutoff);

  ArmFunction<arm_compute::NEActivationLayer> activation;
  activation.configure(input, output, Arm_DataLayout::UNKNOWN, info);
  activation.run();

  legacyedges::fixupEdges<float>(
      *input, *output,
      [](float v) { return (v < 0.f ? -v : v) >= std::numeric_limits<float>::min(); },
      [cutoff](float v) { return simdOps::RELU6<float, float, float>::op(v, cutoff, nullptr); });
  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(relu6, ENGINE_ARM) {
  if (block.numT() < 1) return false;

  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  const double cutoff = T_ARG(0);

  Requirements req("ARMCOMPUTE RELU6 OP");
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
      req.expectTrue(makeInfoVariable(legacyedges::vendorScalarUsable(static_cast<float>(cutoff)),
                                      "cutoffNotNanNorSubnormal"),
                     EXPECTED_TRUE) &&
      req.expectTrue(makeInfoVariable(legacyedges::fixupOperandsUsable(input, output), "packedSameShapeNoOverlap"),
                     EXPECTED_TRUE);
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
