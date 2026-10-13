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
// Legacy TRANSFORM_STRICT Swish (43): x * sigmoid(x). ACL SWISH is x / (1 + exp(-a * x)); the
// slope a is passed explicitly as 1 (ActivationLayerInfo's default a is 0, which would compute
// x / 2). The native functor recomputes the sd_exp-clamped negative tail (x <= -87), NaN, +-inf
// and subnormals.
PLATFORM_TRANSFORM_STRICT_IMPL(Swish, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::SWISH, 1.0f);
  ArmFunction<arm_compute::NEActivationLayer> activation;
  activation.configure(input, output, Arm_DataLayout::UNKNOWN, info);
  activation.run();

  legacyedges::fixupEdges<float>(
      *input, *output, [](float v) { return legacyedges::sigmoidTailTrusted(v, -87.0f); },
      [](float v) { return simdOps::Swish<float>::op(v, nullptr); });
  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_TRANSFORM_STRICT_CHECK(Swish, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("ARMCOMPUTE SWISH OP");
  req.expectEq(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT), DataType::FLOAT32) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT), arm_compute::MAX_DIMS) &&
      req.expectGreater(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT), 0) &&
      req.expectGreaterEq(makeInfoVariable(input->lengthOf(), "input#length"), kArmLegacyTranscendentalMinLength) &&
      req.expectEq(makeInfoVariable(input->ordering(), ORDERING_MSG_INPUT), 'c') &&
      req.expectEq(makeInfoVariable(input->stridesOf()[input->rankOf() - 1], "input#lastStride"), 1) &&
      req.expectEq(makeInfoVariable(output->ordering(), ORDERING_MSG_OUTPUT), 'c') &&
      req.expectEq(makeInfoVariable(output->stridesOf()[output->rankOf() - 1], "output#lastStride"), 1);
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
