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
#include <system/platform_boilerplate.h>

#include "armcomputeUtils.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(hardsigmoid, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // Native HardSigmoid (ops.h) is sd_min(1, sd_max(0, 0.2f * x + 0.5f)). ACL has no hard-sigmoid
  // activation; HARD_SWISH (the former mapping) ignores a/b and computes x * relu6(x + 3) / 6, which
  // gives 0 at x = 0 instead of 0.5. Compose it exactly: LINEAR (a * x + b) then LU_BOUNDED_RELU
  // (min(a, max(b, x)) with a = 1, b = 0). NEON fmax/fmin propagate NaN, as the native
  // sd_max/sd_min comparisons do; the only difference from native is a separately rounded
  // multiply-add (<= 1 ulp of 0.2f * x + 0.5f).
  arm_compute::ActivationLayerInfo affine(arm_compute::ActivationLayerInfo::ActivationFunction::LINEAR, 0.2f, 0.5f);
  ArmFunction<arm_compute::NEActivationLayer> scale;
  scale.configure(input, output, Arm_DataLayout::UNKNOWN, affine);
  scale.run();

  arm_compute::ActivationLayerInfo clamp(arm_compute::ActivationLayerInfo::ActivationFunction::LU_BOUNDED_RELU, 1.0f,
                                         0.0f);
  ArmFunction<arm_compute::NEActivationLayer> bound;
  bound.configure(output, output, Arm_DataLayout::UNKNOWN, clamp);
  bound.run();

  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(hardsigmoid, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("ARMCOMPUTE HARDSIGMOID OP");
  req.expectEq(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT), DataType::FLOAT32) &&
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
