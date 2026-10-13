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
PLATFORM_IMPL(clipbyvalue, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // Get clip values
  float minValue = T_ARG(0);
  float maxValue = T_ARG(1);

  // Use LU_BOUNDED_RELU activation which clips to [alpha, beta]
  // Actually, ARM Compute has direct clipping via activation
  arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::LU_BOUNDED_RELU,
                                        maxValue, minValue);

  ArmFunction<arm_compute::NEActivationLayer> activation;
  activation.configure(input, output, Arm_DataLayout::UNKNOWN, info);
  activation.run();

  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(clipbyvalue, ENGINE_ARM) {
  // Tensor-provided bounds are a different native contract; this helper reads TArgs.
  if (block.width() != 1 || block.numT() < 2) return false;
  if (!(T_ARG(0) < T_ARG(1))) return false;
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // helpers/cpu/clip.cpp's clipByValue_<T> compares the FLOAT32 array element (promoted to double, the
  // bound's type) against the exact double bound; ARM Compute's LU_BOUNDED_RELU instead compares at
  // float precision against the bound narrowed to float (minValue/maxValue below). The two can
  // disagree for x values strictly between the float-rounded bound and the true double bound, so both
  // bounds must be exactly representable in float32 (no rounding on narrowing) for this helper to
  // match native exactly.
  if (static_cast<double>(static_cast<float>(T_ARG(0))) != T_ARG(0)) return false;
  if (static_cast<double>(static_cast<float>(T_ARG(1))) != T_ARG(1)) return false;

  Requirements req("ARMCOMPUTE CLIP_BY_VALUE OP");
  req.expectEq(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT), DataType::FLOAT32) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT), arm_compute::MAX_DIMS) &&
      req.expectGreater(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT), 0) &&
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
