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

//
// Created by GS <sgazeos@gmail.com> 31.01.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_zero_fraction)

#include <array/NDArrayFactory.h>
#include <ops/declarable/headers/parity_ops.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(zero_fraction, 1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(output->isScalar(), 0, "Rank output should be scalar");

  if (input->isEmpty()) {
    double nanVal = std::numeric_limits<double>::quiet_NaN();
    output->assign(nanVal);
    return Status::OK;
  }

  // Compute on-device without host sync (e<LongType>(0) / p<double>(0, ...)) so zero_fraction
  // is safe under CUDA graph capture and replay.
  auto countZero = input->reduceNumber(reduce::CountZero);
#ifdef HAS_DOUBLE
  auto countFloat = NDArrayFactory::create<double>(0.0, block.launchContext());
#else
  auto countFloat = NDArrayFactory::create<float>(0.0f, block.launchContext());
#endif
  countFloat->assign(countZero);
  delete countZero;
  double totalElems = static_cast<double>(input->lengthOf());
  countFloat->applyScalar(scalar::Divide, totalElems, countFloat);
  output->assign(countFloat);
  delete countFloat;
  return Status::OK;
}
DECLARE_SHAPE_FN(zero_fraction) {
  return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(sd::DataType::FLOAT32));
}

DECLARE_TYPES(zero_fraction) {
  // An FP8 input counts as its exact FLOAT32 value (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}
}  // namespace ops
}  // namespace sd

#endif
