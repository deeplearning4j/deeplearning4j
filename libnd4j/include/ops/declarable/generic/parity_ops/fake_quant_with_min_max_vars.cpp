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
// @author George Shulinok (sgazeos@gmail.com), created on 13.11.2018
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_fake_quant_with_min_max_vars)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/fake_quantization.h>

namespace sd {
namespace ops {
CONFIGURABLE_OP_IMPL(fake_quant_with_min_max_vars, 1, 1, true, 0, 0) {
  auto x = INPUT_VARIABLE(0);

  REQUIRE_TRUE(block.width() == 3 || block.getTArguments()->size() == 2, 0,
               "fake_quant_with_min_max_vars: No minimum/maximum values provided by either input arrays or TArgs");

  auto output = OUTPUT_VARIABLE(0);
  REQUIRE_TRUE(x->dataType() == output->dataType(), 0,
               "fake_quant_with_min_max_vars: input and output data types must be the same");

  int numBits = 8;
  if (block.getIArguments() && block.getIArguments()->size()) numBits = INT_ARG(0);
  bool narrowed = false;
  if (block.getBArguments() && block.getBArguments()->size()) {
    narrowed = B_ARG(0);
  }
  REQUIRE_TRUE(numBits > 1 && numBits < 17, 0,
               "fake_quant_with_min_max_vars: Number of bits for quantization should be in between 2 and 16, but %i was given.",
               numBits);

  // Bounds come from inputs 1 and 2, or from the two TArgs as scalars this op owns.
  NDArray* ownedMin = nullptr;
  NDArray* ownedMax = nullptr;
  NDArray* min;
  NDArray* max;
  if (block.width() == 3) {
    min = INPUT_VARIABLE(1);
    max = INPUT_VARIABLE(2);
  } else {
    ownedMin = NDArrayFactory::create(x->dataType(), T_ARG(0), block.launchContext());
    ownedMax = NDArrayFactory::create(x->dataType(), T_ARG(1), block.launchContext());
    min = ownedMin;
    max = ownedMax;
  }
  helpers::fakeQuantWithMinMaxVars(x, min, max, numBits, narrowed, output);

  delete ownedMin;
  delete ownedMax;
  return sd::Status::OK;
}

DECLARE_TYPES(fake_quant_with_min_max_vars) {
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // x (0) and optional min (1), max (2) are VALUE inputs: ValueInputDtypeGuard widens integer and mixed-float
  // operands to their floating compute join before the body runs, preventing the x->dataType() == output->dataType()
  // failure on integer inputs and single-selector SD_FLOAT_TYPES mismatch on mixed (x, min, max).
  getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS})->setAllowedInputTypes({ALL_INTS, ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 1, 2});
}

DECLARE_SYN(fake_quant_with_min_max_args, fake_quant_with_min_max_vars);
}  // namespace ops
}  // namespace sd

#endif
