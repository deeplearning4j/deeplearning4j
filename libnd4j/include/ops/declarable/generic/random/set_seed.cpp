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
//  @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_set_seed)

#include <graph/RandomGeneratorDeviceState.h>
#include <legacy/NativeOps.h>
#include <ops/declarable/headers/random.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(set_seed, -2, 1, false, 0, -2) {
  // Reseed the ACTIVE generator in place: the framework generator the executioner (eager) or
  // the plan (DSP slot) bound to this context. A by-value copy here made the op a no-op on every
  // backend. setSeed replaces only the node state; the root state never advances (rewindH moves
  // the node state only), so the host root is current even while a captured CUDA graph has moved
  // the device copy ahead, and no host catch-up (stream wait) is needed before the write.
  auto& rng = block.randomGenerator();

  LongType seed = 0;
  if (block.getIArguments()->size() > 0) {
    seed = INT_ARG(0);
  } else if (block.width() > 0) {
    auto input = INPUT_VARIABLE(0);
    REQUIRE_TRUE(input->isScalar(), 0, "SetSeed: Seed operand should be scalar");
    seed = input->e<LongType>(0);
  } else {
    REQUIRE_TRUE(false, 0, "SetSeed: either IArg or scalr input should be provided");
  }

  rng.setSeed((int)seed);
  // Host write: on CUDA the pending value is uploaded (stream ordered) before the next device
  // use or captured-graph launch; a no-op elsewhere.
  graph::randomStateHostWritten(&rng);

  // The declared scalar output carries the seed, so graphs can order later random ops after the
  // reseed through a data dependency.
  auto z = OUTPUT_VARIABLE(0);
  z->p(LongType(0), seed);
  return Status::OK;
}

DECLARE_SHAPE_FN(set_seed) {
  // The seed operand is integer metadata, not the scalar result's dtype. An
  // IArg-only call has no input from which Context::dataType() could infer it.
  const auto outputType = block.numD() > 0 ? D_ARG(0) : FLOAT32;
  auto newshape = ConstantShapeHelper::getInstance().scalarShapeInfo(outputType);
  return SHAPELIST(newshape);
}

DECLARE_TYPES(set_seed) {
  getOpDescriptor()->setAllowedInputTypes({ALL_INTS})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_STATEFUL);
}
}  // namespace ops
}  // namespace sd

#endif
