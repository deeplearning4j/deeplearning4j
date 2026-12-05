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
#if NOT_EXCLUDED(OP_get_seed)

#include <ops/declarable/headers/random.h>

namespace sd {
namespace ops {
// NATIVE_HOST_LOOP_OP_IMPL (not CUSTOM_OP_IMPL): the body is host RNG control, compiled and run
// as-is on every backend; see headers/random.h.
NATIVE_HOST_LOOP_OP_IMPL(get_seed, -2, 1, false, 0, 0) {
  // The root state never advances (rewindH moves the node state only), so the host value is
  // current even while a captured CUDA graph has moved the device copy ahead: no catch-up wait.
  const LongType rootState = block.randomGenerator().rootState();
  auto z = OUTPUT_VARIABLE(0);

  z->p(LongType(0), rootState);

  return Status::OK;
}

DECLARE_SHAPE_FN(get_seed) {
  auto newshape = ConstantShapeHelper::getInstance().scalarShapeInfo(INT64);
  return SHAPELIST(newshape);
}

DECLARE_TYPES(get_seed) {

  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes(INT64);

  // Shape fn always returns a fixed scalar INT64 shape; it never reads any input value.
  // NATIVE_HOST_LOOP: the root-state read is a host step, so the slot runs live every execution
  // and is never recorded into a device capture or compiled segment.
  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_STATEFUL | OP_TRAIT_NATIVE_HOST_LOOP);
  getOpDescriptor()->setShapeValueInputs({});
}
}  // namespace ops
}  // namespace sd

#endif
