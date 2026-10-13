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
//  @author sgazeos@gmail.com
//
#include <ops/declarable/helpers/random_crop.h>
#include <graph/Context.h>

#include <memory>
#include <vector>



namespace sd {
namespace ops {
namespace helpers {

// Same window as the CPU helper (helpers/cpu/random_crop.cpp), bit for bit: the draws use the
// context generator's root state with the node state reseeded to `seed`. Only the root is read,
// and the root never advances, so the host value is current without a device read-back. The
// window is derived on the host (random_crop is kept live under CUDA graph capture:
// NativeDynamicShapePlan::readsGeneratorStateOnHost).
template <typename T>
static Status _randomCropFunctor(graph::Context& context, NDArray* input, NDArray* shape, NDArray* output, int seed) {
  graph::RandomGenerator rngX(context.randomGenerator());
  LongType last = shape->lengthOf() - 1;

  rngX.setSeed(seed);
  for (LongType e = 0; e < output->lengthOf(); ++e) {
    T put = rngX.relativeT<T>(e, static_cast<T>(0), static_cast<T>(shape->e<LongType>(last)));
    output->p(e, put);
  }
  LongType maxIndex = output->argMax();
  LongType startPos = output->e<LongType>(maxIndex);
  LongType lastDim = input->sizeAt(-1);
  LongType pos = 0;
  LongType width = startPos + shape->e<LongType>(last);
  if (width >= lastDim) {
    startPos -= (width - lastDim);
    width = lastDim;
  }

  for (LongType i = 0; i < input->lengthOf(); i += lastDim) {
    for (LongType k = startPos; k < width && pos < output->lengthOf(); k++) {
      output->p(pos++, input->e<T>(i + k));
    }
  }
  return Status::OK;
}

Status randomCropFunctor(graph::Context& context, NDArray* input, NDArray* shape, NDArray* output, int seed) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return _randomCropFunctor, (context, input, shape, output, seed),
                        SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( sd::Status _randomCropFunctor,
                      (graph::Context & context, NDArray* input, NDArray* shape, NDArray* output, int seed),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
