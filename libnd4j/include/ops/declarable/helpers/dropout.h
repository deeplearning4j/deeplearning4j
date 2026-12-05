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
#ifndef __DROP_OUT_HELPERS__
#define __DROP_OUT_HELPERS__
#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <graph/RandomGenerator.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// Dropout family contract, shared by the CPU and CUDA helpers so both backends draw the SAME mask:
//   * stream         = RandomGenerator(DROPOUT_ROOT_SEED, node), node = seed for a nonzero seed (a fixed mask; the
//                      context generator is untouched), otherwise the context generator's node state, after which
//                      the context generator advances by the input's element count (rewindH), so every execution
//                      draws a new mask (ADR 0126). On CUDA that node state is read on the device and advanced on
//                      the stream, never on the host. Node 0 maps to the generator's default.
//   * noise index n  =the logical C-order linear index of the element when there is no noise shape,
//                      otherwise the C-order linear index of the element's coordinates projected onto the
//                      right-aligned noise shape (coordinate 0 on every noise dim of size 1)
//   * keep(n)        = keepProb >= 1 || rng.relativeT<float>(n) < keepProb   (float draw for every dtype)
//   * mask           = keep ? 1 : 0 (binary), broadcast over the noise-shape dims of size 1
//   * dropout        : out = keep ? x : 0                                     (unscaled)
//   * alpha_dropout  : out = keep ? a * x + b : a * alphaPrime + b
//   * dropout_bp     : gradIn = gradOut * mask   (gradOut exactly when keepProb == 1)
//   * alpha_dropout_bp: gradIn = a * gradOut * mask (a * gradOut when keepProb == 1)
// Every operand is addressed through its own shape/strides, so views of any layout are valid.
static constexpr LongType DROPOUT_ROOT_SEED = 3019L;

// Right-aligned noise shape, passed BY VALUE to the kernels (no device allocation). rank == 0 means
// "no noise shape": the mask is drawn per element.
struct DropoutNoiseShape {
  int rank;
  LongType dims[SD_MAX_RANK];
};

SD_INLINE SD_HOST_DEVICE LongType dropoutNoiseIndex(const DropoutNoiseShape& noise, const int rank,
                                                     const LongType* coords, const LongType linear) {
  if (noise.rank == 0) return linear;
  LongType n = 0;
  for (int d = 0; d < noise.rank; d++) {
    const int axis = rank - noise.rank + d;
    n = n * noise.dims[d] + (noise.dims[d] == 1 ? 0 : coords[axis]);
  }
  return n;
}

SD_INLINE SD_HOST_DEVICE bool dropoutKeep(graph::RandomGenerator& rng, const LongType n, const double keepProb) {
  return keepProb >= 1.0 || static_cast<double>(rng.relativeT<float>(n)) < keepProb;
}

// out = keep ? x : 0; mask (optional) = keep ? 1 : 0. rng is the context generator seed 0 draws from.
SD_LIB_HIDDEN void dropOutFunctor(LaunchContext* context, NDArray* input, NDArray* output, NDArray* mask,
                                  const DropoutNoiseShape& noise, LongType seed, graph::RandomGenerator& rng,
                                  double keepProb);
// out = keep ? a * x + b : a * alphaPrime + b; mask (optional) = keep ? 1 : 0. rng as for dropOutFunctor.
SD_LIB_HIDDEN void alphaDropOutFunctor(LaunchContext* context, NDArray* input, NDArray* output, NDArray* mask,
                                       const DropoutNoiseShape& noise, LongType seed, graph::RandomGenerator& rng,
                                       double keepProb, double alpha, double beta, double alphaPrime);
// gradIn = gradOut * mask (mask == nullptr: gradIn = gradOut).
SD_LIB_HIDDEN void dropOutFunctorBP(LaunchContext* context, NDArray* gradOut, NDArray* mask, NDArray* gradIn);
// gradIn = alpha * gradOut * mask (mask == nullptr: gradIn = alpha * gradOut).
SD_LIB_HIDDEN void alphaDropOutFunctorBP(LaunchContext* context, NDArray* gradOut, NDArray* mask, NDArray* gradIn,
                                         double alpha);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
