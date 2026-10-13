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
#ifndef __LRN_H_HELPERS__
#define __LRN_H_HELPERS__
#include <array/NDArray.h>
#include <graph/Context.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// lrn normalises along the LAST axis over the window [i - depthBefore, i + depthAfter] (clipped to the row):
//   y_i = x_i * (bias + alpha * S_i)^-beta,   S_i = sum_{s = i - depthBefore}^{i + depthAfter} x_s^2
// INT_ARG(0) is depthBefore; the optional INT_ARG(1) is depthAfter and defaults to INT_ARG(0), which is the
// historical symmetric window of half-width `depth`. An asymmetric window (depthAfter = depthBefore + 1) is how an
// even ONNX LRN `size` maps: depthBefore = floor((size - 1) / 2), depthAfter = ceil((size - 1) / 2).
SD_INLINE LongType lrnDepthBefore(sd::graph::Context& block) { return block.getIArguments()->at(0); }

SD_INLINE LongType lrnDepthAfter(sd::graph::Context& block) {
  return block.getIArguments()->size() > 1 ? block.getIArguments()->at(1) : block.getIArguments()->at(0);
}

// Vendor LRN primitives (cuDNN, oneDNN, ARM Compute) take one odd window size n = 2 * depth + 1 centred on the
// element, so every platform helper must admit only the symmetric window.
SD_INLINE bool lrnWindowIsSymmetric(sd::graph::Context& block) {
  if (block.getIArguments()->empty()) return false;
  return lrnDepthBefore(block) == lrnDepthAfter(block);
}

SD_LIB_HIDDEN Status lrnFunctor(sd::graph::Context& block, NDArray* input, NDArray* output, int depthBefore,
                                int depthAfter, double bias, double alpha, double beta);

// The bp window of element j is the mirror of the forward window: i's forward window contains j exactly when
// i lies in [j - depthAfter, j + depthBefore].
SD_LIB_HIDDEN void lrnBP(sd::graph::Context& block, NDArray& input, NDArray& gradO, NDArray& gradI,
                         const int depthBefore, const int depthAfter, const float bias, const float alpha,
                         const float beta);

// The lrn and lrn_bp kernels write element j of a row only after every read of element j (and, on CUDA, after a
// block barrier that ends all reads of the row), so the output may be the very same view as input (both ops are
// inplaceable) or, for lrn_bp, gradO. Any other sharing of storage (a different offset, shape or stride over the
// same allocation) can let a write land on an element another row still has to read; those calls go through a
// scratch output instead.
SD_INLINE bool lrnSharesStorage(NDArray& a, NDArray& b) {
  DataBuffer* da = a.dataBuffer();
  DataBuffer* db = b.dataBuffer();
  if (da == nullptr || db == nullptr) return false;
  if (da == db) return true;
  if (da->primary() != nullptr && da->primary() == db->primary()) return true;
  return da->special() != nullptr && da->special() == db->special();
}

SD_INLINE bool lrnExactAlias(NDArray& a, NDArray& b) {
  return a.offset() == b.offset() && shape::haveSameShapeAndStrides(a.shapeInfo(), b.shapeInfo());
}

SD_INLINE bool lrnOutputNeedsScratch(NDArray& input, NDArray& output) {
  return lrnSharesStorage(output, input) && !lrnExactAlias(output, input);
}

SD_INLINE bool lrnBpOutputNeedsScratch(NDArray& input, NDArray& gradO, NDArray& gradI) {
  return lrnOutputNeedsScratch(input, gradI) || lrnOutputNeedsScratch(gradO, gradI);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
