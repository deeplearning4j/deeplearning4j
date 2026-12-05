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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_mean_sqerr_loss) || NOT_EXCLUDED(OP_absolute_difference_loss) || NOT_EXCLUDED(OP_hinge_loss) || \
    NOT_EXCLUDED(OP_huber_loss) || NOT_EXCLUDED(OP_log_loss) || NOT_EXCLUDED(OP_log_poisson_loss) ||                \
    NOT_EXCLUDED(OP_mean_pairwssqerr_loss) || NOT_EXCLUDED(OP_sigm_cross_entropy_loss) ||                           \
    NOT_EXCLUDED(OP_softmax_cross_entropy_loss) || NOT_EXCLUDED(OP_cosine_distance_loss)

#include <ops/declarable/helpers/LossReduceFold.h>

// Native CUDA's own reduceNumber association now IS the row's declared
// LOSS_REDUCTION GRID order (LossReduceFold.h's own doc: nativeLossOrder
// resolves kernelspec::resolveReduceBlock(reduceKernelBlock(), count, GRID),
// the exact call execution/cuda/LaunchDims.cu's getReduceDims makes for
// reduceNumber's own launch). There is no longer a separate hand-wired
// launch geometry for this helper to maintain: calling
// NDArray::reduceNumber directly reuses getReduceDims' real grid (up to 512
// blocks, cross-block atomic-ticket merge, loops/cuda/reduce/reduce_same.cu
// / reduce_long's execScalarCuda) instead of re-deriving or narrowing it
// here, which is both the fast path and the single source of truth this
// helper exists to preserve.
namespace sd {
namespace ops {
namespace helpers {

void lossReduceSum(NDArray* input, NDArray* output) { input->reduceNumber(reduce::Sum, output); }

void lossReduceCountNonZero(NDArray* input, NDArray* output) { input->reduceNumber(reduce::CountNonZero, output); }

NDArray* lossScalarWeights(NDArray* weights, LaunchContext* context) {
  if (weights->lengthOf() != 1 || weights->isScalar()) return weights;
  auto scalar = new NDArray(weights->dataType(), context);
  scalar->assign(weights);
  return scalar;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
