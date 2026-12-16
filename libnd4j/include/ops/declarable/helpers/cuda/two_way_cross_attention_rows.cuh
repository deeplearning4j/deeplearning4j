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
// The attention weights of two_way_cross_attention, once for the forward (two_way_cross_attention.cu) and the
// backward's recompute (two_way_cross_attention_bp.cu): logits = Q @ K^T * scale and their row softmax, in
// AggregateType<T>. The softmax is kernelspec/RowSoftmaxTemplates.h's row, the CPU helper's too; only the walk and
// the block reductions are CUDA's.
//

#ifndef LIBND4J_HELPERS_CUDA_TWO_WAY_CROSS_ATTENTION_ROWS_CUH
#define LIBND4J_HELPERS_CUDA_TWO_WAY_CROSS_ATTENTION_ROWS_CUH

#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/op_types.h>

namespace sd {
namespace ops {
namespace helpers {

// A block of a whole number of warps (the block reductions use full-warp shuffles) for a reduction over n elements,
// at most 256 threads.
SD_INLINE int twoWayCrossAttentionThreads(LongType n) {
  constexpr int kWarp = 32;
  if (n >= 256) return 256;
  const int threads = static_cast<int>((n + kWarp - 1) / kWarp) * kWarp;
  return threads < kWarp ? kWarp : threads;
}

// logits[i][j] = sum_k(Q[i][k] * K[j][k]) * scale, one block per (j, i); dynamic shared memory holds one AccT per warp.
template <typename T>
static SD_KERNEL void twoWayCrossAttentionLogitsKernel(const T* __restrict__ Q, const T* __restrict__ K,
                                                       typename simdOps::AggregateType<T>::type* __restrict__ logits,
                                                       const LongType qLen, const LongType kLen, const LongType dim,
                                                       const typename simdOps::AggregateType<T>::type scale) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType i = blockIdx.y;
  const LongType j = blockIdx.x;
  if (i >= qLen || j >= kLen) return;

  extern __shared__ char sharedMem[];
  AccT* warpBuf = reinterpret_cast<AccT*>(sharedMem);

  AccT threadDot = static_cast<AccT>(0);
  for (LongType k = threadIdx.x; k < dim; k += blockDim.x)
    threadDot += static_cast<AccT>(Q[i * dim + k]) * static_cast<AccT>(K[j * dim + k]);
  const AccT dot = sd::device::blockReduceSum(threadDot, warpBuf);
  if (threadIdx.x == 0) logits[i * kLen + j] = dot * static_cast<AccT>(scale);
}

// The softmax op's row over each row of the [rows, cols] logits, in place, one block per row; dynamic shared memory
// holds one AccT per warp.
template <typename AccT>
static SD_KERNEL void twoWayCrossAttentionSoftmaxKernel(AccT* __restrict__ logits, const LongType rows,
                                                        const LongType cols) {
  const LongType i = blockIdx.x;
  if (i >= rows) return;

  extern __shared__ char sharedMem[];
  AccT* warpBuf = reinterpret_cast<AccT*>(sharedMem);
  AccT* row = logits + i * cols;
  const kernelspec::ScalarRowSoftmaxLane<AccT> lane{};

  // Register-cache row values across the 3 softmax passes when cols <= 4 * blockDim.x,
  // eliminating redundant global reads and computing rowSoftmaxExponential ONCE per element.
  constexpr int kTwaRegCap = 4;
  if (cols <= static_cast<LongType>(blockDim.x) * kTwaRegCap) {
    AccT regVal[kTwaRegCap];
    AccT folded = lane.negativeInfinity();
    int k = 0;
    for (LongType j = threadIdx.x; j < cols; j += blockDim.x, ++k) {
      const AccT v = row[j];
      regVal[k] = v;
      folded = kernelspec::rowSoftmaxMaxCombine(lane, folded, kernelspec::rowSoftmaxMaxCandidate(lane, v));
    }
    const AccT rowMax = kernelspec::rowSoftmaxMax(lane, sd::device::blockAllReduceMax(folded, warpBuf));

    AccT threadSum = static_cast<AccT>(0);
    for (int idx = 0; idx < k; ++idx) {
      const AccT e = kernelspec::rowSoftmaxExponential(lane, regVal[idx], rowMax);
      regVal[idx] = e;
      threadSum += e;
    }
    const AccT sum = kernelspec::rowSoftmaxSumFloor(lane, sd::device::blockAllReduceSum(threadSum, warpBuf));

    int idx = 0;
    for (LongType j = threadIdx.x; j < cols; j += blockDim.x, ++idx) {
      row[j] = kernelspec::rowSoftmaxProbability(lane, regVal[idx], sum);
    }
    return;
  }

  AccT folded = lane.negativeInfinity();
  for (LongType j = threadIdx.x; j < cols; j += blockDim.x)
    folded = kernelspec::rowSoftmaxMaxCombine(lane, folded, kernelspec::rowSoftmaxMaxCandidate(lane, row[j]));
  // The reduction pads missing warps with -max<AccT>, not -inf: that reaches the max only for a row without a finite
  // logit, whose exponentials never read it.
  const AccT rowMax = kernelspec::rowSoftmaxMax(lane, sd::device::blockAllReduceMax(folded, warpBuf));

  AccT threadSum = static_cast<AccT>(0);
  for (LongType j = threadIdx.x; j < cols; j += blockDim.x) {
    const AccT e = kernelspec::rowSoftmaxExponential(lane, row[j], rowMax);
    row[j] = e;
    threadSum += e;
  }
  const AccT sum = kernelspec::rowSoftmaxSumFloor(lane, sd::device::blockAllReduceSum(threadSum, warpBuf));

  // Each thread rewrites only the logits it wrote above.
  for (LongType j = threadIdx.x; j < cols; j += blockDim.x)
    row[j] = kernelspec::rowSoftmaxProbability(lane, row[j], sum);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_CUDA_TWO_WAY_CROSS_ATTENTION_ROWS_CUH
