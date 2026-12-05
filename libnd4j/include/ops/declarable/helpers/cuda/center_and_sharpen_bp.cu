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
// center_and_sharpen_bp — CUDA implementation, in AggregateType<T>, the arrays read and written through their own
// strides:
//   row kernel (one block per row): the forward's row recomputed (center_and_sharpen_rows.cuh), dot_b =
//     sum_d gradOut[b, d] * p[b, d], dLdInput[b, d] = centerAndSharpenInputGradient(p[b, d], gradOut[b, d], dot_b,
//     temperature); the row's max, floored sum and dot are kept for
//   center kernel (one thread per column): dLdCenter[d] = -sum_b dLdInput[b, d], summed in AccT from the recomputed
//     gradients (not the rounded dLdInput), in batch order: no atomics, the same sum every run.
// The math is helpers/center_and_sharpen.h's and kernelspec/RowSoftmaxTemplates.h's, which the CPU helper
// instantiates too.
//

#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/helpers/center_and_sharpen.h>
#include <ops/declarable/helpers/cuda/center_and_sharpen_rows.cuh>

namespace sd {
namespace ops {
namespace helpers {

// A [batch, dim] gradient and its strides.
template <typename T>
struct CenterAndSharpenGrad {
  T* g;
  LongType row, col;
};

template <typename T>
static SD_KERNEL void centerAndSharpenBpRowKernel(const CenterAndSharpenRows<T> rows, const CenterAndSharpenGrad<T> gradOut,
                                                  const CenterAndSharpenGrad<T> dLdInput,
                                                  typename CenterAndSharpenRows<T>::AccT* rowStats) {
  using AccT = typename CenterAndSharpenRows<T>::AccT;
  __shared__ AccT scratch[32];
  const typename CenterAndSharpenRows<T>::Lane lane{};
  for (LongType b = blockIdx.x; b < rows.batch; b += gridDim.x) {
    AccT rowMax, sum;
    centerAndSharpenRowStats(rows, lane, b, rowMax, sum, scratch);
    AccT localDot = static_cast<AccT>(0);
    for (LongType d = threadIdx.x; d < rows.dim; d += blockDim.x)
      localDot += static_cast<AccT>(gradOut.g[b * gradOut.row + d * gradOut.col]) *
                  rows.probability(lane, b, d, rowMax, sum);
    const AccT dot = sd::device::blockAllReduceSum<AccT>(localDot, scratch);
    for (LongType d = threadIdx.x; d < rows.dim; d += blockDim.x)
      dLdInput.g[b * dLdInput.row + d * dLdInput.col] = static_cast<T>(centerAndSharpenInputGradient(
          lane, rows.probability(lane, b, d, rowMax, sum),
          static_cast<AccT>(gradOut.g[b * gradOut.row + d * gradOut.col]), dot, rows.temperature));
    if (threadIdx.x == 0) {
      rowStats[b] = rowMax;
      rowStats[rows.batch + b] = sum;
      rowStats[2 * rows.batch + b] = dot;
    }
  }
}

template <typename T>
static SD_KERNEL void centerAndSharpenBpCenterKernel(const CenterAndSharpenRows<T> rows,
                                                     const CenterAndSharpenGrad<T> gradOut,
                                                     const typename CenterAndSharpenRows<T>::AccT* rowStats,
                                                     T* dLdCenter, const LongType dcCol) {
  using AccT = typename CenterAndSharpenRows<T>::AccT;
  const typename CenterAndSharpenRows<T>::Lane lane{};
  for (LongType d = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; d < rows.dim;
       d += static_cast<LongType>(blockDim.x) * gridDim.x) {
    AccT acc = static_cast<AccT>(0);
    for (LongType b = 0; b < rows.batch; b++)
      acc -= centerAndSharpenInputGradient(
          lane, rows.probability(lane, b, d, rowStats[b], rowStats[rows.batch + b]),
          static_cast<AccT>(gradOut.g[b * gradOut.row + d * gradOut.col]), rowStats[2 * rows.batch + b],
          rows.temperature);
    dLdCenter[d * dcCol] = static_cast<T>(acc);
  }
}

template <typename T>
static void centerAndSharpenBpCuda_(LaunchContext* context, NDArray* input, NDArray* center, NDArray* gradOutput,
                                    NDArray* dLdInput, NDArray* dLdCenter, NDArray* rowStats, double temperature,
                                    const dim3& dims) {
  using AccT = typename CenterAndSharpenRows<T>::AccT;
  const CenterAndSharpenRows<T> rows(input->specialBuffer(), input->shapeInfo(), center->specialBuffer(),
                                     center->shapeInfo(), temperature);
  auto* stream = context->getCudaStream();
  const CenterAndSharpenGrad<T> g{reinterpret_cast<T*>(gradOutput->specialBuffer()),
                                  shape::stride(gradOutput->shapeInfo())[0], shape::stride(gradOutput->shapeInfo())[1]};
  const CenterAndSharpenGrad<T> dx{reinterpret_cast<T*>(dLdInput->specialBuffer()),
                                   shape::stride(dLdInput->shapeInfo())[0], shape::stride(dLdInput->shapeInfo())[1]};
  auto* stats = reinterpret_cast<AccT*>(rowStats->specialBuffer());

  if (rows.batch > 0) {
    int threads = centerAndSharpenThreads(rows.dim);
    if (threads > static_cast<int>(dims.y)) threads = static_cast<int>(dims.y);
    const unsigned int rowBlocks = static_cast<unsigned int>(rows.batch < static_cast<LongType>(dims.x) ? rows.batch : dims.x);
    centerAndSharpenBpRowKernel<T><<<rowBlocks, threads, dims.z, *stream>>>(rows, g, dx, stats);
    if (!DebugHelper::streamIsBeingCaptured(stream))
      DebugHelper::checkGlobalErrorCode("centerAndSharpenBpRow kernel failed");
  }

  // An empty batch still writes dLdCenter: the empty sum, 0.
  const int kCenterThreads = static_cast<int>(dims.y);
  const LongType centerBlocks = (rows.dim + kCenterThreads - 1) / kCenterThreads;
  centerAndSharpenBpCenterKernel<T><<<static_cast<unsigned int>(centerBlocks < static_cast<LongType>(dims.x) ? centerBlocks : dims.x),
                                      kCenterThreads, dims.z, *stream>>>(
      rows, g, stats, reinterpret_cast<T*>(dLdCenter->specialBuffer()),
      centerAndSharpenVectorStride(dLdCenter->shapeInfo()));
  if (!DebugHelper::streamIsBeingCaptured(stream))
    DebugHelper::checkGlobalErrorCode("centerAndSharpenBpCenter kernel failed");
}

void centerAndSharpenBp(NDArray* input, NDArray* center, NDArray* gradOutput, NDArray* dLdInput, NDArray* dLdCenter,
                        double temperature, LaunchContext* context) {
  const LongType batch = input->sizeAt(0);
  if (input->sizeAt(1) == 0) return;
  // Validated before the scratch is allocated and before the bracket below opens.
  const dim3 dims = centerAndSharpenDims();

  // The row kernel's max, floored sum and dot per row, in AggregateType<T>: DOUBLE for DOUBLE, FLOAT otherwise.
  const DataType accType = input->dataType() == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
  auto* rowStats = NDArrayFactory::create('c', {3, batch > 0 ? batch : 1}, accType, context);

  // The scratch is registered too, so its delete below is ordered after the kernels that use it on the launch
  // stream (no host sync).
  NDArray::prepareSpecialUse({dLdInput, dLdCenter, rowStats}, {input, center, gradOutput});
  BUILD_SINGLE_SELECTOR(input->dataType(), centerAndSharpenBpCuda_,
                        (context, input, center, gradOutput, dLdInput, dLdCenter, rowStats, temperature, dims),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({dLdInput, dLdCenter, rowStats}, {input, center, gradOutput});

  delete rowStats;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
