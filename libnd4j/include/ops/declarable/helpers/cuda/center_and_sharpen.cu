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
// center_and_sharpen — CUDA implementation. One block per row (grid-stride over the rows): the softmax op's row
// (kernelspec/RowSoftmaxTemplates.h) over centerAndSharpenLogit(input[b, d], center[d], temperature), the math the CPU
// helper instantiates too, in AggregateType<T>; the arrays are read and written through their own strides.
//

#include <array/NDArray.h>
#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/helpers/center_and_sharpen.h>
#include <ops/declarable/helpers/cuda/center_and_sharpen_rows.cuh>

namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static SD_KERNEL void centerAndSharpenKernel(const CenterAndSharpenRows<T> rows, T* output, const LongType zRow,
                                             const LongType zCol) {
  using AccT = typename CenterAndSharpenRows<T>::AccT;
  __shared__ AccT scratch[32];
  const typename CenterAndSharpenRows<T>::Lane lane{};
  for (LongType b = blockIdx.x; b < rows.batch; b += gridDim.x) {
    AccT rowMax, sum;
    centerAndSharpenRowStats(rows, lane, b, rowMax, sum, scratch);
    // Each logit is read before its own output is written, so the output may alias the input.
    for (LongType d = threadIdx.x; d < rows.dim; d += blockDim.x)
      output[b * zRow + d * zCol] = static_cast<T>(rows.probability(lane, b, d, rowMax, sum));
  }
}

template <typename T>
static void centerAndSharpenCuda_(LaunchContext* context, NDArray* input, NDArray* center, NDArray* output,
                                  double temperature, const dim3& dims) {
  const CenterAndSharpenRows<T> rows(input->specialBuffer(), input->shapeInfo(), center->specialBuffer(),
                                     center->shapeInfo(), temperature);
  if (rows.batch == 0 || rows.dim == 0) return;
  auto* stream = context->getCudaStream();
  int threads = centerAndSharpenThreads(rows.dim);
  if (threads > static_cast<int>(dims.y)) threads = static_cast<int>(dims.y);
  const unsigned int blocks = static_cast<unsigned int>(rows.batch < static_cast<LongType>(dims.x) ? rows.batch : dims.x);
  centerAndSharpenKernel<T><<<blocks, threads, dims.z, *stream>>>(rows, reinterpret_cast<T*>(output->specialBuffer()),
                                                                  shape::stride(output->shapeInfo())[0],
                                                                  shape::stride(output->shapeInfo())[1]);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("centerAndSharpen kernel failed");
}

void centerAndSharpen(NDArray* input, NDArray* center, NDArray* output, double temperature, LaunchContext* context) {
  // Validated before the bracket opens.
  const dim3 dims = centerAndSharpenDims();
  NDArray::prepareSpecialUse({output}, {input, center});
  BUILD_SINGLE_SELECTOR(input->dataType(), centerAndSharpenCuda_, (context, input, center, output, temperature, dims),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {input, center});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
