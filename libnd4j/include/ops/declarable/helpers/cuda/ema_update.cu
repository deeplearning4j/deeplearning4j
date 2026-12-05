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
#if NOT_EXCLUDED(OP_ema_update)
#include <ops/declarable/helpers/ema_update.h>
#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <system/type_boilerplate.h>
#include <cuda_runtime.h>

namespace sd {
namespace ops {
namespace helpers {

// Same contract as cpu/ema_update.cpp: model (X) and shadow (Y) are read in their own float storage types and
// widened to the PROMOTED compute type kernelspec::DoubleOrFloat32AccT<X, Y>; decay is rounded to the output's
// (the model's) storage type, then widened; the result is rounded once to X. Each operand is addressed through
// its own shape and strides.
template <typename X, typename Y>
SD_KERNEL void emaUpdateKernel(const X* model, const LongType* mShapeInfo, const Y* shadow,
                               const LongType* sShapeInfo, X* output, const LongType* zShapeInfo,
                               const double decay) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Y>;
  const AccT d = static_cast<AccT>(static_cast<X>(decay));
  const AccT oneMinusD = static_cast<AccT>(1) - d;

  const auto mRank = shape::rank(mShapeInfo);
  const auto sRank = shape::rank(sShapeInfo);
  const auto zRank = shape::rank(zShapeInfo);
  const auto mShape = shape::shapeOf(mShapeInfo);
  const auto sShape = shape::shapeOf(sShapeInfo);
  const auto zShape = shape::shapeOf(zShapeInfo);
  const auto mStrides = shape::stride(mShapeInfo);
  const auto sStrides = shape::stride(sShapeInfo);
  const auto zStrides = shape::stride(zShapeInfo);
  const auto length = shape::length(zShapeInfo);

  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linearIndex < length;
       linearIndex += static_cast<LongType>(blockDim.x) * gridDim.x) {
    LongType coords[SD_MAX_RANK];
    LongType mOffset = 0, sOffset = 0, zOffset = 0;
    INDEX2COORDS(linearIndex, mRank, mShape, coords);
    COORDS2INDEX(mRank, mStrides, coords, mOffset);
    INDEX2COORDS(linearIndex, sRank, sShape, coords);
    COORDS2INDEX(sRank, sStrides, coords, sOffset);
    INDEX2COORDS(linearIndex, zRank, zShape, coords);
    COORDS2INDEX(zRank, zStrides, coords, zOffset);
    output[zOffset] =
        static_cast<X>(d * static_cast<AccT>(shadow[sOffset]) + oneMinusD * static_cast<AccT>(model[mOffset]));
  }
}

template <typename X, typename Y>
static void emaUpdateCudaLauncher(const cudaStream_t* stream, const dim3& dims, NDArray* model, NDArray* shadow,
                                  NDArray* output, double decay) {
  emaUpdateKernel<X, Y><<<dims.x, dims.y, dims.z, *stream>>>(
      reinterpret_cast<const X*>(model->specialBuffer()), model->specialShapeInfo(),
      reinterpret_cast<const Y*>(shadow->specialBuffer()), shadow->specialShapeInfo(),
      reinterpret_cast<X*>(output->specialBuffer()), output->specialShapeInfo(), decay);
  DebugHelper::checkGlobalErrorCode("emaUpdate kernel failed");
}

void emaUpdate(NDArray* model, NDArray* shadow, NDArray* output, double decay, LaunchContext* context) {
  if (output->dataType() != model->dataType())
    THROW_EXCEPTION("ema_update: the output must have the model's data type");
  if (model->lengthOf() != shadow->lengthOf() || output->lengthOf() != model->lengthOf())
    THROW_EXCEPTION("ema_update: model, shadow and output must have the same length");
  const auto length = output->lengthOf();
  if (length == 0) return;

  // Registry key "ema_update" (grid-stride kernel: GRID caps the grid, BLOCK = threads, SHARED = unused dynamic
  // bytes), validated before the bracket opens.
  const dim3 dims = getGridStrideLaunchDims("ema_update", length);
  auto stream = context->getCudaStream();

  NDArray::prepareSpecialUse({output}, {model, shadow});
  BUILD_DOUBLE_SELECTOR(model->dataType(), shadow->dataType(), emaUpdateCudaLauncher,
                        (stream, dims, model, shadow, output, decay), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output}, {model, shadow});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
