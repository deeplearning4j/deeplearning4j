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
#include <system/type_boilerplate.h>
#include <cuda_runtime.h>

namespace sd {
namespace ops {
namespace helpers {

// Same contract as cpu/ema_update.cpp's emaUpdateBp: out = f * grad, f = 1 - decay (oneMinus) or decay, both
// formed in AccT -- the PROMOTED compute type over model, shadow and gradOutput, resolved on the host -- from
// decay rounded to R, the row's value storage (the model's type). Each output is rounded once to its own type.
template <typename Z, typename G, typename AccT, typename R>
SD_KERNEL void emaScaledGradKernel(const G* grad, const LongType* gShapeInfo, Z* out, const LongType* zShapeInfo,
                                   const double decay, const bool oneMinus) {
  const AccT d = static_cast<AccT>(static_cast<R>(decay));
  const AccT f = oneMinus ? static_cast<AccT>(1) - d : d;

  const auto gRank = shape::rank(gShapeInfo);
  const auto zRank = shape::rank(zShapeInfo);
  const auto gShape = shape::shapeOf(gShapeInfo);
  const auto zShape = shape::shapeOf(zShapeInfo);
  const auto gStrides = shape::stride(gShapeInfo);
  const auto zStrides = shape::stride(zShapeInfo);
  const auto length = shape::length(zShapeInfo);

  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linearIndex < length;
       linearIndex += static_cast<LongType>(blockDim.x) * gridDim.x) {
    LongType coords[SD_MAX_RANK];
    LongType gOffset = 0, zOffset = 0;
    INDEX2COORDS(linearIndex, gRank, gShape, coords);
    COORDS2INDEX(gRank, gStrides, coords, gOffset);
    INDEX2COORDS(linearIndex, zRank, zShape, coords);
    COORDS2INDEX(zRank, zStrides, coords, zOffset);
    out[zOffset] = static_cast<Z>(f * static_cast<AccT>(grad[gOffset]));
  }
}

template <typename Z, typename G, typename AccT, typename R>
static void emaScaledGradLaunch(const cudaStream_t* stream, const dim3& dims, NDArray* grad, NDArray* out,
                                double decay, bool oneMinus) {
  emaScaledGradKernel<Z, G, AccT, R><<<dims.x, dims.y, dims.z, *stream>>>(
      reinterpret_cast<const G*>(grad->specialBuffer()), grad->specialShapeInfo(),
      reinterpret_cast<Z*>(out->specialBuffer()), out->specialShapeInfo(), decay, oneMinus);
  DebugHelper::checkGlobalErrorCode("emaUpdateBp kernel failed");
}

template <typename Z, typename G>
static void emaScaledGrad_(const cudaStream_t* stream, const dim3& dims, NDArray* grad, NDArray* out, double decay,
                           bool oneMinus, bool doubleCompute, DataType valueStorage) {
  if (doubleCompute) {
    switch (valueStorage) {
      case DataType::DOUBLE: emaScaledGradLaunch<Z, G, double, double>(stream, dims, grad, out, decay, oneMinus); return;
      case DataType::FLOAT32: emaScaledGradLaunch<Z, G, double, float>(stream, dims, grad, out, decay, oneMinus); return;
      case DataType::HALF: emaScaledGradLaunch<Z, G, double, float16>(stream, dims, grad, out, decay, oneMinus); return;
      case DataType::BFLOAT16:
        emaScaledGradLaunch<Z, G, double, bfloat16>(stream, dims, grad, out, decay, oneMinus);
        return;
      default: break;
    }
  } else {
    switch (valueStorage) {
      case DataType::FLOAT32: emaScaledGradLaunch<Z, G, float, float>(stream, dims, grad, out, decay, oneMinus); return;
      case DataType::HALF: emaScaledGradLaunch<Z, G, float, float16>(stream, dims, grad, out, decay, oneMinus); return;
      case DataType::BFLOAT16:
        emaScaledGradLaunch<Z, G, float, bfloat16>(stream, dims, grad, out, decay, oneMinus);
        return;
      default: break;
    }
  }
  THROW_EXCEPTION("ema_update_bp: the model must hold a float type");
}

void emaUpdateBp(NDArray* model, NDArray* shadow, NDArray* gradOutput, NDArray* dLdModel, NDArray* dLdShadow,
                 double decay, LaunchContext* context) {
  if (dLdModel->dataType() != model->dataType() || dLdShadow->dataType() != shadow->dataType())
    THROW_EXCEPTION("ema_update_bp: each gradient must have the data type of its input");
  if (dLdModel->lengthOf() != gradOutput->lengthOf() || dLdShadow->lengthOf() != gradOutput->lengthOf())
    THROW_EXCEPTION("ema_update_bp: both gradients must have gradOutput's length");
  const auto length = gradOutput->lengthOf();
  if (length == 0) return;

  // PROMOTED over every input: DOUBLE when any of model, shadow, gradOutput is DOUBLE (promotedCompute).
  const bool doubleCompute = model->dataType() == DataType::DOUBLE || shadow->dataType() == DataType::DOUBLE ||
                             gradOutput->dataType() == DataType::DOUBLE;
  const DataType valueStorage = model->dataType();

  // Registry key "ema_update" (grid-stride kernel), validated before the bracket opens.
  const dim3 dims = getGridStrideLaunchDims("ema_update", length);
  auto stream = context->getCudaStream();

  NDArray::prepareSpecialUse({dLdModel, dLdShadow}, {gradOutput});
  BUILD_DOUBLE_SELECTOR(dLdModel->dataType(), gradOutput->dataType(), emaScaledGrad_,
                        (stream, dims, gradOutput, dLdModel, decay, true, doubleCompute, valueStorage),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  BUILD_DOUBLE_SELECTOR(dLdShadow->dataType(), gradOutput->dataType(), emaScaledGrad_,
                        (stream, dims, gradOutput, dLdShadow, decay, false, doubleCompute, valueStorage),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({dLdModel, dLdShadow}, {gradOutput});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
