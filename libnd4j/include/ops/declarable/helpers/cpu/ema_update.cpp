/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_ema_update)
#include <ops/declarable/helpers/ema_update.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/shape.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// Contract (shared with cuda/ema_update.cu and cuda/ema_update_bp.cu, stated by the KernelSpec rows
// ema_update / ema_update_bp under KernelComputeType::PROMOTED):
//  - every operand is read in its own float storage type and widened to one compute type, DOUBLE when any
//    input is DOUBLE and FLOAT32 otherwise (kernelspec::DoubleOrFloat32AccT, PROMOTED's compile-time twin);
//  - decay is rounded to output 0's storage type first (the row's scalar policy, KernelExprEmitter.cpp's
//    roundToStorage onto the value storage), then widened; 1 - decay is formed in the compute type;
//  - each output is rounded once, to its own storage type.
// Every operand is addressed through its own shape and strides, so views and F-order arrays read correctly.

template <typename X, typename Y>
static void emaUpdate_(NDArray* model, NDArray* shadow, NDArray* output, double decay) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Y>;
  const AccT d = static_cast<AccT>(static_cast<X>(decay));
  const AccT oneMinusD = static_cast<AccT>(1) - d;

  const X* m = model->bufferAsT<X>();
  const Y* s = shadow->bufferAsT<Y>();
  X* z = output->bufferAsT<X>();

  const auto mRank = model->rankOf();
  const auto sRank = shadow->rankOf();
  const auto zRank = output->rankOf();
  const auto mShape = model->shapeOf();
  const auto sShape = shadow->shapeOf();
  const auto zShape = output->shapeOf();
  const auto mStrides = model->stridesOf();
  const auto sStrides = shadow->stridesOf();
  const auto zStrides = output->stridesOf();

  auto blend = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; ++i) {
      LongType coords[SD_MAX_RANK];
      LongType mOffset = 0, sOffset = 0, zOffset = 0;
      INDEX2COORDS(i, mRank, mShape, coords);
      COORDS2INDEX(mRank, mStrides, coords, mOffset);
      INDEX2COORDS(i, sRank, sShape, coords);
      COORDS2INDEX(sRank, sStrides, coords, sOffset);
      INDEX2COORDS(i, zRank, zShape, coords);
      COORDS2INDEX(zRank, zStrides, coords, zOffset);
      z[zOffset] = static_cast<X>(d * static_cast<AccT>(s[sOffset]) + oneMinusD * static_cast<AccT>(m[mOffset]));
    }
  };
  samediff::Threads::parallel_for(blend, 0, output->lengthOf());
}

void emaUpdate(NDArray* model, NDArray* shadow, NDArray* output, double decay, LaunchContext* context) {
  if (output->dataType() != model->dataType())
    THROW_EXCEPTION("ema_update: the output must have the model's data type");
  if (model->lengthOf() != shadow->lengthOf() || output->lengthOf() != model->lengthOf())
    THROW_EXCEPTION("ema_update: model, shadow and output must have the same length");
  if (output->lengthOf() == 0) return;

  NDArray::preparePrimaryUse({output}, {model, shadow});
  BUILD_DOUBLE_SELECTOR(model->dataType(), shadow->dataType(), emaUpdate_, (model, shadow, output, decay),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output}, {model, shadow});
}

// out = f * grad with f = 1 - decay (oneMinus) or decay, both formed in AccT from decay rounded to R, the
// row's value storage (output 0's type, dLdModel = the model's). AccT is the PROMOTED compute type over all
// three inputs, resolved by the caller: Z and G alone do not carry the model's and the shadow's types.
template <typename Z, typename G, typename AccT, typename R>
static void emaScaledGradIn_(NDArray* grad, NDArray* out, double decay, bool oneMinus) {
  const AccT d = static_cast<AccT>(static_cast<R>(decay));
  const AccT f = oneMinus ? static_cast<AccT>(1) - d : d;

  const G* g = grad->bufferAsT<G>();
  Z* z = out->bufferAsT<Z>();
  const auto gRank = grad->rankOf();
  const auto zRank = out->rankOf();
  const auto gShape = grad->shapeOf();
  const auto zShape = out->shapeOf();
  const auto gStrides = grad->stridesOf();
  const auto zStrides = out->stridesOf();

  auto scale = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; ++i) {
      LongType coords[SD_MAX_RANK];
      LongType gOffset = 0, zOffset = 0;
      INDEX2COORDS(i, gRank, gShape, coords);
      COORDS2INDEX(gRank, gStrides, coords, gOffset);
      INDEX2COORDS(i, zRank, zShape, coords);
      COORDS2INDEX(zRank, zStrides, coords, zOffset);
      z[zOffset] = static_cast<Z>(f * static_cast<AccT>(g[gOffset]));
    }
  };
  samediff::Threads::parallel_for(scale, 0, out->lengthOf());
}

// R = the value storage the decay rounds to (the model's type); the accumulator is fixed by the caller.
template <typename Z, typename G>
static void emaScaledGrad_(NDArray* grad, NDArray* out, double decay, bool oneMinus, bool doubleCompute,
                           DataType valueStorage) {
  if (doubleCompute) {
    switch (valueStorage) {
      case DataType::DOUBLE: emaScaledGradIn_<Z, G, double, double>(grad, out, decay, oneMinus); return;
      case DataType::FLOAT32: emaScaledGradIn_<Z, G, double, float>(grad, out, decay, oneMinus); return;
      case DataType::HALF: emaScaledGradIn_<Z, G, double, float16>(grad, out, decay, oneMinus); return;
      case DataType::BFLOAT16: emaScaledGradIn_<Z, G, double, bfloat16>(grad, out, decay, oneMinus); return;
      default: break;
    }
  } else {
    switch (valueStorage) {
      case DataType::FLOAT32: emaScaledGradIn_<Z, G, float, float>(grad, out, decay, oneMinus); return;
      case DataType::HALF: emaScaledGradIn_<Z, G, float, float16>(grad, out, decay, oneMinus); return;
      case DataType::BFLOAT16: emaScaledGradIn_<Z, G, float, bfloat16>(grad, out, decay, oneMinus); return;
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
  if (gradOutput->lengthOf() == 0) return;

  // PROMOTED over every input: DOUBLE when any of model, shadow, gradOutput is DOUBLE (promotedCompute).
  const bool doubleCompute = model->dataType() == DataType::DOUBLE || shadow->dataType() == DataType::DOUBLE ||
                             gradOutput->dataType() == DataType::DOUBLE;
  const DataType valueStorage = model->dataType();

  NDArray::preparePrimaryUse({dLdModel, dLdShadow}, {gradOutput});
  BUILD_DOUBLE_SELECTOR(dLdModel->dataType(), gradOutput->dataType(), emaScaledGrad_,
                        (gradOutput, dLdModel, decay, true, doubleCompute, valueStorage), SD_FLOAT_TYPES,
                        SD_FLOAT_TYPES);
  BUILD_DOUBLE_SELECTOR(dLdShadow->dataType(), gradOutput->dataType(), emaScaledGrad_,
                        (gradOutput, dLdShadow, decay, false, doubleCompute, valueStorage), SD_FLOAT_TYPES,
                        SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({dLdModel, dLdShadow}, {gradOutput});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
