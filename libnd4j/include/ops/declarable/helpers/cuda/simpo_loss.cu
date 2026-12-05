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
#if NOT_EXCLUDED(OP_simpo_loss)
#include <ops/declarable/helpers/simpo_loss.h>
#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <system/type_boilerplate.h>
#include <cuda_runtime.h>

namespace sd {
namespace ops {
namespace helpers {

// The contract is stated once in helpers/simpo_loss.h (shared with cpu/simpo_loss.cpp). The upstream gradient's
// element 0 is read on the device, so the launch takes no host read of it.
template <typename X, typename Y, typename G>
SD_KERNEL void simpoLossBpKernel(const X* chosen, const LongType* cShapeInfo, const Y* rejected,
                                 const LongType* rShapeInfo, const G* gradOut, X* dChosen,
                                 const LongType* dcShapeInfo, Y* dRejected, const LongType* drShapeInfo,
                                 const double beta, const double gamma) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Y, G>;
  const auto length = shape::length(cShapeInfo);
  const AccT b = static_cast<AccT>(static_cast<X>(beta));
  const AccT gm = static_cast<AccT>(static_cast<X>(gamma));
  const AccT n = static_cast<AccT>(static_cast<X>(static_cast<double>(length)));
  const AccT one = static_cast<AccT>(1);
  const AccT zero = static_cast<AccT>(0);
  const AccT scale = (static_cast<AccT>(gradOut[0]) * b) / n;

  const auto cRank = shape::rank(cShapeInfo), rRank = shape::rank(rShapeInfo);
  const auto dcRank = shape::rank(dcShapeInfo), drRank = shape::rank(drShapeInfo);
  const auto cShape = shape::shapeOf(cShapeInfo), rShape = shape::shapeOf(rShapeInfo);
  const auto dcShape = shape::shapeOf(dcShapeInfo), drShape = shape::shapeOf(drShapeInfo);
  const auto cStrides = shape::stride(cShapeInfo), rStrides = shape::stride(rShapeInfo);
  const auto dcStrides = shape::stride(dcShapeInfo), drStrides = shape::stride(drShapeInfo);

  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linearIndex < length;
       linearIndex += static_cast<LongType>(blockDim.x) * gridDim.x) {
    LongType coords[SD_MAX_RANK];
    LongType cOffset = 0, rOffset = 0, dcOffset = 0, drOffset = 0;
    INDEX2COORDS(linearIndex, cRank, cShape, coords);
    COORDS2INDEX(cRank, cStrides, coords, cOffset);
    INDEX2COORDS(linearIndex, rRank, rShape, coords);
    COORDS2INDEX(rRank, rStrides, coords, rOffset);
    INDEX2COORDS(linearIndex, dcRank, dcShape, coords);
    COORDS2INDEX(dcRank, dcStrides, coords, dcOffset);
    INDEX2COORDS(linearIndex, drRank, drShape, coords);
    COORDS2INDEX(drRank, drStrides, coords, drOffset);

    const AccT diff = b * ((static_cast<AccT>(chosen[cOffset]) - static_cast<AccT>(rejected[rOffset])) - gm);
    AccT sigmNeg;
    if (diff >= zero) {
      const AccT eNeg = math::sd_exp<AccT, AccT>(-diff);
      sigmNeg = eNeg / (one + eNeg);
    } else {
      sigmNeg = one / (one + math::sd_exp<AccT, AccT>(diff));
    }
    const AccT grad = scale * sigmNeg;
    dChosen[dcOffset] = static_cast<X>(grad);
    dRejected[drOffset] = static_cast<Y>(-grad);
  }
}

template <typename X, typename Y, typename G>
static void simpoLossBpLauncher(const cudaStream_t* stream, const dim3& dims, NDArray* chosenLP, NDArray* rejectedLP,
                                NDArray* gradOut, NDArray* dChosenLP, NDArray* dRejectedLP, double beta,
                                double gamma) {
  simpoLossBpKernel<X, Y, G><<<dims.x, dims.y, dims.z, *stream>>>(
      reinterpret_cast<const X*>(chosenLP->specialBuffer()), chosenLP->specialShapeInfo(),
      reinterpret_cast<const Y*>(rejectedLP->specialBuffer()), rejectedLP->specialShapeInfo(),
      reinterpret_cast<const G*>(gradOut->specialBuffer()), reinterpret_cast<X*>(dChosenLP->specialBuffer()),
      dChosenLP->specialShapeInfo(), reinterpret_cast<Y*>(dRejectedLP->specialBuffer()),
      dRejectedLP->specialShapeInfo(), beta, gamma);
  DebugHelper::checkGlobalErrorCode("simpoLossBp kernel failed");
}

void simpoLossBp(NDArray* chosenLP, NDArray* rejectedLP, NDArray* gradOut, NDArray* dChosenLP, NDArray* dRejectedLP,
                 double beta, double gamma, LaunchContext* context) {
  if (dChosenLP->dataType() != chosenLP->dataType() || dRejectedLP->dataType() != rejectedLP->dataType())
    THROW_EXCEPTION("simpo_loss_bp: each gradient must have the data type of its input");
  if (rejectedLP->lengthOf() != chosenLP->lengthOf() || dChosenLP->lengthOf() != chosenLP->lengthOf() ||
      dRejectedLP->lengthOf() != chosenLP->lengthOf())
    THROW_EXCEPTION("simpo_loss_bp: chosen, rejected and both gradients must have the same length");
  const auto length = chosenLP->lengthOf();
  if (length == 0) return;
  if (gradOut->lengthOf() < 1) THROW_EXCEPTION("simpo_loss_bp: the upstream gradient must hold one element");

  // Registry key "simpo_loss" (grid-stride kernel), validated before the bracket opens.
  const dim3 dims = getGridStrideLaunchDims("simpo_loss", length);
  auto stream = context->getCudaStream();

  NDArray::prepareSpecialUse({dChosenLP, dRejectedLP}, {chosenLP, rejectedLP, gradOut});
  BUILD_TRIPLE_SELECTOR(chosenLP->dataType(), rejectedLP->dataType(), gradOut->dataType(), simpoLossBpLauncher,
                        (stream, dims, chosenLP, rejectedLP, gradOut, dChosenLP, dRejectedLP, beta, gamma),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({dChosenLP, dRejectedLP}, {chosenLP, rejectedLP, gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
