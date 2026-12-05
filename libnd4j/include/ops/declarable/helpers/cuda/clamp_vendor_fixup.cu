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

#include <array/DataTypeUtils.h>
#include <execution/cuda/VendorDelegation.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/helpers/activation_gradients.h>
#include <ops/declarable/helpers/clamp_vendor_fixup.h>
#include <ops/declarable/helpers/clip_bound_words.h>
#include <system/type_boilerplate.h>

#include <stdexcept>

#include "execution/cuda/LaunchDims.h"

namespace sd {
namespace ops {
namespace helpers {

namespace {
// NaN, a zero of either sign, or subnormal: |v| below T's smallest normal.
template <typename T>
SD_INLINE SD_DEVICE bool clampVendorUntrusted(T v, double smallestNormal) {
  const double a = static_cast<double>(v);
  return a != a || (a < smallestNormal && a > -smallestNormal);
}

// A gradient operand the vendor passes through unchanged: zero of either sign or a normal finite value (never NaN,
// an infinity, or a subnormal a flushing kernel would read as zero).
template <typename T>
SD_INLINE SD_DEVICE bool gradientPassThroughTrusted(T v, double smallestNormal) {
  const double a = static_cast<double>(v);
  if (a != a || a - a != 0.0) return false;
  return a == 0.0 || a >= smallestNormal || a <= -smallestNormal;
}

// The activation-gradient kinds the device vendors serve (ElementwiseBinaryRegion::activation, CLAMP split by
// clampNan into native's two gates).
enum ActivationGradientFixupKind : int {
  kGradientRelu = 0,
  kGradientElu = 1,
  kGradientSigmoid = 2,
  kGradientTanh = 3,
  kGradientClampOpen = 4,
  kGradientClampClosed = 5,
};
}  // namespace

// x, v (the vendor result) and z share one shape: every operand maps z's coordinates through its own strides.
template <typename T>
static SD_KERNEL void clampVendorFixupKernel(const void* vx, const LongType* xShapeInfo, const void* vv,
                                             const LongType* vShapeInfo, void* vz, const LongType* zShapeInfo,
                                             T valueLow, T valueHigh, T compareLow, T compareHigh, int nanPolicy) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* v = reinterpret_cast<const T*>(vv);
  T* z = reinterpret_cast<T*>(vz);
  const LongType length = shape::length(zShapeInfo);
  const int rank = shape::rank(zShapeInfo);
  const LongType* zShape = shape::shapeOf(zShapeInfo);
  const LongType* xStride = shape::stride(xShapeInfo);
  const LongType* vStride = shape::stride(vShapeInfo);
  const LongType* zStride = shape::stride(zShapeInfo);
  const double smallestNormal = static_cast<double>(DataTypeUtils::min<T>());
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType linearIndex = tid; linearIndex < length; linearIndex += step) {
    LongType coords[SD_MAX_RANK];
    LongType xOffset, vOffset, zOffset;
    INDEX2COORDS(linearIndex, rank, zShape, coords);
    COORDS2INDEX(rank, xStride, coords, xOffset);
    COORDS2INDEX(rank, vStride, coords, vOffset);
    COORDS2INDEX(rank, zStride, coords, zOffset);
    const T xv = x[xOffset];
    T result = v[vOffset];
    if (clampVendorUntrusted(xv, smallestNormal) || clampVendorUntrusted(result, smallestNormal)) {
      const double a = static_cast<double>(xv);
      if (a != a)
        result = nanPolicy == static_cast<int>(kernelspec::EpilogueClampNaN::LOW_BOUND)    ? valueLow
                 : nanPolicy == static_cast<int>(kernelspec::EpilogueClampNaN::HIGH_BOUND) ? valueHigh
                                                                                          : xv;
      else
        result = clipWithBoundWords<T>(xv, valueLow, valueHigh, compareLow, compareHigh);
    }
    z[zOffset] = result;
  }
}

template <typename T>
static void clampVendorFixup_(LaunchContext* context, NDArray* input, NDArray* vendorResult, NDArray* output,
                              const kernelspec::EpilogueDescriptor& clamp) {
  // The descriptor's bounds and compare words are values of T (the classifier's bound words, or
  // resolveValueBakedClamp's storage-rounded tensor reads), so the casts are exact.
  const T valueLow = static_cast<T>(clamp.clampLow);
  const T valueHigh = static_cast<T>(clamp.clampHigh);
  const T compareLow = static_cast<T>(kernelspec::epilogueClampLowCompare(clamp));
  const T compareHigh = static_cast<T>(kernelspec::epilogueClampHighCompare(clamp));
  cudaStream_t stream = vendorOpStream(context);
  NDArray::prepareSpecialUse({output}, {input, vendorResult});
  dim3 launchDims = getLaunchDims("clip");
  clampVendorFixupKernel<T><<<launchDims.x, launchDims.y, launchDims.z, stream>>>(
      input->specialBuffer(), input->specialShapeInfo(), vendorResult->specialBuffer(),
      vendorResult->specialShapeInfo(), output->specialBuffer(), output->specialShapeInfo(), valueLow, valueHigh,
      compareLow, compareHigh, static_cast<int>(clamp.clampNan));
  if (!DebugHelper::streamIsBeingCaptured(&stream)) DebugHelper::checkGlobalErrorCode("clampVendorFixup failed");
  NDArray::registerSpecialUse({output}, {input, vendorResult});
}

void clampVendorFixup(LaunchContext* context, NDArray* input, NDArray* vendorResult, NDArray* output,
                      const kernelspec::EpilogueDescriptor& clamp) {
  if (input == nullptr || vendorResult == nullptr || output == nullptr)
    throw std::invalid_argument("clampVendorFixup: null operand");
  if (!input->isSameShape(vendorResult) || !input->isSameShape(output) ||
      input->dataType() != vendorResult->dataType() || input->dataType() != output->dataType())
    throw std::invalid_argument("clampVendorFixup: operands differ in shape or type");
  if (output->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(input->dataType(), clampVendorFixup_, (context, input, vendorResult, output, clamp),
                        SD_FLOAT_TYPES);
}

bool clampVendorResultAliasesInput(NDArray* x, NDArray* z) {
  return x == z || x->dataBuffer() == z->dataBuffer() || x->specialBuffer() == z->specialBuffer();
}

// x, gradO, v (the vendor's gradient) and z share one shape: every operand maps z's coordinates through its own
// strides. Each cell reads x, gradO and v before z's own coordinate is written (z may be v).
template <typename T>
static SD_KERNEL void activationGradientVendorFixupKernel(const void* vx, const LongType* xShapeInfo, const void* vg,
                                                          const LongType* gShapeInfo, const void* vv,
                                                          const LongType* vShapeInfo, void* vz,
                                                          const LongType* zShapeInfo, int kind, T alpha,
                                                          T compareLow, T compareHigh, double vendorCeiling) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* g = reinterpret_cast<const T*>(vg);
  const T* v = reinterpret_cast<const T*>(vv);
  T* z = reinterpret_cast<T*>(vz);
  const LongType length = shape::length(zShapeInfo);
  const int rank = shape::rank(zShapeInfo);
  const LongType* zShape = shape::shapeOf(zShapeInfo);
  const LongType* xStride = shape::stride(xShapeInfo);
  const LongType* gStride = shape::stride(gShapeInfo);
  const LongType* vStride = shape::stride(vShapeInfo);
  const LongType* zStride = shape::stride(zShapeInfo);
  const double smallestNormal = static_cast<double>(DataTypeUtils::min<T>());
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType linearIndex = tid; linearIndex < length; linearIndex += step) {
    LongType coords[SD_MAX_RANK];
    LongType xOffset, gOffset, vOffset, zOffset;
    INDEX2COORDS(linearIndex, rank, zShape, coords);
    COORDS2INDEX(rank, xStride, coords, xOffset);
    COORDS2INDEX(rank, gStride, coords, gOffset);
    COORDS2INDEX(rank, vStride, coords, vOffset);
    COORDS2INDEX(rank, zStride, coords, zOffset);
    const T xv = x[xOffset];
    const T gv = g[gOffset];
    const double xd = static_cast<double>(xv);
    bool trusted = false;
    switch (kind) {
      case kGradientRelu:
      case kGradientElu:
        trusted = xd >= smallestNormal && gradientPassThroughTrusted(gv, smallestNormal);
        break;
      case kGradientClampOpen:
      case kGradientClampClosed:
        trusted = xd >= smallestNormal && xv > compareLow && xv < compareHigh && xd < vendorCeiling &&
                  gradientPassThroughTrusted(gv, smallestNormal);
        break;
      default:
        // SIGMOID / TANH: no declared band yet.
        trusted = false;
        break;
    }
    T result;
    if (trusted) {
      result = v[vOffset];
    } else {
      switch (kind) {
        case kGradientRelu:
          result = xv > static_cast<T>(0.f) ? gv : static_cast<T>(0.f);
          break;
        case kGradientElu:
          result = activation_gradient::elu<T>(xv, gv, alpha);
          break;
        case kGradientSigmoid:
          result = activation_gradient::sigmoid<T>(xv, gv);
          break;
        case kGradientTanh:
          result = activation_gradient::tanh<T>(xv, gv);
          break;
        case kGradientClampOpen:
          result = xv > compareLow && xv < compareHigh ? gv : static_cast<T>(0.f);
          break;
        default:
          result = xv >= compareLow && xv <= compareHigh ? gv : static_cast<T>(0.f);
          break;
      }
    }
    z[zOffset] = result;
  }
}

template <typename T>
static void activationGradientVendorFixup_(LaunchContext* context, NDArray* x, NDArray* gradO,
                                           NDArray* vendorResult, NDArray* gradI, int kind, double alpha,
                                           double compareLow, double compareHigh, double vendorCeiling) {
  // Native's alpha is a T (EluGrad's static_cast<T>(alpha)); the clamp gate compares in T against T compare
  // words, as GateGrad<T, T> compares relu6_bp's bounds.
  const T alphaT = static_cast<T>(alpha);
  const T compareLowT = static_cast<T>(compareLow);
  const T compareHighT = static_cast<T>(compareHigh);
  cudaStream_t stream = vendorOpStream(context);
  NDArray::prepareSpecialUse({gradI}, {x, gradO, vendorResult});
  dim3 launchDims = getLaunchDims("clip");
  activationGradientVendorFixupKernel<T><<<launchDims.x, launchDims.y, launchDims.z, stream>>>(
      x->specialBuffer(), x->specialShapeInfo(), gradO->specialBuffer(), gradO->specialShapeInfo(),
      vendorResult->specialBuffer(), vendorResult->specialShapeInfo(), gradI->specialBuffer(),
      gradI->specialShapeInfo(), kind, alphaT, compareLowT, compareHighT, vendorCeiling);
  DebugHelper::checkErrorCode(&stream, "activationGradientVendorFixup");
  NDArray::registerSpecialUse({gradI}, {x, gradO, vendorResult});
}

void activationGradientVendorFixup(LaunchContext* context, NDArray* x, NDArray* gradO, NDArray* vendorResult,
                                   NDArray* gradI, const kernelspec::ElementwiseBinaryRegion& region) {
  if (x == nullptr || gradO == nullptr || vendorResult == nullptr || gradI == nullptr)
    throw std::invalid_argument("activationGradientVendorFixup: null operand");
  if (!x->isSameShape(gradO) || !x->isSameShape(vendorResult) || !x->isSameShape(gradI) ||
      x->dataType() != gradO->dataType() || x->dataType() != vendorResult->dataType() ||
      x->dataType() != gradI->dataType())
    throw std::invalid_argument("activationGradientVendorFixup: operands differ in shape or type");
  int kind;
  switch (region.activation) {
    case kernelspec::EpilogueActivation::RELU:
      kind = kGradientRelu;
      break;
    case kernelspec::EpilogueActivation::ELU:
      kind = kGradientElu;
      break;
    case kernelspec::EpilogueActivation::SIGMOID:
      kind = kGradientSigmoid;
      break;
    case kernelspec::EpilogueActivation::TANH:
      kind = kGradientTanh;
      break;
    case kernelspec::EpilogueActivation::CLAMP:
      kind = region.clampNan == kernelspec::EpilogueClampNaN::HIGH_BOUND ? kGradientClampOpen : kGradientClampClosed;
      break;
    default:
      throw std::invalid_argument(std::string("activationGradientVendorFixup: no native gradient for ") +
                                  kernelspec::epilogueActivationName(region.activation));
  }
  if (gradI->lengthOf() == 0) return;
  // A compare word is NaN when the bound compares against its own value (ElementwiseBinaryRegion.h).
  const double compareLow = region.clampLowCompare == region.clampLowCompare ? region.clampLowCompare : region.clampLow;
  const double compareHigh =
      region.clampHighCompare == region.clampHighCompare ? region.clampHighCompare : region.clampHigh;
  // The vendor's ceiling is the double the call passes (cuDNN coef, MIOpen alpha); its kernel may read it as a
  // float. A trusted cell is below both readings.
  const double ceilingFloat = static_cast<double>(static_cast<float>(region.clampHigh));
  const double vendorCeiling = ceilingFloat < region.clampHigh ? ceilingFloat : region.clampHigh;
  BUILD_SINGLE_SELECTOR(x->dataType(), activationGradientVendorFixup_,
                        (context, x, gradO, vendorResult, gradI, kind, region.activationAlpha, compareLow, compareHigh,
                         vendorCeiling),
                        SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE(void clampVendorFixup_,
                      (LaunchContext * context, NDArray* input, NDArray* vendorResult, NDArray* output,
                       const kernelspec::EpilogueDescriptor& clamp);
                      , SD_FLOAT_TYPES);
BUILD_SINGLE_TEMPLATE(void activationGradientVendorFixup_,
                      (LaunchContext * context, NDArray* x, NDArray* gradO, NDArray* vendorResult, NDArray* gradI,
                       int kind, double alpha, double compareLow, double compareHigh, double vendorCeiling);
                      , SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
