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
// @author Yurii Shyrma (iuriish@yahoo.com)
// @author sgazeos@gmail.com
// @author raver119@gmail.com
//

#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/transforms.h>
#include <system/type_boilerplate.h>
// clip_by_value's one word definition (native and every lane).
#include <ops/declarable/helpers/clip_bound_words.h>
#include <ops/declarable/helpers/clip_norm_axes.h>

#include <numeric>

#if NOT_EXCLUDED(OP_clip)
namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
// Scales every tensor of z along `axes` (canonical, clipNormAxes) so its norm -- its average norm with useAverage --
// is at most the clip value. One reduction along the axes gives every tensor's norm, the reduction cuda/clip.cu
// takes; every element then finds its tensor's norm through its coordinates on the axes kept, as the CUDA kernel
// does. The norm, the comparison and the scale run in the DOUBLE_OR_FLOAT32 accumulator over z's storage T
// (kernelspec/AccumulatorPolicyTypes.h).
//
// The clip value is first read in z's storage: both operands of the comparison are values in the array's own
// precision, so a norm equal to the clip in that precision is not clipped (a DOUBLE clip such as clipbyavgnorm's
// floating point argument is rounded to the float array's precision, as cuda/clip.cu rounds it). The clip may have
// any type (an input clip value is whatever the caller gives).
//
// Each element of a clipped tensor becomes T(AccT(element) * (clip / norm)): the scale stays in the accumulator and
// the product is rounded to T once, as cuda/clip.cu does.
template <typename T>
static void clipByNorm_(NDArray* z, const std::vector<LongType>& axes, NDArray* clipNorm, const bool useAverage) {
  using AccT = kernelspec::DoubleOrFloat32AccT<T>;

  const LongType zLen = z->lengthOf();
  if (zLen == 0) return;

  const AccT clipNormVal = static_cast<AccT>(clipNorm->e<T>(0));

  NDArray* norms = z->reduceAlongDimension(reduce::Norm2, &axes);
  std::vector<LongType>* kept = ShapeUtils::evalDimsToExclude(z->rankOf(), axes.size(), axes.data());

  NDArray::preparePrimaryUse({z}, {z, norms});
  T* zBuffer = z->bufferAsT<T>();
  const T* normBuffer = norms->bufferAsT<T>();
  const int zRank = z->rankOf();
  const LongType* zShape = shape::shapeOf(z->shapeInfo());
  const LongType* zStride = shape::stride(z->shapeInfo());
  const int normRank = norms->rankOf();
  const LongType* normStride = shape::stride(norms->shapeInfo());
  const LongType keptLen = static_cast<LongType>(kept->size());
  const LongType* keptAxes = kept->data();
  const AccT tadLen = static_cast<AccT>(zLen / norms->lengthOf());

  auto func = PRAGMA_THREADS_FOR {
    LongType zCoords[SD_MAX_RANK], normCoords[SD_MAX_RANK];
    for (auto i = start; i < stop; i++) {
      INDEX2COORDS(i, zRank, zShape, zCoords);
      for (LongType j = 0; j < keptLen; ++j) normCoords[j] = zCoords[keptAxes[j]];

      LongType zOffset, normOffset;
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);
      COORDS2INDEX(normRank, normStride, normCoords, normOffset);

      const AccT plainNorm = static_cast<AccT>(normBuffer[normOffset]);
      const AccT actualNorm = useAverage ? plainNorm / tadLen : plainNorm;
      if (actualNorm > clipNormVal)
        zBuffer[zOffset] = static_cast<T>(static_cast<AccT>(zBuffer[zOffset]) * (clipNormVal / actualNorm));
    }
  };
  samediff::Threads::parallel_for(func, 0, zLen);
  NDArray::registerPrimaryUse({z}, {z, norms});

  delete kept;
  delete norms;
}

//////////////////////////////////////////////////////////////////////////
void clipByNorm(LaunchContext* context, NDArray* input, NDArray* output, const std::vector<LongType>& dimensions,
                NDArray* clipNorm, const bool isInplace, const bool useAverage) {
  NDArray* z = nullptr;

  if (isInplace) {
    z = input;
  } else {
    output->assign(input);
    z = output;
  }

  const std::vector<LongType> axes = clipNormAxes(z->rankOf(), dimensions);
  BUILD_SINGLE_SELECTOR(z->dataType(), clipByNorm_, (z, axes, clipNorm, useAverage), SD_FLOAT_TYPES);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void clipByNormBp_(NDArray *input, NDArray *gradO, NDArray *gradI,
                          const std::vector<LongType>& axes, NDArray *clipNorm, const bool useAverage) {
  // Gradient of y = x * clip / a when a > clip, with a = |x| (or |x| / n, the average norm, over n elements):
  // da/dx_j = x_j * a / |x|^2 either way, so
  //   dL/dx_j = (clip / a) * (gradO_j - x_j * dot(gradO, x) / |x|^2)
  // where dot(gradO, x) = sum_k(gradO_k * x_k) is the inner product over the tensor. The second term divides by the
  // plain norm squared also for the average norm.
  //
  // One expression on both backends (cuda/clip.cu clipByNormBpCuda), every operation in T:
  //   (clip / a) * (gradO - (x * dot) / (norm * norm)),  a = T(AccT(norm) / AccT(n)) for the average norm.
  // The norms and dot products of every tensor along `axes` (canonical, clipNormAxes) are one reduction each; every
  // element finds its tensor's through its coordinates on the axes kept, and each of input, gradO and gradI is read
  // or written through its own strides.
  using AccT = kernelspec::DoubleOrFloat32AccT<T>;

  const LongType zLen = gradI->lengthOf();
  if (zLen == 0) return;

  const T clipVal = clipNorm->e<T>(0);

  NDArray* norms = input->reduceAlongDimension(reduce::Norm2, &axes);
  NDArray* weighted = (*input) * (*gradO);
  NDArray* sums = weighted->reduceAlongDimension(reduce::Sum, &axes);
  std::vector<LongType>* kept = ShapeUtils::evalDimsToExclude(gradI->rankOf(), axes.size(), axes.data());

  NDArray::preparePrimaryUse({gradI}, {input, gradO, norms, sums});
  const T* x = input->bufferAsT<T>();
  const T* y = gradO->bufferAsT<T>();
  T* z = gradI->bufferAsT<T>();
  const T* norm = norms->bufferAsT<T>();
  const T* sum = sums->bufferAsT<T>();

  const int zRank = gradI->rankOf();
  const LongType* zShape = shape::shapeOf(gradI->shapeInfo());
  const LongType* zStride = shape::stride(gradI->shapeInfo());
  const int xRank = input->rankOf();
  const LongType* xStride = shape::stride(input->shapeInfo());
  const int yRank = gradO->rankOf();
  const LongType* yStride = shape::stride(gradO->shapeInfo());
  const int normRank = norms->rankOf();
  const LongType* normStride = shape::stride(norms->shapeInfo());
  const int sumRank = sums->rankOf();
  const LongType* sumStride = shape::stride(sums->shapeInfo());
  const LongType keptLen = static_cast<LongType>(kept->size());
  const LongType* keptAxes = kept->data();
  const LongType tadLen = zLen / norms->lengthOf();

  auto func = PRAGMA_THREADS_FOR {
    LongType zCoords[SD_MAX_RANK], normCoords[SD_MAX_RANK];
    for (auto i = start; i < stop; i++) {
      INDEX2COORDS(i, zRank, zShape, zCoords);
      for (LongType j = 0; j < keptLen; ++j) normCoords[j] = zCoords[keptAxes[j]];

      LongType zOffset, xOffset, yOffset, normOffset, sumOffset;
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);
      COORDS2INDEX(yRank, yStride, zCoords, yOffset);
      COORDS2INDEX(normRank, normStride, normCoords, normOffset);

      const T plainNorm = norm[normOffset];
      const T actualNorm =
          useAverage ? static_cast<T>(static_cast<AccT>(plainNorm) / static_cast<AccT>(tadLen)) : plainNorm;

      if (actualNorm > clipVal) {
        COORDS2INDEX(xRank, xStride, zCoords, xOffset);
        COORDS2INDEX(sumRank, sumStride, normCoords, sumOffset);
        const T dotVal = sum[sumOffset];
        z[zOffset] = (clipVal / actualNorm) * (y[yOffset] - (x[xOffset] * dotVal) / (plainNorm * plainNorm));
      } else {
        z[zOffset] = y[yOffset];
      }
    }
  };
  samediff::Threads::parallel_for(func, 0, zLen);
  NDArray::registerPrimaryUse({gradI}, {input, gradO, norms, sums});

  delete kept;
  delete norms;
  delete weighted;
  delete sums;
}
BUILD_SINGLE_TEMPLATE(void clipByNormBp_,
                      (NDArray *input, NDArray *gradO, NDArray *gradI, const std::vector<sd::LongType>& axes,
                       NDArray *clipNorm, const bool useAverage),
                      SD_FLOAT_TYPES);

//////////////////////////////////////////////////////////////////////////
void clipByNormBp(sd::LaunchContext* context, NDArray *input, NDArray  *gradO, NDArray *gradI,
                  const std::vector<LongType>& dimensions, NDArray* clipNorm, const bool useAverage) {
  // The gradient is computed in the type-promotion join (ADR-0166, DataTypeUtils::resultType) of the input's, the
  // gradient's and gradI's types, so no operand is narrowed, and is rounded into gradI's type once, at the store.
  // When the three agree that is gradI's own type and nothing is converted. Input 0 may have any type: an operand of
  // another type is converted up to the join, never reinterpreted.
  const DataType computeType =
      DataTypeUtils::resultType(DataTypeUtils::resultType(gradI->dataType(), gradO->dataType()), input->dataType());
  NDArray* inputCast = input->dataType() == computeType ? nullptr : input->cast(computeType);
  NDArray* gradOCast = gradO->dataType() == computeType ? nullptr : gradO->cast(computeType);
  NDArray* gradIWide = gradI->dataType() == computeType ? nullptr : gradI->cast(computeType);
  NDArray* x = inputCast != nullptr ? inputCast : input;
  NDArray* y = gradOCast != nullptr ? gradOCast : gradO;
  NDArray* z = gradIWide != nullptr ? gradIWide : gradI;

  const std::vector<LongType> axes = clipNormAxes(z->rankOf(), dimensions);
  BUILD_SINGLE_SELECTOR(computeType, clipByNormBp_, (x, y, z, axes, clipNorm, useAverage), SD_FLOAT_TYPES);
  if (gradIWide != nullptr) gradI->assign(gradIWide);
  delete inputCast;
  delete gradOCast;
  delete gradIWide;
}

// Each array is clipped in its own output's floating type (the op's shape function), so the arrays need not share
// one. The global norm is accumulated in double, the widest type any of them can have: no array's type decides how
// another's norm is read.
void clipByGlobalNorm(LaunchContext* context, std::vector<NDArray*>& inputs, double clipNorm,
                      memory::Workspace* workspace, std::vector<NDArray*>& outputs, bool isInplace) {
  double sumOfSquares = 0.0;
  for (size_t e = 0; e < inputs.size(); e++) {
    auto output = outputs[e];
    // the copy converts a non-floating input; its norm is taken from the floating copy
    if (output != inputs[e]) output->assign(inputs[e]);
    auto* l2norm = output->reduceNumber(reduce::Norm2);
    const double norm = l2norm->e<double>(0);
    sumOfSquares += norm * norm;
    delete l2norm;
  }

  const double globalNorm = sd::math::sd_sqrt<double, double>(sumOfSquares);
  outputs[inputs.size()]->p(0, globalNorm);
  if (globalNorm <= clipNorm) return;

  const double factor = clipNorm / globalNorm;
  for (size_t e = 0; e < inputs.size(); e++) {
    outputs[e]->applyScalar(scalar::Multiply, factor, outputs[e]);
  }
}

// x > c_hi ? v_hi : x < c_lo ? v_lo : x in T (clip_bound_words.h): the compare
// is exact in T, the returned value is the saturated word.
template <typename T>
static void clipWithBoundWords_(NDArray* input, const ClipBoundWords<T>& words, NDArray* output) {
  const T valueLow = words.valueLow, valueHigh = words.valueHigh;
  const T compareLow = words.compareLow, compareHigh = words.compareHigh;
  auto routine = LAMBDA_T(_x, valueLow, valueHigh, compareLow, compareHigh) {
    return clipWithBoundWords<T>(_x, valueLow, valueHigh, compareLow, compareHigh);
  });

  input->applyLambda<T>(routine, output);
}

template <typename T>
static void clipByValue_(NDArray* input, double leftBound, double rightBound, NDArray* output) {
  clipWithBoundWords_<T>(input, clipBoundWordsFromDoubles<T>(leftBound, rightBound), output);
}

template <typename T>
static void clipByValueTensors_(NDArray* input, NDArray* leftBound, NDArray* rightBound, NDArray* output) {
  clipWithBoundWords_<T>(input, clipBoundWordsFromTensors<T>(leftBound, rightBound), output);
}

void clipByValue(LaunchContext* context, NDArray* input, double leftBound, double rightBound, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), clipByValue_, (input, leftBound, rightBound, output), SD_COMMON_TYPES);
}

void clipByValue(LaunchContext* context, NDArray* input, NDArray* leftBound, NDArray* rightBound, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), clipByValueTensors_, (input, leftBound, rightBound, output),
                        SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void clipByValue_,
                      (NDArray * input, double leftBound, double rightBound, NDArray* output);
                      , SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE( void clipByValueTensors_,
                      (NDArray * input, NDArray* leftBound, NDArray* rightBound, NDArray* output);
                      , SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
