/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author raver119@gmail.com, created on 29/10/17.
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_batchnorm)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/batchnorm.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(batchnorm, 3, 1, false, 1, 2) {
  auto input = INPUT_VARIABLE(0);
  auto mean = INPUT_VARIABLE(1);
  auto variance = INPUT_VARIABLE(2);
  NDArray* gamma = nullptr;
  NDArray* beta = nullptr;

  auto output = OUTPUT_VARIABLE(0);

  const bool applyScale = (bool)INT_ARG(0);
  const bool applyOffset = (bool)INT_ARG(1);
  const double epsilon = T_ARG(0);

  if (applyScale) gamma = INPUT_VARIABLE(3);
  if (applyOffset) beta = INPUT_VARIABLE(3 + (int)applyScale);

  const int numOfIntArgs = block.getIArguments()->size();
  const int inRank = input->rankOf();

  // get axes args to normalize input array over
  std::vector<sd::LongType> axes;
  if (numOfIntArgs > 2)
    for (int i = 2; i < numOfIntArgs; ++i) axes.push_back(INT_ARG(i));
  else
    axes.push_back(inRank - 1);  // default dimension to reduce along is last dimension

  const sd::LongType numOfAxes = axes.size();
  REQUIRE_TRUE(numOfAxes <= inRank, 0,
               "BATCHNORM op: too big number of input axes to normalize over, expected number should be less or equal "
               "to rank of input array, but got %i and %i correspondingly !",
               numOfAxes, inRank);

  // Parameters share either the single kept-axis vector shape or the full broadcast shape.
  // For input {2,3,4,5,6} and axis {3}, these are {5} and {1,1,1,5,1}; multiple axes keep unities.
  std::vector<sd::LongType> expShape;
  if (numOfAxes == 1 && mean->rankOf() != inRank)
    expShape.push_back(input->sizeAt(axes[0]));
  else {
    expShape = std::vector<sd::LongType>(inRank, 1);
    for (sd::LongType i = 0; i < numOfAxes; ++i) {
      const auto axis = axes[i] < 0 ? axes[i] + inRank : axes[i];
      expShape[axis] = input->sizeAt(axis);
    }
  }

  REQUIRE_TRUE(mean->isSameShape(expShape), 0,
               "BATCHNORM op: wrong shape of mean array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(mean).c_str());
  REQUIRE_TRUE(variance->isSameShape(expShape), 0,
               "BATCHNORM op: wrong shape of variance array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(variance).c_str());
  if (gamma)
    REQUIRE_TRUE(gamma->isSameShape(expShape), 0,
                 "BATCHNORM op: wrong shape of gamma array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(gamma).c_str());
  if (beta)
    REQUIRE_TRUE(beta->isSameShape(expShape), 0,
                 "BATCHNORM op: wrong shape of beta array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(beta).c_str());

  // types of all input arrays should be the same
  for (unsigned long i = 1; i < block.width(); ++i)
    REQUIRE_TRUE(INPUT_VARIABLE(0)->dataType() == INPUT_VARIABLE(i)->dataType(), 0,
                 "BATCHNORM op: types of all input arrays should be the same !");

  sd_debug("MKL-DNN is not used for batchnorm!\n", 0);

  // formula: output = gamma * ((input - mean) / sqrt(variance + epsilon)) + beta
  helpers::batchnorm(input, mean, variance, gamma, beta, output, axes, epsilon);



  return sd::Status::OK;
}

DECLARE_TYPES(batchnorm) {
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING); getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS})->setSameMode(true); }

DECLARE_SHAPE_FN(batchnorm) {
  auto inShapeInfo = inputShape->at(0);
  DataType outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(inShapeInfo));

  auto outShapeInfo = ShapeBuilders::copyShapeInfoAndType(
      inShapeInfo, outType, false, block.getWorkspace());  // output shape is identical to input shape

  auto result = CONSTANT(outShapeInfo);
  delete[] outShapeInfo;
  return SHAPELIST(result);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(batchnorm_bp, 4, 3, false, 1, 2) {
  NDArray* input = INPUT_VARIABLE(0);
  NDArray* mean = INPUT_VARIABLE(1);
  NDArray* variance = INPUT_VARIABLE(2);
  NDArray* gamma = nullptr;
  NDArray* beta = nullptr;
  NDArray* dLdO = INPUT_VARIABLE(block.width() - 1);  // next epsilon

  NDArray* dLdI = OUTPUT_VARIABLE(0);
  NDArray* dLdM = OUTPUT_VARIABLE(1);
  NDArray* dLdV = OUTPUT_VARIABLE(2);
  NDArray* dLdG = nullptr;
  NDArray* dLdB = nullptr;

  const bool applyScale = (bool)INT_ARG(0);
  const bool applyOffset = (bool)INT_ARG(1);
  // double, as forward batchnorm reads it: a DOUBLE input adds the exact epsilon
  const double epsilon = T_ARG(0);

  if (applyScale) {
    gamma = INPUT_VARIABLE(3);
    dLdG = OUTPUT_VARIABLE(3);
  }
  if (applyOffset) {
    beta = INPUT_VARIABLE(3 + (int)applyScale);
    dLdB = OUTPUT_VARIABLE(3 + (int)applyScale);
  }

  const int numOfIntArgs = block.getIArguments()->size();
  const int inRank = input->rankOf();

  // get axes args to normalize input array over
  std::vector<LongType> axes;
  if (numOfIntArgs > 2)
    for (int i = 2; i < numOfIntArgs; ++i) axes.push_back(INT_ARG(i));
  else
    axes.push_back(inRank - 1);  // default dimension to reduce along is last dimension

  const sd::LongType numOfAxes = axes.size();
  REQUIRE_TRUE(numOfAxes <= inRank, 0,
               "BATCHNORM_BP op: too big number of input axes to normalize over, expected number should be less or "
               "equal to rank of input array, but got %i and %i correspondingly !",
               numOfAxes, inRank);

  // Parameters share either the single kept-axis vector shape or the full broadcast shape.
  // For input {2,3,4,5,6} and axis {3}, these are {5} and {1,1,1,5,1}; multiple axes keep unities.
  std::vector<sd::LongType> expShape;
  if (numOfAxes == 1 && mean->rankOf() != inRank)
    expShape.push_back(input->sizeAt(axes[0]));
  else {
    expShape = std::vector<sd::LongType>(inRank, 1);
    for (sd::LongType i = 0; i < numOfAxes; ++i) {
      const auto axis = axes[i] < 0 ? axes[i] + inRank : axes[i];
      expShape[axis] = input->sizeAt(axis);
    }
  }

  REQUIRE_TRUE(mean->isSameShape(expShape), 0,
               "BATCHNORM_BP op: wrong shape of mean array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(mean).c_str());
  REQUIRE_TRUE(variance->isSameShape(expShape), 0,
               "BATCHNORM_BP op: wrong shape of variance array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(variance).c_str());
  if (gamma)
    REQUIRE_TRUE(gamma->isSameShape(expShape), 0,
                 "BATCHNORM_BP op: wrong shape of gamma array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(gamma).c_str());
  if (beta)
    REQUIRE_TRUE(beta->isSameShape(expShape), 0,
                 "BATCHNORM_BP op: wrong shape of beta array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(expShape).c_str(), ShapeUtils::shapeAsString(beta).c_str());

  REQUIRE_TRUE(input->isSameShape(dLdO), 0,
               "BATCHNORM_BP op: wrong shape of output gradients array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(input).c_str(), ShapeUtils::shapeAsString(dLdO).c_str());

  // types of all input arrays should be the same (except dLdO)
  for (unsigned long i = 1; i < block.width() - 2; ++i)
    REQUIRE_TRUE(INPUT_VARIABLE(0)->dataType() == INPUT_VARIABLE(i)->dataType(), 0,
                 "BATCHNORM_BP op: types of arrays (input, mean, variance, gamma, beta) should be the same !");

  // ***** calculations ***** //

  // notations:
  // f = g * (gamma * ((x - m) / (v + eps)^0.5) + beta) -> means dLdO * ff_output, g = dLdO
  // stdInv = 1 / (v + eps)^0.5
  // N - batch size (product of spatial dimensions)

  // derivatives:
  // dLdI = dfdx + dfdm*dmdx + dfdv*(dvdm*dmdx + dvdx)

  // dfdx =  gamma*stdInv*g;
  // dfdm = -gamma*stdInv*g_sum;
  // dmdx  = 1/N;
  // dvdx  = 2 *  (x - m) / N
  // dvdm  = -2 * [(x - m)]_sum / N
  // dfdv  = -0.5 * [g*(x - m)]_sum * stdInv^3, drop gamma here for calc convenience

  // finally:
  // dLdI = gamma * (  stdInv * (g - g_sum/N) + (2/N) * dfdv * (dvdm/2  + (x - m))  )

  // dLdG = (g * (x - m))_sum * stdInv
  // dLdB = g_sum

  // variance = input->varianceAlongDimension(variance::SummaryStatsVariance, false,


  const auto excludedAxes = ShapeUtils::evalDimsToExclude(inRank, axes.size(),axes.data());
  const bool keepUnitiesInShape = inRank == mean->rankOf();

  // inverse batch size 1/N, in double so a DOUBLE input keeps it exact; each scalar multiply below
  // casts it to the array's type once
  const double Ninv = static_cast<double>(shape::tadLength(input->shapeInfo(), (axes.data()), axes.size())) /
                      static_cast<double>(input->lengthOf());

  // input - mean
  // an array of its own: NDArray(NDArray*, bool, context) wraps input's buffer, so x - mean (and the terms added to it
  // below) were written into the input
  NDArray xMinusMean(input->shapeInfo(), false, block.launchContext());
  input->applyBroadcast(sd::broadcast::Subtract, &axes, mean, &xMinusMean);

  // stdInv = 1 / (variance + epsilon)^0.5
  NDArray* stdInv = (*variance) + epsilon;
  stdInv->applyTransform(transform::Reciprocal, stdInv);  // 1 / (variance + epsilon)
  stdInv->applyTransform(transform::Sqrt, stdInv);        // 1 / (variance + epsilon)^0.5

  // dvdm (use dLdM as storage for dvdm)
  xMinusMean.reduceAlongDimension(sd::reduce::Sum, dLdM, excludedAxes, keepUnitiesInShape);
  *dLdM *= -Ninv;

  // g_sum
  auto* gSum = dLdO->reduceAlongDimension(sd::reduce::Sum, excludedAxes, keepUnitiesInShape);

  // dLdB
  if (applyOffset) dLdB->assign(gSum);

  // stdInv * (g - g_sum/N) (use dLdI as storage for this expression)
  *gSum *= Ninv;
  dLdO->applyBroadcast(sd::broadcast::Subtract, &axes, gSum, dLdI);
  delete gSum;

  dLdI->applyBroadcast(sd::broadcast::Multiply, &axes, stdInv, dLdI);

  // dLdV <- [g*(x - m)]_sum
  auto* xMinusMeanTimesDLdO = xMinusMean * (*dLdO);
  xMinusMeanTimesDLdO->reduceAlongDimension(sd::reduce::Sum, dLdV, excludedAxes, keepUnitiesInShape);
  delete xMinusMeanTimesDLdO;

  // dLdG
  *dLdV *= (*stdInv);
  if (applyScale) dLdG->assign(dLdV);

  // (2 / N) * dfdv (use dLdV as storage for dfdv)
  // dLdV *= stdInv * stdInv becomes dLdV *= stdInv^2
  auto* stdInvSquared = (*stdInv) * (*stdInv);
  *dLdV *= (*stdInvSquared);
  delete stdInvSquared;
  *dLdV *= -Ninv;            // -0.5f * (2 / N);

  // dfdv * (dvdm  + (x - m)) (use xMinusMean as storage for this expression)
  xMinusMean.applyBroadcast(sd::broadcast::Add, &axes, dLdM, &xMinusMean);
  xMinusMean.applyBroadcast(sd::broadcast::Multiply, &axes, dLdV, &xMinusMean);

  // dLdI
  *dLdI += xMinusMean;
  if (applyScale) dLdI->applyBroadcast(sd::broadcast::Multiply, &axes, gamma, dLdI);

  *dLdM = 0;  // put zeros so far
  *dLdV = 0;  // put zeros so far

  delete stdInv;
  delete excludedAxes;
  return sd::Status::OK;
}

DECLARE_TYPES(batchnorm_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // Every gradient has one floating type (the shape function below). Each input is converted to it before the body
  // runs (ADR-0131), which is the one type the body requires of its inputs.
  getOpDescriptor()->setValueInputs({0, 1, 2, 3, 4, 5});
}

//////////////////////////////////////////////////////////////////////////

DECLARE_SHAPE_FN(batchnorm_bp) {
  sd::LongType * inShapeInfo = inputShape->at(0);
  sd::LongType * meanShapeInfo = inputShape->at(1);

  const bool applyScale = (bool)INT_ARG(0);
  const bool applyOffset = (bool)INT_ARG(1);

  // the input's own floating type; beside a non-floating input, the join of the floating statistics, scale, offset
  // and incoming gradient (DataTypeAdmission.h), so that none of them is narrowed
  std::vector<DataType> inputTypes;
  for (int i = 0; i < inputShape->size(); i++) inputTypes.push_back(ArrayOptions::dataType(inputShape->at(i)));
  const DataType outType = pickOutputDataType(*getOpDescriptor(), 0, ArrayOptions::dataType(inShapeInfo), inputTypes,
                                              *block.getBArguments());

  auto shapes = SHAPELIST();

  // dLdI shapeInfo
  shapes->push_back(ConstantShapeHelper::getInstance().createShapeInfo(outType, inShapeInfo));

  // dLdM shapeInfo
  shapes->push_back(ConstantShapeHelper::getInstance().createShapeInfo(outType, meanShapeInfo));

  // dLdV shapeInfo (same as dLdM)
  shapes->push_back(shapes->at(shapes->size() - 1));

  // dLdG shapeInfo (same as dLdM)
  if (applyScale) shapes->push_back(shapes->at(shapes->size() - 1));

  // dLdB shapeInfo (same as dLdM)
  if (applyOffset) shapes->push_back(shapes->at(shapes->size() - 1));

  return shapes;
}

}  // namespace ops
}  // namespace sd

#endif
