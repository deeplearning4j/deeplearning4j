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
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_feature_distillation_loss)
#include <ops/declarable/headers/loss.h>
#include <ops/declarable/helpers/feature_distillation_loss.h>
#include <helpers/ConstantShapeHelper.h>
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(feature_distillation_loss, 2, 1, false, 0, 0) {
  auto studentFeatures = INPUT_VARIABLE(0);  // [batch, d_student]
  auto teacherFeatures = INPUT_VARIABLE(1);  // [batch, d_teacher]
  NDArray* projectionWeight = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;  // optional [d_student, d_teacher]
  auto output = OUTPUT_VARIABLE(0);
  helpers::featureDistillationLoss(studentFeatures, teacherFeatures, projectionWeight,
                                    output, block.launchContext());
  return sd::Status::OK;
}
DECLARE_TYPES(feature_distillation_loss) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  // studentFeatures (0), teacherFeatures (1), and optional projectionWeight (2) are VALUE inputs:
  // ValueInputDtypeGuard widens integer/bool and mixed-float operands to their floating join before the
  // helper runs and stages a narrower floating output once.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL});
  getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 1, 2});
}
DECLARE_SHAPE_FN(feature_distillation_loss) {
  const DataType outType = DataTypeUtils::pickFloatingType(sd::ArrayOptions::dataType(inputShape->at(0)));
  return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(outType));
}
//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(feature_distillation_loss_grad, 2, 2, false, 0, 0) {
  auto studentFeatures = INPUT_VARIABLE(0);
  auto teacherFeatures = INPUT_VARIABLE(1);
  NDArray* projectionWeight = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto dLdStudent = OUTPUT_VARIABLE(0);
  auto dLdTeacher = OUTPUT_VARIABLE(1);
  NDArray* dLdProjection = block.outputWidth() > 2 ? OUTPUT_VARIABLE(2) : nullptr;
  helpers::featureDistillationLossBp(studentFeatures, teacherFeatures, projectionWeight,
                                       dLdStudent, dLdTeacher, dLdProjection,
                                       block.launchContext());
  return sd::Status::OK;
}
DECLARE_TYPES(feature_distillation_loss_grad) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  // studentFeatures (0), teacherFeatures (1), and optional projectionWeight (2) are VALUE inputs.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL});
  getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 1, 2});
}
DECLARE_SHAPE_FN(feature_distillation_loss_grad) {
  auto gradientShapeOf = [](LongType* inShape) {
    const DataType inType = sd::ArrayOptions::dataType(inShape);
    const DataType outType = DataTypeUtils::pickFloatingType(inType);
    return outType == inType ? CONSTANT(inShape)
                             : ConstantShapeHelper::getInstance().castToDataType(inShape, outType);
  };
  auto shapes = SHAPELIST(gradientShapeOf(inputShape->at(0)), gradientShapeOf(inputShape->at(1)));
  if (inputShape->size() > 2) {
    shapes->push_back(gradientShapeOf(inputShape->at(2)));
  }
  return shapes;
}
}  // namespace ops
}  // namespace sd
#endif
