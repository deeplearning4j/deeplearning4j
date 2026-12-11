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
#if NOT_EXCLUDED(OP_distillation_kl_loss)
#include <ops/declarable/headers/loss.h>
#include <ops/declarable/helpers/distillation_kl_loss.h>
#include <helpers/ConstantShapeHelper.h>
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(distillation_kl_loss, 2, 1, false, 0, 0) {
  auto studentLogits = INPUT_VARIABLE(0);  // [batch, classes]
  auto teacherLogits = INPUT_VARIABLE(1);  // [batch, classes]
  NDArray* hardLabels = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;  // optional [batch]
  auto output = OUTPUT_VARIABLE(0);
  double temperature = block.getTArguments()->size() > 0 ? T_ARG(0) : 4.0;
  double alpha = block.getTArguments()->size() > 1 ? T_ARG(1) : 0.5;
  // Validate here, before any helper runs: the CPU helper reads operands with e<>() inside parallel
  // regions, where an out-of-range read would terminate the process instead of raising an error.
  const int rank = studentLogits->rankOf();
  REQUIRE_TRUE(rank == 2 || rank == 3, 0,
               "DISTILLATION_KL_LOSS OP: student logits must be rank 2 [N, V] or rank 3 [B, S, V], got rank %i", rank);
  REQUIRE_TRUE(studentLogits->sizeAt(rank - 1) > 0, 0, "DISTILLATION_KL_LOSS OP: class dimension must be > 0");
  REQUIRE_TRUE(teacherLogits->lengthOf() == studentLogits->lengthOf(), 0,
               "DISTILLATION_KL_LOSS OP: teacher logits length %lld must equal student logits length %lld",
               (long long)teacherLogits->lengthOf(), (long long)studentLogits->lengthOf());
  const sd::LongType rows = studentLogits->lengthOf() / studentLogits->sizeAt(rank - 1);
  REQUIRE_TRUE(rows > 0, 0, "DISTILLATION_KL_LOSS OP: row count must be > 0, got %lld", (long long)rows);
  REQUIRE_TRUE(hardLabels == nullptr || alpha >= 1.0 || hardLabels->lengthOf() >= rows, 0,
               "DISTILLATION_KL_LOSS OP: hard labels hold %lld entries but the logits have %lld rows "
               "(rank-3 logits [B, S, V] need [B, S] labels)",
               (long long)(hardLabels != nullptr ? hardLabels->lengthOf() : 0), (long long)rows);
  helpers::distillationKLLoss(studentLogits, teacherLogits, hardLabels, output,
                               temperature, alpha, block.launchContext());
  return sd::Status::OK;
}
DECLARE_TYPES(distillation_kl_loss) {
  // Hard labels are class indices: integer or float storage (truncated toward zero, valid in [0, V)).
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS});
}
DECLARE_SHAPE_FN(distillation_kl_loss) {
  return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(
      sd::ArrayOptions::dataType(inputShape->at(0))));
}
//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(distillation_kl_loss_grad, 2, 2, false, 0, 0) {
  auto studentLogits = INPUT_VARIABLE(0);
  auto teacherLogits = INPUT_VARIABLE(1);
  NDArray* hardLabels = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
  auto dLdStudent = OUTPUT_VARIABLE(0);
  auto dLdTeacher = OUTPUT_VARIABLE(1);
  double temperature = block.getTArguments()->size() > 0 ? T_ARG(0) : 4.0;
  double alpha = block.getTArguments()->size() > 1 ? T_ARG(1) : 0.5;
  // Same pre-helper validation as the forward op (see there), plus the gradient output lengths.
  const int rank = studentLogits->rankOf();
  REQUIRE_TRUE(rank == 2 || rank == 3, 0,
               "DISTILLATION_KL_LOSS_GRAD OP: student logits must be rank 2 [N, V] or rank 3 [B, S, V], got rank %i",
               rank);
  REQUIRE_TRUE(studentLogits->sizeAt(rank - 1) > 0, 0, "DISTILLATION_KL_LOSS_GRAD OP: class dimension must be > 0");
  REQUIRE_TRUE(teacherLogits->lengthOf() == studentLogits->lengthOf(), 0,
               "DISTILLATION_KL_LOSS_GRAD OP: teacher logits length %lld must equal student logits length %lld",
               (long long)teacherLogits->lengthOf(), (long long)studentLogits->lengthOf());
  REQUIRE_TRUE(dLdStudent->lengthOf() == studentLogits->lengthOf() &&
                   dLdTeacher->lengthOf() == studentLogits->lengthOf(),
               0, "DISTILLATION_KL_LOSS_GRAD OP: gradient outputs must have the logits length %lld",
               (long long)studentLogits->lengthOf());
  const sd::LongType rows = studentLogits->lengthOf() / studentLogits->sizeAt(rank - 1);
  REQUIRE_TRUE(rows > 0, 0, "DISTILLATION_KL_LOSS_GRAD OP: row count must be > 0, got %lld", (long long)rows);
  REQUIRE_TRUE(hardLabels == nullptr || alpha >= 1.0 || hardLabels->lengthOf() >= rows, 0,
               "DISTILLATION_KL_LOSS_GRAD OP: hard labels hold %lld entries but the logits have %lld rows "
               "(rank-3 logits [B, S, V] need [B, S] labels)",
               (long long)(hardLabels != nullptr ? hardLabels->lengthOf() : 0), (long long)rows);
  helpers::distillationKLLossBp(studentLogits, teacherLogits, hardLabels,
                                  dLdStudent, dLdTeacher, temperature, alpha,
                                  block.launchContext());
  return sd::Status::OK;
}
DECLARE_TYPES(distillation_kl_loss_grad) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS});
}
DECLARE_SHAPE_FN(distillation_kl_loss_grad) {
  return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)));
}
}  // namespace ops
}  // namespace sd
#endif
