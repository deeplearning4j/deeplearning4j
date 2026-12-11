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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 29.08.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_sparse_softmax_cross_entropy_loss_with_logits)

#include <cmath>
#include <math/templatemath.h>
#include <ops/declarable/headers/loss.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/one_hot.h>
#include <ops/declarable/generic/helpers/ScatterHelper.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(sparse_softmax_cross_entropy_loss_with_logits, 2, 1, false, 0, 0) {
  auto labels = INPUT_VARIABLE(0);
  auto logits = INPUT_VARIABLE(1);

  auto output = OUTPUT_VARIABLE(0);

  const int labelsRank = labels->rankOf();
  const int logitsRank = logits->rankOf();

  // input validation
  REQUIRE_TRUE(labelsRank == logitsRank - 1, 0,
               "SPARSE_SOFTMAX_CROSS_ENTROPY_LOSS_WITH_LOGITS OP: input arrays should satisfy relation (labels_rank = "
               "logits_rank - 1), but got labels_rank = %i and logits_rank = %i instead !",
               labelsRank, logitsRank);

  auto* labelsShapePtr = labels->getShapeAsVector();
  std::vector<LongType> labelsShape = *labelsShapePtr;
  delete labelsShapePtr;
  auto* logitsShapePtr = logits->getShapeAsVector();
  std::vector<LongType> logitsShape = *logitsShapePtr;
  delete logitsShapePtr;
  logitsShape.pop_back();
  bool equalSoft = logitsShape == labelsShape;

  REQUIRE_TRUE(
      equalSoft, 0,
      "SPARSE_SOFTMAX_CROSS_ENTROPY_LOSS_WITH_LOGITS OP: wrong shape of labels array, its shape should be the same as "
      "logits shape with last dimension excluded, however got labels_shape = %s and logits_shape = %s instead !",
      ShapeUtils::shapeAsString(labelsShape).c_str(), ShapeUtils::shapeAsString(logitsShape).c_str());

  // Device-resident sparse softmax cross-entropy: works on any rank >= 1 and is CUDA-graph capturable.
  // loss = -sum_c (log_softmax(logits)_c * one_hot(labels)_c)
  auto* ctx = block.launchContext();
  const LongType numClasses = logits->sizeAt(logitsRank - 1);
  std::vector<LongType> fullLogitsShape(logits->shapeOf(), logits->shapeOf() + logitsRank);

  NDArray logProbs(logits->ordering(), fullLogitsShape, logits->dataType(), ctx);
  helpers::logSoftmax(ctx, logits, &logProbs, logitsRank - 1);

  NDArray oneHot(logits->ordering(), fullLogitsShape, logits->dataType(), ctx);
  helpers::onehot(ctx, labels, &oneHot, logitsRank - 1, numClasses, 1.0, 0.0);

  NDArray masked(logits->ordering(), fullLogitsShape, logits->dataType(), ctx);
  logProbs.applyPairwiseTransform(pairwise::Multiply, &oneHot, &masked);

  std::vector<LongType> reduceAxis = {logitsRank - 1};
  masked.reduceAlongDimension(reduce::Sum, output, &reduceAxis, false);
  output->applyTransform(transform::Neg, output);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(sparse_softmax_cross_entropy_loss_with_logits) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS});
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(sparse_softmax_cross_entropy_loss_with_logits) {
  auto labelsShapeInfo = inputShape->at(0);
  auto logitsShapeInfo = inputShape->at(1);

  REQUIRE_TRUE(labelsShapeInfo[0] == logitsShapeInfo[0] - 1, 0,
               "SPARSE_SOFTMAX_CROSS_ENTROPY_LOSS_WITH_LOGITS OP: input arrays should satisfy relation (labels_rank = "
               "logits_rank - 1), but got labels_rank = %i and logits_rank = %i instead !",
               labelsShapeInfo[0], logitsShapeInfo[0]);

  bool equalSoft = true;
  for (int i = 1; i < labelsShapeInfo[0]; ++i)
    if (labelsShapeInfo[i] != logitsShapeInfo[i]) {
      equalSoft = false;
      break;
    }

  REQUIRE_TRUE(
      equalSoft, 0,
      "SPARSE_SOFTMAX_CROSS_ENTROPY_LOSS_WITH_LOGITS OP: wrong shape of labels array, its shape should be the same as "
      "logits shape with last dimension excluded, however got labels_shape = %s and logits_shape = %s instead !",
      ShapeUtils::shapeAsString(labelsShapeInfo).c_str(), ShapeUtils::shapeAsString(logitsShapeInfo).c_str());

  auto outShapeInfo =
      ShapeBuilders::copyShapeInfoAndType(labelsShapeInfo, logitsShapeInfo, false, block.getWorkspace());
  auto result = CONSTANT(outShapeInfo);
  delete[] outShapeInfo;
  return SHAPELIST(result);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(sparse_softmax_cross_entropy_loss_with_logits_grad, 2, 1, false, 0, 0) {
  auto labels = INPUT_VARIABLE(0);
  auto logits = INPUT_VARIABLE(1);

  auto dLdp = OUTPUT_VARIABLE(0);  // dL/dlogits

  const int labelsRank = labels->rankOf();
  const int logitsRank = logits->rankOf();

  // input validation
  REQUIRE_TRUE(labelsRank == logitsRank - 1, 0,
               "SPARSE_SOFTMAX_CROSS_ENTROPY_LOSS_WITH_LOGITS_GRAD OP: input arrays should satisfy relation "
               "(labels_rank = logits_rank - 1), but got labels_rank = %i and logits_rank = %i instead !",
               labelsRank, logitsRank);

  auto* labelsShapePtr = labels->getShapeAsVector();
  std::vector<LongType> labelsShape = *labelsShapePtr;
  delete labelsShapePtr;
  auto* logitsShapePtr = logits->getShapeAsVector();
  std::vector<LongType> logitsShape = *logitsShapePtr;
  delete logitsShapePtr;
  logitsShape.pop_back();
  bool equalSoft = logitsShape == labelsShape;

  REQUIRE_TRUE(equalSoft, 0,
               "SPARSE_SOFTMAX_CROSS_ENTROPY_LOSS_WITH_LOGITS_GRAD OP: wrong shape of labels array, its shape should "
               "be the same as logits shape with last dimension excluded, however got labels_shape = %s and "
               "logits_shape = %s instead !",
               ShapeUtils::shapeAsString(labelsShape).c_str(), ShapeUtils::shapeAsString(logitsShape).c_str());

  // Device-resident dEdp = softmax(logits) - one_hot(labels): works on any rank >= 1 and is CUDA-graph capturable.
  auto* ctx = block.launchContext();
  const LongType numClassesGrad = logits->sizeAt(logitsRank - 1);
  std::vector<LongType> fullLogitsShape(logits->shapeOf(), logits->shapeOf() + logitsRank);

  helpers::softmax(ctx, logits, dLdp, logitsRank - 1);

  NDArray oneHot(logits->ordering(), fullLogitsShape, logits->dataType(), ctx);
  helpers::onehot(ctx, labels, &oneHot, logitsRank - 1, numClassesGrad, 1.0, 0.0);

  dLdp->applyPairwiseTransform(pairwise::Subtract, &oneHot, dLdp);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(sparse_softmax_cross_entropy_loss_with_logits_grad) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS});
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(sparse_softmax_cross_entropy_loss_with_logits_grad) {
  auto labelsShapeInfo = inputShape->at(0);
  auto logitsShapeInfo = inputShape->at(1);

  REQUIRE_TRUE(labelsShapeInfo[0] == logitsShapeInfo[0] - 1, 0,
               "SPARSE_SOFTMAX_CROSS_ENTROPY_LOSS_WITH_LOGITS_GRAD OP: input arrays should satisfy relation "
               "(labels_rank = logits_rank - 1), but got labels_rank = %i and logits_rank = %i instead !",
               labelsShapeInfo[0], logitsShapeInfo[0]);

  bool equalSoft = true;
  for (int i = 1; i < labelsShapeInfo[0]; ++i)
    if (labelsShapeInfo[i] != logitsShapeInfo[i]) {
      equalSoft = false;
      break;
    }

  REQUIRE_TRUE(equalSoft, 0,
               "SPARSE_SOFTMAX_CROSS_ENTROPY_LOSS_WITH_LOGITS_GRAD OP: wrong shape of labels array, its shape should "
               "be the same as logits shape with last dimension excluded, however got labels_shape = %s and "
               "logits_shape = %s instead !",
               ShapeUtils::shapeAsString(labelsShapeInfo).c_str(), ShapeUtils::shapeAsString(logitsShapeInfo).c_str());

  DataType outType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(logitsShapeInfo));

  LongType *dLdpShapeInfo =
      ShapeBuilders::copyShapeInfoAndType(logitsShapeInfo, outType, false, block.getWorkspace());
  auto result = CONSTANT(dLdpShapeInfo);
  delete[] dLdpShapeInfo;
  return SHAPELIST(result);
}

}  // namespace ops
}  // namespace sd

#endif
