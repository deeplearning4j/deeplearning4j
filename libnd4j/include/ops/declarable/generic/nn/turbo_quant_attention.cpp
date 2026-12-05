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

#if NOT_EXCLUDED(OP_turbo_quant_attention)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/turbo_quant_attention.h>

namespace sd {
namespace ops {

// ──────────────────────────────────────────────────────────────────────────
// turbo_quant_attention
//
// Asymmetric attention with TurboQuant compressed keys.
//
// Input 0: Q              [B, H, Sq, D] query
// Input 1: K_mse          [B, H, Sk, D] MSE-reconstructed keys
// Input 2: QJL_signs      [B, H, Sk, D] sign bits (INT8)
// Input 3: residual_norms [B, H, Sk]    residual L2 norms
// Input 4: QJL_matrix     [D, D]        projection matrix
// Input 5: V              [B, H, Sk, D] dequantized values
// Input 6: attention_mask [B, 1, 1, Sk] or compatible
//
// IArgs: 0=numHeads, 1=headDim
// TArgs: 0=scale (0 = auto: 1/sqrt(headDim))
//
// Output 0: [B, H, Sq, D]
// ──────────────────────────────────────────────────────────────────────────
CUSTOM_OP_IMPL(turbo_quant_attention, 7, 1, false, 1, 2) {
  auto query          = INPUT_VARIABLE(0);
  auto kMse           = INPUT_VARIABLE(1);
  auto qjlSigns       = INPUT_VARIABLE(2);
  auto residualNorms  = INPUT_VARIABLE(3);
  auto qjlMatrix      = INPUT_VARIABLE(4);
  auto values         = INPUT_VARIABLE(5);
  auto attentionMask  = INPUT_VARIABLE(6);
  auto output         = OUTPUT_VARIABLE(0);

  int numHeads = INT_ARG(0);
  int headDim  = INT_ARG(1);
  double scale  = static_cast<double>(T_ARG(0));

  // Validate inputs
  REQUIRE_TRUE(query->rankOf() == 4, 0,
               "turbo_quant_attention: query must be rank 4, got %d", query->rankOf());
  REQUIRE_TRUE(kMse->rankOf() == 4, 0,
               "turbo_quant_attention: kMse must be rank 4, got %d", kMse->rankOf());
  REQUIRE_TRUE(qjlSigns->rankOf() == 4, 0,
               "turbo_quant_attention: qjlSigns must be rank 4, got %d", qjlSigns->rankOf());
  REQUIRE_TRUE(residualNorms->rankOf() == 3, 0,
               "turbo_quant_attention: residualNorms must be rank 3, got %d", residualNorms->rankOf());
  REQUIRE_TRUE(qjlMatrix->rankOf() == 2, 0,
               "turbo_quant_attention: qjlMatrix must be rank 2, got %d", qjlMatrix->rankOf());
  REQUIRE_TRUE(values->rankOf() == 4, 0,
               "turbo_quant_attention: values must be rank 4, got %d", values->rankOf());

  // The helpers walk every compressed-key operand with the query's batch / head / headDim extents and the
  // K_mse key length, so a smaller extent on any of them is read out of bounds.
  REQUIRE_TRUE(kMse->sizeAt(0) == query->sizeAt(0) && kMse->sizeAt(1) == query->sizeAt(1) &&
                   kMse->sizeAt(3) == query->sizeAt(3),
               0, "turbo_quant_attention: K_mse [B, H, Sk, D] must match the query batch, heads and headDim");
  REQUIRE_TRUE(qjlSigns->isSameShape(kMse), 0, "turbo_quant_attention: QJL_signs must have the K_mse shape [B, H, Sk, D]");
  REQUIRE_TRUE(values->isSameShape(kMse), 0, "turbo_quant_attention: V must have the K_mse shape [B, H, Sk, D]");
  REQUIRE_TRUE(residualNorms->sizeAt(0) == kMse->sizeAt(0) && residualNorms->sizeAt(1) == kMse->sizeAt(1) &&
                   residualNorms->sizeAt(2) == kMse->sizeAt(2),
               0, "turbo_quant_attention: residual_norms must be [B, H, Sk] of the K_mse extents");
  REQUIRE_TRUE(qjlMatrix->sizeAt(0) == query->sizeAt(3) && qjlMatrix->sizeAt(1) == query->sizeAt(3), 0,
               "turbo_quant_attention: QJL_matrix must be [D, D] with D = %lld, got [%lld, %lld]", query->sizeAt(3),
               qjlMatrix->sizeAt(0), qjlMatrix->sizeAt(1));

  // The attention mask is added to every score at [batch, head 0, query 0, key]: it is read as
  // [B|1, 1, 1, Sk|1] by both backends. An empty mask means none; any other rank or a head / query extent
  // above 1 used to be skipped silently or mis-indexed, leaving the scores unmasked or masked wrongly.
  if (attentionMask->lengthOf() > 0) {
    REQUIRE_TRUE(attentionMask->rankOf() == 4, 0,
                 "turbo_quant_attention: attention_mask must be rank 4 [B, 1, 1, Sk], got rank %d", attentionMask->rankOf());
    REQUIRE_TRUE(attentionMask->sizeAt(1) == 1 && attentionMask->sizeAt(2) == 1 &&
                     (attentionMask->sizeAt(0) == 1 || attentionMask->sizeAt(0) == query->sizeAt(0)) &&
                     (attentionMask->sizeAt(3) == 1 || attentionMask->sizeAt(3) == kMse->sizeAt(2)),
                 0,
                 "turbo_quant_attention: attention_mask must be [B|1, 1, 1, Sk|1] with B=%lld, Sk=%lld, got [%lld, %lld, %lld, %lld]",
                 query->sizeAt(0), kMse->sizeAt(2), attentionMask->sizeAt(0), attentionMask->sizeAt(1),
                 attentionMask->sizeAt(2), attentionMask->sizeAt(3));
  }

  helpers::TurboQuantAttentionConfig config;
  config.numHeads = numHeads;
  config.headDim  = headDim;
  config.scale    = scale;

  helpers::turboQuantAttentionForward(
      query, kMse, qjlSigns, residualNorms,
      qjlMatrix, values, attentionMask,
      output, config, block.launchContext());

  return sd::Status::OK;
}

DECLARE_TYPES(turbo_quant_attention) {
  getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})         // Q
      ->setAllowedInputTypes(1, {ALL_FLOATS})         // K_mse
      ->setAllowedInputTypes(2, {INT8})               // QJL_signs
      ->setAllowedInputTypes(3, {ALL_FLOATS})         // residual_norms
      ->setAllowedInputTypes(4, {ALL_FLOATS})         // QJL_matrix
      ->setAllowedInputTypes(5, {ALL_FLOATS})         // V
      ->setAllowedInputTypes(6, {ALL_FLOATS})         // attention_mask
      ->setAllowedOutputTypes(0, {ALL_FLOATS});
}

DECLARE_SHAPE_FN(turbo_quant_attention) {
  // Output shape = same as query: [B, H, Sq, D]
  auto queryShape = inputShape->at(0);
  auto rank = shape::rank(queryShape);
  std::vector<sd::LongType> outShape(rank);
  for (int i = 0; i < rank; i++) {
    outShape[i] = shape::sizeAt(queryShape, static_cast<sd::LongType>(i));
  }
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
      ArrayOptions::dataType(queryShape), shape::order(queryShape), outShape));
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_turbo_quant_attention)
