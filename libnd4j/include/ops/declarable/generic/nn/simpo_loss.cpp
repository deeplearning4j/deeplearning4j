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
// Simple Preference Optimization (SimPO) loss op (arXiv:2405.14734)
//
// Forward:
//   diff_i  = beta * (chosen_lp_i - rejected_lp_i - gamma)
//   loss    = mean_i(-log(sigmoid(diff_i)))
//
// Backward (d/dx[-log(sigmoid(x))] = sigmoid(-x) = 1 - sigmoid(x)):
//   d_chosen_i   =  grad * (1 - sigmoid(diff_i)) * beta / N
//   d_rejected_i = -grad * (1 - sigmoid(diff_i)) * beta / N
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_simpo_loss)

#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/simpo_loss.h>
#include <math/templatemath.h>
#include <system/openmp_pragmas.h>
#include <execution/Threads.h>

namespace sd {
namespace ops {

// ---------------------------------------------------------------------------
// Forward: simpo_loss
// ---------------------------------------------------------------------------
CUSTOM_OP_IMPL(simpo_loss, 2, 1, false, 2, 0) {
    auto chosenLP   = INPUT_VARIABLE(0);   // [batch]
    auto rejectedLP = INPUT_VARIABLE(1);   // [batch]
    auto output     = OUTPUT_VARIABLE(0);  // scalar

    const double beta  = T_ARG(0);
    const double gamma = T_ARG(1);

    const sd::LongType batchSize = chosenLP->lengthOf();
    // Every element i < batchSize of both is read below; simpo_loss_bp REQUIREs the same (helpers/*/simpo_loss.*).
    REQUIRE_TRUE(rejectedLP->lengthOf() == batchSize, 0,
                 "simpo_loss: chosenLP and rejectedLP must have the same length, got %lld and %lld",
                 static_cast<long long>(batchSize), static_cast<long long>(rejectedLP->lengthOf()));

    double lossSum = 0.0;

    auto partialLoss = PRAGMA_REDUCE_DOUBLE {
    double lossSum = 0.0;
    for (auto i = start; i < stop; i++) {
        double diff = beta * (chosenLP->e<double>(i) - rejectedLP->e<double>(i) - gamma);
        // -log(sigmoid(diff)) = log1p(exp(-diff))  (numerically stable via softplus)
        double val;
        if (diff >= 0.0) {
            val = sd::math::sd_log1p<double, double>(sd::math::sd_exp<double, double>(-diff));
        } else {
            val = -diff + sd::math::sd_log1p<double, double>(sd::math::sd_exp<double, double>(diff));
        }
        lossSum += val;
    }
    return lossSum;
    };
    lossSum = samediff::Threads::parallel_double(partialLoss, LAMBDA_SUMD, 0, batchSize);

    output->p(0, lossSum / static_cast<double>(batchSize));

    return sd::Status::OK;
}

DECLARE_TYPES(simpo_loss) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(simpo_loss) {
    // Output is a scalar
    auto outShape = ConstantShapeHelper::getInstance().scalarShapeInfo(
        ArrayOptions::dataType(inputShape->at(0)));
    return SHAPELIST(outShape);
}

// ---------------------------------------------------------------------------
// Backward: simpo_loss_bp
// ---------------------------------------------------------------------------
CUSTOM_OP_IMPL(simpo_loss_bp, 3, 2, false, 2, 0) {
    auto chosenLP   = INPUT_VARIABLE(0);   // [batch]
    auto rejectedLP = INPUT_VARIABLE(1);   // [batch]
    auto gradOut    = INPUT_VARIABLE(2);   // scalar upstream gradient
    auto dChosenLP  = OUTPUT_VARIABLE(0);  // [batch]
    auto dRejectedLP = OUTPUT_VARIABLE(1); // [batch]

    const double beta  = T_ARG(0);
    const double gamma = T_ARG(1);

    // Chain rule: mean reduces by 1/N, beta multiplies the inner gradient; computed in the PROMOTED type of the
    // three inputs (helpers/simpo_loss.h states the contract; cpu/ and cuda/ implement it).
    helpers::simpoLossBp(chosenLP, rejectedLP, gradOut, dChosenLP, dRejectedLP, beta, gamma, block.launchContext());

    return sd::Status::OK;
}

DECLARE_TYPES(simpo_loss_bp) {
  // Each gradient element is a same-position function of chosen_lp, rejected_lp and the broadcast gradient.
  getOpDescriptor()->addTraits(OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_BACKWARD);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(simpo_loss_bp) {
    // Outputs mirror the shapes of chosen_lp and rejected_lp inputs
    auto chosen   = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(inputShape->at(0)),
        shape::order(inputShape->at(0)),
        shape::rank(inputShape->at(0)),
        shape::shapeOf(inputShape->at(0)));
    auto rejected = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(inputShape->at(1)),
        shape::order(inputShape->at(1)),
        shape::rank(inputShape->at(1)),
        shape::shapeOf(inputShape->at(1)));
    return SHAPELIST(chosen, rejected);
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_simpo_loss)
