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
// @author Adam Gibson
//
// gated_delta_rule - Gated Delta Network recurrent state update
//
// Implements the gated delta rule from arXiv:2412.06464 (ICLR 2025, NVIDIA Research):
//   S_t = exp(g_t) * S_{t-1} + beta_t * k_t (x) (v_t - exp(g_t) * S_{t-1}^T * k_t)
//   output_t = S_t^T * q_t
//
// State shape: [batch, heads, d_k, d_v]
//

#include <system/op_boilerplate.h>
#include <system/common.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/gated_delta_rule.h>

#if NOT_EXCLUDED(OP_gated_delta_rule)

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(gated_delta_rule, 5, 2, false, 0, 0) {
    auto Q = INPUT_VARIABLE(0);        // [B, L, H, D_k]
    auto K = INPUT_VARIABLE(1);        // [B, L, H, D_k]
    auto V = INPUT_VARIABLE(2);        // [B, L, H, D_v]
    auto beta = INPUT_VARIABLE(3);     // [B, L, H]
    auto gate = INPUT_VARIABLE(4);     // [B, L, H]

    auto output = OUTPUT_VARIABLE(0);     // [B, L, H, D_v]
    auto stateOut = OUTPUT_VARIABLE(1);   // [B, H, D_k, D_v]

    NDArray* stateIn = nullptr;
    NDArray* actualLen = nullptr;
    // iArg0 == 1: commitFlag (INT32 scalar) precedes any fused raw-gate parameter tensors.
    // iArg1 == 1: fused raw gates with trailing (dtBias [H], ssmA [H]);
    // iArg1 == 2: fused raw gates with trailing (ssmA [H]) and zero dtBias.
    const int fuseRawGateMode = block.numI() > 1 ? static_cast<int>(INT_ARG(1)) : 0;
    REQUIRE_TRUE(fuseRawGateMode >= 0 && fuseRawGateMode <= 2, 0,
                 "gated_delta_rule: invalid fuseRawGateMode iArg1=%d (expected 0, 1, or 2)", fuseRawGateMode);
    const int gateParamCount = (fuseRawGateMode == 1) ? 2 : (fuseRawGateMode == 2 ? 1 : 0);
    const int baseWidth = static_cast<int>(block.width()) - gateParamCount;
    REQUIRE_TRUE(baseWidth >= 5, 0,
                 "gated_delta_rule: insufficient inputs for fuseRawGateMode=%d", fuseRawGateMode);
    NDArray* dtBias = (fuseRawGateMode == 1) ? INPUT_VARIABLE(baseWidth) : nullptr;
    NDArray* ssmA = (fuseRawGateMode == 1) ? INPUT_VARIABLE(baseWidth + 1)
                                           : (fuseRawGateMode == 2 ? INPUT_VARIABLE(baseWidth) : nullptr);
    const bool hasCommitFlag = block.numI() > 0 && INT_ARG(0) == 1;
    const int stateInputsEnd = hasCommitFlag ? baseWidth - 1 : baseWidth;
    NDArray* commitFlag = hasCommitFlag ? INPUT_VARIABLE(baseWidth - 1) : nullptr;
    for (int i = 5; i < stateInputsEnd; ++i) {
        auto input = INPUT_VARIABLE(i);
        if (input->rankOf() == 0) {
            REQUIRE_TRUE(actualLen == nullptr, 0,
                         "gated_delta_rule: multiple scalar actualLen inputs are not allowed");
            actualLen = input;
        } else {
            REQUIRE_TRUE(stateIn == nullptr, 0,
                         "gated_delta_rule: multiple recurrent state inputs are not allowed");
            stateIn = input;
        }
    }
    REQUIRE_TRUE(actualLen == nullptr || actualLen->dataType() == DataType::INT64, 0,
                 "gated_delta_rule: actualLen input must be INT64 scalar");
    const auto dataType = Q->dataType();
    REQUIRE_TRUE(K->dataType() == dataType && V->dataType() == dataType &&
                     beta->dataType() == dataType && gate->dataType() == dataType,
                 0, "gated_delta_rule: Q, K, V, beta, and gate must have the same floating dtype");
    REQUIRE_TRUE(stateIn == nullptr || stateIn->dataType() == dataType, 0,
                 "gated_delta_rule: stateIn dtype must match Q dtype");
    REQUIRE_TRUE(dtBias == nullptr || (dtBias->rankOf() == 1 && dtBias->sizeAt(0) == V->sizeAt(2) &&
                                       dtBias->dataType() == dataType), 0,
                 "gated_delta_rule: dtBias must be 1D [H_v] matching Q dtype");
    REQUIRE_TRUE(ssmA == nullptr || (ssmA->rankOf() == 1 && ssmA->sizeAt(0) == V->sizeAt(2) &&
                                     ssmA->dataType() == dataType), 0,
                 "gated_delta_rule: ssmA must be 1D [H_v] matching Q dtype");
    REQUIRE_TRUE(commitFlag == nullptr || (stateIn != nullptr && commitFlag->rankOf() == 0 &&
                                           commitFlag->dataType() == DataType::INT32), 0,
                 "gated_delta_rule: the in-place commit flag must be an INT32 scalar and requires stateIn");
    // Q and K may carry fewer heads than V: each Q/K head is shared by
    // H_v / H_qk consecutive value heads (grouped heads, as repeat_interleave).
    REQUIRE_TRUE(Q->rankOf() == 4 && V->rankOf() == 4 && K->isSameShape(Q) &&
                     V->sizeAt(0) == Q->sizeAt(0) && V->sizeAt(1) == Q->sizeAt(1) &&
                     Q->sizeAt(2) > 0 && V->sizeAt(2) % Q->sizeAt(2) == 0, 0,
                 "gated_delta_rule: K must match Q [B,L,H_qk,D_k] and V [B,L,H_v,D_v] needs H_v % H_qk == 0");
    REQUIRE_TRUE(beta->rankOf() == 3 && gate->rankOf() == 3 &&
                     beta->sizeAt(2) == V->sizeAt(2) && gate->sizeAt(2) == V->sizeAt(2), 0,
                 "gated_delta_rule: beta and gate must be [B,L,H_v]");
    REQUIRE_TRUE(stateIn == nullptr ||
                     (stateIn->rankOf() == 4 &&
                      stateIn->sizeAt(0) == Q->sizeAt(0) &&
                      stateIn->sizeAt(1) == V->sizeAt(2) &&
                      stateIn->sizeAt(2) == Q->sizeAt(3) &&
                      stateIn->sizeAt(3) == V->sizeAt(3)), 0,
                 "gated_delta_rule: stateIn must have shape [B,H,D_k,D_v] = [%lld,%lld,%lld,%lld], got %s",
                 (long long)Q->sizeAt(0), (long long)V->sizeAt(2), (long long)Q->sizeAt(3),
                 (long long)V->sizeAt(3),
                 stateIn == nullptr ? "null" : ShapeUtils::shapeAsString(stateIn).c_str());

    const bool fuseQkNorm = block.numI() > 2 && INT_ARG(2) == 1;
    double qkNormEps = -1.0;
    double qNormScale = 1.0;
    double kNormScale = 1.0;
    if (fuseQkNorm) {
        REQUIRE_TRUE(block.numT() >= 3 && T_ARG(0) >= 0.0, 0,
                     "gated_delta_rule: fuseQkNorm requires tArgs [eps>=0, qScale, kScale]");
        qkNormEps = T_ARG(0);
        qNormScale = T_ARG(1);
        kNormScale = T_ARG(2);
    }

    helpers::gatedDeltaRule(block.launchContext(), Q, K, V, beta, gate, stateIn, actualLen,
                            output, stateOut, commitFlag, dtBias, ssmA,
                            qkNormEps, qNormScale, kNormScale);

    return sd::Status::OK;
}

DECLARE_TYPES(gated_delta_rule) {
    // Graph-capture safe: the sequential CUDA path (decode, and any call with
    // actualLen) keeps the recurrent state in shared memory and allocates
    // nothing; the chunked prefill's scratch comes from CudaMemoryPool, which
    // serves captured allocations from the capture workspace (stable per graph,
    // never recycled). Excluding the op from capture (OP_TRAIT_EXTERNAL_WORKSPACE,
    // when the sequential path used pool scratch) kept every gap touching its
    // buffers live between islands.
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    // With the commit flag input (iArg 0 == 1) the op may write its recurrent state
    // input (index 5) in place. The flag follows stateIn and an optional actualLen,
    // so it is input 6 or 7; each group is active only when that input exists and
    // is INT32 (actualLen is INT64).
    getOpDescriptor()->addInputWrites({5}, {{5, 4}, {6, 0}}, 6, DataType::INT32);
    getOpDescriptor()->addInputWrites({5}, {{5, 4}, {7, 0}}, 7, DataType::INT32);
    getOpDescriptor()->setInputWritesArgumentGate(0, 1);
    // The commit writes the caller's own recurrent state buffer (caller-owned state, like the
    // attention KV caches): plans pass it through instead of staging a copy the commit would be
    // stranded in. The flag follows stateIn, so the commit form has at least 7 inputs;
    // writesCallerOwnedAttentionState applies the argument gate (iArg 0 == 1).
    getOpDescriptor()->addCallerOwnedStateWrite(7, {5});
    // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helpers select no FP8 type. A committed FP8
    // stateIn rounds back into the caller's buffer through the same guard (Fp8LegalizationGuard's written inputs).
    getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})
        ->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(gated_delta_rule) {
    auto qShape = inputShape->at(0);  // [B, L, H_qk, D_k]
    auto vShape = inputShape->at(2);  // [B, L, H, D_v]

    auto B = shape::sizeAt(qShape, 0);
    auto L = shape::sizeAt(qShape, 1);
    auto H = shape::sizeAt(vShape, 2);  // value heads; Q/K heads may be grouped
    auto D_k = shape::sizeAt(qShape, 3);
    auto D_v = shape::sizeAt(vShape, 3);

    auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(qShape), 'c', {B, L, H, D_v});

    auto stateShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(qShape), 'c', {B, H, D_k, D_v});

    return SHAPELIST(outputShape, stateShape);
}

}  // namespace ops
}  // namespace sd

#endif

#if NOT_EXCLUDED(OP_gated_delta_rule_with_prefix)

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(gated_delta_rule_with_prefix, 5, 3, false, 0, 0) {
    auto Q = INPUT_VARIABLE(0);        // [B, L, H, D_k]
    auto K = INPUT_VARIABLE(1);        // [B, L, H, D_k]
    auto V = INPUT_VARIABLE(2);        // [B, L, H, D_v]
    auto beta = INPUT_VARIABLE(3);     // [B, L, H]
    auto gate = INPUT_VARIABLE(4);     // [B, L, H]

    auto output = OUTPUT_VARIABLE(0);     // [B, L, H, D_v]
    auto stateOut = OUTPUT_VARIABLE(1);   // [B, H, D_k, D_v]
    auto prefixOut = OUTPUT_VARIABLE(2);  // [W, B, H, D_k, D_v] time-leading C-order
    if (kernelspec::elidedOutputPlaceholder(prefixOut)) {
        prefixOut = nullptr;
    }

    NDArray* stateIn = nullptr;
    NDArray* actualLen = nullptr;
    // iArg0 == 1: commitFlag (INT32 scalar) precedes any fused raw-gate parameter tensors.
    // iArg1 == 1: fused raw gates with trailing (dtBias [H], ssmA [H]);
    // iArg1 == 2: fused raw gates with trailing (ssmA [H]) and zero dtBias.
    const int fuseRawGateMode = block.numI() > 1 ? static_cast<int>(INT_ARG(1)) : 0;
    REQUIRE_TRUE(fuseRawGateMode >= 0 && fuseRawGateMode <= 2, 0,
                 "gated_delta_rule_with_prefix: invalid fuseRawGateMode iArg1=%d (expected 0, 1, or 2)",
                 fuseRawGateMode);
    const int gateParamCount = (fuseRawGateMode == 1) ? 2 : (fuseRawGateMode == 2 ? 1 : 0);
    const int baseWidth = static_cast<int>(block.width()) - gateParamCount;
    REQUIRE_TRUE(baseWidth >= 6, 0,
                 "gated_delta_rule_with_prefix: insufficient inputs for fuseRawGateMode=%d", fuseRawGateMode);
    NDArray* dtBias = (fuseRawGateMode == 1) ? INPUT_VARIABLE(baseWidth) : nullptr;
    NDArray* ssmA = (fuseRawGateMode == 1) ? INPUT_VARIABLE(baseWidth + 1)
                                           : (fuseRawGateMode == 2 ? INPUT_VARIABLE(baseWidth) : nullptr);
    const bool hasCommitFlag = block.numI() > 0 && INT_ARG(0) == 1;
    const int stateInputsEnd = hasCommitFlag ? baseWidth - 1 : baseWidth;
    NDArray* commitFlag = hasCommitFlag ? INPUT_VARIABLE(baseWidth - 1) : nullptr;
    for (int i = 5; i < stateInputsEnd; ++i) {
        auto input = INPUT_VARIABLE(i);
        if (input->rankOf() == 0) {
            REQUIRE_TRUE(actualLen == nullptr, 0,
                         "gated_delta_rule_with_prefix: multiple scalar actualLen inputs are not allowed");
            actualLen = input;
        } else {
            REQUIRE_TRUE(stateIn == nullptr, 0,
                         "gated_delta_rule_with_prefix: multiple recurrent state inputs are not allowed");
            stateIn = input;
        }
    }
    // Prefix capture rides the sequential path; actualLen must be present and INT64.
    REQUIRE_TRUE(actualLen != nullptr, 0,
                 "gated_delta_rule_with_prefix: an INT64 actualLen scalar input is required");
    REQUIRE_TRUE(actualLen->dataType() == DataType::INT64, 0,
                 "gated_delta_rule_with_prefix: actualLen input must be INT64 scalar");
    const auto dataType = Q->dataType();
    REQUIRE_TRUE(K->dataType() == dataType && V->dataType() == dataType &&
                     beta->dataType() == dataType && gate->dataType() == dataType,
                 0, "gated_delta_rule_with_prefix: Q, K, V, beta, and gate must have the same floating dtype");
    REQUIRE_TRUE(stateIn == nullptr || stateIn->dataType() == dataType, 0,
                 "gated_delta_rule_with_prefix: stateIn dtype must match Q dtype");
    REQUIRE_TRUE(dtBias == nullptr || (dtBias->rankOf() == 1 && dtBias->sizeAt(0) == V->sizeAt(2) &&
                                       dtBias->dataType() == dataType), 0,
                 "gated_delta_rule_with_prefix: dtBias must be 1D [H_v] matching Q dtype");
    REQUIRE_TRUE(ssmA == nullptr || (ssmA->rankOf() == 1 && ssmA->sizeAt(0) == V->sizeAt(2) &&
                                     ssmA->dataType() == dataType), 0,
                 "gated_delta_rule_with_prefix: ssmA must be 1D [H_v] matching Q dtype");
    REQUIRE_TRUE(commitFlag == nullptr || (stateIn != nullptr && commitFlag->rankOf() == 0 &&
                                           commitFlag->dataType() == DataType::INT32), 0,
                 "gated_delta_rule_with_prefix: the in-place commit flag must be an INT32 scalar and requires stateIn");
    // Q and K may carry fewer heads than V: each Q/K head is shared by
    // H_v / H_qk consecutive value heads (grouped heads, as repeat_interleave).
    REQUIRE_TRUE(Q->rankOf() == 4 && V->rankOf() == 4 && K->isSameShape(Q) &&
                     V->sizeAt(0) == Q->sizeAt(0) && V->sizeAt(1) == Q->sizeAt(1) &&
                     Q->sizeAt(2) > 0 && V->sizeAt(2) % Q->sizeAt(2) == 0, 0,
                 "gated_delta_rule_with_prefix: K must match Q [B,L,H_qk,D_k] and V [B,L,H_v,D_v] needs H_v % H_qk == 0");
    REQUIRE_TRUE(beta->rankOf() == 3 && gate->rankOf() == 3 &&
                     beta->sizeAt(2) == V->sizeAt(2) && gate->sizeAt(2) == V->sizeAt(2), 0,
                 "gated_delta_rule_with_prefix: beta and gate must be [B,L,H_v]");
    REQUIRE_TRUE(stateIn == nullptr ||
                     (stateIn->rankOf() == 4 &&
                      stateIn->sizeAt(0) == Q->sizeAt(0) &&
                      stateIn->sizeAt(1) == V->sizeAt(2) &&
                      stateIn->sizeAt(2) == Q->sizeAt(3) &&
                      stateIn->sizeAt(3) == V->sizeAt(3)), 0,
                 "gated_delta_rule_with_prefix: stateIn must have shape [B,H,D_k,D_v] = [%lld,%lld,%lld,%lld], got %s",
                 (long long)Q->sizeAt(0), (long long)V->sizeAt(2), (long long)Q->sizeAt(3),
                 (long long)V->sizeAt(3),
                 stateIn == nullptr ? "null" : ShapeUtils::shapeAsString(stateIn).c_str());
    if (prefixOut != nullptr) {
        REQUIRE_TRUE(prefixOut->rankOf() == 5 &&
                         prefixOut->sizeAt(1) == Q->sizeAt(0) &&
                         prefixOut->sizeAt(2) == V->sizeAt(2) &&
                         prefixOut->sizeAt(3) == Q->sizeAt(3) &&
                         prefixOut->sizeAt(4) == V->sizeAt(3), 0,
                     "gated_delta_rule_with_prefix: prefixOut must have shape [W,B,H,D_k,D_v]");
        REQUIRE_TRUE(prefixOut->dataType() == dataType, 0,
                     "gated_delta_rule_with_prefix: prefixOut dtype must match Q dtype");
    }

    const bool fuseQkNorm = block.numI() > 2 && INT_ARG(2) == 1;
    double qkNormEps = -1.0;
    double qNormScale = 1.0;
    double kNormScale = 1.0;
    if (fuseQkNorm) {
        REQUIRE_TRUE(block.numT() >= 3 && T_ARG(0) >= 0.0, 0,
                     "gated_delta_rule_with_prefix: fuseQkNorm requires tArgs [eps>=0, qScale, kScale]");
        qkNormEps = T_ARG(0);
        qNormScale = T_ARG(1);
        kNormScale = T_ARG(2);
    }

    helpers::gatedDeltaRuleWithPrefix(block.launchContext(), Q, K, V, beta, gate, stateIn, actualLen,
                                      output, stateOut, prefixOut, commitFlag, dtBias, ssmA,
                                      qkNormEps, qNormScale, kNormScale);

    return sd::Status::OK;
}

DECLARE_TYPES(gated_delta_rule_with_prefix) {
    // Same capture contract as gated_delta_rule (prefix capture rides the
    // allocation-free sequential path).
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    // With the commit flag (iArg 0 == 1; input 7, after stateIn and the required
    // actualLen) the op may write its recurrent state input (index 5) in place.
    getOpDescriptor()->addInputWrites({5}, {{5, 4}, {7, 0}}, 7, DataType::INT32);
    getOpDescriptor()->setInputWritesArgumentGate(0, 1);
    // Caller-owned state, as in gated_delta_rule: the flag is input 7, so the commit form has
    // at least 8 inputs; writesCallerOwnedAttentionState applies the argument gate.
    getOpDescriptor()->addCallerOwnedStateWrite(8, {5});
    // FP8 as in gated_delta_rule (ADR-0166 WIDEN_COMPUTE); prefixOut is an FP8 output that rounds once.
    getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})
        ->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(gated_delta_rule_with_prefix) {
    auto qShape = inputShape->at(0);  // [B, L, H_qk, D_k]
    auto vShape = inputShape->at(2);  // [B, L, H, D_v]

    auto B = shape::sizeAt(qShape, 0);
    auto L = shape::sizeAt(qShape, 1);
    auto H = shape::sizeAt(vShape, 2);  // value heads; Q/K heads may be grouped
    auto D_k = shape::sizeAt(qShape, 3);
    auto D_v = shape::sizeAt(vShape, 3);

    auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(qShape), 'c', {B, L, H, D_v});

    auto stateShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(qShape), 'c', {B, H, D_k, D_v});

    // Physical prefix capacity W: the caller allocates the verification window
    // width; slots beyond actualLen remain defined-but-unselected.
    auto prefixShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(qShape), 'c', {L, B, H, D_k, D_v});

    return SHAPELIST(outputShape, stateShape, prefixShape);
}

}  // namespace ops
}  // namespace sd

#endif
