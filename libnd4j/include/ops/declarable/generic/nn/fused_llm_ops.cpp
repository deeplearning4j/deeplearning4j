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
// Generic implementations for fused LLM operations.
// These call the platform-specific helpers (CUDA or CPU).
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>

#if NOT_EXCLUDED(OP_fused_gelu) || NOT_EXCLUDED(OP_fused_layer_norm) || \
    NOT_EXCLUDED(OP_fused_rope) || NOT_EXCLUDED(OP_fused_bias_dropout_residual) || \
    NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || NOT_EXCLUDED(OP_fused_attention_projection) || \
    NOT_EXCLUDED(OP_fused_mrope)

#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/layer_norm.h>
#include <cmath>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// fused_gelu - Fast GELU approximation
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_gelu)
CONFIGURABLE_OP_IMPL(fused_gelu, 1, 1, true, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // The helpers dispatch on one element type, so a caller-provided output must
    // match the input exactly.
    REQUIRE_TRUE(output->dataType() == input->dataType(), 0,
                 "fused_gelu: output dtype %s must match input dtype %s",
                 DataTypeUtils::asString(output->dataType()).c_str(),
                 DataTypeUtils::asString(input->dataType()).c_str());
    REQUIRE_TRUE(output->isSameShape(input), 0, "fused_gelu: output shape must match input shape");

    helpers::fusedGELU(input, output, block.launchContext());

    return Status::OK;
}

DECLARE_TYPES(fused_gelu) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION);
}

CONFIGURABLE_OP_IMPL(fused_gelu_bp, 2, 1, true, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto gradOut = INPUT_VARIABLE(1);
    auto gradIn = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(gradOut->dataType() == input->dataType() && gradIn->dataType() == input->dataType(), 0,
                 "fused_gelu_bp: gradOut dtype %s and gradIn dtype %s must match input dtype %s",
                 DataTypeUtils::asString(gradOut->dataType()).c_str(),
                 DataTypeUtils::asString(gradIn->dataType()).c_str(),
                 DataTypeUtils::asString(input->dataType()).c_str());
    REQUIRE_TRUE(gradOut->isSameShape(input) && gradIn->isSameShape(input), 0,
                 "fused_gelu_bp: gradOut and gradIn shapes must match input shape");

    helpers::fusedGELUBackward(input, gradOut, gradIn, block.launchContext());

    return Status::OK;
}

DECLARE_TYPES(fused_gelu_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION | OP_TRAIT_BACKWARD);
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_layer_norm - layer normalization over the trailing axis
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_layer_norm)
static bool fusedLayerNormFloating(DataType type) {
    return type == HALF || type == BFLOAT16 || type == FLOAT32 || type == DOUBLE;
}

// The input is normalized over its last axis; gain and the optional bias are
// floating vectors of that length, each in its own dtype.
static void validateFusedLayerNormShapes(const char* opName, const LongType* x, const LongType* gain,
                                         const LongType* bias, double epsilon) {
    REQUIRE_TRUE(shape::rank(x) >= 1 && fusedLayerNormFloating(ArrayOptions::dataType(x)), 0,
                 "%s: input must have rank >= 1 and HALF/BFLOAT16/FLOAT/DOUBLE dtype", opName);
    REQUIRE_TRUE(std::isfinite(epsilon) && epsilon >= 0, 0, "%s: epsilon must be finite and nonnegative", opName);
    const LongType rowLen = shape::sizeAt(x, shape::rank(x) - 1);
    REQUIRE_TRUE(shape::rank(gain) == 1 && fusedLayerNormFloating(ArrayOptions::dataType(gain)) &&
                     shape::sizeAt(gain, 0) == rowLen, 0,
                 "%s: gain must be a floating rank-1 vector of the last input dimension", opName);
    if (bias != nullptr) {
        REQUIRE_TRUE(shape::rank(bias) == 1 && fusedLayerNormFloating(ArrayOptions::dataType(bias)) &&
                         shape::sizeAt(bias, 0) == rowLen, 0,
                     "%s: bias must be a floating rank-1 vector of the last input dimension", opName);
    }
}

// A fresh c-order shape with the given array's dtype, shape and emptiness.
static LongType* fusedLayerNormOutputShape(LongType* like) {
    return ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(like), 'c', shape::rank(like), shape::shapeOf(like),
        shape::isEmptyConst(like) ? ARRAY_EMPTY : 0);
}

CUSTOM_OP_IMPL(fused_layer_norm, 2, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto gain = INPUT_VARIABLE(1);
    NDArray* bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
    auto output = OUTPUT_VARIABLE(0);

    const double epsilon = block.numT() > 0 ? T_ARG(0) : 1e-5;

    REQUIRE_TRUE(block.width() <= 3, 0, "fused_layer_norm: expected input, gain and optional bias");
    validateFusedLayerNormShapes("fused_layer_norm", input->shapeInfo(), gain->shapeInfo(),
                                 bias != nullptr ? bias->shapeInfo() : nullptr, epsilon);
    REQUIRE_TRUE(output->dataType() == input->dataType() && output->isSameShape(input), 0,
                 "fused_layer_norm: output must match input shape and dtype");

    const std::vector<LongType> axis = {input->rankOf() - 1};
    helpers::layerNorm(input, gain, bias, output, axis, epsilon, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_layer_norm) {
    auto inShape = inputShape->at(0);
    REQUIRE_TRUE(inputShape->size() == 2 || inputShape->size() == 3, 0,
                 "fused_layer_norm: expected input, gain and optional bias");
    validateFusedLayerNormShapes("fused_layer_norm", inShape, inputShape->at(1),
                                 inputShape->size() > 2 ? inputShape->at(2) : nullptr,
                                 block.numT() > 0 ? T_ARG(0) : 1e-5);
    return SHAPELIST(fusedLayerNormOutputShape(inShape));
}

DECLARE_TYPES(fused_layer_norm) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
}

// Inputs [input, gain, gradOut, bias?]; outputs [gradInput, gradGain, gradBias?],
// each gradient in the dtype of the tensor it differentiates.
CUSTOM_OP_IMPL(fused_layer_norm_bp, 3, 2, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto gain = INPUT_VARIABLE(1);
    auto gradOut = INPUT_VARIABLE(2);
    NDArray* bias = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;

    auto gradInput = OUTPUT_VARIABLE(0);
    auto gradGain = OUTPUT_VARIABLE(1);
    NDArray* gradBias = block.outputWidth() > 2 ? OUTPUT_VARIABLE(2) : nullptr;

    const double epsilon = block.numT() > 0 ? T_ARG(0) : 1e-5;

    REQUIRE_TRUE(block.width() <= 4, 0, "fused_layer_norm_bp: expected input, gain, gradOut and optional bias");
    validateFusedLayerNormShapes("fused_layer_norm_bp", input->shapeInfo(), gain->shapeInfo(),
                                 bias != nullptr ? bias->shapeInfo() : nullptr, epsilon);
    REQUIRE_TRUE((bias != nullptr) == (gradBias != nullptr), 0,
                 "fused_layer_norm_bp: gradBias is produced exactly when bias is supplied");
    REQUIRE_TRUE(gradOut->dataType() == input->dataType() && gradOut->isSameShape(input), 0,
                 "fused_layer_norm_bp: gradOut must match input shape and dtype");
    REQUIRE_TRUE(gradInput->dataType() == input->dataType() && gradInput->isSameShape(input), 0,
                 "fused_layer_norm_bp: gradInput must match input shape and dtype");
    REQUIRE_TRUE(gradGain->isR() && gradGain->isSameShape(gain), 0,
                 "fused_layer_norm_bp: gradGain must be a floating array of the gain's shape");
    REQUIRE_TRUE(gradBias == nullptr || (gradBias->isR() && gradBias->isSameShape(bias)), 0,
                 "fused_layer_norm_bp: gradBias must be a floating array of the bias's shape");

    helpers::layerNormBackward(input, gain, gradOut, gradInput, gradGain, gradBias, epsilon,
                               block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_layer_norm_bp) {
    auto inShape = inputShape->at(0);
    REQUIRE_TRUE(inputShape->size() == 3 || inputShape->size() == 4, 0,
                 "fused_layer_norm_bp: expected input, gain, gradOut and optional bias");
    const bool hasBias = inputShape->size() > 3;
    validateFusedLayerNormShapes("fused_layer_norm_bp", inShape, inputShape->at(1),
                                 hasBias ? inputShape->at(3) : nullptr, block.numT() > 0 ? T_ARG(0) : 1e-5);
    if (hasBias) {
        return SHAPELIST(fusedLayerNormOutputShape(inShape), fusedLayerNormOutputShape(inputShape->at(1)),
                         fusedLayerNormOutputShape(inputShape->at(3)));
    }
    return SHAPELIST(fusedLayerNormOutputShape(inShape), fusedLayerNormOutputShape(inputShape->at(1)));
}

DECLARE_TYPES(fused_layer_norm_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_rope - Fused rotary position embedding
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_rope)
CUSTOM_OP_IMPL(fused_rope, 1, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // I-arg names are the op-def descriptor names (libnd4j-gen reads them from here), so they match
    // the FusedRoPE fields that serialization restores by name.
    int ropeType = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
    LongType positionOffset = block.getIArguments()->size() > 1 ? static_cast<LongType>(INT_ARG(1)) : 0;
    int rotaryDims = block.getIArguments()->size() > 2 ? INT_ARG(2) : 0;

    if (block.width() >= 3) {
        // Cached path: cos and sin provided as inputs 1 and 2
        auto cosValues = INPUT_VARIABLE(1);
        auto sinValues = INPUT_VARIABLE(2);
        helpers::fusedRoPECached(input, cosValues, sinValues, output, ropeType,
                                  block.launchContext());
    } else {
        // Position-offset path: position is read from device pointer by the kernel
        // (capture-safe — no host sync needed).
        float freqBase = block.getTArguments()->size() > 0 ? T_ARG(0) : 10000.0f;
        float freqScale = block.getTArguments()->size() > 1 ? T_ARG(1) : 1.0f;

        if (block.width() == 2) {
            auto secondInput = INPUT_VARIABLE(1);
            if (secondInput->rankOf() == 0 || secondInput->isScalar()) {
                // Pass position NDArray directly — kernel reads from device pointer.
                helpers::fusedRoPE(input, output, secondInput, freqBase, freqScale, ropeType,
                                    block.launchContext(), rotaryDims);
            } else {
                // RoPE cache tensor (not a position) — fall back to iArg via scalar
                auto posArr = NDArrayFactory::create_<LongType>(positionOffset, block.launchContext());
                helpers::fusedRoPE(input, output, posArr, freqBase, freqScale, ropeType,
                                    block.launchContext(), rotaryDims);
                delete posArr;
            }
        } else {
            auto posArr = NDArrayFactory::create_<LongType>(positionOffset, block.launchContext());
            helpers::fusedRoPE(input, output, posArr, freqBase, freqScale, ropeType,
                                block.launchContext(), rotaryDims);
            delete posArr;
        }
    }

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_rope) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

DECLARE_TYPES(fused_rope) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}

CUSTOM_OP_IMPL(fused_rope_bp, 2, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto gradOut = INPUT_VARIABLE(1);
    auto gradIn = OUTPUT_VARIABLE(0);

    int ropeType = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
    int positionOffset = block.getIArguments()->size() > 1 ? INT_ARG(1) : 0;
    int rotaryDims = block.getIArguments()->size() > 2 ? INT_ARG(2) : 0;
    float freqBase = block.getTArguments()->size() > 0 ? T_ARG(0) : 10000.0f;
    float freqScale = block.getTArguments()->size() > 1 ? T_ARG(1) : 1.0f;

    helpers::fusedRoPEBackward(gradOut, gradIn, positionOffset, freqBase, freqScale, ropeType,
                                block.launchContext(), rotaryDims);

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_rope_bp) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

DECLARE_TYPES(fused_rope_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_bias_dropout_residual - Fused bias + dropout + residual
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_bias_dropout_residual)
// out = dropout(input + bias) + residual. input [..., H] (rank >= 1), bias [H], residual and output
// the input shape; every operand has the input data type. T: dropout probability p in [0, 1]
// (kept values scale by 1 / (1 - p)), I: seed, B: training. The mask is the dropout op's mask for
// keep probability 1 - p and the same seed.
CUSTOM_OP_IMPL(fused_bias_dropout_residual, 3, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto bias = INPUT_VARIABLE(1);
    auto residual = INPUT_VARIABLE(2);
    auto output = OUTPUT_VARIABLE(0);

    LongType seed = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
    const double dropoutProb = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0;
    bool training = block.numB() > 0 ? B_ARG(0) : false;

    REQUIRE_TRUE(input->rankOf() >= 1, 0, "fused_bias_dropout_residual: input must have rank >= 1, but has rank %i",
                 input->rankOf());
    REQUIRE_TRUE(bias->rankOf() == 1 && bias->lengthOf() == input->sizeAt(-1), 0,
                 "fused_bias_dropout_residual: bias must be a vector of length %lld (the last input dimension), "
                 "but has shape %s",
                 static_cast<long long>(input->sizeAt(-1)), ShapeUtils::shapeAsString(bias).c_str());
    REQUIRE_TRUE(residual->isSameShape(input), 0,
                 "fused_bias_dropout_residual: residual shape %s must equal the input shape %s",
                 ShapeUtils::shapeAsString(residual).c_str(), ShapeUtils::shapeAsString(input).c_str());
    REQUIRE_TRUE(output->isSameShape(input), 0,
                 "fused_bias_dropout_residual: output shape %s must equal the input shape %s",
                 ShapeUtils::shapeAsString(output).c_str(), ShapeUtils::shapeAsString(input).c_str());
    REQUIRE_TRUE(bias->dataType() == input->dataType() && residual->dataType() == input->dataType() &&
                     output->dataType() == input->dataType(),
                 0,
                 "fused_bias_dropout_residual: bias (%s), residual (%s) and output (%s) must have the input data "
                 "type %s",
                 DataTypeUtils::asString(bias->dataType()).c_str(), DataTypeUtils::asString(residual->dataType()).c_str(),
                 DataTypeUtils::asString(output->dataType()).c_str(),
                 DataTypeUtils::asString(input->dataType()).c_str());
    REQUIRE_TRUE(dropoutProb >= 0.0 && dropoutProb <= 1.0, 0,
                 "fused_bias_dropout_residual: dropout probability must be within [0, 1], but got %f", dropoutProb);

    helpers::fusedBiasDropoutResidual(input, bias, residual, output, static_cast<float>(dropoutProb), seed,
                                       training, block.launchContext());

    return Status::OK;
}

// A fresh array of the input shape: the input may be a view whose strides do not describe a dense buffer.
DECLARE_SHAPE_FN(fused_bias_dropout_residual) {
    auto inShape = inputShape->at(0);
    const int rank = shape::rank(inShape);
    std::vector<LongType> dims(shape::shapeOf(inShape), shape::shapeOf(inShape) + rank);
    if (shape::isEmptyConst(inShape)) {
        return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(ArrayOptions::dataType(inShape),
                                                                                    dims));
    }
    return SHAPELIST(
        ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(inShape), shape::order(inShape), dims));
}

DECLARE_TYPES(fused_bias_dropout_residual) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_rms_norm_swiglu - Fused RMS norm + SwiGLU FFN
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_rms_norm_swiglu)
static bool fusedSwiGLUFloating(DataType type) {
    return type == HALF || type == BFLOAT16 || type == FLOAT32 || type == DOUBLE;
}

// input [..., H] (rank >= 2), gamma [H], wGate and wUp [H, I]; output [..., I].
static void validateFusedSwiGLUShapes(const char* opName, const LongType* x, const LongType* gamma,
                                      const LongType* wGate, const LongType* wUp, double epsilon) {
    REQUIRE_TRUE(shape::rank(x) >= 2 && fusedSwiGLUFloating(ArrayOptions::dataType(x)), 0,
                 "%s: input must have rank >= 2 and HALF/BFLOAT16/FLOAT/DOUBLE dtype", opName);
    REQUIRE_TRUE(std::isfinite(epsilon) && epsilon >= 0, 0, "%s: epsilon must be finite and nonnegative", opName);
    const LongType hidden = shape::sizeAt(x, shape::rank(x) - 1);
    REQUIRE_TRUE(shape::rank(gamma) == 1 && fusedSwiGLUFloating(ArrayOptions::dataType(gamma)) &&
                     shape::sizeAt(gamma, 0) == hidden, 0,
                 "%s: gamma must be a floating rank-1 vector of the last input dimension", opName);
    REQUIRE_TRUE(shape::rank(wGate) == 2 && fusedSwiGLUFloating(ArrayOptions::dataType(wGate)) &&
                     shape::sizeAt(wGate, 0) == hidden, 0,
                 "%s: wGate must be a floating [hidden, intermediate] matrix", opName);
    REQUIRE_TRUE(shape::rank(wUp) == 2 && fusedSwiGLUFloating(ArrayOptions::dataType(wUp)) &&
                     shape::sizeAt(wUp, 0) == hidden && shape::sizeAt(wUp, 1) == shape::sizeAt(wGate, 1), 0,
                 "%s: wUp must be a floating matrix with wGate's shape", opName);
}

// A fresh c-order shape with the given array's dtype, shape and emptiness.
static LongType* fusedSwiGLUGradShape(LongType* like) {
    return ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(like), 'c', shape::rank(like), shape::shapeOf(like),
        shape::isEmptyConst(like) ? ARRAY_EMPTY : 0);
}

CUSTOM_OP_IMPL(fused_rms_norm_swiglu, 4, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto gamma = INPUT_VARIABLE(1);
    auto wGate = INPUT_VARIABLE(2);
    auto wUp = INPUT_VARIABLE(3);
    auto output = OUTPUT_VARIABLE(0);

    const double epsilon = block.numT() > 0 ? T_ARG(0) : 1e-5;

    validateFusedSwiGLUShapes("fused_rms_norm_swiglu", input->shapeInfo(), gamma->shapeInfo(), wGate->shapeInfo(),
                              wUp->shapeInfo(), epsilon);
    std::vector<LongType> outShape(shape::shapeOf(input->shapeInfo()),
                                   shape::shapeOf(input->shapeInfo()) + input->rankOf());
    outShape.back() = wGate->sizeAt(1);
    REQUIRE_TRUE(output->dataType() == input->dataType() && output->isSameShape(outShape), 0,
                 "fused_rms_norm_swiglu: output must be the input's leading shape plus the intermediate "
                 "dimension, in the input dtype");

    helpers::fusedRmsNormSwiGLU(input, gamma, wGate, wUp, output, epsilon, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_rms_norm_swiglu) {
    REQUIRE_TRUE(inputShape->size() == 4, 0, "fused_rms_norm_swiglu: expected input, gamma, wGate and wUp");
    auto inShape = inputShape->at(0);
    auto wGateShape = inputShape->at(2);
    validateFusedSwiGLUShapes("fused_rms_norm_swiglu", inShape, inputShape->at(1), wGateShape, inputShape->at(3),
                              block.numT() > 0 ? T_ARG(0) : 1e-5);

    // Output shape: the input's leading dimensions plus the intermediate dimension.
    const int rank = shape::rank(inShape);
    std::vector<LongType> outShape(shape::shapeOf(inShape), shape::shapeOf(inShape) + rank);
    outShape.back() = shape::sizeAt(wGateShape, 1);
    // Empty exactly when a dimension of the output is 0: a zero-width hidden
    // axis still yields a full [..., I] output (each projection sums nothing).
    bool empty = false;
    for (LongType dim : outShape) empty = empty || dim == 0;

    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(inShape), 'c', rank, outShape.data(), empty ? ARRAY_EMPTY : 0));
}

DECLARE_TYPES(fused_rms_norm_swiglu) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
}

CUSTOM_OP_IMPL(fused_rms_norm_swiglu_bp, 5, 4, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto gamma = INPUT_VARIABLE(1);
    auto wGate = INPUT_VARIABLE(2);
    auto wUp = INPUT_VARIABLE(3);
    auto gradOut = INPUT_VARIABLE(4);

    auto gradInput = OUTPUT_VARIABLE(0);
    auto gradGamma = OUTPUT_VARIABLE(1);
    auto gradWGate = OUTPUT_VARIABLE(2);
    auto gradWUp = OUTPUT_VARIABLE(3);

    const double epsilon = block.numT() > 0 ? T_ARG(0) : 1e-5;

    validateFusedSwiGLUShapes("fused_rms_norm_swiglu_bp", input->shapeInfo(), gamma->shapeInfo(),
                              wGate->shapeInfo(), wUp->shapeInfo(), epsilon);
    std::vector<LongType> outShape(shape::shapeOf(input->shapeInfo()),
                                   shape::shapeOf(input->shapeInfo()) + input->rankOf());
    outShape.back() = wGate->sizeAt(1);
    REQUIRE_TRUE(gradOut->isR() && gradOut->isSameShape(outShape), 0,
                 "fused_rms_norm_swiglu_bp: gradOut must have the forward output's shape");
    REQUIRE_TRUE(gradInput->isR() && gradInput->isSameShape(input), 0,
                 "fused_rms_norm_swiglu_bp: gradInput must be a floating array of the input's shape");
    REQUIRE_TRUE(gradGamma->isR() && gradGamma->isSameShape(gamma), 0,
                 "fused_rms_norm_swiglu_bp: gradGamma must be a floating array of gamma's shape");
    REQUIRE_TRUE(gradWGate->isR() && gradWGate->isSameShape(wGate), 0,
                 "fused_rms_norm_swiglu_bp: gradWGate must be a floating array of wGate's shape");
    REQUIRE_TRUE(gradWUp->isR() && gradWUp->isSameShape(wUp), 0,
                 "fused_rms_norm_swiglu_bp: gradWUp must be a floating array of wUp's shape");

    helpers::fusedRmsNormSwiGLUBackward(input, gamma, wGate, wUp, gradOut,
                                         gradInput, gradGamma, gradWGate, gradWUp,
                                         epsilon, block.launchContext());

    return Status::OK;
}

// Each gradient takes the shape and dtype of the operand it differentiates.
DECLARE_SHAPE_FN(fused_rms_norm_swiglu_bp) {
    REQUIRE_TRUE(inputShape->size() == 5, 0,
                 "fused_rms_norm_swiglu_bp: expected input, gamma, wGate, wUp and gradOut");
    validateFusedSwiGLUShapes("fused_rms_norm_swiglu_bp", inputShape->at(0), inputShape->at(1), inputShape->at(2),
                              inputShape->at(3), block.numT() > 0 ? T_ARG(0) : 1e-5);

    return SHAPELIST(fusedSwiGLUGradShape(inputShape->at(0)), fusedSwiGLUGradShape(inputShape->at(1)),
                     fusedSwiGLUGradShape(inputShape->at(2)), fusedSwiGLUGradShape(inputShape->at(3)));
}

DECLARE_TYPES(fused_rms_norm_swiglu_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_attention_projection - Attention output x O-projection matmul + bias
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_attention_projection)
CUSTOM_OP_IMPL(fused_attention_projection, 2, 1, false, 0, 0) {
    auto attentionOutput = INPUT_VARIABLE(0);
    auto Wo              = INPUT_VARIABLE(1);
    NDArray* bias        = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
    auto output          = OUTPUT_VARIABLE(0);

    helpers::fusedAttentionProjection(attentionOutput, Wo, bias, output, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_attention_projection) {
    auto attnShape = inputShape->at(0);   // [B, S, H, D]  or  [B, S, hidden]
    auto woShape   = inputShape->at(1);   // [hidden_dim, out_dim]
    auto dtype     = ArrayOptions::dataType(attnShape);

    const LongType batch  = shape::sizeAt(attnShape, static_cast<LongType>(0));
    const LongType seqLen = shape::sizeAt(attnShape, static_cast<LongType>(1));
    // Wo is always 2D: [hidden_dim, out_dim]
    const LongType outDim = shape::sizeAt(woShape, static_cast<LongType>(1));

    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        dtype, 'c', {batch, seqLen, outDim}));
}

DECLARE_TYPES(fused_attention_projection) {
  getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_mrope - Multimodal Rotary Position Embedding (M-RoPE)
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_mrope)
CUSTOM_OP_IMPL(fused_mrope, 4, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto posT = INPUT_VARIABLE(1);
    auto posH = INPUT_VARIABLE(2);
    auto posW = INPUT_VARIABLE(3);
    auto output = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(input->rankOf() == 4, 0,
        "fused_mrope: input must be rank-4 [batch, seq, heads, head_dim], got rank %i", input->rankOf());
    REQUIRE_TRUE(posT->rankOf() == 2, 0,
        "fused_mrope: position_t must be rank-2 [batch, seq], got rank %i", posT->rankOf());

    int sectionT = block.getIArguments()->size() > 0 ? INT_ARG(0) : 24;
    int sectionH = block.getIArguments()->size() > 1 ? INT_ARG(1) : 20;
    int sectionW = block.getIArguments()->size() > 2 ? INT_ARG(2) : 20;
    bool interleaved = block.getIArguments()->size() > 3 ? INT_ARG(3) != 0 : false;
    float freqBase = block.getTArguments()->size() > 0 ? T_ARG(0) : 10000.0f;

    int headDim = (int) input->sizeAt(3);
    REQUIRE_TRUE(sectionT + sectionH + sectionW == headDim, 0,
        "fused_mrope: sections (%d + %d + %d = %d) must sum to head_dim (%d)",
        sectionT, sectionH, sectionW, sectionT + sectionH + sectionW, headDim);

    helpers::fusedMRoPE(input, posT, posH, posW, output,
                         sectionT, sectionH, sectionW, interleaved, freqBase,
                         block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_mrope) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

DECLARE_TYPES(fused_mrope) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}
#endif

//////////////////////////////////////////////////////////////////////////
// vision_embedding_merge - scatter vision embeddings into text at target token positions
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_vision_embedding_merge)
CUSTOM_OP_IMPL(vision_embedding_merge, 3, 1, false, 0, 1) {
    auto textEmbeddings = INPUT_VARIABLE(0);    // [batch, seqLen, hidden]
    auto visionEmbeddings = INPUT_VARIABLE(1);  // [batch, visionTokens, hidden]
    auto tokenIds = INPUT_VARIABLE(2);          // [batch, seqLen]
    auto output = OUTPUT_VARIABLE(0);           // [batch, seqLen, hidden]

    sd::LongType targetTokenId = INT_ARG(0);

    REQUIRE_TRUE(textEmbeddings->rankOf() == 3, 0,
        "vision_embedding_merge: textEmbeddings must be rank 3, got %i", textEmbeddings->rankOf());
    REQUIRE_TRUE(visionEmbeddings->rankOf() == 3, 0,
        "vision_embedding_merge: visionEmbeddings must be rank 3, got %i", visionEmbeddings->rankOf());
    REQUIRE_TRUE(tokenIds->rankOf() == 2, 0,
        "vision_embedding_merge: tokenIds must be rank 2, got %i", tokenIds->rankOf());
    REQUIRE_TRUE(textEmbeddings->sizeAt(2) == visionEmbeddings->sizeAt(2), 0,
        "vision_embedding_merge: hidden dim mismatch: text=%lld vs vision=%lld",
        textEmbeddings->sizeAt(2), visionEmbeddings->sizeAt(2));

    helpers::visionEmbeddingMerge(textEmbeddings, visionEmbeddings, tokenIds,
                                  output, targetTokenId, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(vision_embedding_merge) {
    // Output shape is the same as textEmbeddings: [batch, seqLen, hidden]
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

DECLARE_TYPES(vision_embedding_merge) {
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
    getOpDescriptor()->setAllowedInputTypes(1, {ALL_FLOATS});
    getOpDescriptor()->setAllowedInputTypes(2, {ALL_INTS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

}  // namespace ops
}  // namespace sd

#endif
