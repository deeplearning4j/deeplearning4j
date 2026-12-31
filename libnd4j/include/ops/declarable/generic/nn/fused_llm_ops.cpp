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
    NOT_EXCLUDED(OP_fused_mrope) || NOT_EXCLUDED(OP_vision_embedding_merge) || \
    NOT_EXCLUDED(OP_fused_qk_norm_rope)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/fused_qk_norm_rope.h>
#include <ops/declarable/helpers/layer_norm.h>
#include <cmath>

namespace sd {
namespace ops {

#if NOT_EXCLUDED(OP_fused_layer_norm) || NOT_EXCLUDED(OP_fused_rope) || \
    NOT_EXCLUDED(OP_fused_bias_dropout_residual) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || \
    NOT_EXCLUDED(OP_fused_mrope) || NOT_EXCLUDED(OP_vision_embedding_merge) || \
    NOT_EXCLUDED(OP_fused_qk_norm_rope)
// The shape of an output that is a fresh array shaped like `source`: its type, shape and order on dense strides.
// The source's own strides, flags and view offset say where its elements sit in some other buffer, while the output
// gets a buffer of its own holding exactly length() elements: the cached shape of the source itself gave the output of
// a stepped view (every second column of a wider array) strides that address several times that, and the helpers'
// copy back into it ran past the end of the buffer.
static LongType* denseShapeLike(const LongType* source) {
    return ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(source), shape::order(source), shape::rank(source), shape::shapeOf(source),
        shape::isEmptyConst(source) ? ARRAY_EMPTY : 0);
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_gelu - Fast GELU approximation
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_gelu)
CONFIGURABLE_OP_IMPL(fused_gelu, 1, 1, true, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // The value is computed in the input's type; a caller-provided output of
    // another float type receives it rounded once.
    REQUIRE_TRUE(DataTypeUtils::isR(output->dataType()), 0,
                 "fused_gelu: output dtype %s must be a floating type",
                 DataTypeUtils::asString(output->dataType()).c_str());
    REQUIRE_TRUE(output->isSameShape(input), 0, "fused_gelu: output shape must match input shape");

    helpers::fusedGELU(input, output, block.launchContext());

    return Status::OK;
}

DECLARE_TYPES(fused_gelu) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION |
                                 OP_TRAIT_STAGED_FLOAT_OUTPUT);
}

CONFIGURABLE_OP_IMPL(fused_gelu_bp, 2, 1, true, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto gradOut = INPUT_VARIABLE(1);
    auto gradIn = OUTPUT_VARIABLE(0);

    // gradOut is read in the input's type; a caller-provided gradIn of another
    // float type receives the gradient rounded once, as the forward output.
    REQUIRE_TRUE(gradOut->dataType() == input->dataType() && DataTypeUtils::isR(gradIn->dataType()), 0,
                 "fused_gelu_bp: gradOut dtype %s must match input dtype %s and gradIn dtype %s must be a "
                 "floating type",
                 DataTypeUtils::asString(gradOut->dataType()).c_str(),
                 DataTypeUtils::asString(input->dataType()).c_str(),
                 DataTypeUtils::asString(gradIn->dataType()).c_str());
    REQUIRE_TRUE(gradOut->isSameShape(input) && gradIn->isSameShape(input), 0,
                 "fused_gelu_bp: gradOut and gradIn shapes must match input shape");

    helpers::fusedGELUBackward(input, gradOut, gradIn, block.launchContext());

    return Status::OK;
}

DECLARE_TYPES(fused_gelu_bp) {
    // x and dL/dz both arrive in the staged type T (ADR-0131, OP_TRAIT_STAGED_FLOAT_OUTPUT): the join of their
    // floating types, so neither is narrowed and the body's one-type requirement holds; gradIn holds Z(T(acc)).
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL});
    getOpDescriptor()->setValueInputs({0, 1});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION |
                                 OP_TRAIT_BACKWARD | OP_TRAIT_SAME_SHAPE_OPERANDS | OP_TRAIT_STAGED_FLOAT_OUTPUT);
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_layer_norm - layer normalization over the trailing axis
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_layer_norm)
static bool fusedLayerNormFloating(DataType type) {
    return DataTypeUtils::isR(type);
}

// The input is normalized over its last axis; optional gain and bias are
// floating vectors of that length, each in its own dtype.
static void validateFusedLayerNormShapes(const char* opName, const LongType* x, const LongType* gain,
                                         const LongType* bias, double epsilon) {
    REQUIRE_TRUE(shape::rank(x) >= 1 && fusedLayerNormFloating(ArrayOptions::dataType(x)), 0,
                 "%s: input must have rank >= 1 and floating dtype", opName);
    REQUIRE_TRUE(std::isfinite(epsilon) && epsilon >= 0, 0, "%s: epsilon must be finite and nonnegative", opName);
    const LongType rowLen = shape::sizeAt(x, shape::rank(x) - 1);
    if (gain != nullptr) {
        REQUIRE_TRUE(shape::rank(gain) == 1 && fusedLayerNormFloating(ArrayOptions::dataType(gain)) &&
                         shape::sizeAt(gain, 0) == rowLen, 0,
                     "%s: gain must be a floating rank-1 vector of the last input dimension", opName);
    }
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

CUSTOM_OP_IMPL(fused_layer_norm, 1, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    NDArray* gain = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;
    NDArray* bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
    auto output = OUTPUT_VARIABLE(0);

    const double epsilon = block.numT() > 0 ? T_ARG(0) : 1e-5;

    REQUIRE_TRUE(block.width() >= 1 && block.width() <= 3, 0,
                 "fused_layer_norm: expected input, optional gain and optional bias");
    validateFusedLayerNormShapes("fused_layer_norm", input->shapeInfo(),
                                 gain != nullptr ? gain->shapeInfo() : nullptr,
                                 bias != nullptr ? bias->shapeInfo() : nullptr, epsilon);
    REQUIRE_TRUE(fusedLayerNormFloating(output->dataType()) && output->isSameShape(input), 0,
                 "fused_layer_norm: output must be a floating array of the input's shape");

    // helpers::layerNorm backs both layer_norm's fused path and fused_layer_norm/fused_layer_norm_bp (see
    // helpers/cpu/layer_norm.cpp and helpers/cuda/layer_norm.cu): it is the single, Triton-bit-exact,
    // double-widened-on-CPU implementation; no separate fusedLayerNorm body is kept here.
    const std::vector<LongType> axis = {input->rankOf() - 1};
    helpers::layerNorm(input, gain, bias, output, axis, epsilon, helpers::LayerNormValue::FUSED, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_layer_norm) {
    auto inShape = inputShape->at(0);
    REQUIRE_TRUE(inputShape->size() >= 1 && inputShape->size() <= 3, 0,
                 "fused_layer_norm: expected input, optional gain and optional bias");
    validateFusedLayerNormShapes("fused_layer_norm", inShape,
                                 inputShape->size() > 1 ? inputShape->at(1) : nullptr,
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

    // helpers::layerNormBackward backs both layer_norm's fused path and fused_layer_norm_bp (see
    // helpers/cpu/layer_norm.cpp and helpers/cuda/layer_norm.cu); no separate fusedLayerNormBackward body is kept here.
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

    // The helpers rotate [batch, seq, heads, head_dim] (or [batch, seq, head_dim]) and write one output element per
    // input element: any other rank or output size reads or writes out of bounds.
    REQUIRE_TRUE(input->rankOf() == 3 || input->rankOf() == 4, 0,
                 "fused_rope: input must be rank 4 [batch, seq, heads, head_dim] or rank 3 [batch, seq, head_dim], "
                 "got rank %i", input->rankOf());
    REQUIRE_TRUE(output->isSameShape(input), 0, "fused_rope: output must have the input's shape");

    if (block.width() >= 3) {
        // Cached path: cos and sin provided as inputs 1 and 2
        auto cosValues = INPUT_VARIABLE(1);
        auto sinValues = INPUT_VARIABLE(2);

        // The helpers read cos and sin at (batch, seq, pair) of the rotation, each table through its own strides: a
        // rank 2 table [seq, half_dim] serves every batch, a rank 3 [batch, seq, half_dim] or rank 4
        // [batch, seq, 1, half_dim] table holds one per batch. A table with less than the rotation reads or a sin
        // table of another shape than the cos table reads out of bounds.
        const int tableRank = cosValues->rankOf();
        REQUIRE_TRUE(tableRank >= 2 && tableRank <= 4, 0,
                     "fused_rope: cos must be rank 2 [seq, half_dim], rank 3 [batch, seq, half_dim] or rank 4 "
                     "[batch, seq, 1, half_dim], got rank %i", tableRank);
        REQUIRE_TRUE(sinValues->isSameShape(cosValues), 0, "fused_rope: sin must have the shape of cos");
        REQUIRE_TRUE(cosValues->sizeAt(tableRank == 2 ? 0 : 1) >= input->sizeAt(1), 0,
                     "fused_rope: cos and sin must hold a row for each of the %lld sequence positions of the input",
                     input->sizeAt(1));
        REQUIRE_TRUE(cosValues->sizeAt(tableRank - 1) >= input->sizeAt(input->rankOf() - 1) / 2, 0,
                     "fused_rope: cos and sin must hold half the head dimension (%lld) per row",
                     input->sizeAt(input->rankOf() - 1) / 2);
        REQUIRE_TRUE(tableRank == 2 || cosValues->sizeAt(0) >= input->sizeAt(0), 0,
                     "fused_rope: cos and sin must hold a table for each of the %lld batch entries of the input",
                     input->sizeAt(0));

        helpers::fusedRoPECached(input, cosValues, sinValues, output, ropeType,
                                  block.launchContext());
    } else {
        // Position-offset path: position is read from device pointer by the kernel
        // (capture-safe — no host sync needed).
        double freqBase = block.getTArguments()->size() > 0 ? T_ARG(0) : 10000.0;
        double freqScale = block.getTArguments()->size() > 1 ? T_ARG(1) : 1.0;

        if (block.width() == 2) {
            auto secondInput = INPUT_VARIABLE(1);
            const bool isPerBatchPos =
                secondInput->rankOf() == 1 && DataTypeUtils::isZ(secondInput->dataType()) &&
                secondInput->lengthOf() == input->sizeAt(0);
            if (secondInput->rankOf() == 0 || secondInput->isScalar() || isPerBatchPos) {
                // Pass position NDArray directly — kernel reads from device pointer (scalar or [batch]).
                helpers::fusedRoPE(input, output, secondInput, freqBase, freqScale, ropeType,
                                    block.launchContext(), rotaryDims);
            } else {
                // RoPE cache tensor (not a position) — fall back to iArg via scalar
                auto posArr = NDArrayFactory::create_<LongType>(positionOffset, block.launchContext());
                helpers::fusedRoPE(input, output, posArr, freqBase, freqScale, ropeType,
                                    block.launchContext(), rotaryDims);
                // The kernel reads the position from this array's device pointer asynchronously on the op's stream:
                // retire it on that stream instead of returning its storage to the pool with a plain delete.
                MmulHelper::deleteTemporary(posArr);
            }
        } else {
            auto posArr = NDArrayFactory::create_<LongType>(positionOffset, block.launchContext());
            helpers::fusedRoPE(input, output, posArr, freqBase, freqScale, ropeType,
                                block.launchContext(), rotaryDims);
            // The kernel reads the position from this array's device pointer asynchronously on the op's stream:
            // retire it on that stream instead of returning its storage to the pool with a plain delete.
            MmulHelper::deleteTemporary(posArr);
        }
    }

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_rope) {
    return SHAPELIST(denseShapeLike(inputShape->at(0)));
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
    double freqBase = block.getTArguments()->size() > 0 ? T_ARG(0) : 10000.0;
    double freqScale = block.getTArguments()->size() > 1 ? T_ARG(1) : 1.0;

    // The helper rotates the gradient's [batch, seq, heads, head_dim] (or [batch, seq, head_dim]) and writes one
    // element of the input gradient per element of it.
    REQUIRE_TRUE(gradOut->rankOf() == 3 || gradOut->rankOf() == 4, 0,
                 "fused_rope_bp: gradient must be rank 4 [batch, seq, heads, head_dim] or rank 3 "
                 "[batch, seq, head_dim], got rank %i", gradOut->rankOf());
    REQUIRE_TRUE(gradIn->isSameShape(gradOut), 0, "fused_rope_bp: input gradient must have the gradient's shape");

    helpers::fusedRoPEBackward(gradOut, gradIn, positionOffset, freqBase, freqScale, ropeType,
                                block.launchContext(), rotaryDims);

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_rope_bp) {
    return SHAPELIST(denseShapeLike(inputShape->at(0)));
}

DECLARE_TYPES(fused_rope_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_qk_norm_rope - per-head RMSNorm + RoPE of the queries and the keys:
// each output is fused_rope(rms_norm(input, gamma, epsilon)), bit-identical to the two
// ops in turn (helpers/fused_qk_norm_rope.h).
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_qk_norm_rope)
static void validateQkNormRopeHeads(const LongType* heads, const LongType* gamma, const LongType* query,
                                    const char* name) {
    REQUIRE_TRUE(shape::rank(heads) == 4, 0,
                 "fused_qk_norm_rope: %s must be rank 4 [batch, seq, heads, head_dim], got rank %i", name,
                 shape::rank(heads));
    REQUIRE_TRUE(shape::sizeAt(heads, 0) == shape::sizeAt(query, 0) &&
                     shape::sizeAt(heads, 1) == shape::sizeAt(query, 1) &&
                     shape::sizeAt(heads, 3) == shape::sizeAt(query, 3),
                 0, "fused_qk_norm_rope: %s must share the query's batch, sequence and head_dim", name);
    REQUIRE_TRUE(shape::rank(gamma) == 1 && shape::sizeAt(gamma, 0) == shape::sizeAt(query, 3), 0,
                 "fused_qk_norm_rope: the %s gamma must be a rank-1 vector of head_dim (%lld) elements", name,
                 shape::sizeAt(query, 3));
}

// The whole operand / argument contract, on shapes and arguments only, so the shape function -- the one
// validation every backend runs (DeclarableOp::prepareOutputs -> calculateOutputShape; a Vulkan or TPU artifact
// never runs this op body, INC-cb3f8bd675ae) -- and the body enforce the same rules. Returns the rotated width:
// fused_rope's rotary_dims when it is inside the head, else the whole head.
static LongType validateQkNormRopeContract(sd::graph::Context& block, const LongType* query, const LongType* key,
                                           const LongType* gammaQ, const LongType* gammaK, const LongType* position,
                                           size_t numInputs) {
    REQUIRE_TRUE(numInputs >= 4 && numInputs <= 5, 0,
                 "fused_qk_norm_rope: expected query, key, query gamma, key gamma and an optional position");
    validateQkNormRopeHeads(query, gammaQ, query, "query");
    validateQkNormRopeHeads(key, gammaK, query, "key");
    // fused_rope's own position predicate: scalar or rank-1 [batch] start positions.
    const bool validPos = position == nullptr || shape::rank(position) == 0 || shape::isScalar(position) ||
                          (shape::rank(position) == 1 && shape::length(position) == shape::sizeAt(query, 0));
    REQUIRE_TRUE(validPos, 0,
                 "fused_qk_norm_rope: the position must be a scalar or rank-1 [batch] start position");
    // fused_rope's I-args and rms_norm's epsilon (tArg 0).
    const auto numI = block.getIArguments()->size();
    const int ropeType = numI > 0 ? INT_ARG(0) : 0;
    const LongType requestedRotaryDims = numI > 2 ? static_cast<LongType>(INT_ARG(2)) : 0;
    // rms_norm's own fallback epsilon (llm_ops.cpp), so an omitted epsilon composes identically.
    const double epsilon = block.numT() > 0 ? T_ARG(0) : static_cast<double>(1e-5f);
    REQUIRE_TRUE(ropeType >= 0 && ropeType <= 2, 0, "fused_qk_norm_rope: rope_type must be 0, 1 or 2, got %i",
                 ropeType);
    REQUIRE_TRUE(std::isfinite(epsilon) && epsilon >= 0, 0,
                 "fused_qk_norm_rope: epsilon must be finite and nonnegative");
    // A pair rotates two elements, so an odd rotated width would leave one element of it unwritten.
    const LongType headDim = shape::sizeAt(query, 3);
    const LongType rotaryDims =
        (requestedRotaryDims > 0 && requestedRotaryDims < headDim) ? requestedRotaryDims : headDim;
    REQUIRE_TRUE(rotaryDims % 2 == 0, 0, "fused_qk_norm_rope: the rotated width must be even, got %lld", rotaryDims);
    return rotaryDims;
}

CUSTOM_OP_IMPL(fused_qk_norm_rope, 4, 2, false, 0, 0) {
    auto query = INPUT_VARIABLE(0);
    auto key = INPUT_VARIABLE(1);
    auto gammaQ = INPUT_VARIABLE(2);
    auto gammaK = INPUT_VARIABLE(3);
    NDArray* position = block.width() > 4 ? INPUT_VARIABLE(4) : nullptr;
    auto queryOut = OUTPUT_VARIABLE(0);
    auto keyOut = OUTPUT_VARIABLE(1);

    const LongType rotaryDims = validateQkNormRopeContract(
        block, query->shapeInfo(), key->shapeInfo(), gammaQ->shapeInfo(), gammaK->shapeInfo(),
        position != nullptr ? position->shapeInfo() : nullptr, static_cast<size_t>(block.width()));
    // fused_rope's I-args, then its T-args after rms_norm's epsilon.
    const auto numI = block.getIArguments()->size();
    const int ropeType = numI > 0 ? INT_ARG(0) : 0;
    const LongType positionOffset = numI > 1 ? static_cast<LongType>(INT_ARG(1)) : 0;
    const double epsilon = block.numT() > 0 ? T_ARG(0) : static_cast<double>(1e-5f);
    const double freqBase = block.numT() > 1 ? T_ARG(1) : 10000.0;
    const double freqScale = block.numT() > 2 ? T_ARG(2) : 1.0;

    REQUIRE_TRUE(queryOut->dataType() == query->dataType() && queryOut->isSameShape(query), 0,
                 "fused_qk_norm_rope: the query output must match the query shape and dtype");
    REQUIRE_TRUE(keyOut->dataType() == key->dataType() && keyOut->isSameShape(key), 0,
                 "fused_qk_norm_rope: the key output must match the key shape and dtype");

    helpers::fusedQkNormRopePair(block.launchContext(), query, key, gammaQ, gammaK, position, queryOut, keyOut,
                                 positionOffset, ropeType, rotaryDims, epsilon, freqBase, freqScale);
    return Status::OK;
}

DECLARE_SHAPE_FN(fused_qk_norm_rope) {
    REQUIRE_TRUE(inputShape->size() >= 4 && inputShape->size() <= 5, 0,
                 "fused_qk_norm_rope: expected query, key, query gamma, key gamma and an optional position");
    validateQkNormRopeContract(block, inputShape->at(0), inputShape->at(1), inputShape->at(2), inputShape->at(3),
                               inputShape->size() > 4 ? inputShape->at(4) : nullptr, inputShape->size());
    return SHAPELIST(denseShapeLike(inputShape->at(0)), denseShapeLike(inputShape->at(1)));
}

DECLARE_TYPES(fused_qk_norm_rope) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_FLOATS})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        ->setAllowedInputTypes(3, {ALL_FLOATS})
        ->setAllowedInputTypes(4, {ALL_INTS, ALL_FLOATS})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->setAllowedOutputTypes(1, {ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_bias_dropout_residual - Fused bias + dropout + residual
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_bias_dropout_residual)
// out = dropout(input + bias) + residual. input [..., H] (rank >= 1), bias [H], residual and output
// the input shape; bias and residual have the input data type, in which the value is computed, and
// an output of another float type receives it rounded once. T: dropout probability p in [0, 1]
// (kept values scale by 1 / (1 - p)), I: seed, B: training. The mask is the dropout op's mask for
// keep probability 1 - p and the same seed: a nonzero seed fixes it, seed 0 draws it from the
// context's generator and advances it (ADR 0126), only in training with p > 0.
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
    REQUIRE_TRUE(bias->dataType() == input->dataType() && residual->dataType() == input->dataType(), 0,
                 "fused_bias_dropout_residual: bias (%s) and residual (%s) must have the input data type %s",
                 DataTypeUtils::asString(bias->dataType()).c_str(), DataTypeUtils::asString(residual->dataType()).c_str(),
                 DataTypeUtils::asString(input->dataType()).c_str());
    REQUIRE_TRUE(DataTypeUtils::isR(output->dataType()), 0,
                 "fused_bias_dropout_residual: output dtype %s must be a floating type",
                 DataTypeUtils::asString(output->dataType()).c_str());
    REQUIRE_TRUE(dropoutProb >= 0.0 && dropoutProb <= 1.0, 0,
                 "fused_bias_dropout_residual: dropout probability must be within [0, 1], but got %f", dropoutProb);

    helpers::fusedBiasDropoutResidual(input, bias, residual, output, dropoutProb, seed, block.randomGenerator(),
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
    // STATEFUL: an unseeded training call (p > 0, T-argument 0; training, B-argument 0) draws its
    // mask from the context generator. The gate clears the trait for inference calls, which stay
    // device-capturable and constant-foldable.
    getOpDescriptor()->addTraits(OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_STATEFUL);
    getOpDescriptor()->setRandomStateArgumentGate(0, 0);
}
#endif

//////////////////////////////////////////////////////////////////////////
// fused_rms_norm_swiglu - Fused RMS norm + SwiGLU FFN
//////////////////////////////////////////////////////////////////////////
#if NOT_EXCLUDED(OP_fused_rms_norm_swiglu)
static bool fusedSwiGLUFloating(DataType type) {
    return DataTypeUtils::isR(type);
}

// input [..., H] (rank >= 2), gamma [H], wGate and wUp [H, I]; output [..., I].
static void validateFusedSwiGLUShapes(const char* opName, const LongType* x, const LongType* gamma,
                                      const LongType* wGate, const LongType* wUp, double epsilon) {
    REQUIRE_TRUE(shape::rank(x) >= 2 && fusedSwiGLUFloating(ArrayOptions::dataType(x)), 0,
                 "%s: input must have rank >= 2 and floating dtype", opName);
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
    // The shape function allocates the input dtype; a caller-provided output may be any floating type.
    REQUIRE_TRUE(fusedSwiGLUFloating(output->dataType()) && output->isSameShape(outShape), 0,
                 "fused_rms_norm_swiglu: output must be a floating array of the input's leading shape plus the "
                 "intermediate dimension");

    // input [..., hidden_dim] (rank >= 2) normalized by a gamma of hidden_dim elements, then projected by two
    // [hidden_dim, intermediate_dim] weights into [..., intermediate_dim]: validateFusedSwiGLUShapes and the
    // output-shape check above already cover rank, gamma, wGate, wUp and the output generically, for any rank.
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
    getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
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
    // gradOut takes the forward output's contract: the four floating dtypes the forward can produce.
    REQUIRE_TRUE(fusedSwiGLUFloating(gradOut->dataType()) && gradOut->isSameShape(outShape), 0,
                 "fused_rms_norm_swiglu_bp: gradOut must be a HALF/BFLOAT16/FLOAT/DOUBLE array of the forward "
                 "output's shape");
    REQUIRE_TRUE(gradInput->isR() && gradInput->isSameShape(input), 0,
                 "fused_rms_norm_swiglu_bp: gradInput must be a floating array of the input's shape");
    REQUIRE_TRUE(gradGamma->isR() && gradGamma->isSameShape(gamma), 0,
                 "fused_rms_norm_swiglu_bp: gradGamma must be a floating array of gamma's shape");
    REQUIRE_TRUE(gradWGate->isR() && gradWGate->isSameShape(wGate), 0,
                 "fused_rms_norm_swiglu_bp: gradWGate must be a floating array of wGate's shape");
    REQUIRE_TRUE(gradWUp->isR() && gradWUp->isSameShape(wUp), 0,
                 "fused_rms_norm_swiglu_bp: gradWUp must be a floating array of wUp's shape");

    // validateFusedSwiGLUShapes plus the gradOut/gradInput/gradGamma/gradWGate/gradWUp checks above already cover
    // rank (>= 2), gamma, wGate, wUp and every gradient's shape generically, for any rank.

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

    // [B, S, d2, ...] contracts its trailing dims, flattened, against Wo [hidden, out];
    // the bias is a vector of out values added to every row.
    REQUIRE_TRUE(attentionOutput->rankOf() >= 3, 0,
                 "fused_attention_projection: attention output must have rank >= 3, got %i", attentionOutput->rankOf());
    REQUIRE_TRUE(Wo->rankOf() == 2, 0, "fused_attention_projection: Wo must be a matrix, got rank %i", Wo->rankOf());
    LongType hidden = 1;
    for (int d = 2; d < attentionOutput->rankOf(); d++) hidden *= attentionOutput->sizeAt(d);
    REQUIRE_TRUE(hidden == Wo->sizeAt(0), 0,
                 "fused_attention_projection: the attention output's trailing dims hold %lld values, Wo has %lld rows",
                 static_cast<long long>(hidden), static_cast<long long>(Wo->sizeAt(0)));
    REQUIRE_TRUE(bias == nullptr || bias->lengthOf() == Wo->sizeAt(1), 0,
                 "fused_attention_projection: bias must hold Wo's %lld columns, got %lld",
                 static_cast<long long>(Wo->sizeAt(1)), static_cast<long long>(bias == nullptr ? 0 : bias->lengthOf()));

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
  // A GEMM through MmulHelper plus a bias add, as xw_plus_b: no attention math.
  getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_FULLY_WRITING);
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
    double freqBase = block.getTArguments()->size() > 0 ? T_ARG(0) : 10000.0;

    // Each rotation pairs an element with the one half a head dimension on, so an odd head dimension would leave its
    // last element of the output unwritten; each (batch, seq) position of the three position tensors rotates the
    // heads of its row of the input (the height and width positions are read in the flattened, C-order sequence of
    // their elements, so any shapes of position_t's length do); the output has an element per input element.
    const LongType headDim = input->sizeAt(3);
    REQUIRE_TRUE(headDim % 2 == 0, 0, "fused_mrope: head_dim must be even, got %lld", headDim);
    // The sections count rotation pairs, as HF's mrope_section does: they sum to rotary_dim / 2 <= head_dim / 2.
    // When sum(sections) < head_dim / 2 (partial M-RoPE, e.g. Qwen4 partial_rotary_factor=0.25), only the leading
    // rotary_dim = 2 * (sectionT + sectionH + sectionW) elements are rotated and [rotary_dim .. head_dim) pass through unchanged.
    REQUIRE_TRUE(sectionT >= 0 && sectionH >= 0 && sectionW >= 0, 0,
        "fused_mrope: sections must be nonnegative, got [%d, %d, %d]", sectionT, sectionH, sectionW);
    const LongType totalSectionPairs = static_cast<LongType>(sectionT) + sectionH + sectionW;
    REQUIRE_TRUE(totalSectionPairs > 0 && totalSectionPairs <= headDim / 2, 0,
        "fused_mrope: sections (%d + %d + %d) count rotation pairs and must sum to a positive value <= head_dim / 2 (%lld)",
        sectionT, sectionH, sectionW, headDim / 2);
    REQUIRE_TRUE(posT->sizeAt(0) == input->sizeAt(0) && posT->sizeAt(1) == input->sizeAt(1), 0,
        "fused_mrope: position_t must be [batch, seq] of the input");
    REQUIRE_TRUE(posH->lengthOf() == posT->lengthOf() && posW->lengthOf() == posT->lengthOf(), 0,
        "fused_mrope: position_h and position_w must have as many elements as position_t (%lld)", posT->lengthOf());
    REQUIRE_TRUE(output->isSameShape(input), 0, "fused_mrope: output must have the input's shape");

    helpers::fusedMRoPE(input, posT, posH, posW, output,
                         sectionT, sectionH, sectionW, interleaved, freqBase,
                         block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_mrope) {
    return SHAPELIST(denseShapeLike(inputShape->at(0)));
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
    // Output shape is the same as textEmbeddings: [batch, seqLen, hidden], a fresh array on dense strides (the kernels
    // write it through its own strides, so strides inherited from a view of textEmbeddings would run past its buffer)
    return SHAPELIST(denseShapeLike(inputShape->at(0)));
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
