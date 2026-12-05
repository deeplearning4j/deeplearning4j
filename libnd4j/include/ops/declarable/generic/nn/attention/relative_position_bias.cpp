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
// @author Eclipse Deeplearning4j
//
// Relative Position Bias for attention mechanisms
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_relative_position_bias)

#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/relative_position_bias.h>

namespace sd {
namespace ops {

/**
 * relative_position_bias - Compute relative position bias for attention
 *
 * Supports two modes:
 * 1. Learned bias (Swin/SAM style): looks up bias values from a learned table
 * 2. ALiBi: computes linear position-based bias
 *
 * Inputs:
 *   0: biasTable [num_relative_positions, num_heads] (for learned mode)
 *      OR the sequence length (for ALiBi mode): a rank-0 scalar's VALUE is the
 *      sequence length; a tensor of rank >= 1 contributes its FIRST EXTENT.
 *   1: relativePositionIndex [window_size^2, window_size^2] (optional, for learned mode)
 *
 * Integer args:
 *   0: numHeads - Number of attention heads
 *   1: windowSize - Window size for 2D position encoding (ignored in ALiBi mode)
 *   2: useAlibi - 1 for ALiBi mode, 0 for learned mode
 *
 * Outputs:
 *   0: output [num_heads, seq_len, seq_len] or [num_heads, window_size^2, window_size^2]
 */
CUSTOM_OP_IMPL(relative_position_bias, 1, 1, false, 0, 3) {
    auto biasTable = INPUT_VARIABLE(0);
    auto relativePositionIndex = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;

    auto output = OUTPUT_VARIABLE(0);

    // Get arguments
    auto numHeads = INT_ARG(0);
    auto windowSize = INT_ARG(1);
    auto useAlibi = INT_ARG(2) != 0;

    // Handle empty optional inputs
    if (relativePositionIndex != nullptr && relativePositionIndex->isEmpty()) {
        relativePositionIndex = nullptr;
    }

    // Validate inputs based on mode
    if (!useAlibi) {
        REQUIRE_TRUE(biasTable->rankOf() == 2, 0,
                     "relative_position_bias: biasTable must be rank 2 [num_rel_pos, num_heads], got %i",
                     biasTable->rankOf());
        REQUIRE_TRUE(biasTable->sizeAt(1) == numHeads, 0,
                     "relative_position_bias: biasTable second dimension must equal numHeads");
        // Relative-position ids (supplied or computed) are clamped into
        // [0, num_rel_pos - 1] by the helpers (gather-family contract); the
        // clamp needs at least one table row.
        REQUIRE_TRUE(biasTable->sizeAt(0) > 0, 0,
                     "relative_position_bias: biasTable must have at least one relative position row");
        // The helpers read the table with the output element type.
        REQUIRE_TRUE(biasTable->dataType() == output->dataType(), 0,
                     "relative_position_bias: biasTable data type must match the output data type in learned mode");
        const sd::LongType windowArea = static_cast<sd::LongType>(windowSize) * windowSize;
        REQUIRE_TRUE(output->rankOf() == 3 && output->sizeAt(0) == numHeads &&
                         output->sizeAt(1) == windowArea && output->sizeAt(2) == windowArea,
                     0, "relative_position_bias: output must be [numHeads, windowSize^2, windowSize^2]");
        if (relativePositionIndex != nullptr) {
            REQUIRE_TRUE(relativePositionIndex->rankOf() == 2 &&
                             relativePositionIndex->sizeAt(0) == windowArea &&
                             relativePositionIndex->sizeAt(1) == windowArea,
                         0, "relative_position_bias: relativePositionIndex must be [windowSize^2, windowSize^2]");
            REQUIRE_TRUE(relativePositionIndex->dataType() == sd::DataType::INT32 ||
                             relativePositionIndex->dataType() == sd::DataType::INT64,
                         0, "relative_position_bias: relativePositionIndex must be INT32 or INT64");
        }
    } else {
        // ALiBi: the output is the square [numHeads, seqLen, seqLen] bias. seqLen is the sequence-length
        // input's VALUE (rank 0) or first extent (rank >= 1); the shape function resolved it, and the
        // framework validates a caller-provided output against that shape, so only the layout the helpers
        // index is checked here (the value itself is never read on the device path).
        REQUIRE_TRUE(numHeads >= 0, 0, "relative_position_bias: numHeads must be nonnegative in ALiBi mode, got %i",
                     numHeads);
        REQUIRE_TRUE(output->rankOf() == 3 && output->sizeAt(0) == numHeads && output->sizeAt(1) == output->sizeAt(2),
                     0, "relative_position_bias: the ALiBi output must be [numHeads, seqLen, seqLen]");
    }

    // Use helper for CPU/GPU implementation
    helpers::relativePositionBias(block.launchContext(),
                                   biasTable, relativePositionIndex, output,
                                   numHeads, windowSize, useAlibi);

    return sd::Status::OK;
}

DECLARE_TYPES(relative_position_bias) {
    getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
        // Index dtype is dispatched over SD_INDEXING_TYPES (INT32, INT64) in the helpers.
        ->setAllowedInputTypes(1, {sd::DataType::INT32, sd::DataType::INT64})
        ->setAllowedOutputTypes({ALL_FLOATS});
    // ALiBi mode with a rank-0 input 0: the shape function reads that scalar's VALUE (the sequence length),
    // so the output extent is value-dependent. The declaration names input 0 as the shape-value input; the
    // plan compiler's per-wiring gate (OpDescriptor::hasShapeValueInputs, NativePlanCompiler) and the shape
    // caches' control-input rule (OpDescriptor::isShapeValueControlInput) then resolve it per call from the
    // wired input's own dtype and length: a scalar sequence length is always a control input (its value keys
    // the shape), while a floating-point learned-bias table longer than the control cap is not (its values
    // never enter the shape key, which depends only on the iArgs in learned mode).
    getOpDescriptor()->setShapeValueInputs({0});
}

DECLARE_SHAPE_FN(relative_position_bias) {
    auto inShape = inputShape->at(0);
    auto inputType = sd::ArrayOptions::dataType(inShape);

    auto numHeads = INT_ARG(0);
    auto windowSize = INT_ARG(1);
    auto useAlibi = INT_ARG(2) != 0;

    // Determine output type
    sd::DataType outputType = inputType;
    if (!sd::DataTypeUtils::isR(inputType)) {
        outputType = sd::DataType::FLOAT32;
    }

    std::vector<sd::LongType> outShape;
    if (useAlibi) {
        // The sequence length is the documented meaning of input 0 in ALiBi mode: a rank-0 scalar's VALUE is
        // the sequence length; a tensor of rank >= 1 keeps the first-extent semantics (its first extent is the
        // sequence length). The scalar is a declared shape-value input (DECLARE_TYPES), so its value is
        // available here.
        sd::LongType seqLen = 0;
        if (shape::isScalar(inShape)) {
            auto sequenceLength = INPUT_VARIABLE(0);
            REQUIRE_TRUE(sequenceLength != nullptr && !sequenceLength->isEmpty(), 0,
                         "relative_position_bias: the ALiBi sequence-length scalar is not available to the shape function");
            const std::vector<sd::LongType> value = ShapeUtils::readIntParams(sequenceLength);
            REQUIRE_TRUE(value.size() == 1, 0,
                         "relative_position_bias: the ALiBi sequence-length scalar must hold exactly one value");
            seqLen = value[0];
        } else {
            REQUIRE_TRUE(shape::rank(inShape) >= 1, 0,
                         "relative_position_bias: the ALiBi sequence-length input must be a scalar or a tensor of rank >= 1");
            seqLen = shape::sizeAt(inShape, static_cast<sd::LongType>(0));
        }
        REQUIRE_TRUE(seqLen >= 0, 0, "relative_position_bias: the ALiBi sequence length must be nonnegative, got %lld",
                     static_cast<long long>(seqLen));
        outShape = {numHeads, seqLen, seqLen};
    } else {
        // For learned bias
        sd::LongType windowArea = windowSize * windowSize;
        outShape = {numHeads, windowArea, windowArea};
    }

    auto outputShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(outputType, 'c', outShape);
    return SHAPELIST(outputShapeInfo);
}

}  // namespace ops
}  // namespace sd

#endif
