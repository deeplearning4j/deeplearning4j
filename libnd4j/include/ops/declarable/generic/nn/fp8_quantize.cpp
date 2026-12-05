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
#if NOT_EXCLUDED(OP_fp8_quantize)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/per_token_quant.h>

#include <limits>

namespace sd {
namespace ops {

/**
 * fp8_quantize - Quantize float tensor to real FP8 codes (E4M3 or E5M2) with scale factors.
 *
 * Supports three modes:
 *   mode=0: Per-tensor quantization: the per-token path below, so the caller reshapes the input to
 *           [1, totalElements] to get a single scale for the entire tensor
 *   mode=1: Per-token (per-row) quantization (one scale per row)
 *   mode=2: Per-group quantization (one scale per group of groupSize elements)
 *
 * For every row (mode 0 and 1) or group (mode 2) with absolute maximum A:
 *   scale = A / FP8_MAX   (FP8_MAX: E4M3 448, E5M2 57344), 1 for an all-zero row or group
 *   code  = the FP8 encoding of x / scale, rounded to nearest even and saturating to +-FP8_MAX
 *   x'    = decode(code) * scale   (what fp8_dequantize computes)
 * The code is stored as its raw byte in the INT8 output. The CPU and CUDA backends write the same
 * bytes and the same scales.
 *
 * Input:
 *   0: input tensor [numTokens, hiddenDim] - float/half/bf16
 *
 * Output:
 *   0: quantized tensor [numTokens, hiddenDim] - INT8 (the FP8 bytes)
 *   1: scale factors - [numTokens] for per-token (mode 0 and 1),
 *                       [numTokens, numGroups] for per-group
 *
 * Integer args (64-bit values, each compared at that width):
 *   0: mode (0=per-tensor, 1=per-token, 2=per-group, default: 1)
 *   1: groupSize (for mode=2, default: 128; must be in [1, INT_MAX])
 *   2: fp8Format (0=E4M3, 1=E5M2, default: 0); any other 64-bit value is rejected, including one whose low 32 bits
 *      name a format (2^32 is not E4M3 and 2^32 + 1 is not E5M2)
 */
CUSTOM_OP_IMPL(fp8_quantize, 1, 2, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto quantized = OUTPUT_VARIABLE(0);
    auto scales = OUTPUT_VARIABLE(1);

    // The arguments are read and checked as the 64-bit values they are and narrowed to int only once they pass: narrowing
    // first would wrap 2^32 to 0 (E4M3), 2^32 + 1 to 1 (E5M2) and a group size of 2^32 + 2 to 2, past the checks.
    const LongType mode = block.getIArguments()->size() > 0 ? INT_ARG(0) : 1;
    const LongType groupSizeArg = block.getIArguments()->size() > 1 ? INT_ARG(1) : 128;
    const LongType fp8FormatArg = block.getIArguments()->size() > 2 ? INT_ARG(2) : helpers::FP8_QUANT_FORMAT_E4M3;

    REQUIRE_TRUE(input->rankOf() == 2, 0,
                 "fp8_quantize: input must be rank 2 [numTokens, hiddenDim], got %lld",
                 (long long)input->rankOf());
    REQUIRE_TRUE(fp8FormatArg == helpers::FP8_QUANT_FORMAT_E4M3 || fp8FormatArg == helpers::FP8_QUANT_FORMAT_E5M2, 0,
                 "fp8_quantize: fp8Format must be 0 (E4M3) or 1 (E5M2), got %lld", (long long)fp8FormatArg);
    REQUIRE_TRUE(mode != 2 || (groupSizeArg > 0 && groupSizeArg <= std::numeric_limits<int>::max()), 0,
                 "fp8_quantize: groupSize must be positive and fit in an int for per-group quantization, got %lld",
                 (long long)groupSizeArg);
    const int fp8Format = static_cast<int>(fp8FormatArg);

    if (mode == 2) {
        // Per-group; the group size is in [1, INT_MAX] here, so it narrows exactly
        helpers::perTokenGroupQuant(block.launchContext(), input, quantized, scales, static_cast<int>(groupSizeArg),
                                    true, fp8Format);
    } else {
        // Per-token (mode 0 and 1 both use perTokenQuantFp8;
        // for mode=0/per-tensor, the caller reshapes to [1, totalElements])
        helpers::perTokenQuantFp8(block.launchContext(), input, quantized, scales, fp8Format);
    }

    return sd::Status::OK;
}

DECLARE_TYPES(fp8_quantize) {
    // Not OP_TRAIT_UNARY_ELEMENTWISE: that trait is a same-position map of ONE input producing ONE output (FusionPass's
    // isElementwiseSlot, NativePlanCompiler's in-place alias and the chain consumers read it so). This op publishes two
    // outputs of different dtypes (the INT8 codes and the FLOAT32 per-row/per-group scales) and each code depends on the
    // absolute maximum of its whole row or group. It fully writes both outputs.
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes(0, {INT8});
    getOpDescriptor()->setAllowedOutputTypes(1, {FLOAT32});
}

DECLARE_SHAPE_FN(fp8_quantize) {
    auto inShape = inputShape->at(0);
    auto numTokens = shape::sizeAt(inShape, static_cast<LongType>(0));
    auto hiddenDim = shape::sizeAt(inShape, static_cast<LongType>(1));

    // Read at the arguments' own 64-bit width, as the op body does, so both agree on the mode and group size a call states.
    const LongType mode = block.getIArguments()->size() > 0 ? INT_ARG(0) : 1;
    const LongType groupSize = block.getIArguments()->size() > 1 ? INT_ARG(1) : 128;

    // Output 0: quantized [numTokens, hiddenDim] INT8
    LongType quantShape[2] = {numTokens, hiddenDim};
    auto quantizedShape = ConstantShapeHelper::getInstance().createShapeInfo(
        INT8, 'c', 2, quantShape);

    // Output 1: scales
    LongType* scalesShape;
    if (mode == 2) {
        // Per-group: [numTokens, numGroups]
        REQUIRE_TRUE(groupSize > 0 && groupSize <= std::numeric_limits<int>::max(), 0,
                     "fp8_quantize: groupSize must be positive and fit in an int for per-group quantization, got %lld",
                     (long long)groupSize);
        LongType numGroups = (hiddenDim + groupSize - 1) / groupSize;
        LongType groupShape[2] = {numTokens, numGroups};
        scalesShape = ConstantShapeHelper::getInstance().createShapeInfo(
            FLOAT32, 'c', 2, groupShape);
    } else {
        // Per-token: [numTokens]
        scalesShape = ConstantShapeHelper::getInstance().vectorShapeInfo(numTokens, FLOAT32);
    }

    return SHAPELIST(quantizedShape, scalesShape);
}

}  // namespace ops
}  // namespace sd

#endif
