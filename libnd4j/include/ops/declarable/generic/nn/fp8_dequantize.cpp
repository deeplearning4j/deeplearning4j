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
#if NOT_EXCLUDED(OP_fp8_dequantize)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/per_token_quant.h>

namespace sd {
namespace ops {

/**
 * fp8_dequantize - Dequantize an FP8 (E4M3 or E5M2) tensor back to float.
 *
 * output = decode(code) * scale, the inverse of fp8_quantize's per-token (mode 0 and 1) codes: the INT8
 * element holds the raw FP8 byte, decoded in the format fp8Format names. The CPU and CUDA backends
 * produce the same values.
 *
 * Input:
 *   0: quantized tensor [numTokens, hiddenDim] INT8 (the FP8 bytes)
 *   1: scale factors [numTokens] or [1] float32 ([1]: one scale for every row)
 *
 * Output:
 *   0: dequantized tensor [numTokens, hiddenDim] - float/half
 *
 * Integer args (64-bit values, each compared at that width):
 *   0: outputType (0=FLOAT32, 1=FLOAT16, default: 0)
 *   1: fp8Format of the codes (0=E4M3, 1=E5M2, default: 0); any other 64-bit value is rejected, including one whose
 *      low 32 bits name a format (2^32 is not E4M3 and 2^32 + 1 is not E5M2)
 */
CUSTOM_OP_IMPL(fp8_dequantize, 2, 1, false, 0, 0) {
    auto quantized = INPUT_VARIABLE(0);
    auto scales = INPUT_VARIABLE(1);
    auto output = OUTPUT_VARIABLE(0);

    // The argument is read and checked as the 64-bit value it is and narrowed to int only once it names a format:
    // narrowing first would wrap 2^32 to 0 and 2^32 + 1 to 1 and hand the check a value the caller never wrote.
    const LongType fp8FormatArg = block.getIArguments()->size() > 1 ? INT_ARG(1) : helpers::FP8_QUANT_FORMAT_E4M3;

    REQUIRE_TRUE(quantized->rankOf() == 2, 0,
                 "fp8_dequantize: quantized input must be rank 2 [numTokens, hiddenDim], got %lld",
                 (long long)quantized->rankOf());
    REQUIRE_TRUE(fp8FormatArg == helpers::FP8_QUANT_FORMAT_E4M3 || fp8FormatArg == helpers::FP8_QUANT_FORMAT_E5M2, 0,
                 "fp8_dequantize: fp8Format must be 0 (E4M3) or 1 (E5M2), got %lld", (long long)fp8FormatArg);
    const int fp8Format = static_cast<int>(fp8FormatArg);
    REQUIRE_TRUE(scales->lengthOf() == 1 || scales->lengthOf() == quantized->sizeAt(0), 0,
                 "fp8_dequantize: scales must hold one scale or one per row (%lld), got %lld",
                 (long long)quantized->sizeAt(0), (long long)scales->lengthOf());

    helpers::perTokenDequantFp8(block.launchContext(), quantized, scales, output, fp8Format);

    return sd::Status::OK;
}

DECLARE_TYPES(fp8_dequantize) {
    // Not OP_TRAIT_UNARY_ELEMENTWISE: that trait is a same-position map of ONE input (FusionPass's isElementwiseSlot,
    // NativePlanCompiler's in-place alias and the chain consumers read it so), and this op has two required inputs --
    // the codes and the FLOAT32 scales, one per ROW (or a single one), an operand at the row coordinate and not at the
    // element's own. It fully writes its output; its KernelSpec row is the body-less FUSED_LLM one.
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes(0, {INT8});
    getOpDescriptor()->setAllowedInputTypes(1, {FLOAT32});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(fp8_dequantize) {
    auto inShape = inputShape->at(0);
    auto numTokens = shape::sizeAt(inShape, static_cast<LongType>(0));
    auto hiddenDim = shape::sizeAt(inShape, static_cast<LongType>(1));

    // Compared at the argument's own 64-bit width, as the op body does for fp8Format: 2^32 + 1 is not 1 (FLOAT16).
    const LongType outputTypeArg = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
    DataType outDtype = (outputTypeArg == 1) ? HALF : FLOAT32;

    LongType shapeArr[2] = {numTokens, hiddenDim};
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        outDtype, 'c', 2, shapeArr));
}

}  // namespace ops
}  // namespace sd

#endif
