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
// Generic (fallback) implementations for LLM operations.
// These are used when platform-specific helpers (GGML/llama.cpp) are not available.
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_rms_norm) || NOT_EXCLUDED(OP_rope) || NOT_EXCLUDED(OP_silu) || \
    NOT_EXCLUDED(OP_quantized_matmul) || NOT_EXCLUDED(OP_grouped_query_attention) || \
    NOT_EXCLUDED(OP_flash_attention) || NOT_EXCLUDED(OP_kv_cache_update) || \
    NOT_EXCLUDED(OP_apply_alibi) || NOT_EXCLUDED(OP_sliding_window_attention) || \
    NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_mean_square) || \
    NOT_EXCLUDED(OP_column_parallel_linear) || NOT_EXCLUDED(OP_row_parallel_linear) || \
    NOT_EXCLUDED(OP_kv_cache_quantize) || NOT_EXCLUDED(OP_kv_cache_dequantize) || \
    NOT_EXCLUDED(OP_ggml_dequantize) || NOT_EXCLUDED(OP_fused_gemm_swiglu) || \
    NOT_EXCLUDED(OP_rms_norm_linear) || NOT_EXCLUDED(OP_skip_rms_norm) || \
    NOT_EXCLUDED(OP_rms_norm_bp) || NOT_EXCLUDED(OP_rope_bp) || NOT_EXCLUDED(OP_silu_bp) || \
    NOT_EXCLUDED(OP_grouped_query_attention_bp) || NOT_EXCLUDED(OP_flash_attention_bp) || \
    NOT_EXCLUDED(OP_swish_mul_bp) || NOT_EXCLUDED(OP_fused_gemm_swiglu_bp) || \
    NOT_EXCLUDED(OP_rms_norm_linear_bp) || NOT_EXCLUDED(OP_mean_square_bp)

#include <execution/Threads.h>
#include <ops/declarable/headers/llm.h>
#include <helpers/MmulHelper.h>
#include <helpers/FlashAttentionHelper.h>
#include <ops/declarable/helpers/rms_norm.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/activation_mul.h>
#include <ops/declarable/helpers/matmul.h>
#include <helpers/ShapeUtils.h>
#include <math/templatemath.h>
#include <execution/Threads.h>
#include <array/DataTypeUtils.h>
#include <ops/declarable/helpers/kv_cache_quantize.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <ops/declarable/helpers/relative_position_bias.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace sd {
#if !defined(__CUDACC__) && !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
#endif
namespace ops {

// Shared by rms_norm, rms_norm_bp, skip_rms_norm and rms_norm_linear.
#if NOT_EXCLUDED(OP_rms_norm) || NOT_EXCLUDED(OP_rms_norm_bp) || NOT_EXCLUDED(OP_skip_rms_norm) || \
    NOT_EXCLUDED(OP_rms_norm_linear)
static bool rmsFloatingType(DataType type) {
    return DataTypeUtils::isR(type);
}

static void validateRmsShapes(const LongType* x, const LongType* gamma, double epsilon) {
    REQUIRE_TRUE(shape::rank(x) >= 1 && rmsFloatingType(ArrayOptions::dataType(x)), 0,
                 "RMS normalization: input must have rank >= 1 and floating dtype");
    REQUIRE_TRUE(std::isfinite(epsilon) && epsilon >= 0, 0,
                 "RMS normalization: epsilon must be finite and nonnegative");
    if (gamma != nullptr) {
        REQUIRE_TRUE(shape::rank(gamma) == 1 && rmsFloatingType(ArrayOptions::dataType(gamma)), 0,
                     "RMS normalization: gamma must be a floating rank-1 vector");
        REQUIRE_TRUE(shape::sizeAt(gamma, 0) == shape::sizeAt(x, shape::rank(x) - 1), 0,
                     "RMS normalization: gamma length must equal the last input dimension");
    }
}
#endif

//////////////////////////////////////////////////////////////////////////
// rms_norm - Root Mean Square Layer Normalization
#if NOT_EXCLUDED(OP_rms_norm)
static DataType rmsNormResolveOutputDtype(DataType inputDt, LongType outDtypeCode) {
    if (outDtypeCode == 1) return DataType::HALF;
    if (outDtypeCode == 2) return DataType::BFLOAT16;
    if (outDtypeCode == 3) return DataType::FLOAT32;
    return inputDt;
}

CUSTOM_OP_IMPL(rms_norm, 1, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    NDArray* gamma = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;
    NDArray* gate = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
    double eps = block.getTArguments()->size() > 0 ? T_ARG(0) : 1e-5f;

    REQUIRE_TRUE(block.width() <= 3, 0, "rms_norm: expected 1..3 inputs (input [, gamma [, gate]])");
    validateRmsShapes(input->shapeInfo(), gamma != nullptr ? gamma->shapeInfo() : nullptr, eps);
    if (gate != nullptr) {
        const int gateAct = block.numI() > 0 ? static_cast<int>(INT_ARG(0)) : 1;
        const LongType outDtypeCode = block.numI() > 1 ? INT_ARG(1) : 0;
        const DataType expectedOutDt = rmsNormResolveOutputDtype(input->dataType(), outDtypeCode);
        REQUIRE_TRUE(gateAct == 1 || gateAct == 2, 0,
                     "rms_norm: gated mode requires gateAct 1 (swish) or 2 (sigmoid), got %d", gateAct);
        REQUIRE_TRUE(gate->dataType() == input->dataType() && gate->isSameShape(input), 0,
                     "rms_norm: gate must match input shape and dtype");
        REQUIRE_TRUE(output->dataType() == expectedOutDt && output->isSameShape(input), 0,
                     "rms_norm: gated output must match input shape and requested dtype");
        helpers::rmsNormGated(block.launchContext(), input, gamma, gate, output, eps, gateAct);
        return Status::OK;
    }
    REQUIRE_TRUE(output->dataType() == input->dataType() && output->isSameShape(input), 0,
                 "rms_norm: output must match input shape and dtype");
    helpers::rmsNorm(block.launchContext(), input, gamma, output, eps);

    return Status::OK;
}

DECLARE_SHAPE_FN(rms_norm) {
    auto inShape = inputShape->at(0);
    REQUIRE_TRUE(inputShape->size() <= 3, 0, "rms_norm: expected 1..3 inputs (input [, gamma [, gate]])");
    validateRmsShapes(inShape, inputShape->size() > 1 ? inputShape->at(1) : nullptr,
                      block.numT() > 0 ? T_ARG(0) : 1e-5f);
    DataType outDt = ArrayOptions::dataType(inShape);
    if (inputShape->size() == 3) {
        const LongType outDtypeCode = block.numI() > 1 ? INT_ARG(1) : 0;
        outDt = rmsNormResolveOutputDtype(outDt, outDtypeCode);
    }
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        outDt, shape::order(inShape), shape::rank(inShape), shape::shapeOf(inShape),
        shape::isEmptyConst(inShape) ? ARRAY_EMPTY : 0));
}

DECLARE_TYPES(rms_norm) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
}
#endif  // NOT_EXCLUDED(OP_rms_norm)

// The backward op has its own selective-rendering guard: a build that keeps rms_norm_bp without the forward op (or the
// reverse) must still render the one it kept. Each of the _bp ops below follows this layout.
#if NOT_EXCLUDED(OP_rms_norm_bp)
// rms_norm_bp: inputs are [input, gradOut] or [input, gradOut, gamma].
// When gamma is present (block.width() >= 3), outputs are [gradIn, gradGamma].
// When gamma is absent, output is [gradIn] only.
CUSTOM_OP_IMPL(rms_norm_bp, 2, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto gradOut = INPUT_VARIABLE(1);
    NDArray* gamma = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
    auto gradIn = OUTPUT_VARIABLE(0);
    NDArray* gradGamma = (gamma != nullptr && block.outputWidth() > 1) ? OUTPUT_VARIABLE(1) : nullptr;
    double eps = block.numT() > 0 ? T_ARG(0) : 1e-5;

    REQUIRE_TRUE(block.width() <= 3, 0, "rms_norm_bp: expected input, gradOut and optional gamma");
    validateRmsShapes(input->shapeInfo(), gamma != nullptr ? gamma->shapeInfo() : nullptr, eps);
    REQUIRE_TRUE(gradOut->isR() && gradOut->isSameShape(input), 0, "rms_norm_bp: gradOut must match the input shape");
    REQUIRE_TRUE(gradIn->isR() && gradIn->isSameShape(input), 0, "rms_norm_bp: gradIn must match the input shape");
    REQUIRE_TRUE(gradGamma == nullptr || (gradGamma->isR() && gradGamma->isSameShape(gamma)), 0,
                 "rms_norm_bp: gradGamma must match the gamma shape");
    // The helper differentiates in FLOAT32 (DOUBLE with a DOUBLE operand):
    // HALF/BFLOAT16 rsqrt^3 overflows where the true gradient is finite.
    helpers::rmsNormBackward(block.launchContext(), input, gradOut, gamma, gradIn, gradGamma, eps);
    return Status::OK;
}

DECLARE_SHAPE_FN(rms_norm_bp) {
    auto inShape = inputShape->at(0);
    REQUIRE_TRUE(inputShape->size() == 2 || inputShape->size() == 3, 0,
                 "rms_norm_bp: expected input, gradOut and optional gamma");
    const bool hasGamma = inputShape->size() > 2;
    validateRmsShapes(inShape, hasGamma ? inputShape->at(2) : nullptr, block.numT() > 0 ? T_ARG(0) : 1e-5);
    // Fresh c-order gradients in each differentiated operand's dtype: a view
    // operand's strides and offset must not shape the allocation.
    auto gradShape = [](LongType* like) {
        return ConstantShapeHelper::getInstance().createShapeInfo(
            ArrayOptions::dataType(like), 'c', shape::rank(like), shape::shapeOf(like),
            shape::isEmptyConst(like) ? ARRAY_EMPTY : 0);
    };
    if (hasGamma) {
        // gamma present at input 2: output both gradIn and gradGamma
        return SHAPELIST(gradShape(inShape), gradShape(inputShape->at(2)));
    }
    return SHAPELIST(gradShape(inShape));
}

DECLARE_TYPES(rms_norm_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
#endif  // NOT_EXCLUDED(OP_rms_norm_bp)

//////////////////////////////////////////////////////////////////////////
// skip_rms_norm - Fused Residual Add + RMS Normalization
#if NOT_EXCLUDED(OP_skip_rms_norm)
// Output 1 (the pre-norm hidden row) exists when B_ARG(0) requests it or the caller
// bound a second output. The shape function cannot rely on bound outputs alone: a
// planned slot infers its shapes before any output is bound.
static bool skipRmsNormReturnsHidden(sd::graph::Context& block) {
    return (block.numB() > 0 && B_ARG(0)) || block.outputWidth() > 1;
}

CUSTOM_OP_IMPL(skip_rms_norm, 3, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto skip = INPUT_VARIABLE(1);
    auto gamma = INPUT_VARIABLE(2);
    NDArray* bias = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;

    auto output = OUTPUT_VARIABLE(0);
    REQUIRE_TRUE(!skipRmsNormReturnsHidden(block) || block.outputWidth() > 1, 0,
                 "skip_rms_norm: B_ARG(0) requests the hidden output but no second output is bound");
    NDArray* hiddenOut = block.outputWidth() > 1 ? OUTPUT_VARIABLE(1) : nullptr;

    double eps = block.getTArguments()->size() > 0 ? T_ARG(0) : 1e-5f;

    REQUIRE_TRUE(block.width() <= 4, 0, "skip_rms_norm: expected input, skip, gamma and optional bias");
    validateRmsShapes(input->shapeInfo(), gamma->shapeInfo(), eps);
    REQUIRE_TRUE(skip->dataType() == input->dataType() && skip->isSameShape(input), 0,
                 "skip_rms_norm: skip must match input shape and dtype");
    if (bias != nullptr) {
        validateRmsShapes(input->shapeInfo(), bias->shapeInfo(), eps);
        REQUIRE_TRUE(bias->dataType() == input->dataType(), 0, "skip_rms_norm: bias must match input dtype");
    }
    REQUIRE_TRUE(output->dataType() == input->dataType() && output->isSameShape(input), 0,
                 "skip_rms_norm: output must match input shape and dtype");
    REQUIRE_TRUE(hiddenOut == nullptr || (hiddenOut->dataType() == input->dataType() &&
                 hiddenOut->isSameShape(input)), 0, "skip_rms_norm: hidden output must match input shape and dtype");
    helpers::skipRmsNorm(block.launchContext(), input, skip, gamma, bias, output, hiddenOut, eps);

    return Status::OK;
}

DECLARE_SHAPE_FN(skip_rms_norm) {
    auto inShape = inputShape->at(0);
    REQUIRE_TRUE(inputShape->size() == 3 || inputShape->size() == 4, 0,
                 "skip_rms_norm: expected input, skip, gamma and optional bias");
    const double eps = block.numT() > 0 ? T_ARG(0) : 1e-5f;
    validateRmsShapes(inShape, inputShape->at(2), eps);
    REQUIRE_TRUE(shape::equalsSoft(inShape, inputShape->at(1)) &&
                 ArrayOptions::dataType(inShape) == ArrayOptions::dataType(inputShape->at(1)), 0,
                 "skip_rms_norm: skip must match input shape and dtype");
    if (inputShape->size() == 4) {
        validateRmsShapes(inShape, inputShape->at(3), eps);
        REQUIRE_TRUE(ArrayOptions::dataType(inShape) == ArrayOptions::dataType(inputShape->at(3)), 0,
                     "skip_rms_norm: bias must match input dtype");
    }
    auto outShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(inShape), shape::order(inShape), shape::rank(inShape), shape::shapeOf(inShape),
        shape::isEmptyConst(inShape) ? ARRAY_EMPTY : 0);
    auto outShapes = SHAPELIST(outShape);

    // Second output (pre-norm hidden states) has the input's shape and dtype.
    if (skipRmsNormReturnsHidden(block)) {
        outShapes->push_back(outShape);
    }

    return outShapes;
}

DECLARE_TYPES(skip_rms_norm) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
}
#endif

//////////////////////////////////////////////////////////////////////////
// rope - Rotary Position Embedding
#if NOT_EXCLUDED(OP_rope)
CUSTOM_OP_IMPL(rope, 1, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);  // [batch, seq_len, num_heads, head_dim]
    auto output = OUTPUT_VARIABLE(0);

    // rope arg order matches RoPE.java: INT_ARG(0)=mode/ropeType, INT_ARG(1)=nPast/positionOffset, INT_ARG(2)=nDims/rotaryDims
    int ropeType = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
    LongType positionOffset = block.getIArguments()->size() > 1 ? static_cast<LongType>(INT_ARG(1)) : 0;
    int rotaryDims = block.getIArguments()->size() > 2 ? INT_ARG(2) : 0;
    double freqBase = block.getTArguments()->size() > 0 ? T_ARG(0) : 10000.0;
    double freqScale = block.getTArguments()->size() > 1 ? T_ARG(1) : 1.0;

    // fusedRoPE expects an NDArray* for position — wrap the scalar offset
    auto posArr = NDArrayFactory::create<LongType>(positionOffset, block.launchContext());
    helpers::fusedRoPE(input, output, posArr, freqBase, freqScale, ropeType,
                       block.launchContext(), rotaryDims);
    MmulHelper::deleteTemporary(posArr);

    return Status::OK;
}

DECLARE_SHAPE_FN(rope) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

DECLARE_TYPES(rope) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}
#endif  // NOT_EXCLUDED(OP_rope)

#if NOT_EXCLUDED(OP_rope_bp)
CUSTOM_OP_IMPL(rope_bp, 2, 1, false, 0, 0) {
    auto gradOut = INPUT_VARIABLE(1);
    auto gradIn = OUTPUT_VARIABLE(0);

    // rope_bp arg order matches rope: INT_ARG(0)=mode/ropeType, INT_ARG(1)=nPast/positionOffset, INT_ARG(2)=nDims/rotaryDims
    int ropeType = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
    int positionOffset = block.getIArguments()->size() > 1 ? INT_ARG(1) : 0;
    int rotaryDims = block.getIArguments()->size() > 2 ? INT_ARG(2) : 0;
    double freqBase = block.getTArguments()->size() > 0 ? T_ARG(0) : 10000.0;
    double freqScale = block.getTArguments()->size() > 1 ? T_ARG(1) : 1.0;

    // Delegate to the platform-correct backward helper
    helpers::fusedRoPEBackward(gradOut, gradIn, positionOffset, freqBase, freqScale, ropeType,
                               block.launchContext(), rotaryDims);

    return Status::OK;
}

DECLARE_SHAPE_FN(rope_bp) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

DECLARE_TYPES(rope_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
#endif  // NOT_EXCLUDED(OP_rope_bp)

//////////////////////////////////////////////////////////////////////////
// silu - SiLU/Swish Activation
#if NOT_EXCLUDED(OP_silu)
CONFIGURABLE_OP_IMPL(silu, 1, 1, true, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // silu(x) = x * sigmoid(x)
    // Storage identity, never buffer(): on CUDA buffer() is null for two device-only arrays during
    // graph execution (distinct arrays would look aliased) and otherwise allocates and syncs a host copy.
    DataBuffer* inputStorage = input->getDataBuffer();
    DataBuffer* outputStorage = output->getDataBuffer();
    const bool sharesStorage =
        inputStorage == outputStorage ||
        (inputStorage != nullptr && outputStorage != nullptr &&
         ((inputStorage->special() != nullptr && inputStorage->special() == outputStorage->special()) ||
          (inputStorage->primary() != nullptr && inputStorage->primary() == outputStorage->primary())));
    if (sharesStorage) {
        // In-place: output IS input — sigmoid(x) would destroy x before multiply.
        // Use temp allocation for correctness.
        NDArray* sigmoid = input->transform(transform::Sigmoid);
        input->applyPairwiseTransform(pairwise::Multiply, sigmoid, output);
        MmulHelper::deleteTemporary(sigmoid);
    } else {
        // Out-of-place: write sigmoid into output, then multiply by input.
        // Eliminates 2 temporary allocations + 1 Assign copy kernel.
        input->applyTransform(transform::Sigmoid, output);
        output->applyPairwiseTransform(pairwise::Multiply, input, output);
    }

    return Status::OK;
}

DECLARE_TYPES(silu) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION);
}
#endif  // NOT_EXCLUDED(OP_silu)

#if NOT_EXCLUDED(OP_silu_bp)
CONFIGURABLE_OP_IMPL(silu_bp, 2, 1, true, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto gradOut = INPUT_VARIABLE(1);
    auto gradIn = OUTPUT_VARIABLE(0);

    // d/dx[x * sigmoid(x)] = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
    //                      = sigmoid(x) + x / (2 + e^x + e^-x)
    // in one pass in the type's aggregate type, rounded to the storage type once
    // (helpers::siluDerivative). A chain of array operations rounded every step to the storage type:
    // a 16-bit float lost most of its significand across the seven steps, and s * (1 - s) underflowed
    // on its own before the multiply by x could rescale it.
    std::vector<LongType>* shape = input->getShapeAsVector();
    NDArray* derivative = NDArrayFactory::create(input->dataType(), 'c', *shape, block.launchContext());
    delete shape;
    helpers::siluDerivative(input, derivative, block.launchContext());

    // gradOut * derivative, with the broadcast and type promotion of the array product as before
    NDArray* result = (*gradOut) * (*derivative);
    MmulHelper::deleteTemporary(derivative);

    gradIn->assign(result);
    MmulHelper::deleteTemporary(result);

    return Status::OK;
}

DECLARE_TYPES(silu_bp) {
    // x and dL/dz both arrive in the output's type (ADR-0131): x's own floating type, or dL/dz's when x is not
    // floating (DataTypeAdmission.h), so neither is narrowed and the product below has one type.
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL});
    getOpDescriptor()->setValueInputs({0, 1});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION | OP_TRAIT_BACKWARD);
}
#endif  // NOT_EXCLUDED(OP_silu_bp)

//////////////////////////////////////////////////////////////////////////
// quantized_matmul - Quantized Matrix Multiplication
#if NOT_EXCLUDED(OP_quantized_matmul)
CUSTOM_OP_IMPL(quantized_matmul, 2, 1, false, 0, 0) {
    auto a = INPUT_VARIABLE(0);
    auto b = INPUT_VARIABLE(1);
    auto c = OUTPUT_VARIABLE(0);

    // For generic implementation, just do regular matmul
    // Platform helpers will do actual quantized computation
    MmulHelper::mmul(a, b, c, 1.0f, 0.0f);

    return Status::OK;
}

DECLARE_SHAPE_FN(quantized_matmul) {
    auto aShape = inputShape->at(0);
    auto bShape = inputShape->at(1);
    auto dtype = ArrayOptions::dataType(aShape);

    auto M = shape::sizeAt(aShape, static_cast<LongType>(0));
    auto K = shape::sizeAt(aShape, static_cast<LongType>(1));
    auto N = shape::sizeAt(bShape, static_cast<LongType>(1));

    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        dtype, 'c', {M, N}));
}

DECLARE_TYPES(quantized_matmul) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}

// llama.cpp-compat name
DECLARE_SYN(quantized_mul_mat, quantized_matmul);
#endif

//////////////////////////////////////////////////////////////////////////
// grouped_query_attention - Grouped Query Attention using FlashAttentionHelper
#if NOT_EXCLUDED(OP_grouped_query_attention)
CUSTOM_OP_IMPL(grouped_query_attention, 3, 1, false, 0, 0) {
    auto query = INPUT_VARIABLE(0);   // [batch, seq_len, num_heads, head_dim]
    auto key = INPUT_VARIABLE(1);     // [batch, kv_len, num_kv_heads, head_dim]
    auto value = INPUT_VARIABLE(2);   // [batch, kv_len, num_kv_heads, head_dim]
    auto output = OUTPUT_VARIABLE(0);

    // Parse configuration
    // T_ARG: scale
    // B_ARG: isCausal
    // I_ARG: numHeads, numKvHeads
    FlashAttentionHelper::Config config;
    config.scale = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0f;
    config.isCausal = block.numB() > 0 ? B_ARG(0) : true;
    config.numHeads = block.getIArguments()->size() > 0 ? INT_ARG(0) : query->sizeAt(2);
    config.numKvHeads = block.getIArguments()->size() > 1 ? INT_ARG(1) : key->sizeAt(2);

    // Use FlashAttentionHelper which handles GQA automatically
    FlashAttentionHelper::forward(query, key, value, output, config, nullptr, nullptr, nullptr, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(grouped_query_attention) {
    auto queryShape = inputShape->at(0);
    const int rank = shape::rank(queryShape);
    REQUIRE_TRUE((rank == 3 || rank == 4) && shape::rank(inputShape->at(1)) == rank &&
                     shape::rank(inputShape->at(2)) == rank, 0,
                 "grouped_query_attention: Q, K and V must share rank 3 or 4");
    std::vector<LongType> outputShape(shape::shapeOf(queryShape), shape::shapeOf(queryShape) + shape::rank(queryShape));
    outputShape.back() = shape::sizeAt(inputShape->at(2), static_cast<LongType>(-1));
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(queryShape),
                                                                       'c', outputShape));
}

DECLARE_TYPES(grouped_query_attention) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
}

// llama.cpp-compat name (head counts derive from input shapes when iArgs are absent)
DECLARE_SYN(gqa_attention, grouped_query_attention);
#endif  // NOT_EXCLUDED(OP_grouped_query_attention)

#if NOT_EXCLUDED(OP_grouped_query_attention_bp)
CUSTOM_OP_IMPL(grouped_query_attention_bp, 4, 3, false, 0, 0) {
    auto query = INPUT_VARIABLE(0);
    auto key = INPUT_VARIABLE(1);
    auto value = INPUT_VARIABLE(2);
    auto gradOutput = INPUT_VARIABLE(3);

    auto gradQ = OUTPUT_VARIABLE(0);
    auto gradK = OUTPUT_VARIABLE(1);
    auto gradV = OUTPUT_VARIABLE(2);

    // Parse configuration
    // T_ARG: scale
    // B_ARG: isCausal
    // I_ARG: numHeads, numKvHeads
    FlashAttentionHelper::Config config;
    config.scale = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0f;
    config.isCausal = block.numB() > 0 ? B_ARG(0) : true;
    config.numHeads = block.getIArguments()->size() > 0 ? INT_ARG(0) : query->sizeAt(2);
    config.numKvHeads = block.getIArguments()->size() > 1 ? INT_ARG(1) : key->sizeAt(2);

    // The backward recomputes P = softmax(scale * Q K^T) with the forward's right-aligned causal
    // mask (row r sees keys up to r + seqKV - seqQ; a fully excluded row has P = 0, so zero
    // gradient and no NaN) from Q/K alone and takes the head counts from the K/V shapes, so it
    // needs neither the forward output nor an LSE - no forward recompute here.
    FlashAttentionHelper::backward(gradOutput, query, key, value, nullptr, nullptr,
                                   gradQ, gradK, gradV, config, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(grouped_query_attention_bp) {
    auto queryShape = inputShape->at(0);
    auto keyShape = inputShape->at(1);
    auto valueShape = inputShape->at(2);

    return SHAPELIST(
        ConstantShapeHelper::getInstance().bufferForShapeInfo(queryShape)->primary(),
        ConstantShapeHelper::getInstance().bufferForShapeInfo(keyShape)->primary(),
        ConstantShapeHelper::getInstance().bufferForShapeInfo(valueShape)->primary());
}

DECLARE_TYPES(grouped_query_attention_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
#endif  // NOT_EXCLUDED(OP_grouped_query_attention_bp)

//////////////////////////////////////////////////////////////////////////
// flash_attention - Memory-efficient attention using FlashAttentionHelper
#if NOT_EXCLUDED(OP_flash_attention)
CUSTOM_OP_IMPL(flash_attention, 3, 1, false, 0, 0) {
    auto query = INPUT_VARIABLE(0);
    auto key = INPUT_VARIABLE(1);
    auto value = INPUT_VARIABLE(2);
    auto output = OUTPUT_VARIABLE(0);

    // Parse configuration
    // T_ARG: scale
    // B_ARG: isCausal
    // I_ARG: numHeads, numKvHeads
    FlashAttentionHelper::Config config;
    config.scale = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0f;  // 0 = auto-compute scale
    config.isCausal = block.numB() > 0 ? B_ARG(0) : true;
    config.numHeads = block.getIArguments()->size() > 0 ? INT_ARG(0) : query->sizeAt(2);
    config.numKvHeads = block.getIArguments()->size() > 1 ? INT_ARG(1) : key->sizeAt(2);

    // Use FlashAttentionHelper for memory-efficient computation
    FlashAttentionHelper::forward(query, key, value, output, config, nullptr, nullptr, nullptr, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(flash_attention) {
    auto queryShape = inputShape->at(0);
    const int rank = shape::rank(queryShape);
    REQUIRE_TRUE((rank == 3 || rank == 4) && shape::rank(inputShape->at(1)) == rank &&
                     shape::rank(inputShape->at(2)) == rank, 0,
                 "flash_attention: Q, K and V must share rank 3 or 4");
    std::vector<LongType> outputShape(shape::shapeOf(queryShape), shape::shapeOf(queryShape) + shape::rank(queryShape));
    outputShape.back() = shape::sizeAt(inputShape->at(2), static_cast<LongType>(-1));
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(queryShape),
                                                                       'c', outputShape));
}

DECLARE_TYPES(flash_attention) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
}
#endif  // NOT_EXCLUDED(OP_flash_attention)

#if NOT_EXCLUDED(OP_flash_attention_bp)
CUSTOM_OP_IMPL(flash_attention_bp, 4, 3, false, 0, 0) {
    auto query = INPUT_VARIABLE(0);
    auto key = INPUT_VARIABLE(1);
    auto value = INPUT_VARIABLE(2);
    auto gradOutput = INPUT_VARIABLE(3);

    // Optional inputs for backward pass
    NDArray* output = block.width() > 4 ? INPUT_VARIABLE(4) : nullptr;
    NDArray* softmaxLse = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;

    auto gradQ = OUTPUT_VARIABLE(0);
    auto gradK = OUTPUT_VARIABLE(1);
    auto gradV = OUTPUT_VARIABLE(2);

    // Parse configuration
    // T_ARG: scale
    // B_ARG: isCausal
    // I_ARG: numHeads, numKvHeads
    FlashAttentionHelper::Config config;
    config.scale = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0f;
    config.isCausal = block.numB() > 0 ? B_ARG(0) : true;
    config.numHeads = block.getIArguments()->size() > 0 ? INT_ARG(0) : query->sizeAt(2);
    config.numKvHeads = block.getIArguments()->size() > 1 ? INT_ARG(1) : key->sizeAt(2);

    // The backward recomputes P = softmax(scale * Q K^T) with the forward's right-aligned causal
    // mask (row r sees keys up to r + seqKV - seqQ; a fully excluded row has P = 0, so zero
    // gradient and no NaN) from Q/K alone, so the optional forward output / LSE inputs are
    // accepted for graph compatibility and never needed - no forward recompute here.
    FlashAttentionHelper::backward(gradOutput, query, key, value, output, softmaxLse,
                                   gradQ, gradK, gradV, config, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(flash_attention_bp) {
    auto queryShape = inputShape->at(0);
    auto keyShape = inputShape->at(1);
    auto valueShape = inputShape->at(2);

    return SHAPELIST(
        ConstantShapeHelper::getInstance().bufferForShapeInfo(queryShape)->primary(),
        ConstantShapeHelper::getInstance().bufferForShapeInfo(keyShape)->primary(),
        ConstantShapeHelper::getInstance().bufferForShapeInfo(valueShape)->primary());
}

DECLARE_TYPES(flash_attention_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
#endif  // NOT_EXCLUDED(OP_flash_attention_bp)

//////////////////////////////////////////////////////////////////////////
// kv_cache_update - KV Cache Update
#if NOT_EXCLUDED(OP_kv_cache_update)
CUSTOM_OP_IMPL(kv_cache_update, 4, 2, false, 0, 0) {
    auto keyCache = INPUT_VARIABLE(0);
    auto valueCache = INPUT_VARIABLE(1);
    auto newKeys = INPUT_VARIABLE(2);
    auto newValues = INPUT_VARIABLE(3);

    auto outputKeyCache = OUTPUT_VARIABLE(0);
    auto outputValueCache = OUTPUT_VARIABLE(1);

    const LongType startPos = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
    REQUIRE_TRUE(startPos >= 0, 0, "kv_cache_update: start position must be nonnegative, got %lld",
                 static_cast<long long>(startPos));

    auto validUpdateShape = [startPos](NDArray* cache, NDArray* fresh) {
        return cache->rankOf() == 4 && fresh->rankOf() == 4 && cache->sizeAt(0) == fresh->sizeAt(0) &&
               cache->sizeAt(2) == fresh->sizeAt(2) && cache->sizeAt(3) == fresh->sizeAt(3) &&
               startPos + fresh->sizeAt(1) <= cache->sizeAt(1);
    };
    REQUIRE_TRUE(validUpdateShape(keyCache, newKeys), 0,
                 "kv_cache_update: key input shapes/range must be rank-4, match batch/heads/headDim and fit cache");
    REQUIRE_TRUE(validUpdateShape(valueCache, newValues), 0,
                 "kv_cache_update: value input shapes/range must be rank-4, match batch/heads/headDim and fit cache");

    auto updateCache = [startPos](NDArray* cache, NDArray* fresh, NDArray* output) {
        // Preserve each cache's storage dtype; NDArray::assign performs the
        // dtype conversion through the normal backend-aware copy path.
        output->assign(cache);
        if (fresh->sizeAt(1) == 0) return;
        const std::vector<LongType> ranges{0, cache->sizeAt(0), startPos, startPos + fresh->sizeAt(1),
                                           0, cache->sizeAt(2), 0, cache->sizeAt(3)};
        NDArray* outputWindow = (*output)(ranges, true);
        outputWindow->assign(fresh);
        delete outputWindow;
    };
    updateCache(keyCache, newKeys, outputKeyCache);
    updateCache(valueCache, newValues, outputValueCache);

    return Status::OK;
}

DECLARE_SHAPE_FN(kv_cache_update) {
    auto keyCacheShape = inputShape->at(0);
    auto valueCacheShape = inputShape->at(1);

    return SHAPELIST(
        ConstantShapeHelper::getInstance().bufferForShapeInfo(keyCacheShape)->primary(),
        ConstantShapeHelper::getInstance().bufferForShapeInfo(valueCacheShape)->primary());
}

DECLARE_TYPES(kv_cache_update) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    // Not OP_TRAIT_VALUE_DEPENDENT_SHAPE: the shape fn returns the cache shapes
    // unchanged (startPos only selects rows), so the output shape never depends on
    // input values — same as paged_kv_append.
    getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}
#endif

//////////////////////////////////////////////////////////////////////////
// apply_alibi - ALiBi Position Encoding
#if NOT_EXCLUDED(OP_apply_alibi)
CUSTOM_OP_IMPL(apply_alibi, 1, 1, false, 0, 0) {
    auto scores = INPUT_VARIABLE(0);  // [batch, num_heads, seq_len, kv_len]
    auto output = OUTPUT_VARIABLE(0);

    // numHeads defaults to the heads extent; a larger count would address rows past the last score.
    const LongType numHeads = block.getIArguments()->size() > 0 ? INT_ARG(0) : scores->sizeAt(1);

    REQUIRE_TRUE(scores->rankOf() == 4, 0, "apply_alibi: scores must be rank 4 [batch, heads, seq, kv], got rank %i",
                 scores->rankOf());
    REQUIRE_TRUE(output->isSameShape(scores), 0, "apply_alibi: output shape %s must be the scores shape %s",
                 ShapeUtils::shapeAsString(output).c_str(), ShapeUtils::shapeAsString(scores).c_str());
    REQUIRE_TRUE(numHeads >= 0 && numHeads <= scores->sizeAt(1), 0,
                 "apply_alibi: numHeads %lld must lie in [0, %lld], the scores' heads extent", (long long)numHeads,
                 (long long)scores->sizeAt(1));

    // Row r of the scores takes head r % numHeads while r < batch * numHeads, and rows past them are
    // copied: the positionBiasProgram of the apply_alibi KernelSpec row (graph/kernelspec/RotationContract.h).
    helpers::applyAlibi(block.launchContext(), scores, output, numHeads);

    return Status::OK;
}

DECLARE_SHAPE_FN(apply_alibi) {
    auto scoresShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(scoresShape)->primary());
}

DECLARE_TYPES(apply_alibi) {
    // The helpers read the scores and write the output with one element type.
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->setSameMode(true);
    getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
}

// llama.cpp-compat name (uses standard per-head ALiBi slopes; the old llamacpp
// scalar-slope T arg is intentionally not honored)
DECLARE_SYN(alibi_position_bias, apply_alibi);
#endif

//////////////////////////////////////////////////////////////////////////
// sliding_window_attention - Sliding Window Attention using FlashAttentionHelper
#if NOT_EXCLUDED(OP_sliding_window_attention)
CUSTOM_OP_IMPL(sliding_window_attention, 3, 1, false, 0, 0) {
    auto query = INPUT_VARIABLE(0);
    auto key = INPUT_VARIABLE(1);
    auto value = INPUT_VARIABLE(2);
    auto output = OUTPUT_VARIABLE(0);

    // Parse configuration
    FlashAttentionHelper::Config config;
    config.windowSize = block.getIArguments()->size() > 0 ? INT_ARG(0) : 4096;
    config.numHeads = block.getIArguments()->size() > 1 ? INT_ARG(1) : query->sizeAt(2);
    config.numKvHeads = block.getIArguments()->size() > 2 ? INT_ARG(2) : config.numHeads;
    config.scale = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0f;
    config.isCausal = true;  // Sliding window is typically causal

    // Use FlashAttentionHelper which handles sliding window via windowSize config
    FlashAttentionHelper::forward(query, key, value, output, config, nullptr, nullptr, nullptr, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(sliding_window_attention) {
    auto queryShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(queryShape)->primary());
}

DECLARE_TYPES(sliding_window_attention) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
}
#endif

//////////////////////////////////////////////////////////////////////////
// swish_mul - SwiGLU component: swish(x) * y
#if NOT_EXCLUDED(OP_swish_mul)
CONFIGURABLE_OP_IMPL(swish_mul, 2, 1, true, 0, 0) {
    auto x = INPUT_VARIABLE(0);  // Input for swish activation
    auto y = INPUT_VARIABLE(1);  // Gate tensor
    auto output = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(x->dataType() == output->dataType(), 0,
        "swish_mul: input x dtype (%s) != output dtype (%s). "
        "x shape=%s y dtype=%s y shape=%s output shape=%s",
        DataTypeUtils::asString(x->dataType()).c_str(),
        DataTypeUtils::asString(output->dataType()).c_str(),
        ShapeUtils::shapeAsString(x).c_str(),
        DataTypeUtils::asString(y->dataType()).c_str(),
        ShapeUtils::shapeAsString(y).c_str(),
        ShapeUtils::shapeAsString(output).c_str());

    // The configurable op's output has x's shape; y can broadcast into it.
    REQUIRE_TRUE(y->rankOf() <= x->rankOf(), 0, "swish_mul: y must broadcast into x");
    for (int dim = 0; dim < y->rankOf(); ++dim) {
        REQUIRE_TRUE(y->sizeAt(dim) == 1 ||
                     y->sizeAt(dim) == x->sizeAt(dim + x->rankOf() - y->rankOf()),
                     0, "swish_mul: y must broadcast into x");
    }
    // Shared Swish owns the activation precision. The fused helper preserves
    // its storage round in registers before the separately promoted multiply.
    helpers::siluAndMul(block.launchContext(), x, y, output);

    return Status::OK;
}

DECLARE_TYPES(swish_mul) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}
#endif  // NOT_EXCLUDED(OP_swish_mul)

#if NOT_EXCLUDED(OP_swish_mul_bp)
CONFIGURABLE_OP_IMPL(swish_mul_bp, 3, 2, true, 0, 0) {
    auto x = INPUT_VARIABLE(0);
    auto y = INPUT_VARIABLE(1);
    auto gradOut = INPUT_VARIABLE(2);
    auto gradX = OUTPUT_VARIABLE(0);
    auto gradY = OUTPUT_VARIABLE(1);

    // Forward: out = silu(x) * y, y broadcast into x's shape. With s = sigmoid(x):
    //   dL/dx = dL/dout * y * s * (1 + x * (1 - s))
    //   dL/dy = dL/dout * x * s, summed over the axes y was broadcast along.
    REQUIRE_TRUE(gradOut->isSameShape(x), 0, "swish_mul_bp: dL/dout shape %s must be x's shape %s",
                 ShapeUtils::shapeAsString(gradOut).c_str(), ShapeUtils::shapeAsString(x).c_str());
    REQUIRE_TRUE(gradX->isSameShape(x) && gradY->isSameShape(y), 0,
                 "swish_mul_bp: dL/dx shape %s and dL/dy shape %s must be x's %s and y's %s",
                 ShapeUtils::shapeAsString(gradX).c_str(), ShapeUtils::shapeAsString(gradY).c_str(),
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str());
    REQUIRE_TRUE(y->rankOf() <= x->rankOf(), 0, "swish_mul_bp: y must broadcast into x");
    for (int dim = 0; dim < y->rankOf(); ++dim) {
        REQUIRE_TRUE(y->sizeAt(dim) == 1 ||
                     y->sizeAt(dim) == x->sizeAt(dim + x->rankOf() - y->rankOf()),
                     0, "swish_mul_bp: y must broadcast into x");
    }
    if (x->isEmpty()) {
        // No element of x reaches y, so y's gradient is an empty sum.
        if (!gradY->isEmpty()) gradY->nullify();
        return Status::OK;
    }

    // The fused derivative computes in AggregateType and rounds once at each store, with every
    // operand at dL/dout's shape and x, y and both gradients in one dtype. Otherwise it runs on
    // copies in FLOAT32 or DOUBLE, which is its own accumulation type there, so the stores into
    // the copies are exact and the one rounding is into each gradient's dtype.
    const DataType type = x->dataType();
    if (y->isSameShape(x) && y->dataType() == type && gradX->dataType() == type && gradY->dataType() == type) {
        helpers::siluAndMulBackward(block.launchContext(), x, y, gradOut, gradX, gradY);
        return Status::OK;
    }

    // ADR-0166: swish_mul_bp's inputs are {ALL_FLOATS}-only (DECLARE_TYPES(swish_mul_bp) below),
    // so DataTypeUtils::accumulatorType on the pairwise-joined type gives the identical
    // DOUBLE-if-any-input-is-DOUBLE-else-FLOAT32 answer the hand-rolled anyDouble chain computed,
    // through the one canonical join instead of a local copy.
    DataType calcType = DataTypeUtils::pickPairwiseResultType(type, y->dataType());
    calcType = DataTypeUtils::pickPairwiseResultType(calcType, gradOut->dataType());
    calcType = DataTypeUtils::accumulatorType(calcType);
    std::vector<LongType> shape(x->shapeOf(), x->shapeOf() + x->rankOf());
    // Heap arrays retired behind the kernels that read them: a stack array's destructor would hand its storage back
    // to the pool while that work is still queued on the op's stream.
    NDArray* gate = new NDArray('c', shape, calcType, block.launchContext());
    NDArray* up = new NDArray('c', shape, calcType, block.launchContext());
    gate->assign(x);
    y->tile(*up);
    // In place: gate becomes dL/dx and up dL/dy before the broadcast sum.
    helpers::siluAndMulBackward(block.launchContext(), gate, up, gradOut, gate, up);
    gradX->assign(gate);

    const std::vector<LongType> axes = ShapeUtils::evalBroadcastBackwardAxis(y->shapeInfo(), gradOut->shapeInfo());
    if (axes.empty()) {
        gradY->assign(up);
    } else {
        NDArray* summed = up->reduceAlongDimension(reduce::Sum, &axes);
        gradY->assign(summed);
        MmulHelper::deleteTemporary(summed);
    }
    MmulHelper::deleteTemporary(gate);
    MmulHelper::deleteTemporary(up);

    return Status::OK;
}

DECLARE_TYPES(swish_mul_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
#endif  // NOT_EXCLUDED(OP_swish_mul_bp)

//////////////////////////////////////////////////////////////////////////
// fused_gemm_swiglu - Fused GatedMLP: silu(X @ W_gate) * (X @ W_up)
// Eliminates one read of X from HBM by computing both GEMMs on the same input.
// For now, implemented as two matmuls + swish_mul. The CUDA kernel fusion
// (concatenated GEMM) will be added as a platform-specific op.
#if NOT_EXCLUDED(OP_fused_gemm_swiglu)
CUSTOM_OP_IMPL(fused_gemm_swiglu, 3, 1, false, 0, 0) {
    auto x = INPUT_VARIABLE(0);       // [..., K] input activations (rank >= 2)
    auto wGate = INPUT_VARIABLE(1);   // [K, N] gate weight matrix
    auto wUp = INPUT_VARIABLE(2);     // [K, N] up weight matrix
    auto output = OUTPUT_VARIABLE(0); // [..., N]

    const bool hasSkipRms = block.width() == 5;
    REQUIRE_TRUE(block.width() == 3 || hasSkipRms, 0,
                 "fused_gemm_swiglu: expected 3 inputs (x, wGate, wUp) or 5 inputs (x, wGate, wUp, skip, gamma), got %lu",
                 (unsigned long)block.width());
    NDArray* skip = hasSkipRms ? INPUT_VARIABLE(3) : nullptr;
    NDArray* gamma = hasSkipRms ? INPUT_VARIABLE(4) : nullptr;
    const bool emitHidden = hasSkipRms && block.numB() > 0 && B_ARG(0);
    NDArray* hiddenOut = (emitHidden && block.outputWidth() >= 2) ? OUTPUT_VARIABLE(1) : nullptr;
    const double epsilon = block.numT() > 0 ? T_ARG(0) : 1e-5;
    const bool transposeB = block.numI() > 0 && INT_ARG(0) != 0;

    REQUIRE_TRUE(x->rankOf() >= 2, 0, "fused_gemm_swiglu: input must be rank >= 2, got %d", x->rankOf());
    REQUIRE_TRUE(wGate->rankOf() == 2, 0, "fused_gemm_swiglu: wGate must be rank 2, got %d", wGate->rankOf());
    REQUIRE_TRUE(wUp->rankOf() == 2, 0, "fused_gemm_swiglu: wUp must be rank 2, got %d", wUp->rankOf());
    if (hasSkipRms) {
        validateRmsShapes(x->shapeInfo(), gamma->shapeInfo(), epsilon);
        REQUIRE_TRUE(skip->isSameShape(x) && skip->dataType() == x->dataType(), 0,
                     "fused_gemm_swiglu: skip must match x shape and dtype");
        if (hiddenOut != nullptr) {
            REQUIRE_TRUE(hiddenOut->isSameShape(x) && hiddenOut->dataType() == x->dataType(), 0,
                         "fused_gemm_swiglu: hiddenOut must match x shape and dtype");
        }
    }

    auto K = x->sizeAt(-1);
    auto N = transposeB ? wGate->sizeAt(0) : wGate->sizeAt(1);
    if (transposeB) {
        REQUIRE_TRUE(wGate->sizeAt(1) == K && wUp->sizeAt(0) == N && wUp->sizeAt(1) == K, 0,
                     "fused_gemm_swiglu (transposeB): weight shape mismatch for K=%lld, N=%lld",
                     (long long)K, (long long)N);
    }

    // Compute flattened M without allocating a view yet so decode/MTP/prefill fast paths
    // can run directly without temporary tensors.
    sd::LongType M = 1;
    for (int d = 0; d < x->rankOf() - 1; d++)
        M *= x->sizeAt(d);

    if (transposeB) {
        if (helpers::tryFusedGemmSwiGLUSerialFma(block.launchContext(), x, wGate, wUp, output,
                                                 skip, gamma, hiddenOut, epsilon)) {
            return Status::OK;
        }
    } else if (M == 1 && helpers::tryFusedGemvSwiGLU(block.launchContext(), x, wGate, wUp, output,
                                                     skip, gamma, hiddenOut, epsilon)) {
        return Status::OK;
    }

    NDArray* xEffective = x;
    NDArray* normTmp = nullptr;
    if (hasSkipRms) {
        std::vector<sd::LongType> xShapeVec(x->shapeOf(), x->shapeOf() + x->rankOf());
        normTmp = NDArrayFactory::create_('c', xShapeVec, x->dataType(), block.launchContext());
        helpers::skipRmsNorm(block.launchContext(), x, skip, gamma, nullptr, normTmp, hiddenOut, epsilon);
        xEffective = normTmp;
    }

    // For rank > 2, flatten leading dims into M so we can do rank-2 matmul
    NDArray* xFlat = nullptr;
    bool needReshape = xEffective->rankOf() > 2;
    if (needReshape) {
        std::vector<sd::LongType> flatShape = {M, K};
        auto xReshaped = xEffective->reshape('c', flatShape, false);
        xFlat = xReshaped;
    } else {
        xFlat = xEffective;
    }

    // Allocate C-order temporaries matching flat shape [M, N]
    std::vector<sd::LongType> outFlatShape = {M, N};
    auto gate = NDArrayFactory::create_('c', outFlatShape, output->dataType(), block.launchContext());
    auto up   = NDArrayFactory::create_('c', outFlatShape, output->dataType(), block.launchContext());

    // gate = X @ W_gate(^T), up = X @ W_up(^T)
    if (transposeB) {
        auto* wGateT = wGate->transpose();
        auto* wUpT   = wUp->transpose();
        MmulHelper::mmul(xFlat, wGateT, gate, 1.0, 0.0);
        MmulHelper::mmul(xFlat, wUpT,   up,   1.0, 0.0);
        MmulHelper::deleteTemporary(wGateT);
        MmulHelper::deleteTemporary(wUpT);
    } else {
        MmulHelper::mmul(xFlat, wGate, gate, 1.0, 0.0);
        MmulHelper::mmul(xFlat, wUp,   up,   1.0, 0.0);
    }

    if (needReshape)
        MmulHelper::deleteTemporary(xFlat);
    if (normTmp != nullptr)
        MmulHelper::deleteTemporary(normTmp);

    // silu(gate) * up into gate, through the shared SwiGLU helper swish_mul and
    // fused_rms_norm_swiglu use: Swish rounds to storage once, then the promoted
    // multiply rounds once. A stored sigmoid intermediate would round a third time.
    helpers::siluAndMul(block.launchContext(), gate, up, gate);
    MmulHelper::deleteTemporary(up);

    // Copy C-order flat result [M,N] to output [...,N].
    // Both are C-order with the same total elements, so assign handles it.
    output->assign(gate);
    MmulHelper::deleteTemporary(gate);

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_gemm_swiglu) {
    auto xShape = inputShape->at(0);
    auto wGateShape = inputShape->at(1);
    auto xRank = shape::rank(xShape);
    const bool transposeB = block.numI() > 0 && INT_ARG(0) != 0;
    auto N = transposeB ? shape::shapeOf(wGateShape)[0] : shape::shapeOf(wGateShape)[1];
    auto dtype = ArrayOptions::dataType(xShape);

    // Output shape: leading dims from x + N from weight
    std::vector<sd::LongType> outShape;
    for (int d = 0; d < xRank - 1; d++)
        outShape.push_back(shape::shapeOf(xShape)[d]);
    outShape.push_back(N);

    auto outShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', outShape);
    if (inputShape->size() == 5 && block.numB() > 0 && B_ARG(0)) {
        std::vector<sd::LongType> hiddenShape(shape::shapeOf(xShape), shape::shapeOf(xShape) + xRank);
        auto hiddenShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', hiddenShape);
        return SHAPELIST(outShapeInfo, hiddenShapeInfo);
    }
    return SHAPELIST(outShapeInfo);
}

DECLARE_TYPES(fused_gemm_swiglu) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif  // NOT_EXCLUDED(OP_fused_gemm_swiglu)

#if NOT_EXCLUDED(OP_fused_gemm_swiglu_bp)
CUSTOM_OP_IMPL(fused_gemm_swiglu_bp, 4, 3, false, 0, 0) {
    auto x = INPUT_VARIABLE(0);       // [..., K]
    auto wGate = INPUT_VARIABLE(1);   // [K, N]
    auto wUp = INPUT_VARIABLE(2);     // [K, N]
    auto gradOut = INPUT_VARIABLE(3); // [..., N]
    auto dX = OUTPUT_VARIABLE(0);     // [..., K]
    auto dWGate = OUTPUT_VARIABLE(1); // [K, N]
    auto dWUp = OUTPUT_VARIABLE(2);   // [K, N]

    auto K = x->sizeAt(-1);
    auto N = wGate->sizeAt(1);

    // Flatten leading dims for rank > 2
    NDArray* xFlat = nullptr;
    NDArray* gradFlat = nullptr;
    sd::LongType M = 1;
    bool needReshape = x->rankOf() > 2;
    if (needReshape) {
        for (int d = 0; d < x->rankOf() - 1; d++)
            M *= x->sizeAt(d);
        std::vector<sd::LongType> flatX = {M, K};
        std::vector<sd::LongType> flatG = {M, N};
        xFlat = x->reshape('c', flatX);
        gradFlat = gradOut->reshape('c', flatG);
    } else {
        xFlat = x;
        gradFlat = gradOut;
        M = x->sizeAt(0);
    }

    // Recompute forward intermediates, both in the wider of the two products'
    // matmul output types: the shared derivative below takes gate, up and both
    // gradients in one dtype, so a mixed wGate/wUp pair widens rather than throws.
    const DataType gateUpType = helpers::matmulOutputType(helpers::matmulOutputType(xFlat->dataType(), wGate->dataType()),
                                                          helpers::matmulOutputType(xFlat->dataType(), wUp->dataType()));
    std::vector<sd::LongType> flatGateShape = {M, N};
    auto gate = new NDArray('c', flatGateShape, gateUpType, x->getContext());
    auto up = new NDArray('c', flatGateShape, gateUpType, x->getContext());
    MmulHelper::mmul(xFlat, wGate, gate, 1.0, 0.0);
    MmulHelper::mmul(xFlat, wUp, up, 1.0, 0.0);

    // d_gate and d_up through the shared SwiGLU derivative swish_mul_bp and
    // fused_rms_norm_swiglu_bp use: computed in AggregateType, rounded once at
    // each store, instead of rounding every sigmoid/product intermediate.
    auto dGateVal = new NDArray('c', flatGateShape, gateUpType, x->getContext());
    auto dUpVal = new NDArray('c', flatGateShape, gateUpType, x->getContext());
    helpers::siluAndMulBackward(block.launchContext(), gate, up, gradFlat, dGateVal, dUpVal);

    // d_W_gate = xFlat^T @ d_gate
    MmulHelper::matmul(xFlat, dGateVal, dWGate, true, false, 1.0, 0.0);

    // d_W_up = xFlat^T @ d_up
    MmulHelper::matmul(xFlat, dUpVal, dWUp, true, false, 1.0, 0.0);

    // d_x = d_gate @ W_gate^T + d_up @ W_up^T, then reshape back
    std::vector<sd::LongType> flatDxShape = {M, K};
    auto dXFlat = new NDArray('c', flatDxShape, x->dataType(), x->getContext());
    MmulHelper::matmul(dGateVal, const_cast<NDArray*>(wGate), dXFlat, false, true, 1.0, 0.0);
    auto dXUp = new NDArray('c', flatDxShape, x->dataType(), x->getContext());
    MmulHelper::matmul(dUpVal, const_cast<NDArray*>(wUp), dXUp, false, true, 1.0, 0.0);
    *dXFlat += *dXUp;

    if (needReshape) {
        auto dxShapePtr = dX->getShapeAsVector();
        auto reshaped = dXFlat->reshape('c', *dxShapePtr);
        dX->assign(reshaped);
        MmulHelper::deleteTemporary(reshaped);
        delete dxShapePtr;
    } else {
        dX->assign(dXFlat);
    }
    MmulHelper::deleteTemporary(dXFlat);
    MmulHelper::deleteTemporary(dXUp);

    MmulHelper::deleteTemporary(dGateVal);
    MmulHelper::deleteTemporary(dUpVal);
    MmulHelper::deleteTemporary(gate);
    MmulHelper::deleteTemporary(up);

    if (needReshape) {
        MmulHelper::deleteTemporary(xFlat);
        MmulHelper::deleteTemporary(gradFlat);
    }

    return Status::OK;
}

DECLARE_SHAPE_FN(fused_gemm_swiglu_bp) {
    auto xShape = inputShape->at(0);
    auto wGateShape = inputShape->at(1);
    auto wUpShape = inputShape->at(2);

    auto dXShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(xShape), 'c', shape::rank(xShape), shape::shapeOf(xShape));
    auto dWGateShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(wGateShape), 'c', shape::rank(wGateShape), shape::shapeOf(wGateShape));
    auto dWUpShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(wUpShape), 'c', shape::rank(wUpShape), shape::shapeOf(wUpShape));

    return SHAPELIST(dXShape, dWGateShape, dWUpShape);
}

DECLARE_TYPES(fused_gemm_swiglu_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif  // NOT_EXCLUDED(OP_fused_gemm_swiglu_bp)

//////////////////////////////////////////////////////////////////////////
// rms_norm_linear - Fused RMSNorm + Linear: matmul(rms_norm(x, gamma, eps), W)
// Single-pass kernel computes both the normalization and linear projection,
// eliminating the intermediate normalized tensor from HBM.
// For now, implemented as rms_norm + matmul. The CUDA kernel with joint
// Σx² and Σx·W accumulation will be added as a platform-specific op.
#if NOT_EXCLUDED(OP_rms_norm_linear)
CUSTOM_OP_IMPL(rms_norm_linear, 3, 1, false, 0, 0) {
    auto x = INPUT_VARIABLE(0);       // [..., K] input (rank >= 2)
    auto gamma = INPUT_VARIABLE(1);   // [K] scale
    auto w = INPUT_VARIABLE(2);       // [K, N] weight matrix
    auto output = OUTPUT_VARIABLE(0); // [..., N]

    const bool hasSkip = block.width() == 4;
    NDArray* skip = hasSkip ? INPUT_VARIABLE(3) : nullptr;
    const bool emitHidden = hasSkip && block.numB() > 0 && B_ARG(0);
    NDArray* hiddenOut = (emitHidden && block.outputWidth() >= 2) ? OUTPUT_VARIABLE(1) : nullptr;
    double epsilon = block.getTArguments()->size() > 0 ? T_ARG(0) : 1e-6f;

    REQUIRE_TRUE(block.width() == 3 || hasSkip, 0,
                 "rms_norm_linear: expected 3 inputs (input, gamma, weight) or 4 inputs (input, gamma, weight, skip)");
    validateRmsShapes(x->shapeInfo(), gamma->shapeInfo(), epsilon);
    REQUIRE_TRUE(rmsFloatingType(w->dataType()) && output->dataType() == x->dataType(), 0,
                 "rms_norm_linear: weight must be floating and output dtype must match input");
    REQUIRE_TRUE(x->rankOf() >= 2, 0, "rms_norm_linear: input must be rank >= 2, got %d", x->rankOf());
    REQUIRE_TRUE(gamma->rankOf() == 1, 0, "rms_norm_linear: gamma must be rank 1, got %d", gamma->rankOf());
    REQUIRE_TRUE(w->rankOf() == 2, 0, "rms_norm_linear: weight must be rank 2, got %d", w->rankOf());
    if (hasSkip) {
        REQUIRE_TRUE(skip->isSameShape(x) && skip->dataType() == x->dataType(), 0,
                     "rms_norm_linear: skip must match input shape and dtype");
        if (hiddenOut != nullptr) {
            REQUIRE_TRUE(hiddenOut->isSameShape(x) && hiddenOut->dataType() == x->dataType(), 0,
                         "rms_norm_linear: hiddenOut must match input shape and dtype");
        }
    }

    const auto K = x->sizeAt(-1);
    REQUIRE_TRUE(K > 0, 0, "rms_norm_linear: normalized feature dimension must be positive");
    REQUIRE_TRUE(output->rankOf() == x->rankOf() && output->sizeAt(-1) == w->sizeAt(1), 0,
                 "rms_norm_linear: incorrect output shape");
    for (int d = 0; d < x->rankOf() - 1; ++d) {
        REQUIRE_TRUE(output->sizeAt(d) == x->sizeAt(d), 0, "rms_norm_linear: output batch dimensions differ");
    }
    REQUIRE_TRUE(gamma->lengthOf() == K, 0,
                 "rms_norm_linear: gamma length must match input's last dimension, got %lld vs %lld",
                 (long long)gamma->lengthOf(), (long long)K);
    REQUIRE_TRUE(w->sizeAt(0) == K, 0,
                 "rms_norm_linear: weight rows must match input's last dimension, got %lld vs %lld",
                 (long long)w->sizeAt(0), (long long)K);

    if (output->isEmpty()) return Status::OK;

    // Helpers preserve the input/output dtype while reading floating gamma and
    // weight arrays in their native dtypes, so no op-level casts are needed.

    // For rank-3+ inputs, flatten leading dims to rank-2 for the helper
    if (x->rankOf() > 2) {
        auto M = x->lengthOf() / K;
        auto N = w->sizeAt(1);
        std::vector<sd::LongType> xShape2d = {M, K};
        std::vector<sd::LongType> outShape2d = {M, N};
        auto x2d = x->reshape('c', xShape2d, false);
        auto out2d = output->reshape('c', outShape2d, false);
        NDArray* skip2d = skip != nullptr ? skip->reshape('c', xShape2d, false) : nullptr;
        NDArray* hidden2d = hiddenOut != nullptr ? hiddenOut->reshape('c', xShape2d, false) : nullptr;
        const bool directWrite = out2d->dataBuffer() == output->dataBuffer();
        const bool directHiddenWrite = (hidden2d == nullptr) || (hidden2d->dataBuffer() == hiddenOut->dataBuffer());
        helpers::rmsNormLinear(block.launchContext(), x2d, gamma, w, out2d, epsilon, skip2d, hidden2d);
        if (!directWrite) {
            auto outShape = output->getShapeAsVector();
            auto reshaped = out2d->reshape('c', *outShape, false);
            output->assign(reshaped);
            MmulHelper::deleteTemporary(reshaped);
            delete outShape;
        }
        if (hidden2d != nullptr && !directHiddenWrite) {
            auto hiddenShape = hiddenOut->getShapeAsVector();
            auto reshaped = hidden2d->reshape('c', *hiddenShape, false);
            hiddenOut->assign(reshaped);
            MmulHelper::deleteTemporary(reshaped);
            delete hiddenShape;
        }
        if (hidden2d != nullptr) MmulHelper::deleteTemporary(hidden2d);
        if (skip2d != nullptr) MmulHelper::deleteTemporary(skip2d);
        MmulHelper::deleteTemporary(x2d);
        MmulHelper::deleteTemporary(out2d);
    } else {
        helpers::rmsNormLinear(block.launchContext(), x, gamma, w, output, epsilon, skip, hiddenOut);
    }

    return Status::OK;
}

DECLARE_SHAPE_FN(rms_norm_linear) {
    const bool hasSkip = inputShape->size() == 4;
    REQUIRE_TRUE(inputShape->size() == 3 || hasSkip, 0,
                 "rms_norm_linear: expected 3 inputs (input, gamma, weight) or 4 inputs (input, gamma, weight, skip)");
    auto xShape = inputShape->at(0);
    auto wShape = inputShape->at(2);
    validateRmsShapes(xShape, inputShape->at(1), block.numT() > 0 ? T_ARG(0) : 1e-6f);
    REQUIRE_TRUE(shape::rank(xShape) >= 2 && shape::rank(wShape) == 2, 0,
                 "rms_norm_linear: input must have rank >= 2 and weight rank 2");
    REQUIRE_TRUE(shape::sizeAt(xShape, shape::rank(xShape) - 1) > 0, 0,
                 "rms_norm_linear: normalized feature dimension must be positive");
    REQUIRE_TRUE(rmsFloatingType(ArrayOptions::dataType(wShape)) &&
                 shape::sizeAt(wShape, 0) == shape::sizeAt(xShape, shape::rank(xShape) - 1), 0,
                 "rms_norm_linear: weight dtype or contracted dimension is invalid");

    auto xRank = shape::rank(xShape);
    auto N = shape::shapeOf(wShape)[1];
    auto dtype = ArrayOptions::dataType(xShape);

    // Preserve all leading dims, replace last dim with N
    // e.g. [B, S, K] @ [K, N] -> [B, S, N]
    //      [M, K] @ [K, N] -> [M, N]
    std::vector<sd::LongType> outShape;
    for (int i = 0; i < xRank - 1; i++) {
        outShape.push_back(shape::shapeOf(xShape)[i]);
    }
    outShape.push_back(N);

    auto outShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', xRank, outShape.data(),
        shape::isEmptyConst(xShape) || shape::isEmptyConst(wShape) ? ARRAY_EMPTY : 0);
    if (hasSkip && block.numB() > 0 && B_ARG(0)) {
        std::vector<sd::LongType> hiddenShape(shape::shapeOf(xShape), shape::shapeOf(xShape) + xRank);
        auto hiddenShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(
            dtype, 'c', xRank, hiddenShape.data(), shape::isEmptyConst(xShape) ? ARRAY_EMPTY : 0);
        return SHAPELIST(outShapeInfo, hiddenShapeInfo);
    }
    return SHAPELIST(outShapeInfo);
}

DECLARE_TYPES(rms_norm_linear) {
  getOpDescriptor()->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif  // NOT_EXCLUDED(OP_rms_norm_linear)

#if NOT_EXCLUDED(OP_rms_norm_linear_bp)
CUSTOM_OP_IMPL(rms_norm_linear_bp, 4, 3, false, 0, 0) {
    auto x = INPUT_VARIABLE(0);       // [M, K]
    auto gamma = INPUT_VARIABLE(1);   // [K]
    auto w = INPUT_VARIABLE(2);       // [K, N]
    auto gradOut = INPUT_VARIABLE(3); // [M, N]
    auto dX = OUTPUT_VARIABLE(0);     // [M, K]
    auto dGamma = OUTPUT_VARIABLE(1); // [K]
    auto dW = OUTPUT_VARIABLE(2);     // [K, N]

    double epsilon = block.getTArguments()->size() > 0 ? T_ARG(0) : 1e-6;

    // Step 1: Recompute normalized = rms_norm(x, gamma, eps)
    auto K = x->sizeAt(-1);
    std::vector<LongType> lastDim = {x->rankOf() - 1};

    NDArray* xSquared = (*x) * (*x);
    NDArray* meanSquared = xSquared->reduceAlongDimension(reduce::Mean, &lastDim, true);
    MmulHelper::deleteTemporary(xSquared);
    NDArray* meanPlusEps = (*meanSquared) + epsilon;
    MmulHelper::deleteTemporary(meanSquared);
    NDArray* sqrtVal = meanPlusEps->transform(transform::Sqrt);
    MmulHelper::deleteTemporary(meanPlusEps);
    NDArray* rsqrtVal = sqrtVal->transform(transform::Reciprocal);
    MmulHelper::deleteTemporary(sqrtVal);
    NDArray* normalized = (*x) * (*rsqrtVal);  // x * rsqrt(mean(x^2) + eps)
    NDArray* scaled = (*normalized) * (*gamma); // normalized * gamma

    // Step 2: mmul backward
    // d_normalized_scaled = gradOut @ W^T
    auto dScaled = new NDArray(x->shapeInfo(), false, x->getContext());
    MmulHelper::matmul(gradOut, const_cast<NDArray*>(w), dScaled, false, true, 1.0, 0.0);

    // d_W = scaled^T @ gradOut, summed over every leading position. For rank > 2 the leading dims are flattened first:
    // two rank-3 operands would be a batched product with a [B, K, N] result, not dW's [K, N].
    if (x->rankOf() > 2) {
        const LongType flatRows = x->lengthOf() / K;
        std::vector<LongType> flatScaledShape = {flatRows, K};
        std::vector<LongType> flatGradShape = {flatRows, w->sizeAt(1)};
        NDArray* scaledFlat = scaled->reshape('c', flatScaledShape);
        NDArray* gradOutFlat = gradOut->reshape('c', flatGradShape);
        MmulHelper::matmul(scaledFlat, gradOutFlat, dW, true, false, 1.0, 0.0);
        MmulHelper::deleteTemporary(scaledFlat);
        MmulHelper::deleteTemporary(gradOutFlat);
    } else {
        MmulHelper::matmul(scaled, gradOut, dW, true, false, 1.0, 0.0);
    }
    MmulHelper::deleteTemporary(scaled);

    // Step 3: rms_norm backward (gamma scaling)
    // d_normalized = d_scaled / gamma (element-wise, broadcast along last dim)
    // But actually d_scaled = d(normalized * gamma) so d_normalized = d_scaled * gamma
    // and d_gamma = sum(d_scaled * normalized, axis=0..rank-2)
    NDArray* dNormalized = (*dScaled) * (*gamma);
    // d_gamma = sum over batch dims of (d_scaled * normalized)
    NDArray* dGammaFull = (*dScaled) * (*normalized);
    MmulHelper::deleteTemporary(dScaled);

    if (x->rankOf() > 1) {
        std::vector<LongType> batchDims;
        for (int d = 0; d < x->rankOf() - 1; d++) batchDims.push_back(d);
        NDArray* dGammaReduced = dGammaFull->reduceAlongDimension(reduce::Sum, &batchDims, false);
        dGamma->assign(dGammaReduced);
        MmulHelper::deleteTemporary(dGammaReduced);
    } else {
        dGamma->assign(dGammaFull);
    }
    MmulHelper::deleteTemporary(dGammaFull);

    // Step 4: rms_norm backward (input gradient)
    // normalized = x * rsqrt, so d_x involves the rsqrt derivative
    // d_x = rsqrt * (d_normalized - normalized * mean(d_normalized * normalized))
    NDArray* dnTimesNorm = (*dNormalized) * (*normalized);
    NDArray* meanDnNorm = dnTimesNorm->reduceAlongDimension(reduce::Mean, &lastDim, true);
    MmulHelper::deleteTemporary(dnTimesNorm);

    NDArray* correction = (*normalized) * (*meanDnNorm);
    MmulHelper::deleteTemporary(meanDnNorm);
    NDArray* adjusted = (*dNormalized) - (*correction);
    MmulHelper::deleteTemporary(correction);
    MmulHelper::deleteTemporary(dNormalized);

    NDArray* dXCalc = (*adjusted) * (*rsqrtVal);
    MmulHelper::deleteTemporary(adjusted);
    MmulHelper::deleteTemporary(rsqrtVal);
    MmulHelper::deleteTemporary(normalized);

    dX->assign(dXCalc);
    MmulHelper::deleteTemporary(dXCalc);

    return Status::OK;
}

DECLARE_SHAPE_FN(rms_norm_linear_bp) {
    auto xShape = inputShape->at(0);
    auto gammaShape = inputShape->at(1);
    auto wShape = inputShape->at(2);

    auto dXShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(xShape), 'c', shape::rank(xShape), shape::shapeOf(xShape));
    auto dGammaShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(gammaShape), 'c', shape::rank(gammaShape), shape::shapeOf(gammaShape));
    auto dWShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(wShape), 'c', shape::rank(wShape), shape::shapeOf(wShape));

    return SHAPELIST(dXShape, dGammaShape, dWShape);
}

DECLARE_TYPES(rms_norm_linear_bp) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
#endif  // NOT_EXCLUDED(OP_rms_norm_linear_bp)

//////////////////////////////////////////////////////////////////////////
// mean_square - Mean of squared values
#if NOT_EXCLUDED(OP_mean_square)
CUSTOM_OP_IMPL(mean_square, 1, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    bool keepDims = block.getIArguments()->size() > 0 ? INT_ARG(0) != 0 : true;

#if !defined(__CUDACC__) && !defined(SD_CUDA)
    // Zero-allocation fused row-sum-of-squares CPU fast path for dense C-order FLOAT32/DOUBLE:
    // eliminates allocating and scanning a full-size temporary `(*input) * (*input)` tensor
    // (33x 15 MB temporaries per Kokoro vocoder inference).
    if (Environment::getInstance().isCPU() && !input->isEmpty() && !output->isEmpty() && input->rankOf() >= 1 &&
        input->dataType() == output->dataType() &&
        (input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE) &&
        !input->hasPaddedBuffer() && !output->hasPaddedBuffer() &&
        shape::isDenseRowMajor(input->shapeInfo()) && shape::isDenseRowMajor(output->shapeInfo())) {
        const LongType inner = input->sizeAt(input->rankOf() - 1);
        const LongType outer = output->lengthOf();
        if (inner > 0 && outer > 0 && outer * inner == input->lengthOf()) {
            NDArray::preparePrimaryUse({output}, {input});
            if (input->dataType() == DataType::FLOAT32) {
                const float* inPtr = static_cast<const float*>(input->bufferWithOffset(0));
                float* outPtr = static_cast<float*>(output->bufferWithOffset(0));
                const float invInner = 1.0f / static_cast<float>(inner);
                auto runRows = [&](LongType rStart, LongType rStop) {
                    for (LongType r = rStart; r < rStop; ++r) {
                        const float* row = inPtr + r * inner;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        LongType j = 0;
                        for (; j + 4 <= inner; j += 4) {
                            const float v0 = row[j];
                            const float v1 = row[j + 1];
                            const float v2 = row[j + 2];
                            const float v3 = row[j + 3];
                            s0 += v0 * v0;
                            s1 += v1 * v1;
                            s2 += v2 * v2;
                            s3 += v3 * v3;
                        }
                        float sum = (s0 + s1) + (s2 + s3);
                        for (; j < inner; ++j) {
                            const float v = row[j];
                            sum += v * v;
                        }
                        outPtr[r] = sum * invInner;
                    }
                };
                if (outer <= 1 || outer * inner <= 4096) {
                    runRows(0, outer);
                } else {
                    bool dispatched = false;
#if !defined(__CUDACC__) && !defined(SD_CUDA) && !defined(SD_VULKAN)
                    const LongType totalElems = outer * inner;
                    const int maxPhys = std::min<int>(16, std::max<int>(1, Environment::getInstance().maxMasterThreads()));
                    const int desired = static_cast<int>(std::min<LongType>(
                        outer, (totalElems <= 65536) ? std::min<LongType>(8, std::max<LongType>(2, totalElems / 4096))
                                                     : std::min<LongType>(maxPhys, std::max<LongType>(2, totalElems / 4096))));
                    if (desired > 1) {
                        struct MeanSqSpinCtx {
                            decltype(&runRows) fn;
                            LongType outer;
                            int numTasks;
                        };
                        MeanSqSpinCtx ctx{&runRows, outer, desired};
                        auto spinFn = +[](int taskId, void* raw) {
                            const auto* c = static_cast<const MeanSqSpinCtx*>(raw);
                            const LongType s = (static_cast<LongType>(taskId) * c->outer) / c->numTasks;
                            const LongType e = (static_cast<LongType>(taskId + 1) * c->outer) / c->numTasks;
                            if (s < e) (*c->fn)(s, e);
                        };
                        dispatched = (totalElems <= 65536)
                            ? sd::detail::tryRunCpuDecodeSpinTasks(desired, spinFn, &ctx)
                            : sd::detail::tryRunCpuWideSpinTasks(desired, spinFn, &ctx);
                    }
#endif
                    if (!dispatched) {
                        auto func = PRAGMA_THREADS_FOR { runRows(start, stop); };
                        samediff::Threads::parallel_tad(func, 0, outer);
                    }
                }
            } else {
                const double* inPtr = static_cast<const double*>(input->bufferWithOffset(0));
                double* outPtr = static_cast<double*>(output->bufferWithOffset(0));
                const double invInner = 1.0 / static_cast<double>(inner);
                auto runRows = [&](LongType rStart, LongType rStop) {
                    for (LongType r = rStart; r < rStop; ++r) {
                        const double* row = inPtr + r * inner;
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                        LongType j = 0;
                        for (; j + 4 <= inner; j += 4) {
                            const double v0 = row[j];
                            const double v1 = row[j + 1];
                            const double v2 = row[j + 2];
                            const double v3 = row[j + 3];
                            s0 += v0 * v0;
                            s1 += v1 * v1;
                            s2 += v2 * v2;
                            s3 += v3 * v3;
                        }
                        double sum = (s0 + s1) + (s2 + s3);
                        for (; j < inner; ++j) {
                            const double v = row[j];
                            sum += v * v;
                        }
                        outPtr[r] = sum * invInner;
                    }
                };
                if (outer <= 1 || outer * inner <= 16384) {
                    runRows(0, outer);
                } else {
                    auto func = PRAGMA_THREADS_FOR { runRows(start, stop); };
                    samediff::Threads::parallel_tad(func, 0, outer);
                }
            }
            NDArray::registerPrimaryUse({output}, {input});
            return Status::OK;
        }
    }
#endif

    // mean(x * x) along last dimension
    NDArray* squared = (*input) * (*input);
    std::vector<LongType> axis = {input->rankOf() - 1};
    NDArray* meanSquared = squared->reduceAlongDimension(reduce::Mean, &axis, keepDims);
    MmulHelper::deleteTemporary(squared);

    output->assign(meanSquared);
    MmulHelper::deleteTemporary(meanSquared);

    return Status::OK;
}

DECLARE_SHAPE_FN(mean_square) {
    auto inShape = inputShape->at(0);
    auto rank = shape::rank(inShape);
    auto dtype = ArrayOptions::dataType(inShape);

    bool keepDims = block.getIArguments()->size() > 0 ? INT_ARG(0) != 0 : true;

    if (keepDims) {
        // Same shape but last dimension = 1
        std::vector<LongType> outShape;
        for (int i = 0; i < rank - 1; i++) {
            outShape.push_back(shape::sizeAt(inShape, static_cast<LongType>(i)));
        }
        outShape.push_back(1);
        return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', outShape));
    } else {
        // Reduced shape without last dimension
        std::vector<LongType> outShape;
        for (int i = 0; i < rank - 1; i++) {
            outShape.push_back(shape::sizeAt(inShape, static_cast<LongType>(i)));
        }
        if (outShape.empty()) {
            outShape.push_back(1);  // Scalar case
        }
        return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', outShape));
    }
}

DECLARE_TYPES(mean_square) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif  // NOT_EXCLUDED(OP_mean_square)

#if NOT_EXCLUDED(OP_mean_square_bp)
CUSTOM_OP_IMPL(mean_square_bp, 2, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);
    auto gradOut = INPUT_VARIABLE(1);
    auto gradIn = OUTPUT_VARIABLE(0);

    bool keepDims = block.getIArguments()->size() > 0 ? INT_ARG(0) != 0 : true;

    std::vector<LongType> axis = {input->rankOf() - 1};
    auto n = input->sizeAt(axis[0]);

    // gradOut has the forward output's shape: without keepDims the reduced last axis is gone, so a trailing 1 is put
    // back for the broadcast against the input-shaped gradient (a rank-1 input reduces to a [1] output, which broadcasts
    // as it is)
    const bool restoreAxis = !keepDims && input->rankOf() > 1;
    if (restoreAxis) {
        REQUIRE_TRUE(n > 0 && gradOut->lengthOf() == input->lengthOf() / n, 0,
                     "mean_square_bp: gradOut must have one element per reduced row (%lld), got %lld",
                     static_cast<long long>(n > 0 ? input->lengthOf() / n : 0),
                     static_cast<long long>(gradOut->lengthOf()));
    }

    // d/dx[mean(x^2)] = 2*x / n; the factor in double, so a DOUBLE input is not scaled by its float rounding
    NDArray* grad = (*input) * (2.0 / static_cast<double>(n));

    NDArray* gradKept = nullptr;
    if (restoreAxis) {
        std::vector<LongType> keptShape;
        for (int d = 0; d < input->rankOf() - 1; d++) keptShape.push_back(input->sizeAt(d));
        keptShape.push_back(1);
        gradKept = gradOut->reshape('c', keptShape);
    }

    // Broadcast gradOut to match input shape and multiply with grad
    NDArray* result = (*grad) * (gradKept != nullptr ? *gradKept : *gradOut);
    gradIn->assign(result);
    MmulHelper::deleteTemporary(result);
    MmulHelper::deleteTemporary(gradKept);
    MmulHelper::deleteTemporary(grad);

    return Status::OK;
}

DECLARE_SHAPE_FN(mean_square_bp) {
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

DECLARE_TYPES(mean_square_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif  // NOT_EXCLUDED(OP_mean_square_bp)

//////////////////////////////////////////////////////////////////////////
// column_parallel_linear - Column-Parallel Linear for Tensor Parallelism
#if NOT_EXCLUDED(OP_column_parallel_linear)
CUSTOM_OP_IMPL(column_parallel_linear, 2, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);       // [batch, in_features]
    auto weightShard = INPUT_VARIABLE(1); // [in_features, out_features/tp_size]
    auto output = OUTPUT_VARIABLE(0);

    NDArray* biasShard = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;

    int tpSize = block.getIArguments()->size() > 0 ? INT_ARG(0) : 1;
    int tpRank = block.getIArguments()->size() > 1 ? INT_ARG(1) : 0;
    int gatherOutput = block.getIArguments()->size() > 2 ? INT_ARG(2) : 1;

    // Local matmul: output_shard = input @ weightShard
    MmulHelper::mmul(input, weightShard, output);

    // Add bias if present
    if (biasShard != nullptr) {
        *output += *biasShard;
    }

    // AllGather is handled at the Java level via NcclCommunicator.
    // When tpSize=1, this op is just a standard linear layer.

    return Status::OK;
}

DECLARE_SHAPE_FN(column_parallel_linear) {
    auto inShape = inputShape->at(0);
    auto wShape = inputShape->at(1);

    // [..., in_features] x [in_features, out_features] -> [..., out_features]: every leading dimension is kept
    // (MmulHelper::mmul batches a rank > 2 input against the rank 2 weight and a vector input gives a vector)
    const int inRank = static_cast<int>(shape::rank(inShape));
    REQUIRE_TRUE(inRank >= 1 && shape::rank(wShape) == 2, 0,
                 "column_parallel_linear: input must be at least rank 1 and weight rank 2, got %d and %d", inRank,
                 static_cast<int>(shape::rank(wShape)));
    REQUIRE_TRUE(shape::sizeAt(inShape, static_cast<LongType>(inRank - 1)) == shape::sizeAt(wShape, static_cast<LongType>(0)), 0,
                 "column_parallel_linear: input features must match the weight's rows");
    std::vector<LongType> outShapeVec;
    for (int i = 0; i < inRank - 1; i++) outShapeVec.push_back(shape::sizeAt(inShape, static_cast<LongType>(i)));
    outShapeVec.push_back(shape::sizeAt(wShape, static_cast<LongType>(1)));

    auto outShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(inShape), 'c', outShapeVec);

    return SHAPELIST(outShape);
}

DECLARE_TYPES(column_parallel_linear) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

//////////////////////////////////////////////////////////////////////////
// row_parallel_linear - Row-Parallel Linear for Tensor Parallelism
#if NOT_EXCLUDED(OP_row_parallel_linear)
CUSTOM_OP_IMPL(row_parallel_linear, 2, 1, false, 0, 0) {
    auto inputShard = INPUT_VARIABLE(0);  // [batch, in_features/tp_size]
    auto weightShard = INPUT_VARIABLE(1); // [in_features/tp_size, out_features]
    auto output = OUTPUT_VARIABLE(0);

    NDArray* bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;

    int tpSize = block.getIArguments()->size() > 0 ? INT_ARG(0) : 1;
    int tpRank = block.getIArguments()->size() > 1 ? INT_ARG(1) : 0;
    int reduceOutput = block.getIArguments()->size() > 2 ? INT_ARG(2) : 1;

    // Local matmul: partial = inputShard @ weightShard
    MmulHelper::mmul(inputShard, weightShard, output);

    // AllReduce is handled at the Java level via NcclCommunicator.
    // Bias is added AFTER AllReduce at Java level (only on rank 0 or after reduce).
    // When tpSize=1, add bias here directly.
    if (bias != nullptr && tpSize <= 1) {
        *output += *bias;
    }

    return Status::OK;
}

DECLARE_SHAPE_FN(row_parallel_linear) {
    auto inShape = inputShape->at(0);
    auto wShape = inputShape->at(1);

    // [..., in_features/tp] x [in_features/tp, out_features] -> [..., out_features]: every leading dimension is kept
    // (MmulHelper::mmul batches a rank > 2 input against the rank 2 weight and a vector input gives a vector)
    const int inRank = static_cast<int>(shape::rank(inShape));
    REQUIRE_TRUE(inRank >= 1 && shape::rank(wShape) == 2, 0,
                 "row_parallel_linear: input must be at least rank 1 and weight rank 2, got %d and %d", inRank,
                 static_cast<int>(shape::rank(wShape)));
    REQUIRE_TRUE(shape::sizeAt(inShape, static_cast<LongType>(inRank - 1)) == shape::sizeAt(wShape, static_cast<LongType>(0)), 0,
                 "row_parallel_linear: input features must match the weight's rows");
    std::vector<LongType> outShapeVec;
    for (int i = 0; i < inRank - 1; i++) outShapeVec.push_back(shape::sizeAt(inShape, static_cast<LongType>(i)));
    outShapeVec.push_back(shape::sizeAt(wShape, static_cast<LongType>(1)));

    auto outShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(inShape), 'c', outShapeVec);

    return SHAPELIST(outShape);
}

DECLARE_TYPES(row_parallel_linear) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}
#endif

// Shared by kv_cache_quantize and kv_cache_dequantize (bodies and shape functions).
#if NOT_EXCLUDED(OP_kv_cache_quantize) || NOT_EXCLUDED(OP_kv_cache_dequantize)
// Whether a quantization-format integer argument names one of the helpers::KVQuantFormat values. The argument is a
// 64-bit integer and is decided at that width; only a value that passes is narrowed to the int the helpers take.
// Narrowing first would turn 2^32 into INT8 and 2^32 + 1 into FP8_E4M3 before the check ran.
static bool isKvQuantFormatArg(const LongType value) {
    return value == static_cast<LongType>(helpers::KVQuantFormat::INT8) ||
           value == static_cast<LongType>(helpers::KVQuantFormat::FP8_E4M3) ||
           value == static_cast<LongType>(helpers::KVQuantFormat::FP8_E5M2) ||
           value == static_cast<LongType>(helpers::KVQuantFormat::INT4) ||
           value == static_cast<LongType>(helpers::KVQuantFormat::NVFP4);
}
#endif

//////////////////////////////////////////////////////////////////////////
// kv_cache_quantize - KV Cache Quantization
#if NOT_EXCLUDED(OP_kv_cache_quantize)
CUSTOM_OP_IMPL(kv_cache_quantize, 1, 2, false, 0, 1) {
    auto input = INPUT_VARIABLE(0);
    auto quantized = OUTPUT_VARIABLE(0);
    auto scales = OUTPUT_VARIABLE(1);

    const LongType quantFormatArg = INT_ARG(0);
    // ADR 0107 V2 ROW-INLINE (INT8/FP8/INT4): when the 2nd I-arg is 1, OUTPUT 0 is a row-inline INT8
    // tensor of the input shape whose last dimension is the row's code bytes plus 4 — each row holds its
    // quantized bytes (rowLen INT8 / FP8 codes, or for INT4 the compact ceil(rowLen / 2) packed bytes)
    // followed by that row's float32 scale. The scale rides INSIDE the logical tensor, so any DSP
    // staging/copy preserves it. OUTPUT 1 is an unused dummy scalar.
    // helpers::kvCacheQuantize writes the in-row scales when passed a null scales array.
    const bool inlineScale = (block.numI() > 1 && INT_ARG(1) != 0);

    REQUIRE_TRUE(isKvQuantFormatArg(quantFormatArg), 0, "kv_cache_quantize: unsupported quantization format %lld",
                 (long long)quantFormatArg);
    const int quantFormat = static_cast<int>(quantFormatArg);
    const int resolvedFormat = helpers::kvResolveFp8Format(quantFormat, "kv_cache_quantize");

    // Rows run along the last dimension; quantized keeps the input's rank and leading dimensions.
    const int rank = input->rankOf();
    REQUIRE_TRUE(rank >= 1, 0, "kv_cache_quantize: input must have rank >= 1");
    REQUIRE_TRUE(quantized->rankOf() == rank, 0,
                 "kv_cache_quantize: quantized output rank %i must equal the input rank %i", quantized->rankOf(), rank);
    LongType numRows = 1;
    for (int i = 0; i < rank - 1; ++i) {
        REQUIRE_TRUE(quantized->sizeAt(i) == input->sizeAt(i), 0,
                     "kv_cache_quantize: quantized output dimension %i is %lld, expected %lld", i,
                     static_cast<long long>(quantized->sizeAt(i)), static_cast<long long>(input->sizeAt(i)));
        numRows *= input->sizeAt(i);
    }
    const LongType rowLen = input->sizeAt(-1);
    REQUIRE_TRUE(rowLen > 0 || numRows == 0, 0,
                 "kv_cache_quantize: the last dimension must not be empty for %lld rows", static_cast<long long>(numRows));

    // A quantized row is helpers::kvQuantizedRowWidth wide: rowLen (+4 row-inline) for INT8/FP8, the compact
    // ceil(rowLen / 2) (+4 row-inline) for INT4.
    const LongType quantizedWidth = helpers::kvQuantizedRowWidth(resolvedFormat, rowLen, inlineScale);
    if (inlineScale) {
        REQUIRE_TRUE(quantized->sizeAt(-1) == quantizedWidth && (quantized->lengthOf() == 0 || quantized->strideAt(-1) == 1),
                     0, "kv_cache_quantize: the row-inline output must be [..., %lld] with a unit last-dimension stride",
                     static_cast<long long>(quantizedWidth));
        // Output 1 is unused in this layout; write it so both outputs are fully written.
        scales->nullify();
        helpers::kvCacheQuantize(input, quantized, /*scales=*/nullptr, quantFormat, block.launchContext());
    } else {
        REQUIRE_TRUE(quantized->sizeAt(-1) == quantizedWidth, 0,
                     "kv_cache_quantize: quantized output last dimension is %lld, expected %lld",
                     static_cast<long long>(quantized->sizeAt(-1)), static_cast<long long>(quantizedWidth));
        REQUIRE_TRUE(scales->lengthOf() == numRows, 0, "kv_cache_quantize: scales hold %lld values, expected one per row (%lld)",
                     static_cast<long long>(scales->lengthOf()), static_cast<long long>(numRows));
        helpers::kvCacheQuantize(input, quantized, scales, quantFormat, block.launchContext());
    }

    return Status::OK;
}

DECLARE_SHAPE_FN(kv_cache_quantize) {
    auto inShape = inputShape->at(0);
    auto rank = shape::rank(inShape);
    const bool inlineScale = (block.numI() > 1 && INT_ARG(1) != 0);
    REQUIRE_TRUE(block.numI() > 0, 0, "kv_cache_quantize: the quantization format (I_ARG(0)) is required");
    const LongType quantFormatArg = INT_ARG(0);
    REQUIRE_TRUE(isKvQuantFormatArg(quantFormatArg), 0, "kv_cache_quantize: unsupported quantization format %lld",
                 (long long)quantFormatArg);
    const int resolvedFormat = helpers::kvResolveFp8Format(static_cast<int>(quantFormatArg), "kv_cache_quantize");

    // Row layout: rows span dims[0..rank-2], rowLen = dims[rank-1]; one float scale per row.
    const LongType rowLen = (rank >= 1) ? shape::sizeAt(inShape, rank - 1) : 1;
    // The quantized last dimension is the row's code bytes (+4 row-inline): rowLen for INT8/FP8, the compact
    // ceil(rowLen / 2) for INT4 (kv_cache_quantize.h).
    const LongType quantizedWidth = helpers::kvQuantizedRowWidth(resolvedFormat, rowLen, inlineScale);

    if (inlineScale) {
        // Output 0: ROW-INLINE INT8 tensor — input shape with the last dimension replaced by the row's code bytes
        // plus 4 (each row = its quantized bytes ++ that row's float32 scale; an INT4 row is the compact
        // ceil(rowLen / 2) packed bytes, half as wide as an INT8 row). Rank-preserved so the
        // tensor's logical bytes cover the scales and survive any staging/copy.
        std::vector<LongType> rowInlineShape;
        for (int i = 0; i < rank - 1; ++i) rowInlineShape.push_back(shape::sizeAt(inShape, i));
        rowInlineShape.push_back(quantizedWidth);
        auto rowInlineInfo = ConstantShapeHelper::getInstance().createShapeInfo(
            DataType::INT8, 'c', rowInlineShape);
        // Output 1: unused dummy scalar (scale rides inline in output 0).
        auto dummyInfo = ConstantShapeHelper::getInstance().createShapeInfo(
            DataType::FLOAT32, 'c', std::vector<LongType>{1});
        return new ShapeList(std::vector<LongType*>{rowInlineInfo, dummyInfo});
    }

    // Output 0: quantized data — the input shape with the last dimension replaced by the row's code bytes (the input
    // shape itself for INT8/FP8, [..., ceil(rowLen / 2)] for INT4), INT8 dtype. The vector overload flags a
    // zero-length shape empty, so an empty input yields empty outputs.
    std::vector<LongType> quantShapeVec(shape::shapeOf(inShape), shape::shapeOf(inShape) + rank);
    if (rank >= 1) quantShapeVec[rank - 1] = quantizedWidth;
    auto quantShape = ConstantShapeHelper::getInstance().createShapeInfo(DataType::INT8, shape::order(inShape), quantShapeVec);

    // Output 1: scales — input shape with last dimension removed (one scale per row)
    std::vector<LongType> scaleShapeVec;
    for (int i = 0; i < rank - 1; ++i) {
        scaleShapeVec.push_back(shape::sizeAt(inShape, i));
    }
    if (scaleShapeVec.empty()) {
        scaleShapeVec.push_back(1);
    }

    auto scaleShape = ConstantShapeHelper::getInstance().createShapeInfo(
        DataType::FLOAT32, 'c', scaleShapeVec);

    return new ShapeList(std::vector<LongType*>{quantShape, scaleShape});
}

DECLARE_TYPES(kv_cache_quantize) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes(0, {DataType::INT8});
    getOpDescriptor()->setAllowedOutputTypes(1, {DataType::FLOAT32});
    // A quantizer of its input, so neither generator trait applies:
    //  - Not OP_TRAIT_VALUE_DEPENDENT_SHAPE: the shape fn reads only inShape metadata and iArgs
    //    (INT_ARG(1) selects the inline-scale layout) — same as kv_cache_update above.
    //  - Not OP_TRAIT_CONSTANT_GENERATION: that trait states an output independent of the inputs
    //    (range, ones_as, ...), and the plan acts on it — it treats such a slot as transparent when
    //    merging small segments and silently rebuilds a stale cached output. Both outputs here are
    //    functions of input 0's values (the INT8 codes and the per-row float scales).
    // Both outputs are fully written (the unused inline-scale dummy is nullified).
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setShapeValueInputs({});
}
#endif

static bool isKvDequantFormatArg(const LongType value) {
    return isKvQuantFormatArg(value) || value == static_cast<LongType>(helpers::KVQuantFormat::MXFP8);
}

//////////////////////////////////////////////////////////////////////////
// kv_cache_dequantize - KV Cache Dequantization
#if NOT_EXCLUDED(OP_kv_cache_dequantize)
CUSTOM_OP_IMPL(kv_cache_dequantize, 2, 1, false, 0, 1) {
    auto quantized = INPUT_VARIABLE(0);
    auto scales = INPUT_VARIABLE(1);
    auto output = OUTPUT_VARIABLE(0);

    const LongType quantFormatArg = INT_ARG(0);

    REQUIRE_TRUE(isKvDequantFormatArg(quantFormatArg), 0, "kv_cache_dequantize: unsupported quantization format %lld",
                 (long long)quantFormatArg);
    const int quantFormat = static_cast<int>(quantFormatArg);
    const int resolvedFormat = helpers::kvResolveDequantFormat(quantFormat, "kv_cache_dequantize");

    // quantized carries helpers::kvRowCodeBytes bytes per output row along the last dimension (one byte per output
    // element for INT8/FP8, the compact ceil(rowLen / 2) packed bytes for INT4, or ceil(rowLen / 32) * 33 bytes for
    // MXFP8), and each row has one scale.
    // Row-inline tensors carry their scales in-row and are read directly by the attention kernels, not by this op.
    REQUIRE_TRUE(output->rankOf() >= 1, 0, "kv_cache_dequantize: input must have rank >= 1");
    REQUIRE_TRUE(quantized->rankOf() == output->rankOf(), 0,
                 "kv_cache_dequantize: the quantized input rank %i must equal the output rank %i", quantized->rankOf(),
                 output->rankOf());
    LongType numRows = 1;
    for (int i = 0; i < output->rankOf() - 1; ++i) {
        REQUIRE_TRUE(quantized->sizeAt(i) == output->sizeAt(i), 0,
                     "kv_cache_dequantize: quantized input dimension %i is %lld, the output's is %lld", i,
                     static_cast<long long>(quantized->sizeAt(i)), static_cast<long long>(output->sizeAt(i)));
        numRows *= output->sizeAt(i);
    }
    const LongType rowLen = output->sizeAt(-1);
    // A rowLen the caller states (I_ARG(1)) is the output's row length, never silently overridden by it.
    REQUIRE_TRUE(block.numI() < 2 || INT_ARG(1) == rowLen, 0,
                 "kv_cache_dequantize: rowLen (I_ARG(1)) is %lld, but the output's rows are %lld elements",
                 static_cast<long long>(block.numI() < 2 ? rowLen : INT_ARG(1)), static_cast<long long>(rowLen));
    REQUIRE_TRUE(quantized->sizeAt(-1) == helpers::kvRowCodeBytes(resolvedFormat, rowLen), 0,
                 "kv_cache_dequantize: quantized rows are %lld bytes wide, but an output row of %lld elements is %lld "
                 "bytes for this format",
                 static_cast<long long>(quantized->sizeAt(-1)), static_cast<long long>(rowLen),
                 static_cast<long long>(helpers::kvRowCodeBytes(resolvedFormat, rowLen)));
    REQUIRE_TRUE(rowLen > 0 || numRows == 0, 0,
                 "kv_cache_dequantize: the last dimension must not be empty for %lld rows", static_cast<long long>(numRows));
    REQUIRE_TRUE(scales->lengthOf() == numRows, 0, "kv_cache_dequantize: scales hold %lld values, expected one per row (%lld)",
                 static_cast<long long>(scales->lengthOf()), static_cast<long long>(numRows));

    helpers::kvCacheDequantize(quantized, scales, output, quantFormat, block.launchContext());

    return Status::OK;
}

DECLARE_SHAPE_FN(kv_cache_dequantize) {
    auto quantShape = inputShape->at(0);
    const int rank = shape::rank(quantShape);
    REQUIRE_TRUE(rank >= 1, 0, "kv_cache_dequantize: input must have rank >= 1");
    REQUIRE_TRUE(block.numI() > 0, 0, "kv_cache_dequantize: the quantization format (I_ARG(0)) is required");
    const LongType quantFormatArg = INT_ARG(0);
    REQUIRE_TRUE(isKvDequantFormatArg(quantFormatArg), 0, "kv_cache_dequantize: unsupported quantization format %lld",
                 (long long)quantFormatArg);
    const int resolvedFormat = helpers::kvResolveDequantFormat(static_cast<int>(quantFormatArg), "kv_cache_dequantize");

    // The element count of an output row is I_ARG(1) when given. Without it the quantized row width states it for
    // INT8/FP8 (one byte per element), or (codeBytes / 33) * 32 for MXFP8, but not for INT4/NVFP4.
    const LongType codeBytes = shape::sizeAt(quantShape, rank - 1);
    LongType rowLen = codeBytes;
    if (block.numI() > 1) {
        rowLen = INT_ARG(1);
        REQUIRE_TRUE(rowLen >= 0 && helpers::kvRowCodeBytes(resolvedFormat, rowLen) == codeBytes, 0,
                     "kv_cache_dequantize: rowLen (I_ARG(1)) %lld needs %lld quantized bytes per row for this format, "
                     "the quantized input has %lld",
                     static_cast<long long>(rowLen),
                     static_cast<long long>(helpers::kvRowCodeBytes(resolvedFormat, rowLen)),
                     static_cast<long long>(codeBytes));
    } else if (resolvedFormat == helpers::KV_RESOLVED_MXFP8) {
        REQUIRE_TRUE((codeBytes % helpers::KV_MXFP8_BLOCK_BYTES) == 0, 0,
                     "kv_cache_dequantize: MXFP8 row width %lld must be a multiple of %lld bytes",
                     static_cast<long long>(codeBytes), static_cast<long long>(helpers::KV_MXFP8_BLOCK_BYTES));
        rowLen = (codeBytes / helpers::KV_MXFP8_BLOCK_BYTES) * helpers::KV_MXFP8_BLOCK_SIZE;
    } else {
        REQUIRE_TRUE(resolvedFormat != helpers::KV_RESOLVED_INT4 && resolvedFormat != helpers::KV_RESOLVED_NVFP4, 0,
                     "kv_cache_dequantize: a packed 4-bit row (INT4/NVFP4) does not determine its element count: "
                     "pass rowLen as I_ARG(1)");
    }

    DataType outDtype = DataType::FLOAT32;
    if (block.numD() > 0) {
        outDtype = block.getDArguments()->at(0);
    }

    // Output: the quantized input's leading dimensions and [..., rowLen], outDtype (default FLOAT32)
    std::vector<LongType> outShapeVec(shape::shapeOf(quantShape), shape::shapeOf(quantShape) + rank);
    outShapeVec[rank - 1] = rowLen;
    auto outShape = ConstantShapeHelper::getInstance().createShapeInfo(outDtype, shape::order(quantShape), outShapeVec);

    return SHAPELIST(outShape);
}

DECLARE_TYPES(kv_cache_dequantize) {
    getOpDescriptor()->setAllowedInputTypes(0, {DataType::INT8, DataType::UINT8});
    getOpDescriptor()->setAllowedInputTypes(1, {DataType::FLOAT32});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    // Not OP_TRAIT_UNARY_ELEMENTWISE: that trait is a same-position map of ONE input (FusionPass's isElementwiseSlot,
    // NativePlanCompiler's in-place alias and the chain consumers read it so). This op has two required inputs, the codes
    // and one FLOAT32 scale per ROW, and an INT4 code holds two elements per byte, so an output element is not decoded
    // from the code at its own position. It fully writes its output; its KernelSpec row is the body-less FUSED_LLM one.
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
}
#endif

//////////////////////////////////////////////////////////////////////////
// ggml_dequantize - Dequantize raw GGML quantized bytes to target float type
#if NOT_EXCLUDED(OP_ggml_dequantize)
CUSTOM_OP_IMPL(ggml_dequantize, 1, 1, false, 0, 1) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const LongType quantType = INT_ARG(0);
    REQUIRE_TRUE(quantType >= 0 && quantType <= 22, 0, "ggml_dequantize: unknown quantType %lld", quantType);
    helpers::ggmlDequantize(block.launchContext(), input, output, static_cast<int>(quantType));

    return Status::OK;
}

DECLARE_SHAPE_FN(ggml_dequantize) {
    // iArgs[0] = quant type, iArgs[1] = output dtype, optional iArgs[2..N] = explicit output shape dims.
    // When iArgs.size() == 2, dynamic row-wise mode infers the output shape from the dense C-order
    // input shape [..., rowBytes] -> [..., (rowBytes / blockBytes) * blockElements].
    auto iArgs = block.getIArguments();
    REQUIRE_TRUE(iArgs->size() >= 2, 0, "ggml_dequantize: need at least 2 iArgs (quantType, outputDtype[, shape dims...])");

    const int quantType = static_cast<int>(iArgs->at(0));
    const DataType outputDtype = helpers::ggmlOutputDataType(iArgs->at(1));
    REQUIRE_TRUE(quantType >= 0 && quantType <= 22, 0,
                 "ggml_dequantize: unknown quantType %lld", iArgs->at(0));
    REQUIRE_TRUE(outputDtype != DataType::UNKNOWN, 0,
                 "ggml_dequantize: invalid outputDtype %lld", iArgs->at(1));

    std::vector<LongType> outShape;
    if (iArgs->size() == 2) {
        auto inShape = inputShape->at(0);
        const int rank = shape::rank(inShape);
        REQUIRE_TRUE(rank >= 1, 0, "ggml_dequantize: dynamic-shape mode requires rank >= 1");
        const int packed = kernelspec::ggml::blockBytes(quantType);
        const int elems = kernelspec::ggml::blockElements(quantType);
        REQUIRE_TRUE(packed > 0 && elems > 0, 0, "ggml_dequantize: unsupported quantType %d", quantType);
        const LongType rowBytes = shape::sizeAt(inShape, rank - 1);
        REQUIRE_TRUE(rowBytes >= 0 && (rowBytes % packed) == 0, 0,
                     "ggml_dequantize: last dim %lld must be divisible by blockBytes %d", rowBytes, packed);
        outShape.reserve(static_cast<size_t>(rank));
        for (int d = 0; d < rank - 1; ++d) {
            outShape.push_back(shape::sizeAt(inShape, d));
        }
        outShape.push_back((rowBytes / packed) * elems);
    } else {
        for (size_t i = 2; i < iArgs->size(); i++) {
            REQUIRE_TRUE(iArgs->at(i) >= 0, 0, "ggml_dequantize: negative output extent");
            outShape.push_back(iArgs->at(i));
        }
    }

    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
        outputDtype, 'c', outShape));
}

DECLARE_TYPES(ggml_dequantize) {
    getOpDescriptor()->setAllowedInputTypes({DataType::INT8, DataType::UINT8});
    // Every storage the GgmlDequantOutputType codec names (helpers/ggml_dequantize.h).
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
    // Decoding packed GGML blocks into elements is a data movement that writes every
    // output element and computes no per-element arithmetic expression. The central
    // row's category (DATA_MOVEMENT) requires the op's own descriptor to declare the
    // matching trait: kernelCategoryTrait's subset check is one-directional, so the
    // row may not claim a trait the op does not have.
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_MOVEMENT);
}

// llama.cpp-compat name (same contract: iArg 0 = GGML quant type of the input bytes)
DECLARE_SYN(dequantize, ggml_dequantize);
#endif

}  // namespace ops
}  // namespace sd

#endif
// NOTE: fused_gelu, fused_layer_norm, fused_rope, fused_bias_dropout_residual,
// and fused_rms_norm_swiglu are implemented in fused_llm_ops.cpp which calls
// the platform-specific helpers.
