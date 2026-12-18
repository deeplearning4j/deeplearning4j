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
// causal_conv1d - Depthwise causal 1D convolution with state
//
// Performs a causal (left-padded) depthwise 1D convolution.
// Used in Gated Delta Networks (GDN) and Mamba architectures.
//

#include <system/op_boilerplate.h>
#include <system/common.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/causal_conv1d.h>

#if NOT_EXCLUDED(OP_causal_conv1d)

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(causal_conv1d, 2, 2, false, 0, 0) {
    auto x = INPUT_VARIABLE(0);         // [B, L, D]
    auto weight = INPUT_VARIABLE(1);    // [D, K]
    auto output = OUTPUT_VARIABLE(0);   // [B, L, D]
    auto stateOut = OUTPUT_VARIABLE(1); // [B, D, K-1]

    helpers::CausalConv1dInputRoles inputRoles;
    std::string resolutionFailure;
    const bool inputsResolved = helpers::resolveCausalConv1dInputRoles(
        block.width(),
        [&](int inputIndex) { return INPUT_VARIABLE(inputIndex)->rankOf(); },
        inputRoles, &resolutionFailure);
    REQUIRE_TRUE(inputsResolved, 0, "causal_conv1d: invalid input contract: %s",
                 resolutionFailure.c_str());

    NDArray* bias = inputRoles.bias >= 0 ? INPUT_VARIABLE(inputRoles.bias) : nullptr;
    NDArray* stateIn = inputRoles.stateIn >= 0 ? INPUT_VARIABLE(inputRoles.stateIn) : nullptr;
    NDArray* actualLen =
        inputRoles.actualLen >= 0 ? INPUT_VARIABLE(inputRoles.actualLen) : nullptr;

    REQUIRE_TRUE(actualLen == nullptr || actualLen->dataType() == DataType::INT64, 0,
                 "causal_conv1d: actualLen input must be INT64 scalar");
    REQUIRE_TRUE(bias == nullptr || bias->dataType() == x->dataType(), 0,
                 "causal_conv1d: bias dtype must match activation dtype");

    // INT_ARG is 64-bit: the helpers apply SiLU exactly when activation == 1, decided here on the full value (2^32 + 1
    // is not 1) before narrowing.
    const int activation = block.getIArguments()->size() > 0 && INT_ARG(0) == 1 ? 1 : 0;
    // INT_ARG is 64-bit: the weights layout is decided on the full value (any non-zero is [K,D]) before narrowing, so a
    // value such as 2^32 is not read as [D,K] through a truncated int.
    const int wFormat = block.getIArguments()->size() > 1 && INT_ARG(1) != 0 ? 1 : 0;
    const LongType dilation = block.getIArguments()->size() > 2 ? INT_ARG(2) : 1;
    REQUIRE_TRUE(dilation >= 1, 0, "causal_conv1d: dilation must be >= 1, got %lld", (long long)dilation);

    // Auto-cast integer inputs to a floating compute type (same pattern as xw_plus_b.cpp /
    // meanSqErr.cpp): DECLARE_TYPES admits {ALL_FLOATS, ALL_INTS} but the output stays
    // ALL_FLOATS (the shape fn pickFloatingType's it) and the native kernel is float-only.
    // x/bias share one compute type (bias is required above to match x's original dtype);
    // weight and stateIn each pick their own, preserving the op's existing
    // independent-precision design (X/W/S are independently templated). Never mutate the
    // caller's arrays -- cast into scratch and delete the scratch after the call.
    NDArray* xCast = nullptr;
    NDArray* weightCast = nullptr;
    NDArray* biasCast = nullptr;
    NDArray* stateInCast = nullptr;
    const DataType xComputeType = DataTypeUtils::pickFloatingType(x->dataType());
    const bool validOutType = output->dataType() == xComputeType ||
                              (output->dataType() == DataType::FLOAT32 &&
                               (xComputeType == DataType::HALF || xComputeType == DataType::BFLOAT16));
    REQUIRE_TRUE(validOutType, 0,
                 "causal_conv1d: output dtype %d is incompatible with activation compute dtype %d",
                 (int)output->dataType(), (int)xComputeType);
    if (x->dataType() != xComputeType) {
      xCast = x->cast(xComputeType);
      x = xCast;
    }
    if (bias != nullptr && bias->dataType() != xComputeType) {
      biasCast = bias->cast(xComputeType);
      bias = biasCast;
    }
    const DataType wComputeType = DataTypeUtils::pickFloatingType(weight->dataType());
    if (weight->dataType() != wComputeType) {
      weightCast = weight->cast(wComputeType);
      weight = weightCast;
    }
    if (stateIn != nullptr) {
      const DataType sComputeType = DataTypeUtils::pickFloatingType(stateIn->dataType());
      if (stateIn->dataType() != sComputeType) {
        stateInCast = stateIn->cast(sComputeType);
        stateIn = stateInCast;
      }
    }

    helpers::causalConv1d(block.launchContext(), x, weight, bias, stateIn, actualLen,
                          output, stateOut, activation, wFormat, dilation);

    // The cast scratch arrays are read by the helper's kernels asynchronously on the op's stream: retire them on it
    // (MmulHelper::deleteTemporary) instead of returning their storage to the pool with a plain delete.
    MmulHelper::deleteTemporary(xCast);
    MmulHelper::deleteTemporary(weightCast);
    MmulHelper::deleteTemporary(biasCast);
    MmulHelper::deleteTemporary(stateInCast);

    return sd::Status::OK;
}

DECLARE_TYPES(causal_conv1d) {
    // A convolution over the time axis: output[t] reads input[t-K+1..t], so it is
    // not elementwise (conv1d declares the same traits).
    getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS, ALL_INTS})
        ->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(causal_conv1d) {
    auto xShape = inputShape->at(0);       // [B, L, D]
    auto weightShape = inputShape->at(1);  // [D, K]

    helpers::CausalConv1dInputRoles inputRoles;
    std::string resolutionFailure;
    const bool inputsResolved = helpers::resolveCausalConv1dInputRoles(
        block.width(),
        [&](int inputIndex) { return shape::rank(inputShape->at(inputIndex)); },
        inputRoles, &resolutionFailure);
    REQUIRE_TRUE(inputsResolved, 0, "causal_conv1d: invalid input contract: %s",
                 resolutionFailure.c_str());

    // decided on the full 64-bit argument (any non-zero is [K,D]), as the op body decides it
    const int wFormat = block.getIArguments()->size() > 1 && INT_ARG(1) != 0 ? 1 : 0;
    const LongType dilation = block.getIArguments()->size() > 2 ? INT_ARG(2) : 1;
    REQUIRE_TRUE(dilation >= 1, 0, "causal_conv1d: dilation must be >= 1, got %lld", (long long)dilation);

    auto B = shape::sizeAt(xShape, 0);
    auto L = shape::sizeAt(xShape, 1);
    auto D = shape::sizeAt(xShape, 2);
    auto K = (wFormat == 0) ? shape::sizeAt(weightShape, 1) : shape::sizeAt(weightShape, 0);
    const LongType stateLen = (K - 1) * dilation;
    // The op body auto-casts an integer x/stateIn to a floating compute type before the
    // float-only kernel runs (see CUSTOM_OP_IMPL above), so the allocated output/state must be
    // that same floating type -- never the raw (possibly integer) input dtype, which would
    // violate DECLARE_TYPES' ALL_FLOATS output contract and have the kernel reinterpret an
    // integer buffer as float.
    const auto stateType = DataTypeUtils::pickFloatingType(inputRoles.stateIn >= 0
        ? ArrayOptions::dataType(inputShape->at(inputRoles.stateIn))
        : ArrayOptions::dataType(xShape));

    const auto xFloatType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(xShape));
    const bool emitFloat32Output =
        block.numB() > 0 && B_ARG(0) && (xFloatType == DataType::HALF || xFloatType == DataType::BFLOAT16);
    const auto outputType = emitFloat32Output ? DataType::FLOAT32 : xFloatType;
    auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(outputType, 'c', {B, L, D});

    auto stateShape = ConstantShapeHelper::getInstance().createShapeInfo(
        stateType, 'c', {B, D, stateLen});

    return SHAPELIST(outputShape, stateShape);
}

}  // namespace ops
}  // namespace sd

#endif

#if NOT_EXCLUDED(OP_causal_conv1d_with_prefix)

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(causal_conv1d_with_prefix, 2, 3, false, 0, 0) {
    auto x = INPUT_VARIABLE(0);          // [B, L, D]
    auto weight = INPUT_VARIABLE(1);     // [D, K]
    auto output = OUTPUT_VARIABLE(0);    // [B, L, D]
    auto stateOut = OUTPUT_VARIABLE(1);  // [B, D, K-1]
    auto prefixOut = OUTPUT_VARIABLE(2); // [W, B, D, K-1] time-leading history checkpoints
    if (kernelspec::elidedOutputPlaceholder(prefixOut)) {
        prefixOut = nullptr;
    }

    helpers::CausalConv1dInputRoles inputRoles;
    std::string resolutionFailure;
    const bool inputsResolved = helpers::resolveCausalConv1dInputRoles(
        block.width(),
        [&](int inputIndex) { return INPUT_VARIABLE(inputIndex)->rankOf(); },
        inputRoles, &resolutionFailure);
    REQUIRE_TRUE(inputsResolved, 0, "causal_conv1d_with_prefix: invalid input contract: %s",
                 resolutionFailure.c_str());

    NDArray* bias = inputRoles.bias >= 0 ? INPUT_VARIABLE(inputRoles.bias) : nullptr;
    NDArray* stateIn = inputRoles.stateIn >= 0 ? INPUT_VARIABLE(inputRoles.stateIn) : nullptr;
    NDArray* actualLen =
        inputRoles.actualLen >= 0 ? INPUT_VARIABLE(inputRoles.actualLen) : nullptr;

    // Prefix capture requires explicit length masking.
    REQUIRE_TRUE(actualLen != nullptr, 0,
                 "causal_conv1d_with_prefix: an INT64 actualLen scalar input is required");
    REQUIRE_TRUE(actualLen->dataType() == DataType::INT64, 0,
                 "causal_conv1d_with_prefix: actualLen input must be INT64 scalar");
    REQUIRE_TRUE(bias == nullptr || bias->dataType() == x->dataType(), 0,
                 "causal_conv1d_with_prefix: bias dtype must match activation dtype");
    // The output/state dtype is the floating compute type (see causal_conv1d's shape fn and
    // op body above), never the raw (possibly integer) input dtype.
    const auto stateType = DataTypeUtils::pickFloatingType(
        stateIn != nullptr ? stateIn->dataType() : x->dataType());
    if (prefixOut != nullptr) {
        REQUIRE_TRUE(prefixOut->dataType() == stateType, 0,
                     "causal_conv1d_with_prefix: prefixOut dtype must match state dtype");
        REQUIRE_TRUE(prefixOut->rankOf() == 4 &&
                         prefixOut->sizeAt(1) == x->sizeAt(0) &&
                         prefixOut->sizeAt(2) == x->sizeAt(2) &&
                         prefixOut->sizeAt(3) == stateOut->sizeAt(2), 0,
                     "causal_conv1d_with_prefix: prefixOut must have shape [W,B,D,K-1]");
    }

    // SiLU exactly when activation == 1, decided on the full 64-bit argument, as causal_conv1d decides it
    const int activation = block.getIArguments()->size() > 0 && INT_ARG(0) == 1 ? 1 : 0;
    // decided on the full 64-bit argument (any non-zero is [K,D]) before narrowing, as causal_conv1d decides it
    const int wFormat = block.getIArguments()->size() > 1 && INT_ARG(1) != 0 ? 1 : 0;
    const LongType dilation = block.getIArguments()->size() > 2 ? INT_ARG(2) : 1;
    REQUIRE_TRUE(dilation >= 1, 0, "causal_conv1d_with_prefix: dilation must be >= 1, got %lld", (long long)dilation);

    // Auto-cast integer inputs to a floating compute type -- see causal_conv1d's CUSTOM_OP_IMPL
    // above for the full rationale. Never mutate the caller's arrays.
    NDArray* xCast = nullptr;
    NDArray* weightCast = nullptr;
    NDArray* biasCast = nullptr;
    NDArray* stateInCast = nullptr;
    const DataType xComputeType = DataTypeUtils::pickFloatingType(x->dataType());
    const bool validOutType = output->dataType() == xComputeType ||
                              (output->dataType() == DataType::FLOAT32 &&
                               (xComputeType == DataType::HALF || xComputeType == DataType::BFLOAT16));
    REQUIRE_TRUE(validOutType, 0,
                 "causal_conv1d: output dtype %d is incompatible with activation compute dtype %d",
                 (int)output->dataType(), (int)xComputeType);
    if (x->dataType() != xComputeType) {
      xCast = x->cast(xComputeType);
      x = xCast;
    }
    if (bias != nullptr && bias->dataType() != xComputeType) {
      biasCast = bias->cast(xComputeType);
      bias = biasCast;
    }
    const DataType wComputeType = DataTypeUtils::pickFloatingType(weight->dataType());
    if (weight->dataType() != wComputeType) {
      weightCast = weight->cast(wComputeType);
      weight = weightCast;
    }
    if (stateIn != nullptr) {
      const DataType sComputeType = DataTypeUtils::pickFloatingType(stateIn->dataType());
      if (stateIn->dataType() != sComputeType) {
        stateInCast = stateIn->cast(sComputeType);
        stateIn = stateInCast;
      }
    }

    helpers::causalConv1dWithPrefix(block.launchContext(), x, weight, bias, stateIn, actualLen,
                                    output, stateOut, prefixOut, activation, wFormat, dilation);

    // The cast scratch arrays are read by the helper's kernels asynchronously on the op's stream: retire them on it
    // (MmulHelper::deleteTemporary) instead of returning their storage to the pool with a plain delete.
    MmulHelper::deleteTemporary(xCast);
    MmulHelper::deleteTemporary(weightCast);
    MmulHelper::deleteTemporary(biasCast);
    MmulHelper::deleteTemporary(stateInCast);

    return sd::Status::OK;
}

DECLARE_TYPES(causal_conv1d_with_prefix) {
    // Not OP_TRAIT_FULLY_WRITING (causal_conv1d, whose every output element is written, declares it): prefixOut
    // slot t is written only for t < min(actualLen, L) and the later slots are intentionally untouched
    // (helpers/causal_conv1d.h). A DSP slot that is not fully writing has its outputs pre-zeroed before it runs
    // (NativeSlot::needsPrezero), so those untouched slots read as zero instead of a reused buffer's stale history.
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS, ALL_INTS})
        ->setAllowedOutputTypes({ALL_FLOATS});
    getOpDescriptor()->addTraits(OP_TRAIT_DATA_DEPENDENT);
}

DECLARE_SHAPE_FN(causal_conv1d_with_prefix) {
    auto xShape = inputShape->at(0);       // [B, L, D]
    auto weightShape = inputShape->at(1);  // [D, K]

    helpers::CausalConv1dInputRoles inputRoles;
    std::string resolutionFailure;
    const bool inputsResolved = helpers::resolveCausalConv1dInputRoles(
        block.width(),
        [&](int inputIndex) { return shape::rank(inputShape->at(inputIndex)); },
        inputRoles, &resolutionFailure);
    REQUIRE_TRUE(inputsResolved, 0, "causal_conv1d_with_prefix: invalid input contract: %s",
                 resolutionFailure.c_str());

    // decided on the full 64-bit argument (any non-zero is [K,D]), as the op body decides it
    const int wFormat = block.getIArguments()->size() > 1 && INT_ARG(1) != 0 ? 1 : 0;
    const LongType dilation = block.getIArguments()->size() > 2 ? INT_ARG(2) : 1;
    REQUIRE_TRUE(dilation >= 1, 0, "causal_conv1d_with_prefix: dilation must be >= 1, got %lld", (long long)dilation);

    auto B = shape::sizeAt(xShape, 0);
    auto L = shape::sizeAt(xShape, 1);
    auto D = shape::sizeAt(xShape, 2);
    auto K = (wFormat == 0) ? shape::sizeAt(weightShape, 1) : shape::sizeAt(weightShape, 0);
    const LongType stateLen = (K - 1) * dilation;
    // See causal_conv1d's shape fn above: output/state/prefix are the floating compute type the
    // op body casts into, never the raw (possibly integer) input dtype.
    const auto stateType = DataTypeUtils::pickFloatingType(inputRoles.stateIn >= 0
        ? ArrayOptions::dataType(inputShape->at(inputRoles.stateIn))
        : ArrayOptions::dataType(xShape));

    const auto xFloatType = DataTypeUtils::pickFloatingType(ArrayOptions::dataType(xShape));
    const bool emitFloat32Output =
        block.numB() > 0 && B_ARG(0) && (xFloatType == DataType::HALF || xFloatType == DataType::BFLOAT16);
    const auto outputType = emitFloat32Output ? DataType::FLOAT32 : xFloatType;
    auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(outputType, 'c', {B, L, D});

    auto stateShape = ConstantShapeHelper::getInstance().createShapeInfo(
        stateType, 'c', {B, D, stateLen});

    // Physical prefix capacity W = L at shape time (verification window width).
    auto prefixShape = ConstantShapeHelper::getInstance().createShapeInfo(
        stateType, 'c', {L, B, D, stateLen});

    return SHAPELIST(outputShape, stateShape, prefixShape);
}

}  // namespace ops
}  // namespace sd

#endif
