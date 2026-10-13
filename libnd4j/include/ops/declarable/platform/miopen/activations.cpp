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
// MIOpen Activation Functions for ZLUDA AMD GPU Support
//
// activationTensor describes every operand as one dense tensor of the input's shape (or its length), so every CHECK
// requires one dtype, one shape and order, packed operands and a length that fits the int descriptor
// (activationOperandsUsable).
//
// No elu / softplus helpers: native elu is x >= 0 ? x : alpha * sd_expm1(x) and native softplus is
// max(0, x) + sd_log1p(sd_exp(-|x|)), both with the TRUE expm1 / log1p (relative-accurate where the result is tiny).
// MIOpen documents ELU as alpha * (exp(x) - 1) and SOFTRELU as log(1 + exp(x)), the naive forms: exp(x) - 1 loses
// 1.19e-7 / |x| relative in float near 0 (wrong outright below 2^-25), log(1 + exp(x)) rounds 1 + e^x and returns
// 0 instead of e^x below x ~ -16.6 (and overflows above 88). There is no device fix-up short of a second kernel, and
// the native op is one memory-bound elementwise kernel, so neither helper could match or beat it.
//

#include <system/common.h>

#if defined(HAVE_MIOPEN)

#include "miopenUtils.h"
#include <array/NDArrayFactory.h>
#include <ops/declarable/PlatformHelperLegacy.h>

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
// One dtype among {FLOAT32, HALF, BFLOAT16}, one shape and order, both operands packed (activationTensor describes a
// dense tensor), and a length the int descriptor holds.
static bool activationOperandsUsable(Requirements& req, NDArray* input, NDArray* output) {
    const bool layout = input->isSameShape(output) && input->ordering() == output->ordering() &&
                        isPackedLegacyShape(input->shapeInfo()) && isPackedLegacyShape(output->shapeInfo());
    return req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {FLOAT32, HALF, BFLOAT16}) &&
           req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT0), input->dataType()) &&
           req.expectTrue(makeInfoVariable(layout, "PACKED_SAME_LAYOUT"), EXPECTED_TRUE) &&
           req.expectLessEq(makeInfoVariable(input->lengthOf(), LENGTH_MSG_INPUT0), static_cast<LongType>(INT_MAX));
}

//////////////////////////////////////////////////////////////////////////
static miopen_bridge::Tensor4D activationTensor(NDArray* input) {
    const auto shape = input->shapeOf();
    const auto rank = input->rankOf();

    if (rank == 4) {
        return miopenTensor4D(input->dataType(),
                              static_cast<int>(shape[0]),
                              static_cast<int>(shape[1]),
                              static_cast<int>(shape[2]),
                              static_cast<int>(shape[3]));
    }
    if (rank == 2) {
        return miopenTensor4D(input->dataType(),
                              static_cast<int>(shape[0]),
                              static_cast<int>(shape[1]), 1, 1);
    }
    return miopenTensor4D(input->dataType(), 1,
                          static_cast<int>(input->lengthOf()), 1, 1);
}

static void activationMIOpen(const LaunchContext* context,
                             NDArray* input, NDArray* output,
                             miopen_bridge::ActivationMode mode,
                             double alpha = 0.0, double beta = 0.0,
                             double gamma = 0.0) {
    const auto tensor = activationTensor(input);

    NDArray::prepareSpecialUse({output}, {input});
    checkMIOpenBridge(
        miopen_bridge::activationForward(
            context->getDeviceID(), miopenOpStream(context), tensor,
            input->specialBuffer(), output->specialBuffer(),
            mode, alpha, beta, gamma),
        "activationForward");
    NDArray::registerSpecialUse({output}, {input});
}

//////////////////////////////////////////////////////////////////////////
// ReLU Activation
// relu (generic/nn/activations/relu.cpp): z = scalar::RELU(x, cutoff) = x < cutoff ? cutoff : x, with
// cutoff = T_ARG(0) (default 0). MIOpen's RELU activation mode is miopenActivationRELU = max(0, x),
// a hardcoded zero threshold with no parameter -- it cannot express any other cutoff, and the IMPL
// never reads T_ARG(0). The CHECK below only admits the default/zero cutoff; any other value falls
// back to native (there is no device fix-up for a GPU-resident buffer short of a second kernel, the
// same reasoning this file's header comment already applies to elu/softplus).
PLATFORM_IMPL(relu, ENGINE_ZLUDA_AMD) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    activationMIOpen(block.launchContext(), input, output, miopen_bridge::ActivationMode::RELU);

    return Status::OK;
}

PLATFORM_CHECK(relu, ENGINE_ZLUDA_AMD) {
    if (block.numT() > 0 && T_ARG(0) != 0.0) return false;

    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("MIOPEN RELU OP");
    activationOperandsUsable(req, input, output);
    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// ReLU6 Activation (clipped ReLU)
// relu6 (generic/nn/activations/relu6.cpp): z = scalar::RELU6(x, cutoff), cutoff = T_ARG(0) with no
// default -- native throws if the tArg is missing. MIOpen's CLIPPEDRELU mode is
// min(alpha, max(0, x)): the lower bound is hardcoded at 0, so only alpha (the ceiling, 6 here) is
// configurable; it cannot express a nonzero cutoff, and the IMPL never reads T_ARG(0). The CHECK
// requires the tArg to be present (matching native's own precondition) and exactly 0, so the only
// value CLIPPEDRELU can faithfully reproduce; anything else falls back to native.
PLATFORM_IMPL(relu6, ENGINE_ZLUDA_AMD) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // MIOpen uses CLIPPED_RELU with ceiling parameter
    activationMIOpen(block.launchContext(), input, output,
                     miopen_bridge::ActivationMode::CLIPPED_RELU, 6.0, 0.0, 0.0);

    return Status::OK;
}

PLATFORM_CHECK(relu6, ENGINE_ZLUDA_AMD) {
    if (block.numT() < 1 || T_ARG(0) != 0.0) return false;

    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("MIOPEN RELU6 OP");
    activationOperandsUsable(req, input, output);
    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// Sigmoid Activation
PLATFORM_IMPL(sigmoid, ENGINE_ZLUDA_AMD) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    activationMIOpen(block.launchContext(), input, output, miopen_bridge::ActivationMode::LOGISTIC);

    return Status::OK;
}

PLATFORM_CHECK(sigmoid, ENGINE_ZLUDA_AMD) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("MIOPEN SIGMOID OP");
    activationOperandsUsable(req, input, output);
    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// Tanh Activation
PLATFORM_IMPL(tanh, ENGINE_ZLUDA_AMD) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    activationMIOpen(block.launchContext(), input, output, miopen_bridge::ActivationMode::TANH);

    return Status::OK;
}

PLATFORM_CHECK(tanh, ENGINE_ZLUDA_AMD) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("MIOPEN TANH OP");
    activationOperandsUsable(req, input, output);
    req.logTheSuccess();
    return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_MIOPEN
